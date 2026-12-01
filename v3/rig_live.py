# -*- coding: utf-8 -*-
"""Live stream from the 608 rig ESP32 for the web demo (page "Live"). No torch needed.

Serial packet (firmware giam_sat_vong_bi.ino, rig README), little-endian, 2,000,000 baud:
    'B' 'R' 'G' | type u8 (1 piezo, 2 mic, 3 rpm) | n u16 | seq u32 | n x int16
Piezo 20 kHz and mic 16 kHz come in packets of 256 samples, seq = index of the first sample. The rpm
packet has n = 1 and seq counts packets (4 per second). Piezo int16 = (raw12 - 2048) * 16.
A jump in seq counts one lost packet (same rule as Rx in the rig team's ghi_tu_dong.py).

The diagnosis itself is not done here: web_demo.py takes the last 10 s of piezo from Receiver.clip(),
writes it as an in-memory WAV and sends it through demo_core.source_from_rig + the 15 J2 models,
exactly like an uploaded rig file. Nothing from the rig team's CWT or model is used.

    python rig_live.py --selftest
    python rig_live.py --ports            (list COM ports; needs: pip install pyserial)
    python rig_live.py --probe COM9 --seconds 30   (read without the web page, report lost packets)
"""

from __future__ import annotations

import argparse
import io
import struct
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

import rig_io

MAGIC = b"BRG"
HDR = 10                        # magic 3 + type 1 + n 2 + seq 4
T_PIEZO, T_MIC, T_RPM = 1, 2, 3
MAX_N = 4096
BAUD = 2_000_000
FS_PIEZO, FS_MIC = rig_io.FS_PIEZO_NOMINAL, rig_io.FS_MIC_NOMINAL
BUFFER_S = 30.0                 # ring buffer length for piezo and mic
RPM_HISTORY_S = 120.0
RPM_STALE_S = 1.0               # no rpm packet for 1 s -> shaft shown as stopped
CLIP_S = 10.0                   # "diagnose the last 10 s"


def parse_packets(buf: bytearray, exp: Dict[int, int], lost: Dict[int, int], stats: Optional[dict] = None
                  ) -> Tuple[List[Tuple[int, np.ndarray]], int]:
    """Complete packets at the start of buf -> ([(type, int16 data)], bytes consumed).

    exp and lost are updated in place (next expected seq per type, lost packets per type). Garbage
    before a magic, unknown types and n > MAX_N are skipped; an incomplete tail stays in buf.
    """
    pos, L, items = 0, len(buf), []
    st = stats if stats is not None else {}
    while True:
        i = buf.find(MAGIC, pos)
        if i < 0:
            keep = max(pos, L - (len(MAGIC) - 1))           # keep a possible partial magic
            st["garbage"] = st.get("garbage", 0) + keep - pos
            return items, keep
        if i > pos:                                         # bytes between packets = corrupted/cut packet
            st["garbage"] = st.get("garbage", 0) + i - pos
            st["resync"] = st.get("resync", 0) + 1
        if L - i < HDR:
            return items, i
        typ, n, seq = struct.unpack_from("<BHI", buf, i + 3)
        if typ not in (T_PIEZO, T_MIC, T_RPM) or n > MAX_N:
            st["bad_header"] = st.get("bad_header", 0) + 1
            pos = i + len(MAGIC)
            continue
        end = i + HDR + 2 * n
        if end > L:
            return items, i
        e = exp.get(typ)
        if e is not None and seq != e:
            lost[typ] = lost.get(typ, 0) + 1
        exp[typ] = (seq + (1 if typ == T_RPM else n)) & 0xFFFFFFFF
        items.append((typ, np.frombuffer(bytes(buf[i + HDR:end]), dtype="<i2").copy()))
        pos = end


def packet(typ: int, seq: int, data: np.ndarray) -> bytes:
    d = np.asarray(data, dtype="<i2")
    return MAGIC + struct.pack("<BHI", typ, d.size, seq & 0xFFFFFFFF) + d.tobytes()


class Ring:
    """Fixed-size int16 ring buffer; total counts every sample ever written."""

    def __init__(self, n: int):
        self.a = np.zeros(int(n), dtype=np.int16)
        self.total = 0

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.int16)[-self.a.size:]
        i = self.total % self.a.size
        k = min(x.size, self.a.size - i)
        self.a[i:i + k] = x[:k]
        self.a[:x.size - k] = x[k:]
        self.total += x.size

    def last(self, n: int) -> np.ndarray:
        n = int(min(n, self.total, self.a.size))
        if n <= 0:
            return np.zeros(0, dtype=np.int16)
        end = self.total % self.a.size
        return self.a[np.arange(end - n, end) % self.a.size].copy()


class Receiver:
    """Packet state of one stream. feed() is pure (no I/O), so the selftest drives it directly."""

    def __init__(self, fs_piezo: int = FS_PIEZO, fs_mic: int = FS_MIC, clock: Callable[[], float] = time.monotonic):
        self.fs_piezo, self.fs_mic, self.clock = fs_piezo, fs_mic, clock
        self.piezo = Ring(BUFFER_S * fs_piezo)
        self.mic = Ring(BUFFER_S * fs_mic)
        self.rpm_hist: deque = deque(maxlen=int(RPM_HISTORY_S * 8))
        self.exp: Dict[int, int] = {}
        self.lost = {T_PIEZO: 0, T_MIC: 0, T_RPM: 0}
        self.packets = {T_PIEZO: 0, T_MIC: 0, T_RPM: 0}
        self.buf = bytearray()
        self.stats: dict = {"bytes": 0}
        self.lock = threading.Lock()
        self.piezo_since_spin = 0       # piezo samples since the shaft last stood still
        self.loss_log: deque = deque(maxlen=100_000)   # (time, type, packets lost) for per-clip counts

    def feed(self, chunk: bytes) -> int:
        with self.lock:
            self.buf += chunk
            self.stats["bytes"] += len(chunk)
            before = dict(self.lost)
            items, used = parse_packets(self.buf, self.exp, self.lost, self.stats)
            del self.buf[:used]
            now = self.clock()
            for typ, n in self.lost.items():
                if n > before.get(typ, 0):
                    self.loss_log.append((now, typ, n - before.get(typ, 0)))
            for typ, d in items:
                self.packets[typ] += 1
                if typ == T_PIEZO:
                    self.piezo.write(d)
                    self.piezo_since_spin += d.size
                elif typ == T_MIC:
                    self.mic.write(d)
                elif d.size:
                    self.rpm_hist.append((now, int(d[0])))
                    if int(d[0]) <= 0:
                        self.piezo_since_spin = 0
            return len(items)

    def rpm_now(self) -> int:
        with self.lock:
            if not self.rpm_hist or self.clock() - self.rpm_hist[-1][0] > RPM_STALE_S:
                return 0
            return self.rpm_hist[-1][1]

    def rpm_series(self, seconds: float = 60.0) -> Tuple[np.ndarray, np.ndarray]:
        """(seconds before now, rpm) of the last `seconds`."""
        with self.lock:
            now = self.clock()
            h = [(t - now, r) for t, r in self.rpm_hist if now - t <= seconds]
        return (np.array([a for a, _ in h], dtype=float), np.array([b for _, b in h], dtype=float))

    def view(self, seconds: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
        """Last piezo (volts) and mic (int16 as float) for the waveform plot."""
        with self.lock:
            p = self.piezo.last(int(seconds * self.fs_piezo))
            m = self.mic.last(int(seconds * self.fs_mic))
        return rig_io.to_volt(p), m.astype(np.float64)

    def clip(self, seconds: float = CLIP_S) -> Optional[dict]:
        """Last `seconds` of piezo with the rpm readings of the same span; None if not enough spinning data."""
        n = int(round(seconds * self.fs_piezo))
        with self.lock:
            if self.piezo.total < n or self.piezo_since_spin < n:
                return None
            x = self.piezo.last(n)
            now = self.clock()
            r = [v for t, v in self.rpm_hist if now - t <= seconds and v > 0]
            lost = {str(k): 0 for k in (T_PIEZO, T_MIC, T_RPM)}
            for t, typ, k in self.loss_log:                # lost inside this clip only
                if now - t <= seconds:
                    lost[str(typ)] += k
        if not r:
            return None
        return {"x": x, "fs": self.fs_piezo, "rpm": float(np.median(r)), "rpm_min": float(min(r)),
                "rpm_max": float(max(r)), "n_rpm": len(r), "lost_packets": lost}

    def status(self) -> dict:
        with self.lock:
            got, lost = sum(self.packets.values()), sum(self.lost.values())
            return {"lost_frac": lost / max(1, got + lost), "packets": dict(self.packets), "lost": dict(self.lost), "piezo_s": self.piezo.total / self.fs_piezo,
                    "spin_s": self.piezo_since_spin / self.fs_piezo}


def clip_meta(c: dict, label: Optional[str] = None) -> dict:
    """v3 JSON for a live clip (same keys as an imported rig file)."""
    return {"fs": c["fs"], "rpm": round(c["rpm"], 1), "rpm_min": c["rpm_min"], "rpm_max": c["rpm_max"],
            "label": label if label in rig_io.LABELS else None, "source": "live", "goi_mat": c["lost_packets"]}


def wav_bytes(x: np.ndarray, fs: int) -> bytes:
    b = io.BytesIO()
    wavfile.write(b, int(fs), np.asarray(x, dtype=np.int16))
    return b.getvalue()


# ---------------------------------------------------------------- simulator (no ESP32)
SIM_ORDERS = {"normal": None, "outer": 2.574, "inner": 4.426, "ball": 3.514}   # BPFO, BPFI, 2BSF in x fr


class FakeSerial:
    """Sends BRG packets like the firmware: a shaft at `rpm` with impacts at the fault order of `fault`.

    For trying the page without a rig only; its signal says nothing about the models' accuracy.
    `clock` lets the selftest run faster than real time. dropout > 0 adds 0 V gaps (loose wire).
    """

    def __init__(self, fault: str = "outer", rpm: float = 1760.0, clock: Callable[[], float] = time.monotonic,
                 drop_every: int = 0, dropout_s: float = 0.0, seed: int = 0):
        self.fault, self.rpm, self.clock = fault, float(rpm), clock
        self.t0 = clock()
        self.sp = self.sm = self.sr = 0
        self.drop_every, self.dropout_s = drop_every, dropout_s
        self.rng = np.random.default_rng(seed)
        self.out = bytearray()
        self.k = 0
        self.in_waiting = 0

    def _piezo(self, s0: int) -> np.ndarray:
        t = (s0 + np.arange(256)) / FS_PIEZO
        fr = self.rpm / 60.0
        v = 1.50 + 0.04 * np.sin(2 * np.pi * fr * t) + 0.01 * self.rng.standard_normal(256)
        order = SIM_ORDERS.get(self.fault)
        if order and fr > 0:
            ff = order * fr
            tau = (t * ff) % 1.0 / ff
            amp = 0.25 * (1 + 0.5 * np.sin(2 * np.pi * fr * t)) if self.fault == "inner" else 0.25
            v += amp * np.exp(-tau * 900.0) * np.sin(2 * np.pi * 3000.0 * tau)
        if self.dropout_s and (t[0] % 7.0) < self.dropout_s:
            v[:] = 0.0
        raw = np.clip(np.round(v / rig_io.VREF * rig_io.ADC_MAX), 0, rig_io.ADC_MAX).astype(np.int64)
        return ((raw - rig_io.ADC_MID) * rig_io.ADC_SHIFT).astype(np.int16)

    def _gen(self) -> None:
        now = self.clock() - self.t0
        while self.sp + 256 <= now * FS_PIEZO:
            self.k += 1
            if not (self.drop_every and self.k % self.drop_every == 0):
                self.out += packet(T_PIEZO, self.sp, self._piezo(self.sp))
            self.sp += 256
        while self.sm + 256 <= now * FS_MIC:
            self.out += packet(T_MIC, self.sm, (600 * self.rng.standard_normal(256)).astype(np.int16))
            self.sm += 256
        while self.sr < now * 4:
            rpm = int(round(self.rpm + self.rng.integers(-4, 5))) if self.rpm > 0 else 0
            self.out += packet(T_RPM, self.sr, [rpm])
            self.sr += 1

    def read(self, n: int = 4096) -> bytes:
        self._gen()
        r = bytes(self.out[:n])
        del self.out[:n]
        return r

    def close(self) -> None:
        pass


def list_ports() -> List[Tuple[str, str]]:
    """[(device, description)]; empty if pyserial is missing."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    return [(p.device, p.description or "") for p in lp.comports()]


class LiveRig:
    """Background reader thread: serial port (pyserial) or FakeSerial -> Receiver."""

    def __init__(self, port: Optional[str], baud: int = BAUD, sim_fault: str = "outer", sim_rpm: float = 1760.0):
        self.port, self.baud = port, baud
        self.rx = Receiver()
        self.error: Optional[str] = None
        self.alive = False
        self.sim = port is None
        if self.sim:
            self.ser = FakeSerial(sim_fault, sim_rpm)
        else:
            try:
                import serial
            except ImportError as e:
                raise RuntimeError("pyserial is not installed: pip install pyserial") from e
            self.ser = serial.Serial(port, baud, timeout=0.02)
            if hasattr(self.ser, "set_buffer_size"):     # Windows: the default 4 KB driver buffer is ~55 ms at
                self.ser.set_buffer_size(rx_size=1 << 20, tx_size=4096)   # 73 kB/s and overflows -> lost packets
            time.sleep(0.3)
            self.ser.reset_input_buffer()
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "LiveRig":
        self.alive = True
        self.th.start()
        return self

    def _run(self) -> None:
        while self.alive:
            try:
                if self.sim:
                    time.sleep(0.02)
                    chunk = self.ser.read(1 << 16)
                else:
                    w = self.ser.in_waiting
                    chunk = self.ser.read(max(w, 4096) if w else 4096)
            except Exception as e:          # cable pulled, port closed
                self.error = str(e)
                self.alive = False
                break
            if chunk:
                self.rx.feed(chunk)

    def stop(self) -> None:
        self.alive = False
        if self.th.is_alive():
            self.th.join(timeout=1.0)
        try:
            self.ser.close()
        except Exception:
            pass


_LOCK = threading.Lock()
_ACTIVE: Optional[LiveRig] = None


def open_rig(port: Optional[str], sim_fault: str = "outer", sim_rpm: float = 1760.0) -> LiveRig:
    """One reader per process (a COM port can be opened once): closes the previous one first."""
    global _ACTIVE
    with _LOCK:
        if _ACTIVE is not None:
            _ACTIVE.stop()
            _ACTIVE = None
        _ACTIVE = LiveRig(port, sim_fault=sim_fault, sim_rpm=sim_rpm).start()
        return _ACTIVE


def active() -> Optional[LiveRig]:
    return _ACTIVE


def close_rig() -> None:
    global _ACTIVE
    with _LOCK:
        if _ACTIVE is not None:
            _ACTIVE.stop()
            _ACTIVE = None


# ---------------------------------------------------------------- selftest
def _selftest() -> None:
    import json
    from pathlib import Path

    # parser: random chunking, garbage, a dropped packet, a corrupt header
    exp, lost = {}, {}
    data = [np.arange(256, dtype=np.int16) + 256 * k for k in range(6)]
    stream = b"xx" + packet(1, 0, data[0]) + packet(1, 256, data[1]) + b"BRG\x09\x00\x00" \
        + packet(3, 0, [1760]) + packet(1, 768, data[3]) + packet(2, 0, data[4]) + packet(3, 1, [1761])
    rng = np.random.default_rng(1)
    buf, got = bytearray(), []
    i = 0
    while i < len(stream):
        k = int(rng.integers(1, 40))
        buf += stream[i:i + k]
        i += k
        items, used = parse_packets(buf, exp, lost)
        del buf[:used]
        got += items
    assert [t for t, _ in got] == [1, 1, 3, 1, 2, 3], [t for t, _ in got]
    assert np.array_equal(got[3][1], data[3]) and int(got[2][1][0]) == 1760
    assert lost == {1: 1}, lost                    # packet seq 512 missing
    assert len(buf) <= 2

    # ring buffer wrap
    r = Ring(10)
    r.write(np.arange(7))
    r.write(np.arange(7, 15))
    assert r.last(10).tolist() == list(range(5, 15)) and r.last(3).tolist() == [12, 13, 14]
    r.write(np.arange(100, 125))
    assert r.last(4).tolist() == [121, 122, 123, 124] and r.last(10).tolist() == list(range(115, 125))

    # simulator -> receiver at 20x real time, with a loose-wire gap and one dropped piezo packet in 500
    clock = {"t": 0.0}
    ck = lambda: clock["t"]
    fake = FakeSerial("outer", 1760.0, clock=ck, drop_every=500, dropout_s=0.05)
    rx = Receiver(clock=ck)
    assert rx.clip() is None
    for _ in range(int(12.5 / 0.05)):
        clock["t"] += 0.05
        rx.feed(fake.read(1 << 20))
    st = rx.status()
    assert abs(st["piezo_s"] - 12.5) < 0.2 and st["lost"][T_PIEZO] >= 1, st
    c = rx.clip()
    assert c is not None and c["x"].size == 200_000 and abs(c["rpm"] - 1760) <= 4, c and c["rpm"]
    meta = clip_meta(c, "outer")
    assert rig_io.normalize_meta(meta)["rpm"] == meta["rpm"]
    dr = rig_io.dropout_stats(c["x"], c["fs"])
    assert dr is not None and dr["n_low"] > 0, dr
    keys = [k for k, _ in rig_io.rig_checks(rig_io.normalize_meta(meta))]
    assert keys == ["warn.rig_lost"], keys
    assert 1 <= c["lost_packets"]["1"] <= 2, c["lost_packets"]      # one drop per 500 packets = ~1.6 per 10 s

    # the clip goes through the same rig path as a file (needs torch; skipped if demo_core cannot import)
    try:
        import demo_core as core
    except ImportError as e:
        print(f"  (demo_core not importable here, rig path not tested: {e})")
    else:
        geo = Path(__file__).with_name("rig_608.json")
        src = core.source_from_rig(io.BytesIO(wav_bytes(c["x"], c["fs"])), meta, str(geo), "live_test")
        assert src.dataset == "rig608" and abs(src.shaft_hz - 1760 / 60) < 0.1 and src.label == "outer"
        ev = core.envelope_evidence(src.x12k[: 12000 * 5], src.shaft_hz, src.orders)
        print(f"  envelope check on the simulated outer fault: {json.dumps(ev, default=str)[:160]}...")

    # a stopped shaft resets the clip
    fake.rpm = 0.0
    clock["t"] += 0.5
    rx.feed(fake.read(1 << 20))
    assert rx.clip() is None
    print("rig_live selftest PASS")


def probe(port: str, seconds: float = 30.0) -> dict:
    """Read the port without the web page (no plotting) and report losses: tells a PC/link problem
    (loss here too) from a Streamlit load problem (no loss here)."""
    rig = LiveRig(port).start()
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < seconds and rig.alive:
            time.sleep(1.0)
            st = rig.rx.status()
            print(f"\r{time.monotonic() - t0:5.1f} s  rpm {rig.rx.rpm_now():5d}  lost {st['lost_frac']:.2%}", end="")
    finally:
        rig.stop()
    print()
    rx = rig.rx
    el = time.monotonic() - t0
    st = rx.status()
    x = rx.piezo.last(int(min(el, BUFFER_S) * rx.fs_piezo))
    broken = int((x.astype(np.int64) % rig_io.ADC_SHIFT != 0).sum())
    out = {"port": port, "seconds": round(el, 1), "error": rig.error, "bytes_per_s": round(rx.stats["bytes"] / el),
           "expected_bytes_per_s": round((FS_PIEZO + FS_MIC) * 2 * (1 + HDR / 512) + 4 * (HDR + 2)),
           "packets": st["packets"], "lost": st["lost"], "lost_frac": round(st["lost_frac"], 4),
           "garbage_bytes": rx.stats.get("garbage", 0), "resync": rx.stats.get("resync", 0),
           "bad_header": rx.stats.get("bad_header", 0), "piezo_samples_not_multiple_of_16": broken}
    for k, v in out.items():
        print(f"{k:34s} {v}")
    if out["lost_frac"] > 0.005:
        print("-> packets are lost before Python parses them." +
              (" Garbage bytes between packets = corrupted bytes on the link (cable, USB port, baud too high)."
               if out["garbage_bytes"] else " No garbage: whole packets missing (driver/USB throughput)."))
    else:
        print("-> no loss without the web page: the loss in the web comes from page load; tell Claude.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ports", action="store_true")
    ap.add_argument("--probe", metavar="PORT", help="read PORT for --seconds without the web page, report losses")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    elif a.probe:
        probe(a.probe, a.seconds)
    elif a.ports:
        ps = list_ports()
        print("\n".join(f"{d}  {t}" for d, t in ps) if ps else "No COM port found (or pyserial missing).")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
