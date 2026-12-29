"""Tien trinh rieng doc cong serial cua ESP32 va day nguyen byte ra stdout.

Vi sao tach tien trinh: ESP32 gui khoang 73 KB/s lien tuc. Neu doc ngay trong demo thi luc chay mo hinh / tinh CWT,
Python cua demo ban va bo dem cua he dieu hanh tran, mat goi. O day chi co doc va chuyen tiep.

Goi boi truc_tiep.KetNoi. Chay tay de kiem duong truyen (can: pip install pyserial):
  python doc_cong.py /dev/cu.usbserial-10 > /tmp/x.bin
stderr: moi dong mot trang thai, 'BAUD <n>' khi da thay goi hop le, 'LOI <ly do>' khi dung.
"""
from __future__ import annotations

import collections
import struct
import sys
import threading
import time

CAC_BAUD = (1_000_000, 2_000_000)        # firmware moi truoc, firmware cu sau
CHO_DO = 1.5                             # giay nghe thu moi muc baud


def dem_goi(b: bytes) -> int:
    """So goi 'BRG' co phan dau hop le."""
    n, i = 0, b.find(b"BRG")
    while i >= 0 and i + 10 <= len(b):
        k, m = struct.unpack_from("<BH", b, i + 3)
        n += (k in (1, 2) and 0 < m <= 1024) or (k == 3 and m == 1)
        i = b.find(b"BRG", i + 3)
    return n


def do_baud(ser, cho: float = CHO_DO, vong: int = 2) -> tuple[int, bytes] | None:
    """Thu tung toc do den khi thay it nhat 5 goi; tra (baud, byte da doc)."""
    for _ in range(vong):
        for baud in CAC_BAUD:
            ser.baudrate = baud
            ser.reset_input_buffer()
            b, het = b"", time.monotonic() + cho
            while time.monotonic() < het:
                b += ser.read(4096)
                if dem_goi(b) >= 5:
                    return baud, b
    return None


def noi(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


def main() -> int:
    try:
        import serial
    except ImportError:
        noi("LOI thieu thu vien pyserial")
        return 2
    try:
        ser = serial.Serial(sys.argv[1], CAC_BAUD[0], timeout=0.02)
        if hasattr(ser, "set_buffer_size"):                    # Windows: bo dem mac dinh 4 KB chi du ~55 ms
            ser.set_buffer_size(rx_size=1 << 20, tx_size=4096)
        kq = do_baud(ser)
    except Exception as ex:
        noi(f"LOI {ex}")
        return 3
    if kq is None:
        noi("LOI khong thay goi du lieu")
        return 4
    noi(f"BAUD {kq[0]}")

    hang: collections.deque = collections.deque([kq[1]])
    co = threading.Event()
    co.set()
    xong: list[str] = []

    def doc():
        try:
            while not xong:
                b = ser.read(max(ser.in_waiting, 1024))
                if b:
                    hang.append(b)
                    co.set()
        except Exception as ex:                                # rut cap
            xong.append(str(ex))
            co.set()

    def canh_cha():
        sys.stdin.buffer.read()                                # EOF = demo da tat
        xong.append("dong")
        co.set()

    threading.Thread(target=doc, daemon=True).start()
    threading.Thread(target=canh_cha, daemon=True).start()
    try:
        while not xong or hang:
            co.wait(0.5)
            co.clear()
            while hang:
                sys.stdout.buffer.write(hang.popleft())
            sys.stdout.buffer.flush()
    except (BrokenPipeError, OSError):
        return 0
    if xong[0] != "dong":
        noi(f"LOI {xong[0]}")
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
