"""
Cau noi web gian 608 <-> bo chan doan J2 cua nhom (thu muc v3).

Dung DUNG code v3 (demo_core.py, rig_io.py, prepare_data.py), khong viet lai thuat toan:
  piezo.wav + thong_tin.json -> rig_io.normalize_meta -> demo_core.source_from_rig
  -> demo_core.diagnose (15 model J2 = 3 backbone x 5 fold, trung binh softmax moi doan 10 cua so)
  -> kiem tra pho bao (BPFO/BPFI/2BSF) -> ket luan normal / outer / inner / ball / uncertain.

Canh bao giong web_demo.py cua nhom (rpm ngoai dai, rpm troi, goi mat, mau piezo loi): chi canh bao, khong chan.

Can thu vien: torch, torchvision, scipy, PyWavelets (chay_web.command tu cai).
Can thu muc v3 (co models_j2/ voi 15 best.pt va rig_608.json). Tu tim o:
  <thu muc nay>/v3, <thu muc nay>/../v3, <repo>/v3, ~/Documents/GianThu608/v3, hoac duong dan trong cau hinh.
"""
import io
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSES = ("normal", "outer", "inner", "ball")
TEN_LOP = {"normal": "Lành (normal)", "outer": "Lỗi vòng ngoài (outer)", "inner": "Lỗi vòng trong (inner)",
           "ball": "Lỗi bi (ball)", "uncertain": "Không chắc chắn"}
SNR_CHOICES = (None, 10.0, 5.0, 0.0, -5.0)


def v3_candidates(extra=None):
    c = []
    if extra:
        c.append(Path(os.path.expanduser(extra)))
    c += [HERE / "v3", HERE.parent / "v3", HERE.parent.parent.parent / "v3",
          Path.home() / "Documents" / "GianThu608" / "v3"]
    return c


def find_v3(extra=None):
    for p in v3_candidates(extra):
        if (p / "demo_core.py").is_file():
            return p.resolve()
    return None


class J2:
    """Nap 15 model mot lan (luong rieng), chan doan lan luot tung thu muc xuat."""

    def __init__(self, v3_dir=None, models_dir=None, noise_dir=None, device=None):
        self.lock = threading.RLock()
        self.v3 = None
        self.models_dir = models_dir
        self.noise_dir = noise_dir
        self.device_pref = device or os.environ.get("J2_DEVICE", "cpu")
        self.status = "chua_nap"         # chua_nap | thieu_v3 | thieu_thu_vien | dang_nap | san_sang | loi
        self.detail = ""
        self.bank = None
        self.core = self.rig_io = self.pd = self.Msg = None
        self.pool = {}
        self.busy = None                 # ten thu muc dang chan doan
        self.configure(v3_dir, models_dir, noise_dir)

    # ---------- cau hinh / nap ----------
    def configure(self, v3_dir=None, models_dir=None, noise_dir=None):
        with self.lock:
            v3 = find_v3(v3_dir)
            self.v3 = v3
            self.models_dir = models_dir or (str(v3 / "models_j2") if v3 else None)
            self.noise_dir = noise_dir
            self.bank = None
            if v3 is None:
                self.status, self.detail = "thieu_v3", "Không tìm thấy thư mục v3 (có demo_core.py)."
            else:
                self.status, self.detail = "chua_nap", ""

    def _import(self):
        if self.core is not None:
            return
        if str(self.v3) not in sys.path:
            sys.path.insert(0, str(self.v3))
        try:
            import demo_core, rig_io, prepare_data, texts   # noqa: E401  (code cua nhom)
        except ImportError as e:
            with self.lock:
                self.status = "thieu_thu_vien"
                self.detail = (f"Thiếu thư viện Python: {e.name}. Chạy: python3 -m pip install torch torchvision "
                               "scipy PyWavelets")
            raise
        self.core, self.rig_io, self.pd, self.Msg = demo_core, rig_io, prepare_data, texts.Msg

    def load_async(self):
        with self.lock:
            if self.status in ("dang_nap", "san_sang", "thieu_v3"):
                return
            if self.status == "thieu_thu_vien":
                for mod in ("demo_core", "rig_io", "prepare_data", "texts", "model", "config"):
                    sys.modules.pop(mod, None)    # thu import lai sau khi cai thu vien
            self.status, self.detail = "dang_nap", "Đang nạp 15 model J2..."
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t0 = time.time()
        try:
            self._import()
            dev = self.device_pref
            if dev == "auto":
                import torch
                dev = "cuda" if torch.cuda.is_available() else (
                    "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
            bank = self.core.load_bank(self.models_dir, device=dev)
            pool = {}
            if self.noise_dir and Path(os.path.expanduser(self.noise_dir)).is_dir():
                try:
                    pool = self.pd.find_noise_pool(os.path.expanduser(self.noise_dir))
                except Exception as e:      # nhieu la tuy chon
                    print("Khong doc duoc thu muc nhieu:", e)
            with self.lock:
                self.bank, self.pool = bank, pool
                n_noise = sum(len(v) for v in pool.values())
                self.status = "san_sang"
                self.detail = (f"{len(bank.runs)} model J2 trên {dev.upper()} ({time.time() - t0:.0f} s)"
                               + (f" · nhiễu {n_noise} file" if n_noise else ""))
        except ImportError:
            pass                                    # status da dat trong _import
        except Exception as e:
            with self.lock:
                self.status = "loi"
                self.detail = self._msg_text(e)
            traceback.print_exc()

    def _msg_text(self, e):
        m = getattr(e, "msg", None)
        if m is not None and hasattr(m, "text"):
            try:
                return m.text("vi")
            except Exception:
                pass
        return f"{type(e).__name__}: {e}"

    def info(self):
        with self.lock:
            return {"status": self.status, "detail": self.detail, "v3": str(self.v3) if self.v3 else None,
                    "models": self.models_dir, "noise": self.noise_dir, "busy": self.busy,
                    "noise_ready": bool(self.pool)}

    # ---------- anh CWT giong luc train J2 ----------
    def cwt_pipeline(self):
        """(to12k, windows, image) dung prepare_data cua v3 (chi can scipy + PyWavelets, khong can torch),
        hoac None neu chua co v3 / thu vien."""
        if self.v3 is None:
            return None
        if self.pd is None:
            if str(self.v3) not in sys.path:
                sys.path.insert(0, str(self.v3))
            try:
                import prepare_data
            except Exception:
                return None
            self.pd = prepare_data
        pd = self.pd
        return (lambda x, fs: pd.resample_signal(x, fs),
                lambda x12: pd.windowing_and_normalize(x12),
                lambda w: pd.scalogram_to_image(pd.apply_cwt(w)))

    # ---------- chan doan ----------
    def diagnose_folder(self, folder, snr_db=None, max_segments=0, progress=None):
        """Chan doan mot thu muc xuat cua web gian; ghi chan_doan.json; tra ve ban tom tat."""
        folder = Path(folder)
        with self.lock:
            if self.status != "san_sang":
                raise RuntimeError(self.detail or "Model chua san sang")
            bank, pool = self.bank, self.pool
            self.busy = folder.name
        try:
            core, rig_io, Msg = self.core, self.rig_io, self.Msg
            wav_path, meta = rig_io.read_export(folder)
            wav = wav_path.read_bytes()
            m = rig_io.normalize_meta(meta)
            src = core.source_from_rig(io.BytesIO(wav), {"fs": m["fs"], "rpm": m["rpm"], "label": m["label"]},
                                       str(self.v3 / "rig_608.json"), folder.name)
            # canh bao giong web_demo.rig_warnings
            src.warnings += [Msg(k, **kw) for k, kw in rig_io.rig_checks(m)]
            from scipy.io import wavfile
            fs, x = wavfile.read(io.BytesIO(wav))
            dr = rig_io.dropout_stats(x if x.ndim == 1 else x[:, 0], fs)
            if dr and dr["n_bad"]:
                src.warnings.append(Msg("warn.rig_dropout", frac=dr["frac"], ms=dr["longest_ms"]))
            if snr_db is not None and not pool:
                raise RuntimeError("Chưa có thư mục nhiễu (Noises-master) nên không đè nhiễu được.")
            t0 = time.time()
            res = core.diagnose(bank, src, snr_db, pool, max_segments, progress=progress)
            out = res.to_json("vi")
            probs = res.file_probs["combined"]
            seg = [[round(float(v), 4) for v in p] for p in res.combined_seg]
            summary = {
                "thu_muc": folder.name, "luc": time.strftime("%Y-%m-%d %H:%M:%S"),
                "thoi_gian_chay_s": round(time.time() - t0, 1),
                "ket_luan": res.final, "ten_ket_luan": TEN_LOP.get(res.final, res.final),
                "do_tin_cay": round(float(res.final_conf), 4), "ly_do": res.final_reason.text("vi"),
                "model_du_doan": CLASSES[int(probs.argmax())],
                "xac_suat": {c: round(float(v), 4) for c, v in zip(CLASSES, probs)},
                "theo_backbone": out["per_backbone"], "doan": seg, "nhan_doan": out["segment_preds"],
                "pho_bao_db": out["envelope_db"], "nguong_pho_bao_db": core.ENV_DETECT_DB,
                "tan_so_loi_hz": out["fault_freqs_hz"], "hai_trung_truc": out["masked_harmonics"],
                "canh_bao": out["warnings"], "nhan_that": m["label"], "rpm": m["rpm"],
                "snr_db": snr_db, "nhieu": res.noise, "so_cua_so": res.n_windows,
                "mau_loi": dr, "j2": out,
            }
            (folder / "chan_doan.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                self._plot(folder / "chan_doan.png", res, summary)
            except Exception as e:
                print("Khong ve duoc chan_doan.png:", e)
            return summary
        finally:
            with self.lock:
                self.busy = None

    def _plot(self, path, res, s):
        import numpy as np
        from matplotlib.figure import Figure
        fig = Figure(figsize=(12, 7))
        a1 = fig.add_subplot(2, 2, 1)
        p = [s["xac_suat"][c] for c in CLASSES]
        a1.barh(CLASSES, p, color=["#2ecc71", "#e74c3c", "#e67e22", "#9b59b6"])
        a1.set_xlim(0, 1); a1.invert_yaxis(); a1.set_title("Xac suat 15 model J2 (trung binh)")
        a2 = fig.add_subplot(2, 2, 2)
        seg = np.array(s["doan"])
        if seg.size:
            a2.imshow(seg.T, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            a2.set_yticks(range(4)); a2.set_yticklabels(CLASSES); a2.set_xlabel("doan (~0,94 s)")
        a2.set_title("Xac suat theo tung doan")
        a3 = fig.add_subplot(2, 1, 2)
        ev = res.envelope
        f, sp = ev["spec_f"], ev["spec"]
        m = f <= 600
        a3.plot(f[m], sp[m], lw=0.7, color="#34495e")
        cols = {"fr": "#7f8c8d", "outer": "#e74c3c", "inner": "#e67e22", "ball": "#9b59b6"}
        for k, f0 in ev["freqs_hz"].items():
            for h in range(1, 4):
                if f0 * h <= 600:
                    a3.axvline(f0 * h, color=cols[k], ls="--", lw=0.8, alpha=0.8, label=k if h == 1 else None)
        a3.legend(loc="upper right"); a3.set_xlabel("Hz"); a3.set_title("Pho bao (1-5,4 kHz)")
        fig.suptitle(f"{s['thu_muc']} -> {s['ten_ket_luan']} ({s['do_tin_cay'] * 100:.0f}%) | {s['ly_do']}", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=100)
