# -*- coding: utf-8 -*-
"""User-facing strings in English and Vietnamese.

Code passes message keys around (Msg); the UI picks the language when it renders them.
"""

from __future__ import annotations

LANGS = ("en", "vi")
LANG_NAMES = {"en": "English", "vi": "Tiếng Việt"}

CLASS_NAMES = {
    "en": {"normal": "normal", "outer": "outer race fault", "inner": "inner race fault", "ball": "ball fault",
           "uncertain": "uncertain"},
    "vi": {"normal": "lành (normal)", "outer": "lỗi vòng ngoài (outer)", "inner": "lỗi vòng trong (inner)",
           "ball": "lỗi bi (ball)", "uncertain": "không chắc chắn"},
}

TEXT = {
    "en": {
        # demo_core errors
        "err.models_dir": "Model folder not found: {root}",
        "err.no_ckpt": "No best.pt found under {root}",
        "err.not_j2": "Runs that do not match the J2 recipe (move them out of the folder):\n- {errors}",
        "err.folds": "{backbone}: missing folds {missing}, duplicate folds {dup}{runs}",
        "err.fold_mismatch": "{run}: fold in config is not {fold}",
        "err.no_groups": "Checkpoints have no train_val_groups, so trained bearings cannot be locked.",
        "err.cv_map": "cv_map differs between the 15 runs (not one fold split); OOF mode is unavailable.",
        "err.trained_group": "{file} belongs to group {group}, which was used to train J2 in every fold; "
                             "it cannot be used in the demo.",
        "err.shaft_range": "{name}: shaft frequency {fr:g} Hz is outside {lo:g}-{hi:g} Hz",
        "err.no_geometry": "{name} is missing: the real ball count, d and D of the 608 bearing are needed "
                           "(counted/measured or from a datasheet).",
        "err.geometry_unverified": "{name}: 'verified' is not true, so the 608 geometry is unverified and the rig "
                                   "is locked.",
        "err.geometry_bad": "{name}: implausible geometry n={n}, d={d}, D={D}",
        "err.json_key": "The JSON of {name} has no '{key}'",
        "err.rig_shaft_range": "{name}: rpm {rpm:g} gives a shaft frequency of {fr:g} Hz, outside {lo:g}-{hi:g} Hz",
        "err.fs_low": "{name}: fs {fs:g} Hz is below 12 kHz, cannot resample to 12 kHz",
        "err.no_noise": "An SNR level was chosen but there is no noise folder (Noises-master).",
        "err.too_short": "Signal too short: {n} samples < {w}",
        # rig warnings
        "warn.fs_header": "fs in the WAV header ({hdr}) differs from the JSON ({fs:g}); using the JSON value, "
                          "as the rig documentation says.",
        "warn.multichannel": "Multi-channel WAV: using the first channel (piezo).",
        "warn.saturation": "Possible ADC saturation: {sat:.2%} of samples hit the extremes; lower the MCP6002 gain.",
        # diagnosis mode
        "mode.oof": "OOF: bearing from a training dataset, diagnosed with the 3 models of fold {fold} (they never "
                    "trained on it; that fold only picked the epoch, as in CV OOF)",
        "mode.unseen": "Unseen bearing: no run trained on it, diagnosed with 15 models (3 backbones x 5 folds)",
        # verdict reasons
        "reason.low_conf": "confidence {conf:.2f} < {thr}",
        "reason.normal_but_peak": "the model says normal but the envelope spectrum has a {peak} peak",
        "reason.normal_no_evidence": "no envelope evidence: fault frequencies {faults} overlap shaft harmonics; "
                                     "verdict based on the model",
        "reason.clean": "envelope spectrum is clean",
        "reason.no_evidence": "no envelope evidence: the fault frequency overlaps shaft harmonics; "
                              "verdict based on the model",
        "reason.consistent": "envelope spectrum does not contradict it (strongest peak at {peak})",
        "reason.conflict": "conflict: the strongest envelope peak is {peak}",
        "reason.no_peak": "no clear envelope peak; verdict based on the model",
    },
    "vi": {
        "err.models_dir": "Không thấy thư mục model: {root}",
        "err.no_ckpt": "Không có best.pt nào dưới {root}",
        "err.not_j2": "Run không đúng công thức J2 (bỏ các run này ra khỏi thư mục):\n- {errors}",
        "err.folds": "{backbone}: thiếu fold {missing}, trùng fold {dup}{runs}",
        "err.fold_mismatch": "{run}: fold trong config khác {fold}",
        "err.no_groups": "Checkpoint không có train_val_groups -> không biết vòng bi nào đã train, không khóa được.",
        "err.cv_map": "cv_map khác nhau giữa 15 run -> không cùng một bộ fold, không dùng chế độ OOF được.",
        "err.trained_group": "{file} thuộc nhóm {group} ĐÃ dùng để train J2 ở mọi fold -> không hợp lệ cho demo.",
        "err.shaft_range": "{name}: tần số trục {fr:g} Hz ngoài dải {lo:g}-{hi:g} Hz",
        "err.no_geometry": "Chưa có {name}: cần số bi, d, D THẬT của vòng bi 608 (đếm/đo hoặc datasheet).",
        "err.geometry_unverified": "{name}: 'verified' chưa là true -> hình học 608 chưa xác minh, giàn bị khóa.",
        "err.geometry_bad": "{name}: hình học vô lý n={n}, d={d}, D={D}",
        "err.json_key": "JSON của {name} thiếu '{key}'",
        "err.rig_shaft_range": "{name}: rpm {rpm:g} -> tần số trục {fr:g} Hz ngoài dải {lo:g}-{hi:g} Hz",
        "err.fs_low": "{name}: fs {fs:g} Hz < 12 kHz, không hạ mẫu về 12 kHz được",
        "err.no_noise": "Chọn mức SNR nhưng chưa có thư mục nhiễu (Noises-master).",
        "err.too_short": "Tín hiệu quá ngắn: {n} mẫu < {w}",
        "warn.fs_header": "fs trong header WAV ({hdr}) khác JSON ({fs:g}); dùng giá trị JSON theo tài liệu giàn.",
        "warn.multichannel": "WAV nhiều kênh: dùng kênh đầu (piezo).",
        "warn.saturation": "Nghi bão hòa ADC: {sat:.2%} mẫu chạm cực trị -> nên giảm độ lợi MCP6002.",
        "mode.oof": "OOF: vòng bi cùng bộ dữ liệu, chẩn đoán bằng 3 model fold {fold} (chưa train vòng bi này; "
                    "fold này dùng để chọn epoch, giống cách tính CV OOF)",
        "mode.unseen": "Vòng bi lạ: chưa run nào train, chẩn đoán bằng 15 model (3 backbone x 5 fold)",
        "reason.low_conf": "độ tin cậy {conf:.2f} < {thr}",
        "reason.normal_but_peak": "model nói lành nhưng phổ bao có đỉnh {peak}",
        "reason.normal_no_evidence": "không có bằng chứng phổ bao: tần số lỗi {faults} trùng hài trục; "
                                     "kết luận dựa vào model",
        "reason.clean": "phổ bao sạch",
        "reason.no_evidence": "không có bằng chứng phổ bao: tần số lỗi trùng hài trục; kết luận dựa vào model",
        "reason.consistent": "phổ bao không mâu thuẫn (đỉnh mạnh nhất ở {peak})",
        "reason.conflict": "mâu thuẫn: phổ bao có đỉnh mạnh nhất là {peak}",
        "reason.no_peak": "phổ bao không có đỉnh rõ; kết luận dựa vào model",
    },
}


# Plot labels (demo_view.py) and Streamlit UI (web_demo.py)
UI = {
    "en": {
        "view.clean": "clean",
        "view.snr_noise": "SNR {snr:g} dB, noise {noise}",
        "view.signal_title": "12 kHz signal fed to the models ({label}), first {sec:.2f} s",
        "view.time_s": "time (s)",
        "view.all_models": "All 3 models",
        "view.combined": "Combined",
        "view.threshold": "threshold 0.5",
        "view.probs_title": "4-class probabilities (mean softmax score)",
        "view.segment": "segment",
        "view.segments_title": "Prediction over time, one bar = one {vote}-window segment ≈ 0.94 s (all models)",
        "view.envelope": "envelope",
        "view.envelope_title": "Envelope spectrum {lo:.0f}–{hi:.0f} Hz, fr = {fr:.2f} Hz "
                               "(dotted = harmonic overlapping a shaft harmonic, ignored)",
        "view.env_col0": "fault", "view.env_col1": "frequency (Hz)", "view.env_col2": "peak/background (dB)",
        "view.env_col3": "ignored harmonics", "view.env_col4": "peak (≥ 6 dB)",
        "view.shaft_overlap": "overlaps shaft harmonic",
        "view.yes": "yes", "view.no": "no",
        "view.png_title": "{name} · true label: {label} · verdict: {verdict} ({conf:.2f})",
        "view.png_signal": "12 kHz signal (first 1 s)",
        "view.png_cwt": "CWT image, window 1",
        "view.png_probs": "4-class probabilities per model",
        "view.png_segments": "Per 0.94 s segment",
        "view.png_envelope": "Envelope spectrum (dotted = overlaps shaft harmonic)",

        "ui.brand": "AIP491 · Bearings",
        "ui.brand_sub": "Fault diagnosis with CWT + physics",
        "ui.page_file": "From file", "ui.page_live": "Live", "ui.page_official": "Official results",
        "ui.models_ready": "Model folder ready", "ui.models_missing": "Model folder not found",
        "ui.still": "Presentation mode (no animations)",
        "ui.still_help": "Turns off all animations, in case the projector or laptop is slow.",
        "ui.paths": "Paths",
        "ui.path_models": "Folder with the 15 J2 runs (best.pt files)",
        "ui.path_hust": "HUST (.mat folder)",
        "ui.path_ottawa": "Ottawa (.mat folder, OOF mode only)",
        "ui.path_cwru": "CWRU (.npz)", "ui.path_mfpt": "MFPT", "ui.path_pu": "PU",
        "ui.path_noise": "Noise (Noises-master)",
        "ui.path_rig_geometry": "608 geometry (rig_608.json)",
        "ui.path_official": "Official results (official_results.json)",
        "ui.save_paths": "Save paths", "ui.saved": "Saved demo_config.json",
        "ui.fixed_note": "Models, thresholds and the verdict rule are fixed in code; the UI cannot change them.",
        "ui.loading_models": "Loading the 15 J2 models and checking the recipe...",
        "ui.scanning": "Scanning data...",
        "ui.file_n": "File {i}/{n}", "ui.done": "done",
        "ui.clean": "Clean",
        "ui.verdict": "Verdict", "ui.true_label": "True label", "ui.none": "none", "ui.label": "label",
        "ui.badge_correct": "Matches true label", "ui.badge_wrong": "Does not match true label",
        "ui.badge_uncertain": "Declined to decide", "ui.badge_unlabelled": "No label",
        "ui.windows_segments": "{w} windows, {s} segments",
        "ui.gauge_note": "Combined softmax score, not the probability of being right. Mark = 0.5 threshold.",
        "ui.tab_signal": "Signal", "ui.tab_cwt": "CWT image", "ui.tab_model": "Models",
        "ui.tab_time": "Over time", "ui.tab_envelope": "Envelope",
        "ui.before_noise": "Before adding noise", "ui.after_noise": "After adding noise (model input)",
        "ui.cwt_caption": "Window {i} (0.17 s) · vertical axis 5400 → 50 Hz",
        "ui.cwt_note": "Morlet CWT, 128 log scales, jet colormap, 224×224, exactly as in training.",
        "ui.model_note": "Unseen bearing: each backbone = mean of 5 folds. OOF: only the fold that never trained on "
                         "this bearing.",
        "ui.envelope_note": "Physics check, independent of the models. A peak counts at ≥ 6 dB above background; "
                            "harmonics overlapping a shaft harmonic (±3% of k×fr) are ignored.",
        "ui.unseen_short": "Unseen", "ui.unseen_tag": "unseen",
        "ui.n_files": "{n} files", "ui.n_correct": "{k}/{n} correct",
        "ui.n_uncertain_wrong": "{u} uncertain · {w} wrong",
        "ui.run_summary": "Run summary",
        "ui.no_pooling": "The two kinds answer different questions; do not add them up.",
        "ui.j2_models": "J2 models", "ui.on": "on", "ui.off": "off", "ui.no_models": "No models loaded",
        "ui.file_title": "Diagnose from file",
        "ui.file_sub": "Vibration signal → CWT image + 58 physics features → 3 backbones × 5 folds → "
                       "10-window vote → envelope check",
        "ui.load_failed": "Could not load the models:",
        "ui.tab_dataset": "Dataset files", "ui.tab_rig": "608 rig file",
        "ui.scan_error": "Data scan error",
        "ui.step_source": "Source", "ui.step_config": "Settings", "ui.step_run": "Diagnose", "ui.step_result": "Results",
        "ui.pipe_signal": "Signal", "ui.pipe_cwt": "CWT image", "ui.pipe_model": "Model", "ui.pipe_envelope": "Envelope", "ui.pipe_verdict": "Verdict",
        "ui.catalog_counts": "{u} unseen-bearing files · {o} OOF files · {l} locked files",
        "ui.bearing_kind": "Bearing type",
        "ui.kind_unseen": "Unseen bearings (HUST, old test set)",
        "ui.kind_oof": "OOF (CV bearings, fold model that never trained on them)",
        "ui.datasets": "Datasets", "ui.classes": "Classes (true label)",
        "ui.pick_mode": "Selection", "ui.pick_random": "Random, one file per class", "ui.pick_manual": "Pick one file",
        "ui.pick_seed": "File selection seed", "ui.no_files": "No files.", "ui.file": "File",
        "ui.add_noise": "Add environmental noise",
        "ui.no_noise_dir": "No valid noise folder in Paths.",
        "ui.max_segments": "Max segments (0 = whole file)",
        "ui.seconds_per_file": "≈ {s:.1f} s of signal per file", "ui.whole_file": "Whole file",
        "ui.fixed_params": "Fixed in code: confidence threshold 0.5 · envelope peak 6 dB · ±3% · noise seed 42.",
        "ui.run": "Diagnose", "ui.clear": "Clear results",
        "ui.locked_files": "{n} locked files (trained on in every fold)",
        "ui.rig_geometry": "Verified 608 geometry: {n} balls, d = {d} mm, D = {D} mm.",
        "ui.rig_locked": "The 608 rig is locked.",
        "ui.rig_wav": "Piezo WAV", "ui.rig_json": "Matching JSON (v3 JSON with fs, rpm, label, or thong_tin.json from the rig web)",
        "ui.rig_run": "Diagnose rig file",
        "ui.help_snr": "Mixes environmental noise (130-file pool: NOISEX-92 / Noise15 / Nonspeech) into the signal at "
                       "the chosen SNR. Lower SNR = stronger noise; 0 dB = noise as strong as the signal. Same "
                       "function and seed 42 as the test store.",
        "ui.help_seg": "One segment = 10 windows of 2048 samples (hop 1024) ≈ 0.94 s and gives one prediction (mean "
                       "softmax of 10 windows = vote10 scoring). 0 = whole file. Lower it on a slow CPU.",
        "ui.help_kind": "Unseen: no run trained on it (HUST, 13 old test bearings), diagnosed with 15 models, "
                        "reference ~.55. OOF: 55 CV bearings + Ottawa, only the 3 models of the fold that never "
                        "trained on that bearing, reference CV ~.80. Do not mix the two when reporting accuracy.",
        "ui.help_seed": "File selection seed: same seed + same filters + same folders = same files on every machine. "
                        "Does not affect the models. Not the noise seed (always 42). Fix it before the defense.",
        "ui.help_filter": "Filters the file list. Changing filters changes the picked files even with the same seed.",
        "ui.help_mode": "Random: one file per class from the seed, showing files are not hand-picked. "
                        "Pick one file: inspect a specific file.",
        "ui.live_title": "Live from the 608 rig", "ui.locked": "Locked",
        "ui.live_body": "<b>Two things are needed before this page opens:</b><ol>"
                        "<li>The ESP32 serial packet format (baud, sample framing, number type, real fs). The rig "
                        "documentation does not specify it, so it is not guessed.</li><li><code>rig_608.json</code> "
                        "with the real ball count, d and D of the 608 bearing and <code>\"verified\": true</code>."
                        "</li></ol>Meanwhile: record WAV + JSON with the rig script and use the <b>From file</b> page.",
        "ui.official_title": "Official results",
        "ui.official_sub": "Scored numbers, read from official_results.json, not recomputed",
        "ui.chip_main_models": "3 main models", "ui.chip_hust_once": "HUST scored once",
        "ui.not_found": "Not found: {path}",
        "ui.kpi_cv": "CV OOF · 55 bearings", "ui.kpi_cv_sub": "new bearings, same rigs",
        "ui.kpi_hust_f1": "HUST · macro-F1 vote10", "ui.kpi_hust_acc": "HUST · accuracy",
        "ui.kpi_hust_sub": "a completely different rig",
        "ui.range_of_3": "range of the 3 models · {s}",
        "ui.chance": "4-class chance level = {v}.",
        "ui.chance_line": "chance 0.25",
        "ui.fig_backbones": "The 3 J2 backbones are almost equal (gap < 0.02)",
        "ui.fig_recall": "Per-class recall on HUST (EfficientNet-B0)",
        "ui.fig_folds": "CV vote10 per fold: folds differ more than models do",
        "ui.j0_bar": "J0 (no Ottawa)", "ui.j2_bar": "J2 (with Ottawa)",
        "ui.fig_ottawa": "Adding data from another rig helps transfer",
        "ui.limitations": "Limitations",
    },
    "vi": {
        "view.clean": "sạch",
        "view.snr_noise": "SNR {snr:g} dB, nhiễu {noise}",
        "view.signal_title": "Tín hiệu 12 kHz đưa vào model ({label}), {sec:.2f} s đầu",
        "view.time_s": "thời gian (s)",
        "view.all_models": "Gộp 3 model",
        "view.combined": "Gộp",
        "view.threshold": "ngưỡng 0,5",
        "view.probs_title": "Xác suất 4 lớp (điểm softmax trung bình)",
        "view.segment": "đoạn",
        "view.segments_title": "Dự đoán theo thời gian, mỗi cột = 1 đoạn {vote} cửa sổ ≈ 0,94 s (gộp model)",
        "view.envelope": "phổ bao",
        "view.envelope_title": "Phổ đường bao {lo:.0f}–{hi:.0f} Hz, fr = {fr:.2f} Hz "
                               "(nét chấm = bậc trùng hài trục, bị bỏ)",
        "view.env_col0": "lỗi", "view.env_col1": "tần số (Hz)", "view.env_col2": "đỉnh/nền (dB)",
        "view.env_col3": "bậc bị bỏ", "view.env_col4": "có đỉnh (≥ 6 dB)",
        "view.shaft_overlap": "trùng hài trục",
        "view.yes": "có", "view.no": "không",
        "view.png_title": "{name} · nhãn thật: {label} · kết luận: {verdict} ({conf:.2f})",
        "view.png_signal": "Tín hiệu 12 kHz (1 s đầu)",
        "view.png_cwt": "Ảnh CWT cửa sổ 1",
        "view.png_probs": "Xác suất 4 lớp theo model",
        "view.png_segments": "Theo đoạn 0,94 s",
        "view.png_envelope": "Phổ đường bao (nét chấm = trùng hài trục)",

        "ui.brand": "AIP491 · Vòng bi",
        "ui.brand_sub": "Chẩn đoán lỗi bằng CWT + vật lý",
        "ui.page_file": "Từ file", "ui.page_live": "Trực tiếp", "ui.page_official": "Kết quả tổng hợp",
        "ui.models_ready": "Thư mục model sẵn sàng", "ui.models_missing": "Chưa thấy thư mục model",
        "ui.still": "Chế độ trình chiếu (tắt hiệu ứng)",
        "ui.still_help": "Tắt mọi animation, phòng khi máy chiếu hoặc laptop yếu.",
        "ui.paths": "Đường dẫn",
        "ui.path_models": "Thư mục 15 run J2 (chứa các best.pt)",
        "ui.path_hust": "HUST (thư mục .mat)",
        "ui.path_ottawa": "Ottawa (thư mục .mat, chỉ dùng ở chế độ OOF)",
        "ui.path_cwru": "CWRU (.npz)", "ui.path_mfpt": "MFPT", "ui.path_pu": "PU",
        "ui.path_noise": "Nhiễu (Noises-master)",
        "ui.path_rig_geometry": "Hình học 608 (rig_608.json)",
        "ui.path_official": "Số chính thức (official_results.json)",
        "ui.save_paths": "Lưu đường dẫn", "ui.saved": "Đã lưu demo_config.json",
        "ui.fixed_note": "Model, ngưỡng và luật kết luận cố định trong code; giao diện không chỉnh được.",
        "ui.loading_models": "Đang nạp 15 model J2 và kiểm công thức...",
        "ui.scanning": "Đang quét dữ liệu...",
        "ui.file_n": "File {i}/{n}", "ui.done": "xong",
        "ui.clean": "Sạch",
        "ui.verdict": "Kết luận", "ui.true_label": "Nhãn thật", "ui.none": "không có", "ui.label": "nhãn",
        "ui.badge_correct": "Khớp nhãn thật", "ui.badge_wrong": "Không khớp nhãn thật",
        "ui.badge_uncertain": "Từ chối kết luận", "ui.badge_unlabelled": "Không có nhãn",
        "ui.windows_segments": "{w} cửa sổ, {s} đoạn",
        "ui.gauge_note": "Điểm softmax gộp, không phải xác suất đúng. Vạch = ngưỡng 0,5.",
        "ui.tab_signal": "Tín hiệu", "ui.tab_cwt": "Ảnh CWT", "ui.tab_model": "Model",
        "ui.tab_time": "Theo thời gian", "ui.tab_envelope": "Phổ bao",
        "ui.before_noise": "Trước khi đè nhiễu", "ui.after_noise": "Sau khi đè nhiễu (đưa vào model)",
        "ui.cwt_caption": "Cửa sổ {i} (0,17 s) · trục dọc 5400 → 50 Hz",
        "ui.cwt_note": "Ảnh CWT Morlet 128 thang log, colormap jet, 224×224, đúng như lúc train.",
        "ui.model_note": "Vòng bi lạ: mỗi backbone = trung bình 5 fold. OOF: chỉ model của fold chưa train vòng bi này.",
        "ui.envelope_note": "Kiểm tra vật lý, độc lập với model. Có đỉnh khi ≥ 6 dB so với nền; bậc trùng hài trục "
                            "(±3% của k×fr) không tính.",
        "ui.unseen_short": "Vòng bi lạ", "ui.unseen_tag": "lạ",
        "ui.n_files": "{n} file", "ui.n_correct": "{k}/{n} đúng",
        "ui.n_uncertain_wrong": "{u} không chắc chắn · {w} sai",
        "ui.run_summary": "Tổng kết lần chạy",
        "ui.no_pooling": "Hai loại trả lời hai câu hỏi khác nhau, không cộng gộp.",
        "ui.j2_models": "model J2", "ui.on": "bật", "ui.off": "tắt", "ui.no_models": "Chưa nạp model",
        "ui.file_title": "Chẩn đoán từ file",
        "ui.file_sub": "Tín hiệu rung → ảnh CWT + 58 đặc trưng vật lý → 3 backbone × 5 fold → vote 10 cửa sổ → "
                       "kiểm tra phổ bao",
        "ui.load_failed": "Chưa nạp được model:",
        "ui.tab_dataset": "File bộ dữ liệu", "ui.tab_rig": "File giàn 608",
        "ui.scan_error": "Lỗi quét dữ liệu",
        "ui.step_source": "Nguồn", "ui.step_config": "Cấu hình", "ui.step_run": "Chẩn đoán", "ui.step_result": "Kết quả",
        "ui.pipe_signal": "Tín hiệu", "ui.pipe_cwt": "Ảnh CWT", "ui.pipe_model": "Model", "ui.pipe_envelope": "Phổ bao", "ui.pipe_verdict": "Kết luận",
        "ui.catalog_counts": "{u} file vòng bi lạ · {o} file OOF · {l} file bị khóa",
        "ui.bearing_kind": "Loại vòng bi",
        "ui.kind_unseen": "Vòng bi lạ (HUST, test cũ)",
        "ui.kind_oof": "OOF (vòng bi CV, model fold chưa train)",
        "ui.datasets": "Bộ dữ liệu", "ui.classes": "Lớp (nhãn thật)",
        "ui.pick_mode": "Cách chọn", "ui.pick_random": "Bốc ngẫu nhiên mỗi lớp 1 file", "ui.pick_manual": "Chọn tay 1 file",
        "ui.pick_seed": "Seed bốc file", "ui.no_files": "Không có file.", "ui.file": "File",
        "ui.add_noise": "Đè nhiễu môi trường",
        "ui.no_noise_dir": "Chưa có thư mục nhiễu hợp lệ trong Đường dẫn.",
        "ui.max_segments": "Số đoạn tối đa (0 = cả file)",
        "ui.seconds_per_file": "≈ {s:.1f} s tín hiệu mỗi file", "ui.whole_file": "Cả file",
        "ui.fixed_params": "Cố định trong code: ngưỡng tin cậy 0,5 · đỉnh phổ bao 6 dB · ±3% · seed nhiễu 42.",
        "ui.run": "Chẩn đoán", "ui.clear": "Xóa kết quả",
        "ui.locked_files": "{n} file bị khóa (đã train ở mọi fold)",
        "ui.rig_geometry": "Hình học 608 đã xác minh: {n} bi, d = {d} mm, D = {D} mm.",
        "ui.rig_locked": "Giàn 608 đang khóa.",
        "ui.rig_wav": "WAV piezo", "ui.rig_json": "JSON đi kèm (JSON v3 có fs, rpm, label, hoặc thong_tin.json của web giàn)",
        "ui.rig_run": "Chẩn đoán file giàn",
        "ui.help_snr": "Trộn nhiễu môi trường (bể 130 file NOISEX-92 / Noise15 / Nonspeech) vào tín hiệu theo SNR. "
                       "SNR càng thấp nhiễu càng mạnh; 0 dB = nhiễu mạnh bằng tín hiệu. Cùng hàm và seed 42 như kho test.",
        "ui.help_seg": "Mỗi đoạn = 10 cửa sổ 2048 mẫu (bước 1024) ≈ 0,94 s, cho 1 dự đoán (trung bình softmax 10 cửa sổ "
                       "= cách chấm vote10). 0 = cả file. CPU chậm thì giảm.",
        "ui.help_kind": "Vòng bi lạ: không run nào train (HUST, 13 vòng bi test cũ), chẩn đoán bằng 15 model, tham chiếu "
                        "~.55. OOF: 55 vòng bi CV + Ottawa, chỉ dùng 3 model của fold chưa train vòng bi đó, tham chiếu "
                        "CV ~.80. Không trộn 2 loại khi báo tỉ lệ đúng.",
        "ui.help_seed": "Seed bốc file: cùng seed + cùng bộ lọc + cùng thư mục = cùng file trên mọi máy. Không ảnh hưởng "
                        "model. Khác seed nhiễu (luôn 42). Chốt trước buổi bảo vệ.",
        "ui.help_filter": "Lọc danh sách file. Đổi bộ lọc thì file bốc ra cũng đổi dù giữ seed.",
        "ui.help_mode": "Bốc ngẫu nhiên: mỗi lớp 1 file theo seed, chứng minh không chọn file đẹp. Chọn tay: xem 1 file "
                        "cụ thể.",
        "ui.live_title": "Trực tiếp từ giàn 608", "ui.locked": "Đang khóa",
        "ui.live_body": "<b>Cần 2 thứ trước khi mở trang này:</b><ol>"
                        "<li>Định dạng gói serial của ESP32 (baud, cách đóng khung mẫu, kiểu số, fs thật). Tài liệu giàn "
                        "chưa ghi, nên không tự đặt.</li><li><code>rig_608.json</code> với số bi, d, D thật của vòng bi "
                        "608 và <code>\"verified\": true</code>.</li></ol>Trong lúc chờ: ghi file WAV + JSON bằng script "
                        "của giàn rồi dùng trang <b>Từ file</b>.",
        "ui.official_title": "Kết quả tổng hợp",
        "ui.official_sub": "Số chính thức đã chấm, đọc từ official_results.json, không tính lại",
        "ui.chip_main_models": "3 model chính", "ui.chip_hust_once": "HUST chấm 1 lần",
        "ui.not_found": "Không thấy {path}",
        "ui.kpi_cv": "CV OOF · 55 vòng bi", "ui.kpi_cv_sub": "vòng bi mới, cùng giàn",
        "ui.kpi_hust_f1": "HUST · macro-F1 vote10", "ui.kpi_hust_acc": "HUST · accuracy",
        "ui.kpi_hust_sub": "giàn hoàn toàn khác",
        "ui.range_of_3": "khoảng của 3 model · {s}",
        "ui.chance": "Mức may rủi 4 lớp = {v}.",
        "ui.chance_line": "may rủi 0,25",
        "ui.fig_backbones": "3 backbone J2 gần như ngang nhau (chênh < 0,02)",
        "ui.fig_recall": "Recall từng lớp trên HUST (EfficientNet-B0)",
        "ui.fig_folds": "CV vote10 từng fold: chênh giữa các fold lớn hơn chênh giữa các model",
        "ui.j0_bar": "J0 (không Ottawa)", "ui.j2_bar": "J2 (thêm Ottawa)",
        "ui.fig_ottawa": "Thêm dữ liệu giàn khác giúp chuyển giàn",
        "ui.limitations": "Giới hạn",
    },
}
for _lang in LANGS:
    TEXT[_lang].update(UI[_lang])


def t(key: str, lang: str = "en", /, **kw) -> str:
    """Look up a string; unknown keys are returned as-is, so plain text also works."""
    s = TEXT.get(lang, TEXT["en"]).get(key) or TEXT["en"].get(key) or key
    return s.format(**kw) if kw else s


def class_name(c: str, lang: str = "en") -> str:
    return CLASS_NAMES.get(lang, CLASS_NAMES["en"]).get(c, c)


class Msg:
    """A message key plus its arguments, rendered later in the chosen language."""

    def __init__(self, key: str, /, **kw):
        self.key, self.kw = key, kw

    def text(self, lang: str = "en") -> str:
        return t(self.key, lang, **self.kw)

    def __str__(self) -> str:
        return self.text("en")

    def __repr__(self) -> str:
        return f"Msg({self.key!r}, {self.kw!r})"


class DemoError(RuntimeError):
    """Raised by a safety lock; the message is shown to the user as is."""

    def __init__(self, key: str, /, **kw):
        self.msg = Msg(key, **kw)
        super().__init__(str(self.msg))

    def text(self, lang: str = "en") -> str:
        return self.msg.text(lang)


# Optional adapted-model mode (adapted_bank.py, web_demo.py rig tab). Extension, not the official result.
ADAPT = {
    "en": {
        "err.adapted_missing": "{name} not found: run adapt_rig.py first. It saves an adapted model only if a level "
                               "was helpful in both splits.",
        "err.adapted_bad": "{name} is not an adapted model saved by adapt_rig.py",
        "err.adapted_base": "{run} differs from the run adapt_rig.py adapted: the adapted model cannot be used",
        "err.adapted_rig_only": "The adapted model is for 608 rig recordings only",
        "err.adapted_name": "{name}: the name must be <label>_b<id>_lap<n>_<rpm>rpm_piezo to know the bearing",
        "err.adapted_seen": "Bearing {bearing} was used to adapt the model (or is not in the split). "
                            "The adapted model may only diagnose bearings {ok}.",
        "ui.path_adapted": "Adapted model (adapted_model.pt, optional)",
        "ui.adapted_toggle": "Use the model adapted to the rig (extension)",
        "ui.adapted_help": "J2 adapted on rig bearings b01 b03 b05 b07 by adapt_rig.py. Allowed only for the other "
                           "bearings. The official rig result is the zero-shot model.",
        "ui.adapted_banner": "Adapted model ({method}), not the official zero-shot result. Adapted on {seen}; "
                             "measured gain over zero-shot: split A {a:+.3f}, split B {b:+.3f} macro-F1.",
    },
    "vi": {
        "err.adapted_missing": "Không thấy {name}: chạy adapt_rig.py trước. Script chỉ lưu model đã thích nghi khi "
                               "có mức \"có ích\" ở cả hai chiều.",
        "err.adapted_bad": "{name} không phải model thích nghi do adapt_rig.py lưu",
        "err.adapted_base": "{run} khác run mà adapt_rig.py đã thích nghi: không dùng được model thích nghi",
        "err.adapted_rig_only": "Model thích nghi chỉ dùng cho bản thu giàn 608",
        "err.adapted_name": "{name}: tên phải dạng <lớp>_b<id>_lap<n>_<rpm>rpm_piezo để biết vòng bi",
        "err.adapted_seen": "Vòng bi {bearing} đã dùng để mồi model (hoặc không thuộc phép chia). "
                            "Model thích nghi chỉ được chẩn đoán vòng bi {ok}.",
        "ui.path_adapted": "Model đã thích nghi (adapted_model.pt, tùy chọn)",
        "ui.adapted_toggle": "Dùng model đã thích nghi với giàn (mở rộng)",
        "ui.adapted_help": "J2 được adapt_rig.py thích nghi trên vòng bi b01 b03 b05 b07. Chỉ được dùng cho các vòng "
                           "bi còn lại. Kết quả chính thức trên giàn là model zero-shot.",
        "ui.adapted_banner": "Model đã thích nghi ({method}), không phải kết quả zero-shot chính thức. Đã mồi trên "
                             "{seen}; mức tăng đo được so với zero-shot: chiều A {a:+.3f}, chiều B {b:+.3f} macro-F1.",
    },
}
for _lang in LANGS:
    TEXT[_lang].update(ADAPT[_lang])


# 608 rig: export folders of the rig team's web_giam_sat.py and the live page (rig_io.py, rig_live.py).
RIG = {
    "en": {
        "warn.rig_rpm_band": "Shaft speed {rpm:g} rpm is outside the protocol band {lo:g}-{hi:g} rpm (+-1%). "
                             "The models were trained at 1730-1797 rpm; check the IR sensor and the motor knob.",
        "warn.rig_rpm_drift": "rpm drifted {d:.1%} during the recording ({lo:g}-{hi:g}); the protocol records again "
                              "above 1%.",
        "warn.rig_lost": "Lost packets: piezo {p}, mic {m}, rpm {r} (rig web export: since it connected; Live page: in "
                         "this clip). Each lost piezo packet is a 12.8 ms gap closed up in the signal, which distorts "
                         "it: with many gaps the diagnosis is not reliable.",
        "warn.rig_no_label": "Label '{raw}' is not one of normal/outer/inner/ball: diagnosed without a true label.",
        "warn.rig_dropout": "{frac:.2%} of piezo samples are bad (0 V, rail or broken value; longest {ms:g} ms): "
                            "probably a loose wire. They are kept in scoring (locked protocol); check the "
                            "breadboard and record again.",
        "ui.path_rig_exports": "Rig web export folder (optional)",
        "ui.rig_input": "Input",
        "ui.rig_in_upload": "Upload WAV + JSON", "ui.rig_in_folder": "Rig web export folder",
        "ui.rig_folder": "Folder with the rig web exports (or one export folder)",
        "ui.rig_folder_help": "Folders made by web_giam_sat.py: <label>_<bearing>_cat10s|toanbo_<time>_<rpm>rpm/ "
                              "with piezo.wav and thong_tin.json. Only piezo.wav is diagnosed; the anh_cwt images "
                              "in the folder use another CWT and are not read.",
        "ui.rig_pick": "Recording", "ui.rig_none_found": "No export folder (piezo.wav + thong_tin.json) here.",
        "ui.rig_found": "{n} recordings found.",
        "ui.rig_meta": "fs {fs} Hz · {rpm} rpm (min {lo}, max {hi}) · label {label} · bearing {bearing}",
        "ui.live_sub": "Piezo + mic + IR → ESP32 → USB serial 2,000,000 baud → laptop",
        "ui.live_source": "Source", "ui.live_port": "COM port", "ui.live_sim": "Simulator (no ESP32)",
        "ui.live_sim_fault": "Simulated bearing", "ui.live_refresh": "Refresh ports",
        "ui.live_no_ports": "No COM port found. Plug in the ESP32 (driver CH340) and refresh.",
        "ui.live_no_pyserial": "pyserial is missing: pip install pyserial",
        "ui.live_connect": "Connect", "ui.live_disconnect": "Disconnect",
        "ui.live_close_other": "Close the rig team's web/scripts first: a COM port can be opened by one program.",
        "ui.live_off": "Not connected", "ui.live_on": "Connected: {port}", "ui.live_sim_on": "Simulator: {fault}",
        "ui.live_error": "The reader stopped: {e}",
        "ui.live_rpm": "Shaft speed", "ui.live_in_band": "in band", "ui.live_low": "too low, turn up",
        "ui.live_high": "too high, turn down", "ui.live_stopped": "stopped",
        "ui.live_packets": "Packets piezo {p} · mic {m} · rpm {r} · lost {lp}/{lm}/{lr} ({pct:.1%})",
        "ui.live_wave": "Piezo (V), last 0.25 s", "ui.live_mic": "Mic, last 0.25 s", "ui.live_rpm_plot": "rpm, last 60 s",
        "ui.live_label": "True label (optional, only to show correct/wrong)",
        "ui.live_fs": "Piezo fs used (Hz)",
        "ui.live_fs_help": "20,000.0 Hz from the ESP32 timer (29/11/2026). Change it only after the PC-side check "
                           "check_recordings.py --fs-file ... --stopwatch-s ...",
        "ui.live_diag": "Diagnose the last 10 s",
        "ui.live_need": "Needs 10 s of continuous spinning data (now {s:.1f} s).",
        "ui.live_note": "Demo only, zero-shot J2 (15 models + envelope check). The official rig result is "
                        "score_rig.py on the recorded files.",
        "ui.live_save": "Save this 10 s clip", "ui.live_clip": "Clip {name}: {rpm:g} rpm",
    },
    "vi": {
        "warn.rig_rpm_band": "Tốc độ trục {rpm:g} rpm nằm ngoài dải giao thức {lo:g}-{hi:g} rpm (±1%). Model "
                             "được train ở 1730-1797 rpm; kiểm tra cảm biến IR và núm vặn motor.",
        "warn.rig_rpm_drift": "rpm trôi {d:.1%} trong lúc thu ({lo:g}-{hi:g}); giao thức yêu cầu thu lại khi quá 1%.",
        "warn.rig_lost": "Gói mất: piezo {p}, mic {m}, rpm {r} (bản xuất web giàn: tính từ lúc kết nối; trang Trực "
                         "tiếp: trong đoạn này). Mỗi gói piezo mất là một khoảng hở 12,8 ms bị nối liền, làm méo tín "
                         "hiệu: mất nhiều thì kết quả chẩn đoán không đáng tin.",
        "warn.rig_no_label": "Nhãn '{raw}' không thuộc normal/outer/inner/ball: chẩn đoán không có nhãn thật.",
        "warn.rig_dropout": "{frac:.2%} mẫu piezo bị lỗi (0 V, chạm trần hoặc giá trị hỏng; dài nhất {ms:g} ms): "
                            "nghi dây lỏng. Vẫn giữ khi chấm (giao thức đã khóa); kiểm tra breadboard rồi thu lại.",
        "ui.path_rig_exports": "Thư mục xuất của web giàn (tùy chọn)",
        "ui.rig_input": "Nguồn vào",
        "ui.rig_in_upload": "Tải WAV + JSON", "ui.rig_in_folder": "Thư mục xuất của web giàn",
        "ui.rig_folder": "Thư mục chứa các bản xuất của web giàn (hoặc 1 thư mục xuất)",
        "ui.rig_folder_help": "Thư mục do web_giam_sat.py tạo: <nhãn>_<vòng bi>_cat10s|toanbo_<thời gian>_<rpm>rpm/ "
                              "có piezo.wav và thong_tin.json. Chỉ chẩn đoán piezo.wav; ảnh anh_cwt trong thư mục "
                              "dùng CWT khác nên không đọc.",
        "ui.rig_pick": "Bản thu", "ui.rig_none_found": "Không có thư mục xuất (piezo.wav + thong_tin.json) ở đây.",
        "ui.rig_found": "Tìm thấy {n} bản thu.",
        "ui.rig_meta": "fs {fs} Hz · {rpm} rpm (min {lo}, max {hi}) · nhãn {label} · vòng bi {bearing}",
        "ui.live_sub": "Piezo + mic + IR → ESP32 → USB serial 2.000.000 baud → laptop",
        "ui.live_source": "Nguồn", "ui.live_port": "Cổng COM", "ui.live_sim": "Giả lập (không cần ESP32)",
        "ui.live_sim_fault": "Vòng bi giả lập", "ui.live_refresh": "Quét lại cổng",
        "ui.live_no_ports": "Không thấy cổng COM. Cắm ESP32 (driver CH340) rồi quét lại.",
        "ui.live_no_pyserial": "Thiếu pyserial: pip install pyserial",
        "ui.live_connect": "Kết nối", "ui.live_disconnect": "Ngắt kết nối",
        "ui.live_close_other": "Tắt web/script của nhóm giàn trước: mỗi cổng COM chỉ một chương trình mở được.",
        "ui.live_off": "Chưa kết nối", "ui.live_on": "Đã kết nối: {port}", "ui.live_sim_on": "Giả lập: {fault}",
        "ui.live_error": "Luồng đọc đã dừng: {e}",
        "ui.live_rpm": "Tốc độ trục", "ui.live_in_band": "đúng dải", "ui.live_low": "thấp, vặn tăng",
        "ui.live_high": "cao, vặn giảm", "ui.live_stopped": "đứng yên",
        "ui.live_packets": "Gói piezo {p} · mic {m} · rpm {r} · mất {lp}/{lm}/{lr} ({pct:.1%})",
        "ui.live_wave": "Piezo (V), 0,25 s gần nhất", "ui.live_mic": "Mic, 0,25 s gần nhất",
        "ui.live_rpm_plot": "rpm, 60 s gần nhất",
        "ui.live_label": "Nhãn thật (tùy chọn, chỉ để hiện đúng/sai)",
        "ui.live_fs": "fs piezo dùng để chấm (Hz)",
        "ui.live_fs_help": "20.000,0 Hz theo bộ đếm ESP32 (29/11/2026). Chỉ đổi sau khi kiểm tra phía máy tính bằng "
                           "check_recordings.py --fs-file ... --stopwatch-s ...",
        "ui.live_diag": "Chẩn đoán 10 s gần nhất",
        "ui.live_need": "Cần 10 s quay liên tục (hiện có {s:.1f} s).",
        "ui.live_note": "Chỉ để trình diễn, J2 zero-shot (15 model + kiểm tra phổ bao). Kết quả chính thức trên giàn "
                        "là score_rig.py trên các file đã thu.",
        "ui.live_save": "Lưu đoạn 10 s này", "ui.live_clip": "Đoạn {name}: {rpm:g} rpm",
    },
}
for _lang in LANGS:
    TEXT[_lang].update(RIG[_lang])
