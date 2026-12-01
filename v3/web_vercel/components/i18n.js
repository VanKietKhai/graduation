"use client";
import { createContext, useContext } from "react";

export const LANGS = ["vi", "en"];
export const LangContext = createContext("vi");
export const useLang = () => useContext(LangContext);

// Pick the current language from a {en, vi} value; plain strings pass through.
export const pick = (v, lang) => (v && typeof v === "object" && !Array.isArray(v) ? v[lang] ?? v.en : v);

const CLASS = {
  en: { normal: "healthy (normal)", outer: "outer-race fault", inner: "inner-race fault", ball: "ball fault", uncertain: "uncertain" },
  vi: { normal: "lành (normal)", outer: "lỗi vòng ngoài", inner: "lỗi vòng trong", ball: "lỗi bi", uncertain: "không chắc chắn" },
};
export const className = (c, lang) => CLASS[lang][c] || c;

export const T = {
  en: {
    brand: "AIP491 · Bearing diagnosis",
    nav: { pipeline: "Pipeline", results: "Results", examples: "Examples", limits: "Limitations", sources: "Data sources" },
    eyebrow: "AIP491 project",
    h1a: "Bearing fault diagnosis with ", h1b: "CWT images and physics features",
    lead: "4 classes: healthy, outer-race fault, inner-race fault, ball fault. The models are evaluated on bearings they never saw "
      + "and on a completely different test rig. Every number below is an already scored result, nothing is recomputed on this page.",
    sampleA: "SAMPLE DATA: the examples below come from fake models, for UI testing only. Run",
    sampleB: "with the 15 real models and rebuild before sharing.",
    kpis: [
      ["CV OOF · new bearing, same rig", "55 CWRU/MFPT/PU bearings, each scored by a model that never trained on it"],
      ["HUST · macro-F1 (vote10)", "a completely different rig, scored once"],
      ["HUST · accuracy", "a completely different rig"],
    ],
    kpiRange: "range of the 3 models",
    pipeEyebrow: "How it works", pipeH: "From vibration signal to verdict",
    pipe: [
      ["Vibration signal", "Resampled to 12 kHz, cut into 2048-sample windows (hop 1024), normalised."],
      ["CWT image + physics", "224×224 Morlet image and 58 physics features at the fault frequencies (BPFO, BPFI, BSF)."],
      ["3 backbones × 5 folds", "EfficientNet-B0, ResNet18, ConvNeXt-Tiny, 5 bearing-fold models each."],
      ["10-window vote", "Mean softmax of 10 consecutive windows (≈ 0.94 s) for one prediction."],
      ["Envelope check", "Envelope spectrum 1000–5400 Hz checks for conflicts: no verdict when it points to a different fault than the model."],
    ],
    pipeNote: "The envelope only checks for conflicts: a peak at the predicted fault does not prove the model right. Confidence below 0.5 "
      + "or a conflict with the envelope → \"uncertain\". Thresholds were fixed in advance, not tuned on results.",
    resEyebrow: "Official results", resH: "Good on new bearings of the same rig, lower on a different rig",
    resLead: "All 3 backbones are main models and nearly equal. The gap between CV (~0.80) and HUST (~0.55) is the domain shift "
      + "problem this project points out.",
    barsTitle: "3 J2 backbones per metric", chance: "chance level 0.25",
    recallTitle: "Per-class recall on HUST (EfficientNet-B0)",
    recallNote: "The ball class is almost never recognised on the new rig (0.02) with all 3 backbones.",
    heatTitle: "CV vote10 per fold: the spread across folds is larger than across models",
    ottawaTitle: "Data from another rig (Ottawa) helps transfer",
    ottawaJ0: "J0 (no Ottawa)", ottawaJ2: "J2 (+ Ottawa)", ottawaNote: "HUST macro-F1, EfficientNet-B0.",
    exEyebrow: "Precomputed examples", exH: "File by file, exactly like the laptop demo",
    exLead: "Files are drawn with a fixed seed, fixed before running. OOF = new bearing, same rig (the 3 models of the fold that "
      + "never trained on it); unseen = a different rig or bearing (15 models). The two are never added together.",
    limEyebrow: "Honesty", limH: "Known limitations",
    limPU: "On PU (6203 bearings) the fault frequencies coincide with shaft harmonics (BPFO ≈ 3.05 fr, 2BSF ≈ 3.99 fr, BPFI ≈ 4.95 fr), "
      + "so the envelope cannot check them; the verdict is marked \"no envelope evidence\" and comes from the model.",
    limConf: "\"Confidence\" is a softmax score, not a probability of being right. On unseen bearings a model can be wrong with a high score.",
    srcEyebrow: "Data sources", srcH: "Datasets and licences", srcCols: ["Dataset", "Licence"],
    srcTerms: "see the terms on the source page",
    srcNote: "The page only shows short, reduced signal snippets; it holds no raw data or models.",
    footer: (date, n, seed) => `AIP491 · Precomputed on ${date} · ${n} J2 models · noise seed ${seed}. `
      + "Live diagnosis runs on the laptop (Streamlit), not on this page.",
    langBtn: "Tiếng Việt",
    // Examples
    match: { correct: "Matches true label", wrong: "Does not match", uncertain: "No verdict", unlabelled: "No label" },
    nCorrect: (a, n) => `${a}/${n} correct`,
    nOther: (u, w) => `${u} uncertain · ${w} wrong`,
    fixedCfg: "Configuration fixed in advance", fixedList: "fixed file list",
    clean: "clean", maxSeg: (n) => `max ${n} segments`,
    verdict: "Verdict", trueLabel: "True label", none: "none",
    winSeg: (w, s) => `${w} windows, ${s} segments`,
    ringNote: "Combined softmax score, not a probability of being right. Mark = 0.5 threshold.",
    ringLabel: "softmax score",
    tabs: { model: "Models", time: "Over time", env: "Envelope", sig: "Signal", cwt: "CWT image" },
    combined: "Combined", thr: "threshold 0.5",
    modelNote: "Unseen bearing: each backbone = mean of 5 folds. OOF: only the model of the fold that never trained on this bearing.",
    timeNote: "Each bar = one 10-window segment ≈ 0.94 s, models combined.",
    envCols: ["Fault", "Frequency (Hz)", "Peak/floor (dB)", "Masked harmonics (shaft overlap)"],
    shaftOverlap: "overlaps shaft harmonics",
    envNote: (fr) => `Physics check, independent of the models. fr = ${fr} Hz. A peak counts at ≥ 6 dB; dotted = masked harmonic.`,
    sigNote: "Start of the 12 kHz signal fed to the models (reduced for display).",
    cwtAlt: (i) => `CWT image, window ${i}`,
    cwtNote: "Morlet CWT, 128 log scales 50–5400 Hz, jet, 224×224, exactly as in training. Each image = one 0.17 s window.",
    noData: "No data yet. Run", noDataB: "on the laptop.",
    allShown: (date, n) => `Every file of the run is shown, wrong ones included. Precomputed on ${date} with ${n} J2 models.`,
  },
  vi: {
    brand: "AIP491 · Chẩn đoán vòng bi",
    nav: { pipeline: "Pipeline", results: "Kết quả", examples: "Ví dụ", limits: "Giới hạn", sources: "Nguồn dữ liệu" },
    eyebrow: "Đồ án AIP491",
    h1a: "Chẩn đoán lỗi vòng bi bằng ", h1b: "ảnh CWT và đặc trưng vật lý",
    lead: "4 lớp: lành, lỗi vòng ngoài, lỗi vòng trong, lỗi bi. Mô hình được đánh giá trên vòng bi chưa từng thấy, "
      + "và trên một giàn thử hoàn toàn khác. Mọi con số dưới đây là kết quả đã chấm, không tính lại trên trang này.",
    sampleA: "DỮ LIỆU MẪU: các ví dụ bên dưới được tạo bằng model giả để thử giao diện. Chạy",
    sampleB: "với 15 model thật rồi build lại trước khi chia sẻ.",
    kpis: [
      ["CV OOF · vòng bi mới, cùng giàn", "55 vòng bi CWRU/MFPT/PU, mỗi vòng bi chấm bằng model chưa train nó"],
      ["HUST · macro-F1 (vote10)", "giàn hoàn toàn khác, chấm 1 lần"],
      ["HUST · accuracy", "giàn hoàn toàn khác"],
    ],
    kpiRange: "khoảng của 3 model",
    pipeEyebrow: "Cách hoạt động", pipeH: "Từ tín hiệu rung tới kết luận",
    pipe: [
      ["Tín hiệu rung", "Hạ về 12 kHz, cắt cửa sổ 2048 mẫu (bước 1024), chuẩn hóa."],
      ["Ảnh CWT + vật lý", "Ảnh Morlet 224×224 và 58 đặc trưng vật lý theo tần số lỗi (BPFO, BPFI, BSF)."],
      ["3 backbone × 5 fold", "EfficientNet-B0, ResNet18, ConvNeXt-Tiny, mỗi backbone 5 model theo fold vòng bi."],
      ["Vote 10 cửa sổ", "Trung bình softmax 10 cửa sổ liên tiếp (≈ 0,94 s) cho một dự đoán."],
      ["Kiểm tra phổ bao", "Phổ đường bao 1000–5400 Hz kiểm tra mâu thuẫn: từ chối kết luận khi phổ bao chỉ sang lỗi khác với model."],
    ],
    pipeNote: "Phổ bao chỉ dùng để kiểm tra mâu thuẫn: đỉnh khớp loại lỗi model nói không chứng minh model đúng. Độ tin cậy dưới 0,5 "
      + "hoặc mâu thuẫn với phổ bao → \"không chắc chắn\". Ngưỡng đặt trước, không chỉnh theo kết quả.",
    resEyebrow: "Kết quả chính thức", resH: "Tốt trên vòng bi mới cùng giàn, giảm khi sang giàn khác",
    resLead: "Cả 3 backbone là model chính và gần như ngang nhau. Khoảng cách giữa CV (~0,80) và HUST (~0,55) là "
      + "bài toán chuyển miền mà đề tài chỉ ra.",
    barsTitle: "3 backbone J2 theo từng thước đo", chance: "mức may rủi 0,25",
    recallTitle: "Recall từng lớp trên HUST (EfficientNet-B0)",
    recallNote: "Lớp bi gần như không nhận ra trên giàn mới (0,02) ở cả 3 backbone.",
    heatTitle: "CV vote10 từng fold: chênh giữa các fold lớn hơn chênh giữa các model",
    ottawaTitle: "Thêm dữ liệu giàn khác (Ottawa) giúp chuyển giàn",
    ottawaJ0: "J0 (không Ottawa)", ottawaJ2: "J2 (thêm Ottawa)", ottawaNote: "HUST macro-F1, EfficientNet-B0.",
    exEyebrow: "Ví dụ đã chạy sẵn", exH: "Từng file, đúng như demo trên laptop",
    exLead: "Các file được bốc theo seed cố định, chốt trước khi chạy. OOF = vòng bi mới nhưng cùng giàn (3 model "
      + "của fold chưa train nó); vòng bi lạ = giàn hoặc vòng bi khác hẳn (15 model). Hai loại không cộng gộp.",
    limEyebrow: "Trung thực", limH: "Giới hạn đã biết",
    limPU: "Trên bộ PU (vòng bi 6203), tần số lỗi trùng hài tần trục (BPFO ≈ 3,05 fr, 2BSF ≈ 3,99 fr, BPFI ≈ 4,95 fr), nên phổ bao "
      + "không kiểm chứng được; kết luận được ghi là \"không có bằng chứng phổ bao\" và dựa vào model.",
    limConf: "\"Độ tin cậy\" là điểm softmax, không phải xác suất đúng. Trên vòng bi lạ, model có thể sai với điểm cao.",
    srcEyebrow: "Nguồn dữ liệu", srcH: "Bộ dữ liệu và giấy phép", srcCols: ["Bộ dữ liệu", "Giấy phép"],
    srcTerms: "xem điều khoản trên trang nguồn",
    srcNote: "Trang chỉ hiển thị đoạn ngắn đã rút gọn của tín hiệu, không chứa dữ liệu gốc hay model.",
    footer: (date, n, seed) => `AIP491 · Kết quả chạy sẵn ngày ${date} · ${n} model J2 · seed nhiễu ${seed}. `
      + "Chẩn đoán trực tiếp chạy trên laptop (Streamlit), không chạy trên trang này.",
    langBtn: "English",
    match: { correct: "Khớp nhãn thật", wrong: "Không khớp", uncertain: "Từ chối kết luận", unlabelled: "Không có nhãn" },
    nCorrect: (a, n) => `${a}/${n} đúng`,
    nOther: (u, w) => `${u} không chắc chắn · ${w} sai`,
    fixedCfg: "Cấu hình chốt trước", fixedList: "danh sách cố định",
    clean: "sạch", maxSeg: (n) => `tối đa ${n} đoạn`,
    verdict: "Kết luận", trueLabel: "Nhãn thật", none: "không có",
    winSeg: (w, s) => `${w} cửa sổ, ${s} đoạn`,
    ringNote: "Điểm softmax gộp, không phải xác suất đúng. Vạch = ngưỡng 0,5.",
    ringLabel: "điểm softmax",
    tabs: { model: "Model", time: "Theo thời gian", env: "Phổ bao", sig: "Tín hiệu", cwt: "Ảnh CWT" },
    combined: "Gộp", thr: "ngưỡng 0,5",
    modelNote: "Vòng bi lạ: mỗi backbone = trung bình 5 fold. OOF: chỉ model của fold chưa train vòng bi này.",
    timeNote: "Mỗi cột = 1 đoạn 10 cửa sổ ≈ 0,94 s, gộp các model.",
    envCols: ["Lỗi", "Tần số (Hz)", "Đỉnh/nền (dB)", "Bậc bị bỏ (trùng hài trục)"],
    shaftOverlap: "trùng hài trục",
    envNote: (fr) => `Kiểm tra vật lý, độc lập với model. fr = ${fr} Hz. Có đỉnh khi ≥ 6 dB; nét chấm = bậc bị bỏ.`,
    sigNote: "Đoạn đầu của tín hiệu 12 kHz đưa vào model (đã rút gọn để hiển thị).",
    cwtAlt: (i) => `Ảnh CWT cửa sổ ${i}`,
    cwtNote: "Ảnh CWT Morlet 128 thang log 50–5400 Hz, jet, 224×224, đúng như lúc train. Mỗi ảnh = 1 cửa sổ 0,17 s.",
    noData: "Chưa có dữ liệu. Chạy", noDataB: "trên laptop.",
    allShown: (date, n) => `Tất cả file của lần chạy đều được hiển thị, kể cả file sai. Kết quả chạy sẵn ngày ${date} bằng ${n} model J2.`,
  },
};
