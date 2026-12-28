"""Chu de Gradio (mau, font, bo goc) + CSS + doan JS dat che do toi mac dinh."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

CSS = (Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")

# Che do toi mac dinh; mo http://127.0.0.1:7860/?__theme=light de bat dau o che do sang.
# JS_KHOI_DONG chay mot lan khi trang mo: dat window.VB gom cac ham chuyen dong (chep va chinh tu transitions.dev):
#   tabs sliding (16), file dropzone (51), number pop-in (02), error state shake (12). Khong goi mang, khong doc du lieu.
JS_KHOI_DONG = """
() => {
  const t = new URLSearchParams(window.location.search).get('__theme');
  if (t !== 'light') document.body.classList.add('dark');
  // man hinh hep: dong thanh ben luc dau de khong che ket qua (bam nut mui ten de mo lai)
  if (window.innerWidth < 900) {
    setTimeout(() => {
      const s = document.querySelector('.sidebar.open .toggle-button');
      if (s) s.click();
    }, 400);
  }

  const VB = window.VB = { soCu: '' };

  // ---- tabs sliding: mot vien thuoc truot toi tab dang chon
  VB.tabs = () => {
    const bar = document.querySelector('.sidebar [role="tablist"]');
    if (!bar) return false;
    let pill = bar.querySelector('.t-tabs-pill');
    if (!pill) { pill = document.createElement('span'); pill.className = 't-tabs-pill'; pill.setAttribute('aria-hidden', 'true'); bar.prepend(pill); }
    const dat = (animate) => {
      const tab = bar.querySelector('[role="tab"][aria-selected="true"]') || bar.querySelector('[role="tab"]');
      if (!tab || !tab.offsetWidth) return;
      if (!animate) { const cu = pill.style.transition; pill.style.transition = 'none';
        pill.style.transform = `translateX(${tab.offsetLeft - 3}px)`; pill.style.width = `${tab.offsetWidth}px`;
        void pill.offsetWidth; pill.style.transition = cu; }
      else { pill.style.transform = `translateX(${tab.offsetLeft - 3}px)`; pill.style.width = `${tab.offsetWidth}px`; }
    };
    if (!bar.dataset.vb) {
      bar.dataset.vb = '1';
      new MutationObserver(() => dat(true)).observe(bar, { subtree: true, attributes: true, attributeFilter: ['aria-selected'] });
      new ResizeObserver(() => dat(false)).observe(bar);
    }
    requestAnimationFrame(() => dat(false));
    return true;
  };
  const cho = setInterval(() => { if (VB.tabs()) clearInterval(cho); }, 250);
  setTimeout(() => clearInterval(cho), 15000);

  // ---- file dropzone: dat data-drag-over khi dang keo tep qua vung tai len
  const vung = (e) => e.target.closest && e.target.closest('.sidebar .upload-container');
  document.addEventListener('dragenter', (e) => { const z = vung(e); if (z) z.setAttribute('data-drag-over', ''); }, true);
  document.addEventListener('dragleave', (e) => { const z = vung(e); if (z && !z.contains(e.relatedTarget)) z.removeAttribute('data-drag-over'); }, true);
  document.addEventListener('drop', () => document.querySelectorAll('[data-drag-over]').forEach((z) => z.removeAttribute('data-drag-over')), true);

  // ---- number pop-in: chi cac chu so doi moi lat nhu trong trong
  VB.so = () => {
    const g = document.querySelector('.kl-tin .so.t-digit-group');
    if (!g) return;
    const str = g.dataset.so || g.textContent.trim(), cu = VB.soCu;
    let same = 0;
    while (same < cu.length && same < str.length && cu[same] === str[same]) same++;
    g.classList.remove('is-animating');
    g.replaceChildren();
    [...str].forEach((ch, i) => {
      const moi = document.createElement('span'); moi.className = 't-digit'; moi.textContent = ch;
      if (i < same || !/\\d/.test(ch)) { moi.dataset.same = ''; g.appendChild(moi); return; }
      const slot = document.createElement('span'); slot.className = 't-digit-slot';
      const tuCuoi = str.length - 1 - i;
      if (tuCuoi === 1) slot.dataset.stagger = '1'; else if (tuCuoi === 0) slot.dataset.stagger = '2';
      const c = cu[cu.length - (str.length - i)];
      if (c && /\\d/.test(c)) { const o = document.createElement('span'); o.className = 't-digit-old'; o.setAttribute('aria-hidden', 'true'); o.textContent = c; slot.appendChild(o); }
      slot.appendChild(moi); g.appendChild(slot);
    });
    g.setAttribute('aria-label', str + '%');
    VB.soCu = str;
    void g.offsetHeight;
    g.classList.add('is-animating');
  };

  // ---- error state shake: o nhap gay loi lac va vien do, tu tro lai sau 3 giay
  const O_LOI = [['tần số lấy mẫu', 'o-fs'], ['tốc độ quay', 'o-rpm'], ['tệp', 'o-tep'], ['chọn mẫu', 'o-mau']];
  VB.loi = () => {
    const the = document.querySelector('.tq-loi');
    if (!the) return;
    const chu = the.textContent.toLowerCase();
    const hit = O_LOI.find(([k]) => chu.includes(k));
    const o = hit && document.getElementById(hit[1]);
    if (!o) return;
    o.classList.add('t-input', 'is-error');
    o.classList.remove('is-shaking'); void o.offsetWidth; o.classList.add('is-shaking');
    setTimeout(() => o.classList.remove('is-shaking'), 300);
    clearTimeout(o._vb); o._vb = setTimeout(() => o.classList.remove('is-error'), 3300);
    o.addEventListener('input', () => o.classList.remove('is-error'), { once: true });
  };
}
"""
JS_DOI_CHE_DO = "() => { document.body.classList.toggle('dark'); }"
JS_BAT_DAU = "(...a) => { document.body.classList.remove('co-kq', 'xong'); document.body.classList.add('dang-chay'); return a; }"
# Ket thuc: go skeleton (cac the hien tu nhoe), nut hien dau tick 1,1 s, so do tin lat, o nhap loi (neu co) lac.
JS_KET_THUC = """
(...a) => {
  const b = document.body;
  b.classList.remove('dang-chay');
  void b.offsetWidth;
  b.classList.add('co-kq');
  if (!document.querySelector('.tq-loi')) { b.classList.add('xong'); setTimeout(() => b.classList.remove('xong'), 1100); }
  setTimeout(() => { if (window.VB) { window.VB.so(); window.VB.loi(); } }, 60);
  return a;
}
"""


def chu_de() -> gr.themes.Base:
    font = [gr.themes.GoogleFont("IBM Plex Sans"), "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"]
    t = gr.themes.Base(primary_hue=gr.themes.colors.cyan, secondary_hue=gr.themes.colors.slate,
                       neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_md,
                       spacing_size=gr.themes.sizes.spacing_md, font=font)
    return t.set(
        body_background_fill="#EEF2F4", body_background_fill_dark="#131B23",
        body_text_color="#15293A", body_text_color_dark="#E4ECF1",
        body_text_color_subdued="#5B7083", body_text_color_subdued_dark="#8DA1B0",
        background_fill_primary="#FFFFFF", background_fill_primary_dark="#1A242E",
        background_fill_secondary="#F5F8F9", background_fill_secondary_dark="#202C38",
        block_background_fill="#FFFFFF", block_background_fill_dark="#1A242E",
        block_border_color="#D3DCE2", block_border_color_dark="#2B3A48",
        border_color_primary="#D3DCE2", border_color_primary_dark="#2B3A48",
        block_label_text_color="#5B7083", block_label_text_color_dark="#8DA1B0",
        block_title_text_color="#15293A", block_title_text_color_dark="#E4ECF1",
        input_background_fill="#F5F8F9", input_background_fill_dark="#202C38",
        input_border_color="#D3DCE2", input_border_color_dark="#2B3A48",
        input_border_color_focus="#13808F", input_border_color_focus_dark="#4FB8C9",
        color_accent="#13808F", color_accent_soft="rgba(19,128,143,.12)", color_accent_soft_dark="rgba(79,184,201,.14)",
        checkbox_background_color_selected="#13808F", checkbox_background_color_selected_dark="#4FB8C9",
        slider_color="#13808F", slider_color_dark="#4FB8C9",
        button_primary_background_fill="#13808F", button_primary_background_fill_dark="#4FB8C9",
        button_primary_background_fill_hover="#0F6E7B", button_primary_background_fill_hover_dark="#6CC7D5",
        button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#0E1A22",
        button_secondary_background_fill="#F5F8F9", button_secondary_background_fill_dark="#202C38",
        button_secondary_background_fill_hover="#E7EDF0", button_secondary_background_fill_hover_dark="#2B3A48",
        button_secondary_text_color="#15293A", button_secondary_text_color_dark="#E4ECF1",
        button_secondary_border_color="#D3DCE2", button_secondary_border_color_dark="#2B3A48",
        shadow_drop="none", shadow_drop_lg="none", block_shadow="none", block_shadow_dark="none",
        loader_color="#13808F", loader_color_dark="#4FB8C9",
    )
