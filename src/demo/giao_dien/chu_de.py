"""chu_de.py - chu de Gradio (mau, font, bo goc) + CSS + doan JS dat che do toi mac dinh."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

CSS = (Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")

# Che do toi mac dinh; mo http://127.0.0.1:7860/?__theme=light de bat dau o che do sang.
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
}
"""
JS_DOI_CHE_DO = "() => { document.body.classList.toggle('dark'); }"
JS_BAT_DAU = "(...a) => { document.body.classList.remove('co-kq'); document.body.classList.add('dang-chay'); return a; }"
JS_KET_THUC = """
(...a) => {
  document.body.classList.remove('dang-chay');
  void document.body.offsetWidth;
  document.body.classList.add('co-kq');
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
