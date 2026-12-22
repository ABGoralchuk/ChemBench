"""Головна точка входу Streamlit-додатку ChemBench.

Оболонка читає виключно реєстр модулів `modules.registry` і не містить
логіки окремих навчальних тем.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.registry import get_registered_modules

BASE_DIR = Path(__file__).resolve().parent
VERSION_FILE = BASE_DIR / "version.txt"
ICON_FILE = BASE_DIR / "assets" / "chembench_icon.png"

_COMPACT_CSS = """
<style>
  [data-testid="stDeployButton"],
  [data-testid="stAppDeployButton"],
  [data-testid="stToolbarActions"],
  [data-testid="stMainMenu"],
  [data-testid="stDecoration"],
  #MainMenu,
  .stDeployButton,
  footer {
    display: none !important;
    visibility: hidden !important;
  }
  header[data-testid="stHeader"] {
    height: 2.2rem;
    background: transparent;
    pointer-events: none;
  }
  header[data-testid="stHeader"] button,
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="stExpandSidebarButton"],
  [data-testid="collapsedControl"] {
    pointer-events: auto;
  }
  .block-container {
    padding-top: 0.7rem !important;
    padding-bottom: 0.45rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
    max-width: 1920px !important;
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 0.9rem !important;
  }
  div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]),
  div[data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) {
    gap: 0.35rem;
  }
  .chembench-nav-divider {
    border: 0;
    border-top: 1px solid #d4e0ee;
    margin: 0.25rem 0 0.5rem 0;
  }
  button[data-testid="baseButton-primary"],
  button[data-testid="baseButton-secondary"] {
    padding: 0.3rem 0.65rem;
    font-size: 0.9rem;
    font-weight: 700;
    white-space: nowrap;
  }
  .chembench-topbar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin: 0 0 0.35rem 0;
  }
  .chembench-brand {
    font-size: 1.9rem;
    font-weight: 800;
    color: #0f2e57;
    letter-spacing: -0.015em;
    line-height: 1.15;
  }
  .chembench-sub {
    font-size: 1.05rem;
    color: #334e68;
    margin-left: 0.65rem;
    font-weight: 600;
  }
  .chembench-meta {
    font-size: 0.8rem;
    font-weight: 600;
    color: #4b617b;
    background: #eef3f9;
    border: 1px solid #d4e0ee;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    white-space: nowrap;
  }
  [data-testid="stMetricValue"],
  [data-testid="stMetricValue"] > div {
    font-size: 21px !important;
    font-weight: 600 !important;
    line-height: 1.25 !important;
  }
  [data-testid="stMetricLabel"],
  [data-testid="stMetricLabel"] p {
    font-size: 13.5px !important;
    font-weight: 600 !important;
  }
  .katex-display {
    font-size: 0.95em !important;
    margin: 0.4rem 0 !important;
  }
</style>
"""


def _read_version() -> str:
    """Зчитує поточну версію програми з файлу version.txt."""
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip() or "0.0.0"
    except OSError:
        return "0.0.0"


def _set_active_module(module_id: str) -> None:
    """Перемикає активний навчальний модуль у сесії."""
    st.session_state["active_module_id"] = module_id


def main() -> None:
    version = _read_version()
    page_icon = str(ICON_FILE) if ICON_FILE.is_file() else "🧪"
    st.set_page_config(
        page_title="ChemBench — Хімічна лабораторія",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_COMPACT_CSS, unsafe_allow_html=True)
    st.markdown(
        (
            '<div class="chembench-topbar">'
            '<div><span class="chembench-brand">ChemBench</span>'
            '<span class="chembench-sub">Хімічна лабораторія · інтерактивні демонстрації</span></div>'
            f'<div class="chembench-meta">Версія {version} · Офлайн-режим</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    modules = get_registered_modules()
    valid_ids = {spec.id for spec in modules}
    if st.session_state.get("active_module_id") not in valid_ids:
        st.session_state["active_module_id"] = modules[0].id
    active_id = str(st.session_state["active_module_id"])

    # Горизонтальна навігація: викликається render_fn() ВИКЛЮЧНО активного модуля,
    # завдяки чому st.sidebar завжди ізольований для поточної теми.
    spacer_weight = max(0.0, (6 - len(modules)) * 1.15)
    col_weights = [1.0] * len(modules) + ([spacer_weight] if spacer_weight > 0 else [])
    nav_cols = st.columns(col_weights, gap="small")
    for col, spec in zip(nav_cols, modules):
        with col:
            st.button(
                f"{spec.icon} {spec.title}",
                key=f"nav_tab_{spec.id}",
                type="primary" if spec.id == active_id else "secondary",
                on_click=_set_active_module,
                args=(spec.id,),
                use_container_width=True,
            )

    st.markdown('<hr class="chembench-nav-divider" />', unsafe_allow_html=True)

    active_spec = next(spec for spec in modules if spec.id == active_id)
    active_spec.render_fn()


if __name__ == "__main__":
    main()
