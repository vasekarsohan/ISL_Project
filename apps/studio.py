"""Shared presentation for the VaniSetu ISL workspace."""

from html import escape
from pathlib import Path
from urllib.parse import quote

import streamlit as st


ASSET_DIR = Path(__file__).with_name("assets")
PAGES = {
    "Live Translator": "activity",
    "Word Translator": "translate",
    "Translation Pipeline": "route",
    "Dataset & Benchmarks": "chart",
    "Kiosk": "terminal",
}
ICONS = {
    "hand": '<path d="M7 11V6a2 2 0 0 1 4 0v5m0-1V4a2 2 0 0 1 4 0v7m0 0V6a2 2 0 0 1 4 0v8a6 6 0 0 1-6 6h-2a6 6 0 0 1-5.2-3L4 14a2 2 0 0 1 3-2.5L9 13"/>',
    "activity": '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
    "translate": '<path d="M3 5h12M9 3v2m-4 3c0 3 3 6 7 8m1-11c0 5-4 9-10 12m11 4 4-9 4 9m-7-3h6"/>',
    "route": '<circle cx="6" cy="6" r="2"/><circle cx="18" cy="18" r="2"/><path d="M6 8v6a4 4 0 0 0 4 4h6m2-2v-6a4 4 0 0 0-4-4H8"/>',
    "chart": '<path d="M4 20h16M7 16v-4m5 4V8m5 8V4"/>',
    "terminal": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m7 10 3 2-3 2m6 0h4"/>',
    "camera": '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/>',
    "mic": '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0m-7 7v3m-3 0h6"/>',
    "play": '<path d="m8 5 12 7-12 7Z"/>',
    "message": '<path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5h-2.7L5 21v-4.8A7.5 7.5 0 1 1 20 11.5Z"/>',
    "history": '<path d="M3 12a9 9 0 1 1 2.4 6.1M3 5v7h7m2-4v4l3 2"/>',
    "keyboard": '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h1m3 0h1m3 0h1m2 0h1m-11 4h9"/>',
}


def icon(name):
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


def configure_page():
    st.set_page_config(page_title="VaniSetu ISL", page_icon="🤟", layout="wide")
    stylesheet = (ASSET_DIR / "studio.css").read_text(encoding="utf-8")
    nav_icons = []
    for index, symbol in enumerate(PAGES.values(), start=1):
        svg = icon(symbol).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
        nav_icons.append(
            f'[data-testid="stSidebar"] [role="radiogroup"] label:nth-child({index})::before '
            f'{{ mask-image: url("data:image/svg+xml,{quote(svg, safe="")}"); }}'
        )
    st.markdown(f"<style>{stylesheet}{''.join(nav_icons)}</style>", unsafe_allow_html=True)


def studio_navigation():
    with st.sidebar:
        st.markdown(
            f'<div class="studio-brand"><span class="studio-mark">{icon("hand")}</span>'
            '<div><strong>VaniSetu ISL</strong><small>Indian Sign Language studio</small></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="studio-nav-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Workspace navigation",
            list(PAGES), key="vanisetu_navigation", label_visibility="collapsed",
        )
        st.markdown(
            '<div class="studio-sidebar-note"><span aria-hidden="true"></span>Research prototype</div>',
            unsafe_allow_html=True,
        )
    return page


def page_heading(title, description, symbol):
    st.markdown(
        f'<div class="studio-page-heading"><span class="studio-page-icon">{icon(symbol)}</span>'
        f'<div><div class="studio-breadcrumb">VaniSetu ISL <span>›</span> Workspace</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div></div>',
        unsafe_allow_html=True,
    )


def panel_header(symbol, title, description=""):
    detail = f'<p>{escape(description)}</p>' if description else ""
    st.markdown(
        '<div class="studio-panel-heading">'
        f'<span class="studio-icon">{icon(symbol)}</span>'
        f'<div><h2>{escape(title)}</h2>{detail}</div></div>',
        unsafe_allow_html=True,
    )


def empty_output(symbol, title, description):
    st.markdown(
        '<div class="studio-empty" role="status">'
        f'<span class="studio-icon">{icon(symbol)}</span>'
        f'<strong>{escape(title)}</strong><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def prediction_card(label, predictions):
    rows = []
    for candidate, score in predictions:
        percent = max(0, min(100, float(score) * 100))
        rows.append(
            f'<li><div class="studio-score"><span>{escape(str(candidate))}</span>'
            f'<span>{percent:.1f}%</span></div>'
            f'<div class="studio-score-track" aria-hidden="true"><i style="width:{percent:.1f}%"></i></div></li>'
        )
    scores = f'<p class="studio-scores-label">Top predictions</p><ul>{"".join(rows)}</ul>' if rows else ""
    st.markdown(
        f'<div class="studio-prediction" role="status"><p class="studio-result-label">Prediction</p>'
        f'<strong>{escape(str(label))}</strong>{scores}</div>',
        unsafe_allow_html=True,
    )
