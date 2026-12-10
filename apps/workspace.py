"""VaniSetu navigation and translation views."""

import streamlit as st

from apps.insights import render_benchmarks, render_pipeline
from apps.sign_to_text import render_sign_to_text
from apps.speech_to_sign import render_speech_to_sign, render_word_to_sign
from apps.studio import PAGES, configure_page, page_heading, studio_navigation
from apps.transcript import render_transcript


def render_translator(*, word=False):
    title = "Word Translator" if word else "Live Translator"
    description = (
        "Recognize an individual ISL sign or animate a supported English word."
        if word else "Translate between Indian Sign Language and English."
    )
    with st.container(key="studio_toolbar"):
        heading, controls = st.columns([5, 3], vertical_alignment="center")
        with heading:
            page_heading(title, description, PAGES[title])
        view = controls.radio(
            "Translator view", ["Split", "Signer", "Operator"], horizontal=True,
            key="word_view" if word else "live_view", label_visibility="collapsed",
        )
    render_english = render_word_to_sign if word else render_speech_to_sign
    recognition_mode = "Word" if word else None
    with st.container(key="studio_translator"):
        if view == "Split":
            sign, english = st.columns([7, 6], gap="medium")
            with sign:
                render_sign_to_text(recognition_mode)
            with english:
                render_english()
        elif view == "Signer":
            render_sign_to_text(recognition_mode)
        else:
            render_english()
    render_transcript()


def render_kiosk():
    page_heading("Kiosk", "A focused translation view for shared screens.", "terminal")
    with st.container(key="studio_kiosk_controls"):
        direction, unit, contrast = st.columns([2, 2, 1], vertical_alignment="center")
        view = direction.radio("Direction", ["Sign to English", "English to Sign"], horizontal=True)
        mode = unit.radio("Translate", ["Words", "Phrases"], horizontal=True)
        high_contrast = contrast.toggle("High contrast")
    key = "studio_kiosk_high" if high_contrast else "studio_kiosk"
    with st.container(key=key):
        if view == "Sign to English":
            render_sign_to_text("Word" if mode == "Words" else "Phrase")
        elif mode == "Words":
            render_word_to_sign()
        else:
            render_speech_to_sign()


def main():
    configure_page()
    page = studio_navigation()
    if page in ("Live Translator", "Word Translator"):
        render_translator(word=page == "Word Translator")
    elif page == "Translation Pipeline":
        render_pipeline()
    elif page == "Dataset & Benchmarks":
        render_benchmarks()
    else:
        render_kiosk()
