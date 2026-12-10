"""Session translation history and text export."""

from html import escape

import streamlit as st

from apps.studio import panel_header


def add_turn(direction, source, result):
    st.session_state.setdefault("vanisetu_transcript", []).append((direction, source, result))


def clear_transcript():
    st.session_state.vanisetu_transcript = []


def render_transcript():
    turns = st.session_state.get("vanisetu_transcript", [])
    with st.container(border=True, key="studio_card_transcript"):
        heading, export, clear = st.columns([4, 1, 1], vertical_alignment="center")
        with heading:
            panel_header("history", "Session transcript")
        content = "\n\n".join(f"{direction}\n{source}\n{result}" for direction, source, result in turns)
        export.download_button(
            "Export", content, file_name="vanisetu-transcript.txt", mime="text/plain",
            icon=":material/download:", disabled=not turns, use_container_width=True,
        )
        clear.button(
            "Clear", key="clear_transcript", icon=":material/delete_outline:",
            on_click=clear_transcript, disabled=not turns, use_container_width=True,
        )
        if not turns:
            st.caption("Translations will appear here as you work.")
            return
        with st.container(height=min(300, len(turns) * 92 + 8), border=False):
            for direction, source, result in reversed(turns):
                st.markdown(
                    f'<div class="studio-turn"><span>{escape(direction)}</span>'
                    f'<div><small>{escape(source)}</small><strong>{escape(result)}</strong></div></div>',
                    unsafe_allow_html=True,
                )
