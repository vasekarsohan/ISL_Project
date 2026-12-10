"""Display the app's actual translation pipeline and recognition evaluations."""

import json

import streamlit as st

from apps.studio import page_heading, panel_header
from signbridge.paths import REPORTS_DIR


PIPELINES = {
    "Sign to English": (
        ("camera", "Capture", "Upload a video or use the camera on the computer running VaniSetu."),
        ("activity", "Extract landmarks", "MediaPipe extracts hand and body landmarks from 16 frames."),
        ("route", "Recognize", "The word or phrase model scores the supported ISL classes."),
        ("message", "Read or listen", "Review the prediction and alternatives, then play the English text aloud."),
    ),
    "English to Sign": (
        ("keyboard", "Enter English", "Type text or transcribe a short microphone recording."),
        ("translate", "Translate to ISL gloss", "Map supported words or short sentence patterns to ISL glosses."),
        ("activity", "Compose motion", "Join landmark tracks and interpolate transitions between signs."),
        ("play", "Animate signing", "Play, replay, or seek through the signing animation in your browser."),
    ),
}


def render_pipeline():
    page_heading("Translation Pipeline", "Follow each step from input to translation.", "route")
    direction = st.radio("Pipeline", list(PIPELINES), horizontal=True, label_visibility="collapsed")
    for symbol, title, description in PIPELINES[direction]:
        with st.container(border=True, key=f"studio_card_stage_{symbol}"):
            panel_header(symbol, title, description)


def load_benchmark(model):
    path = REPORTS_DIR / "model_benchmark" / f"{model}_results.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["held_out_candidate"]
    except FileNotFoundError:
        return None


def render_benchmarks():
    page_heading("Dataset & Benchmarks", "Held-out evaluation of the ISL recognition models.", "chart")
    with st.container(key="studio_benchmark_grid"):
        columns = st.columns(2, gap="medium")
        for column, model, title, source in zip(
            columns, ("word", "sentence"), ("Word model", "Phrase model"), ("Amrita SLR", "ISL-CSLRT"),
        ):
            with column, st.container(border=True, key=f"studio_card_benchmark_{model}"):
                panel_header("chart", title, source)
                if result := load_benchmark(model):
                    st.metric("Held-out accuracy", f"{result['accuracy']:.2%}")
                    st.progress(result["accuracy"])
                    st.caption(f"{result['correct']} of {result['clips']} clips classified correctly")
                else:
                    st.info("The evaluation report is unavailable in this installation.")
    with st.container(border=True, key="studio_card_evaluation"):
        panel_header("activity", "Evaluation details")
        st.markdown(
            "Exact duplicate clips were grouped before splitting. Signer IDs were unavailable, "
            "so the scores measure clip-level generalization. The animated signing preview is awaiting ISL signer review."
        )
