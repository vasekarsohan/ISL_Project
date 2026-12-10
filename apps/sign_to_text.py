"""Streamlit interface for word and sentence recognition."""

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st
from gtts import gTTS

from apps.studio import empty_output, panel_header, prediction_card
from apps.transcript import add_turn
from signbridge.recognition.pose_landmarks import extract_sentence_frames_sequence
from signbridge.recognition.sentence import predict_sentence_sequence, predict_sentence_video
from signbridge.recognition.video import FRAMES
from signbridge.recognition.word import (
    extract_word_frames_sequence,
    predict_word_sequence,
    predict_word_video,
)


def capture_webcam_frames():

    """
    Capture exactly 16 frames from the webcam.
    The image preview uses use_column_width for
    compatibility with older Streamlit versions.
    """

    # Open Windows webcam

    cap = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    # Fallback to default camera backend

    if not cap.isOpened():

        cap.release()

        cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Cannot open webcam. Check camera permissions, "
            "camera connection, or whether another application "
            "is currently using the camera."
        )

    frames = []

    preview = st.empty()

    progress = st.progress(0)

    try:

        # Allow webcam to initialize

        time.sleep(1)

        for i in range(FRAMES):

            success, frame = cap.read()

            if not success or frame is None:

                raise RuntimeError(
                    f"Webcam frame capture failed at frame {i + 1}/16."
                )

            frames.append(
                frame.copy()
            )

            # OpenCV BGR to RGB

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # FIXED:
            # use_column_width instead of use_container_width

            preview.image(
                rgb_frame,
                caption=f"Capturing frame {i + 1}/16",
                use_column_width=True
            )

            progress.progress(
                (i + 1) / FRAMES
            )

            time.sleep(0.15)

    finally:

        # Always release webcam

        cap.release()

        preview.empty()

        progress.empty()

    if len(frames) != FRAMES:

        raise RuntimeError(
            f"Expected 16 frames but captured {len(frames)}."
        )

    return frames

def predict_word_webcam():

    frames = capture_webcam_frames()

    sequence = extract_word_frames_sequence(
        frames
    )

    return predict_word_sequence(sequence)

def predict_sentence_webcam():

    frames = capture_webcam_frames()

    sequence = extract_sentence_frames_sequence(
        frames
    )

    return predict_sentence_sequence(sequence)


def run_recognition(mode, predict, *args):
    prediction_key = f"{mode.lower()}_prediction"
    st.session_state[prediction_key] = None
    try:
        with st.spinner("Analyzing your sign…"):
            result = predict(*args)
        st.session_state[prediction_key] = result
        add_turn("ISL → English", f"{mode} recognition", result[0])
    except Exception as error:
        st.error(f"Could not recognize the sign. {error}")


def recognize_upload(upload, predict):
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / f"sign{Path(upload.name).suffix or '.mp4'}"
        video.write_bytes(upload.getbuffer())
        return predict(video)


def render_input(mode):
    with st.container(key="studio_sign_input"):
        if mode is None:
            mode = st.radio("Recognition mode", ["Phrase", "Word"], horizontal=True, key="recognition_mode")
        if mode == "Phrase":
            st.caption("Phrase mode recognizes eight specific ISL phrases. See the supported phrases below.")
        predict_video = predict_word_video if mode == "Word" else predict_sentence_video
        predict_webcam = predict_word_webcam if mode == "Word" else predict_sentence_webcam
        upload_tab, webcam_tab = st.tabs(["Upload video", "Webcam"])

        with upload_tab:
            upload = st.file_uploader(
                "ISL video", type=["mp4", "mov", "avi", "mkv", "mpeg4"],
                key=f"{mode}_upload", label_visibility="collapsed",
            )
            if st.button(
                "Recognize sign", key=f"{mode}_recognize", icon=":material/arrow_forward:",
                type="primary", use_container_width=True, disabled=upload is None,
            ):
                run_recognition(mode, recognize_upload, upload, predict_video)
            if upload is not None:
                st.video(upload)

        with webcam_tab:
            st.caption("Keep your hands and upper body in view. Uses the camera on the computer running VaniSetu.")
            if st.button(
                "Capture and recognize", key=f"{mode}_webcam", icon=":material/videocam:",
                type="primary", use_container_width=True,
            ):
                run_recognition(mode, predict_webcam)
    return mode


def render_speech(text, key):
    if st.button("Listen in English", key=key, icon=":material/volume_up:", disabled=not text.strip()):
        try:
            with st.spinner("Generating audio…"):
                with tempfile.TemporaryFile() as audio:
                    gTTS(text=text.strip(), lang="en").write_to_fp(audio)
                    audio.seek(0)
                    st.audio(audio.read(), format="audio/mpeg")
        except Exception as error:
            st.error(f"Could not generate audio. {error}")


def update_word_editor():
    text = " ".join(st.session_state.translation_words)
    st.session_state.translation_editor = text
    st.session_state.word_output_text = text


def add_word(word):
    st.session_state.translation_words.append(word)
    update_word_editor()


def undo_word():
    st.session_state.translation_words.pop()
    update_word_editor()


def clear_word_editor():
    st.session_state.translation_words.clear()
    update_word_editor()
    st.session_state.word_prediction = None


def save_word_editor():
    st.session_state.translation_editor = st.session_state.word_output_text


def clear_phrase():
    st.session_state.phrase_prediction = None


def render_output(mode):
    result = st.session_state.get(f"{mode.lower()}_prediction")
    with st.container(key="studio_sign_output"):
        if result is None:
            empty_output("camera", "Waiting for a sign", "Upload a video or capture a sign to see the result here.")
            return

        if mode == "Word":
            label, confidence, predictions = result
            prediction_card(label, predictions)
            if confidence < 0.50:
                st.warning("Low confidence. Check the word before adding it.")
            st.button(
                "Add to sentence", icon=":material/add:", key="add_word", type="primary",
                on_click=add_word, args=(label,), use_container_width=True,
            )
            render_speech(label, "recognized_word_audio")
        else:
            label, predictions = result
            prediction_card(label, predictions)
            render_speech(label, "phrase_audio")
            st.button("Clear result", key="clear_phrase", on_click=clear_phrase)


def render_word_editor():
    with st.container(key="studio_word_editor"):
        words = st.session_state.translation_words
        if "word_output_text" not in st.session_state:
            st.session_state.word_output_text = st.session_state.translation_editor
        text = st.text_area(
            "English sentence", key="word_output_text", on_change=save_word_editor,
            placeholder="Your recognized words will appear here…", height=88,
        )
        render_speech(text, "word_audio")
        undo, clear = st.columns(2)
        with undo:
            st.button("Undo last word", icon=":material/undo:", disabled=not words, on_click=undo_word)
        with clear:
            st.button("Clear sentence", icon=":material/delete_outline:", on_click=clear_word_editor, disabled=not (words or text))


def render_sign_to_text(mode=None):
    st.session_state.setdefault("translation_words", [])
    st.session_state.setdefault("translation_editor", "")
    description = "Recognize one ISL sign from a video or your webcam." if mode == "Word" else "Recognize ISL from a video or your webcam."
    with st.container(border=True, key="studio_card_recognition"):
        panel_header("camera", "Sign to English", description)
        mode = render_input(mode)
        render_output(mode)
        if mode == "Word":
            with st.expander("Sentence builder", icon=":material/edit_note:"):
                render_word_editor()
        else:
            with st.expander("Supported phrases", icon=":material/list:"):
                st.markdown(
                    "Go sleep · I enjoyed a lot · I help you · I like you I love you · "
                    "Serve food · Speak softly · What you do · You bad"
                )
