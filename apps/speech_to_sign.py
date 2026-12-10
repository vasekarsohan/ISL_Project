"""Streamlit workspace for English-to-ISL animation and recorded examples."""

import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from apps.studio import configure_page, empty_output, page_heading, panel_header
from apps.transcript import add_turn
from signbridge.production.animation import animation_html, generate_animation
from signbridge.production.translator import EXAMPLES, WORD_EXAMPLES, WORD_GLOSSES
from signbridge.speech.clips import (
    available_phrases,
    map_sentence_to_sign_sequence,
    map_words_to_sign_sequence,
)
from signbridge.speech.recognizer import recognize_speech
from signbridge.speech.text import clean_text, split_words
from signbridge.speech.video import combine_sign_videos


MODE_KEY = "english_isl_output"
ANIMATED_ISL = "Animated ISL"
ANIMATED_WORD = "Animated word"
OUTPUT_LABELS = {ANIMATED_ISL: ANIMATED_ISL, "Phrases": "Recorded phrases", "Words": "Individual signs"}


def clear_output():
    st.session_state.speech_output = None


def clear_speech():
    clear_output()
    st.session_state.speech_draft = ""
    st.session_state.speech_source = ""


def change_output_mode():
    st.session_state.speech_mode = st.session_state[MODE_KEY]
    clear_output()


def make_sign_output(text, mode):
    if mode in (ANIMATED_ISL, ANIMATED_WORD):
        return {"text": text, "mode": mode, "animation": generate_animation(text, single_word=mode == ANIMATED_WORD)}
    match = map_words_to_sign_sequence if mode == "Words" else map_sentence_to_sign_sequence
    return {"text": text, "mode": mode, "sequence": match(text), "video": None}


def translate_input(text, mode, *, output_key="speech_output"):
    st.session_state[output_key] = None
    try:
        output = make_sign_output(text.strip(), mode)
    except ValueError as error:
        st.warning(str(error))
        return
    except OSError as error:
        st.error(f"Could not load the signing data. {error}")
        return
    st.session_state[output_key] = output
    if "animation" in output:
        add_turn("English → ISL", output["text"], gloss_text(output["animation"]))
    elif all(item["path"] for item in output["sequence"]):
        items = output["sequence"]
        if mode != "Phrases" or len(split_words(text)) == 1 or all(item["kind"] == "phrase" for item in items):
            add_turn("English → ISL", output["text"], " · ".join(item["recorded_text"] or item["text"] for item in items))


def use_example(example, mode):
    st.session_state[MODE_KEY] = mode
    st.session_state.speech_mode = mode
    st.session_state.speech_source = example
    st.session_state.speech_draft = example
    translate_input(example, mode)


def record_input(duration):
    with st.spinner("Listening…"):
        result = recognize_speech(duration=duration, language="en-IN")
    if not result["success"]:
        st.error(result["error"])
    elif clean_text(result["text"]):
        return result["text"].strip()
    else:
        st.warning("No English speech was detected.")
    return None


def render_input():
    with st.container(key="studio_speech_input"):
        if "speech_source" not in st.session_state:
            st.session_state.speech_source = st.session_state.get("speech_draft", "")

        mode = st.radio(
            "Output", list(OUTPUT_LABELS), horizontal=True, key=MODE_KEY,
            format_func=OUTPUT_LABELS.get,
            index=list(OUTPUT_LABELS).index(st.session_state.get("speech_mode", ANIMATED_ISL)),
            on_change=change_output_mode,
        )
        if mode == ANIMATED_ISL:
            st.caption("Supports simple I am / You are statements, greetings, and requests to bring food or water.")
        with st.expander("Record from microphone", icon=":material/mic:"):
            duration = st.selectbox("Recording duration", [5, 10, 15], format_func=lambda seconds: f"{seconds} seconds")
            if st.button("Record and translate", icon=":material/mic:", key="record_english"):
                clear_output()
                if transcript := record_input(duration):
                    st.session_state.speech_source = transcript
                    st.session_state.speech_draft = transcript
                    translate_input(transcript, mode)

        with st.form("english_to_isl", border=False):
            example = EXAMPLES[0] if mode == ANIMATED_ISL else "Can you repeat that, please?"
            text = st.text_area(
                "English text", key="speech_source", placeholder=f"Try “{example}”", height=110,
            )
            submitted = st.form_submit_button(
                "Translate to ISL", icon=":material/arrow_forward:", type="primary", use_container_width=True,
            )
        if submitted:
            st.session_state.speech_draft = text
            if clean_text(text):
                translate_input(text, mode)
            else:
                clear_output()
                st.warning("Enter an English word or phrase to continue.")
        if text or st.session_state.get("speech_output"):
            st.button("Clear", icon=":material/delete_outline:", on_click=clear_speech)

        if mode == ANIMATED_ISL:
            with st.expander("Try an animation example", icon=":material/play_circle:"):
                sample = st.selectbox("Example sentence", EXAMPLES)
                st.button("Animate this example", on_click=use_example, args=(sample, ANIMATED_ISL))
        elif mode == "Phrases" and (phrases := available_phrases()):
            with st.expander("Browse recorded phrases", icon=":material/search:"):
                sample = st.selectbox("English phrase", phrases)
                st.button("Play this phrase", key="play_recorded_phrase", on_click=use_example, args=(sample, "Phrases"))
    return mode


def render_clip(item):
    path = Path(item["path"])
    if not path.is_file() or path.stat().st_size == 0:
        st.warning("This clip is unavailable.")
        return
    if item["recorded_text"] and item["recorded_text"] != item["text"]:
        st.caption(f"Recorded phrase · {item['recorded_text']}")
    st.video(path.read_bytes())


def render_combined_video(output, clips):
    if st.button("Combine clips", key="speech_combine", icon=":material/movie:", use_container_width=True):
        with st.spinner("Combining ISL clips…"):
            with tempfile.TemporaryDirectory() as folder:
                result = combine_sign_videos(clips, Path(folder) / "combined_sign.mp4")
                if result["success"] and not result["missing"]:
                    output["video"] = Path(result["path"]).read_bytes()
                else:
                    st.warning(f"Could not combine all the clips. {result['error'] or 'Play the individual clips below.'}")
    if output["video"]:
        st.video(output["video"])
        st.download_button(
            "Download MP4", data=output["video"], file_name="combined_sign.mp4",
            mime="video/mp4", icon=":material/download:", use_container_width=True,
        )


def gloss_text(animation):
    return " / ".join(" → ".join(line) for line in animation["glosses"])


def render_output(mode, *, output_key="speech_output"):
    output = st.session_state.get(output_key)
    with st.container(key="studio_speech_output"):
        if output is None or output["mode"] != mode:
            empty_output("play", "Waiting for English input", "Type or record English to see the signing here.")
            return

        st.caption(f"English input · {output['text']}")
        if "animation" in output:
            animation = output["animation"]
            st.markdown("**ISL gloss** · " + gloss_text(animation))
            components.html(animation_html(animation), height=331)
            st.caption("Experimental signing animation. ISL signer review is pending.")
            return

        clips = [item for item in output["sequence"] if item["path"]]
        missing = list(dict.fromkeys(item["text"] for item in output["sequence"] if not item["path"]))
        if missing:
            st.warning("Unavailable in the library · " + ", ".join(missing))

        is_sentence = output["mode"] == "Phrases" and len(split_words(output["text"])) > 1
        if is_sentence and (missing or any(item["kind"] == "word" for item in clips)):
            empty_output(
                "play", "No complete recorded translation",
                "Choose a phrase from the library, or switch to Individual signs.",
            )
            return
        if not clips:
            empty_output("play", "No clips found", "Try a supported word or browse the recorded phrases.")
            return

        if output["mode"] == "Words":
            st.caption("Individual signs in the order you entered them.")
        elif len(clips) == 1 and clips[0]["kind"] == "phrase":
            st.caption("Recorded ISL phrase")
        elif len(clips) > 1:
            st.caption("Matched ISL phrases in order.")

        if len(clips) == 1:
            render_clip(clips[0])
            return
        if output["mode"] == "Phrases":
            render_combined_video(output, clips)
            if output["video"]:
                return
        index = st.selectbox(
            "Clip", range(len(clips)), format_func=lambda i: f"{i + 1}. {clips[i]['text']}",
            key="selected_sign_clip",
        )
        render_clip(clips[index])


def render_speech_to_sign():
    with st.container(border=True, key="studio_card_production"):
        panel_header("mic", "English to Sign", "Type or record English to generate ISL signing motion.")
        output = st.container()
        mode = render_input()
        with output:
            render_output(mode)


def clear_word_input():
    st.session_state.word_sign_input = ""
    st.session_state.word_sign_draft = ""
    st.session_state.word_sign_output = None


def render_word_to_sign():
    with st.container(border=True, key="studio_card_word"):
        panel_header("keyboard", "English word to Sign", "Animate a single sign from the supported vocabulary.")
        output = st.container()
        if "word_sign_input" not in st.session_state:
            st.session_state.word_sign_input = st.session_state.get("word_sign_draft", "")
        with st.expander("Record one word", icon=":material/mic:"):
            if st.button("Record word", key="record_word", icon=":material/mic:"):
                st.session_state.word_sign_output = None
                if transcript := record_input(5):
                    st.session_state.word_sign_input = transcript
                    st.session_state.word_sign_draft = transcript
                    translate_input(transcript, ANIMATED_WORD, output_key="word_sign_output")
        with st.form("english_word_to_isl", border=False):
            text = st.text_input("English word", key="word_sign_input", placeholder="Try water")
            submitted = st.form_submit_button(
                "Translate word", type="primary", icon=":material/arrow_forward:", use_container_width=True,
            )
        if submitted:
            st.session_state.word_sign_draft = text
            translate_input(text, ANIMATED_WORD, output_key="word_sign_output")
        if text:
            st.button("Clear word", on_click=clear_word_input, icon=":material/delete_outline:")
        with st.expander("Supported words", icon=":material/list:"):
            st.caption(" · ".join(sorted(WORD_GLOSSES)))
            sample = st.selectbox("Try a word", WORD_EXAMPLES)
            st.button("Animate example", on_click=use_word_example, args=(sample,))
        with output:
            render_output(ANIMATED_WORD, output_key="word_sign_output")


def use_word_example(sample):
    st.session_state.word_sign_input = sample
    st.session_state.word_sign_draft = sample
    translate_input(sample, ANIMATED_WORD, output_key="word_sign_output")


if __name__ == "__main__":
    configure_page()
    page_heading("English to Sign", "Translate English into Indian Sign Language.", "mic")
    render_speech_to_sign()
