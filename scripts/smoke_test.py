"""Exercise the VaniSetu HTTP API, models, and browser media formats."""

import argparse
import json
import time
import wave
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import imageio_ffmpeg
import numpy as np
import uvicorn

from signbridge.production.translator import WORD_GLOSSES
from signbridge.production.animation import generate_animation
from signbridge.recognition.sentence import predict_sentence_sequence
from signbridge.recognition.video import FEATURES, FRAMES
from signbridge.recognition.word import predict_word_sequence
from signbridge.recognition.word import amrita_english_label
from signbridge.web import app


def api(base, path, content=None, format_name="application/json"):
    if isinstance(content, dict):
        content = json.dumps(content).encode()
    request = Request(base + path, content, {"Content-Type": format_name})
    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def write_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64))
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create a test clip.")
        for index in range(FRAMES):
            writer.write(np.full((64, 64, 3), index * 6, dtype=np.uint8))
    finally:
        writer.release()


def check_http(base, folder, check_ffmpeg):
    assert api(base, "/api/health") == (200, {"status": "ok"})
    status, vocabulary = api(base, "/api/vocabulary")
    assert status == 200 and "water" in vocabulary["words"]
    assert len(vocabulary["amritaWords"]) == 49, vocabulary["amritaWords"]
    status, reports = api(base, "/api/benchmarks")
    assert status == 200 and [model["classes"] for model in reports] == [49, 8, 97]
    for report in reports:
        assert report["clips"] > 0
        assert np.isclose(report["accuracy"], report["correct"] / report["clips"])

    for text, mode, glosses in (("Bring me food.", "phrase", ["BRING", "FOOD", "ME"]), ("water", "word", ["WATER"])):
        status, animation = api(base, "/api/animate", {"text": text, "mode": mode})
        assert status == 200 and animation["glosses"] == [glosses], animation
        assert len(animation["frames"]) == len(animation["labels"]) > 2
        assert len(animation["starts"]) == len(glosses)
        assert any(frame != animation["frames"][0] for frame in animation["frames"][1:])
    assert api(base, "/api/animate", {"text": "bring water", "mode": "word"})[0] == 422
    assert len(vocabulary["words"]) > 100, "Expanded word vocabulary was not packaged."
    for word in vocabulary["words"]:
        status, animation = api(base, "/api/animate", {"text": word, "mode": "word"})
        assert status == 200, (word, animation)
        assert len(animation["frames"]) > 2, word
        assert all(len(frame) == 81 for frame in animation["frames"]), word
    for word in ("bird", "umbrella", "tomorrow", "good morning", "please", "love"):
        assert word in vocabulary["words"], word
    assert api(base, "/api/animate", {"text": "Hello!", "mode": "invalid"})[0] == 422
    assert api(base, "/api/animate", {"text": "x" * 401})[0] == 422
    status, animation = api(base, "/api/animate", {"text": "I'm hungry. You are tired."})
    assert status == 200 and animation["glosses"] == [["I", "HUNGRY"], ["YOU", "TIRED"]]
    print("Word animation, phrase animation, and vocabulary endpoints passed.")

    clip = folder / "no-hands.mp4"
    write_video(clip)
    status, error = api(base, "/api/recognize/phrase", clip.read_bytes(), "video/mp4")
    assert status == 422 and "No hands were detected" in error["detail"], error
    assert api(base, "/api/recognize/word", b"not a clip", "video/webm")[0] == 422
    assert api(base, "/api/recognize/word", b"", "video/mp4")[0] == 422
    assert api(base, "/api/recognize/phrase", b"data", "text/plain")[0] == 415
    assert api(base, "/api/transcribe", b"data", "video/mp4")[0] == 415
    if check_ffmpeg:
        source = folder / "speech.wav"
        with wave.open(str(source), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(1600))
        with patch("signbridge.web.sr.Recognizer.recognize_google", return_value="water") as transcriber:
            assert api(base, "/api/transcribe", source.read_bytes(), "audio/wav") == (200, {"text": "water"})
            assert transcriber.call_args.args[0].sample_rate == 16000
        print("FFmpeg decoded the audio for the mocked transcription service.")
    print("Media upload, empty-sign rejection, and request validation passed.")


def check_models():
    assert amrita_english_label("16.eat") == "eat"
    assert amrita_english_label("12.afternoon") == "afternoon"
    assert amrita_english_label("40.tommorow") == "tomorrow"
    landmarks = np.zeros((FRAMES, FEATURES), dtype=np.float32)
    landmarks[:, 0] = 0.5
    word, confidence, candidates = predict_word_sequence(landmarks)
    phrase, alternatives = predict_sentence_sequence(landmarks)
    full_sentence, full_alternatives = predict_sentence_sequence(landmarks, full_corpus=True)
    assert word and np.isfinite(confidence) and len(candidates) == 3
    assert phrase and len(alternatives) == 3
    assert full_sentence and len(full_alternatives) == 3
    print("Word, phrase, and 97-label sentence model inference passed.")
    for word, gloss in WORD_GLOSSES.items():
        animation = generate_animation(word, single_word=True)
        assert animation["glosses"] == ((gloss,),)
        assert any(frame != animation["frames"][0] for frame in animation["frames"][1:]), gloss
    print(f"Checked all {len(set(WORD_GLOSSES.values()))} packaged motion tracks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("backend", "models"), help="Run one CI stage in isolation.")
    parser.add_argument("--require-ffmpeg", action="store_true")
    parser.add_argument("--live-url", help="Also check the running container's frontend and API.")
    args = parser.parse_args()
    if args.only == "models":
        if args.require_ffmpeg or args.live_url:
            parser.error("Live API and FFmpeg checks require backend tests.")
        check_models()
        return
    check_ffmpeg = which("ffmpeg") is not None or Path(imageio_ffmpeg.get_ffmpeg_exe()).is_file()
    if args.require_ffmpeg and not check_ffmpeg:
        raise RuntimeError("FFmpeg is required to check microphone input.")

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        if args.live_url:
            base = args.live_url.rstrip("/")
            with urlopen(base + "/", timeout=5) as response:
                assert b"/assets/" in response.read(), "Missing built React frontend."
            # Never send audio to an external transcription service in CI.
            check_http(base, folder, check_ffmpeg=False)
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
        server = uvicorn.Server(config)
        with config.bind_socket() as socket:
            thread = Thread(target=server.run, kwargs={"sockets": [socket]}, daemon=True)
            thread.start()
            deadline = time.monotonic() + 10
            try:
                while not server.started and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert server.started, "The test API failed to start."
                base = f"http://127.0.0.1:{socket.getsockname()[1]}"
                check_http(base, folder, check_ffmpeg)
            finally:
                server.should_exit = True
                thread.join(timeout=10)
    if args.only != "backend":
        check_models()


if __name__ == "__main__":
    main()
