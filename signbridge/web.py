"""HTTP interface for the VaniSetu React app and its Python inference engines."""

import json
import logging
import re
import subprocess
from shutil import which
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import imageio_ffmpeg
import speech_recognition as sr
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from signbridge.paths import AMRITA_CLIPS_DIR, PROJECT_ROOT, REPORTS_DIR
from signbridge.production.animation import generate_animation, sentence_prompts
from signbridge.production.intent import suggest_phrase
from signbridge.speech.text import clean_text
from signbridge.production.translator import EXAMPLES, WORD_EXAMPLES, WORD_GLOSSES, translate_to_gloss
from signbridge.recognition.sentence import predict_sentence_video
from signbridge.recognition.word import predict_word_video


app = FastAPI(title="VaniSetu ISL API")
logger = logging.getLogger(__name__)
VIDEO_TYPES = {"video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov"}
AUDIO_TYPES = {
    "audio/webm": "matroska", "audio/mp4": "mov", "audio/ogg": "ogg", "audio/wav": "wav",
}


class AnimationRequest(BaseModel):
    allow_mapping: bool = False
    text: str = Field(min_length=1, max_length=400)
    mode: Literal["word", "phrase"] = "phrase"


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/vocabulary")
def vocabulary():
    amrita_words = []
    if AMRITA_CLIPS_DIR.exists():
        amrita_words = sorted(
            re.sub(r"^\d+\.", "", folder.name).lower()
            for folder in AMRITA_CLIPS_DIR.iterdir()
            if folder.is_dir() and re.sub(r"^\d+\.", "", folder.name).lower() in WORD_GLOSSES
        )
    return {"words": sorted(WORD_GLOSSES), "wordExamples": WORD_EXAMPLES, "amritaWords": amrita_words,
            "phraseExamples": EXAMPLES, "sentences": [entry["prompt"] for entry in sentence_prompts().values()]}


@app.get("/api/benchmarks")
def benchmarks():
    scores = {}
    for kind, name, dataset, classes in (
        ("word", "Word model", "Amrita SLR", 49),
        ("sentence", "Phrase model", "ISL-CSLRT", 8),
        ("fresh_sentence", "Full sentence model", "ISL-CSLRT", 97),
    ):
        report = "results.json" if kind == "fresh_sentence" else f"{kind}_results.json"
        folder = "fresh_sentence_benchmark" if kind == "fresh_sentence" else "model_benchmark"
        path = REPORTS_DIR / folder / report
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = payload["models"]["extra_trees"]["test"] if kind == "fresh_sentence" else payload["held_out_candidate"]
        except FileNotFoundError:
            continue
        scores[kind] = {"name": name, "dataset": dataset, "classes": classes, **result}
    return list(scores.values())


@app.post("/api/animate")
def animate(data: AnimationRequest):
    if data.allow_mapping and data.mode == "phrase":
        if clean_text(data.text) not in sentence_prompts():
            try:
                translate_to_gloss(data.text)
            except ValueError:
                suggested = suggest_phrase(data.text)
                if suggested:
                    return {"suggestedPhrase": suggested}
    try:
        return generate_animation(data.text, single_word=data.mode == "word")
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


def media_type(request):
    return request.headers.get("content-type", "").partition(";")[0].strip().lower()


async def write_media(request, path, limit):
    total = 0
    with path.open("wb") as output:
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise HTTPException(413, "The recording is too large. Try a shorter clip.")
            output.write(chunk)
    if total == 0:
        raise HTTPException(422, "The recording is empty.")


def recognize_video(path, mode):
    with path.open("rb") as input_file:
        header = input_file.read(12)
    valid = header.startswith(b"\x1a\x45\xdf\xa3") if path.suffix == ".webm" else header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    if not valid:
        raise ValueError("The clip could not be read. Use a WebM, MP4, or MOV recording.")
    started = perf_counter()
    if mode == "word":
        label, confidence, candidates = predict_word_video(path)
    else:
        label, candidates = predict_sentence_video(path, full_corpus=mode == "sentence")
        confidence = next((score for name, score in candidates if name == label), None)
    return {
        "text": label, "confidence": confidence, "candidates": candidates,
        "processingMs": round((perf_counter() - started) * 1000),
    }


@app.post("/api/recognize/{mode}")
async def recognize(request: Request, mode: Literal["word", "phrase", "sentence"]):
    suffix = VIDEO_TYPES.get(media_type(request))
    if suffix is None:
        raise HTTPException(415, "Use a WebM, MP4, or MOV clip.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / f"sign.{suffix}"
        await write_media(request, path, 25 * 1024 * 1024)
        try:
            return await run_in_threadpool(recognize_video, path, mode)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except Exception as error:
            logger.exception("ISL recognition failed")
            raise HTTPException(500, "Sign recognition failed. Try another clip.") from error


def recognize_audio(path, format_name):
    try:
        audio = subprocess.run(
            [which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-f", format_name,
             "-i", str(path), "-t", "15", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
            capture_output=True, check=True, timeout=15,
        ).stdout
    except FileNotFoundError as error:
        raise HTTPException(503, "FFmpeg is required for microphone transcription. You can type your response.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, "The audio recording could not be read.") from error
    if not audio:
        raise HTTPException(422, "No audio was detected.")
    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 15
    try:
        text = recognizer.recognize_google(sr.AudioData(audio, 16000, 2), language="en-IN")
        return {"text": text.strip()}
    except sr.UnknownValueError as error:
        raise HTTPException(422, "Speech was unclear. Try recording again or type your response.") from error
    except sr.RequestError as error:
        raise HTTPException(503, "Speech transcription is unavailable. You can type your response.") from error


@app.post("/api/transcribe")
async def transcribe(request: Request):
    format_name = AUDIO_TYPES.get(media_type(request))
    if format_name is None:
        raise HTTPException(415, "The browser's audio format is unsupported.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "speech"
        await write_media(request, path, 5 * 1024 * 1024)
        return await run_in_threadpool(recognize_audio, path, format_name)


frontend = PROJECT_ROOT / "frontend" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
