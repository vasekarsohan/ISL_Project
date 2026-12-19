"""Compose a continuous landmark timeline from translated ISL glosses."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from signbridge.speech.text import clean_text
from signbridge.paths import ISL_MOTION_BANK_PATH
from signbridge.production.landmarks import FACE_EDGES, POINT_COUNT
from signbridge.production.translator import translate_to_gloss, translate_word_to_gloss


FRAME_RATE = 12
MIN_SIGN_FRAMES = 9
TRANSITION_FRAMES = 3
CLAUSE_PAUSE_FRAMES = 4
VIEW_PATH = Path(__file__).with_name("assets") / "animation.html"


def blend(start, end, fraction):
    visible = np.isfinite(start) & np.isfinite(end)
    return np.where(visible, start * (1 - fraction) + end * fraction, start if fraction < 0.5 else end)


def playable_track(track, frame_count=None):
    if track.ndim != 3 or track.shape[1:] != (POINT_COUNT, 2) or len(track) < 2:
        raise ValueError("The signing-motion data has an invalid landmark layout.")
    # Source takes use different crops. Align before interpolating between poses.
    shoulders = track[:, 1:3]
    centers = shoulders.mean(axis=1)
    widths = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    valid = np.isfinite(widths) & (widths > 1e-4)
    if valid.any():
        indices = np.arange(len(track))
        offsets = np.column_stack([
            np.interp(indices, indices[valid], centers[valid, axis]) for axis in range(2)
        ])
        scales = np.interp(indices, indices[valid], widths[valid])
        track = (track - offsets[:, None, :]) / scales[:, None, None]
    positions = np.linspace(0, len(track) - 1, frame_count or max(MIN_SIGN_FRAMES, len(track)))
    return [blend(track[int(i)], track[min(int(i) + 1, len(track) - 1)], i % 1) for i in positions]


@lru_cache(maxsize=1)
def sentence_prompts():
    path = ISL_MOTION_BANK_PATH.with_name("sentence_prompts.json")
    return json.loads(path.read_text(encoding="utf-8"))


def generate_animation(text, *, single_word=False):
    entry = None if single_word else sentence_prompts().get(clean_text(text))
    if entry:
        with np.load(ISL_MOTION_BANK_PATH.with_name("sentence_motion.npz")) as bank:
            track = bank[entry["track"]]
            frame_count = 1 + round((len(track) - 1) * 24 / entry["fps"])
            values = np.asarray(playable_track(track, frame_count))
        gloss = entry["gloss"]
        return {
            "glosses": [[gloss]], "starts": [0], "labels": [gloss] * len(values),
            "fps": 24, "face_paths": FACE_EDGES,
            "frames": np.where(np.isfinite(values), values.round(4), None).tolist(),
        }

    sentences = translate_word_to_gloss(text) if single_word else translate_to_gloss(text)
    ordered_glosses = dict.fromkeys(gloss for line in sentences for gloss in line)
    try:
        with np.load(ISL_MOTION_BANK_PATH, allow_pickle=False) as bank:
            tracks = {gloss: playable_track(bank[gloss]) for gloss in ordered_glosses}
    except FileNotFoundError as error:
        raise ValueError("The ISL motion bank is missing. Run scripts.build_isl_motion_bank to prepare it.") from error
    except KeyError as error:
        raise ValueError(f"The ISL motion bank is missing a track for {error.args[0]}.") from error

    frames = []
    labels = []
    starts = []
    for index, sentence in enumerate(sentences):
        if index:
            frames.extend([frames[-1]] * CLAUSE_PAUSE_FRAMES)
            labels.extend([labels[-1]] * CLAUSE_PAUSE_FRAMES)
        for gloss in sentence:
            starts.append(len(frames))
            track = tracks[gloss]
            if frames:
                previous = frames[-1]
                frames.extend(blend(previous, track[0], step / (TRANSITION_FRAMES + 1))
                              for step in range(1, TRANSITION_FRAMES + 1))
                labels.extend([gloss] * TRANSITION_FRAMES)
            frames.extend(track)
            labels.extend([gloss] * len(track))

    values = np.asarray(frames)
    return {
        "glosses": sentences,
        "frames": np.where(np.isfinite(values), values.round(4), None).tolist(),
        "labels": labels,
        "starts": starts,
        "fps": FRAME_RATE,
        "face_paths": FACE_EDGES,
    }


def animation_html(animation):
    # The payload contains only numeric landmarks and the engine's fixed gloss labels.
    payload = json.dumps(animation, allow_nan=False, separators=(",", ":"))
    return VIEW_PATH.read_text(encoding="utf-8").replace("__SIGN_ANIMATION__", payload)
