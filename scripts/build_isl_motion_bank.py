"""Extract a small signing-motion bank from the labeled ISL-CSLRT word frames."""

import re

import cv2
import mediapipe as mp
import numpy as np

from signbridge.paths import ISL_MOTION_BANK_PATH, ISL_WORD_FRAMES_DIR
from signbridge.production.landmarks import BODY_POINTS, FACE_POINTS, HAND_POINTS


# Select one ordered take per gloss where the corpus stores multiple numbered takes.
TAKES = {
    "I": ("I_ME_MINE_MY", r"I-\d+\.jpg"),
    "YOU": ("YOU", r"YOU-1(?: \(\d+\))?\.jpg"),
    "ME": ("I_ME_MINE_MY", r"ME-(?:222|333|444|555|666|777)\.jpg"),
    "BRING": ("BRING", r"BRING-\d+\.jpg"),
    "FOOD": ("FOOD", r"FOOD-\d+\.jpg"),
    "WATER": ("WATER", r"WATER \((?:8|9|10|11|12|13|14)\)\.jpg"),
    "HELLO": ("HELLO_HI", r".*\.jpg"),
    "HUNGRY": ("HUNGRY", r"HUNGRY-\d+\.jpg"),
    "THIRSTY": ("THIRSTY", r"THIRSTY-\d+\.jpg"),
    "TIRED": ("TIRED", r"TIRED \(\d+\)\.jpg"),
    "COLD": ("COLD", r"COLD \(\d+\)\.jpg"),
    "HAPPY": ("HAPPY", r"HAPPY \(\d+\)\.jpg"),
    "BORED": ("BORED", r"BORED \(\d+\)\.jpg"),
    "FINE": ("FINE", r"FINE \(\d+\)\.jpg"),
    "GOOD": ("GOOD", r"GOOD \(\d+\)\.jpg"),
}


def frame_number(path):
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else 0


def points(landmarks, indices, image_size):
    if landmarks is None:
        return np.full((len(indices), 2), np.nan, dtype=np.float32)
    return np.array([(landmarks.landmark[i].x, landmarks.landmark[i].y) for i in indices]) * image_size


def extract_take(model, folder, pattern):
    paths = sorted(
        (p for p in (ISL_WORD_FRAMES_DIR / folder).iterdir() if re.fullmatch(pattern, p.name, re.IGNORECASE)),
        key=frame_number,
    )
    frames = []
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        result = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image_size = np.array(frame.shape[:2][::-1])
        frames.append(np.concatenate((
            points(result.pose_landmarks, BODY_POINTS, image_size),
            points(result.left_hand_landmarks, range(HAND_POINTS), image_size),
            points(result.right_hand_landmarks, range(HAND_POINTS), image_size),
            points(result.face_landmarks, FACE_POINTS, image_size),
        )))

    if len(frames) < 2:
        raise ValueError(f"No usable motion sequence in {folder}.")
    motion = np.asarray(frames, dtype=np.float32)
    shoulders = motion[:, 1:3]
    shoulder_widths = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    scale = np.nanmedian(shoulder_widths)
    center = np.nanmedian(shoulders.mean(axis=1), axis=0)
    hand_points = motion[:, len(BODY_POINTS):len(BODY_POINTS) + HAND_POINTS * 2]
    detected = np.isfinite(hand_points).any(axis=(1, 2)).mean()
    if not np.isfinite(scale) or scale <= 1 or detected < 0.60:
        raise ValueError(f"Motion quality is too low for {folder}. Hand coverage {detected:.0%}.")
    print(f"{folder}: {len(frames)} frames, hand coverage {detected:.0%}", flush=True)
    return (motion - center) / scale


def main():
    with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=1, min_detection_confidence=0.45) as model:
        bank = {gloss: extract_take(model, folder, pattern) for gloss, (folder, pattern) in TAKES.items()}
    ISL_MOTION_BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ISL_MOTION_BANK_PATH, **bank)
    print(f"Saved {len(bank)} motion tracks to {ISL_MOTION_BANK_PATH}")


if __name__ == "__main__":
    main()
