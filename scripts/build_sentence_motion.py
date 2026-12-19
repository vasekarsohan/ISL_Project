"""Build sentence avatar tracks from the audited ISL-CSLTR clip inventory."""

import csv
import json
from collections import defaultdict

import mediapipe as mp
import cv2
import numpy as np

from signbridge.paths import PROJECT_ROOT, DATA_DIR, REPORTS_DIR
from signbridge.production.landmarks import BODY_POINTS, FACE_POINTS, POINT_COUNT
from signbridge.speech.text import clean_text


def build(face_model):
    groups = defaultdict(list)
    with (REPORTS_DIR / "fresh_sentence_benchmark/extraction.csv").open() as source:
        for row in csv.DictReader(source):
            if row["status"] == "extracted":
                groups[clean_text(row["sentence"])].append(row)

    tracks = {}
    prompts = {}
    for key, takes in sorted(groups.items()):
        row = max(takes, key=lambda r: (int(r["frames_with_hands"]), int(r["frames_with_pose"]), r["video_path"]))
        raw = np.load(PROJECT_ROOT / row["landmark_path"])
        clip = cv2.VideoCapture(str(PROJECT_ROOT / row["video_path"]))
        try:
            size = np.array([clip.get(cv2.CAP_PROP_FRAME_WIDTH), clip.get(cv2.CAP_PROP_FRAME_HEIGHT)])
            duration = clip.get(cv2.CAP_PROP_FRAME_COUNT) / clip.get(cv2.CAP_PROP_FPS)
        finally:
            clip.release()
        points = np.full((len(raw), POINT_COUNT, 2), np.nan, dtype=np.float32)
        hands = raw[:, :126].reshape(len(raw), 42, 3)
        pose = raw[:, 126:].reshape(len(raw), 33, 4)[:, BODY_POINTS]
        points[:, :9] = np.where(pose[:, :, 3:] > 0.25, pose[:, :, :2] * size, np.nan)
        points[:, 9:51] = np.where(hands.any(axis=2, keepdims=True), hands[:, :, :2] * size, np.nan)
        # Extract facial motion at the same sample positions as the hand tracks.
        from signbridge.recognition.video import extract_video_frames
        for i, image in enumerate(extract_video_frames(PROJECT_ROOT / row["video_path"])):
            if image is None:
                continue
            if image.shape[1] > 640:
                image = cv2.resize(image, (640, round(640 * image.shape[0] / image.shape[1])))
            result = face_model.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if result.multi_face_landmarks:
                face = result.multi_face_landmarks[0].landmark
                points[i, 51:] = np.array([(face[j].x, face[j].y) for j in FACE_POINTS]) * size
        track = f"sentence_{len(tracks)}"
        tracks[track] = points
        prompts[key] = dict(track=track, gloss=row["label"], prompt=row["sentence"], fps=float(np.clip((len(raw) - 1) / duration, 2, 12)),
                            source=row["video_path"])
    dest = DATA_DIR / "production"
    np.savez_compressed(dest / "sentence_motion.npz", **tracks)
    (dest / "sentence_prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as model:
        build(model)

