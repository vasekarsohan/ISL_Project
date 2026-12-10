"""Extract pose-guided landmarks for the labeled sentence corpus."""

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from signbridge.paths import PROJECT_ROOT, REPORTS_DIR, SENTENCE_DATA_DIR
from signbridge.recognition.pose_landmarks import (
    INPUT_IS_MIRRORED,
    open_sentence_detectors,
    process_frame,
)
from signbridge.recognition.video import FEATURES, FRAMES

MAPPING_CSV = SENTENCE_DATA_DIR / "video_mapping.csv"
OUTPUT_DIR = SENTENCE_DATA_DIR / "landmarks"
REPORT_DIR = REPORTS_DIR / "landmark_extraction"
MANIFEST_PATH = REPORT_DIR / "sentence_landmark_manifest.csv"
FRAME_REPORT_PATH = REPORT_DIR / "sentence_landmark_frame_details.csv"


def find_column(columns, candidates, description):
    normalized = {str(col).strip().lower(): col for col in columns}

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    for col in columns:
        name = str(col).strip().lower()
        if any(candidate in name for candidate in candidates):
            return col

    raise ValueError(
        f"Could not identify {description} column. "
        f"CSV columns: {list(columns)}"
    )


def resolve_video_path(value):
    path = Path(str(value).strip().strip('"'))
    return path if path.is_absolute() else PROJECT_ROOT / path


def safe_stem(path):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")


def process_video(video_path, hands_model, pose_model):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("Video has no readable frames.")

        frame_indices = np.linspace(
            0, total_frames - 1, FRAMES, dtype=int
        )

        sequences = []
        frame_details = []

        for sample_number, frame_index in enumerate(frame_indices, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()

            if not ok or frame is None:
                sequences.append(np.zeros(FEATURES, dtype=np.float32))
                frame_details.append({
                    "sample_number": sample_number,
                    "source_frame_index": int(frame_index),
                    "frame_read": False,
                    "left_hand_detected": False,
                    "right_hand_detected": False,
                    "any_hand_detected": False,
                    "both_hands_detected": False,
                    "pose_detected": False,
                    "detection_method": "frame_read_failed",
                })
                continue

            features, details = process_frame(frame, hands_model, pose_model)
            sequences.append(features)

            frame_details.append({
                "sample_number": sample_number,
                "source_frame_index": int(frame_index),
                "frame_read": True,
                **details,
            })

        sequence = np.asarray(sequences, dtype=np.float32)

        if sequence.shape != (FRAMES, FEATURES):
            raise ValueError(f"Unexpected sequence shape: {sequence.shape}")

        if not np.isfinite(sequence).all():
            raise ValueError("Sequence contains NaN or infinity.")

        return sequence, total_frames, frame_details

    finally:
        cap.release()


def main():
    if not MAPPING_CSV.exists():
        raise FileNotFoundError(f"Mapping CSV not found: {MAPPING_CSV}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MAPPING_CSV)

    video_col = find_column(
        df.columns,
        ["video_path", "file_path", "filepath", "file location", "video", "path"],
        "video path"
    )
    gloss_col = find_column(
        df.columns,
        ["gloss", "sign glosses", "isl_gloss", "label", "sign"],
        "gloss/label"
    )

    sentence_col = None
    for col in df.columns:
        if str(col).strip().lower() in ("sentence", "sentences", "english_sentence"):
            sentence_col = col
            break

    print("=" * 72)
    print("FINAL POSE-GUIDED SENTENCE LANDMARK EXTRACTION")
    print("=" * 72)
    print("Mapping rows:", len(df))
    print("Video column:", video_col)
    print("Gloss column:", gloss_col)
    print("Output folder:", OUTPUT_DIR)
    print("Input mirrored:", INPUT_IS_MIRRORED)
    print("Frames per video:", FRAMES)
    print("Features per frame:", FEATURES)
    print("Starting extraction...\n")

    records = []
    frame_records = []

    with open_sentence_detectors() as (hands_model, pose_model):
        total = len(df)

        for row_number, (_, row) in enumerate(df.iterrows(), start=1):
            raw_path = row[video_col]
            gloss_value = row[gloss_col]
            sentence_value = row[sentence_col] if sentence_col else ""

            gloss = "" if pd.isna(gloss_value) else str(gloss_value).strip()
            sentence = (
                "" if pd.isna(sentence_value)
                else str(sentence_value).strip()
            )

            record = {
                "mapping_row": row_number,
                "video_path": "" if pd.isna(raw_path) else str(raw_path),
                "video_name": "",
                "sentence": sentence,
                "gloss": gloss,
                "landmark_path": "",
                "status": "failed",
                "error": "",
            }

            try:
                if pd.isna(raw_path) or not str(raw_path).strip():
                    raise ValueError("Video path is empty.")

                if not gloss or gloss.lower() == "nan":
                    raise ValueError("Gloss is empty; cannot assign a label.")

                video_path = resolve_video_path(raw_path)
                record["video_name"] = video_path.name

                if not video_path.exists():
                    raise FileNotFoundError(f"Video not found: {video_path}")

                # Unique output name by mapping row, avoiding collisions
                # when multiple recordings share the same video stem.
                output_path = OUTPUT_DIR / (
                    f"sentence_{row_number:04d}_{safe_stem(video_path)}.npy"
                )

                sequence, total_frames, details = process_video(
                    video_path, hands_model, pose_model
                )

                np.save(output_path, sequence)

                left_count = sum(d["left_hand_detected"] for d in details)
                right_count = sum(d["right_hand_detected"] for d in details)
                any_count = sum(d["any_hand_detected"] for d in details)
                both_count = sum(d["both_hands_detected"] for d in details)
                pose_count = sum(d["pose_detected"] for d in details)

                record.update({
                    "landmark_path": output_path.relative_to(PROJECT_ROOT).as_posix(),
                    "status": "success",
                    "error": "",
                    "total_source_frames": total_frames,
                    "frames_sampled": len(details),
                    "left_hand_detected_frames": int(left_count),
                    "right_hand_detected_frames": int(right_count),
                    "any_hand_detected_frames": int(any_count),
                    "both_hands_detected_frames": int(both_count),
                    "pose_detected_frames": int(pose_count),
                    "feature_shape": str(sequence.shape),
                    "input_is_mirrored": INPUT_IS_MIRRORED,
                })

                for detail in details:
                    frame_records.append({
                        "mapping_row": row_number,
                        "video_name": video_path.name,
                        "gloss": gloss,
                        **detail,
                    })

                print(
                    f"[{row_number}/{total}] OK | {gloss} | "
                    f"hands {any_count}/16 | pose {pose_count}/16 | "
                    f"{video_path.name}"
                )

            except Exception as exc:
                record["error"] = str(exc)
                print(
                    f"[{row_number}/{total}] FAILED | "
                    f"{record['video_name'] or raw_path} | {exc}"
                )

            records.append(record)

            # Save progress after every video.
            pd.DataFrame(records).to_csv(MANIFEST_PATH, index=False)
            pd.DataFrame(frame_records).to_csv(
                FRAME_REPORT_PATH, index=False
            )

    results = pd.DataFrame(records)
    successful = int((results["status"] == "success").sum())
    failed = int((results["status"] == "failed").sum())

    print("\n" + "=" * 72)
    print("EXTRACTION FINISHED")
    print("=" * 72)
    print("Total mapping rows:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Landmark output:", OUTPUT_DIR)
    print("Manifest:", MANIFEST_PATH)
    print("Frame details:", FRAME_REPORT_PATH)
    print("Expected shape per video:", (FRAMES, FEATURES))


if __name__ == "__main__":
    main()
