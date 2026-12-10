"""Extract new landmarks from the source videos on the fixed sentence split."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import cv2
import numpy as np
import pandas as pd

from scripts.prepare_full_sentence_benchmark import REPORT_DIR, valid_landmarks
from signbridge.paths import PROJECT_ROOT, REPORTS_DIR, SENTENCE_DATA_DIR
from signbridge.recognition.pose_landmarks import open_sentence_detectors, process_frame
from signbridge.recognition.video import FEATURES, FRAMES


FRESH_REPORT_DIR = REPORTS_DIR / "fresh_sentence_benchmark"
FRESH_LANDMARK_DIR = SENTENCE_DATA_DIR / "fresh_video_landmarks"


def extract_video_landmarks(path, hands, pose):
    """Decode forward and run MediaPipe at the original model's 16 sample indices."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or count <= 0:
            raise ValueError("The source video could not be opened or has no readable frames.")
        indices = np.linspace(0, count - 1, FRAMES, dtype=int)
        sequence = np.zeros((FRAMES, FEATURES), dtype=np.float32)
        previous_index = -1
        features = None
        for slot, index in enumerate(indices):
            if index != previous_index:
                for _ in range(previous_index + 1, index + 1):
                    if not capture.grab():
                        raise ValueError(f"Could not decode source frame {index}.")
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    raise ValueError(f"Could not read sampled frame {index}.")
                features, _ = process_frame(frame, hands, pose)
                previous_index = index
            sequence[slot] = features
        if not np.isfinite(sequence).all():
            raise ValueError("MediaPipe returned non-finite landmarks.")
        return sequence
    finally:
        capture.release()


def cache_path(source, relative_path):
    stat = source.stat()
    key = f"{relative_path}:{stat.st_size}:{stat.st_mtime_ns}"
    return FRESH_LANDMARK_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.npy"


def save_array(path, array):
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as temporary:
        np.save(temporary, array, allow_pickle=False)
    staged = Path(temporary.name)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def extract_batch(batch, progress):
    with open_sentence_detectors() as (hands, pose):
        for record, source, destination in batch:
            try:
                sequence = extract_video_landmarks(source, hands, pose)
                save_array(destination, sequence)
                record["landmark_path"] = destination.relative_to(PROJECT_ROOT).as_posix()
                record["status"] = "extracted"
            except (OSError, ValueError, cv2.error) as error:
                record["status"] = "extraction_failed"
                record["detail"] = str(error)
            progress()


def add_quality_metrics(record):
    if not record["landmark_path"]:
        return
    fresh = np.load(PROJECT_ROOT / record["landmark_path"], allow_pickle=False)
    record["frames_with_hands"] = int(np.any(fresh[:, :126], axis=1).sum())
    record["frames_with_pose"] = int(np.any(fresh[:, 126:], axis=1).sum())
    record["fresh_digest"] = hashlib.sha256(fresh.tobytes()).hexdigest()
    earlier = valid_landmarks(PROJECT_ROOT / record["previous_landmarks"])
    if earlier is not None:
        record["previous_frames_with_hands"] = int(np.any(earlier[:, :126], axis=1).sum())
        record["identical_to_previous"] = bool(np.array_equal(fresh, earlier))
    if not record["frames_with_hands"]:
        record["status"] = "no_hands"
        record["detail"] = "Hand landmarks were absent from all 16 sampled frames."


def prepare(workers, resume):
    split = pd.read_csv(REPORT_DIR / "splits.csv")
    records = split.rename(columns={"landmark_path": "previous_landmarks"}).to_dict("records")
    FRESH_LANDMARK_DIR.mkdir(parents=True, exist_ok=True)
    queue = []
    for record in records:
        relative = record["video_path"]
        source = PROJECT_ROOT / relative
        destination = cache_path(source, relative)
        record.update(landmark_path="", status="pending", detail="")
        if resume and valid_landmarks(destination) is not None:
            record["landmark_path"] = destination.relative_to(PROJECT_ROOT).as_posix()
            record["status"] = "extracted"
        else:
            queue.append((record, source, destination))
    print(f"Extracting {len(queue)} of {len(records)} clips from the source videos.", flush=True)

    count = 0
    lock = Lock()

    def progress():
        nonlocal count
        with lock:
            count += 1
            if count % 25 == 0 or count == len(queue):
                print(f"Processed {count}/{len(queue)} original clips.", flush=True)

    if queue:
        cv2.setNumThreads(1)
        batches = [queue[index::workers] for index in range(min(workers, len(queue)))]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(lambda batch: extract_batch(batch, progress), batches))

    for record in records:
        add_quality_metrics(record)
    inventory = pd.DataFrame(records)
    ready = inventory.loc[inventory.status.eq("extracted")].copy()
    overlapping = ready.groupby("fresh_digest").split.nunique().loc[lambda partitions: partitions > 1].index
    overlap_rows = ready.loc[ready.fresh_digest.isin(overlapping)].index
    inventory.loc[overlap_rows, "status"] = "duplicate_across_splits"
    ready = ready.drop(overlap_rows)
    if ready.split.nunique() != 3:
        raise ValueError("Fresh extraction left one or more partitions without usable clips.")
    # Every evaluation class must still have an example in the training split.
    missing_classes = set(ready.label) - set(ready.loc[ready.split.eq("train"), "label"])
    inventory.loc[ready.index[ready.label.isin(missing_classes)], "status"] = "no_training_example"
    ready = ready.loc[~ready.label.isin(missing_classes)]

    comparable = inventory.dropna(subset=["previous_frames_with_hands", "frames_with_hands"])
    coverage_change = comparable.frames_with_hands - comparable.previous_frames_with_hands
    summary = {
        "source_clips": len(records), "reused_from_fresh_run": len(records) - len(queue),
        "fresh_extraction_status": inventory.status.value_counts().to_dict(),
        "previous_split": split.split.value_counts().to_dict(),
        "fresh_split": ready.split.value_counts().to_dict(),
        "same_clips_as_previous": len(ready) == len(split),
        "identical_landmark_arrays": int(comparable.identical_to_previous.eq(True).sum()),
        "comparable_landmark_arrays": len(comparable),
        "clips_with_more_hand_frames": int((coverage_change > 0).sum()),
        "clips_with_fewer_hand_frames": int((coverage_change < 0).sum()),
        "mean_frames_with_hands_previous": float(comparable.previous_frames_with_hands.mean()),
        "mean_frames_with_hands_fresh": float(comparable.frames_with_hands.mean()),
    }
    FRESH_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(FRESH_REPORT_DIR / "extraction.csv", index=False)
    ready.to_csv(FRESH_REPORT_DIR / "splits.csv", index=False)
    (FRESH_REPORT_DIR / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9), metavar="1-8")
    parser.add_argument("--resume", action="store_true", help="Reuse only verified files created by this fresh extraction.")
    args = parser.parse_args()
    prepare(args.workers, args.resume)
