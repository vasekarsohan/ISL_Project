"""Inventory the sentence corpus, reuse its landmarks, and split usable clips."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd

from scripts.extract_sentence_landmarks import process_video, safe_stem
from scripts.prepare_model_benchmark import SEED, assign_duplicate_groups
from signbridge.paths import ISL_SENTENCE_CLIPS_DIR, PROJECT_ROOT, REPORTS_DIR, SENTENCE_DATA_DIR
from signbridge.recognition.pose_landmarks import open_sentence_detectors
from signbridge.recognition.video import FEATURES, FRAMES


REPORT_DIR = REPORTS_DIR / "full_sentence_benchmark"
CACHE_DIR = SENTENCE_DATA_DIR / "full_corpus_landmarks"
FORMATS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FOLDER_ALIASES = {"which collegeschool are you from": "which college school are you from"}
LABEL_REVIEW = {("can i help you", "cannot help.mp4"): "Filename conflicts with the folder's positive gloss."}


def corpus_records():
    metadata = ISL_SENTENCE_CLIPS_DIR.parent / "corpus_csv_files" / "ISL Corpus sign glosses.csv"
    official = pd.read_csv(metadata).dropna(subset=["Sentence", "SIGN GLOSSES"])
    annotations = {row["Sentence"].strip().casefold(): row["SIGN GLOSSES"].strip() for _, row in official.iterrows()}
    mapping = pd.read_csv(SENTENCE_DATA_DIR / "video_mapping.csv")
    paths = list(mapping.video_path)
    archived = {
        path.casefold(): (row, SENTENCE_DATA_DIR / "landmarks" / f"sentence_{index:04d}_{safe_stem(Path(path))}.npy")
        for index, (path, row) in enumerate(zip(paths, mapping["SIGN GLOSSES"]), start=1)
    }

    records = []
    for path in sorted(ISL_SENTENCE_CLIPS_DIR.glob("*/*"), key=lambda item: str(item).casefold()):
        if not path.is_file() or path.suffix.lower() not in FORMATS:
            continue
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        folder = path.parent.name.casefold()
        sentence = FOLDER_ALIASES.get(folder, folder)
        label = annotations.get(sentence, "")
        cached_label, cached_path = archived.get(relative.casefold(), (None, None))
        note = LABEL_REVIEW.get((folder, path.name.casefold()), "")
        if not label:
            note = "No matching sentence in the corpus annotation table."
        elif cached_label is not None and label != str(cached_label).strip():
            note = f"Local mapping says {cached_label!r}; corpus annotation says {label!r}."
        records.append({
            "video_path": relative, "sentence": sentence, "label": label, "previously_mapped": cached_path is not None,
            "landmark_path": cached_path.relative_to(PROJECT_ROOT).as_posix() if cached_path else "",
            "status": "label_review" if note else "pending", "detail": note,
        })
    return records


def valid_landmarks(path):
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if array.shape == (FRAMES, FEATURES) and np.isfinite(array).all():
        return array
    return None


def accept_landmarks(record, path, sequence):
    present = (sequence[:, :126] != 0).any(axis=1)
    record["landmark_path"] = path.relative_to(PROJECT_ROOT).as_posix()
    record["frames_with_hands"] = int(present.sum())
    if present.any():
        record["status"] = "usable"
    else:
        record["status"] = "no_hands"
        record["detail"] = "Hand landmarks were absent from all sampled frames."


def extract_batch(batch):
    with open_sentence_detectors() as (hands, pose):
        for record, source, destination in batch:
            try:
                sequence, _, _ = process_video(source, hands, pose)
            except (OSError, ValueError, cv2.error) as error:
                record["status"] = "unreadable"
                record["detail"] = str(error)
                continue
            with NamedTemporaryFile(dir=CACHE_DIR, suffix=".npy", delete=False) as temporary:
                np.save(temporary, sequence, allow_pickle=False)
            staged = Path(temporary.name)
            try:
                staged.replace(destination)
            finally:
                staged.unlink(missing_ok=True)
            accept_landmarks(record, destination, sequence)


def assign_landmarks(records, workers):
    queue = []
    for record in records:
        if record["status"] != "pending":
            continue
        cached = PROJECT_ROOT / record["landmark_path"] if record["landmark_path"] else None
        sequence = valid_landmarks(cached) if cached else None
        if sequence is None:
            source = PROJECT_ROOT / record["video_path"]
            # Edits to a source clip invalidate its newly extracted cache.
            with source.open("rb") as video:
                digest = hashlib.file_digest(video, "sha256").hexdigest()
            cached = CACHE_DIR / f"{digest}.npy"
            sequence = valid_landmarks(cached)
            if sequence is None:
                queue.append((record, source, cached))
                continue
        accept_landmarks(record, cached, sequence)

    print(f"Reused {sum(record['status'] == 'usable' for record in records)} landmark sequences. Checking {len(queue)} other clips.", flush=True)
    if queue:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cv2.setNumThreads(1)
        batches = [queue[index:index + 8] for index in range(0, len(queue), 8)]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for completed, _ in enumerate(executor.map(extract_batch, batches), start=1):
                if completed % 4 == 0 or completed == len(batches):
                    print(f"Landmark extraction checked {min(completed * 8, len(queue))}/{len(queue)} clips.", flush=True)


def make_splits(inventory):
    usable = inventory.loc[inventory.status.eq("usable")].copy()
    if usable.empty:
        raise ValueError("No usable landmarks were found in the sentence corpus.")
    arrays = np.stack([np.load(PROJECT_ROOT / path, allow_pickle=False) for path in usable.landmark_path])
    usable["duplicate_group"] = assign_duplicate_groups(usable, arrays)
    inventory["duplicate_group"] = usable["duplicate_group"].astype("Int64")
    conflicts = usable.groupby("duplicate_group").label.nunique().loc[lambda sizes: sizes > 1].index
    conflict_rows = usable.loc[usable.duplicate_group.isin(conflicts)].index
    inventory.loc[conflict_rows, "status"] = "duplicate_label_conflict"
    consistent = usable.drop(conflict_rows)
    unique = consistent.drop_duplicates("duplicate_group")
    inventory.loc[consistent.index.difference(unique.index), "status"] = "duplicate_recording"

    rng = np.random.default_rng(SEED)
    for _, group in unique.groupby("label", sort=True):
        if len(group) < 3:
            inventory.loc[group.index, "status"] = "insufficient_unique_clips"
            continue
        indices = rng.permutation(group.index)
        inventory.loc[indices[0], "split"] = "test"
        inventory.loc[indices[1], "split"] = "validation"
        inventory.loc[indices[2:], "split"] = "train"
    return inventory.loc[inventory.split.notna()].copy()


def prepare(workers):
    records = corpus_records()
    print(f"Found {len(records)} videos across {len({record['sentence'] for record in records})} sentence folders.", flush=True)
    assign_landmarks(records, workers)
    inventory = pd.DataFrame(records).assign(split=pd.Series(dtype="string"))
    splits = make_splits(inventory)
    summary = {
        "raw_clips": len(inventory), "raw_folders": int(inventory.sentence.nunique()),
        "previously_mapped_clips": int(inventory.previously_mapped.sum()),
        "included_newly_mapped_clips": int((~splits.previously_mapped).sum()),
        "gloss_classes": int(splits.label.nunique()), "splits": splits.split.value_counts().to_dict(),
        "inventory_status": inventory.status.value_counts().to_dict(),
        "evaluation_unit": "clip; the corpus lacks verified signer IDs for this benchmark",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(REPORT_DIR / "inventory.csv", index=False)
    splits.to_csv(REPORT_DIR / "splits.csv", index=False)
    (REPORT_DIR / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), metavar="1-8")
    prepare(parser.parse_args().workers)
