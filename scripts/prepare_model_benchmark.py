"""Build reproducible clip-level splits for the two supported vocabularies."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.train_sentences import CLASSES
from signbridge.paths import PROJECT_ROOT, REPORTS_DIR, SENTENCE_SPLIT_DIR, WORD_DATA_DIR


BENCHMARK_DIR = REPORTS_DIR / "model_benchmark"
SEED = 42


def load_records(task):
    if task == "word":
        records = pd.read_csv(WORD_DATA_DIR / "video_index.csv")
        arrays = np.load(WORD_DATA_DIR / "amrita_X.npy", mmap_mode="r")
        labels = np.load(WORD_DATA_DIR / "amrita_y.npy")
        classes = np.load(WORD_DATA_DIR / "amrita_classes.npy", allow_pickle=True)
        assert records.array_index.tolist() == list(range(len(arrays)))
        assert np.array_equal(records.label, classes[labels])
        _, test_indices = train_test_split(
            records.index, test_size=0.20, random_state=SEED, stratify=labels,
        )
        records["old_split"] = np.where(records.index.isin(test_indices), "test", "development")
        return records, arrays

    records = pd.concat([
        pd.read_csv(SENTENCE_SPLIT_DIR / f"{name}.csv").assign(old_split=name)
        for name in ("train", "validation", "test")
    ], ignore_index=True)
    records = records[records.gloss.isin(CLASSES)].rename(columns={"gloss": "label"}).reset_index(drop=True)
    arrays = np.stack([np.load(PROJECT_ROOT / path) for path in records.landmark_path])
    return records, arrays


def assign_duplicate_groups(records, arrays):
    parents = list(range(len(records)))
    seen = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, (path, sequence) in enumerate(zip(records.video_path, arrays)):
        with (PROJECT_ROOT / path).open("rb") as video:
            video_hash = hashlib.file_digest(video, "sha256").hexdigest()
        landmark_hash = hashlib.sha256(sequence.astype(np.float32).tobytes()).hexdigest()
        for digest in (("video", video_hash), ("landmarks", landmark_hash)):
            prior = seen.setdefault(digest, index)
            parents[root(index)] = root(prior)

    return [root(index) for index in range(len(records))]


def split_records(records, task):
    rng = np.random.default_rng(SEED)
    parts = {}
    for _, group in records.groupby("label", sort=True):
        indices = rng.permutation(group.index)
        test_count = 2 if task == "sentence" else max(1, round(len(indices) * 0.20))
        validation_count = max(1, round((len(indices) - test_count) * 0.20))
        if len(indices) <= test_count + validation_count:
            raise ValueError(f"Too few unique clips to split {group.label.iloc[0]!r}.")
        parts.update(dict.fromkeys(indices[:test_count], "test"))
        parts.update(dict.fromkeys(indices[test_count:test_count + validation_count], "validation"))
        parts.update(dict.fromkeys(indices[test_count + validation_count:], "train"))
    return records.assign(split=records.index.map(parts))


def prepare(task):
    records, arrays = load_records(task)
    records["duplicate_group"] = assign_duplicate_groups(records, arrays)
    groups = records.groupby("duplicate_group")
    conflicts = set(groups.label.nunique().loc[lambda counts: counts > 1].index)
    old_overlap = groups.old_split.agg(lambda split: (split == "test").any() and (split != "test").any())
    retained = records[~records.duplicate_group.isin(conflicts)].drop_duplicates("duplicate_group").copy()
    splits = split_records(retained, task)
    splits.to_csv(BENCHMARK_DIR / f"{task}_splits.csv", index=False)

    summary = {
        "input_clips": len(records),
        "unique_groups": groups.ngroups,
        "cross_label_duplicate_groups_excluded": len(conflicts),
        "old_test_clips_matching_a_development_clip": int(
            (records.duplicate_group.map(old_overlap) & records.old_split.eq("test")).sum()
        ),
        "split_counts": splits.split.value_counts().to_dict(),
        "classes": int(splits.label.nunique()),
        "signer_metadata": "Unavailable for this benchmark",
    }
    print(f"{task}: {summary}", flush=True)
    return summary


def main():
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    audit = {task: prepare(task) for task in ("word", "sentence")}
    (BENCHMARK_DIR / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
