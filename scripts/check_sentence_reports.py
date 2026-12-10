"""Check the fresh-video benchmark without distributing the training corpus."""

import csv
import json
import math
from collections import Counter
from pathlib import Path


REPORTS = Path(__file__).resolve().parents[1] / "reports"
FRESH = REPORTS / "fresh_sentence_benchmark"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def main():
    rows = read_csv(FRESH / "splits.csv")
    audit = json.loads((FRESH / "audit.json").read_text(encoding="utf-8"))
    results = json.loads((FRESH / "results.json").read_text(encoding="utf-8"))
    counts = Counter(row["split"] for row in rows)
    assert counts == audit["fresh_split"] and set(counts) == {"train", "validation", "test"}
    assert len({row["video_path"] for row in rows}) == len(rows), "Repeated source clip"
    labels = {row["label"] for row in rows if row["split"] == "train"}
    assert len(labels) == results["classes"] > 0
    partitions = {}
    for row in rows:
        assert row["label"] in labels and row["status"] == "extracted"
        assert row["landmark_path"].startswith("data/sentences/fresh_video_landmarks/")
        for key in ("duplicate_group", "fresh_digest"):
            identity = (key, row[key])
            assert row[key] and partitions.setdefault(identity, row["split"]) == row["split"], identity
    if audit["same_clips_as_previous"]:
        previous = read_csv(REPORTS / "full_sentence_benchmark" / "splits.csv")
        def identities(records):
            return Counter((r["video_path"], r["label"], r["split"]) for r in records)
        assert identities(previous) == identities(rows), "The fixed split changed"

    predictions = read_csv(FRESH / "predictions.csv")
    expected = Counter((r["video_path"], r["label"]) for r in rows if r["split"] == "test")
    assert Counter((r["video_path"], r["label"]) for r in predictions) == expected
    assert results["selected_by_validation_macro_f1"] in results["models"]
    for name, metrics in results["models"].items():
        assert all(row[name] in labels for row in predictions), name
        correct = sum(row[name] == row["label"] for row in predictions)
        test = metrics["test"]
        assert test["correct"] == correct and test["clips"] == len(predictions), name
        assert math.isclose(test["accuracy"], correct / len(predictions)), name
    print(f"Verified {len(rows)} clips, {len(labels)} glosses and {len(predictions)} test predictions per model.")


if __name__ == "__main__":
    main()
