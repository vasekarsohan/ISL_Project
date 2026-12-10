"""Compare candidate classifiers with development CV, then score the held-out split."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.prepare_model_benchmark import BENCHMARK_DIR, SEED
from scripts.train_sentences import create_model
from signbridge.paths import PROJECT_ROOT, WORD_DATA_DIR
from signbridge.recognition.motion import motion_features
from signbridge.recognition.temporal import temporal_segment_features


EXPERIMENT_MODELS = PROJECT_ROOT / "models" / "experiments"


def load_benchmark(task):
    records = pd.read_csv(BENCHMARK_DIR / f"{task}_splits.csv")
    if task == "word":
        source = np.load(WORD_DATA_DIR / "amrita_X.npy", mmap_mode="r")
        sequences = source[records.array_index.to_numpy()]
    else:
        sequences = np.stack([np.load(PROJECT_ROOT / path) for path in records.landmark_path])
    return records, sequences


def candidates(task):
    options = {
        "temporal_svm": ("temporal", make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", random_state=SEED))),
        "motion_svm": ("motion", make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", random_state=SEED))),
        "combined_svm": ("combined", make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", random_state=SEED))),
        "motion_trees": ("motion", ExtraTreesClassifier(n_estimators=240, n_jobs=4, class_weight="balanced", random_state=SEED)),
    }
    if task == "sentence":
        options["current_forest_refit"] = ("temporal", create_model().set_params(n_jobs=4))
    return options


def scores(y, predicted):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "correct": int(np.count_nonzero(y == predicted)),
        "clips": len(y),
    }


def train(task):
    records, sequences = load_benchmark(task)
    dev = records.split.ne("test").to_numpy()
    test = ~dev
    labels = records.label.to_numpy()
    temporal = np.stack([temporal_segment_features(x) for x in sequences])
    motion = np.stack([motion_features(x) for x in sequences])
    features = {"temporal": temporal, "motion": motion, "combined": np.column_stack([temporal, motion])}
    repeats = 3 if task == "sentence" else 1
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=repeats, random_state=SEED)
    options = candidates(task)
    ranking = []

    for name, (feature_set, estimator) in options.items():
        results = cross_validate(
            estimator, features[feature_set][dev], labels[dev], cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            n_jobs=1, error_score="raise",
        )
        result = {
            "name": name,
            "mean_accuracy": float(results["test_accuracy"].mean()),
            "std_accuracy": float(results["test_accuracy"].std()),
            "mean_macro_f1": float(results["test_macro_f1"].mean()),
        }
        ranking.append(result)
        print(f"{task} CV: {result}", flush=True)

    ranking.sort(key=lambda result: (result["mean_macro_f1"], result["mean_accuracy"]), reverse=True)
    selected = next(item["name"] for item in ranking if item["name"] != "current_forest_refit")
    picked_features, estimator = options[selected]
    if selected.endswith("_svm"):
        estimator.set_params(svc__probability=True)
    estimator.fit(features[picked_features][dev], labels[dev])
    predicted = estimator.predict(features[picked_features][test])
    result = {
        "selected_on_development_cv": selected,
        "features": picked_features,
        "cv_folds": 3 * repeats,
        "development_cv": ranking,
        "held_out_candidate": scores(labels[test], predicted),
    }
    predictions = records.loc[test, ["label", "video_path"]].assign(candidate_prediction=predicted)

    if task == "sentence":
        _, baseline = options["current_forest_refit"]
        baseline.fit(temporal[dev], labels[dev])
        comparison = baseline.predict(temporal[test])
        result["held_out_current_forest_refit"] = scores(labels[test], comparison)
        predictions["baseline_prediction"] = comparison

    EXPERIMENT_MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": picked_features, "estimator": estimator}, EXPERIMENT_MODELS / f"{task}_candidate.joblib", compress=3)
    predictions.to_csv(BENCHMARK_DIR / f"{task}_predictions.csv", index=False)
    (BENCHMARK_DIR / f"{task}_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{task} holdout: {json.dumps(result, indent=2)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("word", "sentence"))
    train(parser.parse_args().task)


if __name__ == "__main__":
    main()
