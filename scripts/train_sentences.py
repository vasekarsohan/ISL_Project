"""
ISL Sentence Recognition - Temporal Segment Random Forest

Uses only the existing ISL-CSLTR 8-class split and existing landmark files.
1) Runs 4-fold CV on the 36-video training split.
2) Fits the final model on train + validation (44 videos).
3) Evaluates the held-out test split once (8 videos).
4) Saves the model, predictions, metrics, classification report and confusion matrix.

Run from the project root:
    python -m scripts.train_sentences
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from signbridge.paths import (
    PROJECT_ROOT,
    REPORTS_DIR,
    SENTENCE_CLASSES_PATH,
    SENTENCE_MODEL_DIR,
    SENTENCE_MODEL_PATH,
    SENTENCE_SPLIT_DIR,
)
from signbridge.recognition.temporal import TEMPORAL_FEATURE_COUNT, temporal_segment_features

REPORT_DIR = REPORTS_DIR / "sentence"

TRAIN_CSV = SENTENCE_SPLIT_DIR / "train.csv"
VAL_CSV = SENTENCE_SPLIT_DIR / "validation.csv"
TEST_CSV = SENTENCE_SPLIT_DIR / "test.csv"

SEED = 42
N_SPLITS = 4

CLASSES = [
    "WHAT YOU DO",
    "SERVE FOOD",
    "I LIKE YOU I LOVE YOU",
    "SPEAK SOFTLY",
    "GO SLEEP",
    "YOU BAD",
    "I HELP YOU",
    "I ENJOYED A LOT",
]


def resolve_path(value):
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_split(csv_path, split_name):
    if not csv_path.exists():
        raise FileNotFoundError(f"{split_name} CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"gloss", "landmark_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{split_name} CSV is missing columns: {sorted(missing)}")

    df["gloss"] = df["gloss"].astype(str).str.strip()
    df = df[df["gloss"].isin(CLASSES)].copy()

    X, y, paths = [], [], []
    for _, row in df.iterrows():
        path = resolve_path(row["landmark_path"])
        if not path.exists():
            raise FileNotFoundError(f"Landmark file missing: {path}")

        sequence = np.load(path).astype(np.float32)
        if sequence.shape != (16, 258):
            raise ValueError(f"Wrong sequence shape {sequence.shape}: {path}")
        if not np.isfinite(sequence).all():
            raise ValueError(f"NaN/Inf values found: {path}")

        X.append(temporal_segment_features(sequence))
        y.append(row["gloss"])
        paths.append(path.resolve().relative_to(PROJECT_ROOT).as_posix())

    if not X:
        raise ValueError(f"No usable records found in {split_name}.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    print(f"{split_name}: {len(y)} videos, feature shape {X.shape}")
    print(pd.Series(y).value_counts().sort_index().to_string())

    return X, y, paths


def create_model():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )


def save_confusion_matrix(y_true, y_pred, labels, output_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Temporal Segment Random Forest - Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2 if cm.size and cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SENTENCE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("ISL SENTENCE RECOGNITION")
    print("TEMPORAL SEGMENT RANDOM FOREST")
    print("=" * 68)

    X_train, y_train, train_paths = load_split(TRAIN_CSV, "TRAIN")
    X_val, y_val, val_paths = load_split(VAL_CSV, "VALIDATION")
    X_test, y_test, test_paths = load_split(TEST_CSV, "TEST")

    # Confirm all eight classes are represented in each split.
    for name, labels in [
        ("train", y_train), ("validation", y_val), ("test", y_test)
    ]:
        missing_classes = sorted(set(CLASSES) - set(labels))
        if missing_classes:
            raise ValueError(f"{name} split is missing classes: {missing_classes}")

    # Guard against the same landmark file appearing in multiple splits.
    train_set, val_set, test_set = set(train_paths), set(val_paths), set(test_paths)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Landmark-path overlap detected between data splits.")

    print("\n========== 4-FOLD CV ON TRAINING SPLIT ONLY ==========")
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    cv_model = create_model()
    cv_results = cross_validate(
        cv_model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "macro_f1": "f1_macro",
        },
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )

    cv_summary = {
        "mean_train_accuracy": float(np.mean(cv_results["train_accuracy"])),
        "mean_cv_accuracy": float(np.mean(cv_results["test_accuracy"])),
        "std_cv_accuracy": float(np.std(cv_results["test_accuracy"])),
        "mean_cv_balanced_accuracy": float(np.mean(cv_results["test_balanced_accuracy"])),
        "mean_cv_macro_f1": float(np.mean(cv_results["test_macro_f1"])),
        "std_cv_macro_f1": float(np.std(cv_results["test_macro_f1"])),
    }
    print(json.dumps(cv_summary, indent=4))

    fold_rows = []
    for i in range(N_SPLITS):
        fold_rows.append({
            "fold": i + 1,
            "train_accuracy": float(cv_results["train_accuracy"][i]),
            "validation_accuracy": float(cv_results["test_accuracy"][i]),
            "balanced_accuracy": float(cv_results["test_balanced_accuracy"][i]),
            "macro_f1": float(cv_results["test_macro_f1"][i]),
        })
    pd.DataFrame(fold_rows).to_csv(
        REPORT_DIR / "cross_validation_folds.csv", index=False
    )

    # Refit using train + validation after CV. Test remains untouched until below.
    print("\n========== FIT FINAL MODEL ON TRAIN + VALIDATION ==========")
    X_fit = np.concatenate([X_train, X_val], axis=0)
    y_fit = np.concatenate([y_train, y_val], axis=0)

    final_model = create_model()
    final_model.fit(X_fit, y_fit)

    joblib.dump(final_model, SENTENCE_MODEL_PATH)
    np.save(SENTENCE_CLASSES_PATH, final_model.classes_)

    print("Final training videos:", len(y_fit))
    print("Model saved:", SENTENCE_MODEL_PATH)
    print("Classes saved:", SENTENCE_CLASSES_PATH)

    # Single final evaluation on the held-out test split.
    print("\n========== FINAL HELD-OUT TEST EVALUATION ==========")
    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)
    confidence = np.max(y_prob, axis=1)

    test_metrics = {
        "test_videos": int(len(y_test)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "test_macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "mean_max_probability": float(np.mean(confidence)),
        "correct_predictions": int(np.sum(y_test == y_pred)),
    }

    print(json.dumps(test_metrics, indent=4))

    report_text = classification_report(
        y_test,
        y_pred,
        labels=CLASSES,
        target_names=CLASSES,
        zero_division=0,
    )
    print("\nCLASSIFICATION REPORT")
    print(report_text)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=CLASSES,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        REPORT_DIR / "test_classification_report.csv"
    )

    predictions_df = pd.DataFrame({
        "landmark_path": test_paths,
        "actual_gloss": y_test,
        "predicted_gloss": y_pred,
        "confidence": confidence,
        "correct": (y_test == y_pred),
    })
    predictions_df.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        REPORT_DIR / "test_confusion_matrix.csv"
    )
    save_confusion_matrix(
        y_test,
        y_pred,
        CLASSES,
        REPORT_DIR / "test_confusion_matrix.png",
    )

    summary = {
        "feature_method": "Temporal_Segments",
        "feature_count": TEMPORAL_FEATURE_COUNT,
        "classifier": "RandomForestClassifier",
        "classifier_parameters": {
            "n_estimators": 300,
            "max_depth": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": SEED,
        },
        "training_videos_before_refit": int(len(y_train)),
        "validation_videos_added_for_final_fit": int(len(y_val)),
        "final_fit_videos": int(len(y_fit)),
        "held_out_test_videos": int(len(y_test)),
        "classes": CLASSES,
        "cross_validation": cv_summary,
        "test_metrics": test_metrics,
        "model_path": SENTENCE_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
    }

    with open(REPORT_DIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(REPORT_DIR / "test_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\nReports saved in:", REPORT_DIR)
    print("Experiment completed.")


if __name__ == "__main__":
    main()
