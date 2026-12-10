"""Benchmark Extra Trees, BiGRU, and TCN on identical full-corpus splits."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler

from scripts.prepare_fresh_sentence_benchmark import FRESH_LANDMARK_DIR, FRESH_REPORT_DIR
from scripts.prepare_full_sentence_benchmark import REPORT_DIR
from scripts.prepare_model_benchmark import SEED
from scripts.train_model_candidates import EXPERIMENT_MODELS, candidates, scores
from signbridge.paths import PROJECT_ROOT
from signbridge.recognition.motion import motion_features, motion_trajectory


def temporal_input(sequence):
    tracks, present = motion_trajectory(sequence)
    delta = np.diff(tracks, axis=0, prepend=tracks[:1])
    return np.column_stack((tracks, delta, present)).astype(np.float32)


def sequence_model(name, input_shape, class_count):
    layers = tf.keras.layers
    inputs = layers.Input(shape=input_shape)
    hidden = layers.Dense(80, activation="gelu")(inputs)
    hidden = layers.LayerNormalization()(hidden)
    hidden = layers.SpatialDropout1D(0.15)(hidden)
    if name == "bigru":
        hidden = layers.Bidirectional(layers.GRU(56, return_sequences=True))(hidden)
    else:
        for dilation in (1, 2, 4):
            residual = layers.Conv1D(80, 3, padding="same", dilation_rate=dilation, activation="gelu")(hidden)
            residual = layers.SpatialDropout1D(0.15)(residual)
            hidden = layers.LayerNormalization()(layers.Add()([hidden, residual]))
    pooled = layers.Concatenate()([layers.GlobalAveragePooling1D()(hidden), layers.GlobalMaxPooling1D()(hidden)])
    pooled = layers.Dropout(0.3)(pooled)
    outputs = layers.Dense(class_count, activation="softmax")(pooled)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate(truth, probabilities, classes):
    order = np.argsort(-probabilities, axis=1, kind="stable")
    prediction = classes[order[:, 0]]
    top_three = np.any(classes[order[:, :3]] == truth[:, None], axis=1)
    return prediction, {**scores(truth, prediction), "top_3_accuracy": float(top_three.mean())}


def compare_paired_predictions(current, model_names):
    previous_path = REPORT_DIR / "predictions.csv"
    if not previous_path.is_file():
        return None
    previous = pd.read_csv(previous_path)
    matched = current.merge(previous, on=["video_path", "label"], suffixes=("_fresh", "_previous"), validate="one_to_one")
    return {
        "clips": len(matched),
        "models": {
            name: {
                "previous_correct": int(matched[f"{name}_previous"].eq(matched.label).sum()),
                "fresh_correct": int(matched[f"{name}_fresh"].eq(matched.label).sum()),
            }
            for name in model_names
        },
    }


def benchmark(epochs, *, fresh=False):
    report_dir = FRESH_REPORT_DIR if fresh else REPORT_DIR
    records = pd.read_csv(report_dir / "splits.csv")
    if records.groupby("duplicate_group").split.nunique().gt(1).any():
        raise ValueError("A duplicate group spans multiple splits.")
    if fresh and not records.landmark_path.str.startswith(FRESH_LANDMARK_DIR.relative_to(PROJECT_ROOT).as_posix() + "/").all():
        raise ValueError("The fresh split contains landmarks outside the fresh extraction directory.")
    data = np.stack([np.load(PROJECT_ROOT / path, allow_pickle=False) for path in records.landmark_path])
    train, validation, test = (records.split.eq(name).to_numpy() for name in ("train", "validation", "test"))
    labels = records.label.to_numpy()
    encoder = LabelEncoder().fit(labels[train])
    targets = encoder.transform(labels)
    classes = encoder.classes_
    model_dir = EXPERIMENT_MODELS / ("fresh_sentence" if fresh else "full_sentence")
    model_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    predictions = records.loc[test, ["label", "video_path", "previously_mapped"]].copy()

    def record(name, validation_probabilities, test_probabilities, **metadata):
        _, validation_scores = evaluate(labels[validation], validation_probabilities, classes)
        predictions[name], test_scores = evaluate(labels[test], test_probabilities, classes)
        results[name] = {"validation": validation_scores, "test": test_scores, **metadata}
        print(f"{name}: {json.dumps(results[name])}", flush=True)

    features = np.stack([motion_features(sequence) for sequence in data])
    _, trees = candidates("sentence")["motion_trees"]
    trees.fit(features[train], labels[train])
    record("extra_trees", trees.predict_proba(features[validation]), trees.predict_proba(features[test]))
    joblib.dump({"features": "motion", "estimator": trees}, model_dir / "extra_trees.joblib", compress=3)

    sequences = np.stack([temporal_input(sequence) for sequence in data])
    feature_count = sequences.shape[-1]
    scaler = StandardScaler().fit(sequences[train].reshape(-1, feature_count))
    sequences = scaler.transform(sequences.reshape(-1, feature_count)).reshape(sequences.shape).astype(np.float32)
    np.savez_compressed(model_dir / "sequence_preprocessing.npz", mean=scaler.mean_, scale=scaler.scale_,
                        classes=classes.astype(str), input_shape=sequences.shape[1:])
    for name in ("bigru", "tcn"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = sequence_model(name, sequences.shape[1:], len(classes))
        history = model.fit(
            sequences[train], targets[train], validation_data=(sequences[validation], targets[validation]),
            epochs=epochs, batch_size=24, verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00003),
            ],
        )
        print(f"Evaluating {name} after {len(history.epoch)} epochs.", flush=True)
        record(name, model.predict(sequences[validation], verbose=0), model.predict(sequences[test], verbose=0),
               epochs=len(history.epoch), best_epoch=int(np.argmin(history.history["val_loss"])) + 1)
        model.save(model_dir / f"{name}.keras")

    selected = max(results, key=lambda name: (results[name]["validation"]["macro_f1"], results[name]["validation"]["accuracy"]))
    summary = {"classes": len(classes), "selected_by_validation_macro_f1": selected, "models": results}
    if fresh and (paired := compare_paired_predictions(predictions, results)) is not None:
        summary["matched_heldout_comparison"] = paired
    predictions.to_csv(report_dir / "predictions.csv", index=False)
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Selected on validation: {selected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--fresh", action="store_true", help="Train only on the fresh video extraction.")
    args = parser.parse_args()
    benchmark(args.epochs, fresh=args.fresh)
