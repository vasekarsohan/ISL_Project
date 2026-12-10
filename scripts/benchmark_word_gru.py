"""Refit the current word-model architecture for the new benchmark."""

import json

import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler

from scripts.prepare_model_benchmark import BENCHMARK_DIR, SEED
from scripts.train_model_candidates import load_benchmark, scores
from signbridge.paths import WORD_MODEL_PATH


def main():
    tf.keras.utils.set_random_seed(SEED)
    records, sequences = load_benchmark("word")
    labels = records.label.to_numpy()
    train, validation, test = (records.split.eq(name).to_numpy() for name in ("train", "validation", "test"))
    encoder = LabelEncoder().fit(labels[train])
    truth = encoder.transform(labels)
    feature_count = sequences.shape[-1]
    scaler = StandardScaler().fit(sequences[train].reshape(-1, feature_count))
    scaled = scaler.transform(sequences.reshape(-1, feature_count)).reshape(sequences.shape)

    architecture = tf.keras.models.load_model(WORD_MODEL_PATH, compile=False)
    model = tf.keras.models.clone_model(architecture)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss="sparse_categorical_crossentropy")
    history = model.fit(
        scaled[train], truth[train], validation_data=(scaled[validation], truth[validation]),
        epochs=80, batch_size=16, verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001),
        ],
    )
    predicted = encoder.inverse_transform(model.predict(scaled[test], verbose=0).argmax(axis=1))
    result = {"held_out_gru_refit": scores(labels[test], predicted), "epochs": len(history.epoch)}
    records.loc[test, ["label", "video_path"]].assign(gru_prediction=predicted).to_csv(
        BENCHMARK_DIR / "word_gru_predictions.csv", index=False,
    )
    (BENCHMARK_DIR / "word_gru_baseline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
