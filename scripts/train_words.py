"""Train the Amrita word classifier from the saved landmark arrays."""

import numpy as np
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    GRU,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from signbridge.paths import (
    REPORTS_DIR,
    WORD_CLASSES_PATH,
    WORD_DATA_DIR,
    WORD_MODEL_DIR,
    WORD_MODEL_PATH,
    WORD_SCALER_PATH,
)

RANDOM_STATE = 42
EPOCHS = 80
BATCH_SIZE = 16
REPORT_DIR = REPORTS_DIR / "word"
CHECKPOINT_PATH = WORD_MODEL_DIR / "amrita_gru_improved_best.keras"


def main():
    WORD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    print("\nLoading Amrita dataset...")

    X = np.load(WORD_DATA_DIR / "amrita_X.npy")
    y = np.load(WORD_DATA_DIR / "amrita_y.npy")

    classes = np.load(
        WORD_DATA_DIR / "amrita_classes.npy",
        allow_pickle=True
    )

    print("Dataset shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Number of classes:", len(classes))

    # --------------------------------
    # 3. TRAIN / VALIDATION / TEST SPLIT
    # --------------------------------

    print("\nCreating stratified data splits...")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    # --------------------------------
    # 4. FEATURE SCALING
    # --------------------------------

    print("\nScaling features...")

    scaler = StandardScaler()

    X_train_2d = X_train.reshape(-1, X_train.shape[-1])
    X_val_2d = X_val.reshape(-1, X_val.shape[-1])
    X_test_2d = X_test.reshape(-1, X_test.shape[-1])

    scaler.fit(X_train_2d)

    X_train = scaler.transform(X_train_2d).reshape(X_train.shape)
    X_val = scaler.transform(X_val_2d).reshape(X_val.shape)
    X_test = scaler.transform(X_test_2d).reshape(X_test.shape)

    # --------------------------------
    # 5. BUILD GRU MODEL
    # --------------------------------

    print("\nBuilding GRU model...")

    model = Sequential([
        Input(shape=(16, 258)),

        GRU(128, return_sequences=True),
        BatchNormalization(),
        Dropout(0.4),

        GRU(64),
        BatchNormalization(),
        Dropout(0.4),

        Dense(64, activation="relu"),
        Dropout(0.3),

        Dense(len(classes), activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # --------------------------------
    # 6. CALLBACKS
    # --------------------------------

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),

        ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    # --------------------------------
    # 7. TRAIN MODEL
    # --------------------------------

    print("\nStarting improved model training...")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    # --------------------------------
    # 8. LOAD BEST VALIDATION MODEL
    # --------------------------------

    print("\nLoading best validation model...")

    model = tf.keras.models.load_model(CHECKPOINT_PATH)

    # --------------------------------
    # 9. TEST EVALUATION
    # --------------------------------

    print("\nEvaluating on unseen test data...")

    loss, keras_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    print("\n========== IMPROVED MODEL RESULTS ==========")
    print("Test Loss:", round(float(loss), 4))
    print("Test Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1 Score:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=[str(c) for c in classes],
        zero_division=0
    ))

    # --------------------------------
    # 10. SAVE EXPERIMENTAL MODEL
    # --------------------------------

    model.save(WORD_MODEL_PATH)
    joblib.dump(scaler, WORD_SCALER_PATH)

    np.save(
        WORD_CLASSES_PATH,
        classes
    )

    np.save(
        REPORT_DIR / "amrita_confusion_matrix_improved.npy",
        confusion_matrix(
            y_test,
            y_pred,
            labels=np.arange(len(classes))
        )
    )

    # --------------------------------
    # 11. SAVE TRAINING GRAPHS
    # --------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Improved Amrita GRU Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()

    plt.savefig(
        REPORT_DIR / "amrita_accuracy_improved.png"
    )

    plt.close()

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Improved Amrita GRU Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.savefig(
        REPORT_DIR / "amrita_loss_improved.png"
    )

    plt.close()

    print("\n======================================")
    print("IMPROVED MODEL TRAINING COMPLETED")
    print("Model:", WORD_MODEL_PATH)
    print("Scaler:", WORD_SCALER_PATH)
    print("======================================")



if __name__ == "__main__":
    main()
