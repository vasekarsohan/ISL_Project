"""Classifier inference for the supported sentence glosses."""

from functools import lru_cache

import joblib
import numpy as np

from signbridge.paths import SENTENCE_CLASSES_PATH, SENTENCE_MODEL_PATH, SENTENCE_V2_MODEL_PATH
from signbridge.recognition.candidate import predict_candidate
from signbridge.recognition.pose_landmarks import extract_sentence_video_sequence
from signbridge.recognition.temporal import TEMPORAL_FEATURE_COUNT, temporal_segment_features
from signbridge.recognition.video import FEATURES, FRAMES


@lru_cache(maxsize=1)
def load_sentence_assets():

    required = [
        SENTENCE_MODEL_PATH,
        SENTENCE_CLASSES_PATH
    ]

    missing = [str(p) for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing ISL-CSLTR sentence-model files:\n"
            + "\n".join(missing)
        )

    model = joblib.load(SENTENCE_MODEL_PATH)

    classes = np.asarray(
        np.load(SENTENCE_CLASSES_PATH, allow_pickle=True)
    ).astype(str)

    if len(classes) != 8:
        raise ValueError(
            f"Expected 8 sentence classes, found {len(classes)}."
        )

    if (
        not hasattr(model, "n_features_in_")
        or model.n_features_in_ != TEMPORAL_FEATURE_COUNT
    ):
        raise ValueError(
            "Sentence Random Forest must expect exactly "
            "1548 input features."
        )

    return model, classes

def resolve_class_prediction(raw_prediction, class_names):

    """Decode either string labels or integer-encoded labels."""

    value = raw_prediction

    if isinstance(value, (str, np.str_)):
        return str(value)

    index = int(value)

    if index < 0 or index >= len(class_names):
        raise ValueError(
            f"Predicted class index {index} is outside "
            f"the saved class mapping (length {len(class_names)})."
        )

    return str(class_names[index])

def predict_sentence_sequence(sequence):

    sequence = np.asarray(sequence)
    if sequence.shape == (FRAMES, FEATURES) and not np.any(sequence[:, :126]):
        raise ValueError("No hands were detected. Keep your hands in frame and try again.")
    if SENTENCE_V2_MODEL_PATH.is_file():
        label, _, top_predictions = predict_candidate(sequence, SENTENCE_V2_MODEL_PATH, 8)
        return label, top_predictions

    model, class_names = load_sentence_assets()

    features = temporal_segment_features(sequence).reshape(1, -1)

    raw_prediction = model.predict(features)[0]

    predicted_label = resolve_class_prediction(
        raw_prediction,
        class_names
    )

    top_predictions = []

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            features
        )[0]

        model_classes = list(model.classes_)

        for index in np.argsort(probabilities)[::-1][:3]:

            raw_class = model_classes[int(index)]

            label = resolve_class_prediction(
                raw_class,
                class_names
            )

            top_predictions.append(
                (
                    label,
                    float(probabilities[index])
                )
            )

    return predicted_label, top_predictions

def predict_sentence_video(video_path):

    sequence = extract_sentence_video_sequence(
        video_path
    )

    return predict_sentence_sequence(sequence)
