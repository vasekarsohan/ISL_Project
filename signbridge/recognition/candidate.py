"""Inference for model bundles produced by the clean-split benchmark."""

from functools import lru_cache

import joblib
import numpy as np

from signbridge.recognition.motion import motion_features
from signbridge.recognition.temporal import temporal_segment_features
from signbridge.recognition.video import FEATURES, FRAMES


def model_features(sequence, feature_set):
    if feature_set == "temporal":
        return temporal_segment_features(sequence)
    if feature_set == "motion":
        return motion_features(sequence)
    if feature_set == "combined":
        return np.concatenate((temporal_segment_features(sequence), motion_features(sequence)))
    raise ValueError(f"Unknown model feature set: {feature_set!r}")


@lru_cache(maxsize=4)
def load_candidate(path, expected_class_count):
    bundle = joblib.load(path)
    classifier = bundle["estimator"]
    feature_set = bundle["features"]
    feature_count = model_features(np.zeros((FRAMES, FEATURES), dtype=np.float32), feature_set).size
    if classifier.n_features_in_ != feature_count or len(classifier.classes_) != expected_class_count:
        raise ValueError(f"Unexpected feature or class count in {path.name}.")
    return classifier, feature_set


def predict_candidate(sequence, path, expected_class_count):
    classifier, feature_set = load_candidate(path, expected_class_count)
    features = model_features(sequence, feature_set).reshape(1, -1)
    labels = classifier.classes_.astype(str)
    scores = classifier.predict_proba(features)[0]
    label = str(classifier.predict(features)[0])
    confidence = float(scores[labels.tolist().index(label)])
    top = [(labels[index], float(scores[index])) for index in np.argsort(scores)[::-1][:3]]
    return label, confidence, top
