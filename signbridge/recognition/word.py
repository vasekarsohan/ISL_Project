"""Landmark extraction and GRU inference for individual signs."""

import re
from functools import lru_cache

import cv2
import joblib
import numpy as np

from signbridge.paths import WORD_CLASSES_PATH, WORD_MODEL_PATH, WORD_SCALER_PATH, WORD_V2_MODEL_PATH
from signbridge.recognition.candidate import predict_candidate
from signbridge.recognition.video import FEATURES, FRAMES, extract_video_frames

IMAGE_SIZE = (224, 224)


@lru_cache(maxsize=1)
def load_word_assets():

    required = [
        WORD_MODEL_PATH,
        WORD_SCALER_PATH,
        WORD_CLASSES_PATH
    ]

    missing = [str(p) for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing Amrita word-model files:\n"
            + "\n".join(missing)
        )

    from tensorflow.keras.models import load_model

    model = load_model(WORD_MODEL_PATH)
    scaler = joblib.load(WORD_SCALER_PATH)

    classes = np.load(
        WORD_CLASSES_PATH,
        allow_pickle=True
    )

    if tuple(model.input_shape[1:]) != (16, 258):
        raise ValueError(
            f"Unexpected word model input shape: {model.input_shape}"
        )

    if model.output_shape[-1] != len(classes):
        raise ValueError(
            "Word model output and class count do not match."
        )

    return model, scaler, classes

def clean_word(label):

    return re.sub(
        r"^\s*\d+\s*\.\s*",
        "",
        str(label)
    ).strip()

def extract_word_image_landmarks(
    image,
    hands_model,
    pose_model
):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    hand_results = hands_model.process(rgb)
    pose_results = pose_model.process(rgb)

    features = []

    hand_data = {
        "Left": None,
        "Right": None
    }

    if hand_results.multi_hand_landmarks:

        for hand, handedness in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness
        ):

            label = handedness.classification[0].label
            hand_data[label] = hand

    # Left hand: 63 features
    # Right hand: 63 features

    for side in ["Left", "Right"]:

        landmarks = hand_data[side]

        if landmarks is None:
            features.extend([0.0] * 63)

        else:
            for point in landmarks.landmark:
                features.extend([
                    point.x,
                    point.y,
                    point.z
                ])

    # Pose: 132 features

    if pose_results.pose_landmarks:

        for point in pose_results.pose_landmarks.landmark:

            features.extend([
                point.x,
                point.y,
                point.z,
                point.visibility
            ])

    else:
        features.extend([0.0] * 132)

    return np.asarray(
        features,
        dtype=np.float32
    )

def extract_word_frames_sequence(frames):
    import mediapipe as mp

    if len(frames) != FRAMES:
        raise ValueError(
            "Exactly 16 frames are required."
        )

    sequence = []

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5
    ) as hands_model:

        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.5
        ) as pose_model:

            for frame in frames:
                if frame is None:
                    continue

                resized = cv2.resize(frame, IMAGE_SIZE)
                # The Amrita training landmarks were extracted from 224×224 JPEG frames.
                encoded, jpeg = cv2.imencode(".jpg", resized)
                if not encoded:
                    raise ValueError("Could not prepare a word video frame.")
                image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                sequence.append(
                    extract_word_image_landmarks(
                        image,
                        hands_model,
                        pose_model
                    )
                )

    sequence.extend(np.zeros((FRAMES - len(sequence), FEATURES), dtype=np.float32))
    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.shape != (16, 258):
        raise ValueError(
            f"Invalid word landmark shape: {sequence.shape}"
        )

    return sequence

def extract_word_video_sequence(video_path):

    frames = extract_video_frames(video_path)

    return extract_word_frames_sequence(frames)

def predict_word_sequence(sequence):

    if WORD_V2_MODEL_PATH.is_file():
        label, confidence, top_predictions = predict_candidate(sequence, WORD_V2_MODEL_PATH, 49)
        return (amrita_english_label(label), confidence,
                [(amrita_english_label(word), score) for word, score in top_predictions])

    model, scaler, classes = load_word_assets()

    scaled = scaler.transform(
        sequence.reshape(-1, FEATURES)
    )

    model_input = scaled.reshape(
        1,
        FRAMES,
        FEATURES
    )

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    best_index = int(
        np.argmax(probabilities)
    )

    predicted_word = clean_word(
        classes[best_index]
    )

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    top_predictions = [
        (
            clean_word(classes[i]),
            float(probabilities[i])
        )
        for i in top_indices
    ]

    return (
        amrita_english_label(predicted_word),
        float(probabilities[best_index]),
        [(amrita_english_label(label), score) for label, score in top_predictions]
    )


def amrita_english_label(label):
    """Map numbered training folders to the matching English label."""
    normalized = clean_word(label).casefold()
    aliases = {
        "goodmorning": "good morning", "thankyou": "thank you",
        "tommorow": "tomorrow", "umberlla": "umbrella",
        "youareperfect": "you are perfect",
    }
    return aliases.get(normalized, re.sub(r"\s+", " ", re.sub(r"^\d+\s*\.\s*", "", normalized)))

def predict_word_video(video_path):

    sequence = extract_word_video_sequence(video_path)

    return predict_word_sequence(sequence)
