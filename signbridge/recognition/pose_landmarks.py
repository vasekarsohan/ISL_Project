"""Pose-guided hand landmarks shared by inference and dataset extraction."""

from contextlib import contextmanager

import cv2
import numpy as np

from signbridge.recognition.video import FEATURES, FRAMES, extract_video_frames

INPUT_IS_MIRRORED = False
HAND_DETECTION_CONFIDENCE = 0.35
POSE_DETECTION_CONFIDENCE = 0.50
WRIST_CROP_FRACTION = 0.36
CROP_MIN_PIXELS = 160
MIN_WRIST_VISIBILITY = 0.25


@contextmanager
def open_sentence_detectors():
    import mediapipe as mp

    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=HAND_DETECTION_CONFIDENCE,
    ) as hands_model, mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=POSE_DETECTION_CONFIDENCE,
    ) as pose_model:
        yield hands_model, pose_model


def corrected_handedness_label(handedness):
    label = handedness.classification[0].label
    if not INPUT_IS_MIRRORED:
        if label == "Left":
            return "Right"
        if label == "Right":
            return "Left"
    return label

def landmarks_to_points(hand_landmarks):
    return [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]

def map_crop_points_to_full_frame(hand_landmarks, bounds, frame_shape):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bounds
    crop_width = x2 - x1

    points = []
    for lm in hand_landmarks.landmark:
        x = (x1 + lm.x * (x2 - x1)) / width
        y = (y1 + lm.y * (y2 - y1)) / height
        z = lm.z * crop_width / width
        points.append((x, y, z))

    return points

def get_wrist_crop(frame, pose_landmarks, wrist_index):
    height, width = frame.shape[:2]
    wrist = pose_landmarks.landmark[wrist_index]

    if wrist.visibility < MIN_WRIST_VISIBILITY:
        return None

    cx = int(round(wrist.x * width))
    cy = int(round(wrist.y * height))

    side = max(
        CROP_MIN_PIXELS,
        int(round(max(width, height) * WRIST_CROP_FRACTION))
    )
    half = side // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(width, cx + half)
    y2 = min(height, cy + half)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    return crop, (x1, y1, x2, y2)

def add_full_frame_hands(result, slots):
    if not result.multi_hand_landmarks:
        return

    handedness_list = result.multi_handedness or []

    for index, hand_lms in enumerate(result.multi_hand_landmarks):
        if index >= len(handedness_list):
            continue

        handedness = handedness_list[index]
        if not handedness.classification:
            continue

        side = corrected_handedness_label(handedness)

        if side in slots and slots[side] is None:
            slots[side] = landmarks_to_points(hand_lms)

def make_feature_vector(slots, pose_landmarks):
    features = []

    # Preserve the existing feature order: Left 63, Right 63, Pose 132.
    for side in ("Left", "Right"):
        points = slots[side]

        if points is None:
            features.extend([0.0] * 63)
        else:
            if len(points) != 21:
                raise ValueError(f"{side} hand does not have 21 landmarks.")
            for x, y, z in points:
                features.extend([x, y, z])

    if pose_landmarks is None:
        features.extend([0.0] * 132)
    else:
        if len(pose_landmarks.landmark) != 33:
            raise ValueError("Pose does not contain 33 landmarks.")
        for lm in pose_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z, lm.visibility])

    vector = np.asarray(features, dtype=np.float32)

    if vector.shape != (FEATURES,):
        raise ValueError(f"Expected feature vector (258,), got {vector.shape}.")

    if not np.isfinite(vector).all():
        raise ValueError("Feature vector contains NaN or infinity.")

    return vector

def process_frame(frame, hands_model, pose_model):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect pose and hands on the original-resolution frame.
    pose_result = pose_model.process(rgb)
    pose_landmarks = pose_result.pose_landmarks

    slots = {"Left": None, "Right": None}
    methods = []

    full_result = hands_model.process(rgb)
    add_full_frame_hands(full_result, slots)

    if slots["Left"] is not None or slots["Right"] is not None:
        methods.append("full_frame")

    # Pose landmark indices: 15 anatomical left wrist, 16 anatomical right wrist.
    # Missing hands are searched in crops centered on the corresponding wrist.
    if pose_landmarks is not None:
        for side, wrist_index in (("Left", 15), ("Right", 16)):
            if slots[side] is not None:
                continue

            crop_data = get_wrist_crop(frame, pose_landmarks, wrist_index)
            if crop_data is None:
                continue

            crop, bounds = crop_data
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_result = hands_model.process(crop_rgb)

            if crop_result.multi_hand_landmarks:
                # The crop is centered on this side's Pose wrist. Use its
                # detected hand and map coordinates back to the full frame.
                slots[side] = map_crop_points_to_full_frame(
                    crop_result.multi_hand_landmarks[0],
                    bounds,
                    frame.shape
                )
                methods.append(f"{side.lower()}_wrist_crop")

    vector = make_feature_vector(slots, pose_landmarks)

    left_found = slots["Left"] is not None
    right_found = slots["Right"] is not None

    details = {
        "left_hand_detected": left_found,
        "right_hand_detected": right_found,
        "any_hand_detected": left_found or right_found,
        "both_hands_detected": left_found and right_found,
        "pose_detected": pose_landmarks is not None,
        "detection_method": "+".join(methods) if methods else "none",
    }

    return vector, details


def extract_sentence_frames_sequence(frames):

    if len(frames) != FRAMES:
        raise ValueError(
            "Exactly 16 frames are required."
        )

    sequence = []
    detected_hand_frames = 0

    with open_sentence_detectors() as (hands_model, pose_model):

        for frame in frames:
            if frame is None:
                sequence.append(np.zeros(FEATURES, dtype=np.float32))
                continue

            features, details = process_frame(frame, hands_model, pose_model)
            detected_hand_frames += int(details["any_hand_detected"])
            sequence.append(features)

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.shape != (16, 258):
        raise ValueError(
            f"Invalid sentence landmark shape: {sequence.shape}"
        )

    if not np.isfinite(sequence).all():
        raise ValueError(
            "Sentence landmarks contain NaN or infinity."
        )

    if detected_hand_frames == 0:
        raise ValueError(
            "No hands were detected in the sampled sentence clip. Keep both hands and upper body visible, "
            "move closer to the camera, and record a steady 5–8 second clip."
        )

    return sequence

def extract_sentence_video_sequence(video_path):

    frames = extract_video_frames(video_path)

    return extract_sentence_frames_sequence(frames)
