"""Body-relative motion and hand shape features for sampled ISL clips."""

import numpy as np

from signbridge.recognition.temporal import TEMPORAL_SEGMENTS
from signbridge.recognition.video import FEATURES, FRAMES


UPPER_BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24]


def interpolate_observations(values, present):
    """Fill missed detections for motion statistics without discarding the presence mask."""
    flat = values.reshape(FRAMES, -1)
    if not present.any():
        return np.zeros_like(flat)
    frames = np.arange(FRAMES)
    return np.column_stack([
        np.interp(frames, frames[present], coordinate[present])
        for coordinate in flat.T
    ]).astype(np.float32)


def motion_trajectory(sequence):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (FRAMES, FEATURES) or not np.isfinite(sequence).all():
        raise ValueError(f"Expected finite landmarks with shape {(FRAMES, FEATURES)}.")

    pose = sequence[:, 126:].reshape(FRAMES, 33, 4)
    shoulders = pose[:, [11, 12], :2]
    shoulder_width = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    has_pose = (pose[:, [11, 12], 3] > 0.25).all(axis=1) & (shoulder_width > 0.03)
    anchor = interpolate_observations(shoulders.mean(axis=1), has_pose) if has_pose.any() else np.full((FRAMES, 2), 0.5)
    body_scale = float(np.median(shoulder_width[has_pose])) if has_pose.any() else 0.22
    relative_pose = (pose[:, UPPER_BODY, :2] - anchor[:, None, :]) / body_scale
    tracks = [interpolate_observations(relative_pose, has_pose)]
    masks = [has_pose]

    for offset in (0, 63):
        hand = sequence[:, offset:offset + 63].reshape(FRAMES, 21, 3)
        present = np.any(hand != 0, axis=(1, 2))
        wrist = hand[:, 0]
        palm_width = np.linalg.norm(hand[:, 5, :2] - hand[:, 17, :2], axis=1)
        usable_palm = present & (palm_width > 0.01)
        palm_scale = float(np.median(palm_width[usable_palm])) if usable_palm.any() else 0.08
        tracks.append(interpolate_observations((wrist[:, :2] - anchor) / body_scale, present))
        tracks.append(interpolate_observations((hand - wrist[:, None]) / palm_scale, present))
        masks.append(present)

    return np.concatenate(tracks, axis=1), np.column_stack(masks).astype(np.float32)


def motion_features(sequence):
    trajectory, presence = motion_trajectory(sequence)
    blocks = []
    for start, end in TEMPORAL_SEGMENTS:
        chunk = trajectory[start:end]
        blocks.extend((
            chunk.mean(axis=0), chunk.std(axis=0), chunk[-1] - chunk[0],
            np.abs(np.diff(chunk, axis=0)).mean(axis=0), presence[start:end].mean(axis=0),
        ))
    return np.concatenate(blocks)
