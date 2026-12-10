"""Temporal features shared by random forest training and inference."""

import numpy as np

TEMPORAL_SEGMENTS = ((0, 5), (5, 11), (11, 16))
TEMPORAL_FEATURE_COUNT = 1548


def temporal_segment_features(sequence):
    """Return mean and standard deviation per landmark for three time segments."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (16, 258):
        raise ValueError(f"Expected sentence landmarks (16, 258), got {sequence.shape}")
    if not np.isfinite(sequence).all():
        raise ValueError("Sentence landmarks contain NaN or infinity.")

    statistics = []
    for start, end in TEMPORAL_SEGMENTS:
        segment = sequence[start:end]
        statistics.extend((segment.mean(axis=0), segment.std(axis=0)))
    return np.concatenate(statistics)
