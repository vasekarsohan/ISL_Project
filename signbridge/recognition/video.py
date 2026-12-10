"""Video frame sampling used by both recognition modes."""

import cv2
import numpy as np

FRAMES = 16
FEATURES = 258


def extract_video_frames(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            "Cannot open the uploaded video."
        )

    try:

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise ValueError(
                "Video contains no readable frames."
            )

        indices = np.linspace(
            0,
            total_frames - 1,
            FRAMES,
            dtype=int
        )

        frames = []

        for index in indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = cap.read()

            frames.append(
                frame if success else None
            )

    finally:
        cap.release()

    return frames
