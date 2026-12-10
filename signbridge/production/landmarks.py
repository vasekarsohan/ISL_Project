"""Landmark layout shared by the motion builder and the animation renderer."""


BODY_POINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
FACE_PATHS = (
    (33, 160, 158, 133, 153, 144, 33),
    (362, 385, 387, 263, 373, 380, 362),
    (70, 63, 105, 66, 107),
    (336, 296, 334, 293, 300),
    (61, 40, 0, 270, 291, 321, 17, 91, 61),
)
FACE_POINTS = tuple(dict.fromkeys(index for path in FACE_PATHS for index in path))
FACE_EDGES = tuple(tuple(FACE_POINTS.index(index) for index in path) for path in FACE_PATHS)
HAND_POINTS = 21
POINT_COUNT = len(BODY_POINTS) + 2 * HAND_POINTS + len(FACE_POINTS)
