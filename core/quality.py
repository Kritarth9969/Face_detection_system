"""Face quality gate: checks size, blur, profile (yaw), and detector score.

An embedding created from a poor frame can produce the wrong ID, so ID matching/enrollment
uses only good frames. Profile (yaw) faces are not rejected; they receive lower weight,
so frontal-face embeddings have more influence during offline consolidation.
No additional model is used, only image checks.
"""
import cv2
import numpy as np

import config


def blur_score(aligned_bgr):
    """Laplacian variance of a 112x112 aligned crop. Higher = sharper."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yaw_ratio(kps):
    """Nose offset from between the eyes divided by eye distance. 0 = front-facing."""
    k = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    left_eye, right_eye, nose = k[0], k[1], k[2]
    eye_dist = abs(right_eye[0] - left_eye[0]) + 1e-6
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    return float((nose[0] - eye_mid_x) / eye_dist)


def sample_weight(bbox, kps):
    """Embedding weight for offline consolidation (0.25..1.0).

    Frontal and large faces = 1.0; profile and small faces = lower weight.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    size = min(x2 - x1, y2 - y1)
    yaw = abs(yaw_ratio(kps))
    pose = max(0.25, 1.0 - 0.4 * yaw)
    size_w = 0.5 + 0.5 * min(1.0, size / 40.0)
    return pose * size_w


def assess(bbox, kps, score, aligned_bgr, yaw_max_match=None):
    """(match_ok, enroll_ok). Enrollment requires stricter quality than matching.

    yaw_max_match: relaxed during video collection (config.YAW_MAX_COLLECT); default is config.YAW_MAX_MATCH.
    """
    if yaw_max_match is None:
        yaw_max_match = config.YAW_MAX_MATCH
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    size = min(x2 - x1, y2 - y1)
    yaw = abs(yaw_ratio(kps))
    # Blur is meaningful only for larger faces; small faces always appear blurry
    blur = blur_score(aligned_bgr) if size >= config.BLUR_CHECK_PX else float('inf')
    match_ok = (size >= config.MATCH_MIN_PX and blur >= config.BLUR_MIN
                and yaw <= yaw_max_match and score >= config.QUAL_MIN_SCORE)
    enroll_ok = (size >= config.ENROLL_MIN_PX and blur >= config.BLUR_MIN_ENROLL
                 and yaw <= config.YAW_MAX_ENROLL and score >= config.ENROLL_MIN_SCORE)
    return match_ok, enroll_ok
