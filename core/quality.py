"""Face quality gate: size, blur, profile (yaw) aur detector score check karta hai.

Bure frame se embedding banega to ID galat hogi, isliye sirf acche frames se
ID match/enroll hoti hai. Profile (yaw) chehre rejected nahi hote; unka weight kam hota hai,
taki offline consolidation me seedhe chehre ka embedding zyada asar kare.
Koi naya model nahi, sirf image ke checks.
"""
import cv2
import numpy as np

import config


def blur_score(aligned_bgr):
    """112x112 aligned crop par Laplacian variance. Zyada = sharp."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yaw_ratio(kps):
    """Nose ka eyes ke beech se offset / eye distance. 0 = seedha chehra."""
    k = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    left_eye, right_eye, nose = k[0], k[1], k[2]
    eye_dist = abs(right_eye[0] - left_eye[0]) + 1e-6
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    return float((nose[0] - eye_mid_x) / eye_dist)


def sample_weight(bbox, kps):
    """Offline consolidation ke liye embedding ka weight (0.25..1.0).

    Seedha + bada chehra = 1.0; profile aur chhota chehra = kam weight.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    size = min(x2 - x1, y2 - y1)
    yaw = abs(yaw_ratio(kps))
    pose = max(0.25, 1.0 - 0.4 * yaw)
    size_w = 0.5 + 0.5 * min(1.0, size / 40.0)
    return pose * size_w


def assess(bbox, kps, score, aligned_bgr, yaw_max_match=None):
    """(match_ok, enroll_ok). Enroll ke liye match se zyada strict quality chahiye.

    yaw_max_match: video collection me relaxed (config.YAW_MAX_COLLECT); default config.YAW_MAX_MATCH.
    """
    if yaw_max_match is None:
        yaw_max_match = config.YAW_MAX_MATCH
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    size = min(x2 - x1, y2 - y1)
    yaw = abs(yaw_ratio(kps))
    # blur sirf bade chehre par meaningful hai; chhote chehre hamesha dhundhle dikhte hain
    blur = blur_score(aligned_bgr) if size >= config.BLUR_CHECK_PX else float('inf')
    match_ok = (size >= config.MATCH_MIN_PX and blur >= config.BLUR_MIN
                and yaw <= yaw_max_match and score >= config.QUAL_MIN_SCORE)
    enroll_ok = (size >= config.ENROLL_MIN_PX and blur >= config.BLUR_MIN_ENROLL
                 and yaw <= config.YAW_MAX_ENROLL and score >= config.ENROLL_MIN_SCORE)
    return match_ok, enroll_ok
