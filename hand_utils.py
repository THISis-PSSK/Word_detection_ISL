import numpy as np
import cv2
from tasks_utils import init_hand_landmarker, detect_hands, extract_both_hand_keypoints


# -----------------------------
# INIT LANDMARKER
# -----------------------------
def init_landmarker(task_path="hand_landmarker.task"):
    return init_hand_landmarker(task_path)


# -----------------------------
# TRUE NORMALIZATION (FIXED)
# -----------------------------
def normalize_keypoints(keypoints):

    keypoints = keypoints.reshape(-1, 3)

    # Wrist as origin
    wrist = keypoints[0]
    keypoints = keypoints - wrist

    # Scale invariant
    max_dist = np.max(np.linalg.norm(keypoints, axis=1))

    if max_dist > 0:
        keypoints = keypoints / max_dist

    return keypoints.flatten()


# -----------------------------
# FEATURE EXTRACTION PIPELINE
# -----------------------------
def extract_features(frame, landmarker):

    result = detect_hands(frame, landmarker)
    keypoints = extract_both_hand_keypoints(result)

    if keypoints is None:
        return None

    return normalize_keypoints(keypoints)
