import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

# =========================================================
# INIT HAND LANDMARKER (TWO HANDS)
# =========================================================
def init_hand_landmarker(model_path: str):
    """
    Initialize MediaPipe Tasks HandLandmarker for two-hand detection
    """
    base_options = python.BaseOptions(model_asset_path=model_path)

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        running_mode=vision.RunningMode.IMAGE
    )

    landmarker = vision.HandLandmarker.create_from_options(options)
    return landmarker

# =========================================================
# DETECT HANDS
# =========================================================
def detect_hands(image, landmarker):
    """
    Run hand detection on a BGR OpenCV frame
    """
    # Convert OpenCV BGR -> RGB
    image_rgb = image[:, :, ::-1]

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    result = landmarker.detect(mp_image)
    return result

# =========================================================
# EXTRACT BOTH HAND KEYPOINTS (126 FEATURES)
# =========================================================
def extract_both_hand_keypoints(result):
    """
    Returns flattened (126,) vector:
    21 landmarks * 3 coords * 2 hands
    """

    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)

    if result.hand_landmarks:
        # If one hand detected
        if len(result.hand_landmarks) == 1:
            hand = result.hand_landmarks[0]
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32)
            left = coords

        # If two hands detected
        elif len(result.hand_landmarks) >= 2:
            hand1 = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]], dtype=np.float32)
            hand2 = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[1]], dtype=np.float32)

            left = hand1
            right = hand2

    return np.concatenate([left.flatten(), right.flatten()])
