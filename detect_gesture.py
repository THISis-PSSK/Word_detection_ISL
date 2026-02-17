import cv2
import numpy as np
import os
from collections import deque
from tensorflow.keras.models import load_model

from hand_utils import init_landmarker, extract_features

# ================= CONFIG =================
MODEL_PATH = "gru_gesture_model.h5"
LABEL_PATH = "gru_labels.npy"
DATASET_DIR = "dataset"

FRAMES = 50
CONFIDENCE_THRESHOLD = 0.7
# =========================================


def load_system():
    model = load_model(MODEL_PATH)
    gestures = np.load(LABEL_PATH, allow_pickle=True)
    return model, gestures


model, GESTURES = load_system()

landmarker = init_landmarker()
cap = cv2.VideoCapture(0)

sequence_buffer = deque(maxlen=FRAMES)
sentence = ""
last_word = ""

print("✅ Real-time gesture recognition started")


# ⭐ FUNCTION — RECORD NEW GESTURE
def record_new_gesture(gesture_name):

    gesture_dir = os.path.join(DATASET_DIR, gesture_name)
    os.makedirs(gesture_dir, exist_ok=True)

    print(f"\nRecording NEW gesture: {gesture_name}")

    sequence = []

    while len(sequence) < FRAMES:
        ret, frame = cap.read()
        if not ret:
            continue

        features = extract_features(frame, landmarker)

        if features is not None:
            sequence.append(features)

        cv2.putText(
            frame,
            f"Recording {gesture_name} {len(sequence)}/{FRAMES}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        cv2.imshow("Gesture Recognition", frame)
        cv2.waitKey(1)

    np.save(
        os.path.join(gesture_dir, f"{gesture_name}_{len(os.listdir(gesture_dir))}.npy"),
        np.array(sequence)
    )

    print("✅ Gesture recorded!")


# ⭐ FUNCTION — RETRAIN
def retrain_model():
    print("\n🔥 Retraining model... please wait")

    os.system("python train_gru_model.py")

    print("✅ Reloading model...")
    return load_system()


while True:
    ret, frame = cap.read()
    if not ret:
        break

    features = extract_features(frame, landmarker)

    if features is not None:
        sequence_buffer.append(features)

    if len(sequence_buffer) == FRAMES:
        input_data = np.expand_dims(sequence_buffer, axis=0)
        prediction = model.predict(input_data, verbose=0)[0]

        confidence = np.max(prediction)
        word = GESTURES[np.argmax(prediction)]

        if confidence > CONFIDENCE_THRESHOLD and word != last_word:
            sentence += word + " "
            last_word = word

        cv2.putText(
            frame,
            f"{word} ({confidence:.2f})",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        "Press R to add gesture",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Sentence: {sentence}",
        (30, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 0),
        2
    )

    cv2.imshow("Gesture Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    # ⭐ PRESS R → ADD GESTURE
    if key == ord("r"):
        cap.release()
        cv2.destroyAllWindows()

        gesture_name = input("Enter NEW gesture name: ").upper()

        cap.open(0)

        record_new_gesture(gesture_name)

        model, GESTURES = retrain_model()

        sequence_buffer.clear()
        last_word = ""

    if key == ord("c"):
        sentence = ""
        last_word = ""

    if key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()
