import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ================= CONFIG =================
DATASET_DIR = "dataset"
FRAMES = 50
FEATURES = 126
EPOCHS = 40
BATCH_SIZE = 8
MODEL_NAME = "gru_gesture_model.h5"
LABEL_PATH = "gru_labels.npy"
# =========================================


# ✅ LOAD ONLY VALID GESTURE FOLDERS
gestures = sorted([
    g for g in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, g))
])

if len(gestures) == 0:
    raise ValueError("❌ No gesture folders found inside dataset/")

print("Detected gestures:", gestures)

label_map = {gesture: idx for idx, gesture in enumerate(gestures)}

X, y = [], []

print("\nLoading dataset...")

for gesture in gestures:
    gesture_dir = os.path.join(DATASET_DIR, gesture)
    files = os.listdir(gesture_dir)

    if len(files) == 0:
        print(f"⚠️ WARNING: '{gesture}' has no samples.")
        continue

    for file in files:
        path = os.path.join(gesture_dir, file)

        try:
            seq = np.load(path)

            # ✅ SHAPE VALIDATION (VERY IMPORTANT)
            if seq.shape != (FRAMES, FEATURES):
                print(f"⚠️ Skipping bad file: {file} shape={seq.shape}")
                continue

            X.append(seq)
            y.append(label_map[gesture])

        except Exception as e:
            print(f"⚠️ Could not load {file}: {e}")


if len(X) == 0:
    raise ValueError("❌ Dataset empty after filtering. Check your .npy files.")

X = np.array(X)
y = np.array(y)

y = to_categorical(y)

print("\n✅ Dataset shape:", X.shape, y.shape)


# ✅ BETTER SPLIT (prevents fake 100% accuracy sometimes)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain samples:", len(X_train))
print("Test samples:", len(X_test))


# ================= MODEL =================
model = Sequential([
    GRU(128, return_sequences=True, input_shape=(FRAMES, FEATURES)),
    Dropout(0.4),   # slightly stronger regularization

    GRU(64),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dense(len(gestures), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ================= TRAIN =================
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)


# ✅ SAVE MODEL
model.save(MODEL_NAME)

# ✅ SAVE LABELS (CRITICAL — fixes your earlier crash permanently)
np.save(LABEL_PATH, np.array(gestures, dtype=object))

print(f"\n✅ Model saved as {MODEL_NAME}")
print("✅ Labels saved as gru_labels.npy")


# ⭐ SANITY CHECK (VERY SMART)
train_acc = model.evaluate(X_train, y_train, verbose=0)[1]
test_acc = model.evaluate(X_test, y_test, verbose=0)[1]

print(f"\nTrain Accuracy: {train_acc:.3f}")
print(f"Test Accuracy : {test_acc:.3f}")

if train_acc - test_acc > 0.08:
    print("⚠️ Model may be overfitting. Consider collecting more varied data.")
else:
    print("✅ Model generalization looks healthy.")
