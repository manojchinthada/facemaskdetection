# face_mask_detection.py
# Requirements:
# pip install tensorflow opencv-python numpy matplotlib

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# ----------------------------
# STEP 1: Dataset Preprocessing
# ----------------------------
# Expected folder structure:
# dataset/
#   train/
#     with_mask/
#     without_mask/
#   val/
#     with_mask/
#     without_mask/

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_dir = "dataset/train"
val_dir = "dataset/val"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

# ----------------------------
# STEP 2: CNN Model Definition
# ----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(*IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.summary()

# ----------------------------
# STEP 3: Training
# ----------------------------
EPOCHS = 10
history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data
)

# Save model
model.save("mask_detector.h5")

# Plot training
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# ----------------------------
# STEP 4: Real-time Detection
# ----------------------------
# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Load trained model
from tensorflow.keras.models import load_model
mask_model = load_model("mask_detector.h5")

labels_dict = {0: "No Mask", 1: "Mask"}
color_dict = {0: (0,0,255), 1: (0,255,0)}  # Red = No mask, Green = Mask

cap = cv2.VideoCapture(0)  # webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        resized = cv2.resize(face_img, IMG_SIZE)
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, *IMG_SIZE, 3))
        result = mask_model.predict(reshaped, verbose=0)[0][0]

        label = 1 if result > 0.5 else 0
        cv2.rectangle(frame, (x, y), (x+w, y+h), color_dict[label], 2)
        cv2.putText(frame, labels_dict[label], (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_dict[label], 2)

    cv2.imshow("Face Mask Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
