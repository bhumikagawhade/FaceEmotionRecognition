
import cv2
import tensorflow as tf
import numpy as np
import json

# --------------------------------
# 1. Load trained CNN model
# --------------------------------

model = tf.keras.models.load_model("emotion_model.keras")

with open("class_names.json", "r") as file:
    class_names = json.load(file)

print("Emotion model loaded successfully!")
print("Classes:", class_names)

# --------------------------------
# 2. Load face detector
# --------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detector could not be loaded.")

# --------------------------------
# 3. Start webcam
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

print("Camera started. Press Q to quit.")

# --------------------------------
# 4. Real-time processing
# --------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera frame.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize to CNN input dimensions
        face = cv2.resize(face, (48, 48))

        # Prepare image for CNN
        face = face.astype("float32")
        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        # Predict emotion
        predictions = model.predict(face, verbose=0)

        emotion_index = np.argmax(predictions[0])
        emotion = class_names[emotion_index]

        confidence = float(
            predictions[0][emotion_index] * 100
        )

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display emotion
        label = f"{emotion}: {confidence:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, max(y-10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Display live camera
    cv2.imshow(
        "Face Emotion Recognition",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --------------------------------
# 5. Release resources
# --------------------------------

cap.release()
cv2.destroyAllWindows()

print("Application closed.")
