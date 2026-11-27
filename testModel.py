
import tensorflow as tf
import json

# Load trained CNN model
model = tf.keras.models.load_model("emotion_model.keras")

# Load emotion labels
with open("class_names.json", "r") as file:
    class_names = json.load(file)

print("Model loaded successfully!")
print("Emotion classes:", class_names)

# Check model input and output
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
