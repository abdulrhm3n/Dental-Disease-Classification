
import os
import argparse
import numpy as np
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ------------------------------------------
# Project configuration
# ------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "final_dental_model.keras"
)

IMAGE_SIZE = 224

CLASS_NAMES = [
    "Dental_Caries",
    "Endodontically_Treated_Tooth",
    "Impacted_Third_Molar",
    "Missing_Tooth",
    "Periapical_Lesion",
    "Retained_Root",
    "Tooth_Fracture"
]


# ------------------------------------------
# Image preprocessing
# ------------------------------------------

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    new_width = max(1, int(round(original_width * scale)))
    new_height = max(1, int(round(original_height * scale)))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (0, 0, 0)
    )

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    canvas.paste(image, (x_offset, y_offset))

    image_array = np.array(canvas, dtype=np.float32)

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ------------------------------------------
# Prediction
# ------------------------------------------

def predict(image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    processed_image = preprocess_image(image_path)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    print("\n===== DENTAL CLASSIFICATION RESULT =====")
    print("Image:", os.path.basename(image_path))
    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    print("\n===== ALL CLASS PROBABILITIES =====")

    for class_name, probability in zip(
        CLASS_NAMES, predictions
    ):
        print(f"{class_name}: {probability * 100:.2f}%")


# ------------------------------------------
# Run from command line
# ------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Dental X-ray Crop Classification"
    )

    parser.add_argument(
        "image",
        help="Path to the dental image crop"
    )

    args = parser.parse_args()

    predict(args.image)
