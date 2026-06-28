"""
predict.py
Predict handwritten digits using the trained model
"""

import sys
import numpy as np
import tensorflow as tf
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("saved_model/digit_model.keras")


def preprocess_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((28, 28))
    image = np.array(image)

    # Invert colors if needed
    image = 255 - image

    # Normalize
    image = image / 255.0

    # Add batch dimension
    image = image.reshape(1, 28, 28)

    return image


def predict(image_path):
    image = preprocess_image(image_path)

    prediction = model.predict(image, verbose=0)

    digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    print(f"\nPredicted Digit : {digit}")
    print(f"Confidence      : {confidence:.2f}%")

    print("\nProbabilities:")

    for i, p in enumerate(prediction[0]):
        print(f"{i}: {p*100:.2f}%")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage:")
        print("python predict.py image.png")
        sys.exit()

    predict(sys.argv[1])
