"""
utils.py
Utility functions for Digit Recognition Project
"""

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def load_image(image_path):
    """
    Load image in grayscale
    """
    image = Image.open(image_path).convert("L")
    return image


def preprocess_image(image_path):
    """
    Convert image into MNIST format
    """
    image = load_image(image_path)

    image = image.resize((28, 28))

    image = np.array(image)

    # Invert colors
    image = 255 - image

    # Normalize
    image = image.astype("float32") / 255.0

    # Reshape
    image = image.reshape(1, 28, 28)

    return image


def show_image(image_path):
    """
    Display image
    """
    image = load_image(image_path)

    plt.imshow(image, cmap="gray")

    plt.axis("off")

    plt.show()


def save_image(image_array, output_path):
    """
    Save numpy array as image
    """
    image = Image.fromarray(image_array.astype(np.uint8))

    image.save(output_path)


def create_folder(folder_name):
    """
    Create folder if it does not exist
    """
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)


def print_banner():

    print("=" * 45)

    print(" Handwritten Digit Recognition Project ")

    print("=" * 45)
