"""
model.py
Creates the Neural Network model for Handwritten Digit Recognition.
Author: Firoj Mondal
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten


def create_model():

    model = Sequential([

        # Convert 28x28 image into 784 values
        Flatten(input_shape=(28, 28)),

        # Hidden Layer 1
        Dense(
            units=128,
            activation="relu"
        ),

        # Hidden Layer 2
        Dense(
            units=64,
            activation="relu"
        ),

        # Output Layer
        Dense(
            units=10,
            activation="softmax"
        )

    ])

    return model
