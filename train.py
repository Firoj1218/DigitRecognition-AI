"""
train.py
Train the Handwritten Digit Recognition Model
"""

import tensorflow as tf
from model import create_model

# Load MNIST Dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize Images
x_train = x_train / 255.0
x_test = x_test / 255.0

# Create Model
model = create_model()

# Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train Model
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    validation_data=(x_test, y_test)
)

# Evaluate Model
loss, accuracy = model.evaluate(x_test, y_test)

print(f"\nTest Accuracy: {accuracy*100:.2f}%")

# Save Model
model.save("saved_model/digit_model.keras")

print("\nModel saved successfully!")
