"""Keras model builders for Sign Language MNIST."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_autoencoder(latent_dim: int = 32) -> tuple[keras.Model, keras.Model]:
    """Build and compile a dense autoencoder (784 -> 256 -> 128 -> latent) and mirrored decoder.

    Returns (autoencoder, encoder).
    """
    encoder_input = keras.Input(shape=(784,), name="encoder_input")
    x = layers.Dense(256, activation="relu")(encoder_input)
    x = layers.Dense(128, activation="relu")(x)
    latent = layers.Dense(latent_dim, name="latent")(x)
    encoder = keras.Model(encoder_input, latent, name="encoder")

    decoder_input = keras.Input(shape=(latent_dim,), name="decoder_input")
    d = layers.Dense(128, activation="relu")(decoder_input)
    d = layers.Dense(256, activation="relu")(d)
    decoder_output = layers.Dense(784, activation="sigmoid")(d)
    decoder = keras.Model(decoder_input, decoder_output, name="decoder")

    autoencoder_output = decoder(encoder(encoder_input))
    autoencoder = keras.Model(encoder_input, autoencoder_output, name="autoencoder")
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
    )
    return autoencoder, encoder


def build_mlp(
    hidden_units: tuple[int, ...] = (256, 128),
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    n_classes: int = 24,
) -> keras.Model:
    """Build and compile a multilayer perceptron for flat 784-pixel inputs."""
    inputs = keras.Input(shape=(784,), name="mlp_input")
    x = inputs
    for units in hidden_units:
        x = layers.Dense(units, activation="relu")(x)
        if dropout > 0:
            x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="mlp_output")(x)

    model = keras.Model(inputs, outputs, name="mlp")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn(
    learning_rate: float = 1e-3,
    augment: bool = True,
    n_classes: int = 24,
    dropout: float = 0.3,
) -> keras.Model:
    """Build and compile a 2-block CNN for (28, 28, 1) grayscale ASL images."""
    inputs = keras.Input(shape=(28, 28, 1), name="cnn_input")
    x = inputs

    if augment:
        # Small geometric perturbations only; no horizontal flip (mirrored signs change meaning).
        x = layers.RandomRotation(0.05)(x)
        x = layers.RandomTranslation(0.08, 0.08)(x)
        x = layers.RandomZoom(0.08)(x)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="cnn_output")(x)

    model = keras.Model(inputs, outputs, name="cnn_aug" if augment else "cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
