"""Unit tests for src/models.py."""

import numpy as np
import tensorflow as tf

from src.models import build_autoencoder, build_cnn, build_mlp


def test_mlp_output_shape_and_softmax() -> None:
    model = build_mlp(n_classes=24)
    x = np.random.rand(4, 784).astype(np.float32)
    probs = model.predict(x, verbose=0)
    assert probs.shape == (4, 24)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_cnn_output_shape_and_softmax() -> None:
    model = build_cnn(augment=False, n_classes=24)
    x = np.random.rand(4, 28, 28, 1).astype(np.float32)
    probs = model.predict(x, verbose=0)
    assert probs.shape == (4, 24)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_autoencoder_output_shape() -> None:
    autoencoder, encoder = build_autoencoder(latent_dim=16)
    x = np.random.rand(4, 784).astype(np.float32)
    recon = autoencoder.predict(x, verbose=0)
    latent = encoder.predict(x, verbose=0)
    assert recon.shape == x.shape
    assert latent.shape == (4, 16)


def test_mlp_overfits_tiny_batch() -> None:
    tf.keras.utils.set_random_seed(42)
    model = build_mlp(hidden_units=(64, 32), dropout=0.0, learning_rate=1e-2, n_classes=4)
    x = np.random.rand(8, 784).astype(np.float32)
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)

    initial_loss = model.evaluate(x, y, verbose=0)[0]
    model.fit(x, y, epochs=30, batch_size=8, verbose=0)
    final_loss = model.evaluate(x, y, verbose=0)[0]

    assert final_loss < initial_loss * 0.2
