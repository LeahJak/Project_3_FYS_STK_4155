# Tests for src/cnn.py. 
# Run from the code with:  pytest -v tests/test_cnn.py

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.cnn import (build_cnn, count_params, layer_summary, predict_prob, standardize_images, to_tensors, train_cnn)

CPU = torch.device("cpu") # CPU only, so that the same seed gives exactly the same numbers


def toy_data(n_per_class=5, n_classes=11, seed=2026):
    # Learnable toy images: class k is a bright 4 x 4 square at its own position, plus noise
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(n_classes):
        for _ in range(n_per_class):
            img = 0.1 * rng.random((28, 28))
            r, c = 2 + 7 * (k // 4), 2 + 7 * (k % 4) # 11 positions on a 3 x 4 grid
            img[r:r + 4, c:c + 4] += 1.0
            X.append(img)
            y.append(k)
    return np.array(X), np.array(y)


def test_shapes_and_parameter_count():
    # Every output size follows W2 = (W1 - F + 2P)/S + 1 and pooling halves it
    # every parameter count follows (F*F*D_in)*K + K, or n_in*n_out + n_out for a dense layer

    shapes = [shape for _, shape, _ in layer_summary(build_cnn())]
    assert shapes[0] == (32, 28, 28)          # conv, 'same' padding
    assert shapes[2] == (32, 14, 14)          # max pool
    assert shapes[5] == (64, 7, 7)            # second block
    assert shapes[-1] == (11,)                # logits, one per organ

    expected = (32 * (3 * 3 * 1 + 1) + 64 * (3 * 3 * 32 + 1) + (64 * 7 * 7 * 1024 + 1024) + (1024 * 11 + 11))
    assert count_params(build_cnn()) == expected == 3_242_379
    assert count_params(build_cnn(head="gap")) == 320 + 18_496 + 64 * 11 + 11


def test_probabilities_are_valid():
    # predict_prob gives what save_results expects: (n, 11), non-negative, rows summing to 1
    X, _ = toy_data(n_per_class=1)
    proba = predict_prob(build_cnn(), to_tensors(X))
    assert proba.shape == (11, 11) and proba.dtype == np.float64
    assert np.all(proba >= 0)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_same_seed_same_result():
    # Two runs with the same seed give identical predictions (reproducibility)
    X, y = toy_data()
    X_t, y_t = to_tensors(X, y)
    probas = []
    for _ in range(2):
        model = build_cnn(n_filters=(8, 16), n_dense=32)
        train_cnn(model, X_t, y_t, epochs=2, batch_size=11, device=CPU, verbose=False)
        probas.append(predict_prob(model, X_t))
    assert np.array_equal(probas[0], probas[1])


def test_learns_simple_problem():
    # On a problem that is easy to learn, the training loss falls and the training data are classified (almost) perfectly: 
    # the training loop and the backpropagation work
    X, y = toy_data()
    X_s, _, _, _ = standardize_images(X, X)
    X_t, y_t = to_tensors(X_s, y)
    model = build_cnn(n_filters=(8, 16), n_dense=32, dropout=0.0)
    history, _ = train_cnn(model, X_t, y_t, lr=3e-3, epochs=30, batch_size=11,
                           device=CPU, verbose=False)
    assert history["train_loss"][-1] < 0.2 * history["train_loss"][0]
    accuracy = np.mean(predict_prob(model, X_t).argmax(axis=1) == y)
    assert accuracy >= 0.9
