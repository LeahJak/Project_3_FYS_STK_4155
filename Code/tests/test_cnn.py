# Tests for src/cnn.py. Run from the Code/ directory with: pytest -v tests/test_cnn.py
#
# LLM-assisted
# ------------
# Tool: Claude (Claude Opus 5.5, claude.ai, December 2026)
# Role: Wrote the tests: parameter count against the formulas of the lecture notes, valid
#       probabilities for save_results, and learning a problem with a known answer
#       (the counterpart of test_network_on_ols for the FFNN).

import numpy as np
import pytest
torch = pytest.importorskip("torch")
from src.cnn import build_cnn, count_params, layer_summary, predict_prob, to_tensors, train_cnn


def toy_data(n_per_class=5, n_classes=11, seed=2026):
    """Easy images with a known answer: class k is a bright 4 x 4 square at its own position, plus noise."""
    rng = np.random.default_rng(seed)
    X, y = [], []

    for k in range(n_classes):
        r, c = 2 + 7 * (k // 4), 2 + 7 * (k % 4)              # 11 positions on a 3 x 4 grid
        for _ in range(n_per_class):
            image = 0.1 * rng.random((28, 28))
            image[r:r + 4, c:c + 4] += 1.0
            X.append(image)
            y.append(k)
    return np.array(X), np.array(y)


def test_shapes_and_parameter_count():
    """Sizes follow W2 = (W1 - F + 2P)/S + 1 and the pooling; parameters follow (F*F*D_in)*K + K."""
    shapes = [shape for _, shape, _ in layer_summary(build_cnn())]
    assert shapes[2] == (32, 14, 14) and shapes[5] == (64, 7, 7) and shapes[-1] == (11,)

    expected = 32 * (3 * 3 * 1 + 1) + 64 * (3 * 3 * 32 + 1) + (64 * 7 * 7 * 1024 + 1024) + (1024 * 11 + 11)
    assert count_params(build_cnn()) == expected == 3242379


def test_probabilities_are_valid():
    """predict_prob gives what save_results expects: shape (n, 11), non-negative, rows summing to 1."""
    X, _ = toy_data(n_per_class=1)
    prob = predict_prob(build_cnn(), to_tensors(X))
    assert prob.shape == (11, 11) and np.all(prob >= 0) and np.allclose(prob.sum(axis=1), 1.0)


def test_learns_known_problem():
    """On easy images the loss falls and (almost) all images are classified correctly."""
    X, y = toy_data()
    X_t, y_t = to_tensors(X, y)
    model = build_cnn(n_filters=(8, 16), n_dense=32, dropout=0.0)
    history, _ = train_cnn(model, X_t, y_t, lr=3e-3, epochs=30, batch_size=11, device=torch.device("cpu"), verbose=False)
    assert history["train_loss"][-1] < 0.2 * history["train_loss"][0]
    assert np.mean(predict_prob(model, X_t).argmax(axis=1) == y) >= 0.9
