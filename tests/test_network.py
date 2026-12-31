"""Synthetic correctness checks only. These fixtures contain no gait measurements."""

import numpy as np
import pytest

from src.models.network import (
    MLP,
    Adam,
    binary_cross_entropy,
    matrix_product,
    sigmoid,
    windows,
)


def test_windows_preserve_time_major_feature_order_and_repeat_the_edge():
    X = np.array([[1, 10], [2, 20], [3, 30]])
    np.testing.assert_array_equal(
        windows(X, 1),
        [[1, 10, 1, 10, 2, 20], [1, 10, 2, 20, 3, 30], [2, 20, 3, 30, 3, 30]],
    )
    np.testing.assert_array_equal(windows(X, 0), X)
    np.testing.assert_array_equal(windows([[7]], 2), [[7, 7, 7, 7, 7]])
    with pytest.raises(ValueError):
        windows(X, -1)


def test_rectangular_matrix_product_matches_numpy():
    left = np.array([[1.0, 2, 3], [-4, 5, 6]])
    right = np.arange(12).reshape(3, 4)
    np.testing.assert_allclose(matrix_product(left, right), left @ right)
    with pytest.raises(ValueError):
        matrix_product(right, left)


def test_forward_applies_hidden_relu_and_both_biases():
    net = MLP(2, hidden=(2,))
    net.params["W0"][:] = [[1, -1], [2, 0]]
    net.params["b0"][:] = [-1, 1]
    net.params["W1"][:] = [[1], [2]]
    net.params["b1"][:] = -2
    # Hidden activations are (0, 1) and (3, 0). The logits are 0 and 1.
    np.testing.assert_allclose(
        net.predict_proba([[0, 0], [2, 1]]), [0.5, 0.73105857863]
    )


def test_extreme_logits_do_not_overflow_or_clip_large_errors():
    logits = np.array([-1000.0, 0.0, 1000.0])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        np.testing.assert_allclose(sigmoid(logits), [0, 0.5, 1])
        assert binary_cross_entropy(logits, [1, 0, 0]) == pytest.approx(
            (2000 + np.log(2)) / 3
        )


@pytest.mark.parametrize("l2", [0.0, 0.03])
def test_all_weight_and_bias_gradients_against_central_differences(l2):
    X = np.random.default_rng(12).normal(size=(5, 3))
    net = MLP(3, hidden=(4, 3), seed=7)
    before = net.predict_proba(X)
    assert net.gradient_check(X, [1, 0, 0, 1, 0], l2=l2) < 1e-7
    np.testing.assert_array_equal(net.predict_proba(X), before)


def test_adam_corrects_both_moments_and_retains_them_across_steps():
    params = {"weight": np.array([1.0, -1.0])}
    adam = Adam(params)
    adam.step({"weight": np.array([2.0, -2.0])}, learning_rate=0.1)
    np.testing.assert_allclose(params["weight"], [0.9, -0.9])
    # Bias-corrected first and second moments of [2, 0] are 0.94737 and 1.999.
    adam.step({"weight": np.zeros(2)}, learning_rate=0.1)
    np.testing.assert_allclose(params["weight"], [0.8329942, -0.8329942])


def test_sgd_step_uses_mean_gradient_penalizes_weights_and_leaves_bias_unregularized():
    net = MLP(1, hidden=(), seed=16)
    w = net.params["W0"].item()
    X, y = np.array([[-1.0], [1.0]]), [0, 1]
    # Standardized inputs are unchanged. Each sample contributes sigmoid(w) - 1.
    grad = 1 / (1 + np.exp(-w)) - 1 + 0.3 * w
    net.fit(X, y, X, y, epochs=1, optimizer="sgd", learning_rate=0.2, l2=0.3)
    assert net.params["W0"].item() == pytest.approx(w - 0.2 * grad)
    assert net.params["b0"].item() == pytest.approx(0.0)


def test_standardization_uses_training_rows_only_and_handles_a_constant_column():
    net = MLP(2)
    net.fit([[2, 7], [6, 7]], [0, 1], [[200, -45]], [1], epochs=1)
    np.testing.assert_allclose(net.mean, [4, 7])
    np.testing.assert_allclose(net.scale, [2, 1])


def test_best_epoch_restored_when_held_out_labels_disagree():
    # Constant input isolates the intercept. Every training update worsens validation.
    net = MLP(1, hidden=()).fit(
        [[2]], [1], [[2]], [0], epochs=10, patience=2, learning_rate=0.1, decay=1.0
    )
    assert len(net.history) == 3
    assert net.best_epoch == 1
    assert net.history[1]["learning_rate"] == pytest.approx(0.05)
    p = net.predict_proba([[2]])[0]
    assert -np.log(1 - p) == pytest.approx(net.history[0]["val_loss"])


def test_xor_training_reduces_loss_and_reproduces_predictions_after_save(tmp_path):
    # Intentional reuse of the four points for a memorization test only.
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])
    net = MLP(2, hidden=(8, 8), seed=6)
    opts = {"epochs": 150, "batch_size": 3, "learning_rate": 0.02, "patience": 40}
    net.fit(X, y, X, y, **opts)
    assert net.history[-1]["loss"] < 0.1 * net.history[0]["loss"]
    p = net.predict_proba(X)
    np.testing.assert_allclose(p, y, atol=0.03)
    path = tmp_path / "weights"
    net.save(path)
    loaded = MLP.load(path)
    assert loaded.history == net.history
    assert loaded.best_epoch == net.best_epoch
    np.testing.assert_array_equal(loaded.predict_proba(X), p)
    net.fit(X, y, X, y, **opts)
    np.testing.assert_array_equal(net.predict_proba(X), p)


@pytest.mark.parametrize(
    "X, y", [([[np.nan]], [0]), ([[1]], [2]), ([[1]], []), ([], [])]
)
def test_invalid_samples_rejected_before_training(X, y):
    with pytest.raises(ValueError):
        MLP(1).fit(X, y, [[1]], [0])


@pytest.mark.parametrize(
    "options",
    [
        {"learning_rate": 0},
        {"batch_size": 0},
        {"epochs": 0},
        {"l2": -1},
        {"optimizer": "??"},
    ],
)
def test_invalid_training_options_rejected(options):
    with pytest.raises(ValueError):
        MLP(1).fit([[1]], [1], [[2]], [1], **options)
