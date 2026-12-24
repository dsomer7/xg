import numpy as np
import pytest

from xg.logistic import fit_logistic, log_loss, predict_logistic, sigmoid


def test_sigmoid():
    assert sigmoid(0) == 0.5
    assert sigmoid(3) == pytest.approx(1 - sigmoid(-3))  # the curve is symmetric about 0.5
    assert 0 < sigmoid(-50) < 1e-20
    assert sigmoid(50) == 1.0  # 1 - 2e-22 is too close to 1 for a float to tell apart


def test_log_loss():
    y = np.array([1, 0])
    assert log_loss(y, np.array([0.5, 0.5])) == pytest.approx(np.log(2))
    assert log_loss(y, np.array([0.9, 0.1])) == pytest.approx(-np.log(0.9))
    assert log_loss(np.array([1]), np.array([0.0])) == pytest.approx(34.54, abs=0.01)  # clipped, not infinite


def test_with_no_features_it_learns_the_base_rate():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    weights, _ = fit_logistic(np.empty((10, 0)), y)
    assert sigmoid(weights[0]) == pytest.approx(0.1)


def test_it_finds_the_weights_that_made_the_data():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 30, size=(20_000, 1))
    y = rng.random(20_000) < sigmoid(1.0 - 0.2 * X[:, 0])
    weights, losses = fit_logistic(X, y, steps=2000)
    assert weights == pytest.approx([1.0, -0.2], abs=0.05)
    assert losses[-1] < losses[0]
    assert predict_logistic(weights, np.array([[5.0]])) == pytest.approx(sigmoid(0.0), abs=0.02)
