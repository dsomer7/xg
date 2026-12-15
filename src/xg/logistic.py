"""Logistic regression by hand, in numpy: the model inside the simplest xG"""

import numpy as np 


def sigmoid(z):
    """The curve: squeezes any number into a probability between 0 and 1"""
    return 1 / (1 + np.exp(-z))


def log_loss(y, p) -> float:
    """The average surprise of probabilities 'p' at outcomes 'y' (1 = goal, 0 = no goal)"""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_logistic(
    X: np.ndarray, 
    y: np.ndarray, 
    learning_rate: float = 1.0, 
    steps: int = 500
) -> tuple[np.ndarray, list[float]]:
    """Fit P(goal) = sigmoid(w0 + w1 x1 + w2 x2 + ...) by gradient descent on the log loss.
    
    X has one row per shot and one column per feature. Returns the weights [w0, w1, w2, ...],
    in the features' own units, and the log loss before every step.
    """
    mean, std = X.mean(axis=0), X.std(axis=0)
    Z = np.column_stack([np.ones(len(X)), (X - mean) / std])
    w = np.zeros(Z.shape[1])
    losses = []
    for _ in range(steps):
        p = sigmoid(Z @ w)
        losses.append(log_loss(y, p))
        gradient = Z.T @ (p - y) / len(y)
        w = w - learning_rate * gradient
    slopes = w[1:] / std
    intercept = w[0] -  np.sum(slopes * mean)
    return np.concatenate([[intercept], slopes]), losses


def predict_logistic(weights: np.ndarray, X: np.ndarray) -> np.ndarray:
    """The probvability of a goal for each row of X, with weights from fit_logistic"""
    return sigmoid(weights[0] + X @ weights[1:])