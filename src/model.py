import numpy as np


def predict(X, w, b):
    """
    Compute predictions for linear regression
    X: (m, n)
    w: (n,)
    b: scalar
    """
    return np.dot(X, w) + b


def initialize_parameters(n_features):
    """
    Initialize weights and bias
    """
    w = np.zeros(n_features)
    b = 0.0
    return w, b


def compute_cost(X, y, w, b):
    """
    Compute Mean Squared Error cost
    """
    m = X.shape[0]

    predictions = np.dot(X, w) + b
    errors = predictions - y

    cost = (1 / (2 * m)) * np.sum(errors ** 2)

    return cost


def compute_gradient(X, y, w, b):
    """
    Compute gradients for linear regression
    """
    m = X.shape[0]

    predictions = np.dot(X, w) + b
    errors = predictions - y

    dj_dw = (1 / m) * np.dot(X.T, errors)
    dj_db = (1 / m) * np.sum(errors)

    return dj_dw, dj_db


def compute_rmse(X, y, w, b):
    predictions = np.dot(X, w) + b
    mse = np.mean((predictions - y) ** 2)
    rmse = np.sqrt(mse)
    return rmse


def gradient_descent(X, y, w, b, alpha, iterations):
    """
    Perform gradient descent to learn w and b
    """
    for i in range(iterations):
        dj_dw, dj_db = compute_gradient(X, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i % 100 == 0:
            cost = compute_cost(X, y, w, b)
            print(f"Iteration {i}: Cost = {cost}")

    return w, b

