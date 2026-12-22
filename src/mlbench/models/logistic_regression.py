"""Linear probabilistic classification."""

from sklearn.linear_model import LogisticRegression


def logistic_regression(seed: int) -> LogisticRegression:
    """Allow additional iterations for high-dimensional training folds."""
    return LogisticRegression(max_iter=3000, random_state=seed)
