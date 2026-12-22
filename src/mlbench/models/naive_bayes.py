"""Generative classification."""

from sklearn.naive_bayes import GaussianNB


def gaussian_nb(seed: int) -> GaussianNB:
    """GaussianNB is deterministic and accepts no random state."""
    return GaussianNB()
