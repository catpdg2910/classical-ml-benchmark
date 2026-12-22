"""Sanity check for the overall benchmark."""

from sklearn.dummy import DummyClassifier


def dummy(seed: int) -> DummyClassifier:
    """Always predict the training majority class, independently of the seed."""
    return DummyClassifier(strategy="most_frequent")
