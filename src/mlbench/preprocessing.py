"""Condition-specific training rows and fold-local projections."""

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models.dimensionality_reduction import CheckedLDA as CheckedLDA
from .models.dimensionality_reduction import build_reducer


def subset(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Prefix of a stratified queue, choosing largest class deficit first."""
    groups = np.unique(y)
    if not len(groups) <= n <= len(y):
        raise ValueError(f"Invalid size {n}/{len(y)}")
    rng = np.random.default_rng(seed)
    queues = [rng.permutation(np.flatnonzero(y == k)) for k in groups]
    counts = np.zeros(len(groups), int)
    proportions = np.array(list(map(len, queues))) / len(y)
    out = np.empty(n, int)
    for i in range(n):
        j = np.argmax((i + 1) * proportions - counts)
        out[i] = queues[j][counts[j]]
        counts[j] += 1
    if not counts.all():
        raise ValueError("Subset missing class")
    return out


def corrupt(y: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Flip a prefix of a fixed permutation of binary labels."""
    if not 0 <= rate <= 1 or set(y) != {0, 1}:
        raise ValueError("Invalid binary noise")
    noisy = y.copy()
    noisy[np.random.default_rng(seed).permutation(len(y))[: round(rate * len(y))]] ^= 1
    return noisy


def transform(method: str, k: int, seed: int):
    """Return unfitted numeric/categorical preprocessing and optional reduction."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    columns = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
        ]
    )
    if method == "none":
        return columns
    return make_pipeline(columns, build_reducer(method, k, seed))
