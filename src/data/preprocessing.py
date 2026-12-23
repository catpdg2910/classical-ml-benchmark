"""Lấy mẫu, tạo nhiễu và xây dựng các biến đổi bên trong CV."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def stratified_subset(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Xáo từng lớp rồi chọn lớp thiếu nhiều nhất so với tỉ lệ kỳ vọng."""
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


def flip_labels(y: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Lật một tiền tố của cùng hoán vị để các mask nhiễu lồng nhau."""
    if not 0 <= rate <= 1 or set(y) != {0, 1}:
        raise ValueError("Invalid binary noise")
    noisy = y.copy()
    order = np.random.default_rng(seed).permutation(len(y))
    indices = order[: round(rate * len(y))]
    noisy[indices] = 1 - noisy[indices]
    return noisy


def build_pipeline(classifier, method, components, seed):
    """Mỗi fold fit lại median, scaler và phép chiếu trên phần train."""
    steps = [("median", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if method == "pca":
        steps.append(
            (
                "reduce",
                PCA(n_components=components, svd_solver="full", random_state=seed),
            )
        )
    elif method == "lda":
        steps.append(
            (
                "reduce",
                LinearDiscriminantAnalysis(n_components=components, solver="svd"),
            )
        )
    elif method != "none":
        raise ValueError(method)
    steps.append(("clf", classifier))
    return Pipeline(steps)
