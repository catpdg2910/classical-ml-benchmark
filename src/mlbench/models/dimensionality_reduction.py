"""Feature projections used by the dimensionality reduction benchmark."""

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


class CheckedLDA(LinearDiscriminantAnalysis):
    """Reject silent truncation of the requested discriminant space."""

    def transform(self, X):
        z = super().transform(X)
        if z.shape[1] != self.n_components:
            raise ValueError("LDA rank deficient")
        return z


def build_reducer(method: str, k: int, seed: int) -> PCA | CheckedLDA:
    """Create a fold-local projection with exactly k requested components."""
    if k < 1:
        raise ValueError("Invalid dimension")
    if method == "lda":
        return CheckedLDA(n_components=k, solver="svd")
    if method == "pca":
        return PCA(n_components=k, random_state=seed, svd_solver="full")
    raise KeyError(method)
