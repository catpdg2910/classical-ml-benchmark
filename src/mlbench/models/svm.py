"""Linear and kernel support vector classifiers."""

from sklearn.svm import SVC, LinearSVC


def linear_svm(seed: int) -> LinearSVC:
    """Select the primal or dual solver based on the training matrix."""
    return LinearSVC(dual="auto", max_iter=20000, random_state=seed)


def rbf_svm(seed: int) -> SVC:
    """Return class-wise decision scores without probability calibration."""
    return SVC(kernel="rbf", decision_function_shape="ovr", random_state=seed)
