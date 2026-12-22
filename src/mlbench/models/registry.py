"""Map benchmark names to classifier factories and assemble pipelines."""

from sklearn.pipeline import Pipeline

from .dummy import dummy
from .ensemble import adaboost, random_forest
from .logistic_regression import logistic_regression
from .naive_bayes import gaussian_nb
from .svm import linear_svm, rbf_svm
from .tree import decision_tree

REGISTRY = {
    "gaussian_nb": gaussian_nb,
    "logistic_regression": logistic_regression,
    "linear_svm": linear_svm,
    "rbf_svm": rbf_svm,
    "decision_tree": decision_tree,
    "random_forest": random_forest,
    "adaboost": adaboost,
    "dummy": dummy,
}
MAIN = [name for name in REGISTRY if name != "dummy"]


def build(
    name: str, seed: int, spaces: dict, method: str = "none", k: int = 0
) -> tuple[Pipeline, dict]:
    """Create an unfitted pipeline and prefixed parameter distributions."""
    from ..preprocessing import transform

    pipe = Pipeline(
        [("prep", transform(method, k, seed)), ("clf", REGISTRY[name](seed))]
    )
    return pipe, {"clf__" + key: v for key, v in spaces[name].items()}
