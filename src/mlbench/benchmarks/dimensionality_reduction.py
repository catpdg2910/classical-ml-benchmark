DATA = ["breast_cancer", "mnist"]
MODELS = ["logistic_regression", "rbf_svm", "random_forest"]


def conditions(name: str, n: int, c: dict):
    """Original feature space followed by requested projections."""
    yield {}
    for method, values in c["components"][name].items():
        for k in values:
            yield dict(method=method, components=k)
