"""Các classifier và miền tìm kiếm siêu tham số."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PARAMETERS = {
    "gaussian_nb": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
    "logistic_regression": {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["lbfgs"],
        "penalty": ["l2"],
    },
    "linear_svm": {"C": [0.001, 0.01, 0.1, 1, 10]},
    "decision_tree": {
        "max_depth": [3, 8, None],
        "min_samples_leaf": [1, 4],
        "min_samples_split": [2, 10],
    },
    "random_forest": {
        "n_estimators": [50, 100],
        "max_depth": [8, None],
        "max_features": ["sqrt", 0.5],
        "min_samples_leaf": [1, 3],
    },
    "adaboost": {"n_estimators": [25, 50, 100], "learning_rate": [0.1, 0.5, 1.0]},
    "dummy": {},
}


def get_model(name, dataset, seed):
    """Trả về estimator chưa fit và lưới tham số cho bước clf trong pipeline."""
    models = {
        "gaussian_nb": GaussianNB(),
        "logistic_regression": LogisticRegression(max_iter=3000, random_state=seed),
        "linear_svm": LinearSVC(dual="auto", max_iter=20000, random_state=seed),
        "decision_tree": DecisionTreeClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(n_jobs=1, random_state=seed),
        "adaboost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
            random_state=seed,
        ),
        "dummy": DummyClassifier(strategy="most_frequent"),
    }
    params = PARAMETERS[name]
    if name == "linear_svm" and dataset == "mnist":
        # C lớn làm CV trên 784 chiều rất chậm. B1 và B3 dùng cùng lưới.
        params = {"C": [0.0001, 0.001, 0.01]}
    return models[name], {"clf__" + key: values for key, values in params.items()}
