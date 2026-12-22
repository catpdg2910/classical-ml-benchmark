"""Bagging and boosting classifiers."""

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def random_forest(seed: int) -> RandomForestClassifier:
    """Leave parallel execution to cross-validation."""
    return RandomForestClassifier(n_jobs=1, random_state=seed)


def adaboost(seed: int) -> AdaBoostClassifier:
    """Use a depth-one decision stump as the weak learner."""
    stump = DecisionTreeClassifier(max_depth=1, random_state=seed)
    return AdaBoostClassifier(estimator=stump, random_state=seed)
