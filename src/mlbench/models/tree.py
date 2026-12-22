"""Single-tree baseline."""

from sklearn.tree import DecisionTreeClassifier


def decision_tree(seed: int) -> DecisionTreeClassifier:
    """Build a CART classifier for the tree search space."""
    return DecisionTreeClassifier(random_state=seed)
