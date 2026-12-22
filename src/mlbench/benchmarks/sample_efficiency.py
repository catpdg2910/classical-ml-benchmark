from ..datasets import REAL as DATA
from ..models import MAIN as MODELS

__all__ = ["DATA", "MODELS", "conditions"]


def conditions(name: str, n: int, c: dict):
    """Nested learning curve points."""
    for size in c["sizes"].get(name, c["sizes"]["large"]):
        yield dict(train_size=n if size == "full" else size)
