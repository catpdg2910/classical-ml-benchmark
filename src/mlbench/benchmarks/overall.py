from ..datasets import REAL as DATA
from ..models import REGISTRY as MODELS

__all__ = ["DATA", "MODELS", "conditions"]


def conditions(name: str, n: int, c: dict):
    """One full or capped training partition."""
    yield {}
