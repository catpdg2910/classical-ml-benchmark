from ..datasets import SYN as DATA
from ..models import MAIN as MODELS

__all__ = ["DATA", "MODELS", "conditions"]


def conditions(name: str, n: int, c: dict):
    """One independently generated pair per shape."""
    yield {}
