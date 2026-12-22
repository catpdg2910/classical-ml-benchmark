from ..models import MAIN as MODELS

DATA = ["breast_cancer", "blobs"]


__all__ = ["DATA", "MODELS", "conditions"]


def conditions(name: str, n: int, c: dict):
    """Nested symmetric flips, including the clean baseline."""
    for rate in c["noise"]:
        yield dict(noise=rate)
