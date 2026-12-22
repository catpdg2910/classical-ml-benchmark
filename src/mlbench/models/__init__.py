"""Public interface for benchmark classifiers."""

from .registry import MAIN, REGISTRY, build

__all__ = ["MAIN", "REGISTRY", "build"]
