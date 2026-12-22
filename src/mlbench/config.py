"""Resolve profiles before filtering or snapshotting."""

from pathlib import Path

import yaml

from .benchmarks import (
    decision_boundary,
    dimensionality_reduction,
    label_noise,
    overall,
    sample_efficiency,
)
from .datasets import REAL, SYN
from .models import REGISTRY

BENCH = {
    m.__name__.split(".")[-1]: m
    for m in (
        overall,
        sample_efficiency,
        decision_boundary,
        dimensionality_reduction,
        label_noise,
    )
}


def config(profile: str, override: Path | None = None) -> dict:
    """Recursively overlay standard with profile and optional experiment YAML."""

    def merge(a, b):
        for key, v in b.items():
            if key not in a:
                raise ValueError(f"Unknown field {key}")
            if isinstance(v, dict):
                merge(a[key], v)
            else:
                a[key] = v

    root = Path("configs")
    c = yaml.safe_load((root / "standard.yaml").read_text())
    c.update(profile=profile, spaces=yaml.safe_load((root / "models.yaml").read_text()))
    for path in [root / (profile + ".yaml"), override]:
        if path:
            merge(c, yaml.safe_load(path.read_text()))
    for key, allowed in [
        ("models", REGISTRY),
        ("datasets", REAL + SYN),
        ("benchmarks", BENCH),
    ]:
        if not c[key] or len(set(c[key])) != len(c[key]) or set(c[key]) - set(allowed):
            raise ValueError(key)
    if (
        not c["seeds"]
        or len(set(c["seeds"])) != len(c["seeds"])
        or not all(0 <= s < 2**32 for s in c["seeds"])
    ):
        raise ValueError("seeds")
    if (
        c["folds"] < 2
        or c["budget"] < 1
        or not c["n_jobs"]
        or c["dpi"] < 300
        or c["bootstrap"] < 1
        or not 0 < c["test_fraction"] < 1
    ):
        raise ValueError("Invalid experimental settings")
    if 0 not in c["noise"] or not all(0 <= r <= 1 for r in c["noise"]):
        raise ValueError("noise")
    for values in [
        c["noise"],
        *c["sizes"].values(),
        *(v for methods in c["components"].values() for v in methods.values()),
    ]:
        if not values or len(set(values)) != len(values):
            raise ValueError("Empty or repeated conditions")
    if not isinstance(c["cap"], int) or c["cap"] < 1:
        raise ValueError("Invalid cap")
    return c
