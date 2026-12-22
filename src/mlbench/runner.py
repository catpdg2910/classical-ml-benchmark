"""Atomic per-job checkpoints and immutable run settings."""

import json
import logging
import os
import platform
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from .config import BENCH
from .datasets import load
from .evaluation import evaluate


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def run(c: dict, resume: Path | None = None) -> Path:
    """Run compatible cases and checkpoint failures for retry."""
    root = resume or Path(c["output"]) / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    )
    if not resume:
        root.mkdir(parents=True)
        for folder in ["jobs", "logs", "predictions", "tables", "figures"]:
            (root / folder).mkdir()
        (root / "config_snapshot.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        _save(
            root / "environment.json",
            dict(
                python=sys.version,
                platform=platform.platform(),
                cpu=platform.processor(),
                threads=os.cpu_count(),
                blas_limit=1,
                packages={
                    p: version(p)
                    for p in [
                        "numpy",
                        "scipy",
                        "pandas",
                        "scikit-learn",
                        "matplotlib",
                        "seaborn",
                        "PyYAML",
                        "joblib",
                        "threadpoolctl",
                    ]
                },
            ),
        )
    elif yaml.safe_load((root / "config_snapshot.yaml").read_text()) != c:
        raise ValueError("Snapshot mismatch")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.StreamHandler(), logging.FileHandler(root / "logs/run.log")],
        force=True,
    )
    logging.captureWarnings(True)
    logging.info("Run %s", root)
    metadata = {}
    rows = []
    for name in c["datasets"]:
        tasks = [
            (b, BENCH[b], m)
            for b in c["benchmarks"]
            for m in c["models"]
            if name in BENCH[b].DATA and m in BENCH[b].MODELS
        ]
        if not tasks:
            continue
        for seed in c["seeds"]:
            try:
                d = load(name, seed, c)
                metadata[f"{name}-{seed}"] = d.meta
                _save(root / "dataset_metadata.json", metadata)
            except Exception as exc:
                logging.exception("Load %s", name)
                rows.append(
                    dict(
                        run_id=root.name,
                        dataset=name,
                        seed=seed,
                        status="failed",
                        error=str(exc),
                        benchmark="load",
                    )
                )
                continue
            n = min(len(d.X), c["cap"]) if name in ["adult", "mnist"] else len(d.X)
            for b, module, m in tasks:
                for changes in module.conditions(name, n, c):
                    case = dict(train_size=n, method="none", components=0, noise=0)
                    case.update(changes)
                    cond = "-".join(map(str, case.values()))
                    key = f"{b}_{name}_{seed}_{m}_{cond}"
                    path = root / "jobs" / (key + ".json")
                    dest = root / "predictions" / (key + ".npz")
                    if resume and path.exists() and dest.exists():
                        previous = json.loads(path.read_text())
                        if previous["status"] == "ok":
                            rows.append(previous)
                            continue
                    logging.info("%s", key)
                    row = dict(
                        run_id=root.name,
                        benchmark=b,
                        dataset=name,
                        seed=seed,
                        model=m,
                        condition=cond,
                        job=key,
                        test_size=len(d.test),
                        features_in=d.X.shape[1],
                        status="ok",
                        error="",
                        **case,
                    )
                    try:
                        arrays = evaluate(d, row, c)
                        with dest.with_suffix(".tmp").open("wb") as f:
                            np.savez_compressed(f, **arrays)
                        dest.with_suffix(".tmp").replace(dest)
                    except Exception as exc:
                        logging.exception("Failed %s", key)
                        row.update(status="failed", error=repr(exc))
                    _save(path, row)
                    rows.append(row)
    if not rows:
        raise ValueError("No compatible jobs")
    df = pd.DataFrame(rows)
    for field in (
        "model",
        "condition",
        "job",
        "test_size",
        "train_size",
        "method",
        "components",
        "noise",
        "features_in",
        "features_out",
        "best_params",
        "cv_score",
        "accuracy",
        "macro_f1",
        "roc_auc",
        "training_s",
        "inference_s",
    ):
        if field not in df:
            df[field] = None
    df.to_csv(root / "raw_metrics.csv", index=False)
    if "best_params" in df:
        df[["job", "best_params", "cv_score"]].to_csv(
            root / "best_parameters.csv", index=False
        )
    return root
