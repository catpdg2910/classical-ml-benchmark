"""Descriptive statistics and pre-specified paired tests."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

KEY = ["benchmark", "dataset", "condition"]
PAIRS = [
    ("linear_svm", "rbf_svm"),
    ("decision_tree", "random_forest"),
    ("decision_tree", "adaboost"),
]
METRICS = [
    "macro_f1",
    "accuracy",
    "roc_auc",
    "training_s",
    "inference_s",
    "delta_f1",
    "retention",
    "search_s",
    "fit_s",
    "preprocess_s",
    "total_s",
]


def holm(p: list[float]) -> np.ndarray:
    """Return step-down adjusted probabilities in original order."""
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return out


def paired(y: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int, reps: int) -> dict:
    """Exact McNemar and percentile paired bootstrap for A minus B."""
    u = int(((a == y) & (b != y)).sum())
    v = int(((b == y) & (a != y)).sum())
    rng = np.random.default_rng(seed)
    k = int(y.max()) + 1

    def score(code):
        cm = np.bincount(code, minlength=k * k).reshape(k, k)
        return (2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean()

    left, right = k * y + a, k * y + b
    diffs = []
    for _ in range(reps):
        i = rng.integers(len(y), size=len(y))
        diffs.append(score(left[i]) - score(right[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(
        only_a=u,
        only_b=v,
        p=binomtest(u, u + v).pvalue if u + v else 1,
        difference=f1_score(y, a, average="macro") - f1_score(y, b, average="macro"),
        low=lo,
        high=hi,
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Attach seed-matched degradation and aggregate valid rows."""
    ids = ["dataset", "model", "seed"]
    noise = df.benchmark == "label_noise"
    clean = df[noise & (df.noise == 0)].set_index(ids).macro_f1
    base = clean.reindex(pd.MultiIndex.from_frame(df[ids])).to_numpy()
    df["delta_f1"] = np.where(noise, base - df.macro_f1, np.nan)
    df["retention"] = df.macro_f1.div(
        pd.Series(base, index=df.index).replace(0, np.nan)
    ).where(noise)
    summary = df.groupby(
        KEY + ["model", "train_size", "method", "components", "noise"]
    )[METRICS].agg(["mean", "std", "count", "min", "max"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    summary["rank"] = summary.groupby(KEY).macro_f1_mean.rank(ascending=False)
    return summary


def comparisons(root: Path, df: pd.DataFrame, reps: int) -> pd.DataFrame:
    """Correct the available planned family within each test partition."""
    out = []
    for keys, g in df.groupby(KEY + ["seed"]):
        jobs = g.set_index("model").job
        family = []
        for a, b in PAIRS:
            if a not in jobs or b not in jobs:
                continue
            with (
                np.load(root / "predictions" / (jobs[a] + ".npz")) as x,
                np.load(root / "predictions" / (jobs[b] + ".npz")) as z,
            ):
                if not all(
                    np.array_equal(x[key], z[key])
                    for key in ["truth", "idx", "train_y"]
                ):
                    raise ValueError("Mismatched partitions")
                family.append(
                    dict(
                        zip(KEY + ["seed"], keys),
                        a=a,
                        b=b,
                        **paired(x["truth"], x["pred"], z["pred"], int(keys[-1]), reps),
                    )
                )
        for item, p in zip(family, holm([item["p"] for item in family])):
            out.append(dict(item, p_holm=p))
    return pd.DataFrame(
        out,
        columns=KEY
        + [
            "seed",
            "a",
            "b",
            "only_a",
            "only_b",
            "p",
            "difference",
            "low",
            "high",
            "p_holm",
        ],
    )
