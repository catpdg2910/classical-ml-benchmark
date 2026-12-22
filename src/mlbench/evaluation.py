"""Fold-local selection and independent final fit."""

from time import perf_counter

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from .datasets import Split
from .models import build
from .preprocessing import corrupt, subset


def metrics(
    y: np.ndarray, pred: np.ndarray, scores: np.ndarray, classes: np.ndarray
) -> dict:
    """Average binary one-vs-rest AUCs in estimator order."""
    reason = ""
    try:
        if set(y) != set(classes) or len(classes) < 2:
            raise ValueError("Missing class")
        indices = [1] if len(classes) == 2 else range(len(classes))
        auc = np.mean([roc_auc_score(y == classes[j], scores[:, j]) for j in indices])
    except ValueError as exc:
        reason = str(exc)
        auc = np.nan
    return dict(
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        roc_auc=auc,
        auc_error=reason,
    )


def evaluate(d: Split, row: dict, c: dict) -> dict:
    """Update one metric row and return serializable arrays for paired analysis."""
    start = perf_counter()
    seed = row["seed"]
    if d.name in ("mnist", "adult") and row["train_size"] > c["cap"]:
        raise ValueError("Requested size exceeds cap")
    idx = subset(d.y, row["train_size"], seed)
    X = d.X.iloc[idx]
    y = (
        corrupt(d.y[idx], row["noise"], seed + 1)
        if row["benchmark"] == "label_noise"
        else d.y[idx]
    )
    folds = min(c["folds"], int(np.bincount(y).min()))
    if folds < 2 or set(y) != set(d.y):
        raise ValueError("Insufficient class counts")
    pipe, grid = build(
        row["model"], seed, c["spaces"], row["method"], row["components"]
    )
    budget = min(c["budget"], len(ParameterGrid(grid)))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        pipe,
        grid,
        n_iter=budget,
        cv=cv,
        scoring="f1_macro",
        refit=False,
        error_score="raise",
        random_state=seed,
        n_jobs=c["n_jobs"],
    )
    row.update(
        actual_noise=float(np.mean(y != d.y[idx])), folds=folds, candidates=budget
    )
    with threadpool_limits(1), parallel_config(backend="loky", inner_max_num_threads=1):
        tick = perf_counter()
        search.fit(X, y)
        row.update(
            search_s=perf_counter() - tick,
            cv_score=search.best_score_,
            best_params=search.best_params_,
        )
        pipe.set_params(**search.best_params_)
        tick = perf_counter()
        Z = pipe["prep"].fit_transform(X, y)
        mid = perf_counter()
        if not np.isfinite(Z).all():
            raise ValueError("Nonfinite training features")
        fit_start = perf_counter()
        clf = pipe["clf"].fit(Z, y)
        end = perf_counter()
        pred = pipe.predict(d.test)
        row.update(
            preprocess_s=mid - tick,
            fit_s=end - fit_start,
            training_s=(mid - tick) + (end - fit_start),
            inference_s=perf_counter() - end,
            features_out=Z.shape[1],
        )
        scores = (
            pipe.predict_proba(d.test)
            if hasattr(pipe, "predict_proba")
            else pipe.decision_function(d.test)
        )
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        row.update(
            metrics(d.truth, pred, scores, clf.classes_), total_s=perf_counter() - start
        )
        arrays = dict(
            idx=idx,
            train_y=y,
            truth=d.truth,
            pred=pred,
            scores=scores,
            classes=clf.classes_,
        )
        if row["method"] == "pca":
            arrays["variance"] = pipe["prep"][-1].explained_variance_ratio_
        if row["components"] == 2:
            arrays["projection"] = pipe["prep"].transform(d.test)
        if row["benchmark"] == "decision_boundary":
            a, b = [np.linspace(v.min() - 0.4, v.max() + 0.4, 130) for v in X.values.T]
            mesh = pd.DataFrame(
                np.array(np.meshgrid(a, b)).reshape(2, -1).T, columns=X.columns
            )
            arrays.update(
                points=X.values,
                a=a,
                b=b,
                region=pipe.predict(mesh).reshape(len(b), len(a)),
            )
    return arrays
