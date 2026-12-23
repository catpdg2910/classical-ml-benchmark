"""Chọn tham số trên train, chấm test và tổng hợp theo seed."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from src.analysis.outputs import prediction_path
from src.models.models import get_model
from src.data.preprocessing import build_pipeline, flip_labels, stratified_subset


def metrics(y, pred, scores, classes):
    """AUC lớp 1 cho nhị phân, trung bình các AUC one-vs-rest cho đa lớp."""
    indices = [1] if len(classes) == 2 else range(len(classes))
    auc = [roc_auc_score(y == classes[j], scores[:, j]) for j in indices]
    return dict(
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        roc_auc=np.mean(auc),
    )


def evaluate(data, seed, config, model, size, method="none", components=0, noise=0):
    """Tuning chỉ trên subset hiện tại. Trả về một dòng metrics và mảng dự đoán."""
    idx = stratified_subset(data.y_train, size, seed)
    X = data.X_train.iloc[idx]
    y = data.y_train[idx]
    if noise:
        y = flip_labels(y, noise, seed + 1)
    folds = min(config["folds"], int(np.bincount(y).min()))
    if folds < 2 or set(y) != set(data.y_train):
        raise ValueError("Mỗi lớp cần ít nhất hai mẫu để chạy CV")

    classifier, grid = get_model(model, data.name, seed)
    pipeline = build_pipeline(classifier, method, components, seed)
    candidates = min(config["budget"], len(ParameterGrid(grid)))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        pipeline,
        grid,
        n_iter=candidates,
        cv=cv,
        scoring="f1_macro",
        refit=True,
        random_state=seed,
        error_score="raise",
        n_jobs=1,
    )
    with threadpool_limits(1):
        start = perf_counter()
        search.fit(X, y)
        search_s = perf_counter() - start - search.refit_time_
        if not np.isfinite(search.cv_results_["mean_test_score"]).all():
            raise ValueError("CV score không hữu hạn")
        best = search.best_estimator_
        dimensions = best["clf"].n_features_in_
        if components and dimensions != components:
            raise ValueError(f"Yêu cầu {components} chiều, nhận {dimensions}")

        start = perf_counter()
        pred = best.predict(data.X_test)
        inference_s = perf_counter() - start
        if hasattr(best, "predict_proba"):
            scores = best.predict_proba(data.X_test)
        else:
            scores = best.decision_function(data.X_test)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
        arrays = dict(
            idx=idx,
            train_y=y,
            truth=data.y_test,
            pred=pred,
            scores=scores,
            classes=best.classes_,
        )
        if method == "pca":
            arrays["variance"] = best["reduce"].explained_variance_ratio_
        if components >= 2:
            arrays["projection"] = best[:-1].transform(data.X_test)[:, :2]
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("Dự đoán hoặc phép chiếu không hữu hạn")

    row = dict(
        dataset=data.name,
        seed=seed,
        model=model,
        train_size=size,
        test_size=len(pred),
        method=method,
        components=components,
        noise=noise,
        actual_noise=float(np.mean(y != data.y_train[idx])),
        features_in=X.shape[1],
        features_out=dimensions,
        folds=folds,
        candidates=candidates,
        best_params=search.best_params_,
        cv_score=search.best_score_,
        search_s=search_s,
        training_s=search.refit_time_,
        inference_s=inference_s,
    )
    row.update(metrics(data.y_test, pred, scores, best.classes_))
    return row, arrays


KEY = ["benchmark", "dataset", "condition"]
PAIRS = [
    ("gaussian_nb", "logistic_regression"),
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
]


def holm(p: list[float]) -> np.ndarray:
    """Hiệu chỉnh p theo Holm rồi trả về đúng thứ tự các cặp ban đầu."""
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return out


def paired(y: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int, reps: int) -> dict:
    """McNemar exact và bootstrap ghép cặp cho chênh lệch Macro-F1 A − B."""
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
    """Tính mức giảm B4 theo từng seed trước khi lấy mean và SD mẫu."""
    ids = ["dataset", "model", "seed"]
    noise = df.benchmark == "label_noise"
    clean = df[noise & (df.noise == 0)].set_index(ids).macro_f1
    base = clean.reindex(pd.MultiIndex.from_frame(df[ids])).to_numpy()
    df["delta_f1"] = np.where(noise, base - df.macro_f1, np.nan)
    summary = df.groupby(
        KEY + ["model", "train_size", "method", "components", "noise"]
    )[METRICS].agg(["mean", "std", "count"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    summary["rank"] = summary.groupby(KEY).macro_f1_mean.rank(ascending=False)
    return summary


def comparisons(root: Path, df: pd.DataFrame, reps: int) -> pd.DataFrame:
    """So sánh ba cặp B1 theo dataset và seed trên cùng tập test."""
    out = []
    for keys, g in df[df.benchmark == "overall"].groupby(KEY + ["seed"]):
        paths = {row.model: prediction_path(root, row) for row in g.itertuples()}
        family = []
        for a, b in PAIRS:
            if a not in paths or b not in paths:
                continue
            with np.load(paths[a]) as x, np.load(paths[b]) as z:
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
