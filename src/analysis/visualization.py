"""Rebuild publication figures entirely from saved artifacts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from src.analysis.evaluation import summarize
from src.analysis.outputs import artifact_dir, prediction_path, raw_metrics_path

NAMES = {
    "gaussian_nb": "Gaussian NB",
    "logistic_regression": "Logistic",
    "linear_svm": "Linear SVM",
    "decision_tree": "Tree",
    "random_forest": "Forest",
    "adaboost": "AdaBoost",
    "dummy": "Dummy",
}
COLORS = dict(zip(NAMES, sns.color_palette("colorblind", len(NAMES))))
LABELS = dict(
    macro_f1="Macro-F1",
    accuracy="Accuracy",
    training_s="Training (s)",
    delta_f1="Clean − noisy Macro-F1",
)


def save(fig, folder, name):
    """Xuất PNG 300 DPI và PDF."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_results(root: Path):
    """Đọc CSV, dùng thêm dự đoán và tọa độ đã lưu cho hình chẩn đoán."""
    df = pd.read_csv(raw_metrics_path(root))
    summary = summarize(df)
    sns.set_theme(style="whitegrid", font_scale=0.86)
    for (benchmark, name), group in summary.groupby(["benchmark", "dataset"]):
        folder = root / artifact_dir(root, "figures", benchmark, name)
        prefix = benchmark + "_" + name
        if benchmark == "overall":
            plot_overall(folder, group, name, prefix)
        elif benchmark == "dimensionality_reduction":
            plot_reduction(folder, group, name, prefix)
        else:
            plot_curves(folder, group, name, prefix, benchmark)
    first = df.drop_duplicates(["benchmark", "dataset", "model", "condition"])
    plot_diagnostics(root, first)


def plot_overall(folder, group, name, prefix):
    """So sánh Macro-F1 và thời gian refit của B1."""
    for metric in ["macro_f1", "training_s"]:
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, (_, row) in enumerate(group.iterrows()):
            sd = row[metric + "_std"]
            ax.bar(
                i,
                row[metric + "_mean"],
                color=COLORS[row.model],
                yerr=None if pd.isna(sd) else sd,
                capsize=3,
            )
        ax.set_xticks(
            range(len(group)), [NAMES[model] for model in group.model], rotation=25
        )
        ax.set(title=name, ylabel=LABELS[metric], xlabel="Classifier")
        save(fig, folder, prefix + "_" + metric)


def plot_reduction(folder, group, name, prefix):
    """Đặt các model cạnh nhau cho từng không gian đặc trưng ở B3."""
    group = group.sort_values(["components", "method"])
    fig, ax = plt.subplots(figsize=(8, 4))
    spaces = group[["method", "components"]].drop_duplicates()
    for i, (model, series) in enumerate(group.groupby("model")):
        series = spaces.merge(series, how="left", on=["method", "components"])
        labels = [
            "Original"
            if row.method == "none"
            else f"{row.method.upper()}-{row.components}"
            for row in series.itertuples()
        ]
        err = series.macro_f1_std
        ax.bar(
            np.arange(len(labels)) + (i - 0.5) * 0.36,
            series.macro_f1_mean,
            width=0.36,
            label=NAMES[model],
            color=COLORS[model],
            yerr=err if err.notna().any() else None,
            capsize=3,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set(title=name, ylabel="Macro-F1", xlabel="Feature space")
    ax.legend(bbox_to_anchor=(1, 1))
    save(fig, folder, prefix + "_macro_f1")


def plot_curves(folder, group, name, prefix, benchmark):
    """Vẽ đường học B2 hoặc mức suy giảm B4 theo trục tương ứng."""
    x = {
        "label_noise": "noise",
        "sample_efficiency": "train_size",
    }[benchmark]
    metrics = (
        ["macro_f1", "delta_f1"]
        if x == "noise"
        else ["macro_f1", "accuracy", "training_s"]
    )
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(8, 4))
        for model, series in group.groupby("model"):
            points = series.sort_values(x)
            err = points[metric + "_std"]
            ax.errorbar(
                points[x],
                points[metric + "_mean"],
                yerr=err if err.notna().any() else None,
                label=NAMES[model],
                color=COLORS[model],
                fmt="o-",
                capsize=3,
            )
        ax.set(
            title=name,
            ylabel=LABELS[metric],
            xlabel={
                "noise": "Requested flip fraction",
                "train_size": "Training samples",
            }[x],
        )
        ax.legend(bbox_to_anchor=(1, 1))
        save(fig, folder, prefix + "_" + metric)


def plot_diagnostics(root, first):
    """Vẽ ma trận nhầm lẫn và phép chiếu từ các mảng của seed đầu."""
    for row in first[first.benchmark == "overall"].itertuples():
        folder = root / artifact_dir(
            root, "figures", row.benchmark, row.dataset, "confusion_matrices"
        )
        with np.load(prediction_path(root, row)) as arrays:
            fig, ax = plt.subplots()
            ax.grid(False)
            ConfusionMatrixDisplay.from_predictions(
                arrays["truth"], arrays["pred"], ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(f"{row.dataset} · {NAMES[row.model]} · seed {row.seed}")
            save(fig, folder, f"cm_{row.dataset}_{row.model}")
    for (name, method), group in first[first.method != "none"].groupby(
        ["dataset", "method"]
    ):
        folder = root / artifact_dir(root, "figures", "dimensionality_reduction", name)
        if method == "pca":
            row = group.loc[group.components.idxmax()]
            with np.load(prediction_path(root, row)) as arrays:
                v = arrays["variance"]
                fig, ax = plt.subplots()
                ax.bar(np.arange(len(v)) + 1, v, label="Individual")
                ax.plot(
                    np.arange(len(v)) + 1,
                    v.cumsum(),
                    "o-",
                    label="Cumulative",
                    color="darkorange",
                )
                ax.set(
                    title=f"{name} · seed {row.seed}",
                    xlabel="Principal component",
                    ylabel="Explained variance ratio",
                )
                ax.legend()
                save(fig, folder, name + "_variance")
                (root / "tables").mkdir(exist_ok=True)
                pd.DataFrame(
                    dict(
                        component=np.arange(len(v)) + 1, ratio=v, cumulative=v.cumsum()
                    )
                ).to_csv(root / "tables" / f"{name}_variance.csv", index=False)
        if (group.components >= 2).any():
            row = group[group.components >= 2].iloc[0]
            with np.load(prediction_path(root, row)) as arrays:
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                for ax, title in zip(axes, ["Full test set", "Zoom · marginal 1–99%"]):
                    for label in arrays["classes"]:
                        ax.scatter(
                            *arrays["projection"][arrays["truth"] == label].T,
                            s=3,
                            alpha=0.45,
                            label=str(label),
                        )
                    ax.set(
                        title=f"{name} · {method.upper()} · {title} · seed {row.seed}",
                        xlabel="Component 1",
                        ylabel="Component 2",
                    )
                xlim, ylim = np.percentile(arrays["projection"], [1, 99], axis=0).T
                axes[1].set(xlim=xlim, ylim=ylim)
                axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=3)
                save(fig, folder, name + "_" + method)
