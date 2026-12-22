"""Rebuild publication figures entirely from saved artifacts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from .models import REGISTRY

COLORS = dict(zip(REGISTRY, sns.color_palette("colorblind", 8)))
NAMES = dict(
    zip(
        REGISTRY,
        [
            "Gaussian NB",
            "Logistic",
            "Linear SVM",
            "RBF SVM",
            "Tree",
            "Forest",
            "AdaBoost",
            "Dummy",
        ],
    )
)
LABELS = dict(
    macro_f1="Macro-F1",
    accuracy="Accuracy",
    roc_auc="ROC-AUC",
    training_s="Training (s)",
    inference_s="Inference (s)",
    delta_f1="Clean − noisy Macro-F1",
)


def render(root: Path, df: pd.DataFrame, summary: pd.DataFrame, c: dict) -> None:
    """Plot mean ± sample SD and first available seed diagnostics."""
    sns.set_theme(style="whitegrid", font_scale=0.86)

    def save(fig, name):
        fig.tight_layout()
        for ext in ["png", "pdf"] if c["vector"] else ["png"]:
            fig.savefig(
                root / "figures" / f"{name}.{ext}", dpi=c["dpi"], bbox_inches="tight"
            )
        plt.close(fig)

    def arrays(row):
        return np.load(root / "predictions" / (row.job + ".npz"))

    meta = json.loads((root / "dataset_metadata.json").read_text())
    for name, g in df.groupby("dataset"):
        seed = g.seed.iloc[0]
        info = meta[f"{name}-{seed}"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for ax, key in zip(axes, ["train", "test"]):
            ax.bar(info["labels"], info[key]["counts"])
            ax.set(
                title=f"{name} · {key} · seed {seed}", xlabel="Class", ylabel="Samples"
            )
        save(fig, name + "_classes")
    fig, ax = plt.subplots()
    counts = {n: meta[f"{n}-{g.seed.iloc[0]}"] for n, g in df.groupby("dataset")}
    pd.DataFrame(
        {n: {k: v[k]["n"] for k in ["train", "test"]} for n, v in counts.items()}
    ).T.plot.bar(ax=ax, rot=25)
    ax.set(ylabel="Samples before subsampling", xlabel="Dataset")
    save(fig, "datasets")
    for (b, name), g in summary.groupby(["benchmark", "dataset"]):
        prefix = b + "_" + name
        if b in ["overall", "decision_boundary"]:
            for metric in list(LABELS)[:-1]:
                fig, ax = plt.subplots(figsize=(8, 4))
                for i, (_, r) in enumerate(g.iterrows()):
                    sd = r[metric + "_std"]
                    ax.bar(
                        i,
                        r[metric + "_mean"],
                        color=COLORS[r.model],
                        yerr=None if pd.isna(sd) else sd,
                        capsize=3,
                    )
                ax.set_xticks(range(len(g)), [NAMES[m] for m in g.model], rotation=25)
                ax.set(title=name, ylabel=LABELS[metric], xlabel="Classifier")
                save(fig, prefix + "_" + metric)
            fig, ax = plt.subplots()
            for r in g.itertuples():
                ax.errorbar(
                    r.training_s_mean,
                    r.macro_f1_mean,
                    xerr=None if pd.isna(r.training_s_std) else r.training_s_std,
                    yerr=None if pd.isna(r.macro_f1_std) else r.macro_f1_std,
                    fmt="o",
                    color=COLORS[r.model],
                    label=NAMES[r.model],
                )
            ax.set(xlabel="Training (s)", ylabel="Macro-F1", title=name)
            ax.legend(bbox_to_anchor=(1, 1))
            save(fig, prefix + "_tradeoff")
        else:
            x = {
                "label_noise": "noise",
                "sample_efficiency": "train_size",
                "dimensionality_reduction": "components",
            }[b]
            metrics = (
                ["macro_f1", "accuracy", "delta_f1"]
                if x == "noise"
                else ["macro_f1", "accuracy", "training_s", "inference_s"]
            )
            for metric in metrics:
                fig, ax = plt.subplots(figsize=(8, 4))
                for (m, method), series in g.groupby(["model", "method"]):
                    s = series.sort_values(x)
                    err = s[metric + "_std"]
                    ax.errorbar(
                        s[x],
                        s[metric + "_mean"],
                        yerr=err if err.notna().any() else None,
                        label=NAMES[m] + (" " + method if x == "components" else ""),
                        color=COLORS[m],
                        fmt={"none": "o-", "lda": "s--", "pca": "^-"}[method],
                        capsize=3,
                    )
                ax.set(
                    title=name,
                    ylabel=LABELS[metric],
                    xlabel={
                        "noise": "Requested flip fraction",
                        "train_size": "Training samples",
                        "components": "Components (0 = original)",
                    }[x],
                )
                ax.legend(bbox_to_anchor=(1, 1))
                save(fig, prefix + "_" + metric)
    first = df.drop_duplicates(["benchmark", "dataset", "model", "condition"])
    for r in first[first.benchmark == "overall"].itertuples():
        with arrays(r) as z:
            fig, ax = plt.subplots()
            ax.grid(False)
            ConfusionMatrixDisplay.from_predictions(
                z["truth"], z["pred"], ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(f"{r.dataset} · {NAMES[r.model]} · seed {r.seed}")
            save(fig, f"cm_{r.dataset}_{r.model}")
    for (name, method), g in first[first.method != "none"].groupby(
        ["dataset", "method"]
    ):
        if method == "pca":
            r = g.loc[g.components.idxmax()]
            with arrays(r) as z:
                v = z["variance"]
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
                    title=f"{name} · seed {r.seed}",
                    xlabel="Principal component",
                    ylabel="Explained variance ratio",
                )
                ax.legend()
                save(fig, name + "_variance")
                pd.DataFrame(
                    dict(
                        component=np.arange(len(v)) + 1, ratio=v, cumulative=v.cumsum()
                    )
                ).to_csv(root / "tables" / f"{name}_variance.csv", index=False)
        if (g.components == 2).any():
            r = g[g.components == 2].iloc[0]
            with arrays(r) as z:
                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                for ax, title in zip(axes, ["Full test set", "Zoom · marginal 1–99%"]):
                    for label in z["classes"]:
                        ax.scatter(
                            *z["projection"][z["truth"] == label].T,
                            s=3,
                            alpha=0.45,
                            label=str(label),
                        )
                    ax.set(
                        title=f"{name} · {method.upper()} · {title} · seed {r.seed}",
                        xlabel="Component 1",
                        ylabel="Component 2",
                    )
                xlim, ylim = np.percentile(z["projection"], [1, 99], axis=0).T
                axes[1].set(xlim=xlim, ylim=ylim)
                axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=3)
                save(fig, name + "_" + method)
    boundary = first[first.benchmark == "decision_boundary"]
    if boundary.empty:
        return
    names = boundary.dataset.unique()
    models = boundary.model.unique()
    fig, axes = plt.subplots(
        len(names),
        len(models),
        squeeze=False,
        figsize=(3 * len(models), 2.85 * len(names)),
    )
    for i, name in enumerate(names):
        for j, m in enumerate(models):
            ax = axes[i, j]
            match = boundary[(boundary.dataset == name) & (boundary.model == m)]
            if match.empty:
                ax.axis("off")
                continue
            r = match.iloc[0]
            with arrays(r) as z:
                ax.contourf(
                    z["a"],
                    z["b"],
                    z["region"],
                    levels=[-0.5, 0.5, 1.5],
                    cmap="coolwarm",
                    alpha=0.27,
                )
                ax.scatter(*z["points"].T, c=z["train_y"], cmap="coolwarm", s=7)
                ax.set(
                    xlabel="x1",
                    ylabel=name + " · x2",
                    title=f"{NAMES[m]} · F1 {r.macro_f1:.3f}",
                )
                if j == 0:
                    f, plot = plt.subplots()
                    plot.scatter(*z["points"].T, c=z["train_y"], cmap="coolwarm", s=12)
                    plot.set(title=f"{name} · seed {r.seed}", xlabel="x1", ylabel="x2")
                    save(f, name + "_scatter")
    save(fig, "boundaries")
