"""Đường dẫn và cách trình bày kết quả sau khi đánh giá."""

from pathlib import Path

BENCHMARKS = {
    "overall": "B1",
    "sample_efficiency": "B2",
    "dimensionality_reduction": "B3",
    "label_noise": "B4",
}


def raw_metrics_path(root: Path) -> Path:
    """Các lần chạy cũ lưu CSV trực tiếp trong thư mục kết quả."""
    old = root / "raw_metrics.csv"
    return old if old.is_file() else root / "tables" / "raw_metrics.csv"


def artifact_dir(root, kind, benchmark, dataset, *subfolders):
    """Thư mục tương đối của hình hoặc dự đoán trong mỗi lần chạy."""
    if (root / "raw_metrics.csv").is_file():
        return Path(kind)
    return Path(kind, BENCHMARKS[benchmark], dataset, *subfolders)


def prediction_file(root, benchmark, row):
    folder = artifact_dir(root, "predictions", benchmark, row["dataset"])
    suffix = ""
    if benchmark == "sample_efficiency":
        suffix = f"_n{row['train_size']}"
    elif benchmark == "dimensionality_reduction":
        suffix = (
            "_original"
            if row["method"] == "none"
            else f"_{row['method']}_{row['components']}"
        )
    elif benchmark == "label_noise":
        suffix = f"_noise_{row['noise']}"
    return folder / f"seed_{row['seed']}" / f"{row['model']}{suffix}.npz"


def prediction_path(root, row):
    """Đọc cả NPZ theo đường dẫn mới và NPZ theo mã job của lần chạy cũ."""
    if hasattr(row, "prediction_file"):
        return root / row.prediction_file
    return root / "predictions" / f"{row.job}.npz"


def ordered_results(df):
    """Xếp theo B1–B4 và điều kiện, giữ thứ tự seed trong từng model."""
    order = ["_benchmark", "dataset", "train_size", "_method", "components", "noise"]
    if "rank" in df:
        order.append("rank")
    return (
        df.assign(
            _benchmark=df.benchmark.map(BENCHMARKS),
            _method=df.method.map({"none": 0, "pca": 1, "lda": 2}),
        )
        .sort_values(order + ["model"], kind="stable")
        .drop(columns=["_benchmark", "_method"])
    )


def condition_label(row):
    if row.benchmark == "dimensionality_reduction":
        if row.method == "none":
            return "Original"
        return f"{row.method.upper()}-{row.components}"
    if row.benchmark == "label_noise":
        return f"Nhiễu {100 * row.noise:g}%"
    return f"n = {row.train_size}"


def write_summary(root, summary, raw):
    """Bảng đọc nhanh trong IDE. CSV giữ nguyên độ chính xác của số liệu."""
    tables = raw_metrics_path(root).parent.relative_to(root)
    lines = [
        "# Kết quả thực nghiệm",
        "",
        f"[Bảng tổng hợp]({tables}/summary_metrics.csv) · "
        f"[Tham số tốt nhất]({tables}/best_parameters.csv) · "
        f"[Từng lần chạy]({tables}/raw_metrics.csv) · [Cấu hình](config_snapshot.yaml)",
        "",
        "Xếp hạng theo Macro-F1 trong từng điều kiện. Điểm hiển thị trung bình "
        "± SD mẫu qua các seed. Với một seed chỉ hiển thị điểm đo được. "
        "Thời gian là trung bình mỗi lần refit hoặc dự đoán toàn tập test.",
    ]
    groups = summary.groupby(["benchmark", "dataset"], sort=False)
    for (benchmark, dataset), group in groups:
        code = BENCHMARKS[benchmark]
        figures = artifact_dir(root, "figures", benchmark, dataset)
        predictions = artifact_dir(root, "predictions", benchmark, dataset)
        metrics = ["macro_f1", "accuracy", "roc_auc"]
        headings = ["Macro-F1", "Accuracy", "ROC-AUC"]
        if code == "B4":
            metrics.append("delta_f1")
            headings.append("ΔF1")
        lines.extend(
            [
                "",
                f"## {code} · {dataset}",
                "",
                f"[Biểu đồ]({figures.as_posix()}/) · [Dự đoán]({predictions.as_posix()}/)",
                "",
                f"| Điều kiện | Hạng | Mô hình | {' | '.join(headings)} | "
                "Refit (ms) | Predict (ms) |",
                "|---|---:|---|" + "---:|" * (len(metrics) + 2),
            ]
        )
        for row in group.itertuples():
            scores = []
            for metric in metrics:
                score = f"{getattr(row, metric + '_mean'):.4f}"
                if getattr(row, metric + "_count") > 1:
                    score += f" ± {getattr(row, metric + '_std'):.4f}"
                scores.append(score)
            lines.append(
                f"| {condition_label(row)} | {row.rank:g} | {row.model} | "
                f"{' | '.join(scores)} | "
                f"{row.training_s_mean * 1000:.3f} | {row.inference_s_mean * 1000:.3f} |"
            )
        lines.extend(
            [
                "",
                "<details><summary>Tham số tốt nhất theo seed</summary>",
                "",
                "| Điều kiện | Mô hình | Seed | Macro-F1 CV | Tham số |",
                "|---|---|---:|---:|---|",
            ]
        )
        runs = raw[(raw.benchmark == benchmark) & (raw.dataset == dataset)]
        for row in runs.itertuples():
            params = ", ".join(
                f"{key.removeprefix('clf__')}={value}"
                for key, value in sorted(row.best_params.items())
            )
            lines.append(
                f"| {condition_label(row)} | {row.model} | {row.seed} | "
                f"{row.cv_score:.4f} | {params or '—'} |"
            )
        lines.extend(["", "</details>"])
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
