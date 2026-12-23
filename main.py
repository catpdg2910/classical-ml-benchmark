"""Chạy từ thư mục gốc bằng python main.py."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from src.experiments.benchmarks import (
    run_dimensionality_reduction_benchmark,
    run_label_noise_benchmark,
    run_overall_benchmark,
    run_sample_efficiency_benchmark,
)
from src.data.datasets import load_dataset
from src.analysis.evaluation import comparisons, summarize
from src.analysis.outputs import (
    ordered_results,
    prediction_file,
    raw_metrics_path,
    write_summary,
)
from src.models.models import PARAMETERS
from src.analysis.visualization import plot_results


def read_config():
    """Kiểm tra các lựa chọn trước khi bắt đầu huấn luyện."""
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    for key in ["seeds", "datasets", "models", "noise_levels"]:
        values = config[key]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{key} rỗng hoặc có phần tử lặp")
    if set(config["models"]) - PARAMETERS.keys():
        raise ValueError("Tên model không hợp lệ")
    if set(config["datasets"]) - {"breast_cancer", "mnist"}:
        raise ValueError("Tên dataset không hợp lệ")
    if config["folds"] < 2 or config["budget"] < 1 or config["mnist_cap"] < 1:
        raise ValueError("Kiểm tra folds, budget và mnist_cap")
    if 0 not in config["noise_levels"] or not all(
        0 <= level <= 1 for level in config["noise_levels"]
    ):
        raise ValueError("B4 cần mốc sạch 0 và tỉ lệ nhiễu trong [0,1]")
    return config


def save_results(root, benchmark, results, rows):
    """Lưu dự đoán theo điều kiện và thêm từng dòng vào bảng chung."""
    for row, arrays in results:
        condition = (
            f"{row['train_size']}-{row['method']}-{row['components']}-{row['noise']}"
        )
        job = f"{benchmark}_{row['dataset']}_{row['seed']}_{row['model']}_{condition}"
        relative = prediction_file(root, benchmark, row)
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError(f"Điều kiện lặp: {job}")
        np.savez_compressed(path, **arrays)
        rows.append(
            dict(
                row,
                benchmark=benchmark,
                condition=condition,
                job=job,
                prediction_file=relative.as_posix(),
            )
        )


def run(config, selected, root):
    """Duyệt dataset và seed một lần, rồi chạy các benchmark phù hợp."""
    rows = []
    for name in config["datasets"]:
        if selected == "B3" and name != "mnist":
            continue
        if selected == "B4" and name != "breast_cancer":
            continue
        for seed in config["seeds"]:
            data = load_dataset(name, seed, config["test_fraction"])
            size = len(data.y_train)
            if name == "mnist":
                size = min(size, config["mnist_cap"])

            # Kết quả B1 chỉ dùng chung trong cùng dataset, seed và cỡ train.
            overall = {}
            if selected in (None, "B1"):
                overall = run_overall_benchmark(data, seed, config, size)
                save_results(root, "overall", overall.values(), rows)
            if selected in (None, "B2"):
                results = run_sample_efficiency_benchmark(
                    data, seed, config, size, overall
                )
                save_results(root, "sample_efficiency", results, rows)
            if selected in (None, "B3") and name == "mnist":
                results = run_dimensionality_reduction_benchmark(
                    data, seed, config, size, overall
                )
                save_results(root, "dimensionality_reduction", results, rows)
            if selected in (None, "B4") and name == "breast_cancer":
                results = run_label_noise_benchmark(data, seed, config, size, overall)
                save_results(root, "label_noise", results, rows)

    if not rows:
        raise ValueError("Không có dataset và model phù hợp với benchmark")
    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    tables = root / "tables"
    tables.mkdir()
    raw = ordered_results(raw)
    summary = ordered_results(summary)
    raw.to_csv(tables / "raw_metrics.csv", index=False)
    context = [
        "benchmark", "dataset", "model", "train_size", "method", "components", "noise"
    ]
    raw[context + ["seed", "cv_score", "best_params", "job"]].to_csv(
        tables / "best_parameters.csv", index=False
    )
    first = context + ["rank", "macro_f1_mean", "macro_f1_std"]
    summary = summary[first + [c for c in summary if c not in first]]
    summary.to_csv(tables / "summary_metrics.csv", index=False)
    if "overall" in raw.benchmark.values:
        comparisons(root, raw, 1000).to_csv(tables / "statistical_tests.csv", index=False)
    high_noise = summary[(summary.benchmark == "label_noise") & (summary.noise == 0.3)]
    if not high_noise.empty:
        high_noise.to_csv(tables / "high_noise.csv", index=False)
    shutil.copyfile("configs/config.yaml", root / "config_snapshot.yaml")
    plot_results(root)
    write_summary(root, summary, raw)
    print(f"Hoàn thành {len(rows)} dòng kết quả")


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--benchmark", choices=["B1", "B2", "B3", "B4"])
    options.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    config = read_config()
    output = Path(config["output"])
    latest = output / "latest"
    if args.plot_only:
        source = latest if latest.exists() else output / "standard-v2"
        if not raw_metrics_path(source).is_file():
            raise FileNotFoundError("Chưa có kết quả. Chạy python main.py trước.")
        plot_results(source)
        print(source / "figures")
        return

    # Chỉ thay latest sau khi chạy và vẽ thành công.
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        work = Path(temp) / "new"
        work.mkdir()
        run(config, args.benchmark, work)
        backup = Path(temp) / "previous"
        if latest.exists():
            if not raw_metrics_path(latest).is_file():
                raise ValueError(f"Thư mục không phải kết quả benchmark: {latest}")
            latest.rename(backup)
        try:
            work.rename(latest)
        except OSError:
            if backup.exists():
                backup.rename(latest)
            raise
    print(f"Xem tổng quan tại {latest / 'summary.md'}")


if __name__ == "__main__":
    main()
