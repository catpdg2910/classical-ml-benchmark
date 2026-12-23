"""Bốn thí nghiệm cho một dataset và một seed đã được main.py chọn."""

from src.analysis.evaluation import evaluate


def run_overall_benchmark(data, seed, config, size):
    """B1 dùng toàn bộ classifier và Dummy trên cùng tập train."""
    results = {}
    for model in config["models"]:
        results[model] = evaluate(data, seed, config, model, size)
    return results


def run_sample_efficiency_benchmark(data, seed, config, size, overall):
    """B2 dùng chung thứ tự lấy mẫu, tuning lại cho mỗi cỡ train."""
    for count in config["training_sizes"][data.name]:
        if count == "full":
            count = size
        if count > size:
            raise ValueError(f"Cỡ mẫu B2 {count} vượt giới hạn {size}")
        for model in ["gaussian_nb", "logistic_regression"]:
            if model not in config["models"]:
                continue
            if count == size and model in overall:
                yield overall[model]
            else:
                yield evaluate(data, seed, config, model, count)


def run_dimensionality_reduction_benchmark(data, seed, config, size, overall):
    """B3 so sánh Original, PCA và LDA trên cùng subset MNIST."""
    for model in ["logistic_regression", "linear_svm"]:
        if model not in config["models"]:
            continue
        if model in overall:
            yield overall[model]
        else:
            yield evaluate(data, seed, config, model, size)
        for method in ["pca", "lda"]:
            yield evaluate(
                data, seed, config, model, size, method, config["components"][method]
            )


def run_label_noise_benchmark(data, seed, config, size, overall):
    """B4 lật cùng vị trí nhãn train cho cả bốn mô hình ở mỗi mức."""
    for rate in config["noise_levels"]:
        for model in ["linear_svm", "decision_tree", "random_forest", "adaboost"]:
            if model not in config["models"]:
                continue
            if rate == 0 and model in overall:
                yield overall[model]
            else:
                yield evaluate(data, seed, config, model, size, noise=rate)
