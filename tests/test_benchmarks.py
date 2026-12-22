import numpy as np
import pandas as pd

from mlbench.config import BENCH, config
from mlbench.report import report
from mlbench.runner import run


def test_smoke(tmp_path, monkeypatch):
    def offline(*args):
        raise AssertionError("network")

    monkeypatch.setattr("mlbench.datasets.urlretrieve", offline)
    c = config("smoke")
    c.update(
        output=str(tmp_path), models=["logistic_regression", "rbf_svm", "linear_svm"]
    )
    root = run(c)
    df = pd.read_csv(root / "raw_metrics.csv")
    assert set(df.benchmark) == set(BENCH) and df.status.eq("ok").all()
    assert {
        "job",
        "seed",
        "macro_f1",
        "roc_auc",
        "search_s",
        "inference_s",
        "best_params",
    } <= set(df)
    for _, g in df.groupby(["benchmark", "dataset", "condition"]):
        with np.load(root / "predictions" / (g.job.iloc[0] + ".npz")) as z:
            for key in g.job:
                with np.load(root / "predictions" / (key + ".npz")) as v:
                    for field in ["truth", "idx", "train_y"]:
                        np.testing.assert_equal(v[field], z[field])
                    assert np.isfinite(v["scores"]).all()
    monkeypatch.setattr("mlbench.runner.evaluate", offline)
    run(c, root)
    assert report(root)
    assert (root / "figures/boundaries.png").stat().st_size > 1000
    assert "sample_efficiency" in (root / "report.md").read_text()


def test_failure(tmp_path):
    c = config("smoke")
    c.update(
        output=str(tmp_path),
        models=["rbf_svm"],
        benchmarks=["dimensionality_reduction"],
    )
    c["components"]["breast_cancer"]["lda"] = [2]
    root = run(c)
    bad = pd.read_csv(root / "raw_metrics.csv").query("status=='failed'")
    assert len(bad) == 1 and "n_components" in bad.error.iloc[0]
