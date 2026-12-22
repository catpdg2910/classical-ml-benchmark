from io import StringIO

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from mlbench.config import config
from mlbench.datasets import adult_frame, load
from mlbench.evaluation import metrics
from mlbench.models import REGISTRY, build
from mlbench.preprocessing import corrupt, subset, transform
from mlbench.statistics import METRICS, holm, paired, summarize


@pytest.fixture
def settings():
    return config("smoke")


@pytest.mark.parametrize("name", ["breast_cancer", "blobs", "circles", "moons"])
def test_split(settings, name):
    d = load(name, 42, settings)
    assert len(d.X) == len(d.y) and len(d.test) == len(d.truth)
    assert set(d.y) == set(d.truth) == {0, 1}
    assert d.X.select_dtypes("number").shape == d.X.shape
    if name == "breast_cancer":
        assert not set(d.X.index) & set(d.test.index)
    else:
        assert not np.array_equal(d.X.values, d.test.values[: len(d.X)])
    np.testing.assert_equal(d.X.values, load(name, 42, settings).X.values)


def test_adult():
    d = adult_frame(
        StringIO(
            "| header\n1, ?, 5, B, 2, A, C, D, E, F, 0, 0, 8, U, >50K.\n2, X, 4, B, 2, A, C, D, E, F, 0, 0, 8, U, <=50K"
        )
    )
    assert d.target.tolist() == [1, 0] and d.workclass.isna().sum() == 1
    t = transform("none", 0, 42).fit(d)
    assert np.isfinite(t.transform(d.assign(workclass="unknown"))).all()


def test_mnist_fixture(tmp_path, monkeypatch, settings):
    path = tmp_path / "tiny.npz"
    np.savez(
        path,
        x_train=np.zeros((10, 28, 28)),
        y_train=np.arange(10),
        x_test=np.ones((10, 28, 28)),
        y_test=np.arange(10),
    )
    monkeypatch.setattr("mlbench.datasets._fetch", lambda name: path)
    with pytest.raises(ValueError):
        load("mnist", 42, settings)


def test_nested(settings):
    d = load("breast_cancer", 42, settings)
    a = subset(d.y, 50, 42)
    b = subset(d.y, 455, 42)
    assert len(set(b)) == 455 and np.array_equal(a, b[:50])
    assert abs(d.y[a].mean() - d.y.mean()) < 0.02
    assert not set(d.X.iloc[a].index) & set(d.test.index)
    with pytest.raises(ValueError):
        subset(d.y, 500, 42)


def test_flips(settings):
    d = load("blobs", 42, settings)
    X = d.X.copy()
    truth = d.truth.copy()
    y = d.y.copy()
    assert np.array_equal(corrupt(y, 0, 42), y)
    a, b = [corrupt(d.y, r, 42) for r in [0.1, 0.3]]
    assert (b != y).sum() == 24 and np.all(b[a != y] == a[a != y])
    assert np.array_equal(b, corrupt(y, 0.3, 42))
    assert X.equals(d.X) and np.array_equal(truth, d.truth) and np.array_equal(y, d.y)


@pytest.mark.parametrize("m", REGISTRY)
def test_registry(settings, m):
    d = load("moons", 42, settings)
    p, g = build(m, 42, settings["spaces"])
    for params in ParameterGrid(g):
        p.set_params(**params)["clf"]._validate_params()
    p.fit(d.X, d.y)
    assert p.predict(d.test).shape == d.truth.shape
    scores = (
        p.predict_proba(d.test)
        if hasattr(p, "predict_proba")
        else p.decision_function(d.test)
    )
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("method,k", [("lda", 1), ("pca", 2)])
def test_projection(settings, method, k):
    d = load("breast_cancer", 42, settings)
    p = transform(method, k, 42)
    assert p.fit_transform(d.X, d.y).shape == (455, k)
    assert p.transform(d.test + 100).shape == (114, k)
    np.testing.assert_allclose(p[0].named_transformers_["num"][-1].mean_, d.X.mean())
    with pytest.raises(ValueError):
        transform("lda", 2, 42).fit_transform(d.X, d.y)


def test_metrics():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    r = metrics(y, np.zeros(4), np.c_[1 - s, s], np.arange(2))
    assert (
        r["macro_f1"] == pytest.approx(1 / 3)
        and r["accuracy"] == 0.5
        and r["roc_auc"] == 1
    )
    y = np.arange(3)
    assert metrics(y, y, np.eye(3)[:, ::-1] * 5, y[::-1])["roc_auc"] == 1
    r = metrics(y, y, np.eye(3), np.arange(4))
    assert np.isnan(r["roc_auc"]) and r["auc_error"]


def test_statistics():
    np.testing.assert_allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    y = np.arange(10) % 2
    r = paired(y, y, 1 - y, 42, 100)
    assert r["p"] == pytest.approx(2 / 1024) and r["low"] == r["high"] == 1
    df = pd.DataFrame(
        [
            dict(
                benchmark="label_noise",
                condition="clean",
                model="a",
                dataset="b",
                seed=i,
                train_size=5,
                method="none",
                components=0,
                noise=0,
                **dict.fromkeys(METRICS, i),
            )
            for i in range(2)
        ]
    )
    s = summarize(df).iloc[0]
    assert s.macro_f1_mean == 0.5 and s.macro_f1_std == pytest.approx(0.5**0.5)
    assert pd.isna(df.retention.iloc[0])
