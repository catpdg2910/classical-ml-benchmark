"""Raw splits, reproducible generators and pre-sampling audits."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split

REAL = ("breast_cancer", "adult", "mnist")
SYN = ("blobs", "moons", "circles")
SOURCES = {
    "adult": (
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    ),
    "mnist": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    ),
}


@dataclass
class Split:
    """Feature frames and integer targets in partition order."""

    name: str
    X: pd.DataFrame
    test: pd.DataFrame
    y: np.ndarray
    truth: np.ndarray
    meta: dict


def _fetch(name):
    url, digest = SOURCES[name]
    path = Path("data/cache") / url.split("/")[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path if path.exists() else path.with_suffix(".part")
    if tmp != path:
        urlretrieve(url, tmp)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid checksum {tmp}")
    if tmp != path:
        tmp.replace(path)
    return path


def adult_frame(file) -> pd.DataFrame:
    """Normalize UCI whitespace, missing markers and trailing target dots."""
    cols = "age workclass fnlwgt education education_num marital occupation relationship race sex gain loss hours country target".split()
    df = pd.read_csv(
        file, names=cols, skipinitialspace=True, comment="|", na_values="?"
    )
    df.target = (
        df.target.str.strip().str.rstrip(".").map({"<=50K": 0, ">50K": 1}).astype(int)
    )
    return df


def _generate(name, n, s, p):
    if name == "blobs":
        a = p["separation"] / 2
        return make_blobs(
            n, centers=[[-a, 0], [a, 0]], cluster_std=p["std"], random_state=s
        )
    if name == "moons":
        return make_moons(n, noise=p["moons_noise"], random_state=s)
    if name == "circles":
        return make_circles(
            n, noise=p["circles_noise"], factor=p["factor"], random_state=s
        )
    raise ValueError(name)


def load(name: str, seed: int, c: dict) -> Split:
    """Load official or generated partitions and validate both before sampling."""
    meta = {"seed": seed, "split": "official"}
    labels = ["0", "1"]
    if name == "breast_cancer":
        b = load_breast_cancer(as_frame=True)
        X, T, y, t = train_test_split(
            b.data,
            b.target.to_numpy(),
            test_size=c["test_fraction"],
            stratify=b.target,
            random_state=seed,
        )
        labels = b.target_names.tolist()
        meta.update(split="stratified", test_indices=T.index.tolist())
    elif name == "adult":
        with ZipFile(_fetch(name)) as z:
            X, T = [
                adult_frame(z.open("adult." + suffix)) for suffix in ["data", "test"]
            ]
        if (len(X), len(T)) != (32561, 16281):
            raise ValueError("Adult shape")
        y, t = X.pop("target").to_numpy(), T.pop("target").to_numpy()
        labels = ["<=50K", ">50K"]
    elif name == "mnist":
        with np.load(_fetch(name)) as z:
            X, T = [
                pd.DataFrame(z["x_" + part].reshape(n, 784)).add_prefix("p")
                for part, n in [("train", 60000), ("test", 10000)]
            ]
            y, t = z["y_train"].astype(int), z["y_test"].astype(int)
        labels = list(map(str, range(10)))
    else:
        p = c["synthetic"]
        s1, s2 = map(int, np.random.SeedSequence(seed).generate_state(2))
        X, y = _generate(name, p["train"], s1, p)
        T, t = _generate(name, p["test"], s2, p)
        X, T = (
            pd.DataFrame(X, columns=["x1", "x2"]),
            pd.DataFrame(T, columns=["x1", "x2"]),
        )
        meta.update(split="independent", generator=p, streams=[s1, s2])
    for key, F, v in [("train", X, y), ("test", T, t)]:
        if (
            v.shape != (len(F),)
            or set(v) != set(range(len(labels)))
            or not F.columns.equals(X.columns)
        ):
            raise ValueError("Invalid partition")
        if np.isinf(F.select_dtypes("number")).any().any():
            raise ValueError("Infinite feature")
        meta[key] = dict(
            n=len(F),
            counts=np.bincount(v).tolist(),
            missing=int(F.isna().sum().sum()),
            duplicates=int(F.duplicated().sum()),
        )
    meta.update(
        labels=labels,
        types=X.dtypes.astype(str).to_dict(),
        duplicates_all=int(pd.concat([X, T]).duplicated().sum()),
    )
    return Split(name, X, T, y, t, meta)
