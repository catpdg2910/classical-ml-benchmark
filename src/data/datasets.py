"""Nạp dữ liệu, giữ riêng tập test và kiểm tra từng partition."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


@dataclass
class Split:
    """Dữ liệu của một dataset trước khi lấy subset train."""

    name: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


def load_breast_cancer_data(seed=42, test_fraction=0.2):
    """Chia stratified theo seed, giữ chỉ số gốc của từng hàng."""
    data = load_breast_cancer(as_frame=True)
    partitions = train_test_split(
        data.data,
        data.target.to_numpy(),
        test_size=test_fraction,
        stratify=data.target,
        random_state=seed,
    )
    return Split("breast_cancer", *partitions)


def load_mnist_data():
    """Kiểm tra cache Keras, flatten ảnh và giữ split 60.000/10.000."""
    path = Path("data/cache/mnist.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    download = path if path.exists() else path.with_suffix(".part")
    if download != path:
        urlretrieve(MNIST_URL, download)
    if hashlib.sha256(download.read_bytes()).hexdigest() != MNIST_SHA256:
        raise ValueError(f"Sai checksum MNIST tại {download}")
    if download != path:
        download.replace(path)
    with np.load(path) as data:
        return Split(
            "mnist",
            pd.DataFrame(data["x_train"].reshape(60000, 784)),
            pd.DataFrame(data["x_test"].reshape(10000, 784)),
            data["y_train"].astype(int),
            data["y_test"].astype(int),
        )


def load_dataset(name, seed, test_fraction=0.2):
    """Nạp hai partition và ghi nhận phân phối nhãn, missing, trùng lặp."""
    if name == "breast_cancer":
        data = load_breast_cancer_data(seed, test_fraction)
        classes = 2
    elif name == "mnist":
        data = load_mnist_data()
        classes = 10
    else:
        raise ValueError(f"Dataset không hợp lệ: {name}")
    for part, X, y in [
        ("train", data.X_train, data.y_train),
        ("test", data.X_test, data.y_test),
    ]:
        if (
            len(X) != len(y)
            or set(y) != set(range(classes))
            or np.isinf(X.to_numpy()).any()
        ):
            raise ValueError(f"Dữ liệu lỗi: {name} {part}")
        print(
            name,
            seed,
            part,
            X.shape,
            "labels",
            np.bincount(y),
            "missing",
            X.isna().sum().sum(),
            "duplicates",
            X.duplicated().sum(),
        )
    return data
