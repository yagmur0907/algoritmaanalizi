
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SPLIT_SEED = 42
TEST_SIZE = 0.2
ADULT_OPENML_ID = 1590  # Adult Census Income


@dataclass
class Prepared:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    info: dict


def _load_adult():
    from sklearn.datasets import fetch_openml

    ds = fetch_openml(data_id=ADULT_OPENML_ID, as_frame=True)
    X = ds.data.copy()
    y = (ds.target.astype(str).str.strip() == ">50K").astype(int).to_numpy()
    info = {
        "name": "Adult Census Income (OpenML id 1590)",
        "source": "https://www.openml.org/d/1590",
        "target": "class (>50K = 1, <=50K = 0)",
    }
    return X, y, info


def _load_synthetic(n: int = 20000, seed: int = 0):
    """Sadece kodu internetsiz test etmek için. Raporda KULLANILMAZ."""
    from sklearn.datasets import make_classification

    Xn, y = make_classification(
        n_samples=n, n_features=10, n_informative=6, n_redundant=2,
        flip_y=0.05, class_sep=1.0, random_state=seed,
    )
    df = pd.DataFrame(Xn[:, :6], columns=[f"num{i}" for i in range(6)])
    rng = np.random.default_rng(seed)
    for j in range(4):
        col = pd.qcut(
            Xn[:, 6 + j], q=[0, 0.25, 0.5, 0.75, 1.0],
            labels=[f"c{j}_{k}" for k in range(4)],
        ).astype(object)
        col[rng.random(n) < 0.03] = np.nan
        df[f"cat{j}"] = col
    info = {"name": "SYNTHETIC (sadece test)", "source": "make_classification",
            "target": "y"}
    return df, y, info


def load_and_prepare(name: str = "adult", test_size: float = TEST_SIZE,
                     split_seed: int = SPLIT_SEED) -> Prepared:
    X, y, info = _load_adult() if name == "adult" else _load_synthetic()

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in cat_cols:  # OpenML'de eksik değerler NaN; kategorik dtype -> object
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=split_seed
    )

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cat_cols),
    ])
    Xtr = np.ascontiguousarray(pre.fit_transform(X_tr), dtype=np.float64)  # sadece train'e fit
    Xte = np.ascontiguousarray(pre.transform(X_te), dtype=np.float64)

    info.update({
        "n_samples": int(len(X)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_features_raw": int(X.shape[1]),
        "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols),
        "n_features_encoded": int(Xtr.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "positive_class_rate": float(np.mean(y)),
        "split": f"stratified {int((1 - test_size) * 100)}/{int(test_size * 100)}, seed={split_seed}",
    })
    return Prepared(Xtr, np.asarray(y_tr), Xte, np.asarray(y_te), info)


def get_subset(prep: Prepared, frac: float, seed: int):
    """Eğitim setinden stratified alt örnek. frac>=1 ise tüm eğitim seti."""
    if frac >= 1.0:
        return prep.X_train, prep.y_train
    idx, _ = train_test_split(
        np.arange(len(prep.y_train)), train_size=frac,
        stratify=prep.y_train, random_state=seed,
    )
    return prep.X_train[idx], prep.y_train[idx]