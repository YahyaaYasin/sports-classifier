"""Grouped cross-validation folds and metrics shared by every model.

Only train_ids and val_ids are loaded. The test students stay locked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "responses.csv"
SPLIT_PATH = ROOT / "splits" / "split_ids.json"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "artifacts"
N_FOLDS = 5
SEED = 311
LABELS = list(range(len(features.CLASS_NAMES)))


def load_train_val():
    split = json.loads(SPLIT_PATH.read_text())
    train_ids = set(split["train_ids"])
    val_ids = set(split["val_ids"])
    frame = pd.read_csv(CSV_PATH, keep_default_na=False)
    train = frame[frame["id"].isin(train_ids)]
    validation = frame[frame["id"].isin(val_ids)]
    allowed = train_ids | val_ids
    used = set(train["id"]) | set(validation["id"])
    if not used <= allowed or set(split["test_ids"]) & used:
        raise RuntimeError("A test student reached the training or validation frame")
    train = train.sort_values(["id", "label"]).reset_index(drop=True)
    validation = validation.sort_values(["id", "label"]).reset_index(drop=True)
    return train, validation


def make_folds(train):
    ordered = train.sort_values(["id", "label"]).reset_index(drop=True)
    if not ordered.equals(train.reset_index(drop=True)):
        raise ValueError("Sort the training frame by id, then label, before making folds")
    splitter = GroupKFold(n_splits=N_FOLDS)
    return list(splitter.split(train, train["label"], groups=train["id"]))


def fold_matrices(train):
    """Fit preprocessing inside each fold and return the five fold datasets."""
    out = []
    for fold, (fit_index, holdout_index) in enumerate(make_folds(train)):
        fold_train = train.iloc[fit_index]
        fold_holdout = train.iloc[holdout_index]
        X_fit, y_fit, state = features.fit_transform(fold_train, fold_train)
        X_holdout = features.transform(fold_holdout, state)
        y_holdout = features.encode_labels(fold_holdout)
        if set(fold_train["id"]) & set(fold_holdout["id"]):
            raise RuntimeError(f"Fold {fold} shares a student between fit and holdout")
        out.append({
            "fold": fold,
            "X_fit": X_fit,
            "y_fit": y_fit,
            "X_holdout": X_holdout,
            "y_holdout": y_holdout,
            "n_features": X_fit.shape[1],
        })
    return out


def score(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).astype(int),
    }


def write_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value
