"""Score the locked test students once with the final pred.py and model.json.

Refuses to run if test_results.json already exists, so the test number is
produced exactly once. Nothing is fit or chosen here.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import folds
from pick_winner import MODEL_PATH, PREDICTION_DIR

OUT_PATH = folds.RESULTS_DIR / "test_results.json"
N_BOOTSTRAP = 2000


def load_pred():
    spec = importlib.util.spec_from_file_location("pred", PREDICTION_DIR / "pred.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bootstrap_macro_f1(frame, y_true, y_pred):
    """Resample whole students, since each contributes three dependent rows."""
    rng = np.random.default_rng(folds.SEED)
    ids = frame["id"].to_numpy()
    students = np.unique(ids)
    rows_of = {student: np.flatnonzero(ids == student) for student in students}
    values = []
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(students, size=len(students), replace=True)
        index = np.concatenate([rows_of[student] for student in sample])
        values.append(folds.score(y_true[index], y_pred[index])["macro_f1"])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main():
    if OUT_PATH.exists():
        raise SystemExit(f"{OUT_PATH} already exists; the test students are scored only once")

    split = json.loads(folds.SPLIT_PATH.read_text())
    frame = pd.read_csv(folds.CSV_PATH, keep_default_na=False)
    test = frame[frame["id"].isin(set(split["test_ids"]))]
    test = test.sort_values(["id", "label"]).reset_index(drop=True)
    seen = set(split["train_ids"]) | set(split["val_ids"])
    if len(test) != 3 * len(split["test_ids"]) or set(test["id"]) & seen:
        raise RuntimeError("Test frame does not match the frozen split")

    model_bytes = MODEL_PATH.read_bytes()
    artifact = json.loads(model_bytes)
    pred = load_pred()
    with tempfile.TemporaryDirectory(dir=folds.ROOT / "data") as tmp:
        csv_path = Path(tmp) / "test_without_label.csv"
        test.drop(columns=["label"]).to_csv(csv_path, index=False)
        labels = pred.predict_all(str(csv_path))

    class_index = {name: i for i, name in enumerate(features.CLASS_NAMES)}
    y_true = features.encode_labels(test)
    y_pred = np.array([class_index[label] for label in labels])
    scored = folds.score(y_true, y_pred)
    confusion = scored["confusion"]
    recall = confusion.diagonal() / confusion.sum(axis=1)
    precision = confusion.diagonal() / np.maximum(confusion.sum(axis=0), 1)
    low, high = bootstrap_macro_f1(test, y_true, y_pred)

    folds.write_json({
        "model_type": artifact["type"],
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "predicted_with": "project_prediction_script/pred.py predict_all on a CSV of the test rows without the label column",
        "students": int(test["id"].nunique()),
        "rows": int(len(test)),
        "macro_f1": scored["macro_f1"],
        "accuracy": scored["accuracy"],
        "macro_f1_95ci_student_bootstrap": [low, high],
        "bootstrap_resamples": N_BOOTSTRAP,
        "confusion_matrix": {"labels": list(features.CLASS_NAMES), "rows_true_cols_pred": confusion.tolist()},
        "recall": dict(zip(features.CLASS_NAMES, recall.tolist())),
        "precision": dict(zip(features.CLASS_NAMES, precision.tolist())),
    }, OUT_PATH)

    print(f"Test, {test['id'].nunique()} students: macro-F1 {scored['macro_f1']:.3f} "
          f"(95% student bootstrap {low:.3f} to {high:.3f}), accuracy {scored['accuracy']:.3f}")
    print(confusion)


if __name__ == "__main__":
    main()
