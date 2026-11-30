"""Softmax regression grid under the shared grouped folds."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import folds
import softmax

GRID = {"lr0": [0.05, 0.1, 0.5], "l2": [0.01, 0.1, 1.0, 10.0]}
BOUNDARY_L2 = [0.0, 0.001, 0.003]
BOUNDARY_LR0 = [1.0, 2.0]
MAX_EPOCHS = 200
PATIENCE = 10
BATCH_SIZE = 32


def evaluate(fold_data, lr0_values=GRID["lr0"], l2_values=GRID["l2"]):
    rows = []
    for lr0, l2 in itertools.product(lr0_values, l2_values):
        f1s, accs, epochs = [], [], []
        for fold in fold_data:
            model = softmax.fit(
                fold["X_fit"], fold["y_fit"], lr0, l2, folds.SEED,
                max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
                X_holdout=fold["X_holdout"], y_holdout=fold["y_holdout"], patience=PATIENCE,
            )
            pred = softmax.predict(fold["X_holdout"], model["coef"], model["intercept"])
            scored = folds.score(fold["y_holdout"], pred)
            f1s.append(scored["macro_f1"])
            accs.append(scored["accuracy"])
            epochs.append(model["best_epoch"])
        rows.append({
            "lr0": lr0,
            "l2": l2,
            "mean_macro_f1": float(np.mean(f1s)),
            "std_macro_f1": float(np.std(f1s)),
            "mean_accuracy": float(np.mean(accs)),
            "median_best_epoch": float(np.median(epochs)),
            "fold_macro_f1": f1s,
            "fold_accuracy": accs,
            "fold_best_epoch": epochs,
        })
    return pd.DataFrame(rows)


def ranked(table):
    return table.sort_values(
        ["mean_macro_f1", "l2", "lr0"], ascending=[False, False, True], kind="mergesort"
    )


def main():
    train, validation = folds.load_train_val()
    fold_data = folds.fold_matrices(train)
    table = evaluate(fold_data)
    best = ranked(table).iloc[0]
    lr0, l2 = float(best["lr0"]), float(best["l2"])
    fold_epochs = [int(v) for v in best["fold_best_epoch"]]
    refit_epochs = int(math.floor(float(np.median(fold_epochs)) + 0.5))

    boundary = None
    if l2 == min(GRID["l2"]):
        check = evaluate(fold_data, [lr0], BOUNDARY_L2)
        boundary = {
            "reason": "chosen l2 is the smallest grid value; smaller penalties scored at the chosen lr0 for the report, not used to select",
            "used_for_selection": False,
            "rows": [
                {
                    "lr0": float(row.lr0),
                    "l2": float(row.l2),
                    "mean_macro_f1": float(row.mean_macro_f1),
                    "std_macro_f1": float(row.std_macro_f1),
                    "fold_best_epoch": [int(v) for v in row.fold_best_epoch],
                }
                for row in check.itertuples(index=False)
            ],
        }

    lr0_boundary = None
    if lr0 == max(GRID["lr0"]):
        check = evaluate(fold_data, BOUNDARY_LR0, [l2])
        lr0_boundary = {
            "reason": (
                "chosen lr0 is the largest grid value; larger rates were scored at the chosen "
                "L2 for the report, not used to select"
            ),
            "used_for_selection": False,
            "why_not_selected": (
                "Above 0.5 the per-fold stopping epoch becomes erratic, so cross-validation "
                "flatters these rates: each fold restores its own best weights, but the refit "
                "trains a fixed epoch count with no early stopping and cannot reproduce them. "
                "Compare the spread of fold_best_epoch against the chosen setting."
            ),
            "rows": [
                {
                    "lr0": float(row.lr0),
                    "l2": float(row.l2),
                    "mean_macro_f1": float(row.mean_macro_f1),
                    "std_macro_f1": float(row.std_macro_f1),
                    "fold_best_epoch": [int(v) for v in row.fold_best_epoch],
                    "epoch_spread": int(max(row.fold_best_epoch) - min(row.fold_best_epoch)),
                }
                for row in check.itertuples(index=False)
            ],
        }

    oof = np.zeros((3, 3), dtype=int)
    for fold in fold_data:
        model = softmax.fit(
            fold["X_fit"], fold["y_fit"], lr0, l2, folds.SEED,
            max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
            X_holdout=fold["X_holdout"], y_holdout=fold["y_holdout"], patience=PATIENCE,
        )
        pred = softmax.predict(fold["X_holdout"], model["coef"], model["intercept"])
        oof += folds.score(fold["y_holdout"], pred)["confusion"]

    X_train, y_train, state = features.fit_transform(train, train)
    refit = softmax.fit(
        X_train, y_train, lr0, l2, folds.SEED,
        batch_size=BATCH_SIZE, n_epochs=refit_epochs,
    )
    X_val = features.transform(validation, state)
    y_val = features.encode_labels(validation)
    val = folds.score(y_val, softmax.predict(X_val, refit["coef"], refit["intercept"]))

    folds.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ranked(table).drop(columns=["fold_macro_f1", "fold_accuracy", "fold_best_epoch"]).to_csv(
        folds.RESULTS_DIR / "softmax_grid.csv", index=False
    )

    artifact = {
        "type": "softmax",
        "classes": list(features.CLASS_NAMES),
        "feature_names": state["feature_names"],
        "coef": refit["coef"].tolist(),
        "intercept": refit["intercept"].tolist(),
        "rule": "predict argmax(X @ coef.T + intercept)",
        "state": state,
    }
    folds.write_json(artifact, folds.ARTIFACTS_DIR / "softmax_train_refit.json")

    n_features = X_train.shape[1]
    results = {
        "model": "softmax",
        "best_params": {"lr0": lr0, "l2": l2},
        "grid": GRID,
        "tie_break": "higher mean macro-F1, then larger l2, then smaller lr0",
        "l2_boundary_check": boundary,
        "lr0_boundary_check": lr0_boundary,
        "why_these_ranges": (
            f"The matrix has about {n_features} columns for 522 training rows, so the feature count "
            "is on the order of the row count. L2 spans 0.01 to 10 so that strong penalties are "
            "available for that regime. The learning rates span an order of magnitude; with "
            "standardized numeric columns and L2-normalized TF-IDF blocks, 0.05 to 0.5 covers slow "
            "to aggressive SGD steps, and early stopping guards the aggressive end."
        ),
        "parameter_count": int(3 * n_features + 3),
        "cv": {
            "fold_macro_f1": [float(v) for v in best["fold_macro_f1"]],
            "fold_accuracy": [float(v) for v in best["fold_accuracy"]],
            "fold_best_epoch": fold_epochs,
            "mean_macro_f1": float(best["mean_macro_f1"]),
            "std_macro_f1": float(best["std_macro_f1"]),
            "mean_accuracy": float(best["mean_accuracy"]),
        },
        "val_confirmation": {
            "macro_f1": val["macro_f1"],
            "accuracy": val["accuracy"],
            "confusion_matrix": val["confusion"].tolist(),
            "used_for_selection": False,
        },
        "oof_confusion_matrix": {
            "labels": list(features.CLASS_NAMES),
            "matrix": oof.tolist(),
        },
        "training_setup": {
            "implementation": "numpy, project_report/src/softmax.py",
            "loss": "mean cross-entropy + (l2 / 2) * ||W||^2 on weights, not the bias",
            "optimizer": "mini-batch SGD",
            "batch_size": BATCH_SIZE,
            "learning_rate_schedule": "lr_epoch = lr0 / (1 + 0.01 * (epoch - 1)), epochs counted from 1",
            "max_epochs": MAX_EPOCHS,
            "early_stopping": f"held-out fold loss, patience {PATIENCE}, restore best weights",
            "initialization": "weights normal(0, 0.01), bias 0, numpy default_rng(311)",
            "shuffle": "rows permuted every epoch with the same generator",
            "refit": "features refit on all 174 training students; trained for the median of the five folds' best epochs, rounded half up; no early stopping; validation students scored once",
            "refit_epochs": refit_epochs,
            "n_features_refit": int(n_features),
        },
        "artifact": "project_report/artifacts/softmax_train_refit.json",
    }
    folds.write_json(results, folds.RESULTS_DIR / "softmax_results.json")
    print(
        f"Softmax best lr0={lr0}, l2={l2}: CV macro-F1 {results['cv']['mean_macro_f1']:.3f} "
        f"(sd {results['cv']['std_macro_f1']:.3f}), accuracy {results['cv']['mean_accuracy']:.3f}; "
        f"fold epochs {fold_epochs}, refit {refit_epochs}; "
        f"validation macro-F1 {val['macro_f1']:.3f}, accuracy {val['accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
