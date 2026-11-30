"""Neural network grid under the shared grouped folds."""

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
import mlp

GRID = {
    "hidden": [[16], [32], [64], [32, 16]],
    "dropout": [0.2, 0.5],
    "learning_rate": [0.001, 0.01],
    "weight_decay": [0.0001, 0.01],
}
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 32
WITHIN = 0.01


def run_folds(fold_data, params):
    f1s, accs, epochs = [], [], []
    oof = np.zeros((3, 3), dtype=int)
    for fold in fold_data:
        model = mlp.fit(
            fold["X_fit"], fold["y_fit"], params["hidden"], params["dropout"],
            params["learning_rate"], params["weight_decay"], folds.SEED,
            max_epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
            X_holdout=fold["X_holdout"], y_holdout=fold["y_holdout"], patience=PATIENCE,
        )
        scored = folds.score(fold["y_holdout"], mlp.predict(fold["X_holdout"], model["layers"]))
        f1s.append(scored["macro_f1"])
        accs.append(scored["accuracy"])
        epochs.append(model["best_epoch"])
        oof += scored["confusion"]
    return f1s, accs, epochs, oof


def main():
    train, validation = folds.load_train_val()
    fold_data = folds.fold_matrices(train)
    X_train, y_train, state = features.fit_transform(train, train)
    n_inputs = X_train.shape[1]

    rows = []
    for hidden, dropout, lr, wd in itertools.product(*GRID.values()):
        params = {"hidden": hidden, "dropout": dropout, "learning_rate": lr, "weight_decay": wd}
        f1s, accs, epochs, _oof = run_folds(fold_data, params)
        rows.append({
            "hidden": "-".join(str(h) for h in hidden),
            "dropout": dropout,
            "learning_rate": lr,
            "weight_decay": wd,
            "parameter_count": mlp.parameter_count(n_inputs, hidden),
            "mean_macro_f1": float(np.mean(f1s)),
            "std_macro_f1": float(np.std(f1s)),
            "mean_accuracy": float(np.mean(accs)),
            "median_best_epoch": float(np.median(epochs)),
            "_hidden": hidden,
            "_fold_macro_f1": f1s,
            "_fold_accuracy": accs,
            "_fold_best_epoch": epochs,
        })
        print(f"{rows[-1]['hidden']:>6} drop {dropout} lr {lr} wd {wd}: {rows[-1]['mean_macro_f1']:.3f}", flush=True)
    table = pd.DataFrame(rows)

    best_score = table["mean_macro_f1"].max()
    eligible = table[table["mean_macro_f1"] >= best_score - WITHIN]
    chosen = eligible.sort_values(
        ["parameter_count", "mean_macro_f1", "weight_decay"],
        ascending=[True, False, False],
        kind="mergesort",
    ).iloc[0]
    params = {
        "hidden": list(chosen["_hidden"]),
        "dropout": float(chosen["dropout"]),
        "learning_rate": float(chosen["learning_rate"]),
        "weight_decay": float(chosen["weight_decay"]),
    }
    f1s, accs, epochs, oof = run_folds(fold_data, params)
    assert np.allclose(f1s, chosen["_fold_macro_f1"]), "Chosen setting did not reproduce"
    refit_epochs = int(math.floor(float(np.median(epochs)) + 0.5))

    refit = mlp.fit(
        X_train, y_train, params["hidden"], params["dropout"], params["learning_rate"],
        params["weight_decay"], folds.SEED, batch_size=BATCH_SIZE, n_epochs=refit_epochs,
    )
    X_val = features.transform(validation, state)
    y_val = features.encode_labels(validation)
    val = folds.score(y_val, mlp.predict(X_val, refit["layers"]))

    folds.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.drop(columns=[c for c in table.columns if c.startswith("_")]).sort_values(
        ["mean_macro_f1", "parameter_count"], ascending=[False, True], kind="mergesort"
    ).to_csv(folds.RESULTS_DIR / "nn_grid.csv", index=False)

    folds.write_json({
        "type": "mlp",
        "classes": list(features.CLASS_NAMES),
        "feature_names": state["feature_names"],
        "layers": mlp.layers_to_json(refit["layers"]),
        "rule": "logits = forward pass through layers (ReLU on hidden, linear output, no dropout); predict argmax",
        "state": state,
    }, folds.ARTIFACTS_DIR / "nn_train_refit.json")

    best_row = table.loc[table["mean_macro_f1"].idxmax()]
    results = {
        "model": "nn",
        "best_params": params,
        "grid": GRID,
        "selection_rule": (
            f"among settings within {WITHIN} of the best mean macro-F1, the fewest parameters, "
            "then higher mean macro-F1, then larger weight decay"
        ),
        "top_scoring_setting": {
            "hidden": list(best_row["_hidden"]),
            "dropout": float(best_row["dropout"]),
            "learning_rate": float(best_row["learning_rate"]),
            "weight_decay": float(best_row["weight_decay"]),
            "parameter_count": int(best_row["parameter_count"]),
            "mean_macro_f1": float(best_row["mean_macro_f1"]),
        },
        "n_eligible_within_rule": int(len(eligible)),
        "why_these_ranges": (
            f"The input has about {n_inputs} columns for 522 training rows. One hidden layer of 16 "
            f"units already has {mlp.parameter_count(n_inputs, [16])} parameters, and 64 units has "
            f"{mlp.parameter_count(n_inputs, [64])}, far more than the row count, so widths stop at 64 "
            "and dropout, weight decay, and early stopping are all searched or applied. Two layers "
            "(32, 16) are included only as a comparison against one layer."
        ),
        "parameter_count": int(chosen["parameter_count"]),
        "cv": {
            "fold_macro_f1": [float(v) for v in f1s],
            "fold_accuracy": [float(v) for v in accs],
            "fold_best_epoch": [int(v) for v in epochs],
            "mean_macro_f1": float(np.mean(f1s)),
            "std_macro_f1": float(np.std(f1s)),
            "mean_accuracy": float(np.mean(accs)),
        },
        "val_confirmation": {
            "macro_f1": val["macro_f1"],
            "accuracy": val["accuracy"],
            "confusion_matrix": val["confusion"].tolist(),
            "used_for_selection": False,
        },
        "oof_confusion_matrix": {"labels": list(features.CLASS_NAMES), "matrix": oof.tolist()},
        "training_setup": {
            "implementation": "numpy, project_report/src/mlp.py",
            "architecture": "fully connected; ReLU on hidden layers; linear output; softmax inside the loss",
            "loss": "mean cross-entropy + (weight_decay / 2) * sum of squared weights (biases not penalized)",
            "optimizer": "Adam (beta1 0.9, beta2 0.999, eps 1e-8) with coupled L2 weight decay, not AdamW",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "dropout": "inverted dropout after each hidden ReLU during training; off at prediction",
            "early_stopping": f"held-out fold loss, patience {PATIENCE}, restore best weights",
            "initialization": "He-normal weights, zero biases, numpy default_rng(311); same generator shuffles and draws dropout masks",
            "refit": "features refit on all 174 training students; trained for the median of the five folds' best epochs, rounded half up; no early stopping; validation students scored once",
            "refit_epochs": refit_epochs,
            "n_features_refit": int(n_inputs),
        },
        "artifact": "project_report/artifacts/nn_train_refit.json",
    }
    folds.write_json(results, folds.RESULTS_DIR / "nn_results.json")
    print(
        f"NN chosen {params} ({int(chosen['parameter_count'])} params): CV macro-F1 "
        f"{results['cv']['mean_macro_f1']:.3f} (sd {results['cv']['std_macro_f1']:.3f}); "
        f"top setting {results['top_scoring_setting']['mean_macro_f1']:.3f}; "
        f"fold epochs {epochs}, refit {refit_epochs}; validation macro-F1 {val['macro_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
