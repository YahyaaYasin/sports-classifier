"""Run the neural network through the same grouped 5-fold CV as the other models.

The network was originally tuned on the 58 validation students, which were then
also used to compare it against the tree and softmax. That makes its comparison
number optimistic: the same rows chose the stopping epoch and the winning
configuration out of 55. This script removes that advantage by selecting the
network exactly the way softmax is selected.

  1. five GroupKFold folds over the 174 training students, identical to folds.py
  2. the network's own encoder is fitted inside each fold, on fold-train rows only
  3. early stopping on the held-out fold, as softmax does
  4. selection by mean macro-F1 across the five folds
  5. refit on all 174 training students for the median best epoch
  6. the 58 validation students scored ONCE, as a confirmation

The test students are never loaded.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "network"))

import folds  # noqa: E402
from pred import CLASSES, FeatureEncoder  # noqa: E402
from train import CONFIGS, TIE_TOLERANCE, count_parameters, fit_network, scores  # noqa: E402

LABEL_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
OUT_PATH = ROOT / "results" / "nn_cv_results.json"


def encode(frame):
    return frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=int)


def build_folds(train):
    """Fit the network's encoder inside each fold, on that fold's training rows."""
    out = []
    for index, (fit_rows, holdout_rows) in enumerate(folds.make_folds(train)):
        fold_train = train.iloc[fit_rows]
        fold_holdout = train.iloc[holdout_rows]
        if set(fold_train["id"]) & set(fold_holdout["id"]):
            raise RuntimeError(f"Fold {index} shares a student between fit and holdout")
        encoder = FeatureEncoder().fit(fold_train)
        out.append({
            "x_fit": encoder.transform(fold_train),
            "y_fit": encode(fold_train),
            "x_holdout": encoder.transform(fold_holdout),
            "y_holdout": encode(fold_holdout),
        })
        print(f"  fold {index}: {len(fold_train)} fit / {len(fold_holdout)} holdout, "
              f"{out[-1]['x_fit'].shape[1]} features", flush=True)
    return out


def evaluate(config, fold_data):
    macro_f1, accuracy, epochs = [], [], []
    for fold in fold_data:
        weights, best_epoch, _ = fit_network(
            fold["x_fit"], fold["y_fit"], fold["x_holdout"], fold["y_holdout"], **config
        )
        from train import forward
        predicted = np.argmax(forward(fold["x_holdout"], weights), axis=1)
        scored = scores(fold["y_holdout"], predicted)
        macro_f1.append(scored["macro_f1"])
        accuracy.append(scored["accuracy"])
        epochs.append(best_epoch)
    return {
        "config": config,
        "fold_macro_f1": macro_f1,
        "fold_accuracy": accuracy,
        "fold_best_epoch": epochs,
        "mean_macro_f1": float(np.mean(macro_f1)),
        "std_macro_f1": float(np.std(macro_f1)),
        "mean_accuracy": float(np.mean(accuracy)),
    }


def main():
    train, validation = folds.load_train_val()
    print(f"{train['id'].nunique()} training students ({len(train)} rows), "
          f"{validation['id'].nunique()} validation students ({len(validation)} rows)")
    fold_data = build_folds(train)
    n_features_full = FeatureEncoder().fit(train).transform(train).shape[1]
    print(f"encoder on all {len(train)} training rows: {n_features_full} features")

    results = []
    for position, config in enumerate(CONFIGS, start=1):
        row = evaluate(config, fold_data)
        # Count against the full training width, not one fold's, so the figure
        # matches the model that is refit on all 174 training students.
        row["parameters"] = count_parameters(n_features_full, config["hidden"])
        results.append(row)
        print(f"  [{position:>2}/{len(CONFIGS)}] {str(tuple(config['hidden'])):<18} "
              f"drop {config['dropout']} lr {config['lr']:<7} bs {config['batch_size']:<3} "
              f"CV {row['mean_macro_f1']:.4f} (sd {row['std_macro_f1']:.3f}) "
              f"epochs {row['fold_best_epoch']}", flush=True)

    best = max(r["mean_macro_f1"] for r in results)
    contenders = [r for r in results if r["mean_macro_f1"] >= best - TIE_TOLERANCE]
    winner = min(contenders, key=lambda r: (r["parameters"], -r["mean_macro_f1"]))
    print(f"\n{len(contenders)} of {len(results)} within {TIE_TOLERANCE} of the best ({best:.4f})")
    print(f"selected {winner['config']} ({winner['parameters']:,} parameters), "
          f"CV macro-F1 {winner['mean_macro_f1']:.4f}")

    # Refit on all 174 training students, then score the validation students once.
    refit_epochs = max(1, math.floor(float(np.median(winner["fold_best_epoch"])) + 0.5))
    encoder = FeatureEncoder().fit(train)
    x_train, y_train = encoder.transform(train), encode(train)
    weights, _, _ = fit_network(x_train, y_train, None, None,
                                **winner["config"], fixed_epochs=refit_epochs)
    from train import forward
    x_val, y_val = encoder.transform(validation), encode(validation)
    confirmation = scores(y_val, np.argmax(forward(x_val, weights), axis=1))
    print(f"refit for {refit_epochs} epochs on {len(train)} rows; "
          f"validation macro-F1 {confirmation['macro_f1']:.4f}, "
          f"accuracy {confirmation['accuracy']:.4f}")

    folds.write_json({
        "model": "neural_network_cv",
        "why": ("selected the same way as softmax: mean macro-F1 over five GroupKFold folds of the "
                "174 training students, so the 58 validation students play no part in tuning"),
        "best_params": winner["config"],
        "parameter_count": winner["parameters"],
        "n_configurations": len(results),
        "n_within_tolerance": len(contenders),
        "selection_rule": f"within {TIE_TOLERANCE} mean macro-F1 of the best, fewest parameters",
        "cv": {
            "fold_macro_f1": winner["fold_macro_f1"],
            "fold_accuracy": winner["fold_accuracy"],
            "fold_best_epoch": winner["fold_best_epoch"],
            "mean_macro_f1": winner["mean_macro_f1"],
            "std_macro_f1": winner["std_macro_f1"],
            "mean_accuracy": winner["mean_accuracy"],
        },
        "refit_epochs": refit_epochs,
        "val_confirmation": {
            "macro_f1": confirmation["macro_f1"],
            "accuracy": confirmation["accuracy"],
            "confusion_matrix": confirmation["confusion"],
            "used_for_selection": False,
        },
        "grid": [r for r in results],
    }, OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
