"""Name the winner by cross-validated macro-F1 and refit it on train plus val.

The final artifact goes beside pred.py. Test students are not loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import folds
import mlp
import softmax
import train_tree

MODELS = ("decision_tree", "softmax", "nn")
PREDICTION_DIR = folds.ROOT.parent / "project_prediction_script"
MODEL_PATH = PREDICTION_DIR / "model.json"


def load_results():
    results = {}
    for name in MODELS:
        payload = json.loads((folds.RESULTS_DIR / f"{name}_results.json").read_text())
        if len(payload["cv"]["fold_macro_f1"]) != folds.N_FOLDS:
            raise ValueError(f"{name} did not use {folds.N_FOLDS} folds")
        if payload["oof_confusion_matrix"]["labels"] != list(features.CLASS_NAMES):
            raise ValueError(f"{name} uses a different class order")
        results[name] = payload
    return results


def choose(results):
    ranked = sorted(
        results.items(),
        key=lambda item: (-item[1]["cv"]["mean_macro_f1"], item[1]["parameter_count"]),
    )
    return ranked[0][0], ranked


def refit(name, result, frame):
    X, y, state = features.fit_transform(frame, frame)
    params = result["best_params"]
    if name == "decision_tree":
        model = DecisionTreeClassifier(criterion="entropy", random_state=folds.SEED, **params).fit(X, y)
        artifact = train_tree.export_tree(model, state["feature_names"], state)
        pred = model.predict(X)
    elif name == "softmax":
        fitted = softmax.fit(
            X, y, params["lr0"], params["l2"], folds.SEED,
            batch_size=result["training_setup"]["batch_size"],
            n_epochs=result["training_setup"]["refit_epochs"],
        )
        artifact = {
            "type": "softmax",
            "classes": list(features.CLASS_NAMES),
            "feature_names": state["feature_names"],
            "coef": fitted["coef"].tolist(),
            "intercept": fitted["intercept"].tolist(),
            "state": state,
        }
        pred = softmax.predict(X, fitted["coef"], fitted["intercept"])
    else:
        fitted = mlp.fit(
            X, y, params["hidden"], params["dropout"], params["learning_rate"],
            params["weight_decay"], folds.SEED,
            batch_size=result["training_setup"]["batch_size"],
            n_epochs=result["training_setup"]["refit_epochs"],
        )
        artifact = {
            "type": "mlp",
            "classes": list(features.CLASS_NAMES),
            "feature_names": state["feature_names"],
            "layers": mlp.layers_to_json(fitted["layers"]),
            "state": state,
        }
        pred = mlp.predict(X, fitted["layers"])
    return artifact, pred, X.shape[1]


def main():
    results = load_results()
    winner, ranked = choose(results)
    train, validation = folds.load_train_val()
    combined = pd.concat([train, validation]).sort_values(["id", "label"]).reset_index(drop=True)
    artifact, pred, n_features = refit(winner, results[winner], combined)
    artifact["trained_on"] = "174 training students plus 58 validation students (696 rows); test students not used"

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(artifact) + "\n")

    comparison = [
        {
            "model": name,
            "best_params": payload["best_params"],
            "parameter_count": payload["parameter_count"],
            "cv_mean_macro_f1": payload["cv"]["mean_macro_f1"],
            "cv_std_macro_f1": payload["cv"]["std_macro_f1"],
            "cv_mean_accuracy": payload["cv"]["mean_accuracy"],
            "val_macro_f1": payload["val_confirmation"]["macro_f1"],
            "val_accuracy": payload["val_confirmation"]["accuracy"],
        }
        for name, payload in ranked
    ]
    folds.write_json({
        "winner": winner,
        "rule": "highest mean cross-validated macro-F1 on the 174 training students; ties go to fewer parameters; validation scores are reported, not used",
        "comparison": comparison,
        "final_refit": {
            "rows": int(len(combined)),
            "students": int(combined["id"].nunique()),
            "n_features": int(n_features),
            "epochs": results[winner]["training_setup"].get("refit_epochs"),
            "training_accuracy": float(np.mean(pred == features.encode_labels(combined))),
            "artifact": "project_prediction_script/model.json",
        },
    }, folds.RESULTS_DIR / "winner.json")

    for row in comparison:
        print(
            f"{row['model']:>13}: CV macro-F1 {row['cv_mean_macro_f1']:.3f} "
            f"(sd {row['cv_std_macro_f1']:.3f}), validation {row['val_macro_f1']:.3f}, "
            f"{row['parameter_count']} parameters"
        )
    print(f"Winner: {winner}. Refit on {combined['id'].nunique()} students; wrote {MODEL_PATH} ({MODEL_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
