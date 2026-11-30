"""Refit the chosen model on all 290 students for submission.

Runs after score_test.py. Nothing is tuned: the winner, its hyperparameters,
and its epoch count come from winner.json and the winner's results file. The
model scored on the test students is kept in artifacts/nn_train_val_refit.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import folds
import pick_winner

OUT_PATH = folds.RESULTS_DIR / "final_model.json"
SCORED_PATH = folds.ARTIFACTS_DIR / "nn_train_val_refit.json"


def load_all():
    split = json.loads(folds.SPLIT_PATH.read_text())
    expected = set(split["train_ids"]) | set(split["val_ids"]) | set(split["test_ids"])
    frame = pd.read_csv(folds.CSV_PATH, keep_default_na=False)
    if set(frame["id"]) != expected or len(frame) != 3 * len(expected):
        raise RuntimeError("responses.csv does not match the frozen split")
    return frame.sort_values(["id", "label"]).reset_index(drop=True)


def main():
    test_results = json.loads((folds.RESULTS_DIR / "test_results.json").read_text())
    if hashlib.sha256(SCORED_PATH.read_bytes()).hexdigest() != test_results["model_sha256"]:
        raise RuntimeError("Save the scored model to artifacts/nn_train_val_refit.json first")

    winner = json.loads((folds.RESULTS_DIR / "winner.json").read_text())["winner"]
    result = json.loads((folds.RESULTS_DIR / f"{winner}_results.json").read_text())
    frame = load_all()
    artifact, pred, n_features = pick_winner.refit(winner, result, frame)
    artifact["trained_on"] = "all 290 students (870 rows), after the single test score; nothing re-tuned"

    model_bytes = (json.dumps(artifact) + "\n").encode()
    pick_winner.MODEL_PATH.write_bytes(model_bytes)

    labels = pd.Series(frame["label"]).map({name: i for i, name in enumerate(artifact["classes"])}).to_numpy()
    folds.write_json({
        "model": winner,
        "best_params": result["best_params"],
        "epochs": result["training_setup"].get("refit_epochs"),
        "rows": int(len(frame)),
        "students": int(frame["id"].nunique()),
        "n_features": int(n_features),
        "training_accuracy": float((pred == labels).mean()),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "artifact": "project_prediction_script/model.json",
        "test_estimate_from": {
            "artifact": "project_report/artifacts/nn_train_val_refit.json",
            "model_sha256": test_results["model_sha256"],
            "note": "The test score in test_results.json is for the 232-student model. This 290-student refit has no held-out score.",
        },
    }, OUT_PATH)
    print(f"Refit {winner} on {frame['id'].nunique()} students ({len(frame)} rows, {n_features} features); "
          f"training accuracy {(pred == labels).mean():.3f}; wrote {pick_winner.MODEL_PATH} ({len(model_bytes)} bytes)")


if __name__ == "__main__":
    main()
