"""Checks that pred.py is the validated model and meets the submission rules."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import final_refit
import folds
import mlp
import pick_winner
import softmax

ALLOWED = {"json", "math", "re", "unicodedata", "collections", "pathlib", "numpy", "pandas", "sys"}
PRED_PATH = pick_winner.PREDICTION_DIR / "pred.py"
LIMIT_BYTES = 10_000_000


def load_pred():
    spec = importlib.util.spec_from_file_location("pred_under_test", PRED_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_imports():
    tree = ast.parse(PRED_PATH.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add((node.module or "").split(".")[0])
    bad = found - ALLOWED
    assert not bad, f"pred.py imports disallowed modules: {bad}"
    print(f"Imports: {sorted(found)}")


def check_size():
    total = sum(p.stat().st_size for p in pick_winner.PREDICTION_DIR.iterdir() if p.is_file())
    assert total <= LIMIT_BYTES, f"Prediction files total {total} bytes"
    print(f"Prediction folder size: {total} bytes")


def training_code_predict(model, X):
    kind = model["type"]
    if kind == "mlp":
        return mlp.predict(X, model["layers"])
    if kind == "softmax":
        return softmax.predict(X, np.asarray(model["coef"]), np.asarray(model["intercept"]))
    import check_portion2
    return check_portion2.walk_tree(model, X)


def check_parity(pred):
    model = json.loads(pick_winner.MODEL_PATH.read_text())
    combined = final_refit.load_all()
    state_fresh = features.fit_state(combined)
    assert state_fresh == json.loads(json.dumps(model["state"])), "model.json state is not the fit on all 290 students"

    expected = training_code_predict(model, features.transform(combined, model["state"]))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rows.csv"
        combined.to_csv(path, index=False)
        got = pred.predict_all(str(path))
    expected_labels = [model["classes"][i] for i in expected]
    assert got == expected_labels, "pred.py disagrees with the training code"
    accuracy = np.mean(np.array(got) == combined["label"].to_numpy())
    print(f"Parity: pred.py matches training code on all {len(got)} rows (fit accuracy {accuracy:.3f})")


def check_scored_artifact():
    test_results = json.loads((folds.RESULTS_DIR / "test_results.json").read_text())
    digest = hashlib.sha256(final_refit.SCORED_PATH.read_bytes()).hexdigest()
    assert digest == test_results["model_sha256"], "The scored model is not the one in test_results.json"
    print(f"Scored artifact: {final_refit.SCORED_PATH.name} matches the test score's hash")


def check_robustness(pred):
    train, _validation = folds.load_train_val()
    sample = train.sample(n=60, random_state=folds.SEED)
    with tempfile.TemporaryDirectory() as directory:
        full = Path(directory) / "full.csv"
        bare = Path(directory) / "bare.csv"
        sample.to_csv(full, index=False)
        sample.drop(columns=["id", "label"]).to_csv(bare, index=False)
        fresh = load_pred()
        start = time.perf_counter()
        bare_labels = fresh.predict_all(str(bare))
        elapsed = time.perf_counter() - start
        full_labels = pred.predict_all(str(full))
    assert len(bare_labels) == 60
    assert bare_labels == full_labels, "Dropping id and label changed predictions"
    assert set(bare_labels) <= set(features.CLASS_NAMES)
    assert elapsed < 60, f"60 rows took {elapsed:.1f} seconds"
    print(f"Robustness: 60 rows without id or label in {elapsed:.2f} seconds, same labels")


def check_nn_artifact():
    artifact = json.loads((folds.ARTIFACTS_DIR / "nn_train_refit.json").read_text())
    results = json.loads((folds.RESULTS_DIR / "nn_results.json").read_text())
    train, validation = folds.load_train_val()
    state = artifact["state"]
    assert features.fit_state(train) == json.loads(json.dumps(state))
    X_train = features.transform(train, state)
    params = results["best_params"]
    retrained = mlp.fit(
        X_train, features.encode_labels(train), params["hidden"], params["dropout"],
        params["learning_rate"], params["weight_decay"], folds.SEED,
        batch_size=results["training_setup"]["batch_size"],
        n_epochs=results["training_setup"]["refit_epochs"],
    )
    for saved, fresh in zip(artifact["layers"], retrained["layers"]):
        assert np.allclose(saved["W"], fresh["W"]) and np.allclose(saved["b"], fresh["b"])
    X_val = features.transform(validation, state)
    pred = mlp.predict(X_val, artifact["layers"])
    scored = folds.score(features.encode_labels(validation), pred)
    assert abs(scored["macro_f1"] - results["val_confirmation"]["macro_f1"]) < 1e-12
    assert results["parameter_count"] == sum(np.asarray(l["W"]).size + np.asarray(l["b"]).size for l in artifact["layers"])
    print(f"Network artifact: retrains identically; validation macro-F1 {scored['macro_f1']:.3f}")


def main():
    check_imports()
    check_size()
    pred = load_pred()
    check_parity(pred)
    check_robustness(pred)
    check_nn_artifact()
    check_scored_artifact()
    print("pred.py checks passed.")


if __name__ == "__main__":
    main()
