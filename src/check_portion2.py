"""Contract checks for the decision tree and softmax outputs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import folds
import softmax

RESULT_KEYS = {
    "model", "best_params", "grid", "why_these_ranges", "parameter_count", "cv",
    "val_confirmation", "oof_confusion_matrix", "training_setup", "artifact",
}
CV_KEYS = {
    "fold_macro_f1", "fold_accuracy", "fold_best_epoch",
    "mean_macro_f1", "std_macro_f1", "mean_accuracy",
}


def load(name):
    return json.loads((folds.RESULTS_DIR / name).read_text())


def check_schema(results, model):
    missing = RESULT_KEYS - set(results)
    assert not missing, f"{model} results missing {missing}"
    assert results["model"] == model
    assert set(results["cv"]) >= CV_KEYS, f"{model} cv missing {CV_KEYS - set(results['cv'])}"
    assert len(results["cv"]["fold_macro_f1"]) == folds.N_FOLDS
    assert len(results["cv"]["fold_accuracy"]) == folds.N_FOLDS
    assert math.isclose(results["cv"]["mean_macro_f1"], float(np.mean(results["cv"]["fold_macro_f1"])))
    assert results["val_confirmation"]["used_for_selection"] is False
    assert results["oof_confusion_matrix"]["labels"] == list(features.CLASS_NAMES)
    matrix = np.array(results["oof_confusion_matrix"]["matrix"])
    assert matrix.shape == (3, 3) and matrix.sum() == 522, matrix.sum()
    assert (matrix.sum(axis=1) == 174).all(), "Each sport should appear 174 times out of fold"
    for key, value in results["best_params"].items():
        assert value in results["grid"][key], f"{model} {key}={value} is outside the grid"


def walk_tree(artifact, X):
    left = np.asarray(artifact["children_left"])
    right = np.asarray(artifact["children_right"])
    feature = np.asarray(artifact["feature"])
    threshold = np.asarray(artifact["threshold"])
    counts = np.asarray(artifact["node_class_counts"])
    out = np.empty(len(X), dtype=np.int64)
    for row, x in enumerate(X):
        node = 0
        while feature[node] >= 0:
            node = left[node] if x[feature[node]] <= threshold[node] else right[node]
        out[row] = int(np.argmax(counts[node]))
    return out


def check_tree(train, validation):
    results = load("decision_tree_results.json")
    check_schema(results, "decision_tree")
    assert results["cv"]["fold_best_epoch"] is None
    base = {2, 4, 6, 8}
    if results["best_params"]["max_depth"] == 8 or not set(results["grid"]["max_depth"]) <= base:
        assert results["depth_extended"] is True
        assert set(results["grid"]["max_depth"]) == base | {10, 12}

    artifact = json.loads((folds.ARTIFACTS_DIR / "decision_tree_train_refit.json").read_text())
    state = artifact["state"]
    X_train = features.transform(train, state)
    reference_state = features.fit_state(train)
    assert reference_state == json.loads(json.dumps(state)), "Saved tree state is not the train-only fit"
    y_train = features.encode_labels(train)
    model = DecisionTreeClassifier(
        criterion="entropy", random_state=folds.SEED, **results["best_params"]
    ).fit(X_train, y_train)
    X_val = features.transform(validation, state)
    numpy_pred = walk_tree(artifact, X_val)
    assert np.array_equal(numpy_pred, model.predict(X_val)), "Numpy tree walk disagrees with sklearn"
    assert results["parameter_count"] == len(artifact["feature"])
    y_val = features.encode_labels(validation)
    scored = folds.score(y_val, numpy_pred)
    assert math.isclose(scored["macro_f1"], results["val_confirmation"]["macro_f1"])
    print(f"Tree: numpy walk matches sklearn on {len(X_val)} validation rows; macro-F1 {scored['macro_f1']:.3f}")


def check_softmax(train, validation):
    results = load("softmax_results.json")
    check_schema(results, "softmax")
    epochs = results["cv"]["fold_best_epoch"]
    assert len(epochs) == folds.N_FOLDS and all(1 <= e <= 200 for e in epochs)
    assert results["training_setup"]["refit_epochs"] == int(math.floor(float(np.median(epochs)) + 0.5))

    artifact = json.loads((folds.ARTIFACTS_DIR / "softmax_train_refit.json").read_text())
    state = artifact["state"]
    assert features.fit_state(train) == json.loads(json.dumps(state)), "Saved softmax state is not the train-only fit"
    coef = np.asarray(artifact["coef"])
    intercept = np.asarray(artifact["intercept"])
    assert coef.shape == (3, len(state["feature_names"])) and intercept.shape == (3,)
    assert results["parameter_count"] == coef.size + intercept.size

    X_train = features.transform(train, state)
    y_train = features.encode_labels(train)
    retrained = softmax.fit(
        X_train, y_train, results["best_params"]["lr0"], results["best_params"]["l2"], folds.SEED,
        batch_size=results["training_setup"]["batch_size"], n_epochs=results["training_setup"]["refit_epochs"],
    )
    assert np.allclose(retrained["coef"], coef) and np.allclose(retrained["intercept"], intercept)

    X_val = features.transform(validation, state)
    numpy_pred = np.argmax(X_val @ coef.T + intercept, axis=1)
    assert np.array_equal(numpy_pred, softmax.predict(X_val, coef, intercept))
    scored = folds.score(features.encode_labels(validation), numpy_pred)
    assert math.isclose(scored["macro_f1"], results["val_confirmation"]["macro_f1"])
    print(f"Softmax: artifact retrains identically and argmax reproduces {len(X_val)} validation predictions; macro-F1 {scored['macro_f1']:.3f}")


def check_no_test_ids():
    split = json.loads(folds.SPLIT_PATH.read_text())
    train, validation = folds.load_train_val()
    used = set(train["id"]) | set(validation["id"])
    assert used.isdisjoint(split["test_ids"])
    return train, validation


def main():
    train, validation = check_no_test_ids()
    check_tree(train, validation)
    check_softmax(train, validation)
    print("Portion 2 checks passed.")


if __name__ == "__main__":
    main()
