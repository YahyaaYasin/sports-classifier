"""Decision tree grid under the shared grouped folds."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import folds

BASE_GRID = {
    "max_depth": [2, 4, 6, 8],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [5, 10, 20],
}
EXTENDED_DEPTHS = [10, 12]


def make_tree(params):
    return DecisionTreeClassifier(criterion="entropy", random_state=folds.SEED, **params)


def evaluate(grid, fold_data):
    rows = []
    for depth, split, leaf in itertools.product(
        grid["max_depth"], grid["min_samples_split"], grid["min_samples_leaf"]
    ):
        params = {"max_depth": depth, "min_samples_split": split, "min_samples_leaf": leaf}
        f1s, accs = [], []
        for fold in fold_data:
            model = make_tree(params).fit(fold["X_fit"], fold["y_fit"])
            scored = folds.score(fold["y_holdout"], model.predict(fold["X_holdout"]))
            f1s.append(scored["macro_f1"])
            accs.append(scored["accuracy"])
        rows.append({
            **params,
            "mean_macro_f1": float(np.mean(f1s)),
            "std_macro_f1": float(np.std(f1s)),
            "mean_accuracy": float(np.mean(accs)),
            "fold_macro_f1": f1s,
            "fold_accuracy": accs,
        })
    return pd.DataFrame(rows)


def choose(table):
    ranked = table.sort_values(
        ["mean_macro_f1", "max_depth", "min_samples_leaf", "min_samples_split"],
        ascending=[False, True, False, False],
        kind="mergesort",
    )
    return ranked.iloc[0]


def export_tree(model, feature_names, state):
    tree = model.tree_
    return {
        "type": "decision_tree",
        "classes": list(features.CLASS_NAMES),
        "feature_names": feature_names,
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "node_class_counts": tree.value[:, 0, :].tolist(),
        "rule": "go left when x[feature] <= threshold; a node whose feature is negative is a leaf; predict argmax of node_class_counts (stored by sklearn as class fractions per node); thresholds are on the scaled features.py matrix",
        "state": state,
    }


def main():
    train, validation = folds.load_train_val()
    fold_data = folds.fold_matrices(train)

    grid = {key: list(values) for key, values in BASE_GRID.items()}
    table = evaluate(grid, fold_data)
    best = choose(table)
    depth_extended = False
    if int(best["max_depth"]) == max(BASE_GRID["max_depth"]):
        depth_extended = True
        grid["max_depth"] = BASE_GRID["max_depth"] + EXTENDED_DEPTHS
        extra = evaluate({**grid, "max_depth": EXTENDED_DEPTHS}, fold_data)
        table = pd.concat([table, extra], ignore_index=True)
        best = choose(table)

    params = {
        "max_depth": int(best["max_depth"]),
        "min_samples_split": int(best["min_samples_split"]),
        "min_samples_leaf": int(best["min_samples_leaf"]),
    }

    oof = np.zeros((3, 3), dtype=int)
    for fold in fold_data:
        model = make_tree(params).fit(fold["X_fit"], fold["y_fit"])
        oof += folds.score(fold["y_holdout"], model.predict(fold["X_holdout"]))["confusion"]

    X_train, y_train, state = features.fit_transform(train, train)
    refit = make_tree(params).fit(X_train, y_train)
    X_val = features.transform(validation, state)
    y_val = features.encode_labels(validation)
    val = folds.score(y_val, refit.predict(X_val))

    folds.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid_table = table.drop(columns=["fold_macro_f1", "fold_accuracy"]).sort_values(
        ["mean_macro_f1", "max_depth", "min_samples_leaf", "min_samples_split"],
        ascending=[False, True, False, False],
        kind="mergesort",
    )
    grid_table.to_csv(folds.RESULTS_DIR / "decision_tree_grid.csv", index=False)

    artifact_path = folds.ARTIFACTS_DIR / "decision_tree_train_refit.json"
    folds.write_json(export_tree(refit, state["feature_names"], state), artifact_path)

    results = {
        "model": "decision_tree",
        "best_params": params,
        "grid": grid,
        "depth_extended": depth_extended,
        "tie_break": "higher mean macro-F1, then smaller max_depth, then larger min_samples_leaf, then larger min_samples_split",
        "why_these_ranges": (
            "522 training rows (about 418 per fold). log2(522) is about 9, so depths past the high "
            "single digits can isolate individual rows unless the leaf minimum stops them. A leaf of "
            "1 would memorize one answer; leaves of 5 to 20 rows are about 1 to 5 percent of a fold. "
            "Depth 2 is a near-stump baseline. If the best depth were 8, depths 10 and 12 would be added."
        ),
        "parameter_count": int(refit.tree_.node_count),
        "cv": {
            "fold_macro_f1": [float(v) for v in best["fold_macro_f1"]],
            "fold_accuracy": [float(v) for v in best["fold_accuracy"]],
            "fold_best_epoch": None,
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
            "estimator": "sklearn.tree.DecisionTreeClassifier",
            "criterion": "entropy (information gain)",
            "random_state": folds.SEED,
            "learning_rate": None,
            "early_stopping": None,
            "folds": "5-fold GroupKFold by id on the 174 training students, preprocessing refit inside each fold",
            "refit": "features and tree refit on all 174 training students; validation students scored once",
            "refit_depth": int(refit.get_depth()),
            "refit_leaves": int(refit.get_n_leaves()),
            "n_features_refit": int(X_train.shape[1]),
        },
        "artifact": "project_report/artifacts/decision_tree_train_refit.json",
    }
    folds.write_json(results, folds.RESULTS_DIR / "decision_tree_results.json")
    print(
        f"Tree best {params}: CV macro-F1 {results['cv']['mean_macro_f1']:.3f} "
        f"(sd {results['cv']['std_macro_f1']:.3f}), accuracy {results['cv']['mean_accuracy']:.3f}; "
        f"validation macro-F1 {val['macro_f1']:.3f}, accuracy {val['accuracy']:.3f}; "
        f"depth extended: {depth_extended}"
    )


if __name__ == "__main__":
    main()
