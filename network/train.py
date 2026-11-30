from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pred import CLASSES, FeatureEncoder, forward

# Seed for the student-level split. Shared with the rest of the team so that the
# report's data exploration and every model describe the same 174/58/58 students.
SPLIT_SEED = 311
# Seed for weight initialisation, batch shuffling and dropout masks. Independent
# of the split; kept at its original value so training stays reproducible.
TRAIN_SEED = 42


def group_split(df, seed=SPLIT_SEED, train_fraction=0.6, val_fraction=0.2):
    """Hold out entire students; no respondent occurs in more than one set."""
    if "id" not in df:
        raise ValueError("Expected 'id' column for group-safe splitting")
    ids = np.random.default_rng(seed).permutation(df["id"].dropna().unique())
    n_train = int(len(ids) * train_fraction)
    n_val = int(len(ids) * val_fraction)
    a, b, c = ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]
    if not (len(a) and len(b) and len(c)):
        raise ValueError("Too few distinct IDs for train/validation/test split")
    return (df[df.id.isin(part)].copy().reset_index(drop=True) for part in (a, b, c))


def scores(y, prediction):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (y, prediction), 1)
    tp = np.diag(confusion).astype(float)
    precision = tp / np.maximum(confusion.sum(axis=0), 1)
    recall = tp / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"accuracy": float(np.mean(y == prediction)), 
            "macro_f1": float(np.mean(f1)),
            "per_class_f1": dict(zip(CLASSES, f1.tolist())),
            "confusion": confusion.tolist()}


def cross_entropy(logits, y):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]))


def init_network(input_size, hidden, seed):
    rng = np.random.default_rng(seed)
    sizes = [input_size, *hidden, len(CLASSES)]
    return [(rng.normal(0, np.sqrt(2 / left), (left, right)).astype(np.float32),
             np.zeros(right, dtype=np.float32)) for left, right in zip(sizes[:-1], sizes[1:])]


def count_parameters(input_size, hidden):
    """Total weights and biases, so model size is reported per configuration."""
    sizes = [input_size, *hidden, len(CLASSES)]
    return int(sum(left * right + right for left, right in zip(sizes[:-1], sizes[1:])))


def fit_network(x_train, y_train, x_val, y_val, *, hidden=(64,), dropout=0.25,
                lr=0.002, weight_decay=0.01, batch_size=64, max_epochs=160,
                patience=20, seed=TRAIN_SEED, fixed_epochs=None):
    """Mini-batch ReLU MLP, cross-entropy, AdamW, dropout and validation early stop."""
    rng = np.random.default_rng(seed)
    layers = init_network(x_train.shape[1], hidden, seed)
    # Adam moments for each weight and bias; weight decay is decoupled (AdamW).
    moment = [[np.zeros_like(p) for p in layer] for layer in layers]
    second = [[np.zeros_like(p) for p in layer] for layer in layers]
    updates = 0
    best_loss = float("inf")
    best = None
    best_epoch = 0
    stale = 0
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    for epoch in range(1, epochs + 1):
        for idx in np.array_split(rng.permutation(len(y_train)),
                                  max(1, int(np.ceil(len(y_train) / batch_size)))):
            x, y = x_train[idx], y_train[idx]
            activations = [x]
            masks = []
            for W, b in layers[:-1]:
                relu = np.maximum(activations[-1] @ W + b, 0)
                mask = (rng.random(relu.shape) >= dropout).astype(np.float32) / (1.0-dropout)
                masks.append((relu > 0, mask))
                activations.append(relu * mask)
            logits = activations[-1] @ layers[-1][0] + layers[-1][1]
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            delta = exp / exp.sum(axis=1, keepdims=True)
            delta[np.arange(len(y)), y] -= 1
            delta /= len(y)
            gradients = [None] * len(layers)
            for i in range(len(layers)-1, -1, -1):
                gradients[i] = (activations[i].T @ delta, delta.sum(axis=0))
                if i > 0:
                    delta = delta @ layers[i][0].T
                    delta *= masks[i-1][0] * masks[i-1][1]
            updates += 1
            for i, (W, b) in enumerate(layers):
                for j, param in enumerate((W, b)):
                    grad = gradients[i][j]
                    moment[i][j] *= 0.9
                    moment[i][j] += 0.1 * grad
                    second[i][j] *= 0.999
                    second[i][j] += 0.001 * grad * grad
                    corrected_m = moment[i][j] / (1 - 0.9 ** updates)
                    corrected_v = second[i][j] / (1 - 0.999 ** updates)
                    if j == 0:
                        param *= (1 - lr * weight_decay)
                    param -= lr * corrected_m / (np.sqrt(corrected_v) + 1e-8)
        if x_val is None:
            continue  # final fit: run fixed number of epochs on all available data
        loss = cross_entropy(forward(x_val, layers), y_val)
        if loss < best_loss - 1e-4:
            best_loss = loss
            best = [(W.copy(), b.copy()) for W, b in layers]
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return (best if best is not None else layers), (best_epoch if x_val is not None else epochs), best_loss


# Full factorial grid over the four hyperparameters that matter most here.
# Learning rate and batch size were fixed in an earlier version of this search;
# they are now searched, because 522 training rows make the optimisation
# settings at least as important as the architecture.
GRID = {
    "hidden": [(16, 16), (32, 32, 32), (64, 64, 64)],
    "dropout": [0.2, 0.4],
    "lr": [0.0005, 0.001, 0.002, 0.005],
    "batch_size": [32, 64],
}
WEIGHT_DECAY = 0.01

CONFIGS = [
    {"hidden": h, "dropout": d, "lr": lr, "batch_size": b, "weight_decay": WEIGHT_DECAY}
    for h, d, lr, b in itertools.product(*GRID.values())
]

# Probes outside the grid above, so the report can show the ranges bracket the
# best setting rather than stopping at it.
CONFIGS += [
    {"hidden": (64,) * 6, "dropout": 0.3, "lr": 0.002, "batch_size": 64, "weight_decay": 0.08},
    {"hidden": (64,) * 8, "dropout": 0.3, "lr": 0.002, "batch_size": 64, "weight_decay": 0.08},
    {"hidden": (96, 96, 96, 96), "dropout": 0.35, "lr": 0.002, "batch_size": 64, "weight_decay": 0.04},
    {"hidden": (64, 64, 64), "dropout": 0.2, "lr": 0.0001, "batch_size": 32, "weight_decay": 0.01},
    {"hidden": (64, 64, 64), "dropout": 0.2, "lr": 0.01, "batch_size": 32, "weight_decay": 0.01},
    {"hidden": (64, 64, 64), "dropout": 0.2, "lr": 0.002, "batch_size": 16, "weight_decay": 0.01},
    {"hidden": (64, 64, 64), "dropout": 0.2, "lr": 0.002, "batch_size": 32, "weight_decay": 0.15},
]

# Among configurations within this much macro-F1 of the best, the smallest wins.
TIE_TOLERANCE = 0.01


def run_experiment(data_path, output_dir="."):
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    if "label" not in df or "id" not in df:
        raise ValueError("Training CSV must contain 'id' and 'label' columns")
    if df.label.isna().any() or not set(df.label).issubset(set(CLASSES)):
        raise ValueError(f"Labels must be exactly from {CLASSES}")
    train, val, test = group_split(df)
    assert not (set(train.id) & set(val.id) or set(train.id) & set(test.id) or set(val.id) & set(test.id))
    label_to_index = {name: i for i, name in enumerate(CLASSES)}
    encode_label = lambda d: d.label.map(label_to_index).to_numpy(dtype=int)
    encoder = FeatureEncoder().fit(train)
    x_train, x_val = encoder.transform(train), encoder.transform(val)
    y_train, y_val = encode_label(train), encode_label(val)
    print(f"Grouped split: train={len(train)} ({train.id.nunique()} students), "
          f"val={len(val)} ({val.id.nunique()}), test={len(test)} ({test.id.nunique()}); "
          f"features={x_train.shape[1]}", flush=True)
    experiments = []
    for config in CONFIGS:
        weights, epoch, loss = fit_network(x_train, y_train, x_val, y_val, **config)
        val_scores = scores(y_val, forward(x_val, weights).argmax(axis=1))
        entry = {"config": config, "best_epoch": epoch, "val_loss": loss,
                 "parameters": count_parameters(x_train.shape[1], config["hidden"]),
                 "validation": val_scores}
        experiments.append(entry)
        print(f"{config}: params={entry['parameters']:,}, epoch={epoch}, "
              f"val acc={val_scores['accuracy']:.3f}, "
              f"macro-F1={val_scores['macro_f1']:.3f}, loss={loss:.3f}", flush=True)
        entry["_weights"] = weights


    # Selection rule, fixed before the run: among configurations whose validation
    # macro-F1 is within TIE_TOLERANCE of the best, keep the one with the fewest
    # parameters. Ties there go to the higher macro-F1, then accuracy, then loss.
    # With a few hundred training students, a gap of a row or two does not justify
    # an order of magnitude more capacity.
    best_macro_f1 = max(e["validation"]["macro_f1"] for e in experiments)
    contenders = [e for e in experiments
                  if e["validation"]["macro_f1"] >= best_macro_f1 - TIE_TOLERANCE]
    winner = min(contenders, key=lambda e: (e["parameters"],
                                            -e["validation"]["macro_f1"],
                                            -e["validation"]["accuracy"], e["val_loss"]))
    print(f"{len(contenders)} of {len(experiments)} configurations within "
          f"{TIE_TOLERANCE} macro-F1 of the best ({best_macro_f1:.4f})", flush=True)
    print(f"Selected configuration: {winner['config']} "
          f"({winner['parameters']:,} parameters)", flush=True)
    # The holdout was never inspected during exploration, feature fitting or tuning.
    x_test, y_test = encoder.transform(test), encode_label(test)
    test_scores = scores(y_test, forward(x_test, winner["_weights"]).argmax(axis=1))
    print("Held-out test:", json.dumps(test_scores, indent=2), flush=True)
    metrics = {"split_seed": SPLIT_SEED, "train_seed": TRAIN_SEED, "classes": CLASSES,
               "split_students": {"train": int(train.id.nunique()), "validation": int(val.id.nunique()),
                                  "test": int(test.id.nunique())},
               "n_features": int(x_train.shape[1]),
               "experiments": [{k: v for k, v in e.items() if k != "_weights"} for e in experiments],
               "selection_rule": (f"among configurations within {TIE_TOLERANCE} validation macro-F1 "
                                  "of the best, the fewest parameters"),
               "n_within_tolerance": len(contenders),
               "selected_config": winner["config"], "selected_epoch": winner["best_epoch"],
               "selected_parameters": winner["parameters"],
               "held_out_test": test_scores,
               "note": "Held-out test applies to selected pre-refit model; final submission refits on all rows."}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    # With all choices fixed, fit final preprocessing and NN on ALL available rows.
    final_encoder = FeatureEncoder().fit(df)
    x_all = final_encoder.transform(df)
    final_weights, _, _ = fit_network(x_all, encode_label(df), None, None,
                                      **winner["config"], fixed_epochs=max(1, winner["best_epoch"]))

    
    data = {"encoder": np.asarray(json.dumps(final_encoder.state, ensure_ascii=True)),
            "layers": np.asarray(len(final_weights), dtype=np.int64)}
    for i, (W, b) in enumerate(final_weights):
        data[f"W{i}"] = W
        data[f"b{i}"] = b
    np.savez_compressed(output_dir / "model_params.npz", **data)
    print(f"Saved {output_dir / 'model_params.npz'} and {output_dir / 'metrics.json'}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="csc311_project_training_202609.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    run_experiment(args.data, args.output_dir)
