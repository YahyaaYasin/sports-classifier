"""Multinomial logistic regression trained with mini-batch SGD in numpy."""

from __future__ import annotations

import numpy as np

N_CLASSES = 3


def log_softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def logits(X, coef, intercept):
    return X @ coef.T + intercept


def loss(X, y, coef, intercept, l2):
    """Mean cross-entropy plus (l2 / 2) * ||W||^2 on the weights only."""
    log_p = log_softmax(logits(X, coef, intercept))
    nll = -log_p[np.arange(len(y)), y].mean()
    return float(nll + 0.5 * l2 * np.sum(coef * coef))


def predict(X, coef, intercept):
    return np.argmax(logits(X, coef, intercept), axis=1)


def fit(
    X,
    y,
    lr0,
    l2,
    seed,
    max_epochs=200,
    batch_size=32,
    X_holdout=None,
    y_holdout=None,
    patience=10,
    n_epochs=None,
):
    """Train with mini-batch SGD and lr_epoch = lr0 / (1 + 0.01 * epoch).

    With a holdout, stop after `patience` epochs without a lower holdout loss
    and return the best weights. Without one, train exactly `n_epochs` epochs.
    Epochs are counted from 1. `best_epoch` is the epoch whose weights are
    returned.
    """
    if (X_holdout is None) == (n_epochs is None):
        raise ValueError("Pass either a holdout set or n_epochs")
    rng = np.random.default_rng(seed)
    n_rows, n_features = X.shape
    coef = rng.normal(0.0, 0.01, size=(N_CLASSES, n_features))
    intercept = np.zeros(N_CLASSES)
    onehot = np.eye(N_CLASSES)[y]

    total = max_epochs if n_epochs is None else n_epochs
    best = (np.inf, coef.copy(), intercept.copy(), 0)
    stale = 0
    history = []
    for epoch in range(1, total + 1):
        lr = lr0 / (1.0 + 0.01 * (epoch - 1))
        order = rng.permutation(n_rows)
        for start in range(0, n_rows, batch_size):
            batch = order[start : start + batch_size]
            Xb = X[batch]
            prob = np.exp(log_softmax(logits(Xb, coef, intercept)))
            error = (prob - onehot[batch]) / len(batch)
            grad_coef = error.T @ Xb + l2 * coef
            grad_intercept = error.sum(axis=0)
            coef = coef - lr * grad_coef
            intercept = intercept - lr * grad_intercept
        if X_holdout is None:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            current = loss(X_holdout, y_holdout, coef, intercept, l2) if np.isfinite(coef).all() else np.inf
        history.append(current)
        if np.isfinite(current) and current < best[0]:
            best = (current, coef.copy(), intercept.copy(), epoch)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if X_holdout is None:
        return {"coef": coef, "intercept": intercept, "best_epoch": total, "history": history}
    if best[3] == 0:
        raise FloatingPointError("Holdout loss was never finite")
    return {"coef": best[1], "intercept": best[2], "best_epoch": best[3], "history": history}
