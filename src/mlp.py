"""Multilayer perceptron trained with Adam in numpy.

Layers are a list of {"W", "b", "activation"} dicts, the same shape the
artifact stores. Hidden layers use ReLU; the output layer is linear.
"""

from __future__ import annotations

import numpy as np

N_CLASSES = 3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


def log_softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def init_layers(n_inputs, hidden, rng):
    sizes = [n_inputs, *hidden, N_CLASSES]
    layers = []
    for index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append({
            "W": rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)),
            "b": np.zeros(fan_out),
            "activation": "relu" if index < len(sizes) - 2 else "linear",
        })
    return layers


def parameter_count(n_inputs, hidden):
    sizes = [n_inputs, *hidden, N_CLASSES]
    return int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:])))


def forward(X, layers):
    """Logits with dropout off."""
    out = X
    for layer in layers:
        out = out @ np.asarray(layer["W"]) + np.asarray(layer["b"])
        if layer["activation"] == "relu":
            out = np.maximum(out, 0.0)
    return out


def predict(X, layers):
    return np.argmax(forward(X, layers), axis=1)


def loss(X, y, layers, weight_decay):
    """Mean cross-entropy plus (weight_decay / 2) * sum of squared weights."""
    log_p = log_softmax(forward(X, layers))
    nll = -log_p[np.arange(len(y)), y].mean()
    penalty = 0.5 * weight_decay * sum(np.sum(layer["W"] ** 2) for layer in layers)
    return float(nll + penalty)


def _train_step(Xb, yb_onehot, layers, dropout, weight_decay, rng):
    activations = [Xb]
    masks = []
    out = Xb
    for layer in layers:
        out = out @ layer["W"] + layer["b"]
        if layer["activation"] == "relu":
            out = np.maximum(out, 0.0)
            if dropout > 0:
                mask = (rng.random(out.shape) >= dropout) / (1.0 - dropout)
                out = out * mask
            else:
                mask = None
            masks.append(mask)
        activations.append(out)

    prob = np.exp(log_softmax(out))
    delta = (prob - yb_onehot) / len(Xb)
    grads = [None] * len(layers)
    for index in range(len(layers) - 1, -1, -1):
        layer = layers[index]
        previous = activations[index]
        grads[index] = {
            "W": previous.T @ delta + weight_decay * layer["W"],
            "b": delta.sum(axis=0),
        }
        if index > 0:
            delta = delta @ layer["W"].T
            mask = masks[index - 1]
            if mask is not None:
                delta = delta * mask
            delta = delta * (activations[index] > 0)
    return grads


def fit(
    X,
    y,
    hidden,
    dropout,
    learning_rate,
    weight_decay,
    seed,
    max_epochs=100,
    batch_size=32,
    X_holdout=None,
    y_holdout=None,
    patience=10,
    n_epochs=None,
):
    """Adam with coupled L2. With a holdout, early-stop and restore the best
    epoch's weights; otherwise train exactly n_epochs. Epochs count from 1."""
    if (X_holdout is None) == (n_epochs is None):
        raise ValueError("Pass either a holdout set or n_epochs")
    rng = np.random.default_rng(seed)
    layers = init_layers(X.shape[1], hidden, rng)
    moment1 = [{"W": np.zeros_like(l["W"]), "b": np.zeros_like(l["b"])} for l in layers]
    moment2 = [{"W": np.zeros_like(l["W"]), "b": np.zeros_like(l["b"])} for l in layers]
    onehot = np.eye(N_CLASSES)[y]
    step = 0

    def snapshot():
        return [{"W": l["W"].copy(), "b": l["b"].copy(), "activation": l["activation"]} for l in layers]

    total = max_epochs if n_epochs is None else n_epochs
    best_loss, best_layers, best_epoch = np.inf, snapshot(), 0
    stale = 0
    for epoch in range(1, total + 1):
        order = rng.permutation(len(X))
        for start in range(0, len(X), batch_size):
            batch = order[start : start + batch_size]
            grads = _train_step(X[batch], onehot[batch], layers, dropout, weight_decay, rng)
            step += 1
            for layer, grad, m1, m2 in zip(layers, grads, moment1, moment2):
                for key in ("W", "b"):
                    m1[key] = BETA1 * m1[key] + (1 - BETA1) * grad[key]
                    m2[key] = BETA2 * m2[key] + (1 - BETA2) * grad[key] ** 2
                    m1_hat = m1[key] / (1 - BETA1**step)
                    m2_hat = m2[key] / (1 - BETA2**step)
                    layer[key] = layer[key] - learning_rate * m1_hat / (np.sqrt(m2_hat) + EPS)
        if X_holdout is None:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            finite = all(np.isfinite(l["W"]).all() for l in layers)
            current = loss(X_holdout, y_holdout, layers, weight_decay) if finite else np.inf
        if np.isfinite(current) and current < best_loss:
            best_loss, best_layers, best_epoch = current, snapshot(), epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if X_holdout is None:
        return {"layers": snapshot(), "best_epoch": total}
    if best_epoch == 0:
        raise FloatingPointError("Holdout loss was never finite")
    return {"layers": best_layers, "best_epoch": best_epoch}


def layers_to_json(layers):
    return [
        {"W": np.asarray(l["W"]).tolist(), "b": np.asarray(l["b"]).tolist(), "activation": l["activation"]}
        for l in layers
    ]
