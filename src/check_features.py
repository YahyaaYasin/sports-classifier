"""Contract checks for the shared feature matrix."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import freeze_split


def check_payment_cases():
    value, status = features.parse_payment("$50-$100")
    assert value == 75 and status == "range midpoint", (value, status)
    value, status = features.parse_payment("1 to 10 scale i will put a 2")
    assert np.isnan(value) and status == "ambiguous", (value, status)
    value, status = features.parse_payment("")
    assert np.isnan(value) and status == "missing", (value, status)
    value, status = features.parse_payment("none")
    assert value == 0.0 and status == "explicit refusal / zero", (value, status)


def check_matrix():
    frame = freeze_split.load_responses()
    payload = json_split()
    train_ids = set(payload["train_ids"])
    val_ids = set(payload["val_ids"])
    test_ids = set(payload["test_ids"])
    assert train_ids.isdisjoint(test_ids) and train_ids.isdisjoint(val_ids)
    train = frame[frame["id"].isin(train_ids)].copy()
    validation = frame[frame["id"].isin(val_ids)].copy()
    assert set(train["id"]).isdisjoint(test_ids)

    matrix, labels, state = features.fit_transform(train, validation)
    assert matrix.shape[0] == len(validation)
    assert labels.shape == (len(validation),)
    assert np.isfinite(matrix).all()
    assert set(np.unique(labels)).issubset({0, 1, 2})

    again = features.fit_state(train)
    assert again["feature_names"] == state["feature_names"]
    assert matrix.shape[1] == len(state["feature_names"])
    expected_prefix = [
        "ease",
        "log_payment",
        "ease_missing",
        "payment_missing",
        "strategy",
        "injury",
        "brilliance",
        "strategy_missing",
        "injury_missing",
        "brilliance_missing",
    ]
    assert state["feature_names"][:10] == expected_prefix

    train_matrix, train_labels, _state = features.fit_transform(train, train)
    assert train_labels.shape == (len(train),)
    scaled = train_matrix[:, [0, 1, 4, 5, 6]]
    assert np.allclose(scaled.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(scaled.std(axis=0), 1, atol=1e-8)

    novel = validation.copy()
    where = features.feature_columns(novel)[4]
    novel.iloc[0, novel.columns.get_loc(where)] = "completely novel option xyz"
    transformed = features.transform(novel, state)
    assert transformed.shape[1] == len(state["feature_names"])
    assert not any("completely novel option xyz" in name for name in state["feature_names"])

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.json"
        features.save_state(state, path)
        restored = features.load_state(path)
        reloaded = features.transform(validation, restored)
    assert np.allclose(matrix, reloaded)

    unmapped = 0
    for column in features.feature_columns(train)[1:4]:
        for value in train[column]:
            text = features.clean(value)
            if text not in features.MISSING and text not in features.LIKERT_MAP:
                unmapped += 1
    print(f"Unmapped non-blank Likert answers in training: {unmapped}")
    print(
        f"Validation matrix {matrix.shape[0]} x {matrix.shape[1]}; "
        f"text terms: "
        + ", ".join(f"{name}={len(state['tfidf'][name]['terms'])}" for name in ("food", "colour", "song", "feeling"))
    )


def json_split():
    import json

    return json.loads(freeze_split.SPLIT_PATH.read_text())


def main():
    check_payment_cases()
    check_matrix()
    print("Feature contract checks passed.")


if __name__ == "__main__":
    main()
