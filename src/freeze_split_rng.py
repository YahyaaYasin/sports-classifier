"""Student split matching the network's group_split(seed=311): 60/20/20 by id.

This replaces the earlier scikit-learn train_test_split version. Both are seeded
311 and both give 174/58/58 students, but they select different students, so the
split of record has to be stated by splitter and not by seed alone. The report's
data exploration and all three models use the split written here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "responses.csv"
SPLIT_PATH = ROOT / "splits" / "split_ids.json"
SEED = 311
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2


def student_split(frame):
    """Permute the unique ids and cut 60/20/20, as neural_network/train.py does."""
    ids = np.random.default_rng(SEED).permutation(frame["id"].dropna().unique())
    n_train = int(len(ids) * TRAIN_FRACTION)
    n_val = int(len(ids) * VAL_FRACTION)
    return (
        sorted(int(i) for i in ids[:n_train]),
        sorted(int(i) for i in ids[n_train:n_train + n_val]),
        sorted(int(i) for i in ids[n_train + n_val:]),
    )


def assert_split(frame, train_ids, val_ids, test_ids):
    groups = {"train": set(train_ids), "validation": set(val_ids), "test": set(test_ids)}
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise AssertionError("Student ids overlap across splits")
    if set(frame["id"]) != set().union(*groups.values()):
        raise AssertionError("Split ids do not match the survey students")
    for name, group in groups.items():
        part = frame[frame["id"].isin(group)]
        if len(part) != 3 * len(group):
            raise AssertionError(f"{name} does not have three rows per student")
        if not part.groupby("id")["label"].nunique().eq(3).all():
            raise AssertionError(f"{name} has a student whose three sports are not intact")
    counts = frame[frame["id"].isin(groups["train"])]["label"].value_counts().to_dict()
    if len(set(counts.values())) != 1:
        raise AssertionError(f"Training labels are not balanced: {counts}")


def main():
    frame = pd.read_csv(CSV_PATH, keep_default_na=False)
    train_ids, val_ids, test_ids = student_split(frame)
    assert_split(frame, train_ids, val_ids, test_ids)
    payload = {
        "seed": SEED,
        "splitter": "numpy default_rng(311).permutation of id order, 60/20/20 by student",
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Wrote {SPLIT_PATH} "
        f"({len(train_ids)}/{len(val_ids)}/{len(test_ids)} students, "
        f"{3 * len(train_ids)} training rows)"
    )


if __name__ == "__main__":
    main()
