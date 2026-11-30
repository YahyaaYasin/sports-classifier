"""Extract the survey CSV and write the seed-311 student split."""

from __future__ import annotations

import base64
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
NOTEBOOK = REPO / "project_proposal" / "code" / "data_preprocessing.ipynb"
CODE_ZIP = REPO / "project_proposal" / "code.zip"
CSV_PATH = ROOT / "data" / "responses.csv"
SPLIT_PATH = ROOT / "splits" / "split_ids.json"
SEED = 311


def notebook_text():
    if NOTEBOOK.exists():
        return NOTEBOOK.read_text()
    if not CODE_ZIP.exists():
        raise FileNotFoundError(f"Neither {NOTEBOOK} nor {CODE_ZIP} exists")
    with zipfile.ZipFile(CODE_ZIP) as archive:
        return archive.read("data_preprocessing.ipynb").decode("utf-8")


def extract_csv():
    notebook = json.loads(notebook_text())
    source = "".join(notebook["cells"][1]["source"])
    match = re.search(r"EMBEDDED_CSV = '([^']+)'", source)
    if match is None:
        raise RuntimeError(f"No embedded CSV in {NOTEBOOK}")
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    CSV_PATH.write_bytes(base64.b64decode(match.group(1)))


def load_responses():
    return pd.read_csv(CSV_PATH, keep_default_na=False)


def student_split(ids):
    ordered = np.array(sorted(pd.unique(ids)))
    train_ids, remaining_ids = train_test_split(ordered, test_size=0.4, random_state=SEED)
    val_ids, test_ids = train_test_split(remaining_ids, test_size=0.5, random_state=SEED)
    return tuple(sorted(int(value) for value in split) for split in (train_ids, val_ids, test_ids))


def assert_split(frame, train_ids, val_ids, test_ids):
    groups = {"train": set(train_ids), "validation": set(val_ids), "test": set(test_ids)}
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise AssertionError("Student ids overlap across splits")
    if tuple(len(group) for group in groups.values()) != (174, 58, 58):
        raise AssertionError(f"Unexpected student counts: {[len(group) for group in groups.values()]}")
    if set(frame["id"]) != set().union(*groups.values()):
        raise AssertionError("Split ids do not match the survey students")
    for name, group in groups.items():
        part = frame[frame["id"].isin(group)]
        if len(part) != 3 * len(group):
            raise AssertionError(f"{name} does not have three rows per student")
        sizes = part.groupby("id").size()
        sports = part.groupby("id")["label"].nunique()
        if not sizes.eq(3).all() or not sports.eq(3).all():
            raise AssertionError(f"{name} has a student whose three sports are not intact")
    train = frame[frame["id"].isin(groups["train"])]
    counts = train["label"].value_counts().to_dict()
    if counts != {"Baseball": 174, "Basketball": 174, "Soccer": 174}:
        raise AssertionError(f"Training labels are not balanced: {counts}")


def write_split(frame):
    train_ids, val_ids, test_ids = student_split(frame["id"])
    assert_split(frame, train_ids, val_ids, test_ids)
    payload = {
        "seed": SEED,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main():
    extract_csv()
    frame = load_responses()
    payload = write_split(frame)
    print(
        f"Wrote {CSV_PATH} ({len(frame)} rows) and {SPLIT_PATH} "
        f"({len(payload['train_ids'])}/{len(payload['val_ids'])}/{len(payload['test_ids'])} students)"
    )


if __name__ == "__main__":
    main()
