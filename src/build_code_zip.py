"""Build project_report/code.zip: every script in src/ plus a short README.

The survey data, notebooks, results, and model artifacts are not included.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
NETWORK = SRC.parent / "network"
ZIP_PATH = SRC.parent / "code.zip"
FIXED_TIME = (2026, 11, 29, 0, 0, 0)

README = """# CSC311 Fall 2026, group 65190: code

Python 3 with numpy and pandas; the tree and softmax scripts also use
scikit-learn. The survey data is not included.

The submitted model is the neural network in network/. Its prediction script
(network/pred.py with model_params.npz) is submitted separately as pred.py.

## Split

All three models and the report's data exploration use one student-level split:
the unique ids permuted with numpy default_rng(311) and cut 60/20/20, giving
174 / 58 / 58 students. src/freeze_split_rng.py writes it to
splits/split_ids.json, and network/train.py reproduces the same split directly.

## Run order, from the folder that contains src/

1. src/freeze_split_rng.py  the student split used by everything below
2. src/check_features.py    checks on the shared feature matrix (features.py)
3. src/explore.py           data exploration on the training students only
4. src/train_tree.py        decision tree grid (scikit-learn)
5. src/train_softmax.py     softmax regression grid (numpy, softmax.py)
6. network/train.py         the neural network: search, selection, held-out test
                            score, and the exported model_params.npz
7. src/cv_network.py        repeats the network search under the same grouped
                            folds as steps 4-5, so the three families are
                            compared on a measurement none was tuned against

folds.py holds the grouped folds and metrics shared by the tree and softmax.
build_code_zip.py builds this archive.

## Superseded scripts, kept as a record of the work

src/mlp.py, src/train_mlp.py, src/pick_winner.py, src/score_test.py,
src/final_refit.py and src/check_pred.py belong to an earlier numpy network that
was a candidate for the final model. It was not chosen, and those scripts are not
on the path to the submitted model. src/freeze_split.py wrote the earlier
scikit-learn train_test_split version of the split; it is superseded by
freeze_split_rng.py.
"""


def entry(name):
    info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def main():
    scripts = sorted(SRC.glob("*.py"))
    # The network that produced the submitted model, including its notebook.
    network = sorted(NETWORK.glob("*.py")) + sorted(NETWORK.glob("*.ipynb"))
    assert network, f"No network sources found in {NETWORK}"
    with zipfile.ZipFile(ZIP_PATH, "w") as archive:
        archive.writestr(entry("README.md"), README)
        for path in scripts:
            archive.writestr(entry(f"src/{path.name}"), path.read_bytes())
        for path in network:
            archive.writestr(entry(f"network/{path.name}"), path.read_bytes())

    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = archive.namelist()
    bad = [n for n in names if n.endswith((".csv", ".json", ".pyc")) or n.startswith("data/")]
    assert not bad, f"code.zip contains files that must stay out: {bad}"
    assert len(names) == len(scripts) + len(network) + 1
    for name in names:
        print(name)
    print(f"Wrote {ZIP_PATH} ({ZIP_PATH.stat().st_size} bytes, {len(names)} files)")


if __name__ == "__main__":
    main()
