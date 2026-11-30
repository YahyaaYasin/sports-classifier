# Sport Classifier from Survey Responses

A machine learning project that predicts which sport (**Baseball**, **Basketball**, or **Soccer**) a survey response describes, using a mix of numeric ratings, multiple-choice answers, and free text. Three model families were built and tuned under one leak-free evaluation protocol. The final model is a small neural network written from scratch in NumPy, which reached **92% accuracy** on held-out students.

Built for CSC311 (Introduction to Machine Learning) at the University of Toronto, Fall 2026, by a team of three.

| Model | Cross-validated macro-F1 (sd) | Validation macro-F1 | Parameters |
|---|---|---|---|
| **Neural network (final)** | **0.915** (0.038) | **0.897** | 61,219 |
| Softmax regression | 0.889 (0.027) | 0.890 | 1,158 |
| Decision tree | 0.823 (0.027) | 0.788 | 47 nodes |

Final model on 58 held-out test students: **accuracy 0.920, macro-F1 0.919**.

> **About the data.** The dataset is survey responses from students in the course and is not public, so it is not in this repository. Everything else is: the full pipeline, the trained model, every result file, and a small synthetic sample in the same format so the model can be run. See [Data and privacy](#data-and-privacy).

---

## Contents

1. [The problem](#the-problem)
2. [Quick start](#quick-start)
3. [The data](#the-data)
4. [How it works](#how-it-works)
5. [Results](#results)
6. [Repository layout](#repository-layout)
7. [Reproducing the results](#reproducing-the-results)
8. [Design decisions and lessons](#design-decisions-and-lessons)
9. [Data and privacy](#data-and-privacy)
10. [Team and credits](#team-and-credits)

---

## The problem

Each student answered the same 12 questions three times, once about Baseball, once about Basketball, and once about Soccer. For example: *How easy is this sport to start? Which seasons would you play it in? What colour, food, and song do you associate with it? How much would you pay for a seat?* The task is to read one set of answers and predict which sport it is about.

What makes it interesting:

- **Mixed input types.** One 0–10 rating, three agree/disagree (Likert) questions, three multi-select questions, four free-text questions, and a price question answered in free text ("$50-$100", "200 CAD", "not willing", "1k").
- **Small data.** 870 rows from 290 students. After encoding the text there are more features (1,843) than training rows (522), so overfitting is the central risk.
- **Correlated rows.** Every student contributes three rows. If one of a student's rows is in training and another in evaluation, the model can recognise the person's answering style instead of learning the sport, and the score looks better than it is.
- **Strict deployment rules.** The prediction script may use only Python's standard library, NumPy, and pandas: no scikit-learn, PyTorch, or TensorFlow. It must fit in 10 MB and predict about 60 rows in under a minute. So the final model had to be implemented and served without ML libraries.
- **Unseen test set.** The course graded predictions on a hidden test set written by TAs and instructors, so the model had to generalise beyond the students it was trained on.

## Quick start

Requires Python 3.10 or later.

```bash
git clone <this-repo-url>
cd csc311-sport-classifier
pip install numpy pandas

cd network
python pred.py ../data/sample_synthetic.csv
```

From Python:

```python
import sys
sys.path.insert(0, "network")
import pred

pred.predict_all("data/sample_synthetic.csv")
# ['Baseball', 'Basketball', 'Soccer', 'Baseball', 'Basketball', 'Soccer']
```

`predict_all(filename)` takes a CSV with the 12 survey questions as columns (`id` and `label` columns are optional) and returns one sport name per row. It loads the trained weights from `network/model_params.npz`. The six rows in `data/sample_synthetic.csv` are made up for this demo; they are not real responses.

## The data

870 rows, 290 students, 3 rows per student, classes perfectly balanced (290 of each sport). The 12 inputs:

| Question | Type | How it is encoded |
|---|---|---|
| Ease of starting the sport (0–10) | numeric | scaled to 0–1, median-imputed, plus a missing flag |
| Strategy matters; injury risk; individual brilliance beats teamwork | Likert (5 levels) | one-hot, plus a missing/other column |
| Where you'd play; which seasons; what music | multi-select | one indicator per option, plus a missing column |
| Associated food; colour; song; feeling | free text | TF-IDF on words and word pairs; character 3–4-grams for food, colour, song |
| Price you'd pay for a seat | free text with numbers | parsed to a number, `log(1 + x)`, scaled, plus a missing flag; also TF-IDF on its words |

The full column list and the sample format are in [`data/README.md`](data/README.md).

## How it works

```
responses.csv
   │
   ├─ split by student (seed 311): 174 train / 58 validation / 58 test students
   │
   ├─ exploration (training students only) ──► exploration/*.csv
   │
   ├─ feature encoder, fit on training rows only
   │     numeric: impute, log, scale, missing flags
   │     categorical: one-hot / multi-hot
   │     text: TF-IDF words + character n-grams  (≈1,843 columns)
   │
   ├─ tune three model families
   │     decision tree      ─┐
   │     softmax regression ─┼─ 5-fold cross-validation grouped by student
   │     neural network     ─┘  (network also searched on the validation students)
   │
   ├─ compare on cross-validated macro-F1, confirm on validation
   │
   ├─ score the chosen network once on the 58 test students   ──► 0.920 accuracy
   │
   └─ refit on all 290 students, export weights ──► network/model_params.npz
                                                   network/pred.py (NumPy + pandas only)
```

### 1. Splitting without leakage

Students, not rows, are split: 60% / 20% / 20% (174 / 58 / 58 students) with a fixed seed. All three of a student's rows land in the same split. The test students are locked away until the very end and used once.

### 2. Data exploration (training students only)

Exploration was done on the 174 training students only, so nothing about the validation or test students influenced the design. Findings that shaped the models:

- **Ease separates Baseball.** Mean ease is 4.05 for Baseball against 6.15 for Basketball and 6.26 for Soccer.
- **Some options are strong one-sport signals.** Winter is picked for 58.6% of Basketball rows but about 5% of the others; Latin music for 43.1% of Soccer rows and no Basketball rows.
- **Free text is very informative.** "Hot dog" for Baseball, "orange" for Basketball, "Waka Waka" for Soccer. Spelling varies a lot ("hotdog", "hot dogs", "waka waka by shakira"), which motivated character n-grams.
- **Missing answers carry signal.** Song is blank far more often for Baseball and Basketball than for Soccer (chi-square p ≈ 0.0008). A blank answer becomes an all-zero text vector, which the models can use.
- **Prices are messy and skewed.** Of 466 parsed prices the median is $100, and 52 are above the outlier fence of $425 (up to $10,000). They were kept as plausible answers and log-transformed, which brings skewness from about 10.9 to −1.1.

The aggregate tables are in [`exploration/`](exploration/).

### 3. Three model families

All three were tuned with the same rigour before any comparison. Tuning only the eventual winner is a common way to get an unfair comparison.

**Decision tree** (scikit-learn). Suited to threshold rules like "low ease → Baseball" and feature interactions. Grid: depth 2–8 (extended to 10 and 12 when the best was at the edge), minimum split 2–20, minimum leaf 5–20. Ranges were tied to the data size: with about 418 rows per training fold and log₂(522) ≈ 9, deeper trees could memorise individual rows. Best: depth 8, 47 nodes.

**Softmax regression** (written in NumPy). Suited to many weak, mostly independent signals (seasons, music, individual words). Mini-batch SGD with a decaying learning rate, L2 penalty, and early stopping on the held-out fold. Grid: 3 learning rates × 4 L2 strengths. Both best values were on the grid edge, so the search was extended in both directions; neither extension was adopted, and the reasons are documented (a very high learning rate looked good in cross-validation but was unstable when retrained for a fixed number of epochs).

**Neural network** (written in NumPy). A multilayer perceptron can combine weak signals into interactions that softmax cannot represent. ReLU hidden layers, cross-entropy loss, AdamW (Adam with decoupled weight decay), dropout, and early stopping. Full factorial grid over architecture (16-16, 32-32-32, 64-64-64), dropout (0.2, 0.4), learning rate (0.0005–0.005), and batch size (32, 64), plus deeper exploratory designs: 55 configurations in total. Because every network has more parameters than training rows, a rule fixed in advance picked **the smallest network within 0.01 macro-F1 of the best**. Chosen: three hidden layers of 32, dropout 0.2, learning rate 0.001, batch size 32, 61,219 parameters.

### 4. A fair comparison

The network's search originally used the validation students for early stopping and selection, which gives it an advantage the tree and softmax did not have. To level the field, the full 55-configuration search was repeated under the **same 5-fold grouped cross-validation** used for the other two models, with the encoder refit inside every fold ([`src/cv_network.py`](src/cv_network.py)). The network still came out on top.

### 5. Metrics

- **Macro-F1** is the selection metric. It averages the F1 score of each sport equally, so a model that is strong on two sports and weak on the third cannot hide behind a good average.
- **Accuracy** is reported alongside it.
- **Confusion matrices** show which sports get mixed up.

### 6. Deployment without ML libraries

The final network's weights and the fitted encoder (vocabularies, IDF values, medians) are saved to `model_params.npz`. [`network/pred.py`](network/pred.py) rebuilds the features and runs the forward pass with NumPy alone. The whole prediction package is about 260 KB and predicts 60 rows in around 0.01 seconds.

## Results

| Model | Parameters | Cross-validated macro-F1 (sd) | Validation macro-F1 | Validation accuracy |
|---|---|---|---|---|
| **Neural network** | 61,219 | **0.915** (0.038) | **0.897** | 0.897 |
| Softmax regression | 1,158 | 0.889 (0.027) | 0.890 | 0.891 |
| Decision tree | 47 nodes | 0.823 (0.027) | 0.788 | 0.787 |

**Held-out test (58 students, 174 rows), used once:** accuracy 0.920, macro-F1 0.919. Per-sport F1: Baseball 0.939, Basketball 0.917, Soccer 0.903.

| True \ predicted | Baseball | Basketball | Soccer |
|---|---|---|---|
| **Baseball** | 54 | 1 | 3 |
| **Basketball** | 2 | 55 | 1 |
| **Soccer** | 1 | 6 | 51 |

**Error analysis.** 14 of 174 test rows are wrong; the largest single error is Soccer predicted as Basketball (6 rows). That matches the exploration: both sports have high ease ratings and share "excited" as the most common feeling, so a generic answer leaves little to separate them. Baseball, with its distinctive ease, song, and food answers, is the easiest class. Interestingly, the tree and softmax confuse Baseball and Soccer most, so it is the network whose mistakes line up with what the exploration predicted.

**Why the network won.** The signal in this survey is spread across many weak answers. A hidden layer can combine them ("indoor + winter + orange") without those combinations being written by hand, while the small-network rule, dropout, weight decay, and early stopping keep it from memorising 522 rows. The tree is held back by splitting on one feature at a time, which is inefficient for hundreds of weak text features.

After evaluation, the chosen configuration was refit on all 290 students for the same number of epochs; that refit is the model in `network/model_params.npz`.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                 column list and expected format (real data not included)
│   └── sample_synthetic.csv      6 made-up rows for running the model
├── network/                      the final model
│   ├── pred.py                   inference: NumPy + pandas only
│   ├── model_params.npz          trained weights + fitted encoder
│   ├── train.py                  split, encoder, MLP + AdamW, 55-config search, export
│   ├── metrics.json              every configuration's scores, selection, test result
│   └── CSC311_neural_network.ipynb   exploration plots and the training run
├── src/                          shared pipeline, tree, softmax, fair comparison
│   ├── freeze_split_rng.py       student-level split (60/20/20, seed 311)
│   ├── features.py               feature encoder used by the tree and softmax
│   ├── explore.py                data exploration on training students
│   ├── folds.py                  grouped 5-fold CV and metrics
│   ├── train_tree.py             decision tree grid search
│   ├── softmax.py                softmax regression in NumPy
│   ├── train_softmax.py          softmax grid search and edge checks
│   ├── cv_network.py             network search repeated under the same CV
│   ├── check_*.py                consistency and reproduction checks
│   └── (mlp.py, train_mlp.py, pick_winner.py, score_test.py, final_refit.py,
│        freeze_split.py, build_code_zip.py: an earlier candidate network and
│        tooling, kept as a record of the work)
├── results/                      grid searches and CV results for each model
└── exploration/                  aggregate tables from the data exploration
```

## Reproducing the results

The original dataset is not public. With the course CSV (or any file with the same columns):

```bash
pip install -r requirements.txt
cp /path/to/responses.csv data/responses.csv

python src/freeze_split_rng.py     # writes splits/split_ids.json
python src/explore.py              # writes exploration/
python src/train_tree.py           # writes results/decision_tree_*
python src/train_softmax.py        # writes results/softmax_*
python network/train.py --data data/responses.csv --output-dir network
python src/cv_network.py           # writes results/nn_cv_results.json
```

Seeds are fixed (311 for the split, 42 for network training), so the same data gives the same numbers.

## Design decisions and lessons

- **Split by person, not by row.** With three rows per student, a row-level split leaks each student's answering style into evaluation. Grouping by student applies to the train/validation/test split and to every cross-validation fold.
- **Fit preprocessing inside each fold.** Medians, scalers, vocabularies, and IDF values are learned parameters. Fitting them on held-out rows leaks information, so the encoder is refit on the training part of every fold.
- **Lock the test set.** It was used exactly once, after the model and all its settings were fixed. Every other decision used cross-validation or validation.
- **Tune every family before comparing.** Each model got a documented grid with ranges tied to the data size. When the best value sat on the edge of a grid, the grid was extended and the result reported, even when the extension was not adopted.
- **Prefer the smaller model on a near-tie.** With more parameters than training rows, the selection rule picks the fewest parameters within 0.01 macro-F1 of the best, and that rule was fixed before the search.
- **Make comparisons on equal footing.** The network's validation-based search gave it an edge, so it was re-run under the same cross-validation as the others.
- **Build for the deployment constraint.** Writing the models in NumPy meant the saved weights are exactly what the dependency-free prediction script runs.

## Data and privacy

The training data is survey responses from students in the course. It is not included and should not be added:

- No raw responses, no student ids, and no train/validation/test id lists are in this repository.
- `exploration/` holds only aggregate counts and statistics. Free-text answers appear only if at least three students gave them (for example "hot dogs" or "waka waka").
- The vocabulary in `model_params.npz` contains only words and character fragments that appear in at least two answers (foods, colours, song words, numbers), so it identifies no one.
- `data/sample_synthetic.csv` is invented.

`.gitignore` excludes `data/*.csv` (except the synthetic sample) and `splits/` so the real data cannot be committed by accident.

## Team and credits

CSC311, University of Toronto, Fall 2026, group project by **Yahyaa Yasin**, **Kate Shen**, and **Billy Chen**.

- **Yahyaa Yasin:** data pipeline (student-level split, price parsing, feature encoding, TF-IDF), data exploration, the grouped cross-validation and macro-F1 evaluation protocol, the decision tree and softmax regression, an early NumPy neural network, and the result checks.
- **Kate Shen:** the final neural network and its search, unifying the models onto one split, re-tuning for a fair comparison, cross-validating the network, and much of the report.
- **Billy Chen:** report.

Course: CSC311 Introduction to Machine Learning, instructors Alice Gao and Marina Tawfik.

References: scikit-learn (Pedregosa et al., 2011); NumPy (Harris et al., 2020); pandas (McKinney, 2010); Adam (Kingma and Ba, 2015); AdamW (Loshchilov and Hutter, 2019); dropout (Srivastava et al., 2014).
