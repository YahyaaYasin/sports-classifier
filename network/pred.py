"""CSC311 sport classifier inference. Requires only Python, NumPy and pandas.

Submit this file together with model_params.npz in the same directory.
Training, vocabulary fitting, and model selection are implemented in train.py.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

EASE = "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy."
LIKERT = [
    "Success in this sport depends heavily on strategy and planning.",
    "Players must be comfortable with a high risk of injury.",
    "Individual brilliance can outweigh teamwork in this sport.",
]
VENUE = "Where might you play this sport?"
SEASON = "During which seasons would you be most likely to play this sport recreationally in Toronto?"
MUSIC = "What types of music do you most associate with this sport?"
FOOD = "What foods and drinks do you associate with watching this sport in the place or culture you know best?"
COLOUR = "What colour do you associate with this sport?"
SONG = "Which song do you associate with this sport?"
FEEL = "How do you feel when you watch this sport?"
PRICE = "How much would you be willing to pay for a decent seat at a professional competition of this sport?"

MULTI = {
    VENUE: ["Indoor facility", "Outdoor public space", "School or university facility",
            "Community recreation facility", "Private sports facility", "At home or nearby", "Others"],
    SEASON: ["Winter", "Spring", "Summer", "Fall"],
    MUSIC: ["Pop", "Rock", "Hip-hop or rap", "Electronic or dance", "Country", "Latin",
            "Classical or jazz", "Folk or traditional", "Other", "No particular type"],
}
TEXT_SPECS = [(FOOD, "word", 300), (COLOUR, "word", 160),
              (SONG, "word", 320), (FEEL, "word", 230),
              (PRICE, "word", 90),
              (FOOD, "char", 250), (COLOUR, "char", 180), (SONG, "char", 300)]
CLASSES = ["Baseball", "Basketball", "Soccer"]
MISSING = {"", "nan", "n/a", "na", "null", "-", "none", "no answer", "not applicable"}

# The twelve question columns, in the order they appear in the CSV. Used as a
# fallback when a header is not spelled exactly as it was in the training file.
ORDERED = [EASE, *LIKERT, VENUE, SEASON, MUSIC, FOOD, COLOUR, SONG, FEEL, PRICE]


def clean(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.lower() in MISSING else value


def price_number(value):
    s = clean(value).lower().replace(",", "")
    if not s:
        return np.nan
    if any(phrase in s for phrase in ("nothing", "would not pay", "wouldn't pay", "don't pay", "free")):
        return 0.0
    numbers = [float(x) for x in re.findall(r"(?<![a-z\d])\d+(?:\.\d+)?(?![a-z\d])", s)]
    numbers = [x for x in numbers if 0 <= x <= 10000]
    if not numbers:
        return np.nan
    return float(np.mean(numbers[:2])) if len(numbers) > 1 else numbers[0]


def terms(value, kind):
    s = clean(value).lower()
    words = re.findall(r"[a-z0-9]+", s)
    if kind == "word":
        return words + [a + "_" + b for a, b in zip(words, words[1:])]
    s = " " + " ".join(words) + " "
    return [s[i:i+n] for n in (3, 4) for i in range(max(0, len(s)-n+1))]


def column(df, name):
    if name in df:
        return df[name].tolist()
    # The header is spelled differently (extra whitespace, a changed character).
    # Fall back to position among the question columns, which is fixed.
    others = [c for c in df.columns if c not in ("id", "label")]
    if len(others) == len(ORDERED):
        return df[others[ORDERED.index(name)]].tolist()
    raise ValueError("Required CSV column missing: " + name)


class FeatureEncoder:
    """Fit medians, vocabulary and smooth IDF on TRAINING rows only."""

    def __init__(self, state=None):
        self.state = state

    def fit(self, df):
        ease = pd.to_numeric(pd.Series(column(df, EASE)), errors="coerce").to_numpy(dtype=float, copy=True)
        ease[(ease < 0) | (ease > 10)] = np.nan
        price = np.asarray([price_number(v) for v in column(df, PRICE)])
        medians = [float(np.nanmedian(x)) if np.isfinite(x).any() else 0.0 for x in (ease, price)]
        specs = []
        for field, kind, max_features in TEXT_SPECS:
            docs = [terms(v, kind) for v in column(df, field)]
            dfreq = Counter(t for doc in docs for t in set(doc))
            counts = Counter(t for doc in docs for t in doc)
            candidates = [t for t, n in dfreq.items() if n >= 2]
            candidates.sort(key=lambda t: (-dfreq[t], -counts[t], t))
            vocab = candidates[:max_features]
            idf = [float(np.log((1 + len(df)) / (1 + dfreq[t])) + 1) for t in vocab]
            specs.append({"field": field, "kind": kind, "vocab": vocab, "idf": idf})
        self.state = {"medians": medians, "specs": specs, "classes": CLASSES}
        return self

    def transform(self, df):
        if self.state is None:
            raise ValueError("Fit the encoder first")
        n = len(df)
        columns = []
        ease = pd.to_numeric(pd.Series(column(df, EASE)), errors="coerce").to_numpy(dtype=float, copy=True)
        ease[(ease < 0) | (ease > 10)] = np.nan
        price = np.asarray([price_number(v) for v in column(df, PRICE)], dtype=float)
        for x, median, scale, log_scale in (
            (ease, self.state["medians"][0], 10.0, False),
            (price, self.state["medians"][1], np.log1p(1000.0), True),
        ):
            absent = ~np.isfinite(x)
            x = np.where(absent, median, np.maximum(x, 0))
            x = np.log1p(x) if log_scale else x
            columns.extend([np.clip(x / scale, 0, 1).reshape(-1, 1).astype(np.float32),
                            absent.astype(np.float32).reshape(-1, 1)])
        choices = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
        for field in LIKERT:
            vals = [clean(v).lower() for v in column(df, field)]
            columns.append(np.asarray([[float(v == choice.lower()) for choice in choices] +
                                       [float(v not in {c.lower() for c in choices})] for v in vals], dtype=np.float32))
        for field, options in MULTI.items():
            values = [set(x.strip().lower() for x in clean(v).split(",") if x.strip()) for v in column(df, field)]
            columns.append(np.asarray([[float(choice.lower() in v) for choice in options] +
                                       [float(len(v) == 0)] for v in values], dtype=np.float32))
        for spec in self.state["specs"]:
            vocab = {t: j for j, t in enumerate(spec["vocab"])}
            idf = np.asarray(spec["idf"], dtype=np.float32)
            x = np.zeros((n, len(vocab)), dtype=np.float32)
            for i, value in enumerate(column(df, spec["field"])):
                for token, count in Counter(terms(value, spec["kind"])).items():
                    j = vocab.get(token)
                    if j is not None:
                        x[i, j] = count
            x *= idf
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            x /= np.maximum(norms, 1e-12)
            columns.append(x)
        return np.concatenate(columns, axis=1)


def forward(x, weights):
    for i in range(len(weights) - 1):
        x = np.maximum(x @ weights[i][0] + weights[i][1], 0)
    return x @ weights[-1][0] + weights[-1][1]


def predict_all(filename):
    """Return one of Baseball, Basketball, Soccer for each input CSV row."""
    df = pd.read_csv(filename)
    if len(df) == 0:
        return []
    with np.load(Path(__file__).resolve().with_name("model_params.npz"), allow_pickle=False) as model:
        state = json.loads(str(model["encoder"].item()))
        layers = int(model["layers"].item())
        weights = [(model[f"W{i}"], model[f"b{i}"]) for i in range(layers)]
    x = FeatureEncoder(state).transform(df)
    return [state["classes"][i] for i in np.argmax(forward(x, weights), axis=1)]


if __name__ == "__main__":
    import sys

    filename = sys.argv[1] if len(sys.argv) > 1 else "csc311_project_training_202609.csv"
    df = pd.read_csv(filename)
    predictions = predict_all(filename)

    for i, prediction in enumerate(predictions[:10]):
        target = df.iloc[i]["label"] if "label" in df.columns else "(not provided)"
        print(f"Row {i + 1}: prediction={prediction}, target={target}")
