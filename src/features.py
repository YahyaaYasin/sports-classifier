"""Shared feature matrix for the sport classifier.

Fit medians, the scaler, multi-hot vocabularies, and TF-IDF on training rows
only. The decision tree and softmax regression consume this matrix. The neural
network uses its own encoder in network/pred.py, which pred.py must match.

Labels: Baseball=0, Basketball=1, Soccer=2.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

CLASS_NAMES = ("Baseball", "Basketball", "Soccer")
LABEL_TO_INT = {name: index for index, name in enumerate(CLASS_NAMES)}

MISSING = {"", "n/a", "na", "nan", "null", "-"}
LIKERT_MAP = {
    "strongly disagree": 1.0,
    "disagree": 2.0,
    "neutral": 3.0,
    "agree": 4.0,
    "strongly agree": 5.0,
}

# Column positions in the 12-question frame, after id and label are removed.
EASE_INDEX = 0
LIKERT_INDICES = (1, 2, 3)
MULTI_INDICES = (4, 5, 6)
TEXT_INDICES = (7, 8, 9, 10)
PAYMENT_INDEX = 11
SHORT_NAMES = (
    "ease",
    "strategy",
    "injury",
    "brilliance",
    "where",
    "seasons",
    "music",
    "food",
    "colour",
    "song",
    "feeling",
    "payment",
)
SCALED_NAMES = ("ease", "log_payment", "strategy", "injury", "brilliance")
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def clean(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip().lower()


def categories(value):
    s = clean(value)
    if s in MISSING:
        return ["[missing]"]
    parts = {clean(part) for part in s.split(",") if clean(part)}
    return sorted(parts) if parts else ["[missing]"]


def parse_payment(value):
    s = clean(value)
    if s in MISSING:
        return np.nan, "missing"
    if re.search(r"1 to 10 scale|order of magnitude|around 100s", s):
        return np.nan, "ambiguous"
    words = {"thirty dollars": 30, "twenty five dollars": 25, "forty five dollars": 45}
    if s in words:
        return float(words[s]), "written amount"
    s = re.sub(r"(?<=\d)[, ](?=\d{3}(?:\D|$))", "", s)
    pattern = r"\d+(?:\.\d+)?(?:k\b)?"
    tokens = list(re.finditer(pattern, s))

    def amount(token):
        text = token.group()
        return float(text[:-1]) * 1000 if text.endswith("k") else float(text)

    if len(tokens) == 1:
        return amount(tokens[0]), "single amount"
    if len(tokens) == 2:
        between = s[tokens[0].end() : tokens[1].start()]
        if re.fullmatch(r"\s*\$?\s*(?:-|–|—|to)\s*\$?\s*", between):
            return (amount(tokens[0]) + amount(tokens[1])) / 2, "range midpoint"
    if not tokens and (
        s in {"zero", "nothing", "none", "unwilling", "no willing.", "not willing", "not willing."}
        or re.search(r"not really willing|would not pay|wouldnt pay|zero\.|none i do", s)
    ):
        return 0.0, "explicit refusal / zero"
    return np.nan, "ambiguous / unparseable"


def feature_columns(frame):
    columns = [column for column in frame.columns if column not in ("id", "label")]
    if len(columns) != 12:
        raise ValueError(f"Expected 12 question columns, found {len(columns)}")
    return columns


def _parse_ease(value):
    text = clean(value)
    if text in MISSING:
        return np.nan
    try:
        number = float(text)
    except ValueError:
        return np.nan
    if number < 0 or number > 10:
        return np.nan
    return number


def _parse_likert(value):
    text = clean(value)
    if text in MISSING or text not in LIKERT_MAP:
        return np.nan
    return LIKERT_MAP[text]


def _multi_tokens(value):
    text = clean(value)
    if text in MISSING:
        return None
    return sorted({clean(part) for part in text.split(",") if clean(part)})


def _text_document(value):
    text = clean(value)
    if text in MISSING:
        return ""
    return text


def _tokenize(document):
    return TOKEN_RE.findall(document.lower())


def _median(values):
    usable = values[np.isfinite(values)]
    if usable.size == 0:
        raise ValueError("Cannot impute a column that is entirely missing")
    return float(np.median(usable))


def _fit_tfidf(documents):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 1),
        max_features=100,
        min_df=2,
        sublinear_tf=True,
        norm="l2",
    )
    try:
        vectorizer.fit(documents)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return {"terms": [], "idf": []}
    terms = [None] * len(vectorizer.vocabulary_)
    for term, index in vectorizer.vocabulary_.items():
        terms[index] = term
    idf = [float(value) for value in vectorizer.idf_]
    reference = vectorizer.transform(documents).toarray()
    mine = _apply_tfidf(documents, terms, idf)
    if not np.allclose(reference, mine, atol=1e-6):
        raise RuntimeError("TF-IDF transform does not match scikit-learn")
    return {"terms": terms, "idf": idf}


def _apply_tfidf(documents, terms, idf):
    if not terms:
        return np.zeros((len(documents), 0), dtype=np.float64)
    index = {term: position for position, term in enumerate(terms)}
    idf_array = np.asarray(idf, dtype=np.float64)
    matrix = np.zeros((len(documents), len(terms)), dtype=np.float64)
    for row, document in enumerate(documents):
        counts = Counter(_tokenize(document))
        for term, count in counts.items():
            position = index.get(term)
            if position is not None and count > 0:
                matrix[row, position] = (1.0 + np.log(count)) * idf_array[position]
        norm = np.linalg.norm(matrix[row])
        if norm > 0:
            matrix[row] /= norm
    return matrix


def _numeric_block(frame, columns):
    ease = np.array([_parse_ease(value) for value in frame[columns[EASE_INDEX]]], dtype=np.float64)
    payment_parsed = [parse_payment(value) for value in frame[columns[PAYMENT_INDEX]]]
    payment = np.array([value for value, _status in payment_parsed], dtype=np.float64)
    payment[payment < 0] = np.nan
    log_payment = np.log1p(payment)
    likert = np.column_stack([
        np.array([_parse_likert(value) for value in frame[columns[index]]], dtype=np.float64)
        for index in LIKERT_INDICES
    ])
    values = np.column_stack([ease, log_payment, likert])
    missing = ~np.isfinite(values)
    return values, missing


def _impute(values, missing, medians):
    imputed = values.copy()
    for column, name in enumerate(SCALED_NAMES):
        imputed[missing[:, column], column] = medians[name]
    return imputed


def _multi_hot(frame, columns, vocabularies):
    blocks = []
    names = []
    for index in MULTI_INDICES:
        name = SHORT_NAMES[index]
        vocabulary = vocabularies[name]
        width = len(vocabulary) + 1
        block = np.zeros((len(frame), width), dtype=np.float64)
        lookup = {token: position for position, token in enumerate(vocabulary)}
        for row, value in enumerate(frame[columns[index]]):
            tokens = _multi_tokens(value)
            if tokens is None:
                block[row, -1] = 1.0
                continue
            for token in tokens:
                position = lookup.get(token)
                if position is not None:
                    block[row, position] = 1.0
        blocks.append(block)
        names.extend([f"{name}={token}" for token in vocabulary])
        names.append(f"{name}=__missing__")
    return np.hstack(blocks), names


def _fit_vocabularies(frame, columns):
    vocabularies = {}
    for index in MULTI_INDICES:
        seen = set()
        for value in frame[columns[index]]:
            tokens = _multi_tokens(value)
            if tokens is not None:
                seen.update(tokens)
        vocabularies[SHORT_NAMES[index]] = sorted(seen)
    return vocabularies


def _text_block(frame, columns, tfidf_state):
    blocks = []
    names = []
    for index in TEXT_INDICES:
        name = SHORT_NAMES[index]
        documents = [_text_document(value) for value in frame[columns[index]]]
        field = tfidf_state[name]
        blocks.append(_apply_tfidf(documents, field["terms"], field["idf"]))
        names.extend([f"{name}={term}" for term in field["terms"]])
    return np.hstack(blocks), names


def _fit_text(frame, columns):
    state = {}
    for index in TEXT_INDICES:
        documents = [_text_document(value) for value in frame[columns[index]]]
        state[SHORT_NAMES[index]] = _fit_tfidf(documents)
    return state


def _feature_names(vocabularies, tfidf_state):
    names = [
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
    for index in MULTI_INDICES:
        name = SHORT_NAMES[index]
        names.extend([f"{name}={token}" for token in vocabularies[name]])
        names.append(f"{name}=__missing__")
    for index in TEXT_INDICES:
        name = SHORT_NAMES[index]
        names.extend([f"{name}={term}" for term in tfidf_state[name]["terms"]])
    return names


def _scale(imputed, mean, scale):
    return (imputed - mean) / scale


def fit_state(train_frame):
    """Learn preprocessing parameters from training rows only."""
    columns = feature_columns(train_frame)
    values, missing = _numeric_block(train_frame, columns)
    medians = {
        name: _median(values[:, column]) for column, name in enumerate(SCALED_NAMES)
    }
    imputed = _impute(values, missing, medians)
    mean = imputed.mean(axis=0)
    spread = imputed.std(axis=0)
    spread[spread == 0] = 1.0
    vocabularies = _fit_vocabularies(train_frame, columns)
    tfidf_state = _fit_text(train_frame, columns)
    return {
        "medians": medians,
        "scaler_mean": [float(value) for value in mean],
        "scaler_scale": [float(value) for value in spread],
        "multi_hot": vocabularies,
        "tfidf": tfidf_state,
        "feature_names": _feature_names(vocabularies, tfidf_state),
        "questions": list(columns),
    }


def transform(frame, state):
    """Apply a previously fit state. Does not look at this frame's labels."""
    columns = feature_columns(frame)
    if list(columns) != list(state["questions"]):
        raise ValueError("Question columns do not match the fitted state")
    values, missing = _numeric_block(frame, columns)
    imputed = _impute(values, missing, state["medians"])
    scaled = _scale(
        imputed,
        np.asarray(state["scaler_mean"], dtype=np.float64),
        np.asarray(state["scaler_scale"], dtype=np.float64),
    )
    flags = missing.astype(np.float64)
    multi, _multi_names = _multi_hot(frame, columns, state["multi_hot"])
    text, _text_names = _text_block(frame, columns, state["tfidf"])
    matrix = np.hstack([
        scaled[:, [0, 1]],
        flags[:, [0, 1]],
        scaled[:, [2, 3, 4]],
        flags[:, [2, 3, 4]],
        multi,
        text,
    ])
    if matrix.shape[1] != len(state["feature_names"]):
        raise RuntimeError(
            f"Matrix width {matrix.shape[1]} does not match "
            f"{len(state['feature_names'])} feature names"
        )
    return matrix.astype(np.float64, copy=False)


def encode_labels(frame):
    if "label" not in frame.columns:
        return None
    unknown = sorted(set(frame["label"]) - set(LABEL_TO_INT))
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    return frame["label"].map(LABEL_TO_INT).to_numpy(dtype=np.int64)


def fit_transform(train_frame, frame):
    """Fit on train_frame and transform frame.

    Returns the matrix, an int64 label vector (or None when frame has no
    label column), and the state dict.
    """
    state = fit_state(train_frame)
    return transform(frame, state), encode_labels(frame), state


def save_state(state, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")


def load_state(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
