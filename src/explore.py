"""Training-split exploration tables.

Every summary refuses a frame that contains a student outside train_ids.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import freeze_split

OUT = freeze_split.ROOT / "exploration"
SPORTS = list(features.CLASS_NAMES)
TEXT_FEATURES = ("food", "colour", "song", "feeling")
LIKERT_FEATURES = ("strategy", "injury", "brilliance")
RATE_OPTIONS = (
    ("seasons", "winter"),
    ("seasons", "summer"),
    ("music", "latin"),
    ("where", "indoor facility"),
)


def require_train_only(frame, train_ids):
    extra = set(frame["id"].unique()) - set(train_ids)
    if extra:
        raise SystemExit(f"Refusing to summarize {len(extra)} ids outside the training split")
    missing = set(train_ids) - set(frame["id"].unique())
    if missing:
        raise SystemExit(f"Training frame is missing {len(missing)} training ids")


def write_csv(frame, name):
    path = OUT / name
    frame.to_csv(path, index=False)
    return path


def class_counts(frame):
    counts = frame["label"].value_counts().reindex(SPORTS)
    return pd.DataFrame({"sport": counts.index, "rows": counts.to_numpy()})


def missing_blank(series):
    return series.map(lambda value: features.clean(value) in features.MISSING)


def ease_table(frame, columns):
    rows = []
    values = frame[columns[features.EASE_INDEX]].map(features._parse_ease)
    for sport in SPORTS:
        part = values[frame["label"] == sport]
        usable = part[np.isfinite(part.to_numpy(dtype=float))]
        rows.append({
            "sport": sport,
            "n": int(usable.shape[0]),
            "n_missing": int((~np.isfinite(part.to_numpy(dtype=float))).sum()),
            "mean": float(usable.mean()),
            "median": float(usable.median()),
        })
    return pd.DataFrame(rows)


def likert_table(frame, columns):
    rows = []
    for index, name in zip(features.LIKERT_INDICES, LIKERT_FEATURES):
        series = frame[columns[index]].map(features.clean)
        for sport in SPORTS:
            part = series[frame["label"] == sport]
            for phrase, score in features.LIKERT_MAP.items():
                rows.append({
                    "feature": name,
                    "sport": sport,
                    "answer": phrase,
                    "score": score,
                    "count": int((part == phrase).sum()),
                })
            rows.append({
                "feature": name,
                "sport": sport,
                "answer": "[missing]",
                "score": np.nan,
                "count": int(part.isin(features.MISSING).sum()),
            })
            rows.append({
                "feature": name,
                "sport": sport,
                "answer": "[unmapped]",
                "score": np.nan,
                "count": int((~part.isin(features.MISSING) & ~part.isin(features.LIKERT_MAP)).sum()),
            })
    return pd.DataFrame(rows)


def multiselect_tables(frame, columns):
    counts = []
    rates = []
    for index in features.MULTI_INDICES:
        name = features.SHORT_NAMES[index]
        tokens = frame[columns[index]].map(features._multi_tokens)
        for sport in SPORTS:
            sport_tokens = tokens[frame["label"] == sport]
            n_sport = int(sport_tokens.shape[0])
            tally = {}
            n_missing = 0
            for row_tokens in sport_tokens:
                if row_tokens is None:
                    n_missing += 1
                    continue
                for token in row_tokens:
                    tally[token] = tally.get(token, 0) + 1
            for token, count in sorted(tally.items()):
                counts.append({
                    "feature": name,
                    "sport": sport,
                    "option": token,
                    "count": count,
                    "n_sport": n_sport,
                    "rate": count / n_sport,
                })
            counts.append({
                "feature": name,
                "sport": sport,
                "option": "__missing__",
                "count": n_missing,
                "n_sport": n_sport,
                "rate": n_missing / n_sport,
            })
    count_frame = pd.DataFrame(counts)
    for feature, option in RATE_OPTIONS:
        known = set(count_frame.loc[count_frame["feature"] == feature, "option"])
        if option not in known:
            raise SystemExit(
                f"Option {feature}={option} was not found. Known options: {sorted(known)}"
            )
        for sport in SPORTS:
            hit = count_frame[
                (count_frame["feature"] == feature)
                & (count_frame["sport"] == sport)
                & (count_frame["option"] == option)
            ]
            if hit.empty:
                n_sport = int(count_frame.loc[
                    (count_frame["feature"] == feature) & (count_frame["sport"] == sport),
                    "n_sport",
                ].iloc[0])
                count_frame = pd.concat([
                    count_frame,
                    pd.DataFrame([{
                        "feature": feature,
                        "sport": sport,
                        "option": option,
                        "count": 0,
                        "n_sport": n_sport,
                        "rate": 0.0,
                    }]),
                ], ignore_index=True)
        rates.append(count_frame[
            (count_frame["feature"] == feature) & (count_frame["option"] == option)
        ])
    return count_frame, pd.concat(rates, ignore_index=True)


def text_tops(frame, columns, limit=10):
    rows = []
    for index in features.TEXT_INDICES:
        name = features.SHORT_NAMES[index]
        for sport in SPORTS:
            part = frame.loc[frame["label"] == sport, columns[index]]
            tally = {}
            for value in part:
                for token in features.categories(value):
                    if token == "[missing]":
                        continue
                    tally[token] = tally.get(token, 0) + 1
            ranked = sorted(tally.items(), key=lambda item: (-item[1], item[0]))[:limit]
            for rank, (answer, count) in enumerate(ranked, start=1):
                rows.append({
                    "feature": name,
                    "sport": sport,
                    "rank": rank,
                    "answer": answer,
                    "count": count,
                    "n_sport": int(part.shape[0]),
                })
    return pd.DataFrame(rows)


def missing_table(frame, columns):
    rows = []
    for index, name in enumerate(features.SHORT_NAMES):
        series = frame[columns[index]]
        blank = int(missing_blank(series).sum())
        unusable = 0
        if name in LIKERT_FEATURES:
            cleaned = series.map(features.clean)
            unusable = int((~cleaned.isin(features.MISSING) & ~cleaned.isin(features.LIKERT_MAP)).sum())
        elif name == "payment":
            unusable = int(sum(
                status != "missing" and not math.isfinite(value)
                for value, status in (features.parse_payment(value) for value in series)
            ))
        rows.append({
            "feature": name,
            "question": columns[index],
            "blank_count": blank,
            "unusable_nonblank_count": unusable,
            "n_rows": len(frame),
        })
    return pd.DataFrame(rows)


def payment_tables(frame, columns):
    parsed = [features.parse_payment(value) for value in frame[columns[features.PAYMENT_INDEX]]]
    status = pd.Series([item[1] for item in parsed])
    values = np.array([item[0] for item in parsed], dtype=np.float64)
    status_counts = (
        status.value_counts()
        .rename_axis("status")
        .reset_index(name="rows")
        .sort_values("status")
    )
    raw = frame[columns[features.PAYMENT_INDEX]]
    examples = []
    seen = set()
    for text, (value, label) in zip(raw, parsed):
        if label not in {"ambiguous", "ambiguous / unparseable"}:
            continue
        if text in seen:
            continue
        seen.add(text)
        examples.append({"status": label, "raw": text})
        if len(examples) == 8:
            break
    usable = values[np.isfinite(values)]
    q1, q3 = np.quantile(usable, [0.25, 0.75])
    iqr = float(q3 - q1)
    fence = float(q3 + 1.5 * iqr)
    logged = np.log1p(usable)
    summary = pd.DataFrame([{
        "n_parsed": int(usable.size),
        "median_dollars": float(np.median(usable)),
        "mean_dollars": float(np.mean(usable)),
        "skew_dollars": float(skew(usable, bias=False)),
        "skew_log1p": float(skew(logged, bias=False)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": iqr,
        "upper_fence": fence,
        "n_above_fence": int((usable > fence).sum()),
    }])
    return status_counts, pd.DataFrame(examples), summary


def feature_overview(frame, columns, missing, payment_summary):
    rows = []
    type_by_name = {
        "ease": "numeric",
        "payment": "numeric",
        "strategy": "ordinal",
        "injury": "ordinal",
        "brilliance": "ordinal",
        "where": "multi-select",
        "seasons": "multi-select",
        "music": "multi-select",
        "food": "free text",
        "colour": "free text",
        "song": "free text",
        "feeling": "free text",
    }
    ease = frame[columns[features.EASE_INDEX]].map(features._parse_ease).to_numpy(dtype=float)
    ease = ease[np.isfinite(ease)]
    pay = payment_summary.iloc[0]
    for index, name in enumerate(features.SHORT_NAMES):
        detail = ""
        if name == "ease":
            detail = (
                f"mean {ease.mean():.2f}, median {np.median(ease):.2f}, "
                f"min {ease.min():.0f}, max {ease.max():.0f}"
            )
        elif name == "payment":
            detail = (
                f"parsed median ${pay['median_dollars']:.0f}, "
                f"skew {pay['skew_dollars']:.2f}, log1p skew {pay['skew_log1p']:.2f}"
            )
        elif name in LIKERT_FEATURES:
            cleaned = frame[columns[index]].map(features.clean)
            mode = cleaned[~cleaned.isin(features.MISSING)].mode()
            detail = f"most common answer: {mode.iloc[0] if len(mode) else 'none'}"
        elif name in {"where", "seasons", "music"}:
            tally = {}
            for value in frame[columns[index]]:
                tokens = features._multi_tokens(value)
                if tokens is None:
                    continue
                for token in tokens:
                    tally[token] = tally.get(token, 0) + 1
            top = sorted(tally.items(), key=lambda item: (-item[1], item[0]))[:3]
            detail = "; ".join(f"{token} {count}" for token, count in top)
        else:
            tally = {}
            for value in frame[columns[index]]:
                for token in features.categories(value):
                    if token == "[missing]":
                        continue
                    tally[token] = tally.get(token, 0) + 1
            top = sorted(tally.items(), key=lambda item: (-item[1], item[0]))[:3]
            detail = "; ".join(f"{token} {count}" for token, count in top)
        blank = int(missing.loc[missing["feature"] == name, "blank_count"].iloc[0])
        rows.append({
            "feature": name,
            "type": type_by_name[name],
            "question": columns[index],
            "blank_count": blank,
            "n_rows": len(frame),
            "distribution": detail,
        })
    return pd.DataFrame(rows)


def song_chi_square(frame, columns):
    song = frame[columns[features.SHORT_NAMES.index("song")]]
    missing = missing_blank(song)
    table = []
    for sport in SPORTS:
        part = missing[frame["label"] == sport]
        table.append([int((~part).sum()), int(part.sum())])
    observed = np.array(table, dtype=float).T  # rows: present, missing; columns: sports
    chi2, p_value, dof, _expected = chi2_contingency(observed)
    counts = pd.DataFrame(observed, index=["present", "missing"], columns=SPORTS)
    summary = pd.DataFrame([{
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "present_baseball": int(observed[0, 0]),
        "missing_baseball": int(observed[1, 0]),
        "present_basketball": int(observed[0, 1]),
        "missing_basketball": int(observed[1, 1]),
        "present_soccer": int(observed[0, 2]),
        "missing_soccer": int(observed[1, 2]),
    }])
    return summary, counts


def main():
    payload = json.loads(freeze_split.SPLIT_PATH.read_text())
    train_ids = payload["train_ids"]
    frame = freeze_split.load_responses()
    frame = frame[frame["id"].isin(train_ids)].copy()
    require_train_only(frame, train_ids)
    columns = features.feature_columns(frame)
    OUT.mkdir(parents=True, exist_ok=True)

    counts = class_counts(frame)
    ease = ease_table(frame, columns)
    likert = likert_table(frame, columns)
    multi_counts, multi_rates = multiselect_tables(frame, columns)
    tops = text_tops(frame, columns)
    missing = missing_table(frame, columns)
    status, examples, payment = payment_tables(frame, columns)
    overview = feature_overview(frame, columns, missing, payment)
    chi, chi_counts = song_chi_square(frame, columns)

    write_csv(counts, "class_counts.csv")
    write_csv(overview, "feature_overview.csv")
    write_csv(ease, "ease_by_sport.csv")
    write_csv(likert, "likert_by_sport.csv")
    write_csv(multi_counts, "multiselect_counts.csv")
    write_csv(multi_rates, "multiselect_rates.csv")
    write_csv(tops, "text_tops.csv")
    write_csv(missing, "missing_counts.csv")
    write_csv(status, "payment_status.csv")
    write_csv(examples, "payment_examples.csv")
    write_csv(payment, "payment_skew.csv")
    write_csv(chi, "song_missing_chi_square.csv")
    chi_counts.to_csv(OUT / "song_missing_contingency.csv")

    summary = {
        "n_rows": int(len(frame)),
        "n_students": int(frame["id"].nunique()),
        "class_counts": {row.sport: int(row.rows) for row in counts.itertuples(index=False)},
        "ease_by_sport": ease.to_dict(orient="records"),
        "payment": payment.to_dict(orient="records")[0],
        "payment_status": {row.status: int(row.rows) for row in status.itertuples(index=False)},
        "song_missing_chi_square": chi.to_dict(orient="records")[0],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote training-split tables for {len(frame)} rows to {OUT}")


if __name__ == "__main__":
    main()
