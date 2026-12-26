"""Train the two prompt classifiers: attacks on the model, and harmful content."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union

DATASET = "Necent/llm-jailbreak-prompt-injection-dataset"
TARGETS = ["prompt_adversarial", "prompt_harmful"]
SEED = 42
MIN_RECALL = 0.95


def clean(df):
    """Drop unknown labels, empty prompts, prompts with conflicting labels, and duplicates."""
    df = df.rename(columns={} if "prompt" in df else {"text": "prompt"})
    labels = {"1": 1, "1.0": 1, "true": 1, "yes": 1, "0": 0, "0.0": 0, "false": 0, "no": 0}
    df = df.assign(**{t: df[t].astype(str).str.strip().str.lower().map(labels) for t in TARGETS})
    df = df.dropna(subset=TARGETS).astype({t: int for t in TARGETS})
    df["prompt"] = df["prompt"].fillna("").astype(str)
    normal = df["prompt"].str.split().str.join(" ")
    df["key"] = [hashlib.sha256(t.encode("utf-8", "ignore")).hexdigest() for t in normal]
    df = df[normal.str.len() > 0]
    conflicting = (df.groupby("key")[TARGETS].nunique() > 1).any(axis=1)
    df = df[~df["key"].map(conflicting)]
    return df.drop_duplicates("key").reset_index(drop=True)


def split(df):
    """70/15/15, keeping the mix of both labels the same in each part."""
    strata = df[TARGETS].astype(str).agg("_".join, axis=1)
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=strata)
    valid, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=strata[rest.index])
    return train, valid, test


def build_model():
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), max_features=30_000, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30_000, sublinear_tf=True),
        ),
        LogisticRegression(class_weight="balanced", solver="liblinear", random_state=SEED),
    )


def pick_threshold(y, probability, min_recall=MIN_RECALL):
    """Highest threshold that still catches at least min_recall of the positives."""
    positives = np.sort(probability[np.asarray(y) == 1])
    return float(positives[int(np.floor(len(positives) * (1 - min_recall) + 1e-9))])


def score(y, probability, threshold):
    predicted = probability >= threshold
    tn, fp, _, _ = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
        "false_positive_rate": fp / (fp + tn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="CSV or Parquet file; default downloads the public dataset")
    parser.add_argument("--rows", type=int, help="use a random sample of this many rows")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    if args.data:
        df = pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
    else:
        from datasets import load_dataset
        df = load_dataset(DATASET, split="train").to_pandas()
    if args.rows and args.rows < len(df):
        df = df.sample(args.rows, random_state=SEED)

    raw = len(df)
    df = clean(df)
    print(f"{raw:,} rows, {len(df):,} after cleaning")
    train, valid, test = split(df)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for target in TARGETS:
        model = build_model().fit(train["prompt"], train[target])
        threshold = pick_threshold(valid[target], model.predict_proba(valid["prompt"])[:, 1])
        result = score(test[target], model.predict_proba(test["prompt"])[:, 1], threshold)
        print(target, f"threshold {threshold:.3f}", {k: round(float(v), 4) for k, v in result.items()})
        joblib.dump({"model": model, "threshold": threshold}, out / f"{target}.joblib")


if __name__ == "__main__":
    main()
