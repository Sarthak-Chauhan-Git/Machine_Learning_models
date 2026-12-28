"""Exploration of daily stock-market direction labels and news headlines."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parent / "Combined_News_DJIA.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    headline_cols = [f"Top{i}" for i in range(1, 26)]
    required = {"Date", "Label", *headline_cols}
    missing = required - set(df.columns)
    if missing:
        parser.error(f"Missing columns: {sorted(missing)}")
    df = df.dropna(subset=["Date", "Label"]).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df = df.sort_values("Date")
    dates = df["Date"].drop_duplicates().tolist()
    if len(dates) < 5:
        parser.error("At least five distinct dates are required.")
    cutoff = dates[int(len(dates) * 0.8)]
    train = df[df["Date"] < cutoff]
    test = df[df["Date"] >= cutoff]
    if train["Label"].nunique() < 2:
        parser.error("Training period must contain at least two classes.")

    def text(frame):
        return frame[headline_cols].fillna("").astype(str).agg(" ".join, axis=1)

    model = make_pipeline(
        TfidfVectorizer(stop_words="english"),
        RandomForestClassifier(n_estimators=100, random_state=42),
    )
    model.fit(text(train), train["Label"])
    predictions = model.predict(text(test))
    print(f"Train rows: {len(train)}; test rows: {len(test)}; cutoff: {cutoff.date()}")
    print(f"Historical holdout accuracy: {accuracy_score(test['Label'], predictions):.2%}")
    print(classification_report(test["Label"], predictions, zero_division=0))
    print("Exploratory direction-label classification only; no company or trading recommendations.")


if __name__ == "__main__":
    main()
