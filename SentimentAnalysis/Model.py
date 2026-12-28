"""Exploratory text classification with verified sentiment-labelled input."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True,
                        help="A separately verified sentiment-labelled dataset")
    parser.add_argument("--text-col", required=True)
    parser.add_argument("--label-col", required=True)
    args = parser.parse_args()
    if args.text_col == args.label_col:
        parser.error("Text and label columns must differ.")
    stock = Path(__file__).resolve().parents[1] / "StockMarketPrediction" / "Combined_News_DJIA.csv"
    if stock.exists() and sha256(args.csv) == sha256(stock):
        parser.error("This file matches the stock-market dataset; its labels are not verified sentiment.")
    raw = pd.read_csv(args.csv)
    missing = {args.text_col, args.label_col} - set(raw.columns)
    if missing:
        parser.error(f"Missing columns: {sorted(missing)}")
    data = raw[[args.text_col, args.label_col]].dropna().drop_duplicates()
    data = data[data[args.text_col].astype(str).str.strip().astype(bool)]
    labels = data[args.label_col].astype(str)
    if labels.nunique() < 2 or labels.value_counts().min() < 2:
        parser.error("Provide at least two classes with enough labelled examples.")
    x_train, x_test, y_train, y_test = train_test_split(
        data[args.text_col].astype(str), labels, test_size=0.25,
        stratify=labels, random_state=42,
    )
    estimators = {
        "Naive Bayes": MultinomialNB(),
        "Support Vector Machine": SVC(),
        "Random Forest": RandomForestClassifier(random_state=42),
    }
    for name, estimator in estimators.items():
        pipeline = make_pipeline(TfidfVectorizer(stop_words="english"), estimator)
        pipeline.fit(x_train, y_train)
        print(name)
        print(classification_report(y_test, pipeline.predict(x_test), zero_division=0))
    print("Exploratory row split: validate independent source/template groups before claiming generalization.")


if __name__ == "__main__":
    main()
