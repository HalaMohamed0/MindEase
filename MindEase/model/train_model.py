"""Rebuild and evaluate the MindEase stress model.

Reproduces the model used by the website: a scikit-learn pipeline (median imputation
+ Random Forest, 300 trees, balanced class weights) on the 10 app input features.

Usage (from the repository root):
    python model/train_model.py                    # evaluate only, nothing is written
    python model/train_model.py --save model/mindease_stress_model.joblib

The saved file uses the same package format the website loads:
    {"model": Pipeline, "feature_names": [...], "target_column": "stress_level"}
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
TARGET = "stress_level"
FEATURES = [
    "anxiety_level", "self_esteem", "depression", "sleep_quality",
    "academic_performance", "study_load", "future_career_concerns",
    "social_support", "peer_pressure", "extracurricular_activities",
]


def build_pipeline():
    return Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), FEATURES)])),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "data" / "StressLevelDataset.csv"))
    parser.add_argument("--save", help="write the model trained on ALL rows to this .joblib path")
    parser.add_argument("--force", action="store_true", help="allow overwriting an existing --save file")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X, y = df[FEATURES], df[TARGET]
    print(f"Dataset: {len(df)} rows, {df.shape[1] - 1} factors, using {len(FEATURES)} as inputs")

    # Same protocol as the analysis notebook: 80/20 stratified split, random_state=42.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = build_pipeline().fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"\nHeld-out test set ({len(y_test)} rows)")
    print(f"Accuracy : {accuracy_score(y_test, pred):.3f}")
    print(f"Macro F1 : {f1_score(y_test, pred, average='macro'):.3f}")
    print(classification_report(y_test, pred, target_names=["Low", "Moderate", "High"], digits=3))

    cv = cross_val_score(build_pipeline(), X, y, scoring="f1_macro",
                         cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"5-fold cross-validated macro F1: {cv.mean():.3f} +/- {cv.std():.3f}")

    if args.save:
        out = Path(args.save)
        if out.exists() and not args.force:
            raise SystemExit(f"{out} already exists. Use --force to overwrite it.")
        out.parent.mkdir(parents=True, exist_ok=True)
        final = build_pipeline().fit(X, y)
        joblib.dump({"model": final, "feature_names": FEATURES, "target_column": TARGET}, out)
        print(f"\nSaved model to {out}")


if __name__ == "__main__":
    main()
