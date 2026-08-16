"""
Train and compare candidate models, then persist the best full
pipeline (preprocessing + classifier).

Your original notebook trained one Decision Tree
(max_depth=6, min_samples_leaf=30, class_weight="balanced"). This
script keeps that exact model as a candidate, and compares it against
Logistic Regression and Random Forest (both also class-weight balanced,
since only ~15% of sessions end in a purchase) using stratified
cross-validation instead of a single 80/20 split.

Run with:  python -m src.train
"""

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_DIR, MODEL_PATH, METRICS_PATH, RANDOM_STATE, TEST_SIZE
from src.data_preprocessing import build_preprocessor, load_raw_data, split_features_target

CANDIDATE_MODELS = {
    "decision_tree": DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "logistic_regression": LogisticRegression(
        max_iter=1000, class_weight="balanced"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE
    ),
}

# With only ~15% positive class, precision alone can be misleading
# (a model that rarely predicts "purchase" can still look precise).
# F1 balances precision and recall, which fits this problem better —
# missing a real buyer (false negative) and wrongly flagging a browser
# as a buyer (false positive) are both costly for a marketing team
# acting on these predictions.
SELECTION_METRIC = "test_f1"

SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def compare_models(X: pd.DataFrame, y: pd.Series, preprocessor) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, estimator in CANDIDATE_MODELS.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ])
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING)
        row = {"model": name}
        for metric in SCORING:
            row[f"test_{metric}"] = scores[f"test_{metric}"].mean()
        rows.append(row)

    results = pd.DataFrame(rows).set_index("model").sort_values(
        SELECTION_METRIC, ascending=False
    )
    return results


def train_final_pipeline(X_train, y_train, preprocessor, best_model_name):
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", CANDIDATE_MODELS[best_model_name]),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()

    print("Running 5-fold cross-validation across candidate models...\n")
    comparison = compare_models(X_train, y_train, preprocessor)
    print(comparison.round(4))

    best_model_name = comparison[SELECTION_METRIC].idxmax()
    print(f"\nBest model by {SELECTION_METRIC}: {best_model_name}")

    final_pipeline = train_final_pipeline(X_train, y_train, preprocessor, best_model_name)

    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = final_pipeline.predict(X_test)
    y_proba = final_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "best_model": best_model_name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "cv_comparison": comparison.round(4).to_dict(orient="index"),
    }

    print("\nHeld-out test set metrics:")
    for k, v in test_metrics.items():
        if k not in ("confusion_matrix", "cv_comparison", "best_model"):
            print(f"  {k}: {v:.4f}")
    print(f"  confusion_matrix: {test_metrics['confusion_matrix']}")

    joblib.dump(final_pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(test_metrics, f, indent=2)

    print(f"\nSaved pipeline -> {MODEL_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
