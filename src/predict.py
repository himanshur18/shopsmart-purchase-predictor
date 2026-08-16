"""
Thin inference wrapper around the saved pipeline. Both apps import
`predict_one` from here.
"""

from functools import lru_cache

import joblib
import pandas as pd

from src.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES


@lru_cache(maxsize=1)
def load_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained pipeline found at {MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH)


def predict_one(session: dict) -> dict:
    """
    session: dict with keys matching NUMERIC_FEATURES + CATEGORICAL_FEATURES
    (see src/config.py).
    """
    pipeline = load_pipeline()
    row = {col: session.get(col) for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
    input_df = pd.DataFrame([row])

    prediction = int(pipeline.predict(input_df)[0])
    probability = float(pipeline.predict_proba(input_df)[0][1])

    return {
        "will_purchase": bool(prediction),
        "purchase_probability": round(probability, 4),
    }
