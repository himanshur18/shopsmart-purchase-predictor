"""
Basic sanity tests. Run with: pytest
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES
from src.data_preprocessing import build_preprocessor


def test_preprocessor_fits_and_transforms():
    preprocessor = build_preprocessor()
    fit_df = pd.DataFrame([
        {**{c: 1.0 for c in NUMERIC_FEATURES}, "Month": "Nov", "VisitorType": "Returning_Visitor"},
        {**{c: 2.0 for c in NUMERIC_FEATURES}, "Month": "Feb", "VisitorType": "New_Visitor"},
    ])
    preprocessor.fit(fit_df)
    transformed = preprocessor.transform(fit_df)
    assert transformed.shape[0] == 2


def test_preprocessor_handles_unseen_category():
    preprocessor = build_preprocessor()
    fit_df = pd.DataFrame([
        {**{c: 1.0 for c in NUMERIC_FEATURES}, "Month": "Nov", "VisitorType": "Returning_Visitor"},
        {**{c: 2.0 for c in NUMERIC_FEATURES}, "Month": "Feb", "VisitorType": "New_Visitor"},
    ])
    preprocessor.fit(fit_df)
    new_row = {**{c: 3.0 for c in NUMERIC_FEATURES}, "Month": "UNSEEN", "VisitorType": "Other"}
    transformed = preprocessor.transform(pd.DataFrame([new_row]))
    assert transformed.shape[0] == 1


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run `python -m src.train` first")
def test_predict_one_returns_expected_keys():
    from src.predict import predict_one

    sample = {
        "Administrative": 2, "Administrative_Duration": 40.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 20, "ProductRelated_Duration": 500.0,
        "BounceRates": 0.02, "ExitRates": 0.04, "PageValues": 5.0,
        "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2,
        "Browser": 2, "Region": 1, "TrafficType": 2,
        "VisitorType": "Returning_Visitor", "Weekend": 0,
    }
    result = predict_one(sample)
    assert set(result.keys()) == {"will_purchase", "purchase_probability"}
    assert 0.0 <= result["purchase_probability"] <= 1.0
