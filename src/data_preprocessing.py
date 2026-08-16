"""
Preprocessing logic, rebuilt from the notebook as a reusable
sklearn ColumnTransformer.

The original notebook one-hot encoded Month/VisitorType and then
StandardScaler-fit the entire feature matrix as separate steps. This
module wraps both into one ColumnTransformer so training and inference
always apply IDENTICAL transformations — no risk of forgetting a step
or doing it in a different order at serving time.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, DATA_PATH, NUMERIC_FEATURES, TARGET


def load_raw_data(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame):
    """Return (X, y) with the boolean target mapped to 0/1.

    Rows with a missing target are dropped (none expected in this
    dataset, but this keeps the pipeline robust if your CSV changes).
    """
    df = df.copy()

    n_before = len(df)
    df = df[df[TARGET].notna()]
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"Dropped {n_dropped} row(s) with missing {TARGET} value.")

    if df[TARGET].dtype == bool:
        df[TARGET] = df[TARGET].astype(int)
    elif not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"False": 0, "True": 1, "No": 0, "Yes": 1})
        if df[TARGET].isnull().any():
            raise ValueError(
                f"Unrecognized {TARGET} values — check src/data_preprocessing.py"
            )

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """
    Numeric branch: median imputation -> standard scaling
    (median rather than mean here, since BounceRates/ExitRates/
    PageValues/Duration columns are heavily right-skewed — visible in
    the notebook's own describe() output — so median is more robust
    to outliers than mean.)
    Categorical branch: most-frequent imputation -> one-hot encoding
    (matches the notebook's drop='first', handle_unknown='ignore')
    """
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return preprocessor
