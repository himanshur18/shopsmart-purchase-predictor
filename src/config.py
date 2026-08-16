"""
Central configuration for the ShopSmart purchase-intent project.

Schema extracted directly from shop_smart.ipynb and shop_smart_ecommerce.csv
(UCI Online Shoppers Purchasing Intention dataset — 12,330 sessions).
Update this file if your data changes; every other module reads from here.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "shop_smart_ecommerce.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "purchase_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
TARGET = "Revenue"  # boolean: did the session end in a purchase?

# Continuous / count features + the int-coded categoricals your notebook
# left numeric (OperatingSystems, Browser, Region, TrafficType) + Weekend
# (bool, treated as 0/1) -> imputed, then scaled.
NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Weekend",
]

# One-hot encoded, exactly as in the notebook (drop='first')
CATEGORICAL_FEATURES = ["Month", "VisitorType"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Known category values (from the CSV) — drives the Streamlit dropdowns.
CATEGORY_OPTIONS = {
    "Month": ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "VisitorType": ["Returning_Visitor", "New_Visitor", "Other"],
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
