"""
Streamlit demo for the ShopSmart purchase-intent model.

Run with:  streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src.config import CATEGORICAL_FEATURES, CATEGORY_OPTIONS, NUMERIC_FEATURES
from src.predict import load_pipeline, predict_one

st.set_page_config(
    page_title="ShopSmart — Purchase Predictor",
    page_icon="🛍️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 10% 0%, #1e1b4b 0%, #0f0c29 45%, #0a0a12 100%);
    }

    .hero {
        padding: 2.2rem 2rem;
        border-radius: 20px;
        background: linear-gradient(120deg, #7c3aed 0%, #db2777 55%, #f97316 100%);
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 40px rgba(124, 58, 237, 0.35);
    }
    .hero h1 {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: rgba(255,255,255,0.9);
        font-size: 1.05rem;
        margin-top: 0.4rem;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(6px);
    }
    .glass-card h3 {
        color: #e9d5ff;
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    div[data-testid="stForm"] button[kind="primaryFormSubmit"] {
        background: linear-gradient(120deg, #7c3aed, #db2777);
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.4rem;
        font-weight: 700;
        font-size: 1.05rem;
        box-shadow: 0 6px 20px rgba(219, 39, 119, 0.35);
        transition: transform 0.15s ease;
    }
    div[data-testid="stForm"] button[kind="primaryFormSubmit"]:hover {
        transform: translateY(-2px);
    }

    .result-approved {
        background: linear-gradient(120deg, #059669, #10b981);
        border-radius: 18px;
        padding: 1.8rem 2rem;
        text-align: center;
        box-shadow: 0 10px 35px rgba(16, 185, 129, 0.35);
        margin: 1rem 0 1.5rem 0;
    }
    .result-rejected {
        background: linear-gradient(120deg, #64748b, #334155);
        border-radius: 18px;
        padding: 1.8rem 2rem;
        text-align: center;
        box-shadow: 0 10px 35px rgba(51, 65, 85, 0.35);
        margin: 1rem 0 1.5rem 0;
    }
    .result-approved h2, .result-rejected h2 {
        color: white;
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0;
    }
    .result-approved p, .result-rejected p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin-top: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🛍️ ShopSmart Purchase Predictor</h1>
    <p>Will this browsing session end in a sale? Enter session behavior below to find out — live, with model confidence.</p>
</div>
""", unsafe_allow_html=True)

FIELD_LABELS = {
    "Administrative": "Administrative pages viewed",
    "Administrative_Duration": "Time on admin pages (sec)",
    "Informational": "Informational pages viewed",
    "Informational_Duration": "Time on info pages (sec)",
    "ProductRelated": "Product pages viewed",
    "ProductRelated_Duration": "Time on product pages (sec)",
    "BounceRates": "Bounce rate (0-1)",
    "ExitRates": "Exit rate (0-1)",
    "PageValues": "Page value score",
    "SpecialDay": "Proximity to special day (0-1)",
    "OperatingSystems": "Operating system (code)",
    "Browser": "Browser (code)",
    "Region": "Region (code)",
    "TrafficType": "Traffic type (code)",
    "Weekend": "Weekend session?",
}

NUMERIC_DEFAULTS = {
    "Administrative": 2, "Administrative_Duration": 40.0,
    "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 20, "ProductRelated_Duration": 500.0,
    "BounceRates": 0.02, "ExitRates": 0.04, "PageValues": 5.0,
    "SpecialDay": 0.0, "OperatingSystems": 2, "Browser": 2,
    "Region": 1, "TrafficType": 2,
}

with st.form("session_form"):
    st.markdown('<div class="glass-card"><h3>🖱️ Browsing behavior</h3>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    behavior_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
    ]
    numeric_inputs = {}
    for i, feature in enumerate(behavior_cols):
        target_col = [col1, col2, col3][i % 3]
        default = NUMERIC_DEFAULTS[feature]
        step = 1.0
        numeric_inputs[feature] = target_col.number_input(
            FIELD_LABELS[feature], value=float(default), step=step, min_value=0.0
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card"><h3>📊 Engagement signals</h3>', unsafe_allow_html=True)
    col4, col5, col6 = st.columns(3)
    signal_cols = ["BounceRates", "ExitRates", "PageValues", "SpecialDay"]
    for i, feature in enumerate(signal_cols):
        target_col = [col4, col5, col6][i % 3]
        default = NUMERIC_DEFAULTS[feature]
        max_val = 1.0 if feature in ("BounceRates", "ExitRates", "SpecialDay") else None
        numeric_inputs[feature] = target_col.number_input(
            FIELD_LABELS[feature], value=float(default), step=0.01,
            min_value=0.0, max_value=max_val,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card"><h3>💻 Session details</h3>', unsafe_allow_html=True)
    col7, col8, col9 = st.columns(3)
    tech_cols = ["OperatingSystems", "Browser", "Region", "TrafficType"]
    for i, feature in enumerate(tech_cols):
        target_col = [col7, col8, col9][i % 3]
        numeric_inputs[feature] = target_col.number_input(
            FIELD_LABELS[feature], value=int(NUMERIC_DEFAULTS[feature]), step=1, min_value=1
        )

    categorical_inputs = {}
    categorical_inputs["Month"] = col7.selectbox("Month", CATEGORY_OPTIONS["Month"], index=0)
    categorical_inputs["VisitorType"] = col8.selectbox(
        "Visitor type", CATEGORY_OPTIONS["VisitorType"], index=0
    )
    weekend = col9.selectbox("Weekend session?", ["No", "Yes"], index=0)
    numeric_inputs["Weekend"] = 1 if weekend == "Yes" else 0
    st.markdown('</div>', unsafe_allow_html=True)

    submitted = st.form_submit_button("🔮 Predict Purchase Likelihood", type="primary", use_container_width=True)

if submitted:
    session = {**numeric_inputs, **categorical_inputs}
    try:
        result = predict_one(session)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    prob = result["purchase_probability"]

    if result["will_purchase"]:
        st.markdown(f"""
        <div class="result-approved">
            <h2>🎉 Likely to Purchase</h2>
            <p>Model confidence: {prob:.1%}</p>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()
    else:
        st.markdown(f"""
        <div class="result-rejected">
            <h2>🚪 Likely to Leave Without Buying</h2>
            <p>Purchase probability: {prob:.1%}</p>
        </div>
        """, unsafe_allow_html=True)

    st.progress(prob, text=f"Purchase probability: {prob:.1%}")

    # --- Explainability ---------------------------------------------------
    st.markdown('<div class="glass-card"><h3>🔍 Why this prediction</h3>', unsafe_allow_html=True)
    try:
        import shap

        pipeline = load_pipeline()
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        input_df = pd.DataFrame([session])
        transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()

        if classifier.__class__.__name__ in ("RandomForestClassifier", "DecisionTreeClassifier"):
            explainer = shap.TreeExplainer(classifier)
            raw_shap = explainer.shap_values(transformed)
            if isinstance(raw_shap, list):
                shap_values = raw_shap[1][0] if len(raw_shap) > 1 else raw_shap[0][0]
            else:
                arr = raw_shap
                shap_values = arr[0, :, -1] if arr.ndim == 3 else arr[0]
        else:
            background = shap.sample(transformed, min(50, transformed.shape[0])) \
                if transformed.shape[0] > 1 else transformed
            explainer = shap.KernelExplainer(classifier.predict_proba, background)
            raw_shap = explainer.shap_values(transformed, nsamples=100)
            if isinstance(raw_shap, list):
                shap_values = raw_shap[1][0] if len(raw_shap) > 1 else raw_shap[0][0]
            else:
                arr = raw_shap
                shap_values = arr[0, :, -1] if arr.ndim == 3 else arr[0]

        shap_df = pd.DataFrame({
            "feature": feature_names,
            "impact": shap_values,
        }).sort_values("impact", key=abs, ascending=False).head(8)

        st.bar_chart(shap_df.set_index("feature"))
        st.caption("Positive impact pushes toward a predicted purchase, negative pushes toward no purchase.")
    except ImportError:
        st.info("Install `shap` (see requirements.txt) to see per-prediction explanations.")
    except Exception as e:
        st.info(f"Explanation unavailable for this input: {e}")
    st.markdown('</div>', unsafe_allow_html=True)
