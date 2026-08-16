# ShopSmart — Purchase Intent Predictor

Live demo:- https://shopsmart-predictor.streamlit.app/

Predicts whether an e-commerce browsing session will end in a purchase,
based on session behavior (pages viewed, time on page, bounce/exit
rates, page value, traffic source, etc.). Built on the UCI Online
Shoppers Purchasing Intention dataset (12,330 sessions, ~15% resulted
in a purchase).

This started as `shop_smart.ipynb` — a single Decision Tree
(`max_depth=6, min_samples_leaf=30, class_weight="balanced"`). This
repo turns that into a deployable project: a reusable pipeline, a
model comparison step, a visually polished Streamlit demo, a FastAPI
backend, tests, and Docker packaging.

## What changed from the original notebook

| Original notebook | This project |
|---|---|
| One-hot encoding + scaling done as separate steps on the dataframe | Wrapped in one `sklearn.Pipeline` — guarantees train/serve consistency |
| Single 80/20 split, one Decision Tree | 5-fold stratified cross-validation comparing Decision Tree (your original), Logistic Regression, and Random Forest |
| Model picked by inspection | Selected programmatically by F1 (better fit than precision alone for a ~15%-positive-class problem — see note in `src/train.py`) |
| Plain form UI | Custom-styled Streamlit app with a gradient hero, card layout, live probability bar, and SHAP-based explanation chart |

## Real results (5-fold CV on your actual data)

```
                     test_precision  test_recall  test_f1  test_roc_auc
model
random_forest                0.7473       0.5603   0.6402        0.9305
decision_tree                0.5043       0.8519   0.6332        0.9222
logistic_regression          0.5342       0.7608   0.6276        0.9058
```
Random Forest won on F1 and was saved as the final model. Held-out
test set: precision 0.749, recall 0.508, F1 0.605, ROC-AUC 0.920.

**Worth knowing for an interview**: your original Decision Tree had
much higher recall (0.85) but lower precision (0.50) — it flags far
more sessions as "will purchase," catching more real buyers but also
generating more false alarms. Random Forest is more conservative
(higher precision, lower recall). Which one is actually "better"
depends on the business cost of a false positive (e.g. an unnecessary
retargeting ad) vs a false negative (a missed sale opportunity) — a
good thing to be able to discuss, and easy to change: edit
`SELECTION_METRIC` in `src/train.py` to `"test_recall"` if you'd
rather optimize for catching more buyers.

## Project structure

```
shopsmart-purchase-predictor/
├── data/                       # shop_smart_ecommerce.csv goes here
├── src/
│   ├── config.py                 # all column names / categories
│   ├── data_preprocessing.py     # ColumnTransformer (impute + encode + scale)
│   ├── train.py                   # cross-validates models, saves the best pipeline
│   └── predict.py                 # inference helper used by both apps
├── app/
│   ├── streamlit_app.py           # styled interactive demo with SHAP explanations
│   └── fastapi_app.py             # REST API (/predict, /health)
├── models/                        # trained pipeline + metrics land here
├── notebooks/
│   └── 01_original_eda_and_modeling.ipynb
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── Dockerfile
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Place `shop_smart_ecommerce.csv` in `data/` (already included if you
downloaded this from the assistant — otherwise get it from your
Kaggle source).

## Train

```bash
python -m src.train
```

## Run the apps

**Streamlit demo:**
```bash
streamlit run app/streamlit_app.py
```

**FastAPI backend:**
```bash
uvicorn app.fastapi_app:app --reload
```
Then open `http://localhost:8000/docs`.

## Tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker build -t shopsmart-api .
docker run -p 8000:8000 shopsmart-api
```

## Deploying for your portfolio

- **Streamlit Community Cloud** (free): push to GitHub, connect at
  share.streamlit.io, main file = `app/streamlit_app.py`.
- **FastAPI**: Render or Railway free tier, pointed at the `Dockerfile`.
- Add screenshots of the styled UI and a couple of SHAP explanation
  charts to this README once deployed — the visual polish plus live
  demo link is what separates this from a typical Kaggle submission.
