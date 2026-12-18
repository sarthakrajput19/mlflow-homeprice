"""House price prediction: Streamlit demo.

Trains the same RandomForestRegressor as ``train.py`` (200 trees, depth 20,
80/20 split, random_state 42) on ``data/house_prices.csv`` when the app starts,
then predicts a price from the six features. MLflow tracking stays in
``train.py``; the hosted demo does not need an MLflow server.

Run from the repository root::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "house_prices.csv"
TARGET = "SalePrice"
FEATURES = ["LotArea", "OverallQual", "OverallCond", "YearBuilt", "GrLivArea", "GarageCars"]
LABELS = {
    "LotArea": "Lot area (sq ft)",
    "OverallQual": "Overall quality (1 to 10)",
    "OverallCond": "Overall condition (1 to 10)",
    "YearBuilt": "Year built",
    "GrLivArea": "Living area above ground (sq ft)",
    "GarageCars": "Garage capacity (cars)",
}

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(df: pd.DataFrame) -> tuple[RandomForestRegressor, dict[str, float]]:
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=50, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "rmse": mean_squared_error(y_test, pred) ** 0.5,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    return model, metrics


df = load_data()
model, metrics = train_model(df)

st.title("🏠 House Price Prediction")
st.caption(
    "Random Forest regression trained on the project dataset. "
    "Experiments are tracked with MLflow in the main training pipeline (train.py)."
)

c1, c2, c3 = st.columns(3)
c1.metric("R² (test set)", f"{metrics['r2']:.3f}")
c2.metric("MAE", f"{metrics['mae']:,.0f}")
c3.metric("RMSE", f"{metrics['rmse']:,.0f}")
st.caption(f"Trained on {metrics['train_rows']} rows, tested on {metrics['test_rows']} held-out rows.")

st.subheader("Predict a price")
with st.form("predict"):
    left, right = st.columns(2)
    values = {
        "LotArea": left.number_input(LABELS["LotArea"], 500, 50_000, 9_000, step=100),
        "GrLivArea": right.number_input(LABELS["GrLivArea"], 300, 8_000, 1_900, step=50),
        "OverallQual": left.slider(LABELS["OverallQual"], 1, 10, 7),
        "OverallCond": right.slider(LABELS["OverallCond"], 1, 10, 5),
        "YearBuilt": left.number_input(LABELS["YearBuilt"], 1900, 2026, 2010),
        "GarageCars": right.slider(LABELS["GarageCars"], 0, 4, 2),
    }
    submitted = st.form_submit_button("Predict price", width="stretch")

if submitted:
    row = pd.DataFrame([values])[FEATURES]
    price = float(model.predict(row)[0])
    st.success(f"Estimated sale price: **{price:,.0f}**")
    lo, hi = df[TARGET].min(), df[TARGET].max()
    outside = [
        LABELS[f] for f in FEATURES if not df[f].min() <= values[f] <= df[f].max()
    ]
    if outside:
        st.warning(
            "These inputs are outside the training data range, so the estimate is less reliable: "
            + ", ".join(outside)
        )
    st.caption(f"Prices in the training data range from {lo:,.0f} to {hi:,.0f}.")

st.subheader("What drives the price")
importance = (
    pd.Series(model.feature_importances_, index=[LABELS[f] for f in FEATURES])
    .sort_values(ascending=True)
)
st.bar_chart(importance, horizontal=True)

with st.expander("Sample of the training data"):
    st.dataframe(df.head(20), width="stretch")
