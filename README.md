# 🏠 House Price Prediction with an MLOps Pipeline

**Live demo:** [homeprice-mlflow-sarthak.streamlit.app](https://homeprice-mlflow-sarthak.streamlit.app)

A Random Forest regression model that predicts house sale prices from six features, with experiment tracking in MLflow and Docker, Jenkins and Kubernetes files for deployment. Data versioning with DVC lives in the companion repo [ml-dvc-demo](https://github.com/sarthakrajput19/ml-dvc-demo).

## Results

| Metric | Value |
| --- | --- |
| Model | `RandomForestRegressor` (200 trees, max depth 20) |
| Split | 800 train / 200 test rows (`random_state=42`) |
| R² on test set | 0.980 |
| MAE on test set | about 19,000 |

The demo app retrains this exact configuration at startup and shows the metrics live.

## Features used

`LotArea`, `OverallQual`, `OverallCond`, `YearBuilt`, `GrLivArea`, `GarageCars` → target `SalePrice` (`data/house_prices.csv`).

## Project layout

| Path | What it does |
| --- | --- |
| `train.py` | Trains the model and logs params, metrics and the model to MLflow |
| `predict.py` | Loads the logged MLflow model and predicts one house |
| `app/streamlit_app.py` | Streamlit demo: metrics, prediction form, feature importance |
| `DataQuality/` | Preprocessing and data quality checks |
| `Dockerfile`, `Jenkinsfile`, `k8/` | Container, CI pipeline and Kubernetes manifests |
| `ReadMe-home-mlflow.md` | Full step-by-step MLflow setup notes |

## Run locally

```bash
# Demo app
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py

# Full MLflow pipeline
pip install -r requirements.txt
mlflow server --host 127.0.0.1 --port 5000   # in another terminal
python train.py
```

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → repository `sarthakrajput19/mlflow-homeprice`, branch `main`, main file `app/streamlit_app.py`.
3. Streamlit installs the light `app/requirements.txt` (no MLflow server needed). No secrets required.
