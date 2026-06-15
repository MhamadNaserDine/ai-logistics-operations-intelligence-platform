from fastapi import FastAPI

from api.schemas import (
    DelayPredictionInput,
    AnomalyDetectionInput,
    RecommendationInput,
)

from api.services import (
    predict_delay,
    detect_anomaly,
    forecast_demand,
    recommend_action,
)


app = FastAPI(
    title="AI Logistics Operations Intelligence Platform API",
    description=(
        "FastAPI backend for shipment delay prediction, container demand forecasting, "
        "anomaly detection, and logistics recommendations."
    ),
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "AI Logistics Operations Intelligence Platform API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "FastAPI backend is running",
    }


@app.get("/model-info")
def model_info():
    return {
        "project_name": "AI Logistics Operations Intelligence Platform",
        "modules": [
            "Shipment Delay Prediction",
            "Container Demand Forecasting",
            "Anomaly Detection",
            "Recommendation Engine",
            "SQLite Database",
        ],
        "delay_prediction_models": [
            "Logistic Regression",
            "Random Forest",
            "XGBoost",
        ],
        "forecasting_models": [
            "Linear Regression",
            "Random Forest Regressor",
            "XGBoost Regressor",
        ],
        "anomaly_detection_models": [
            "Isolation Forest",
            "Local Outlier Factor",
            "Z-score baseline",
        ],
        "api_endpoints": [
            "/health",
            "/model-info",
            "/predict-delay",
            "/forecast-demand",
            "/detect-anomaly",
            "/recommend-action",
        ],
    }


@app.post("/predict-delay")
def predict_delay_endpoint(input_data: DelayPredictionInput):
    return predict_delay(input_data)


@app.get("/forecast-demand")
def forecast_demand_endpoint(months: int = 6):
    return forecast_demand(months_ahead=months)


@app.post("/detect-anomaly")
def detect_anomaly_endpoint(input_data: AnomalyDetectionInput):
    return detect_anomaly(input_data)


@app.post("/recommend-action")
def recommend_action_endpoint(input_data: RecommendationInput):
    return recommend_action(input_data)