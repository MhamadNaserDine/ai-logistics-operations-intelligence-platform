import sys
import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.append(str(BASE_DIR / "src" / "recommendation"))
sys.path.append(str(BASE_DIR / "src" / "database"))

from recommendation_engine import (
    generate_delay_recommendation,
    generate_forecast_recommendation,
)

from database import (
    create_tables,
    save_delay_prediction,
    save_anomaly_result,
    save_demand_forecast,
    save_recommendation,
)

DELAY_MODEL_FILE = BASE_DIR / "models" / "delay_prediction_model.pkl"
ANOMALY_MODEL_FILE = BASE_DIR / "models" / "anomaly_detection_model.pkl"
FORECASTING_MODEL_FILE = BASE_DIR / "models" / "demand_forecasting_model.pkl"


def load_delay_model():
    if not DELAY_MODEL_FILE.exists():
        raise FileNotFoundError(f"Delay model not found: {DELAY_MODEL_FILE}")

    return joblib.load(DELAY_MODEL_FILE)


def load_anomaly_model():
    if not ANOMALY_MODEL_FILE.exists():
        raise FileNotFoundError(f"Anomaly model not found: {ANOMALY_MODEL_FILE}")

    return joblib.load(ANOMALY_MODEL_FILE)


def load_forecasting_model():
    if not FORECASTING_MODEL_FILE.exists():
        raise FileNotFoundError(f"Forecasting model not found: {FORECASTING_MODEL_FILE}")

    return joblib.load(FORECASTING_MODEL_FILE)


def predict_delay(input_data):
    create_tables()

    model = load_delay_model()

    input_dict = input_data.model_dump()
    input_df = pd.DataFrame([input_dict])

    prediction_value = model.predict(input_df)[0]
    delay_probability = float(model.predict_proba(input_df)[0][1])

    prediction_label = "Delayed" if prediction_value == 1 else "Not Delayed"

    recommendation = generate_delay_recommendation(
        delay_probability=delay_probability,
        traffic_status=input_dict["Traffic_Status"],
        waiting_time=input_dict["Waiting_Time"],
        asset_utilization=input_dict["Asset_Utilization"],
        demand_forecast=input_dict["Demand_Forecast"],
        anomaly_result="Normal",
    )

    save_delay_prediction(
        asset_id=input_dict["Asset_ID"],
        traffic_status=input_dict["Traffic_Status"],
        waiting_time=input_dict["Waiting_Time"],
        asset_utilization=input_dict["Asset_Utilization"],
        demand_forecast=input_dict["Demand_Forecast"],
        prediction=prediction_label,
        delay_probability=delay_probability,
        risk_level=recommendation["risk_level"],
        recommendation_text=recommendation["recommendation_text"],
    )

    return {
        "prediction": prediction_label,
        "delay_probability": round(delay_probability, 4),
        "delay_probability_percentage": round(delay_probability * 100, 2),
        "risk_level": recommendation["risk_level"],
        "reasons": recommendation["reasons"],
        "recommended_actions": recommendation["recommended_actions"],
        "recommendation_text": recommendation["recommendation_text"],
    }


def detect_anomaly(input_data):
    create_tables()

    model_package = load_anomaly_model()

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]
    model_name = model_package["model_name"]

    input_dict = input_data.model_dump()
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[feature_columns]

    prediction = model.predict(input_df)[0]

    if prediction == -1:
        anomaly_result = "Anomaly"
    else:
        anomaly_result = "Normal"

    anomaly_score = float(
        model.named_steps["model"].decision_function(
            model.named_steps["scaler"].transform(input_df)
        )[0]
    )

    risk_level = "High" if anomaly_result == "Anomaly" else "Low"

    if anomaly_result == "Anomaly":
        recommendation_text = (
            "This operation looks abnormal. Review waiting time, asset utilization, "
            "and demand conditions."
        )
    else:
        recommendation_text = "This operation looks normal. No immediate action required."

    save_anomaly_result(
        waiting_time=input_dict["Waiting_Time"],
        asset_utilization=input_dict["Asset_Utilization"],
        demand_forecast=input_dict["Demand_Forecast"],
        anomaly_result=anomaly_result,
        anomaly_score=anomaly_score,
        risk_level=risk_level,
        recommendation_text=recommendation_text,
    )

    return {
        "model_used": model_name,
        "anomaly_result": anomaly_result,
        "anomaly_score": round(anomaly_score, 4),
        "risk_level": risk_level,
        "recommendation_text": recommendation_text,
    }


def forecast_demand(months_ahead: int = 6):
    create_tables()

    if months_ahead < 1:
        months_ahead = 1

    if months_ahead > 24:
        months_ahead = 24

    model_package = load_forecasting_model()

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]
    history_df = model_package["last_data"].copy()
    best_model_name = model_package["best_model_name"]

    history_df["date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("date").reset_index(drop=True)

    future_results = []

    working_df = history_df[["date", "demand"]].copy()
    last_date = working_df["date"].max()

    for step in range(1, months_ahead + 1):
        future_date = last_date + pd.DateOffset(months=step)

        temp_df = working_df.copy()

        new_row = {
            "date": future_date,
            "demand": None,
        }

        temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)

        temp_df["year"] = temp_df["date"].dt.year
        temp_df["month_number"] = temp_df["date"].dt.month
        temp_df["quarter"] = temp_df["date"].dt.quarter

        last_trend = int(history_df["trend"].iloc[-1])

        temp_df["trend"] = range(
            last_trend - len(working_df) + 1,
            last_trend - len(working_df) + 1 + len(temp_df),
        )

        temp_df["lag_1"] = temp_df["demand"].shift(1)
        temp_df["lag_2"] = temp_df["demand"].shift(2)
        temp_df["lag_3"] = temp_df["demand"].shift(3)
        temp_df["lag_12"] = temp_df["demand"].shift(12)

        temp_df["rolling_mean_3"] = temp_df["demand"].shift(1).rolling(window=3).mean()
        temp_df["rolling_mean_6"] = temp_df["demand"].shift(1).rolling(window=6).mean()
        temp_df["rolling_mean_12"] = temp_df["demand"].shift(1).rolling(window=12).mean()

        prediction_input = temp_df.iloc[[-1]][feature_columns]

        predicted_demand = float(model.predict(prediction_input)[0])
        previous_demand = float(working_df["demand"].iloc[-1])

        recommendation = generate_forecast_recommendation(
            forecasted_demand=predicted_demand,
            previous_demand=previous_demand,
        )

        result = {
            "forecast_month": future_date.strftime("%Y-%m"),
            "forecasted_demand": round(predicted_demand, 2),
            "model_used": best_model_name,
            "risk_level": recommendation["risk_level"],
            "demand_change": recommendation["demand_change"],
            "demand_change_percentage": recommendation["demand_change_percentage"],
            "recommendation_text": recommendation["recommendation_text"],
        }

        future_results.append(result)

        save_demand_forecast(
            forecast_month=result["forecast_month"],
            forecasted_demand=result["forecasted_demand"],
            model_used=best_model_name,
            recommendation_text=result["recommendation_text"],
        )

        working_df = pd.concat(
            [
                working_df,
                pd.DataFrame(
                    [
                        {
                            "date": future_date,
                            "demand": predicted_demand,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return {
        "model_used": best_model_name,
        "months_forecasted": months_ahead,
        "forecast": future_results,
    }
def recommend_action(input_data):
    create_tables()

    input_dict = input_data.model_dump()

    recommendation = generate_delay_recommendation(
        delay_probability=input_dict["delay_probability"],
        traffic_status=input_dict["traffic_status"],
        waiting_time=input_dict["waiting_time"],
        asset_utilization=input_dict["asset_utilization"],
        demand_forecast=input_dict["demand_forecast"],
        anomaly_result=input_dict["anomaly_result"],
    )

    save_recommendation(
        module_name="Recommendation Engine",
        risk_level=recommendation["risk_level"],
        recommendation_text=recommendation["recommendation_text"],
    )

    return recommendation