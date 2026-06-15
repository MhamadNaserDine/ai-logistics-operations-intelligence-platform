import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_FILE = BASE_DIR / "models" / "demand_forecasting_model.pkl"
OUTPUT_FILE = BASE_DIR / "reports" / "future_demand_forecast.csv"


def forecast_future_demand(months_ahead=6):
    print("=" * 70)
    print("Testing future container demand forecasting model")
    print("=" * 70)

    if not MODEL_FILE.exists():
        print(f"ERROR: Model file not found: {MODEL_FILE}")
        print("Please run: python src\\models\\train_forecasting_model.py")
        return

    model_package = joblib.load(MODEL_FILE)

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]
    history_df = model_package["last_data"].copy()
    best_model_name = model_package["best_model_name"]

    history_df["date"] = pd.to_datetime(history_df["date"])
    history_df = history_df.sort_values("date").reset_index(drop=True)

    print(f"Loaded model: {best_model_name}")
    print(f"Forecasting next {months_ahead} months")

    future_results = []

    # We keep historical + predicted demand here
    working_df = history_df[["date", "demand"]].copy()

    last_date = working_df["date"].max()

    for step in range(1, months_ahead + 1):
        future_date = last_date + pd.DateOffset(months=step)

        temp_df = working_df.copy()

        new_row = {
            "date": future_date,
            "demand": None
        }

        temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)

        temp_df["year"] = temp_df["date"].dt.year
        temp_df["month_number"] = temp_df["date"].dt.month
        temp_df["quarter"] = temp_df["date"].dt.quarter

        # Continue trend from the last saved data
        last_trend = int(history_df["trend"].iloc[-1])
        temp_df["trend"] = range(
            last_trend - len(working_df) + 1,
            last_trend - len(working_df) + 1 + len(temp_df)
        )

        temp_df["lag_1"] = temp_df["demand"].shift(1)
        temp_df["lag_2"] = temp_df["demand"].shift(2)
        temp_df["lag_3"] = temp_df["demand"].shift(3)
        temp_df["lag_12"] = temp_df["demand"].shift(12)

        temp_df["rolling_mean_3"] = temp_df["demand"].shift(1).rolling(window=3).mean()
        temp_df["rolling_mean_6"] = temp_df["demand"].shift(1).rolling(window=6).mean()
        temp_df["rolling_mean_12"] = temp_df["demand"].shift(1).rolling(window=12).mean()

        prediction_input = temp_df.iloc[[-1]][feature_columns]

        predicted_demand = model.predict(prediction_input)[0]

        future_results.append(
            {
                "forecast_month": future_date.strftime("%Y-%m"),
                "forecasted_demand": round(float(predicted_demand), 2),
                "model_used": best_model_name
            }
        )

        # Add predicted value to working history for next prediction
        working_df = pd.concat(
            [
                working_df,
                pd.DataFrame(
                    [
                        {
                            "date": future_date,
                            "demand": predicted_demand
                        }
                    ]
                )
            ],
            ignore_index=True
        )

    results_df = pd.DataFrame(future_results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\nFuture forecast results:")
    print(results_df)

    print(f"\nSaved future forecast to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    forecast_future_demand(months_ahead=6)