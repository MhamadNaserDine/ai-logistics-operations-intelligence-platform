import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "forecasting_data.csv"

MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

BEST_MODEL_FILE = MODEL_DIR / "demand_forecasting_model.pkl"
RESULTS_FILE = REPORTS_DIR / "forecasting_model_results.csv"


def mean_absolute_percentage_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def train_forecasting_models():
    print("=" * 70)
    print("Training container demand forecasting models")
    print("=" * 70)

    if not DATA_FILE.exists():
        print(f"ERROR: Processed data file not found: {DATA_FILE}")
        print("Please run: python src\\data_processing\\prepare_forecasting_data.py")
        return

    df = pd.read_csv(DATA_FILE)

    print(f"Dataset shape: {df.shape}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    target_column = "demand"

    feature_columns = [
        "year",
        "month_number",
        "quarter",
        "trend",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_12",
        "rolling_mean_3",
        "rolling_mean_6",
        "rolling_mean_12",
    ]

    X = df[feature_columns]
    y = df[target_column]

    # Time-based split: first 80% train, last 20% test
    split_index = int(len(df) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    test_dates = df["date"].iloc[split_index:]

    print(f"\nTraining rows: {X_train.shape[0]}")
    print(f"Testing rows: {X_test.shape[0]}")

    print("\nTraining date range:")
    print(f"{df['date'].iloc[0].date()} to {df['date'].iloc[split_index - 1].date()}")

    print("\nTesting date range:")
    print(f"{df['date'].iloc[split_index].date()} to {df['date'].iloc[-1].date()}")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            random_state=42
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            objective="reg:squarederror"
        ),
    }

    results = []
    predictions_output = pd.DataFrame({
        "date": test_dates.values,
        "actual_demand": y_test.values,
    })

    best_model_name = None
    best_model = None
    best_mape = float("inf")

    for model_name, model in models.items():
        print("\n" + "=" * 70)
        print(f"Training model: {model_name}")
        print("=" * 70)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = mean_absolute_percentage_error(y_test, y_pred)

        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAPE: {mape:.2f}%")

        results.append(
            {
                "model": model_name,
                "mae": mae,
                "rmse": rmse,
                "mape": mape,
            }
        )

        predictions_output[model_name] = y_pred

        if mape < best_mape:
            best_mape = mape
            best_model_name = model_name
            best_model = model

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="mape", ascending=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": best_model,
            "feature_columns": feature_columns,
            "last_data": df.tail(12),
            "best_model_name": best_model_name,
        },
        BEST_MODEL_FILE
    )

    results_df.to_csv(RESULTS_FILE, index=False)

    predictions_file = REPORTS_DIR / "forecasting_predictions.csv"
    predictions_output.to_csv(predictions_file, index=False)

    print("\n" + "=" * 70)
    print("Training completed")
    print("=" * 70)

    print("\nModel comparison results:")
    print(results_df)

    print(f"\nBest model: {best_model_name}")
    print(f"Best MAPE: {best_mape:.2f}%")

    print(f"\nSaved best model to:")
    print(BEST_MODEL_FILE)

    print(f"\nSaved results to:")
    print(RESULTS_FILE)

    print(f"\nSaved test predictions to:")
    print(predictions_file)


if __name__ == "__main__":
    train_forecasting_models()