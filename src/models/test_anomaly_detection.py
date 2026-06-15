import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_FILE = BASE_DIR / "models" / "anomaly_detection_model.pkl"


def test_anomaly_detection():
    print("=" * 70)
    print("Testing saved anomaly detection model")
    print("=" * 70)

    if not MODEL_FILE.exists():
        print(f"ERROR: Model file not found: {MODEL_FILE}")
        print("Please run: python src\\models\\train_anomaly_model.py")
        return

    model_package = joblib.load(MODEL_FILE)

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]
    model_name = model_package["model_name"]

    print(f"Loaded model: {model_name}")

    # Normal-looking logistics record
    normal_record = pd.DataFrame([
        {
            "Inventory_Level": 250,
            "Temperature": 25.0,
            "Humidity": 60.0,
            "Waiting_Time": 35,
            "User_Transaction_Amount": 450,
            "User_Purchase_Frequency": 4,
            "Asset_Utilization": 75.0,
            "Demand_Forecast": 220,
            "Hour": 14,
            "Month": 6,
            "DayOfWeek": 2,
            "Logistics_Delay": 0,
        }
    ])

    # Abnormal-looking logistics record
    anomaly_record = pd.DataFrame([
        {
            "Inventory_Level": 20,
            "Temperature": 45.0,
            "Humidity": 95.0,
            "Waiting_Time": 180,
            "User_Transaction_Amount": 950,
            "User_Purchase_Frequency": 15,
            "Asset_Utilization": 5.0,
            "Demand_Forecast": 500,
            "Hour": 3,
            "Month": 12,
            "DayOfWeek": 6,
            "Logistics_Delay": 1,
        }
    ])

    test_records = {
        "Normal sample": normal_record,
        "Anomaly sample": anomaly_record,
    }

    for record_name, record_df in test_records.items():
        record_df = record_df[feature_columns]

        prediction = model.predict(record_df)[0]

        # Isolation Forest:
        # 1 = normal
        # -1 = anomaly
        if prediction == -1:
            result = "Anomaly"
        else:
            result = "Normal"

        # Lower score usually means more abnormal
        score = model.named_steps["model"].decision_function(
            model.named_steps["scaler"].transform(record_df)
        )[0]

        print("\n" + "-" * 70)
        print(record_name)
        print("-" * 70)
        print(record_df)
        print(f"\nResult: {result}")
        print(f"Anomaly score: {score:.4f}")

        if result == "Anomaly":
            print("Explanation: This record looks unusual compared to normal logistics behavior.")
        else:
            print("Explanation: This record looks similar to normal logistics behavior.")


if __name__ == "__main__":
    test_anomaly_detection()