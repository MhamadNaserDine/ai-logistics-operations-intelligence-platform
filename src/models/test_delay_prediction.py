import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_FILE = BASE_DIR / "models" / "delay_prediction_model.pkl"


def test_delay_prediction():
    print("=" * 60)
    print("Testing saved shipment delay prediction model")
    print("=" * 60)

    if not MODEL_FILE.exists():
        print(f"ERROR: Model file not found: {MODEL_FILE}")
        print("Please run: python src\\models\\train_delay_model.py")
        return

    model = joblib.load(MODEL_FILE)

    sample_shipment = pd.DataFrame([
        {
            "Asset_ID": "Truck_7",
            "Latitude": 33.8938,
            "Longitude": 35.5018,
            "Inventory_Level": 120,
            "Temperature": 25.5,
            "Humidity": 60.0,
            "Traffic_Status": "Heavy",
            "Waiting_Time": 45,
            "User_Transaction_Amount": 500,
            "User_Purchase_Frequency": 3,
            "Asset_Utilization": 75.0,
            "Demand_Forecast": 220,
            "Hour": 14,
            "Month": 6,
            "DayOfWeek": 2,
        }
    ])

    prediction = model.predict(sample_shipment)[0]
    probability = model.predict_proba(sample_shipment)[0][1]

    print("\nSample shipment:")
    print(sample_shipment)

    print("\nPrediction result:")

    if prediction == 1:
        print("Prediction: Delayed")
    else:
        print("Prediction: Not Delayed")

    print(f"Delay probability: {probability:.2%}")


if __name__ == "__main__":
    test_delay_prediction()