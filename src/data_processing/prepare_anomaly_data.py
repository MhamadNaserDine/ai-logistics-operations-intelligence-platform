import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "delay_model_data.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "anomaly_data.csv"


def prepare_anomaly_data():
    print("=" * 70)
    print("Preparing anomaly detection dataset")
    print("=" * 70)

    if not INPUT_FILE.exists():
        print(f"ERROR: File not found: {INPUT_FILE}")
        print("Please run: python src\\data_processing\\prepare_delay_data.py")
        return

    df = pd.read_csv(INPUT_FILE)

    print(f"Original shape: {df.shape}")

    # Columns useful for anomaly detection
    anomaly_columns = [
        "Inventory_Level",
        "Temperature",
        "Humidity",
        "Waiting_Time",
        "User_Transaction_Amount",
        "User_Purchase_Frequency",
        "Asset_Utilization",
        "Demand_Forecast",
        "Hour",
        "Month",
        "DayOfWeek",
        "Logistics_Delay"
    ]

    missing_columns = [col for col in anomaly_columns if col not in df.columns]

    if missing_columns:
        print("ERROR: Missing columns:")
        for col in missing_columns:
            print(f"- {col}")
        return

    anomaly_df = df[anomaly_columns].copy()

    # Remove duplicates and missing values
    anomaly_df = anomaly_df.drop_duplicates()
    anomaly_df = anomaly_df.dropna()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    anomaly_df.to_csv(OUTPUT_FILE, index=False)

    print("\nAnomaly dataset saved successfully.")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Final shape: {anomaly_df.shape}")

    print("\nFirst 5 rows:")
    print(anomaly_df.head())

    print("\nMissing values:")
    print(anomaly_df.isnull().sum())

    print("\nBasic statistics:")
    print(anomaly_df.describe())


if __name__ == "__main__":
    prepare_anomaly_data()