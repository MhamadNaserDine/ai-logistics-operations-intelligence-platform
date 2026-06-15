import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = BASE_DIR / "data" / "raw" / "shipping_data.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "delay_model_data.csv"


def prepare_delay_data():
    print("=" * 60)
    print("Preparing shipment delay dataset")
    print("=" * 60)

    if not RAW_FILE.exists():
        print(f"ERROR: File not found: {RAW_FILE}")
        return

    df = pd.read_csv(RAW_FILE)

    print(f"Original shape: {df.shape}")

    # Remove duplicate rows
    df = df.drop_duplicates()
    print(f"Shape after removing duplicates: {df.shape}")

    # Check required target column
    target_column = "Logistics_Delay"

    if target_column not in df.columns:
        print(f"ERROR: Target column '{target_column}' not found.")
        return

    # Remove rows with missing values
    df = df.dropna()
    print(f"Shape after removing missing values: {df.shape}")

    # Make sure target is integer
    df[target_column] = df[target_column].astype(int)

    # Define expected columns
    feature_columns = [
        "Asset_ID",
        "Latitude",
        "Longitude",
        "Inventory_Level",
        "Temperature",
        "Humidity",
        "Traffic_Status",
        "Waiting_Time",
        "User_Transaction_Amount",
        "User_Purchase_Frequency",
        "Asset_Utilization",
        "Demand_Forecast",
        "Hour",
        "Month",
        "DayOfWeek",
    ]

    final_columns = feature_columns + [target_column]

    # Check if all columns exist
    missing_columns = [col for col in final_columns if col not in df.columns]

    if missing_columns:
        print("ERROR: Missing columns:")
        for col in missing_columns:
            print(f"- {col}")
        return

    # Keep only useful columns
    df = df[final_columns]

    # Save processed file
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)

    print("\nProcessed delay dataset saved successfully.")
    print(f"Saved to: {PROCESSED_FILE}")
    print(f"Final shape: {df.shape}")

    print("\nTarget distribution:")
    print(df[target_column].value_counts())

    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    prepare_delay_data()