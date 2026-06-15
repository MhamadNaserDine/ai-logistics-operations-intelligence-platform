import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = BASE_DIR / "data" / "raw" / "container_throughput.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "forecasting_data.csv"


def prepare_forecasting_data():
    print("=" * 70)
    print("Preparing container demand forecasting dataset")
    print("=" * 70)

    if not RAW_FILE.exists():
        print(f"ERROR: File not found: {RAW_FILE}")
        return

    df = pd.read_csv(RAW_FILE)

    print(f"Original shape: {df.shape}")
    print("\nOriginal columns:")
    print(df.columns.tolist())

    required_columns = ["month", "container_throughput"]

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print("ERROR: Missing required columns:")
        for col in missing_columns:
            print(f"- {col}")
        return

    # Convert month column to datetime
    df["date"] = pd.to_datetime(df["month"])

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Rename target column to a clearer name
    df = df.rename(columns={"container_throughput": "demand"})

    # Create date-based features
    df["year"] = df["date"].dt.year
    df["month_number"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    # Trend feature: 1, 2, 3, ...
    df["trend"] = range(1, len(df) + 1)

    # Lag features
    df["lag_1"] = df["demand"].shift(1)
    df["lag_2"] = df["demand"].shift(2)
    df["lag_3"] = df["demand"].shift(3)
    df["lag_12"] = df["demand"].shift(12)

    # Rolling average features
    df["rolling_mean_3"] = df["demand"].shift(1).rolling(window=3).mean()
    df["rolling_mean_6"] = df["demand"].shift(1).rolling(window=6).mean()
    df["rolling_mean_12"] = df["demand"].shift(1).rolling(window=12).mean()

    # Remove rows with missing values created by lag and rolling features
    df = df.dropna().reset_index(drop=True)

    # Select final columns
    final_columns = [
        "date",
        "demand",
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

    df = df[final_columns]

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)

    print("\nProcessed forecasting dataset saved successfully.")
    print(f"Saved to: {PROCESSED_FILE}")
    print(f"Final shape: {df.shape}")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nLast 5 rows:")
    print(df.tail())

    print("\nMissing values:")
    print(df.isnull().sum())


if __name__ == "__main__":
    prepare_forecasting_data()