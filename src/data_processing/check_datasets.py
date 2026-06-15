import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

SHIPPING_FILE = BASE_DIR / "data" / "raw" / "shipping_data.csv"
CONTAINER_FILE = BASE_DIR / "data" / "raw" / "container_throughput.csv"


def check_file(file_path, dataset_name):
    print("=" * 60)
    print(f"Checking dataset: {dataset_name}")
    print("=" * 60)

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"ERROR reading file: {e}")
        return

    print(f"File path: {file_path}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    for col in df.columns:
        print(f"- {col}")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nData types:")
    print(df.dtypes)


def main():
    check_file(SHIPPING_FILE, "Shipping Data")
    check_file(CONTAINER_FILE, "Container Throughput Data")


if __name__ == "__main__":
    main()