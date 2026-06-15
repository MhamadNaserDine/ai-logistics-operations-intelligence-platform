import sqlite3
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DB_FILE = BASE_DIR / "database" / "logistics_platform.db"

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)

def view_table(table_name):
    connection = sqlite3.connect(DB_FILE)

    query = f"""
    SELECT *
    FROM {table_name}
    ORDER BY id DESC
    LIMIT 20
    """

    df = pd.read_sql_query(query, connection)
    connection.close()

    print("\n" + "=" * 70)
    print(f"Table: {table_name}")
    print("=" * 70)
    print(df)


def main():
    print(f"Database file: {DB_FILE}")

    view_table("delay_predictions")
    view_table("demand_forecasts")
    view_table("anomaly_results")
    view_table("recommendations")


if __name__ == "__main__":
    main()