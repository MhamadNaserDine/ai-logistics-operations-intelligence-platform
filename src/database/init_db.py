from database import create_tables, DB_FILE


def main():
    print("=" * 70)
    print("Initializing SQLite database")
    print("=" * 70)

    create_tables()

    print("\nDatabase created successfully.")
    print(f"Database file: {DB_FILE}")

    print("\nTables created:")
    print("- delay_predictions")
    print("- demand_forecasts")
    print("- anomaly_results")
    print("- recommendations")


if __name__ == "__main__":
    main()