from database import (
    create_tables,
    save_delay_prediction,
    save_demand_forecast,
    save_anomaly_result,
    save_recommendation,
    fetch_table,
)


def print_table(table_name):
    columns, rows = fetch_table(table_name, limit=5)

    print("\n" + "=" * 70)
    print(f"Table: {table_name}")
    print("=" * 70)

    print(columns)

    for row in rows:
        print(row)


def main():
    print("=" * 70)
    print("Testing SQLite database")
    print("=" * 70)

    create_tables()

    save_delay_prediction(
        asset_id="Truck_7",
        traffic_status="Heavy",
        waiting_time=70,
        asset_utilization=88,
        demand_forecast=340,
        prediction="Delayed",
        delay_probability=0.91,
        risk_level="High",
        recommendation_text="Prioritize shipment and assign backup truck.",
    )

    save_demand_forecast(
        forecast_month="2026-05",
        forecasted_demand=3500.25,
        model_used="Linear Regression",
        recommendation_text="Prepare additional container capacity.",
    )

    save_anomaly_result(
        waiting_time=120,
        asset_utilization=10,
        demand_forecast=500,
        anomaly_result="Anomaly",
        anomaly_score=-0.12,
        risk_level="High",
        recommendation_text="Escalate this record to the operations team.",
    )

    save_recommendation(
        module_name="Delay Prediction",
        risk_level="High",
        recommendation_text="Prioritize shipment and assign backup truck.",
    )

    print("\nTest data saved successfully.")

    print_table("delay_predictions")
    print_table("demand_forecasts")
    print_table("anomaly_results")
    print_table("recommendations")


if __name__ == "__main__":
    main()