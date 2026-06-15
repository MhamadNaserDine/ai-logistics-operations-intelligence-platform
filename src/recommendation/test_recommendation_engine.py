from recommendation_engine import (
    generate_delay_recommendation,
    generate_forecast_recommendation,
    generate_anomaly_recommendation,
)


def test_recommendations():
    print("=" * 70)
    print("Testing Recommendation Engine")
    print("=" * 70)

    delay_result = generate_delay_recommendation(
        delay_probability=0.91,
        traffic_status="Heavy",
        waiting_time=70,
        asset_utilization=88,
        demand_forecast=340,
        anomaly_result="Anomaly",
    )

    print("\nDelay recommendation:")
    print(delay_result)

    forecast_result = generate_forecast_recommendation(
        forecasted_demand=3500,
        previous_demand=3000,
    )

    print("\nForecast recommendation:")
    print(forecast_result)

    anomaly_result = generate_anomaly_recommendation(
        anomaly_result="Anomaly",
        anomaly_score=-0.12,
        waiting_time=120,
        asset_utilization=10,
    )

    print("\nAnomaly recommendation:")
    print(anomaly_result)


if __name__ == "__main__":
    test_recommendations()