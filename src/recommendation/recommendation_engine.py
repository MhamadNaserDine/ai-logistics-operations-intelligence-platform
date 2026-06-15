def classify_delay_risk(delay_probability: float) -> str:
    """
    Classify delay risk based on probability.
    """

    if delay_probability >= 0.75:
        return "High"
    elif delay_probability >= 0.40:
        return "Medium"
    else:
        return "Low"


def generate_delay_recommendation(
    delay_probability: float,
    traffic_status: str,
    waiting_time: float,
    asset_utilization: float,
    demand_forecast: float,
    anomaly_result: str = "Normal",
) -> dict:
    """
    Generate operational recommendations based on delay prediction,
    logistics features, and anomaly detection result.
    """

    risk_level = classify_delay_risk(delay_probability)

    reasons = []
    actions = []

    # Delay probability rules
    if delay_probability >= 0.75:
        reasons.append("Delay probability is high.")
        actions.append("Prioritize this shipment in the operations queue.")
    elif delay_probability >= 0.40:
        reasons.append("Delay probability is moderate.")
        actions.append("Monitor this shipment closely.")
    else:
        reasons.append("Delay probability is low.")
        actions.append("Continue normal operations.")

    # Traffic rules
    if traffic_status.lower() == "heavy":
        reasons.append("Traffic status is heavy.")
        actions.append("Consider rerouting or assigning a backup truck.")
    elif traffic_status.lower() == "detour":
        reasons.append("Shipment route has a detour.")
        actions.append("Review route plan and update estimated arrival time.")

    # Waiting time rules
    if waiting_time >= 60:
        reasons.append("Waiting time is very high.")
        actions.append("Prioritize loading or unloading for this shipment.")
    elif waiting_time >= 30:
        reasons.append("Waiting time is increasing.")
        actions.append("Check warehouse or port processing status.")

    # Asset utilization rules
    if asset_utilization >= 85:
        reasons.append("Asset utilization is very high.")
        actions.append("Assign additional capacity if available.")
    elif asset_utilization <= 25:
        reasons.append("Asset utilization is very low.")
        actions.append("Review asset allocation and reduce idle resources.")

    # Demand forecast rules
    if demand_forecast >= 300:
        reasons.append("Demand forecast is high.")
        actions.append("Prepare extra container capacity and workforce.")
    elif demand_forecast <= 100:
        reasons.append("Demand forecast is low.")
        actions.append("Avoid over-allocation of trucks or containers.")

    # Anomaly rule
    if anomaly_result.lower() == "anomaly":
        reasons.append("Anomaly detection flagged this operation as unusual.")
        actions.append("Escalate this case for operations review.")

    # Remove duplicate actions
    actions = list(dict.fromkeys(actions))
    reasons = list(dict.fromkeys(reasons))

    recommendation_text = " ".join(actions)

    return {
        "risk_level": risk_level,
        "reasons": reasons,
        "recommended_actions": actions,
        "recommendation_text": recommendation_text,
    }


def generate_forecast_recommendation(
    forecasted_demand: float,
    previous_demand: float
) -> dict:
    """
    Generate recommendation based on demand forecast change.
    """

    change = forecasted_demand - previous_demand
    change_percentage = (change / previous_demand) * 100 if previous_demand != 0 else 0

    reasons = []
    actions = []

    if change_percentage >= 10:
        risk_level = "High"
        reasons.append("Forecasted demand is significantly higher than previous demand.")
        actions.append("Increase container capacity and prepare additional workforce.")
        actions.append("Coordinate with port and transport partners early.")
    elif change_percentage <= -10:
        risk_level = "Medium"
        reasons.append("Forecasted demand is significantly lower than previous demand.")
        actions.append("Reduce unnecessary resource allocation.")
        actions.append("Review container and truck scheduling.")
    else:
        risk_level = "Low"
        reasons.append("Forecasted demand is stable.")
        actions.append("Continue normal capacity planning.")

    return {
        "risk_level": risk_level,
        "demand_change": round(change, 2),
        "demand_change_percentage": round(change_percentage, 2),
        "reasons": reasons,
        "recommended_actions": actions,
        "recommendation_text": " ".join(actions),
    }


def generate_anomaly_recommendation(
    anomaly_result: str,
    anomaly_score: float,
    waiting_time: float,
    asset_utilization: float
) -> dict:
    """
    Generate recommendation based on anomaly detection result.
    """

    reasons = []
    actions = []

    if anomaly_result.lower() == "anomaly":
        risk_level = "High"
        reasons.append("The operation was detected as abnormal.")

        if waiting_time >= 60:
            reasons.append("Waiting time is very high.")
            actions.append("Investigate possible port, warehouse, or loading congestion.")

        if asset_utilization <= 25:
            reasons.append("Asset utilization is very low.")
            actions.append("Review asset assignment and reduce idle capacity.")

        if asset_utilization >= 85:
            reasons.append("Asset utilization is very high.")
            actions.append("Add backup assets or rebalance workload.")

        actions.append("Escalate this record to the operations team for review.")
    else:
        risk_level = "Low"
        reasons.append("The operation looks normal.")
        actions.append("No immediate action required.")

    actions = list(dict.fromkeys(actions))
    reasons = list(dict.fromkeys(reasons))

    return {
        "risk_level": risk_level,
        "anomaly_score": round(float(anomaly_score), 4),
        "reasons": reasons,
        "recommended_actions": actions,
        "recommendation_text": " ".join(actions),
    }