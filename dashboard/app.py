import os
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="AI Logistics Operations Intelligence Platform",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Paths and API Config
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

STYLE_FILE = BASE_DIR / "dashboard" / "assets" / "style.css"

DELAY_DATA_FILE = BASE_DIR / "data" / "processed" / "delay_model_data.csv"
FORECASTING_DATA_FILE = BASE_DIR / "data" / "processed" / "forecasting_data.csv"

ANOMALY_RESULTS_FILE = BASE_DIR / "reports" / "anomaly_detection_results.csv"
DELAY_RESULTS_FILE = BASE_DIR / "reports" / "delay_model_results.csv"
FORECASTING_RESULTS_FILE = BASE_DIR / "reports" / "forecasting_model_results.csv"
FORECASTING_PREDICTIONS_FILE = BASE_DIR / "reports" / "forecasting_predictions.csv"

DATABASE_FILE = BASE_DIR / "database" / "logistics_platform.db"


# ============================================================
# Helper Functions
# ============================================================

def load_css(css_file):
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as file:
            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True,
            )


def load_csv(file_path):
    if file_path.exists():
        return pd.read_csv(file_path)
    return pd.DataFrame()


def check_api_status():
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def call_get_endpoint(endpoint, params=None):
    try:
        url = f"{API_BASE_URL}{endpoint}"

        response = requests.get(
            url,
            params=params,
            timeout=30,
        )

        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {
                "error": "API did not return JSON.",
                "url": url,
                "status_code": response.status_code,
                "response_text": response.text,
            }

    except requests.exceptions.RequestException as error:
        return None, {
            "error": str(error),
            "url": f"{API_BASE_URL}{endpoint}",
        }


def call_post_endpoint(endpoint, payload):
    try:
        url = f"{API_BASE_URL}{endpoint}"

        response = requests.post(
            url,
            json=payload,
            timeout=30,
        )

        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, {
                "error": "API did not return JSON.",
                "url": url,
                "status_code": response.status_code,
                "response_text": response.text,
            }

    except requests.exceptions.RequestException as error:
        return None, {
            "error": str(error),
            "url": f"{API_BASE_URL}{endpoint}",
        }


def read_database_table(table_name, limit=20):
    if not DATABASE_FILE.exists():
        return pd.DataFrame()

    try:
        connection = sqlite3.connect(DATABASE_FILE)
        query = f"""
            SELECT *
            FROM {table_name}
            ORDER BY id DESC
            LIMIT {limit}
        """
        df = pd.read_sql_query(query, connection)
        connection.close()
        return df

    except Exception:
        return pd.DataFrame()


def render_metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    st.markdown(
        """
        <div class="main-title">AI Logistics Operations Intelligence Platform</div>
        <div class="subtitle">
        End-to-end AI decision-support system for shipment delay prediction,
        container demand forecasting, anomaly detection, and operational recommendations.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_box(api_online):
    if api_online:
        st.markdown(
            """
            <div class="success-box">
            API Status: Online — FastAPI backend is running successfully.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="danger-box">
            API Status: Offline — Please run the FastAPI backend.
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_api_error(result):
    st.error("API request failed.")

    if isinstance(result, dict):
        if "url" in result:
            st.write("**URL:**")
            st.code(result["url"])

        if "status_code" in result:
            st.write("**Status Code:**")
            st.code(result["status_code"])

        if "error" in result:
            st.write("**Error:**")
            st.code(result["error"])

        if "response_text" in result:
            st.write("**API Response Text:**")
            st.code(result["response_text"])
    else:
        st.write(result)


# ============================================================
# Load CSS
# ============================================================

load_css(STYLE_FILE)


# ============================================================
# Load Data
# ============================================================

delay_df = load_csv(DELAY_DATA_FILE)
forecasting_df = load_csv(FORECASTING_DATA_FILE)
anomaly_df = load_csv(ANOMALY_RESULTS_FILE)

delay_results_df = load_csv(DELAY_RESULTS_FILE)
forecasting_results_df = load_csv(FORECASTING_RESULTS_FILE)
forecasting_predictions_df = load_csv(FORECASTING_PREDICTIONS_FILE)

api_online = check_api_status()


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("## 🚢 AI Logistics Platform")
    st.markdown("---")

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Delay Prediction",
            "Demand Forecasting",
            "Anomaly Detection",
            "Recommendations",
            "Model Performance",
            "Data Explorer",
        ],
    )

    st.markdown("---")
    st.markdown("### System Status")

    if api_online:
        st.success("FastAPI Online")
    else:
        st.error("FastAPI Offline")

    st.markdown("### API Base URL")
    st.code(API_BASE_URL)

    st.markdown("---")
    st.caption("Built by Mhamad Naser Dine")


# ============================================================
# Main Header
# ============================================================

render_header()


# ============================================================
# Page 1: Overview
# ============================================================

if selected_page == "Overview":
    st.markdown('<div class="section-title">Executive Overview</div>', unsafe_allow_html=True)
    render_status_box(api_online)

    total_shipments = len(delay_df) if not delay_df.empty else 0
    delayed_shipments = int(delay_df["Logistics_Delay"].sum()) if not delay_df.empty else 0
    delay_rate = (delayed_shipments / total_shipments * 100) if total_shipments > 0 else 0

    total_forecast_records = len(forecasting_df) if not forecasting_df.empty else 0

    anomaly_count = 0
    if not anomaly_df.empty and "isolation_forest_result" in anomaly_df.columns:
        anomaly_count = int((anomaly_df["isolation_forest_result"] == "Anomaly").sum())

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card("Total Shipments", f"{total_shipments:,}", "Records used for delay prediction")

    with col2:
        render_metric_card("Delay Rate", f"{delay_rate:.1f}%", "Historical delayed shipment ratio")

    with col3:
        render_metric_card("Forecast Records", f"{total_forecast_records:,}", "Monthly demand records")

    with col4:
        render_metric_card("Detected Anomalies", f"{anomaly_count:,}", "Isolation Forest flagged records")

    st.markdown("")

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        st.markdown("### Shipment Delay Distribution")

        if not delay_df.empty:
            delay_counts = delay_df["Logistics_Delay"].value_counts().reset_index()
            delay_counts.columns = ["Delay Status", "Count"]
            delay_counts["Delay Status"] = delay_counts["Delay Status"].map(
                {0: "Not Delayed", 1: "Delayed"}
            )

            fig = px.pie(
                delay_counts,
                names="Delay Status",
                values="Count",
                hole=0.45,
                title="Delayed vs Not Delayed Shipments",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Delay dataset not found.")

    with right_col:
        st.markdown("### Platform Modules")

        st.markdown(
            """
            <div class="info-box">
            <b>Shipment Delay Prediction</b><br>
            Predicts whether a shipment is likely to be delayed.
            </div>

            <div class="info-box">
            <b>Container Demand Forecasting</b><br>
            Forecasts future monthly container demand.
            </div>

            <div class="info-box">
            <b>Anomaly Detection</b><br>
            Detects unusual logistics operations.
            </div>

            <div class="info-box">
            <b>Recommendation Engine</b><br>
            Converts AI outputs into operational actions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Container Demand Trend")

    if not forecasting_df.empty:
        forecasting_df["date"] = pd.to_datetime(forecasting_df["date"])

        fig = px.line(
            forecasting_df,
            x="date",
            y="demand",
            title="Historical Container Demand Trend",
            markers=True,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Forecasting dataset not found.")


# ============================================================
# Page 2: Delay Prediction
# ============================================================

elif selected_page == "Delay Prediction":
    st.markdown('<div class="section-title">Shipment Delay Prediction</div>', unsafe_allow_html=True)
    render_status_box(api_online)

    st.markdown(
        """
        <div class="info-box">
        Enter shipment operation details. The model will predict whether the shipment is delayed
        and generate operational recommendations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        asset_id = st.selectbox(
            "Asset ID",
            [
                "Truck_1", "Truck_2", "Truck_3", "Truck_4", "Truck_5",
                "Truck_6", "Truck_7", "Truck_8", "Truck_9", "Truck_10",
            ],
            index=6,
        )
        latitude = st.number_input("Latitude", value=33.8938)
        longitude = st.number_input("Longitude", value=35.5018)
        inventory_level = st.number_input("Inventory Level", min_value=0, value=120)

    with col2:
        temperature = st.number_input("Temperature", value=25.5)
        humidity = st.number_input("Humidity", value=60.0)
        traffic_status = st.selectbox("Traffic Status", ["Clear", "Heavy", "Detour"], index=1)
        waiting_time = st.number_input("Waiting Time", min_value=0, value=45)

    with col3:
        transaction_amount = st.number_input("User Transaction Amount", min_value=0, value=500)
        purchase_frequency = st.number_input("User Purchase Frequency", min_value=0, value=3)
        asset_utilization = st.number_input(
            "Asset Utilization",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
        )
        demand_forecast = st.number_input("Demand Forecast", min_value=0, value=220)

    col4, col5, col6 = st.columns(3)

    with col4:
        hour = st.slider("Hour", min_value=0, max_value=23, value=14)

    with col5:
        month = st.slider("Month", min_value=1, max_value=12, value=6)

    with col6:
        day_of_week = st.slider("Day of Week", min_value=0, max_value=6, value=2)

    payload = {
        "Asset_ID": asset_id,
        "Latitude": latitude,
        "Longitude": longitude,
        "Inventory_Level": inventory_level,
        "Temperature": temperature,
        "Humidity": humidity,
        "Traffic_Status": traffic_status,
        "Waiting_Time": waiting_time,
        "User_Transaction_Amount": transaction_amount,
        "User_Purchase_Frequency": purchase_frequency,
        "Asset_Utilization": asset_utilization,
        "Demand_Forecast": demand_forecast,
        "Hour": hour,
        "Month": month,
        "DayOfWeek": day_of_week,
    }

    if st.button("Predict Shipment Delay"):
        if not api_online:
            st.error("FastAPI is offline. Please start the API.")
        else:
            status_code, result = call_post_endpoint("/predict-delay", payload)

            if status_code == 200:
                st.markdown("### Prediction Result")

                result_col1, result_col2, result_col3 = st.columns(3)

                with result_col1:
                    render_metric_card("Prediction", result["prediction"], "Model output")

                with result_col2:
                    render_metric_card(
                        "Delay Probability",
                        f"{result['delay_probability_percentage']}%",
                        "Risk probability",
                    )

                with result_col3:
                    render_metric_card("Risk Level", result["risk_level"], "Operational risk")

                if result["risk_level"] == "High":
                    st.markdown(
                        f"""
                        <div class="danger-box">
                        High delay risk detected. {result["recommendation_text"]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif result["risk_level"] == "Medium":
                    st.markdown(
                        f"""
                        <div class="warning-box">
                        Medium delay risk detected. {result["recommendation_text"]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="success-box">
                        Low delay risk. {result["recommendation_text"]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("### Reasons")
                for reason in result["reasons"]:
                    st.write(f"- {reason}")

                st.markdown("### Recommended Actions")
                for action in result["recommended_actions"]:
                    st.write(f"- {action}")
            else:
                show_api_error(result)

    st.markdown("### Recent Delay Predictions Saved in Database")
    history_df = read_database_table("delay_predictions", limit=10)

    if not history_df.empty:
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("No delay prediction history yet.")


# ============================================================
# Page 3: Demand Forecasting
# ============================================================

elif selected_page == "Demand Forecasting":
    st.markdown('<div class="section-title">Container Demand Forecasting</div>', unsafe_allow_html=True)
    render_status_box(api_online)

    st.markdown(
        """
        <div class="info-box">
        Forecast future container demand using the best trained forecasting model.
        The model uses lag features, rolling averages, trend, and seasonality.
        </div>
        """,
        unsafe_allow_html=True,
    )

    months = st.slider("Number of months to forecast", min_value=1, max_value=24, value=6)

    if st.button("Generate Demand Forecast"):
        if not api_online:
            st.error("FastAPI is offline. Please start the API.")
        else:
            status_code, result = call_get_endpoint("/forecast-demand", params={"months": months})

            if status_code == 200:
                st.markdown("### Forecast Result")

                forecast_df = pd.DataFrame(result["forecast"])

                col1, col2, col3 = st.columns(3)

                with col1:
                    render_metric_card("Model Used", result["model_used"], "Best forecasting model")

                with col2:
                    render_metric_card("Months Forecasted", result["months_forecasted"], "Forecast horizon")

                with col3:
                    avg_forecast = forecast_df["forecasted_demand"].mean()
                    render_metric_card("Average Forecast", f"{avg_forecast:,.2f}", "Average future demand")

                fig = px.line(
                    forecast_df,
                    x="forecast_month",
                    y="forecasted_demand",
                    markers=True,
                    title="Future Container Demand Forecast",
                )
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(forecast_df, use_container_width=True)

                st.markdown("### Recommendations")
                for _, row in forecast_df.iterrows():
                    st.write(
                        f"**{row['forecast_month']}** — Risk: **{row['risk_level']}** — "
                        f"{row['recommendation_text']}"
                    )
            else:
                show_api_error(result)

    st.markdown("### Historical Demand")

    if not forecasting_df.empty:
        forecasting_df["date"] = pd.to_datetime(forecasting_df["date"])

        fig = px.line(
            forecasting_df,
            x="date",
            y="demand",
            title="Historical Container Throughput",
            markers=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Forecasting dataset not found.")

    st.markdown("### Recent Demand Forecasts Saved in Database")
    forecast_history_df = read_database_table("demand_forecasts", limit=10)

    if not forecast_history_df.empty:
        st.dataframe(forecast_history_df, use_container_width=True)
    else:
        st.info("No demand forecast history yet.")


# ============================================================
# Page 4: Anomaly Detection
# ============================================================

elif selected_page == "Anomaly Detection":
    st.markdown('<div class="section-title">Anomaly Detection</div>', unsafe_allow_html=True)
    render_status_box(api_online)

    st.markdown(
        """
        <div class="info-box">
        Detect unusual logistics operations using Isolation Forest.
        An abnormal record may indicate congestion, poor asset allocation, or operational risk.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        inventory_level = st.number_input("Inventory Level", min_value=0, value=20)
        temperature = st.number_input("Temperature", value=45.0)
        humidity = st.number_input("Humidity", value=95.0)
        waiting_time = st.number_input("Waiting Time", min_value=0, value=180)

    with col2:
        transaction_amount = st.number_input("Transaction Amount", min_value=0, value=950)
        purchase_frequency = st.number_input("Purchase Frequency", min_value=0, value=15)
        asset_utilization = st.number_input(
            "Asset Utilization",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
        )
        demand_forecast = st.number_input("Demand Forecast", min_value=0, value=500)

    with col3:
        hour = st.slider("Operation Hour", min_value=0, max_value=23, value=3)
        month = st.slider("Operation Month", min_value=1, max_value=12, value=12)
        day_of_week = st.slider("Operation Day of Week", min_value=0, max_value=6, value=6)
        logistics_delay = st.selectbox("Logistics Delay", [0, 1], index=1)

    payload = {
        "Inventory_Level": inventory_level,
        "Temperature": temperature,
        "Humidity": humidity,
        "Waiting_Time": waiting_time,
        "User_Transaction_Amount": transaction_amount,
        "User_Purchase_Frequency": purchase_frequency,
        "Asset_Utilization": asset_utilization,
        "Demand_Forecast": demand_forecast,
        "Hour": hour,
        "Month": month,
        "DayOfWeek": day_of_week,
        "Logistics_Delay": logistics_delay,
    }

    if st.button("Detect Anomaly"):
        if not api_online:
            st.error("FastAPI is offline. Please start the API.")
        else:
            status_code, result = call_post_endpoint("/detect-anomaly", payload)

            if status_code == 200:
                st.markdown("### Anomaly Result")

                col1, col2, col3 = st.columns(3)

                with col1:
                    render_metric_card("Result", result["anomaly_result"], "Anomaly model output")

                with col2:
                    render_metric_card("Anomaly Score", result["anomaly_score"], "Lower score means more abnormal")

                with col3:
                    render_metric_card("Risk Level", result["risk_level"], "Operational risk")

                if result["anomaly_result"] == "Anomaly":
                    st.markdown(
                        f"""
                        <div class="danger-box">
                        Anomaly detected. {result["recommendation_text"]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="success-box">
                        Normal operation. {result["recommendation_text"]}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                show_api_error(result)

    st.markdown("### Anomaly Detection Summary")

    if not anomaly_df.empty and "isolation_forest_result" in anomaly_df.columns:
        summary_df = anomaly_df["isolation_forest_result"].value_counts().reset_index()
        summary_df.columns = ["Result", "Count"]

        fig = px.bar(
            summary_df,
            x="Result",
            y="Count",
            title="Normal vs Anomaly Records",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(anomaly_df.head(50), use_container_width=True)
    else:
        st.warning("Anomaly results file not found. Run the anomaly training script first.")

    st.markdown("### Recent Anomaly Results Saved in Database")
    anomaly_history_df = read_database_table("anomaly_results", limit=10)

    if not anomaly_history_df.empty:
        st.dataframe(anomaly_history_df, use_container_width=True)
    else:
        st.info("No anomaly detection history yet.")


# ============================================================
# Page 5: Recommendations
# ============================================================

elif selected_page == "Recommendations":
    st.markdown('<div class="section-title">Recommendation Engine</div>', unsafe_allow_html=True)
    render_status_box(api_online)

    st.markdown(
        """
        <div class="info-box">
        The recommendation engine converts AI predictions into clear business actions.
        This makes the project a decision-support system, not only a prediction tool.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        delay_probability = st.slider("Delay Probability", min_value=0.0, max_value=1.0, value=0.91)
        traffic_status = st.selectbox("Traffic Status", ["Clear", "Heavy", "Detour"], index=1)
        waiting_time = st.number_input("Waiting Time", min_value=0.0, value=70.0)

    with col2:
        asset_utilization = st.number_input(
            "Asset Utilization",
            min_value=0.0,
            max_value=100.0,
            value=88.0,
        )
        demand_forecast = st.number_input("Demand Forecast", min_value=0.0, value=340.0)
        anomaly_result = st.selectbox("Anomaly Result", ["Normal", "Anomaly"], index=1)

    payload = {
        "delay_probability": delay_probability,
        "traffic_status": traffic_status,
        "waiting_time": waiting_time,
        "asset_utilization": asset_utilization,
        "demand_forecast": demand_forecast,
        "anomaly_result": anomaly_result,
    }

    if st.button("Generate Recommendation"):
        if not api_online:
            st.error("FastAPI is offline. Please start the API.")
        else:
            status_code, result = call_post_endpoint("/recommend-action", payload)

            if status_code == 200:
                st.markdown("### Recommendation Result")

                render_metric_card("Risk Level", result["risk_level"], "Recommended operational priority")

                st.markdown("### Reasons")
                for reason in result["reasons"]:
                    st.write(f"- {reason}")

                st.markdown("### Recommended Actions")
                for action in result["recommended_actions"]:
                    st.write(f"- {action}")

                st.markdown(
                    f"""
                    <div class="info-box">
                    <b>Final Recommendation:</b><br>
                    {result["recommendation_text"]}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                show_api_error(result)

    st.markdown("### Recommendation History")
    recommendations_history_df = read_database_table("recommendations", limit=10)

    if not recommendations_history_df.empty:
        st.dataframe(recommendations_history_df, use_container_width=True)
    else:
        st.info("No saved recommendation history yet.")


# ============================================================
# Page 6: Model Performance
# ============================================================

elif selected_page == "Model Performance":
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        [
            "Delay Prediction Models",
            "Forecasting Models",
            "Anomaly Detection Results",
        ]
    )

    with tab1:
        st.markdown("### Delay Prediction Model Comparison")

        if not delay_results_df.empty:
            st.dataframe(delay_results_df, use_container_width=True)

            fig = px.bar(
                delay_results_df,
                x="model",
                y=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
                barmode="group",
                title="Delay Prediction Model Metrics",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Delay model results file not found.")

    with tab2:
        st.markdown("### Forecasting Model Comparison")

        if not forecasting_results_df.empty:
            st.dataframe(forecasting_results_df, use_container_width=True)

            fig = px.bar(
                forecasting_results_df,
                x="model",
                y=["mae", "rmse", "mape"],
                barmode="group",
                title="Forecasting Model Error Comparison",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Forecasting model results file not found.")

        st.markdown("### Forecasting Actual vs Predicted")

        if not forecasting_predictions_df.empty:
            forecasting_predictions_df["date"] = pd.to_datetime(forecasting_predictions_df["date"])

            prediction_columns = [
                col for col in forecasting_predictions_df.columns
                if col not in ["date", "actual_demand"]
            ]

            plot_df = forecasting_predictions_df.melt(
                id_vars=["date", "actual_demand"],
                value_vars=prediction_columns,
                var_name="model",
                value_name="predicted_demand",
            )

            fig = px.line(
                plot_df,
                x="date",
                y="predicted_demand",
                color="model",
                title="Forecasting Model Predictions",
            )
            st.plotly_chart(fig, use_container_width=True)

            actual_fig = px.line(
                forecasting_predictions_df,
                x="date",
                y="actual_demand",
                title="Actual Demand on Test Period",
            )
            st.plotly_chart(actual_fig, use_container_width=True)
        else:
            st.info("Forecasting predictions file not found.")

    with tab3:
        st.markdown("### Anomaly Detection Results")

        if not anomaly_df.empty:
            st.dataframe(anomaly_df.head(100), use_container_width=True)

            if "isolation_forest_result" in anomaly_df.columns:
                summary_df = anomaly_df["isolation_forest_result"].value_counts().reset_index()
                summary_df.columns = ["Result", "Count"]

                fig = px.pie(
                    summary_df,
                    names="Result",
                    values="Count",
                    hole=0.45,
                    title="Isolation Forest Result Distribution",
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Anomaly results file not found.")


# ============================================================
# Page 7: Data Explorer
# ============================================================

elif selected_page == "Data Explorer":
    st.markdown('<div class="section-title">Data Explorer</div>', unsafe_allow_html=True)

    dataset_choice = st.selectbox(
        "Choose Dataset",
        [
            "Delay Model Data",
            "Forecasting Data",
            "Anomaly Results",
            "Delay Model Results",
            "Forecasting Model Results",
            "Database: Delay Predictions",
            "Database: Demand Forecasts",
            "Database: Anomaly Results",
        ],
    )

    if dataset_choice == "Delay Model Data":
        selected_df = delay_df
    elif dataset_choice == "Forecasting Data":
        selected_df = forecasting_df
    elif dataset_choice == "Anomaly Results":
        selected_df = anomaly_df
    elif dataset_choice == "Delay Model Results":
        selected_df = delay_results_df
    elif dataset_choice == "Forecasting Model Results":
        selected_df = forecasting_results_df
    elif dataset_choice == "Database: Delay Predictions":
        selected_df = read_database_table("delay_predictions", limit=100)
    elif dataset_choice == "Database: Demand Forecasts":
        selected_df = read_database_table("demand_forecasts", limit=100)
    elif dataset_choice == "Database: Anomaly Results":
        selected_df = read_database_table("anomaly_results", limit=100)
    else:
        selected_df = pd.DataFrame()

    if not selected_df.empty:
        col1, col2, col3 = st.columns(3)

        with col1:
            render_metric_card("Rows", f"{selected_df.shape[0]:,}", "Dataset rows")

        with col2:
            render_metric_card("Columns", f"{selected_df.shape[1]:,}", "Dataset columns")

        with col3:
            missing_values = int(selected_df.isnull().sum().sum())
            render_metric_card("Missing Values", f"{missing_values:,}", "Total missing cells")

        st.markdown("### Dataset Preview")
        st.dataframe(selected_df, use_container_width=True)

        st.markdown("### Column Names")
        st.write(list(selected_df.columns))

        st.markdown("### Descriptive Statistics")
        st.dataframe(selected_df.describe(include="all"), use_container_width=True)
    else:
        st.warning("No data available for this selection.")