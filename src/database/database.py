import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parents[2]
DB_FILE = BASE_DIR / "database" / "logistics_platform.db"


def get_connection():
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_FILE)
    return connection


def create_tables():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS delay_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id TEXT,
            traffic_status TEXT,
            waiting_time REAL,
            asset_utilization REAL,
            demand_forecast REAL,
            prediction TEXT,
            delay_probability REAL,
            risk_level TEXT,
            recommendation_text TEXT,
            created_at TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS demand_forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            forecast_month TEXT,
            forecasted_demand REAL,
            model_used TEXT,
            recommendation_text TEXT,
            created_at TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS anomaly_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waiting_time REAL,
            asset_utilization REAL,
            demand_forecast REAL,
            anomaly_result TEXT,
            anomaly_score REAL,
            risk_level TEXT,
            recommendation_text TEXT,
            created_at TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            module_name TEXT,
            risk_level TEXT,
            recommendation_text TEXT,
            created_at TEXT
        )
        """
    )

    connection.commit()
    connection.close()


def save_delay_prediction(
    asset_id,
    traffic_status,
    waiting_time,
    asset_utilization,
    demand_forecast,
    prediction,
    delay_probability,
    risk_level,
    recommendation_text,
):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO delay_predictions (
            asset_id,
            traffic_status,
            waiting_time,
            asset_utilization,
            demand_forecast,
            prediction,
            delay_probability,
            risk_level,
            recommendation_text,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            asset_id,
            traffic_status,
            waiting_time,
            asset_utilization,
            demand_forecast,
            prediction,
            delay_probability,
            risk_level,
            recommendation_text,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )

    connection.commit()
    connection.close()


def save_demand_forecast(
    forecast_month,
    forecasted_demand,
    model_used,
    recommendation_text,
):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO demand_forecasts (
            forecast_month,
            forecasted_demand,
            model_used,
            recommendation_text,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            forecast_month,
            forecasted_demand,
            model_used,
            recommendation_text,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )

    connection.commit()
    connection.close()


def save_anomaly_result(
    waiting_time,
    asset_utilization,
    demand_forecast,
    anomaly_result,
    anomaly_score,
    risk_level,
    recommendation_text,
):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO anomaly_results (
            waiting_time,
            asset_utilization,
            demand_forecast,
            anomaly_result,
            anomaly_score,
            risk_level,
            recommendation_text,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            waiting_time,
            asset_utilization,
            demand_forecast,
            anomaly_result,
            anomaly_score,
            risk_level,
            recommendation_text,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )

    connection.commit()
    connection.close()


def save_recommendation(module_name, risk_level, recommendation_text):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO recommendations (
            module_name,
            risk_level,
            recommendation_text,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            module_name,
            risk_level,
            recommendation_text,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )

    connection.commit()
    connection.close()


def fetch_table(table_name, limit=10):
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        f"""
        SELECT *
        FROM {table_name}
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )

    rows = cursor.fetchall()
    columns = [description[0] for description in cursor.description]

    connection.close()

    return columns, rows