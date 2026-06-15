import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "anomaly_data.csv"

MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_FILE = MODEL_DIR / "anomaly_detection_model.pkl"
RESULTS_FILE = REPORTS_DIR / "anomaly_detection_results.csv"


def train_anomaly_model():
    print("=" * 70)
    print("Training anomaly detection models")
    print("=" * 70)

    if not DATA_FILE.exists():
        print(f"ERROR: File not found: {DATA_FILE}")
        print("Please run: python src\\data_processing\\prepare_anomaly_data.py")
        return

    df = pd.read_csv(DATA_FILE)

    print(f"Dataset shape: {df.shape}")

    feature_columns = [
        "Inventory_Level",
        "Temperature",
        "Humidity",
        "Waiting_Time",
        "User_Transaction_Amount",
        "User_Purchase_Frequency",
        "Asset_Utilization",
        "Demand_Forecast",
        "Hour",
        "Month",
        "DayOfWeek",
        "Logistics_Delay",
    ]

    missing_columns = [col for col in feature_columns if col not in df.columns]

    if missing_columns:
        print("ERROR: Missing columns:")
        for col in missing_columns:
            print(f"- {col}")
        return

    X = df[feature_columns].copy()

    # -----------------------------
    # 1. Isolation Forest
    # -----------------------------
    isolation_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.05,
                    random_state=42,
                ),
            ),
        ]
    )

    isolation_pipeline.fit(X)

    isolation_predictions = isolation_pipeline.predict(X)
    isolation_scores = isolation_pipeline.named_steps["model"].decision_function(
        isolation_pipeline.named_steps["scaler"].transform(X)
    )

    # Isolation Forest returns:
    # 1 = normal
    # -1 = anomaly
    df["isolation_forest_result"] = np.where(
        isolation_predictions == -1,
        "Anomaly",
        "Normal"
    )

    df["isolation_forest_score"] = isolation_scores

    # -----------------------------
    # 2. Local Outlier Factor
    # -----------------------------
    lof_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LocalOutlierFactor(
                    n_neighbors=20,
                    contamination=0.05,
                ),
            ),
        ]
    )

    lof_predictions = lof_pipeline.fit_predict(X)

    df["lof_result"] = np.where(
        lof_predictions == -1,
        "Anomaly",
        "Normal"
    )

    # -----------------------------
    # 3. Z-score baseline
    # -----------------------------
    numeric_df = X.copy()

    z_scores = np.abs((numeric_df - numeric_df.mean()) / numeric_df.std())

    # If any feature has z-score greater than 3, mark as anomaly
    df["z_score_result"] = np.where(
        (z_scores > 3).any(axis=1),
        "Anomaly",
        "Normal"
    )

    # Count results
    print("\nIsolation Forest results:")
    print(df["isolation_forest_result"].value_counts())

    print("\nLocal Outlier Factor results:")
    print(df["lof_result"].value_counts())

    print("\nZ-score baseline results:")
    print(df["z_score_result"].value_counts())

    # Save model and results
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": isolation_pipeline,
            "feature_columns": feature_columns,
            "model_name": "Isolation Forest",
            "contamination": 0.05,
        },
        MODEL_FILE,
    )

    df.to_csv(RESULTS_FILE, index=False)

    print("\n" + "=" * 70)
    print("Anomaly detection training completed")
    print("=" * 70)

    print(f"\nSaved anomaly model to:")
    print(MODEL_FILE)

    print(f"\nSaved anomaly results to:")
    print(RESULTS_FILE)

    print("\nFirst 10 results:")
    print(
        df[
            [
                "Waiting_Time",
                "Asset_Utilization",
                "Demand_Forecast",
                "Logistics_Delay",
                "isolation_forest_result",
                "isolation_forest_score",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    train_anomaly_model()