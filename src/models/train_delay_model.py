import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "delay_model_data.csv"

MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

BEST_MODEL_FILE = MODEL_DIR / "delay_prediction_model.pkl"
RESULTS_FILE = REPORTS_DIR / "delay_model_results.csv"


def train_delay_models():
    print("=" * 70)
    print("Training shipment delay prediction models")
    print("=" * 70)

    if not DATA_FILE.exists():
        print(f"ERROR: Processed data file not found: {DATA_FILE}")
        print("Please run: python src\\data_processing\\prepare_delay_data.py")
        return

    df = pd.read_csv(DATA_FILE)

    print(f"Dataset shape: {df.shape}")

    target_column = "Logistics_Delay"

    X = df.drop(columns=[target_column])
    y = df[target_column]

    categorical_features = ["Asset_ID", "Traffic_Status"]

    numerical_features = [
        "Latitude",
        "Longitude",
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
    ]

    print("\nCategorical features:")
    print(categorical_features)

    print("\nNumerical features:")
    print(numerical_features)

    print("\nTarget distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"\nTraining rows: {X_train.shape[0]}")
    print(f"Testing rows: {X_test.shape[0]}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numerical", StandardScaler(), numerical_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            eval_metric="logloss"
        ),
    }

    results = []
    best_model_name = None
    best_model_pipeline = None
    best_f1_score = -1

    for model_name, model in models.items():
        print("\n" + "=" * 70)
        print(f"Training model: {model_name}")
        print("=" * 70)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_proba)
        else:
            roc_auc = None

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        results.append(
            {
                "model": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc": roc_auc,
            }
        )

        if f1 > best_f1_score:
            best_f1_score = f1
            best_model_name = model_name
            best_model_pipeline = pipeline

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="f1_score", ascending=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model_pipeline, BEST_MODEL_FILE)
    results_df.to_csv(RESULTS_FILE, index=False)

    print("\n" + "=" * 70)
    print("Training completed")
    print("=" * 70)

    print("\nModel comparison results:")
    print(results_df)

    print(f"\nBest model: {best_model_name}")
    print(f"Best F1-score: {best_f1_score:.4f}")

    print(f"\nSaved best model to:")
    print(BEST_MODEL_FILE)

    print(f"\nSaved results to:")
    print(RESULTS_FILE)


if __name__ == "__main__":
    train_delay_models()