# AI Logistics Operations Intelligence Platform

An end-to-end AI-powered logistics decision-support platform that combines machine learning, forecasting, anomaly detection, recommendations, FastAPI, Streamlit, SQLite, and Docker.

The system helps logistics teams predict shipment delays, forecast future container demand, detect abnormal operations, and generate recommended operational actions.

---

## Project Overview

The AI Logistics Operations Intelligence Platform is designed to simulate a real logistics AI system used by operations teams and decision-makers.

Instead of building only a machine learning notebook, this project provides a complete production-style workflow:

* Data processing
* Model training
* Shipment delay prediction
* Container demand forecasting
* Anomaly detection
* Rule-based recommendation engine
* FastAPI backend
* Streamlit dashboard
* SQLite database
* Docker deployment

---

## Problem Statement

Logistics companies handle many daily operations such as shipment movement, asset usage, container demand, traffic conditions, and delivery performance. These operations can be affected by delays, abnormal patterns, congestion, and poor resource allocation.

This project solves this problem by building an AI platform that helps answer four key questions:

1. Will a shipment be delayed?
2. What will future container demand look like?
3. Is there any abnormal logistics operation?
4. What action should the company take?

---

## Main Features

### Shipment Delay Prediction

Predicts whether a shipment is likely to be delayed using operational features such as traffic status, waiting time, asset utilization, demand forecast, inventory level, and time-based features.

### Container Demand Forecasting

Forecasts future monthly container demand using time-series features such as lag values, rolling averages, trend, seasonality, and month-based indicators.

### Anomaly Detection

Detects abnormal logistics operations using Isolation Forest. The model identifies unusual records based on operational behavior.

### Recommendation Engine

Converts AI outputs into business recommendations. The system generates risk levels, reasons, and recommended actions for logistics decision-making.

### Dashboard

A Streamlit dashboard allows users to interact with the full system visually.

### API Backend

A FastAPI backend exposes the AI services through REST API endpoints.

### Database

SQLite stores predictions, forecasts, anomaly results, and recommendations.

### Docker Support

The project can be run using Docker Compose with separate containers for the API and dashboard.

---

## System Architecture

```text
User
 ↓
Streamlit Dashboard
 ↓
FastAPI Backend
 ↓
Machine Learning Models
 ↓
SQLite Database
```

The dashboard sends user inputs to FastAPI. FastAPI loads the trained models, returns predictions, saves results in the database, and sends the response back to the dashboard.

---

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* FastAPI
* Streamlit
* Plotly
* SQLite
* Joblib
* Docker
* Docker Compose

---

## Machine Learning Models

### Delay Prediction Models

The project compares multiple classification models:

* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier

The best model is selected based on classification metrics such as accuracy, precision, recall, F1-score, and ROC-AUC.

### Demand Forecasting Models

The project compares multiple regression models:

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

The best model is selected based on forecasting error metrics such as MAE, RMSE, and MAPE.

### Anomaly Detection Model

The anomaly detection module uses:

* Isolation Forest

The model detects unusual logistics records. With contamination set to 0.05, the model assumes that around 5% of records may be abnormal.

---

## Dashboard Screenshots

### Overview

![Overview 1](dashboard/assets/screenshots/overview_1.png)

![Overview 2](dashboard/assets/screenshots/overview_2.png)

![Overview 3](dashboard/assets/screenshots/overview_3.png)

### Delay Prediction

![Delay Prediction 1](dashboard/assets/screenshots/delay_prediction_1.png)

![Delay Prediction 2](dashboard/assets/screenshots/delay_prediction_2.png)

### Demand Forecasting

![Demand Forecasting 1](dashboard/assets/screenshots/demand_forecasting_1.png)

![Demand Forecasting 2](dashboard/assets/screenshots/demand_forecasting_2.png)

![Demand Forecasting 3](dashboard/assets/screenshots/demand_forecasting_3.png)

### Anomaly Detection

![Anomaly Detection 1](dashboard/assets/screenshots/anomaly_detection_1.png)

![Anomaly Detection 2](dashboard/assets/screenshots/anomaly_detection_2.png)

![Anomaly Detection 3](dashboard/assets/screenshots/anomaly_detection_3.png)

### Recommendations

![Recommendations](dashboard/assets/screenshots/recommendations_1.png)

### Model Performance

![Model Performance](dashboard/assets/screenshots/model_performance_1.png)

### Data Explorer

![Data Explorer 1](dashboard/assets/screenshots/data_explorer_1.png)

![Data Explorer 2](dashboard/assets/screenshots/data_explorer_2.png)

![Data Explorer 3](dashboard/assets/screenshots/data_explorer_3.png)

---

## API Endpoints

The FastAPI backend provides the following endpoints:

| Method | Endpoint            | Description                       |
| ------ | ------------------- | --------------------------------- |
| GET    | `/`                 | API welcome route                 |
| GET    | `/health`           | Check API status                  |
| GET    | `/model-info`       | View model information            |
| POST   | `/predict-delay`    | Predict shipment delay            |
| GET    | `/forecast-demand`  | Forecast container demand         |
| POST   | `/detect-anomaly`   | Detect abnormal operation         |
| POST   | `/recommend-action` | Generate logistics recommendation |

FastAPI documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## How to Run with Docker

Make sure Docker Desktop is running.

From the project folder, run:

```bash
docker compose up --build
```

Open the dashboard:

```text
http://127.0.0.1:8501
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

To stop the containers:

```bash
docker compose down
```

---

## How to Run Locally

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run FastAPI:

```bash
uvicorn api.main:app --reload
```

Run Streamlit dashboard in another terminal:

```bash
streamlit run dashboard/app.py
```

---

## Project Structure

```text
ai-logistics-operations-intelligence-platform
│
├── api
│   ├── main.py
│   ├── schemas.py
│   └── services.py
│
├── dashboard
│   ├── app.py
│   └── assets
│       ├── style.css
│       └── screenshots
│
├── data
│   ├── raw
│   └── processed
│
├── database
│   ├── database.py
│   ├── init_db.py
│   └── view_database.py
│
├── models
│   ├── delay_prediction_model.pkl
│   ├── demand_forecasting_model.pkl
│   └── anomaly_detection_model.pkl
│
├── reports
│
├── src
│   ├── data_processing
│   ├── models
│   └── recommendation
│
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Database Tables

The SQLite database stores system outputs in the following tables:

* `delay_predictions`
* `demand_forecasts`
* `anomaly_results`
* `recommendations`

This allows the dashboard to show recent prediction history and saved AI results.

---

## Business Value

This project demonstrates how AI can support logistics operations by:

* Reducing delay risk
* Improving demand planning
* Detecting unusual operations
* Supporting better resource allocation
* Turning predictions into actions
* Providing a full dashboard for decision-makers

---

## Future Work

Possible future improvements:

* Add real-time shipment tracking data
* Add user authentication
* Deploy the system to cloud services
* Add automated model retraining
* Add advanced time-series forecasting models
* Add explainable AI for model interpretation
* Connect the system to live logistics APIs

---

## Author

**Mhamad Naser Dine**

AI Engineer | Machine Learning | Data Science | Logistics AI
