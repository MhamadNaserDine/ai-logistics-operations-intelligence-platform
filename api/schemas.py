from pydantic import BaseModel


class DelayPredictionInput(BaseModel):
    Asset_ID: str
    Latitude: float
    Longitude: float
    Inventory_Level: int
    Temperature: float
    Humidity: float
    Traffic_Status: str
    Waiting_Time: int
    User_Transaction_Amount: int
    User_Purchase_Frequency: int
    Asset_Utilization: float
    Demand_Forecast: int
    Hour: int
    Month: int
    DayOfWeek: int


class AnomalyDetectionInput(BaseModel):
    Inventory_Level: int
    Temperature: float
    Humidity: float
    Waiting_Time: int
    User_Transaction_Amount: int
    User_Purchase_Frequency: int
    Asset_Utilization: float
    Demand_Forecast: int
    Hour: int
    Month: int
    DayOfWeek: int
    Logistics_Delay: int


class RecommendationInput(BaseModel):
    delay_probability: float
    traffic_status: str
    waiting_time: float
    asset_utilization: float
    demand_forecast: float
    anomaly_result: str = "Normal"