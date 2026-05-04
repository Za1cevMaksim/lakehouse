from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "flight_data_2018_2024.csv"
DELTA_BRONZE = PROJECT_ROOT / "data" / "bronze" / "flights_bronze"
DELTA_SILVER = PROJECT_ROOT / "data" / "silver" / "flights_silver"
DELTA_GOLD = PROJECT_ROOT / "data" / "gold"

MLFLOW_TRACKING_URI = "http://localhost:5000"
MLFLOW_EXPERIMENT_NAME = "flight_delay_prediction"

BATCH_YEAR_COLUMN = "Year"
BATCH_DAY_COLUMN = "DayofMonth"
TARGET_COLUMN = "ArrDelay"
DELAY_THRESHOLD = 15

DELTA_SCHEMA_MODE = "merge"
DELTA_MODE = "append"

SILVER_PARTITION_BY = ["Year", "Month", "DayofMonth"]

SILVER_COLUMNS = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Origin",
    "Dest",
    "IATA_Code_Marketing_Airline",
    "CRSDepTime",
    "CRSArrTime",
    "Distance",
    "DepDelay",
    "ArrDelay",
]

DELTA_GOLD_AGGREGATES = PROJECT_ROOT / "data" / "gold" / "aggregates"
DELTA_GOLD_FEATURES = PROJECT_ROOT / "data" / "gold" / "features"

ML_FEATURES = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "hour",
    "season",
    "Origin",
    "Dest",
    "route",
    "IATA_Code_Marketing_Airline",
    "Distance",
    "ArrDelay",
]


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT_NAME = "flight_delay_prediction"
DELAY_THRESHOLD = 15
