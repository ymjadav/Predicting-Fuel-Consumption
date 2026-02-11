from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

AUTO_MPG_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
)
AUTO_MPG_RAW_NAME = "auto-mpg.data"
PROCESSED_NAME = "fuel_consumption.csv"
MODEL_NAME = "fuel_consumption_model.joblib"
METRICS_NAME = "metrics.json"
PREDICTIONS_NAME = "predictions.csv"
