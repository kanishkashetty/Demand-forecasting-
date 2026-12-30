"""Settings shared by every step."""

import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data/m5"))
DB_PATH = os.getenv("DB_PATH", "m5.duckdb")

FORECASTS_PATH = "data/forecasts.parquet"  # written by train.py --final
STORE = "CA_1"

HORIZON = 28  # days to forecast
LAST_DAY = 1941  # last day with known sales in sales_train_evaluation.csv

# Each fold is named by the last day the model may see. It is scored on the next 28.
VALIDATION_FOLDS = [1829, 1857, 1885]  # for choosing the model
TEST_FOLD = 1913  # looked at once, at the end

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "m5-demand"
