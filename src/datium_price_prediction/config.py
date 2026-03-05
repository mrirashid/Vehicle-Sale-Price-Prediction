"""Project-level constants and config values."""

from pathlib import Path

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT_DIR / "DatiumTrain.rpt"
TEST_PATH = ROOT_DIR / "DatiumTest.rpt"

OUTPUT_DIR = ROOT_DIR / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
LOG_DIR = ROOT_DIR / "logs"
REPORT_DIR = ROOT_DIR / "reports"

TARGET_COL = "Sold_Amount"

# These valuation columns are explicitly disallowed by project instructions.
FORBIDDEN_FEATURES = [
    "AvgWholesale",
    "AvgRetail",
    "GoodWholesale",
    "GoodRetail",
    "TradeMin",
    "TradeMax",
    "PrivateMax",
]

# Explicit ID-like columns that can cause overfitting and poor generalization.
ID_LIKE_COLUMNS = ["VIN", "EngineNum"]

