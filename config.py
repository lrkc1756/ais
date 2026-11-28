
from pathlib import Path

# ==========================================
# Project directories
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

AIS_DIR = RAW_DIR / "ais_data"
WEATHER_DIR = RAW_DIR / "weather_data"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MAPS_DIR = OUTPUT_DIR / "maps"
TABLES_DIR = OUTPUT_DIR / "tables"

# ==========================================
# AIS receiver coordinates
# ==========================================

RECEIVER_LAT = 25.1499266666667
RECEIVER_LON = 121.777586666667

# ==========================================
# Research parameters
# ==========================================

NUM_SECTORS = 33
GRID_SIZE_DEG = 0.01
ANOMALY_PERCENTILE = 0.10

MAX_INTERVAL_SEC = 600
MIN_GRID_OBSERVATIONS = 30
MIN_BIN_OBSERVATIONS = 100

# ==========================================
# Data quality filters
# ==========================================

MAX_SPEED_KNOTS = 40.0
MAX_DISTANCE_NM = 200.0

# ==========================================
# AIS message types
# ==========================================

CLASS_A_TYPES = [1, 2, 3]
CLASS_B_TYPES = [18, 19]

# ==========================================
# Expected reporting intervals (seconds)
# ==========================================

CLASS_A_LOW_SPEED = 12.0
CLASS_A_LOW_SPEED_TURNING = 4.0
CLASS_A_MEDIUM_SPEED = 6.0
CLASS_A_HIGH_SPEED = 3.0
CLASS_A_ANCHORED = 180.0

TURNING_THRESHOLD = 5.0

# ==========================================
# Create required directories
# ==========================================

for directory in [
    AIS_DIR,
    WEATHER_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    MAPS_DIR,
    TABLES_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
