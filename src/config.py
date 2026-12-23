"""Project configuration, paths, schemas, and deterministic seed."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
GROUP_RESULTS_DIR = RESULTS_DIR / "B01-02"
FIGURES_DIR = PROJECT_ROOT / "figures"
SLIDES_FIGURES_DIR = FIGURES_DIR / "slides"
FOLDS_DIR = PROJECT_ROOT / "folds"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

SEED = 42
BINOME_ID = "B01-02"
TARGET_COL = "pm25"
TEST_YEAR = 2025
MIN_STATION_OBS = 100

VARIABLE_CATALOG = [
    {"variable": "date", "family": "Temporal", "type": "datetime", "unit": "YYYY-MM-DD", "role": "metadata_split"},
    {"variable": "datetime_utc", "family": "Temporal", "type": "datetime", "unit": "UTC timestamp", "role": "metadata_redundant"},
    {"variable": "id", "family": "ID", "type": "id", "unit": "integer_id", "role": "metadata_station_id"},
    {"variable": "sensor_name", "family": "ID", "type": "categorical", "unit": "string", "role": "metadata_station_name"},
    {"variable": "latitude", "family": "Spatial", "type": "numeric", "unit": "degrees_north", "role": "spatial_coord"},
    {"variable": "longitude", "family": "Spatial", "type": "numeric", "unit": "degrees_east", "role": "spatial_coord"},
    {"variable": "temperature_celsius", "family": "Meteorological", "type": "numeric", "unit": "degC", "role": "predictor"},
    {"variable": "pressure_mb", "family": "Meteorological", "type": "numeric", "unit": "hPa", "role": "predictor"},
    {"variable": "wind_u", "family": "Meteorological", "type": "numeric", "unit": "m/s", "role": "predictor"},
    {"variable": "wind_v", "family": "Meteorological", "type": "numeric", "unit": "m/s", "role": "predictor"},
    {"variable": "NO2", "family": "NO2_CO_O3", "type": "numeric", "unit": "mol/m^2", "role": "predictor"},
    {"variable": "CO", "family": "NO2_CO_O3", "type": "numeric", "unit": "mol/m^2", "role": "predictor"},
    {"variable": "O3", "family": "NO2_CO_O3", "type": "numeric", "unit": "mol/m^2", "role": "predictor"},
    {"variable": "AOD", "family": "AOD", "type": "numeric", "unit": "dimensionless", "role": "predictor"},
    {"variable": "pm25", "family": "Target", "type": "numeric", "unit": "ug/m^3", "role": "target"},
]


def ensure_directories():
    """Create all required project directories."""
    for folder in [
        RAW_DIR,
        PROCESSED_DIR,
        RESULTS_DIR,
        GROUP_RESULTS_DIR,
        FIGURES_DIR,
        SLIDES_FIGURES_DIR,
        FOLDS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        PRESENTATION_DIR,
        NOTEBOOKS_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)
