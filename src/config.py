"""Central configuration for the CatBoost failure prediction pipeline."""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DEFAULT_RAW_DIR = Path.home() / "Documents" / "borg_data"
DEFAULT_PROCESSED_DIR = Path.home() / "Documents" / "catboost_processed"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

RAW_DIR = Path(os.environ.get("BORG_RAW_DIR", DEFAULT_RAW_DIR)).expanduser()
PROCESSED_DIR = Path(os.environ.get("CATBOOST_PROCESSED_DIR", DEFAULT_PROCESSED_DIR)).expanduser()
OUTPUT_DIR = Path(os.environ.get("CATBOOST_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)).expanduser()

DATASET_DIR = PROCESSED_DIR / "datasets"
FORECASTER_DIR = DATASET_DIR / "forecaster"

# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------
DEFAULT_CELLS = ("b",)


def parse_cells() -> list[str]:
    raw = os.environ.get("BORG_CELLS")
    if not raw:
        return list(DEFAULT_CELLS)
    return [c.strip() for c in raw.split(",") if c.strip()]


# ---------------------------------------------------------------------------
# Prediction horizons (microseconds)
# ---------------------------------------------------------------------------
HORIZONS: dict[str, int] = {
    "15m": 15 * 60 * 1_000_000,   #  900 000 000
    "30m": 30 * 60 * 1_000_000,   # 1 800 000 000
    "45m": 45 * 60 * 1_000_000,   # 2 700 000 000
    "60m": 60 * 60 * 1_000_000,   # 3 600 000 000
}

# ---------------------------------------------------------------------------
# Failure event types (Google Cluster Usage Traces v3 PDF, p.7-8)
#   EVICT=4, FAIL=5, KILL=7, LOST=8
# ---------------------------------------------------------------------------
DEFAULT_FAILURE_EVENT_TYPES = (4, 5, 7, 8)


def parse_failure_event_types() -> list[int]:
    raw = os.environ.get("BORG_FAILURE_TYPES")
    if not raw:
        return list(DEFAULT_FAILURE_EVENT_TYPES)
    return [int(v.strip()) for v in raw.split(",") if v.strip()]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
BASE_FEATURES: list[str] = [
    "avg_cpu", "max_cpu", "avg_mem", "max_mem",
    "avg_cpu_utilization", "max_cpu_utilization",
    "avg_mem_utilization", "max_mem_utilization",
    "req_cpu", "req_mem", "event_count",
]

CATEGORICAL_FEATURES: list[str] = ["priority", "scheduling_class"]

_TEMPORAL_BASES = [
    "avg_cpu", "max_cpu", "avg_mem", "max_mem",
    "avg_cpu_utilization", "max_cpu_utilization",
    "avg_mem_utilization", "max_mem_utilization",
]
_TEMPORAL_SUFFIXES = ["lag_1", "delta_1", "roll3_mean"]

TEMPORAL_FEATURES: list[str] = [
    f"{base}_{suffix}" for base in _TEMPORAL_BASES for suffix in _TEMPORAL_SUFFIXES
]

ALL_FEATURES: list[str] = BASE_FEATURES + CATEGORICAL_FEATURES + TEMPORAL_FEATURES

# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------
DEFAULT_VALID_FRACTION = 0.2


def valid_fraction() -> float:
    raw = os.environ.get("CATBOOST_VALID_FRACTION")
    if not raw:
        return DEFAULT_VALID_FRACTION
    return float(raw)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
K_FRACTIONS: list[float] = [0.001, 0.005, 0.01, 0.05]

# ---------------------------------------------------------------------------
# CatBoost hyperparameters
# ---------------------------------------------------------------------------
DEFAULT_TASK_TYPE = os.environ.get("CATBOOST_TASK_TYPE", "CPU").upper()
DEFAULT_GPU_DEVICES = os.environ.get("CATBOOST_GPU_DEVICES")

CATBOOST_PARAMS: dict = {
    "iterations": 2000,
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 5,
    "random_seed": 42,
    "eval_metric": "Logloss",
    "custom_metric": ["AUC", "PRAUC"],
    "early_stopping_rounds": 100,
    "auto_class_weights": "Balanced",
    "verbose": 200,
    "task_type": DEFAULT_TASK_TYPE,
}

if DEFAULT_TASK_TYPE == "GPU" and DEFAULT_GPU_DEVICES:
    CATBOOST_PARAMS["devices"] = DEFAULT_GPU_DEVICES
