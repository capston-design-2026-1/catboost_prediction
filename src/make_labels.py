"""Stage 3: Generate temporal features and multi-horizon failure labels.

Reads the joined dataset Parquet files, computes per-task temporal features
(lag, delta, rolling mean), and creates binary labels for 15/30/45/60 minute
prediction horizons.
"""

import polars as pl

from src.config import (
    DATASET_DIR,
    FORECASTER_DIR,
    HORIZONS,
    parse_cells,
    parse_failure_event_types,
)


_TEMPORAL_BASES = [
    "avg_cpu", "max_cpu", "avg_mem", "max_mem",
    "avg_cpu_utilization", "max_cpu_utilization",
    "avg_mem_utilization", "max_mem_utilization",
]


def add_temporal_features(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Add lag-1, delta-1, and rolling-mean-3 for each base metric."""
    task_keys = ["collection_id", "instance_index"]
    expressions: list[pl.Expr] = []

    for feat in _TEMPORAL_BASES:
        lag = pl.col(feat).shift(1).over(task_keys)
        expressions.extend([
            lag.alias(f"{feat}_lag_1"),
            (pl.col(feat) - lag).alias(f"{feat}_delta_1"),
            (pl.col(feat)
             .rolling_mean(window_size=3, min_samples=1)
             .over(task_keys)
             .alias(f"{feat}_roll3_mean")),
        ])

    return frame.with_columns(expressions)


def add_labels(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Add terminal-event info and binary labels for every horizon."""
    failure_types = parse_failure_event_types()

    frame = frame.with_columns([
        (pl.col("last_event_time") - pl.col("end_time")).alias("time_to_terminal_event_us"),
        pl.col("final_event_type").is_in(failure_types).alias("is_failure_terminal_event"),
    ])

    # Filter: exclude rows where the terminal event happened before the window end
    frame = frame.with_columns(
        (
            pl.col("final_event_type").is_not_null()
            & (pl.col("last_event_time") < pl.col("end_time"))
        ).alias("terminal_event_before_window_end"),
    )

    # Create a label column for each prediction horizon
    label_exprs: list[pl.Expr] = []
    for name, horizon_us in HORIZONS.items():
        label_exprs.append(
            (
                pl.col("is_failure_terminal_event")
                & pl.col("time_to_terminal_event_us").is_not_null()
                & (pl.col("time_to_terminal_event_us") >= 0)
                & (pl.col("time_to_terminal_event_us") <= horizon_us)
            ).alias(f"target_failure_{name}")
        )
    frame = frame.with_columns(label_exprs)

    return frame


def build_forecaster(cell_id: str) -> pl.DataFrame:
    dataset = pl.scan_parquet(DATASET_DIR / f"{cell_id}_dataset.parquet")

    frame = (
        dataset
        .sort(["collection_id", "instance_index", "end_time"])
        .pipe(add_temporal_features)
        .pipe(add_labels)
        .filter(~pl.col("terminal_event_before_window_end"))
        .collect(engine="streaming")
    )
    return frame


def write_forecaster(cell_id: str) -> None:
    FORECASTER_DIR.mkdir(parents=True, exist_ok=True)
    out = FORECASTER_DIR / f"{cell_id}_forecaster.parquet"

    df = build_forecaster(cell_id)
    df.write_parquet(out)

    # Print label stats
    for name in HORIZONS:
        col = f"target_failure_{name}"
        pos = df.filter(pl.col(col)).height
        rate = pos / df.height if df.height else 0.0
        print(f"  {cell_id} [{name}]: {df.height:,} rows, {pos:,} positives ({rate:.4%})")


def main() -> None:
    cells = parse_cells()

    print(f"Dataset dir    : {DATASET_DIR}")
    print(f"Forecaster dir : {FORECASTER_DIR}")
    print(f"Cells          : {cells}")
    print(f"Horizons       : {list(HORIZONS.keys())}")
    print(f"Failure types  : {parse_failure_event_types()}")

    for cell_id in cells:
        path = DATASET_DIR / f"{cell_id}_dataset.parquet"
        if not path.exists():
            print(f"  Skipping {cell_id}: missing {path.name}")
            continue
        write_forecaster(cell_id)


if __name__ == "__main__":
    main()
