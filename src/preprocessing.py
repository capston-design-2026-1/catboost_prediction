"""Stage 4: Load forecaster data, handle missing values, and split."""

import polars as pl

from src.config import FORECASTER_DIR, ALL_FEATURES, CATEGORICAL_FEATURES, parse_cells, valid_fraction


def load_forecaster_data(cells: list[str] | None = None) -> pl.DataFrame:
    """Load and concatenate forecaster Parquet files for the requested cells."""
    if cells is None:
        cells = parse_cells()

    frames: list[pl.DataFrame] = []
    for cell_id in cells:
        path = FORECASTER_DIR / f"{cell_id}_forecaster.parquet"
        if not path.exists():
            print(f"  Skipping {cell_id}: {path.name} not found")
            continue
        frames.append(pl.read_parquet(path))

    if not frames:
        raise FileNotFoundError("No forecaster parquet files found.")

    return pl.concat(frames, how="vertical_relaxed")


def handle_missing_values(frame: pl.DataFrame, features: list[str] | None = None) -> pl.DataFrame:
    """Fill nulls: 0.0 for numeric features, -1 for categoricals.

    CatBoost is tree-based and scale-invariant, so no standardization needed.
    """
    if features is None:
        features = ALL_FEATURES

    numeric_feats = [f for f in features if f not in CATEGORICAL_FEATURES]
    cat_feats = [f for f in features if f in CATEGORICAL_FEATURES]

    exprs: list[pl.Expr] = []
    for feat in numeric_feats:
        exprs.append(pl.col(feat).cast(pl.Float64, strict=False).fill_null(0.0).alias(feat))
    for feat in cat_feats:
        exprs.append(pl.col(feat).cast(pl.Int64, strict=False).fill_null(-1).alias(feat))

    return frame.with_columns(exprs)


def temporal_train_valid_split(
    frame: pl.DataFrame,
    frac: float | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Split by time: train on older data, validate on newer data."""
    if frac is None:
        frac = valid_fraction()
    if not 0.0 < frac < 1.0:
        raise ValueError("Validation fraction must be between 0 and 1.")

    split_time = (
        frame
        .select(pl.col("end_time").quantile(1.0 - frac).alias("t"))
        .item()
    )

    train_df = frame.filter(pl.col("end_time") < split_time)
    valid_df = frame.filter(pl.col("end_time") >= split_time)
    return train_df, valid_df, int(split_time)
