"""Stage 2: Join usage x events x machines and compute utilization features.

Reads the flattened Parquet files produced by data_flattener.py, joins them
on (collection_id, instance_index) and machine_id, and writes one dataset
Parquet per cell.
"""

from pathlib import Path

import polars as pl

from src.config import PROCESSED_DIR, DATASET_DIR, parse_cells


def _int(name: str) -> pl.Expr:
    return pl.col(name).cast(pl.Int64, strict=False)


def _float(name: str) -> pl.Expr:
    return pl.col(name).cast(pl.Float64, strict=False)


def _str(name: str) -> pl.Expr:
    return pl.col(name).cast(pl.Utf8, strict=False)


def _opt_int(schema: set[str], name: str) -> pl.Expr:
    if name in schema:
        return _int(name).alias(name)
    return pl.lit(None, dtype=pl.Int64).alias(name)


def _opt_float(schema: set[str], name: str) -> pl.Expr:
    if name in schema:
        return _float(name).alias(name)
    return pl.lit(None, dtype=pl.Float64).alias(name)


def load_event_features(cell_id: str) -> pl.LazyFrame:
    events = pl.scan_parquet(PROCESSED_DIR / f"{cell_id}_events.parquet")
    return (
        events
        .select([
            _int("time").alias("event_time"),
            _int("collection_id"),
            _int("instance_index"),
            _int("machine_id").alias("event_machine_id"),
            _int("type").alias("event_type"),
            _int("scheduling_class"),
            _int("priority"),
            _float("req_cpu"),
            _float("req_mem"),
        ])
        .filter(pl.col("collection_id").is_not_null() & pl.col("instance_index").is_not_null())
        .sort(["collection_id", "instance_index", "event_time"])
        .group_by(["collection_id", "instance_index"])
        .agg([
            pl.col("event_time").min().alias("first_event_time"),
            pl.col("event_time").max().alias("last_event_time"),
            pl.len().alias("event_count"),
            pl.col("event_type").last().alias("final_event_type"),
            pl.col("scheduling_class").drop_nulls().last().alias("scheduling_class"),
            pl.col("priority").drop_nulls().last().alias("priority"),
            pl.col("req_cpu").max().alias("req_cpu"),
            pl.col("req_mem").max().alias("req_mem"),
        ])
    )


def load_machine_features(cell_id: str) -> pl.LazyFrame:
    machines = pl.scan_parquet(PROCESSED_DIR / f"{cell_id}_machines.parquet")
    return (
        machines
        .select([
            _int("machine_id"),
            _float("machine_cpu"),
            _float("machine_mem"),
        ])
        .filter(pl.col("machine_id").is_not_null())
        .sort(["machine_id"])
        .group_by("machine_id")
        .agg([
            pl.col("machine_cpu").drop_nulls().last().alias("machine_cpu"),
            pl.col("machine_mem").drop_nulls().last().alias("machine_mem"),
        ])
    )


def load_usage_features(cell_id: str) -> pl.LazyFrame:
    usage = pl.scan_parquet(PROCESSED_DIR / f"{cell_id}_usage.parquet")
    schema_names = set(usage.collect_schema().names())
    return (
        usage
        .select([
            _str("cluster_id"),
            _int("start_time"),
            _int("end_time"),
            _int("collection_id"),
            _int("instance_index"),
            _int("machine_id"),
            _float("avg_cpu"),
            _float("avg_mem"),
            _float("max_cpu"),
            _float("max_mem"),
            _opt_float(schema_names, "assigned_memory"),
            _opt_float(schema_names, "page_cache_memory"),
            _opt_float(schema_names, "sample_rate"),
        ])
        .filter(pl.col("collection_id").is_not_null() & pl.col("instance_index").is_not_null())
    )


def build_dataset(cell_id: str) -> pl.DataFrame:
    usage = load_usage_features(cell_id)
    events = load_event_features(cell_id)
    machines = load_machine_features(cell_id)

    dataset = (
        usage
        .join(events, on=["collection_id", "instance_index"], how="left", suffix="_event")
        .join(machines, on="machine_id", how="left", suffix="_machine")
        .with_columns([
            (pl.col("end_time") - pl.col("start_time")).alias("usage_window"),
            (pl.col("avg_cpu") / pl.col("machine_cpu")).alias("avg_cpu_utilization"),
            (pl.col("max_cpu") / pl.col("machine_cpu")).alias("max_cpu_utilization"),
            (pl.col("avg_mem") / pl.col("machine_mem")).alias("avg_mem_utilization"),
            (pl.col("max_mem") / pl.col("machine_mem")).alias("max_mem_utilization"),
        ])
        .with_columns(pl.lit(cell_id).alias("cluster_id"))
        .sort(["start_time", "collection_id", "instance_index"])
        .collect(engine="streaming")
    )
    return dataset


def write_dataset(cell_id: str) -> Path:
    out = DATASET_DIR / f"{cell_id}_dataset.parquet"
    df = build_dataset(cell_id)
    df.write_parquet(out)
    print(f"  {cell_id}: {df.height:,} rows -> {out.name}")
    return out


def main() -> None:
    cells = parse_cells()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Processed dir : {PROCESSED_DIR}")
    print(f"Dataset dir   : {DATASET_DIR}")
    print(f"Cells         : {cells}")

    for cell_id in cells:
        usage_path = PROCESSED_DIR / f"{cell_id}_usage.parquet"
        events_path = PROCESSED_DIR / f"{cell_id}_events.parquet"
        machines_path = PROCESSED_DIR / f"{cell_id}_machines.parquet"

        missing = [p for p in (usage_path, events_path, machines_path) if not p.exists()]
        if missing:
            print(f"  Skipping {cell_id}: missing {[p.name for p in missing]}")
            continue

        write_dataset(cell_id)


if __name__ == "__main__":
    main()
