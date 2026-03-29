"""Stage 1: Flatten raw NDJSON.gz files from GCS into clean Parquet files.

Reads all shards per cell, extracts nested struct fields (capacity,
resource_request, average_usage, maximum_usage), and writes one Parquet
file per table per cell.

Supports two directory layouts:
  - Per-cell subdirs: {RAW_DIR}/events/{cell_id}/instance_events-*.json.gz
  - Flat (single cell): {RAW_DIR}/events/instance_events-*.json.gz
"""

from pathlib import Path

import polars as pl

from src.config import RAW_DIR, PROCESSED_DIR, parse_cells


def _safe_extract(df: pl.DataFrame, root_col: str, field: str, alias: str) -> pl.Expr:
    if root_col in df.columns:
        return pl.col(root_col).struct.field(field).cast(pl.Float64).alias(alias)
    return pl.lit(None).cast(pl.Float64).alias(alias)


def _find_shard_files(base_dir: Path, cell_id: str, table_prefix: str) -> list[Path]:
    """Find shard files trying multiple naming conventions.

    Search order:
      1. {base_dir}/{cell_id}/{table_prefix}-*.json.gz   (per-cell subdir)
      2. {base_dir}/{cell_id}_{table_prefix}*.json.gz     (cell-prefixed flat)
      3. {base_dir}/{table_prefix}-*.json.gz               (flat, no cell prefix)
    """
    # 1. Per-cell subdirectory
    cell_dir = base_dir / cell_id
    if cell_dir.is_dir():
        files = sorted(cell_dir.glob(f"{table_prefix}-*.json.gz"))
        if files:
            return files

    # 2. Cell-prefixed flat files
    files = sorted(base_dir.glob(f"{cell_id}_{table_prefix}*.json.gz"))
    if files:
        return files

    # 3. Flat files without cell prefix (e.g. instance_events-000000000000.json.gz)
    files = sorted(base_dir.glob(f"{table_prefix}-*.json.gz"))
    if files:
        return files

    raise FileNotFoundError(
        f"No shard files found for cell={cell_id}, table={table_prefix} in {base_dir}. "
        f"Tried: {cell_dir}/{table_prefix}-*.json.gz, "
        f"{base_dir}/{cell_id}_{table_prefix}*.json.gz, "
        f"{base_dir}/{table_prefix}-*.json.gz"
    )


def _read_all_shards(base_dir: Path, cell_id: str, table_prefix: str) -> pl.DataFrame:
    """Read and concatenate all shard files for a given cell and table."""
    files = _find_shard_files(base_dir, cell_id, table_prefix)
    frames = [pl.read_ndjson(f, infer_schema_length=10_000) for f in files]
    print(f"    Read {len(frames)} shard(s): {files[0].name} .. {files[-1].name}")
    return pl.concat(frames, how="vertical_relaxed")


def flatten_machines(cell_id: str) -> Path:
    df = _read_all_shards(RAW_DIR / "machines", cell_id, "machine_events")

    if "capacity" in df.columns:
        df = df.with_columns([
            _safe_extract(df, "capacity", "cpus", "machine_cpu"),
            _safe_extract(df, "capacity", "memory", "machine_mem"),
        ]).drop("capacity")
    df = df.filter(pl.col("machine_cpu").is_not_null())

    out = PROCESSED_DIR / f"{cell_id}_machines.parquet"
    df.write_parquet(out)
    print(f"  Machines: {df.height:,} rows -> {out.name}")
    return out


def flatten_events(cell_id: str) -> Path:
    df = _read_all_shards(RAW_DIR / "events", cell_id, "instance_events")

    df = df.with_columns([
        _safe_extract(df, "resource_request", "cpus", "req_cpu"),
        _safe_extract(df, "resource_request", "memory", "req_mem"),
    ])
    cols_to_drop = [c for c in ("resource_request", "constraint") if c in df.columns]
    if cols_to_drop:
        df = df.drop(cols_to_drop)

    out = PROCESSED_DIR / f"{cell_id}_events.parquet"
    df.write_parquet(out)
    print(f"  Events:   {df.height:,} rows -> {out.name}")
    return out


def flatten_usage(cell_id: str) -> Path:
    df = _read_all_shards(RAW_DIR / "usage", cell_id, "instance_usage")

    df = df.with_columns([
        _safe_extract(df, "average_usage", "cpus", "avg_cpu"),
        _safe_extract(df, "average_usage", "memory", "avg_mem"),
        _safe_extract(df, "maximum_usage", "cpus", "max_cpu"),
        _safe_extract(df, "maximum_usage", "memory", "max_mem"),
    ])
    drop_cols = [
        "average_usage", "maximum_usage", "random_sampled_usage",
        "cpu_usage_distribution", "tail_cpu_usage_distribution",
        "cycles_per_instruction", "memory_accesses_per_instruction",
    ]
    existing_drop = [c for c in drop_cols if c in df.columns]
    if existing_drop:
        df = df.drop(existing_drop)
    df = df.with_columns(pl.lit(cell_id).alias("cluster_id"))

    out = PROCESSED_DIR / f"{cell_id}_usage.parquet"
    df.write_parquet(out)
    print(f"  Usage:    {df.height:,} rows -> {out.name}")
    return out


def flatten_cell(cell_id: str) -> None:
    print(f"\nFlattening cell: {cell_id}")
    flatten_machines(cell_id)
    flatten_events(cell_id)
    flatten_usage(cell_id)


def main() -> None:
    cells = parse_cells()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Raw data dir : {RAW_DIR}")
    print(f"Output dir   : {PROCESSED_DIR}")
    print(f"Cells        : {cells}")

    for cell_id in cells:
        try:
            flatten_cell(cell_id)
        except Exception as exc:
            print(f"Error flattening cell {cell_id}: {exc}")


if __name__ == "__main__":
    main()
