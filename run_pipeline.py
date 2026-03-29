#!/usr/bin/env python3
"""End-to-end CatBoost failure prediction pipeline.

Usage:
    # Full pipeline (after downloading raw data)
    python run_pipeline.py

    # Custom cells and horizons
    python run_pipeline.py --cells b,c --horizons 15m,30m

    # Skip data preparation (use existing forecaster parquets)
    python run_pipeline.py --skip-prep

    # Individual stages can also be run directly:
    python -m src.data_flattener
    python -m src.make_dataset
    python -m src.make_labels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CATBOOST_PARAMS,
    HORIZONS,
    OUTPUT_DIR,
    parse_cells,
)
from src.preprocessing import (
    handle_missing_values,
    load_forecaster_data,
    temporal_train_valid_split,
)
from src.train import predict_probabilities, train_single_horizon
from src.evaluate import (
    compute_all_metrics,
    compute_per_cluster_metrics,
    plot_evaluation,
    save_json,
)


def run_data_prep(cells: list[str]) -> None:
    """Run flattening, dataset joining, and label generation."""
    print("\n" + "=" * 60)
    print("STAGE 1: Flattening raw NDJSON -> Parquet")
    print("=" * 60)
    from src.data_flattener import main as flatten_main
    flatten_main()

    print("\n" + "=" * 60)
    print("STAGE 2: Joining usage x events x machines")
    print("=" * 60)
    from src.make_dataset import main as dataset_main
    dataset_main()

    print("\n" + "=" * 60)
    print("STAGE 3: Generating temporal features + multi-horizon labels")
    print("=" * 60)
    from src.make_labels import main as labels_main
    labels_main()


def run_train_eval(
    cells: list[str],
    horizons: dict[str, int],
    features: list[str],
    cat_features: list[str],
    params: dict,
    output_dir: Path,
) -> dict:
    """Load data, train models, evaluate, and save artifacts."""

    # ── Load & preprocess ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 4: Loading forecaster data")
    print("=" * 60)

    frame = load_forecaster_data(cells)
    print(f"  Total rows: {frame.height:,}")

    frame = handle_missing_values(frame, features)

    train_df, valid_df, split_time = temporal_train_valid_split(frame)
    print(f"  Split time : {split_time}")
    print(f"  Train rows : {train_df.height:,}")
    print(f"  Valid rows : {valid_df.height:,}")

    # ── Train & evaluate per horizon ────────────────────────────────────
    all_results: dict[str, dict] = {}

    for horizon_name in horizons:
        print("\n" + "=" * 60)
        print(f"STAGE 5-6: Train + Evaluate — {horizon_name}")
        print("=" * 60)

        horizon_dir = output_dir / horizon_name
        horizon_dir.mkdir(parents=True, exist_ok=True)

        # Train
        model = train_single_horizon(
            train_df, valid_df, horizon_name,
            features=features, cat_features=cat_features, params=params,
        )

        # Predict
        y_scores = predict_probabilities(model, valid_df, features)
        label_col = f"target_failure_{horizon_name}"
        y_true = valid_df.get_column(label_col).cast(pl.Int64).to_numpy()

        # Metrics
        metrics = compute_all_metrics(y_true, y_scores)
        metrics["split_time"] = split_time
        metrics["train_rows"] = train_df.height
        metrics["valid_rows"] = valid_df.height

        print(f"\n  Metrics for {horizon_name}:")
        print(f"    AP       : {metrics.get('average_precision', 0):.4f}")
        print(f"    ROC-AUC  : {metrics.get('roc_auc', 0):.4f}")
        for frac in [0.1, 1.0, 5.0]:
            pct = f"{frac:g}%"
            p = metrics.get(f"precision_at_{pct}", 0)
            r = metrics.get(f"recall_at_{pct}", 0)
            print(f"    P@{pct:<4s}  : {p:.4f}   R@{pct:<4s}: {r:.4f}")

        # Per-cluster metrics
        cluster_ids = valid_df.get_column("cluster_id").to_numpy()
        cluster_metrics = compute_per_cluster_metrics(cluster_ids, y_true, y_scores)

        # Feature importance
        importances = model.get_feature_importance()
        feat_ranking = sorted(
            zip(features, importances.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        feat_ranking_dicts = [
            {"rank": i + 1, "feature": f, "importance": v}
            for i, (f, v) in enumerate(feat_ranking)
        ]

        # Save artifacts
        model.save_model(str(horizon_dir / "model.cbm"))
        save_json(horizon_dir / "metrics.json", metrics)
        save_json(horizon_dir / "cluster_metrics.json", cluster_metrics)
        save_json(horizon_dir / "feature_importance.json",
                  {"ranked_features": feat_ranking_dicts})

        # Top risk alerts
        alert_df = (
            valid_df
            .with_columns(pl.Series("fail_prob", y_scores))
            .sort("fail_prob", descending=True)
            .select([
                "cluster_id", "collection_id", "instance_index", "machine_id",
                "start_time", "end_time", "fail_prob", label_col,
                "final_event_type", "time_to_terminal_event_us",
            ])
            .head(10_000)
        )
        alert_df.write_parquet(horizon_dir / "top_risk_alerts.parquet")

        # Validation predictions (top 100k)
        pred_df = (
            valid_df
            .with_columns(pl.Series("fail_prob", y_scores))
            .sort("fail_prob", descending=True)
            .head(100_000)
        )
        pred_df.write_parquet(horizon_dir / "validation_predictions.parquet")

        # Plot
        plot_evaluation(
            y_true, y_scores,
            importances, features,
            horizon_name, horizon_dir,
        )

        all_results[horizon_name] = metrics
        print(f"  Artifacts saved to: {horizon_dir}")

    # ── Cross-horizon summary ───────────────────────────────────────────
    save_json(output_dir / "comparison_summary.json", all_results)
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"All outputs: {output_dir}")

    # Summary table
    print(f"\n{'Horizon':<10} {'AP':>8} {'AUC':>8} {'P@0.1%':>8} {'R@0.1%':>8} {'P@1%':>8} {'R@1%':>8}")
    print("-" * 62)
    for h, m in all_results.items():
        print(f"{h:<10} {m.get('average_precision', 0):>8.4f} {m.get('roc_auc', 0):>8.4f} "
              f"{m.get('precision_at_0.1%', 0):>8.4f} {m.get('recall_at_0.1%', 0):>8.4f} "
              f"{m.get('precision_at_1%', 0):>8.4f} {m.get('recall_at_1%', 0):>8.4f}")

    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CatBoost Failure Prediction Pipeline")
    parser.add_argument("--cells", type=str, default=None,
                        help="Comma-separated cell IDs (default: b,c,d)")
    parser.add_argument("--horizons", type=str, default=None,
                        help="Comma-separated horizons (default: 15m,30m,45m,60m)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for model artifacts")
    parser.add_argument("--skip-prep", action="store_true",
                        help="Skip data preparation stages (use existing forecaster parquets)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cells = args.cells.split(",") if args.cells else parse_cells()
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.horizons:
        horizon_names = [h.strip() for h in args.horizons.split(",")]
        horizons = {h: HORIZONS[h] for h in horizon_names if h in HORIZONS}
    else:
        horizons = HORIZONS

    if not args.skip_prep:
        run_data_prep(cells)

    run_train_eval(
        cells=cells,
        horizons=horizons,
        features=ALL_FEATURES,
        cat_features=CATEGORICAL_FEATURES,
        params=dict(CATBOOST_PARAMS),
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
