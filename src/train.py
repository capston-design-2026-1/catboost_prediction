"""Stage 5: Train CatBoost classifiers — one model per prediction horizon."""

from __future__ import annotations

import polars as pl
import numpy as np
from catboost import CatBoostClassifier, Pool

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CATBOOST_PARAMS,
    HORIZONS,
)


def _to_pool(
    frame: pl.DataFrame,
    features: list[str],
    label_col: str,
    cat_features: list[str],
) -> Pool:
    """Convert a Polars DataFrame into a CatBoost Pool."""
    pdf = frame.select(features + [label_col]).to_pandas()
    X = pdf[features]
    y = pdf[label_col].astype(int)
    return Pool(X, label=y, cat_features=cat_features, feature_names=features)


def train_single_horizon(
    train_df: pl.DataFrame,
    valid_df: pl.DataFrame,
    horizon_name: str,
    features: list[str] | None = None,
    cat_features: list[str] | None = None,
    params: dict | None = None,
) -> CatBoostClassifier:
    """Train a CatBoost model for a single prediction horizon."""
    if features is None:
        features = ALL_FEATURES
    if cat_features is None:
        cat_features = CATEGORICAL_FEATURES
    if params is None:
        params = dict(CATBOOST_PARAMS)

    label_col = f"target_failure_{horizon_name}"

    # Stats
    train_pos = train_df.filter(pl.col(label_col)).height
    valid_pos = valid_df.filter(pl.col(label_col)).height
    print(f"\n{'='*60}")
    print(f"Training CatBoost for horizon: {horizon_name}")
    print(f"  Train: {train_df.height:,} rows, {train_pos:,} positives "
          f"({train_pos / train_df.height:.4%})")
    print(f"  Valid: {valid_df.height:,} rows, {valid_pos:,} positives "
          f"({valid_pos / valid_df.height:.4%})")
    print(f"  Features: {len(features)}, Categorical: {cat_features}")
    print(f"{'='*60}")

    train_pool = _to_pool(train_df, features, label_col, cat_features)
    valid_pool = _to_pool(valid_df, features, label_col, cat_features)

    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True)

    return model


def train_all_horizons(
    train_df: pl.DataFrame,
    valid_df: pl.DataFrame,
    horizons: dict[str, int] | None = None,
    features: list[str] | None = None,
    cat_features: list[str] | None = None,
    params: dict | None = None,
) -> dict[str, CatBoostClassifier]:
    """Train one model per horizon and return {horizon_name: model}."""
    if horizons is None:
        horizons = HORIZONS

    models: dict[str, CatBoostClassifier] = {}
    for name in horizons:
        models[name] = train_single_horizon(
            train_df, valid_df, name,
            features=features, cat_features=cat_features, params=params,
        )
    return models


def predict_probabilities(
    model: CatBoostClassifier,
    frame: pl.DataFrame,
    features: list[str] | None = None,
) -> np.ndarray:
    """Return failure probabilities (class=1) for the given frame."""
    if features is None:
        features = ALL_FEATURES
    X = frame.select(features).to_pandas()
    return model.predict_proba(X)[:, 1]
