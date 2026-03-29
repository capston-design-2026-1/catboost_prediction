"""Stage 6: Evaluation — Precision@k, Recall@k, PR curves, and visualisation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import K_FRACTIONS


# ── Metric helpers ──────────────────────────────────────────────────────────

def precision_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int) -> float:
    if k <= 0:
        return 0.0
    order = np.argsort(y_scores)[::-1]
    top_k_labels = y_true[order[:k]]
    return float(top_k_labels.sum() / k)


def recall_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int) -> float:
    total_pos = y_true.sum()
    if k <= 0 or total_pos == 0:
        return 0.0
    order = np.argsort(y_scores)[::-1]
    top_k_labels = y_true[order[:k]]
    return float(top_k_labels.sum() / total_pos)


def compute_all_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> dict[str, float]:
    """Compute AP, AUC-ROC, and Precision/Recall@k for configured fractions."""
    n = len(y_true)
    total_pos = int(y_true.sum())

    metrics: dict[str, float] = {
        "n_total": n,
        "n_positive": total_pos,
        "positive_rate": total_pos / n if n else 0.0,
    }

    # Average precision
    if total_pos > 0:
        metrics["average_precision"] = float(average_precision_score(y_true, y_scores))
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    else:
        metrics["average_precision"] = 0.0
        metrics["roc_auc"] = 0.0

    # Precision / Recall at k
    for frac in K_FRACTIONS:
        k = max(1, int(n * frac))
        pct_label = f"{frac * 100:g}%"
        metrics[f"precision_at_{pct_label}"] = precision_at_k(y_true, y_scores, k)
        metrics[f"recall_at_{pct_label}"] = recall_at_k(y_true, y_scores, k)

    return metrics


# ── Per-cluster breakdown ───────────────────────────────────────────────────

def compute_per_cluster_metrics(
    cluster_ids: np.ndarray,
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> dict[str, dict]:
    """Compute metrics per cluster."""
    results: dict[str, dict] = {}
    for cid in np.unique(cluster_ids):
        mask = cluster_ids == cid
        if mask.sum() == 0:
            continue
        results[str(cid)] = compute_all_metrics(y_true[mask], y_scores[mask])
    return results


# ── Visualisation ───────────────────────────────────────────────────────────

def plot_evaluation(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    feature_importances: np.ndarray,
    feature_names: list[str],
    horizon_name: str,
    output_dir: Path,
) -> Path:
    """Create a 6-panel evaluation plot and save as PNG."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f"CatBoost Evaluation — {horizon_name} horizon", fontsize=16)

    # 1. PR curve
    ax = axes[0, 0]
    if y_true.sum() > 0:
        prec, rec, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        ax.plot(rec, prec, color="blue")
        ax.set_title(f"PR Curve (AP={ap:.4f})")
    else:
        ax.set_title("PR Curve (no positives)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # 2. Feature importance (top 20)
    ax = axes[0, 1]
    top_n = 20
    idx = np.argsort(feature_importances)[::-1][:top_n]
    ax.barh(
        [feature_names[i] for i in idx][::-1],
        feature_importances[idx][::-1],
        color="teal",
    )
    ax.set_title(f"Top-{top_n} Feature Importance")
    ax.set_xlabel("Importance")

    # 3. Score distribution
    ax = axes[0, 2]
    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]
    if len(neg_scores) > 0:
        ax.hist(neg_scores, bins=100, alpha=0.6, label="Normal", color="steelblue", density=True)
    if len(pos_scores) > 0:
        ax.hist(pos_scores, bins=100, alpha=0.6, label="Failure", color="red", density=True)
    ax.set_title("Score Distribution")
    ax.set_xlabel("Predicted Probability")
    ax.legend()

    # 4. Precision@k / Recall@k
    ax = axes[1, 0]
    n = len(y_true)
    fracs = K_FRACTIONS
    prec_vals = [precision_at_k(y_true, y_scores, max(1, int(n * f))) for f in fracs]
    rec_vals = [recall_at_k(y_true, y_scores, max(1, int(n * f))) for f in fracs]
    labels = [f"{f * 100:g}%" for f in fracs]
    x_pos = np.arange(len(fracs))
    ax.bar(x_pos - 0.15, prec_vals, 0.3, label="Precision@k", color="teal")
    ax.bar(x_pos + 0.15, rec_vals, 0.3, label="Recall@k", color="coral")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title("Precision / Recall @ k")
    ax.legend()

    # 5. Confusion matrix at threshold=0.5
    ax = axes[1, 1]
    preds = (y_scores >= 0.5).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Normal", "Pred Failure"])
    ax.set_yticklabels(["True Normal", "True Failure"])
    ax.set_title("Confusion Matrix (threshold=0.5)")

    # 6. Summary text
    ax = axes[1, 2]
    ax.axis("off")
    total_pos = int(y_true.sum())
    summary_text = (
        f"Horizon: {horizon_name}\n"
        f"Total samples: {n:,}\n"
        f"Positives: {total_pos:,} ({total_pos / n:.4%})\n\n"
        f"Average Precision: {average_precision_score(y_true, y_scores):.4f}\n"
        f"ROC-AUC: {roc_auc_score(y_true, y_scores):.4f}\n\n"
        f"P@0.1%: {precision_at_k(y_true, y_scores, max(1, int(n * 0.001))):.4f}\n"
        f"R@0.1%: {recall_at_k(y_true, y_scores, max(1, int(n * 0.001))):.4f}\n"
        f"P@1%: {precision_at_k(y_true, y_scores, max(1, int(n * 0.01))):.4f}\n"
        f"R@1%: {recall_at_k(y_true, y_scores, max(1, int(n * 0.01))):.4f}"
    )
    ax.text(0.1, 0.5, summary_text, fontsize=13, verticalalignment="center",
            fontfamily="monospace")
    ax.set_title("Summary")

    plt.tight_layout()
    out = output_dir / f"{horizon_name}_evaluation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {out}")
    return out


# ── JSON helpers ────────────────────────────────────────────────────────────

def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=str)
