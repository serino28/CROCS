"""Metrics and repeat aggregation.

* :func:`clf_scores` / :func:`compute_metrics` score a fitted classifier (AUROC is
  the primary metric; F1/precision/recall/accuracy are secondary).
* :func:`aggregate_repeats` collapses several seeds into a central-tendency
  summary: mean and standard deviation of the AUROC (and any other metric) per
  group, which is what the paper tables report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score,
)


def clf_scores(clf, X):
    """Return (continuous scores for class 1, hard predictions) for any sklearn clf."""
    pred = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        s = clf.predict_proba(X)[:, 1]
    else:                                   # LinearSVC etc.
        s = clf.decision_function(X)
    return s, pred


def safe_auroc(y, scores) -> float:
    try:
        return float(roc_auc_score(y, scores))
    except Exception:
        return float("nan")


def compute_metrics(y, scores, pred) -> dict:
    """Full metric dict for one (y, scores, pred); AUROC is primary."""
    return {
        "auroc": safe_auroc(y, scores),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


# ---------------------------------------------------------------------------
# Repeat aggregation (central tendency over seeds)
# ---------------------------------------------------------------------------

def fmt_mean_std(values, ddof: int = 1, digits: int = 3) -> str:
    """Format a vector as ``mean±std`` (or just ``mean`` when a single sample)."""
    v = np.asarray([x for x in values if x == x], dtype=float)   # drop NaN
    if len(v) == 0:
        return ""
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f}±{v.std(ddof=ddof):.{digits}f}"


def aggregate_repeats(df: pd.DataFrame, group_cols, value_col: str = "auroc",
                      ddof: int = 1) -> pd.DataFrame:
    """Mean +/- std of ``value_col`` across seeds, grouped by ``group_cols``.

    Returns a frame with ``<value>_mean``, ``<value>_std``, ``<value>_str`` and the
    number of seeds (``n_seeds``) per group.
    """
    group_cols = list(group_cols)
    g = df.groupby(group_cols)[value_col]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out = out.rename(columns={"mean": f"{value_col}_mean",
                              "std": f"{value_col}_std",
                              "count": "n_seeds"})
    out[f"{value_col}_str"] = out.apply(
        lambda r: (f"{r[f'{value_col}_mean']:.3f}±{r[f'{value_col}_std']:.3f}"
                   if r["n_seeds"] > 1 and r[f"{value_col}_std"] == r[f"{value_col}_std"]
                   else f"{r[f'{value_col}_mean']:.3f}"),
        axis=1,
    )
    return out
