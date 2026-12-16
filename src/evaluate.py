"""Evaluation metrics: detector agreement, catalogue recall, and classifier scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.intervals import intervals_to_mask


def compute_hourly_agreement(
    mask_a: pd.Series,
    mask_b: pd.Series,
) -> dict[str, float]:
    """Compute hourly overlap, Jaccard index, Cohen's kappa, and alert rates between two masks."""
    aligned_a, aligned_b = mask_a.align(mask_b, join="inner", fill_value=False)
    a = aligned_a.to_numpy(dtype=bool)
    b = aligned_b.to_numpy(dtype=bool)
    n = max(len(a), 1)

    inter = int((a & b).sum())
    union = int((a | b).sum())
    jaccard = float(inter / union) if union > 0 else 0.0

    if np.array_equal(a, b):
        kappa = 1.0
    elif len(np.unique(a)) < 2 and len(np.unique(b)) < 2:
        kappa = 0.0
    else:
        kappa = float(cohen_kappa_score(a, b))

    return {
        "n_hours": float(n),
        "hours_a": float(a.sum()),
        "hours_b": float(b.sum()),
        "overlap_hours": float(inter),
        "union_hours": float(union),
        "jaccard": round(jaccard, 4),
        "cohen_kappa": round(kappa, 4),
        "alert_rate_a_pct": round(100.0 * a.sum() / n, 3),
        "alert_rate_b_pct": round(100.0 * b.sum() / n, 3),
    }


def compute_interval_overlap(
    intervals_a: pd.DataFrame,
    intervals_b: pd.DataFrame,
    tolerance_hours: int = 6,
) -> dict[str, Any]:
    """Compute event-level overlap between two interval tables within +/- tolerance_hours."""
    if intervals_a.empty or intervals_b.empty:
        return {
            "n_a": len(intervals_a),
            "n_b": len(intervals_b),
            "a_matched_by_b": 0,
            "b_matched_by_a": 0,
            "frac_a_matched": 0.0,
            "frac_b_matched": 0.0,
        }

    tol = pd.Timedelta(hours=tolerance_hours)
    b_s = pd.to_datetime(intervals_b["start_time"]).to_numpy(dtype="datetime64[ns]")
    b_e = pd.to_datetime(intervals_b["end_time"]).to_numpy(dtype="datetime64[ns]")
    a_s = pd.to_datetime(intervals_a["start_time"]).to_numpy(dtype="datetime64[ns]")
    a_e = pd.to_datetime(intervals_a["end_time"]).to_numpy(dtype="datetime64[ns]")

    a_hits = 0
    for s, e in zip(a_s, a_e):
        if ((b_s <= np.datetime64(pd.Timestamp(e) + tol)) & (b_e >= np.datetime64(pd.Timestamp(s) - tol))).any():
            a_hits += 1

    b_hits = 0
    for s, e in zip(b_s, b_e):
        if ((a_s <= np.datetime64(pd.Timestamp(e) + tol)) & (a_e >= np.datetime64(pd.Timestamp(s) - tol))).any():
            b_hits += 1

    return {
        "n_a": len(intervals_a),
        "n_b": len(intervals_b),
        "a_matched_by_b": a_hits,
        "b_matched_by_a": b_hits,
        "frac_a_matched": round(a_hits / len(intervals_a), 4),
        "frac_b_matched": round(b_hits / len(intervals_b), 4),
    }


def evaluate_against_catalogue(
    intervals_df: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    cat_start_col: str,
    cat_end_col: str | None = None,
    tolerance_hours: int = 6,
    index: pd.DatetimeIndex | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate Stage 1 detected intervals against a partial reference catalogue.

    Note: unmatched intervals are treated as candidates for inspection, not automatic false positives.
    """
    if catalogue_df is None or catalogue_df.empty:
        return {"n_catalogue_events": 0, "n_events_detected": 0, "event_recall": np.nan}, pd.DataFrame()

    cat = catalogue_df.dropna(subset=[cat_start_col]).copy()
    cat[cat_start_col] = pd.to_datetime(cat[cat_start_col])
    if cat_end_col and cat_end_col in cat.columns:
        cat[cat_end_col] = pd.to_datetime(cat[cat_end_col]).fillna(cat[cat_start_col])
    else:
        cat["_cat_end"] = cat[cat_start_col]
        cat_end_col = "_cat_end"

    if index is not None and len(index) > 0:
        cat = cat[(cat[cat_start_col] >= index.min()) & (cat[cat_start_col] <= index.max())].copy()

    if cat.empty:
        return {"n_catalogue_events": 0, "n_events_detected": 0, "event_recall": np.nan}, pd.DataFrame()

    tol = pd.Timedelta(hours=tolerance_hours)
    iv_s = pd.to_datetime(intervals_df["start_time"]) if not intervals_df.empty else pd.Series(dtype="datetime64[ns]")
    iv_e = pd.to_datetime(intervals_df["end_time"]) if not intervals_df.empty else pd.Series(dtype="datetime64[ns]")

    matched_interval_idx: set[int] = set()
    event_rows: list[dict[str, Any]] = []

    for _, ev in cat.iterrows():
        ev_s = pd.Timestamp(ev[cat_start_col])
        ev_e = pd.Timestamp(ev[cat_end_col])

        if intervals_df.empty:
            hit_idx = np.array([], dtype=int)
        else:
            overlap = (iv_s <= ev_e + tol) & (iv_e >= ev_s - tol)
            hit_idx = np.where(overlap.to_numpy(dtype=bool))[0]

        detected = len(hit_idx) > 0
        start_offset = np.nan
        end_offset = np.nan
        if detected:
            matched_interval_idx.update(hit_idx.tolist())
            first_iv = intervals_df.iloc[hit_idx[0]]
            last_iv = intervals_df.iloc[hit_idx[-1]]
            start_offset = (pd.Timestamp(first_iv["start_time"]) - ev_s).total_seconds() / 3600.0
            end_offset = (pd.Timestamp(last_iv["end_time"]) - ev_e).total_seconds() / 3600.0

        row_dict = ev.to_dict()
        row_dict.update(
            {
                "detected": detected,
                "n_overlapping_intervals": len(hit_idx),
                "start_offset_hours": start_offset,
                "end_offset_hours": end_offset,
            }
        )
        event_rows.append(row_dict)

    event_matches_df = pd.DataFrame(event_rows)
    n_events = len(event_matches_df)
    n_det = int(event_matches_df["detected"].sum())

    alert_rate_pct = np.nan
    if index is not None and len(index) > 0:
        mask = intervals_to_mask(index, intervals_df)
        alert_rate_pct = round(100.0 * mask.mean(), 3)

    summary = {
        "n_catalogue_events": n_events,
        "n_events_detected": n_det,
        "event_recall": round(n_det / n_events, 4) if n_events > 0 else np.nan,
        "n_intervals": len(intervals_df),
        "n_intervals_matched": len(matched_interval_idx),
        "interval_match_rate": round(len(matched_interval_idx) / len(intervals_df), 4) if len(intervals_df) > 0 else 0.0,
        "median_start_offset_hours": round(float(event_matches_df["start_offset_hours"].median()), 2) if n_det > 0 else np.nan,
        "median_end_offset_hours": round(float(event_matches_df["end_offset_hours"].median()), 2) if n_det > 0 else np.nan,
        "alert_rate_pct": alert_rate_pct,
    }
    return summary, event_matches_df


def stratify_icme_recall(event_matches_df: pd.DataFrame) -> pd.DataFrame:
    """Break down ICME recall by event speed/field strength to monitor weak-ICME misses."""
    if event_matches_df.empty or "detected" not in event_matches_df.columns:
        return pd.DataFrame()

    df = event_matches_df.copy()
    if "v_mean" in df.columns and df["v_mean"].notna().any():
        df["strength_bin"] = pd.cut(
            df["v_mean"],
            bins=[0, 450, 600, 3000],
            labels=["Weak (<450 km/s)", "Moderate (450-600 km/s)", "Fast (>=600 km/s)"],
        )
    elif "b_mean" in df.columns and df["b_mean"].notna().any():
        df["strength_bin"] = pd.cut(
            df["b_mean"],
            bins=[0, 10, 18, 300],
            labels=["Weak (<10 nT)", "Moderate (10-18 nT)", "Strong (>=18 nT)"],
        )
    else:
        return pd.DataFrame()

    grouped = (
        df.groupby("strength_bin", observed=False)["detected"]
        .agg(n_events="count", n_detected="sum", recall="mean")
        .reset_index()
    )
    grouped["recall"] = grouped["recall"].round(4)
    return grouped


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalanced classification metrics (PR-AUC, ROC-AUC, precision, recall, F1)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_hat = (y_p >= threshold).astype(int)

    has_both = len(np.unique(y_t)) >= 2
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both else float("nan")

    cm = confusion_matrix(y_t, y_hat, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "n_samples": len(y_t),
        "n_positive": int(y_t.sum()),
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else np.nan,
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else np.nan,
        "precision": round(float(precision_score(y_t, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y_t, y_hat, zero_division=0)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def validate_rules_against_catalogues(
    catalogue_intervals_df: pd.DataFrame,
    icme_df: pd.DataFrame | None = None,
    sir_df: pd.DataFrame | None = None,
    shock_df: pd.DataFrame | None = None,
    tolerance_hours: int = 12,
) -> pd.DataFrame:
    """Validate Stage 3 rule flags (ICME, SIR/CIR, Shock) against reference catalogues."""
    rows: list[dict[str, Any]] = []
    if catalogue_intervals_df.empty:
        return pd.DataFrame()

    checks = [
        ("ICME rule", "rule_icme", icme_df, "icme_start", "icme_end", None),
        ("SIR/CIR rule (1996-2009)", "rule_sir", sir_df, "start_time", "end_time", pd.Timestamp("2009-12-31 23:59:59")),
        ("Shock rule", "rule_shock", shock_df, "shock_time", None, None),
    ]

    for label, flag_col, cat_df, s_col, e_col, end_cutoff in checks:
        if cat_df is None or cat_df.empty or flag_col not in catalogue_intervals_df.columns:
            continue

        iv_sub = catalogue_intervals_df.copy()
        cat_sub = cat_df.copy()
        if end_cutoff is not None:
            iv_sub = iv_sub[pd.to_datetime(iv_sub["start_time"]) <= end_cutoff]
            cat_sub = cat_sub[pd.to_datetime(cat_sub[s_col]) <= end_cutoff]

        flagged_iv = iv_sub[iv_sub[flag_col].astype(bool)]
        if cat_sub.empty:
            continue
        summary, _ = evaluate_against_catalogue(
            flagged_iv, cat_sub, cat_start_col=s_col, cat_end_col=e_col, tolerance_hours=tolerance_hours
        )
        rows.append(
            {
                "rule": label,
                "n_flagged_intervals": len(flagged_iv),
                "n_catalogue_events": summary["n_catalogue_events"],
                "rule_recall_on_cat": summary["event_recall"],
                "rule_precision_proxy": summary["interval_match_rate"],
            }
        )

    return pd.DataFrame(rows)
