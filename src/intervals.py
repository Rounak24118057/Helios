"""Persistence filtering (hysteresis, gap bridging, min duration) and interval summarization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SUMMARY_COLUMNS = [
    "interval_id",
    "method",
    "start_time",
    "end_time",
    "duration_hours",
    "Vsw_max",
    "Vsw_mean",
    "Vsw_min",
    "Vsw_std",
    "Np_max",
    "Np_mean",
    "Np_min",
    "Tp_max",
    "Tp_mean",
    "Tp_min",
    "B_max",
    "B_mean",
    "B_min",
    "B_std",
    "Bz_min",
    "Bz_mean",
    "Bz_max",
    "Pdyn_max",
    "Pt_max",
    "beta_min",
    "Tp_Texp_min",
    "Tp_Texp_mean",
    "dV_dt_max",
    "dB_dt_max",
    "dNp_dt_max",
    "leading_dV",
    "leading_dB",
    "leading_dNp",
    "leading_dTp",
    "field_rotation_proxy",
    "peak_score",
    "mean_score",
]


def hysteresis_mask(
    scores: pd.Series,
    high_thresh: float,
    low_thresh: float | None = None,
) -> pd.Series:
    """Apply dual-threshold hysteresis: start at >= high_thresh, stay active while >= low_thresh."""
    low = high_thresh if low_thresh is None else min(high_thresh, low_thresh)
    vals = scores.to_numpy(dtype=float)
    active = np.zeros(len(vals), dtype=bool)

    in_event = False
    for i, val in enumerate(vals):
        if np.isnan(val):
            in_event = False
            continue
        if not in_event:
            if val >= high_thresh:
                in_event = True
                active[i] = True
        else:
            if val >= low:
                active[i] = True
            else:
                in_event = False

    return pd.Series(active, index=scores.index, name="hysteresis_active")


def _active_spans(active: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Extract contiguous hourly (start, end) spans where active is True."""
    if active.empty or not active.any():
        return []
    true_times = active.index[active.to_numpy(dtype=bool)]
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    span_start = true_times[0]
    prev_t = true_times[0]
    one_hour = pd.Timedelta(hours=1)

    for ts in true_times[1:]:
        if ts - prev_t > one_hour:
            spans.append((span_start, prev_t))
            span_start = ts
        prev_t = ts
    spans.append((span_start, prev_t))
    return spans


def bridge_short_gaps(active: pd.Series, max_gap_hours: int = 2) -> pd.Series:
    """Bridge unflagged gaps of length <= max_gap_hours between adjacent active runs."""
    if max_gap_hours <= 0 or active.empty or not active.any():
        return active.copy()

    spans = _active_spans(active)
    if len(spans) <= 1:
        return active.copy()

    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = [spans[0]]
    max_delta = pd.Timedelta(hours=max_gap_hours + 1)

    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e <= max_delta:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    out = pd.Series(False, index=active.index, name=active.name)
    for s, e in merged:
        out.loc[s:e] = True
    return out


def extract_interval_bounds(
    active: pd.Series,
    min_duration_hours: int = 4,
) -> pd.DataFrame:
    """Convert a boolean hourly mask into interval (start_time, end_time, duration_hours) rows."""
    spans = _active_spans(active)
    rows: list[dict[str, Any]] = []
    for s, e in spans:
        dur = int((e - s).total_seconds() // 3600) + 1
        if dur >= min_duration_hours:
            rows.append(
                {
                    "start_time": s,
                    "end_time": e,
                    "duration_hours": dur,
                }
            )
    return pd.DataFrame(rows, columns=["start_time", "end_time", "duration_hours"])


def _safe_stat(series: pd.Series | None, func: str) -> float:
    """Compute a summary statistic safely, returning NaN when empty or all-missing."""
    if series is None:
        return float("nan")
    valid = series.dropna()
    if valid.empty:
        return float("nan")
    return float(getattr(valid, func)())


def summarize_intervals(
    df: pd.DataFrame,
    bounds_df: pd.DataFrame,
    scores: pd.Series | None = None,
    method_name: str = "detector",
) -> pd.DataFrame:
    """Compute physical and anomaly-score summaries for each detected interval."""
    if bounds_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    rows: list[dict[str, Any]] = []
    prefix = method_name.upper().replace(" ", "_")

    for idx, row in bounds_df.reset_index(drop=True).iterrows():
        s: pd.Timestamp = pd.Timestamp(row["start_time"])
        e: pd.Timestamp = pd.Timestamp(row["end_time"])
        dur = int(row["duration_hours"])
        sub = df.loc[s:e]

        # Leading-edge window (+/- 2 hours around start_time) for shock/sheath jump sizing
        lead_sub = df.loc[s - pd.Timedelta(hours=2) : s + pd.Timedelta(hours=2)]

        b_mean = _safe_stat(sub.get("B_nT"), "mean")
        bz_min = _safe_stat(sub.get("Bz_GSM_nT"), "min")
        bz_max = _safe_stat(sub.get("Bz_GSM_nT"), "max")
        rot_proxy = (
            float((bz_max - bz_min) / b_mean)
            if np.isfinite(bz_max) and np.isfinite(bz_min) and np.isfinite(b_mean) and b_mean > 0
            else float("nan")
        )

        sub_scores = scores.loc[s:e] if scores is not None else None

        rows.append(
            {
                "interval_id": f"{prefix}_{idx + 1:04d}",
                "method": method_name,
                "start_time": s,
                "end_time": e,
                "duration_hours": dur,
                "Vsw_max": _safe_stat(sub.get("Vsw_kms"), "max"),
                "Vsw_mean": _safe_stat(sub.get("Vsw_kms"), "mean"),
                "Vsw_min": _safe_stat(sub.get("Vsw_kms"), "min"),
                "Vsw_std": _safe_stat(sub.get("Vsw_kms"), "std"),
                "Np_max": _safe_stat(sub.get("Np_cm3"), "max"),
                "Np_mean": _safe_stat(sub.get("Np_cm3"), "mean"),
                "Np_min": _safe_stat(sub.get("Np_cm3"), "min"),
                "Tp_max": _safe_stat(sub.get("Tp_K"), "max"),
                "Tp_mean": _safe_stat(sub.get("Tp_K"), "mean"),
                "Tp_min": _safe_stat(sub.get("Tp_K"), "min"),
                "B_max": _safe_stat(sub.get("B_nT"), "max"),
                "B_mean": b_mean,
                "B_min": _safe_stat(sub.get("B_nT"), "min"),
                "B_std": _safe_stat(sub.get("B_nT"), "std"),
                "Bz_min": bz_min,
                "Bz_mean": _safe_stat(sub.get("Bz_GSM_nT"), "mean"),
                "Bz_max": bz_max,
                "Pdyn_max": _safe_stat(sub.get("Pdyn_nPa"), "max"),
                "Pt_max": _safe_stat(sub.get("Pt_nPa"), "max"),
                "beta_min": _safe_stat(sub.get("beta_p"), "min"),
                "Tp_Texp_min": _safe_stat(sub.get("Tp_Texp_ratio"), "min"),
                "Tp_Texp_mean": _safe_stat(sub.get("Tp_Texp_ratio"), "mean"),
                "dV_dt_max": _safe_stat(sub.get("dV_dt"), "max"),
                "dB_dt_max": _safe_stat(sub.get("dB_dt"), "max"),
                "dNp_dt_max": _safe_stat(sub.get("dNp_dt"), "max"),
                "leading_dV": _safe_stat(lead_sub.get("dV_dt"), "max"),
                "leading_dB": _safe_stat(lead_sub.get("dB_dt"), "max"),
                "leading_dNp": _safe_stat(lead_sub.get("dNp_dt"), "max"),
                "leading_dTp": _safe_stat(lead_sub.get("dTp_dt"), "max"),
                "field_rotation_proxy": rot_proxy,
                "peak_score": _safe_stat(sub_scores, "max"),
                "mean_score": _safe_stat(sub_scores, "mean"),
            }
        )

    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def intervals_to_mask(index: pd.DatetimeIndex, intervals_df: pd.DataFrame) -> pd.Series:
    """Create a boolean hourly mask aligned to index from an intervals DataFrame."""
    mask = pd.Series(False, index=index, name="flagged")
    if intervals_df.empty:
        return mask
    for _, row in intervals_df.iterrows():
        mask.loc[pd.Timestamp(row["start_time"]) : pd.Timestamp(row["end_time"])] = True
    return mask


def scores_to_intervals(
    df: pd.DataFrame,
    scores: pd.Series,
    high_thresh: float,
    low_thresh: float | None = None,
    max_gap_hours: int = 2,
    min_duration_hours: int = 4,
    method_name: str = "detector",
) -> tuple[pd.DataFrame, pd.Series]:
    """Convert continuous hourly anomaly scores into summarized intervals and final hourly mask."""
    hyst = hysteresis_mask(scores, high_thresh=high_thresh, low_thresh=low_thresh)
    bridged = bridge_short_gaps(hyst, max_gap_hours=max_gap_hours)
    bounds = extract_interval_bounds(bridged, min_duration_hours=min_duration_hours)
    intervals = summarize_intervals(df, bounds, scores=scores, method_name=method_name)
    final_mask = intervals_to_mask(df.index, intervals)
    return intervals, final_mask


def merge_method_intervals(
    df: pd.DataFrame,
    method_intervals: dict[str, pd.DataFrame],
    stat_methods: set[str] | None = None,
    ml_methods: set[str] | None = None,
    min_duration_hours: int = 4,
    max_gap_hours: int = 1,
    method_scores: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Merge intervals detected across multiple methods into a master anomaly catalogue."""
    if not method_intervals:
        return pd.DataFrame(columns=SUMMARY_COLUMNS + ["detected_by_methods", "n_methods", "found_by_stats", "found_by_ml", "found_by"])

    stat_set = stat_methods or {m for m in method_intervals if m.startswith("stat")}
    ml_set = ml_methods or {m for m in method_intervals if m.startswith("ml")}

    method_masks = {
        name: intervals_to_mask(df.index, iv_df)
        for name, iv_df in method_intervals.items()
    }

    union_mask = pd.Series(False, index=df.index)
    for m in method_masks.values():
        union_mask = union_mask | m

    bridged = bridge_short_gaps(union_mask, max_gap_hours=max_gap_hours)
    bounds = extract_interval_bounds(bridged, min_duration_hours=min_duration_hours)

    composite_score = None
    if method_scores:
        score_df = pd.DataFrame(method_scores, index=df.index)
        composite_score = score_df.max(axis=1)

    master = summarize_intervals(df, bounds, scores=composite_score, method_name="MASTER")
    if master.empty:
        for col in ("detected_by_methods", "n_methods", "found_by_stats", "found_by_ml", "found_by"):
            master[col] = pd.Series(dtype=object)
        return master

    detected_lists: list[str] = []
    n_methods_list: list[int] = []
    stats_flags: list[bool] = []
    ml_flags: list[bool] = []
    found_by_labels: list[str] = []

    for _, row in master.iterrows():
        s, e = pd.Timestamp(row["start_time"]), pd.Timestamp(row["end_time"])
        hit_methods = [
            name for name, m in method_masks.items() if bool(m.loc[s:e].any())
        ]
        has_stat = any(m in stat_set for m in hit_methods)
        has_ml = any(m in ml_set for m in hit_methods)
        if has_stat and has_ml:
            tag = "both"
        elif has_stat:
            tag = "stats_only"
        elif has_ml:
            tag = "ml_only"
        else:
            tag = "other"

        detected_lists.append(";".join(hit_methods))
        n_methods_list.append(len(hit_methods))
        stats_flags.append(has_stat)
        ml_flags.append(has_ml)
        found_by_labels.append(tag)

    master["detected_by_methods"] = detected_lists
    master["n_methods"] = n_methods_list
    master["found_by_stats"] = stats_flags
    master["found_by_ml"] = ml_flags
    master["found_by"] = found_by_labels
    return master
