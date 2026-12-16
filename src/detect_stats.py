"""Statistical anomaly detection methods (single-parameter and multi-parameter baselines)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, MinCovDet

from src.intervals import scores_to_intervals

MAD_TO_SIGMA = 1.482602218505602
IQR_TO_SIGMA = 1.3489795003921634
DEFAULT_CORE_COLS = ["Vsw_kms", "log10_Np", "log10_Tp", "B_nT", "Bz_GSM_nT"]


def _robust_scale(valid: pd.Series) -> tuple[float, float]:
    """Return (median, sigma_equivalent_scale) with IQR/std fallbacks to avoid zero division."""
    med = float(valid.median())
    mad = float((valid - med).abs().median())
    scale = MAD_TO_SIGMA * mad
    if scale <= 1e-8:
        q75, q25 = float(valid.quantile(0.75)), float(valid.quantile(0.25))
        scale = (q75 - q25) / IQR_TO_SIGMA
    if scale <= 1e-8:
        scale = float(valid.std())
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    return med, scale


def global_zscore(
    series: pd.Series,
    train_mask: pd.Series | None = None,
) -> pd.Series:
    """Compute absolute global z-score |(x - mean) / std| calibrated on train_mask (or full series)."""
    ref = series[train_mask] if train_mask is not None else series
    valid = ref.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    mean = float(valid.mean())
    std = float(valid.std())
    if not np.isfinite(std) or std <= 1e-8:
        std = 1.0
    return (series - mean).abs() / std


def robust_zscore(
    series: pd.Series,
    train_mask: pd.Series | None = None,
) -> pd.Series:
    """Compute absolute robust z-score |x - median| / (1.4826 * MAD)."""
    ref = series[train_mask] if train_mask is not None else series
    valid = ref.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    med, scale = _robust_scale(valid)
    return (series - med).abs() / scale


def rolling_robust_zscore(
    series: pd.Series,
    window_hours: int = 27 * 24,
    min_periods: int = 24 * 7,
    causal: bool = False,
) -> pd.Series:
    """Compute rolling-window robust z-score using rolling median and rolling IQR scale.

    Uses Cython-backed rolling median and quantiles (IQR / 1.349 ≈ sigma) for fast execution
    across multi-decade hourly time series while mitigating 11-year solar-cycle drift.
    """
    center = not causal
    roll = series.rolling(window=window_hours, min_periods=min_periods, center=center)
    roll_med = roll.median()
    roll_iqr = roll.quantile(0.75) - roll.quantile(0.25)
    scale = (roll_iqr / IQR_TO_SIGMA).clip(lower=1e-6)

    # Backfill initial edge hours only if global scale is valid when window is smaller than min_periods
    _, global_scale = _robust_scale(series.dropna()) if series.notna().any() else (0.0, 1.0)
    scale = scale.fillna(global_scale).clip(lower=1e-6)
    return (series - roll_med).abs() / scale


def tukey_iqr_score(
    series: pd.Series,
    train_mask: pd.Series | None = None,
) -> pd.Series:
    """Return distance outside [Q1, Q3] in units of IQR (score >= 1.5 is a Tukey outlier)."""
    ref = series[train_mask] if train_mask is not None else series
    valid = ref.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = max(q3 - q1, 1e-6)
    exceedance = np.maximum(q1 - series, series - q3) / iqr
    return exceedance.clip(lower=0.0).where(series.notna(), np.nan)


def rate_of_change_score(
    df: pd.DataFrame,
    train_mask: pd.Series | None = None,
) -> pd.Series:
    """Combine robust z-scores of |dV/dt|, |dB/dt|, and |dNp/dt| to highlight shocks/sheaths."""
    deriv_cols = [c for c in ("abs_dV_dt", "abs_dB_dt", "abs_dNp_dt") if c in df.columns]
    if not deriv_cols:
        raise ValueError("Derived derivative columns missing; run build_feature_table first.")
    z_parts = [robust_zscore(df[c], train_mask=train_mask) for c in deriv_cols]
    z_frame = pd.concat(z_parts, axis=1)
    # RMS across available derivative robust z-scores
    return np.sqrt((z_frame ** 2).mean(axis=1))


def sustained_negative_bz_score(
    df: pd.DataFrame,
    window_hours: int = 3,
    scale_nT: float = 5.0,
) -> pd.Series:
    """Score sustained southward IMF Bz (-Bz averaged over window_hours, normalized by scale_nT)."""
    bz_south = np.maximum(-df["Bz_GSM_nT"], 0.0)
    sustained = bz_south.rolling(window=window_hours, min_periods=1).mean()
    return (sustained / scale_nT).where(df["Bz_GSM_nT"].notna(), np.nan)


def mahalanobis_distance(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    robust: bool = True,
    train_mask: pd.Series | None = None,
    max_fit_samples: int = 40000,
    random_state: int = 42,
) -> pd.Series:
    """Compute multivariate Mahalanobis distance using MinCovDet (or LedoitWolf fallback)."""
    cols = [c for c in (feature_cols or DEFAULT_CORE_COLS) if c in df.columns]
    if not cols:
        raise ValueError("No valid feature columns found for Mahalanobis distance.")

    X_all = df[cols]
    valid_all = X_all.notna().all(axis=1)
    fit_mask = valid_all & train_mask if train_mask is not None else valid_all

    X_fit = X_all.loc[fit_mask].to_numpy(dtype=float)
    if len(X_fit) == 0:
        return pd.Series(np.nan, index=df.index, name="stat_mahalanobis")

    if len(X_fit) > max_fit_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_fit), size=max_fit_samples, replace=False)
        X_fit = X_fit[idx]

    # Standardize first for numerical stability in covariance inversion
    med = np.median(X_fit, axis=0)
    mad = np.median(np.abs(X_fit - med), axis=0) * MAD_TO_SIGMA
    scale = np.where(mad > 1e-6, mad, np.maximum(np.std(X_fit, axis=0), 1e-6))
    X_fit_std = (X_fit - med) / scale

    estimator: Any
    if robust:
        try:
            estimator = MinCovDet(random_state=random_state).fit(X_fit_std)
        except Exception:
            estimator = LedoitWolf().fit(X_fit_std)
    else:
        estimator = LedoitWolf().fit(X_fit_std)

    distances = pd.Series(np.nan, index=df.index, dtype=float, name="stat_mahalanobis")
    X_valid_std = (X_all.loc[valid_all].to_numpy(dtype=float) - med) / scale
    distances.loc[valid_all] = np.sqrt(np.maximum(estimator.mahalanobis(X_valid_std), 0.0))
    return distances


def compute_stat_scores(
    df: pd.DataFrame,
    train_mask: pd.Series | None = None,
    rolling_window_hours: int = 27 * 24,
    causal_rolling: bool = False,
) -> pd.DataFrame:
    """Compute the full suite of single-parameter and multivariate statistical anomaly scores."""
    core_cols = [c for c in DEFAULT_CORE_COLS if c in df.columns]
    if not core_cols:
        raise ValueError("DataFrame missing core solar wind columns.")

    scores: dict[str, pd.Series] = {}

    global_parts: list[pd.Series] = []
    robust_parts: list[pd.Series] = []
    rolling_parts: list[pd.Series] = []
    tukey_parts: list[pd.Series] = []

    for col in core_cols:
        short = col.replace("_kms", "").replace("_nT", "").replace("_GSM", "").replace("log10_", "")
        gz = global_zscore(df[col], train_mask=train_mask)
        rz = robust_zscore(df[col], train_mask=train_mask)
        rlz = rolling_robust_zscore(
            df[col],
            window_hours=rolling_window_hours,
            causal=causal_rolling,
        )
        tk = tukey_iqr_score(df[col], train_mask=train_mask)

        scores[f"robz_{short}"] = rz
        scores[f"rollz_{short}"] = rlz
        global_parts.append(gz)
        robust_parts.append(rz)
        rolling_parts.append(rlz)
        tukey_parts.append(tk)

    scores["stat_global_z_max"] = pd.concat(global_parts, axis=1).max(axis=1)
    scores["stat_robust_z_max"] = pd.concat(robust_parts, axis=1).max(axis=1)
    rolling_frame = pd.concat(rolling_parts, axis=1)
    scores["stat_rolling_z_max"] = rolling_frame.max(axis=1)
    scores["stat_n_params_gt3"] = (rolling_frame >= 3.0).sum(axis=1).astype(float)
    scores["stat_tukey_max"] = pd.concat(tukey_parts, axis=1).max(axis=1)

    if {"abs_dV_dt", "abs_dB_dt", "abs_dNp_dt"}.issubset(df.columns):
        scores["stat_rate_of_change"] = rate_of_change_score(df, train_mask=train_mask)

    if "Bz_GSM_nT" in df.columns:
        scores["stat_bz_south"] = sustained_negative_bz_score(df)

    scores["stat_mahalanobis"] = mahalanobis_distance(
        df,
        feature_cols=core_cols,
        robust=True,
        train_mask=train_mask,
    )

    return pd.DataFrame(scores, index=df.index)


DEFAULT_THRESHOLDS: dict[str, tuple[float, float]] = {
    "rolling_z": (3.2, 2.2),
    "robust_z": (3.5, 2.3),
    "global_z": (3.0, 2.0),
    "mahalanobis": (5.0, 3.5),
    "tukey": (1.5, 0.8),
    "rate_of_change": (3.0, 2.0),
    "bz_south": (2.0, 1.2),
}

METHOD_SCORE_COL: dict[str, str] = {
    "rolling_z": "stat_rolling_z_max",
    "robust_z": "stat_robust_z_max",
    "global_z": "stat_global_z_max",
    "mahalanobis": "stat_mahalanobis",
    "tukey": "stat_tukey_max",
    "rate_of_change": "stat_rate_of_change",
    "bz_south": "stat_bz_south",
}


def detect_stats_with_scores(
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    precomputed_scores: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run statistical anomaly detection and return (intervals_df, flagged_mask, scores_df)."""
    cfg = params or {}
    method = cfg.get("method", "rolling_z")
    if method not in METHOD_SCORE_COL:
        raise ValueError(f"Unknown statistical method '{method}'. Choose from {list(METHOD_SCORE_COL)}.")

    train_mask = cfg.get("train_mask")
    rolling_window = int(cfg.get("rolling_window_hours", 27 * 24))
    causal_rolling = bool(cfg.get("causal_rolling", False))

    scores_df = (
        precomputed_scores
        if precomputed_scores is not None
        else compute_stat_scores(
            df,
            train_mask=train_mask,
            rolling_window_hours=rolling_window,
            causal_rolling=causal_rolling,
        )
    )

    default_hi, default_lo = DEFAULT_THRESHOLDS[method]
    high_thresh = float(cfg.get("high_thresh", default_hi))
    low_thresh = float(cfg.get("low_thresh", default_lo))
    max_gap_hours = int(cfg.get("max_gap_hours", 2))
    min_duration_hours = int(cfg.get("min_duration_hours", 4))

    score_series = scores_df[METHOD_SCORE_COL[method]]
    intervals_df, flagged_mask = scores_to_intervals(
        df=df,
        scores=score_series,
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        max_gap_hours=max_gap_hours,
        min_duration_hours=min_duration_hours,
        method_name=f"stat_{method}",
    )
    return intervals_df, flagged_mask, scores_df


def detect_stats(
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Statistical anomaly detection entry point: detect_stats(df, params) -> intervals."""
    intervals_df, _, _ = detect_stats_with_scores(df, params=params)
    return intervals_df
