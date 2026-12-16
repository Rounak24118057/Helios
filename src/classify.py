"""Stage 2 supervised ICME classifier, Stage 3 physical rules, and Stage 4 Dst tagging."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import classification_metrics
from src.features import get_detection_feature_columns

INTERVAL_FEATURE_COLS = [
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
]


def label_intervals_with_icme(
    intervals_df: pd.DataFrame,
    icme_df: pd.DataFrame | None,
    min_event_overlap_frac: float = 0.5,
    min_interval_overlap_frac: float = 0.3,
    tolerance_hours: int = 0,
) -> pd.DataFrame:
    """Label each detected interval as ICME (1) or non-ICME (0) using catalogue overlap."""
    out = intervals_df.copy()
    if out.empty:
        out["is_icme_true"] = pd.Series(dtype=int)
        out["n_overlapping_icmes"] = pd.Series(dtype=int)
        out["matched_icme_id"] = pd.Series(dtype=object)
        out["icme_overlap_hours"] = pd.Series(dtype=float)
        return out

    if icme_df is None or icme_df.empty:
        out["is_icme_true"] = np.nan
        out["n_overlapping_icmes"] = 0
        out["matched_icme_id"] = None
        out["icme_overlap_hours"] = 0.0
        return out

    icme = icme_df.dropna(subset=["icme_start", "icme_end"]).copy()
    icme_starts = pd.to_datetime(icme["icme_start"]) - pd.Timedelta(hours=tolerance_hours)
    icme_ends = pd.to_datetime(icme["icme_end"]) + pd.Timedelta(hours=tolerance_hours)
    icme_s_ns = icme_starts.to_numpy(dtype="datetime64[ns]")
    icme_e_ns = icme_ends.to_numpy(dtype="datetime64[ns]")
    ev_durs = np.maximum((icme_e_ns - icme_s_ns) / np.timedelta64(1, "h"), 1.0)
    icme_ids = icme["icme_id"].tolist() if "icme_id" in icme.columns else [f"ICME_{i+1}" for i in range(len(icme))]

    labels: list[int] = []
    n_matches: list[int] = []
    best_ids: list[str | None] = []
    best_overlaps: list[float] = []

    for _, row in out.iterrows():
        iv_s = pd.Timestamp(row["start_time"])
        iv_e = pd.Timestamp(row["end_time"]) + pd.Timedelta(hours=1)
        iv_dur = max((iv_e - iv_s).total_seconds() / 3600.0, 1.0)

        iv_s_ns = np.datetime64(iv_s, "ns")
        iv_e_ns = np.datetime64(iv_e, "ns")
        ov_hours = np.maximum(
            (np.minimum(iv_e_ns, icme_e_ns) - np.maximum(iv_s_ns, icme_s_ns)) / np.timedelta64(1, "h"),
            0.0,
        )
        matched_mask = (ov_hours > 0) & (
            (ov_hours / ev_durs >= min_event_overlap_frac)
            | (ov_hours / iv_dur >= min_interval_overlap_frac)
        )

        n_hit = int(matched_mask.sum())
        n_matches.append(n_hit)
        labels.append(1 if n_hit > 0 else 0)
        if ov_hours.max() > 0:
            best_idx = int(np.argmax(ov_hours))
            best_ids.append(str(icme_ids[best_idx]))
            best_overlaps.append(round(float(ov_hours[best_idx]), 2))
        else:
            best_ids.append(None)
            best_overlaps.append(0.0)

    out["is_icme_true"] = labels
    out["n_overlapping_icmes"] = n_matches
    out["matched_icme_id"] = best_ids
    out["icme_overlap_hours"] = best_overlaps
    return out


def build_hourly_icme_labels(
    index: pd.DatetimeIndex,
    icme_df: pd.DataFrame,
) -> pd.Series:
    """Create binary hourly ICME labels aligned to index for hourly-classifier comparison."""
    y = pd.Series(0, index=index, dtype=int, name="is_icme_hour")
    for _, row in icme_df.dropna(subset=["icme_start", "icme_end"]).iterrows():
        y.loc[pd.Timestamp(row["icme_start"]) : pd.Timestamp(row["icme_end"])] = 1
    return y


def _make_icme_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Construct scikit-learn pipeline for interval-level ICME classification."""
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_name == "gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.05,
                        max_iter=200,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown ICME classifier model '{model_name}'.")


def train_icme_classifier(
    intervals_df: pd.DataFrame,
    train_end: str = "2009-12-31 23:59:59",
    model_names: tuple[str, ...] = ("logistic_regression", "random_forest", "gradient_boosting"),
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    """Train and time-validate interval-level ICME classifiers; add icme_prob column."""
    out = intervals_df.sort_values("start_time").reset_index(drop=True).copy()
    feat_cols = [c for c in INTERVAL_FEATURE_COLS if c in out.columns]

    if "is_icme_true" not in out.columns or out["is_icme_true"].isna().all():
        out["icme_prob"] = np.nan
        return out, pd.DataFrame(), pd.DataFrame(), {}

    labeled = out.dropna(subset=["is_icme_true"]).copy()
    labeled["is_icme_true"] = labeled["is_icme_true"].astype(int)

    cutoff = pd.Timestamp(train_end)
    train_mask = pd.to_datetime(labeled["start_time"]) <= cutoff
    train_df = labeled.loc[train_mask]
    test_df = labeled.loc[~train_mask]

    if len(train_df) < 20 or train_df["is_icme_true"].nunique() < 2:
        out["icme_prob"] = np.nan
        return out, pd.DataFrame(), pd.DataFrame(), {}

    X_train = train_df[feat_cols]
    y_train = train_df["is_icme_true"].to_numpy()
    X_test = test_df[feat_cols]
    y_test = test_df["is_icme_true"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=min(n_splits, max(2, len(train_df) // 25)))
    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}

    for m_name in model_names:
        oof_probs = np.full(len(train_df), np.nan)
        for tr_idx, va_idx in tscv.split(X_train):
            if len(np.unique(y_train[tr_idx])) < 2:
                continue
            pipe = _make_icme_pipeline(m_name, random_state=random_state)
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_probs[va_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]

        valid_oof = ~np.isnan(oof_probs)
        cv_m = classification_metrics(y_train[valid_oof], oof_probs[valid_oof]) if valid_oof.any() else {}
        cv_m["model"] = m_name
        cv_m["split"] = "time_series_cv"
        cv_rows.append(cv_m)

        full_pipe = _make_icme_pipeline(m_name, random_state=random_state)
        full_pipe.fit(X_train, y_train)
        fitted[m_name] = full_pipe

        if len(test_df) > 0:
            test_probs = full_pipe.predict_proba(X_test)[:, 1]
            tm = classification_metrics(y_test, test_probs)
            tm["model"] = m_name
            tm["split"] = "held_out_test"
            test_rows.append(tm)

    cv_df = pd.DataFrame(cv_rows)
    test_df_res = pd.DataFrame(test_rows)

    # Select best model by held-out CV PR-AUC (fallback to first model)
    best_model_name = model_names[0]
    if not cv_df.empty and "pr_auc" in cv_df.columns and cv_df["pr_auc"].notna().any():
        best_model_name = str(cv_df.loc[cv_df["pr_auc"].idxmax(), "model"])

    best_pipe = fitted[best_model_name]
    out["icme_prob"] = best_pipe.predict_proba(out[feat_cols])[:, 1]
    out["icme_model"] = best_model_name
    return out, cv_df, test_df_res, fitted


def train_hourly_icme_classifier(
    df: pd.DataFrame,
    icme_df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    train_end: str = "2009-12-31 23:59:59",
    random_state: int = 42,
) -> tuple[pd.Series, pd.DataFrame]:
    """Train an hourly ICME classifier and aggregate mean probabilities per detected interval."""
    feat_cols = get_detection_feature_columns(df, include_rolling=True)
    y_hour = build_hourly_icme_labels(df.index, icme_df)
    valid = df[["Vsw_kms", "B_nT", "Bz_GSM_nT", "Np_cm3", "Tp_K"]].notna().all(axis=1)

    cutoff = pd.Timestamp(train_end)
    train_mask = valid & (df.index <= cutoff)

    pipe = _make_icme_pipeline("gradient_boosting", random_state=random_state)
    pipe.fit(df.loc[train_mask, feat_cols], y_hour.loc[train_mask])

    hourly_prob = pd.Series(np.nan, index=df.index, name="hourly_icme_prob")
    hourly_prob.loc[valid] = pipe.predict_proba(df.loc[valid, feat_cols])[:, 1]

    out = intervals_df.copy()
    if not out.empty:
        out["icme_prob_hourly_avg"] = [
            float(hourly_prob.loc[pd.Timestamp(r["start_time"]) : pd.Timestamp(r["end_time"])].mean())
            for _, r in out.iterrows()
        ]
    return hourly_prob, out


def compute_sir_score(window_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate 5 Jian-style SIR physical criteria over an interval + context window."""
    if len(window_df) < 6:
        return {
            "sir_score": 0,
            "sig_speed_rise": False,
            "sig_pt_peak": False,
            "sig_density_pileup": False,
            "sig_temp_rise": False,
            "sig_field_enhancement": False,
        }

    v = window_df["Vsw_kms"].dropna()
    pt = window_df["Pt_nPa"].dropna() if "Pt_nPa" in window_df.columns else pd.Series(dtype=float)
    np_s = window_df["Np_cm3"].dropna()
    tp = window_df["Tp_K"].dropna()
    b = window_df["B_nT"].dropna()

    # 1. Speed rise >= 100 km/s with min occurring before max
    sig_speed = False
    t_v_max = None
    if len(v) >= 4:
        t_v_min = v.idxmin()
        v_after = v.loc[t_v_min:]
        if not v_after.empty:
            t_v_max = v_after.idxmax()
            sig_speed = bool((v_after.loc[t_v_max] - v.loc[t_v_min]) >= 100.0)

    # 2. Total pressure Pt peak in interior relative to both outer edges
    sig_pt = False
    if len(pt) >= 6:
        q = max(1, len(pt) // 4)
        left_edge = float(pt.iloc[:q].mean())
        right_edge = float(pt.iloc[-q:].mean())
        mid = pt.iloc[q:-q]
        if not mid.empty:
            edge_base = max(0.5 * (left_edge + right_edge), 1e-6)
            sig_pt = bool(float(mid.max()) >= 1.8 * edge_base and float(mid.max()) > left_edge and float(mid.max()) > right_edge)

    # 3. Density pile-up before stream interface / velocity peak
    sig_np = False
    t_np_max = None
    if len(np_s) >= 4:
        t_np_max = np_s.idxmax()
        np_base = max(float(np_s.quantile(0.25)), 1e-6)
        before_v_peak = True if t_v_max is None else (t_np_max <= t_v_max)
        sig_np = bool(before_v_peak and (float(np_s.max()) >= 1.5 * np_base or float(np_s.max()) >= 10.0))

    # 4. Proton temperature rise after stream interface
    sig_tp = False
    if len(tp) >= 4:
        split_t = t_np_max if (t_np_max is not None and t_np_max in tp.index) else tp.index[len(tp) // 2]
        pre_tp = tp.loc[:split_t]
        post_tp = tp.loc[split_t:]
        if len(pre_tp) >= 1 and len(post_tp) >= 1:
            sig_tp = bool(float(post_tp.mean()) > 1.2 * float(pre_tp.mean()))

    # 5. Magnetic field enhancement relative to outer baseline
    sig_b = False
    if len(b) >= 4:
        q = max(1, len(b) // 4)
        edge_b = 0.5 * (float(b.iloc[:q].mean()) + float(b.iloc[-q:].mean()))
        sig_b = bool(float(b.max()) >= max(10.0, 1.5 * edge_b))

    flags = [sig_speed, sig_pt, sig_np, sig_tp, sig_b]
    return {
        "sir_score": int(sum(flags)),
        "sig_speed_rise": sig_speed,
        "sig_pt_peak": sig_pt,
        "sig_density_pileup": sig_np,
        "sig_temp_rise": sig_tp,
        "sig_field_enhancement": sig_b,
    }


def _icme_physical_heuristic(row: pd.Series) -> bool:
    """Fallback physical ICME check (cold Tp/Texp < 0.5, enhanced B, low beta) when no ML prob."""
    tp_texp = row.get("Tp_Texp_min", np.nan)
    b_mean = row.get("B_mean", np.nan)
    beta_min = row.get("beta_min", np.nan)
    return bool(
        np.isfinite(tp_texp) and tp_texp < 0.5
        and np.isfinite(b_mean) and b_mean >= 8.0
        and (not np.isfinite(beta_min) or beta_min < 0.3)
    )


def classify_physical_origins(
    intervals_df: pd.DataFrame,
    df: pd.DataFrame,
    shock_df: pd.DataFrame | None = None,
    margin_hours: int = 18,
    icme_prob_thresh: float = 0.5,
    sir_min_score: int = 3,
    hss_v_thresh: float = 500.0,
    hss_min_hours: int = 12,
    cir_period_days: float = 27.0,
    cir_tol_days: float = 3.0,
) -> pd.DataFrame:
    """Apply Stage 3 physical interpretation rules (weak labels) in roadmap hierarchy."""
    out = intervals_df.copy()
    if out.empty:
        for col in ("rule_icme", "rule_sir", "rule_cir", "rule_hss", "rule_shock", "sir_score", "physical_class"):
            out[col] = pd.Series(dtype=object)
        return out

    shock_times = (
        pd.to_datetime(shock_df["shock_time"]).dropna().to_numpy(dtype="datetime64[ns]")
        if shock_df is not None and not shock_df.empty and "shock_time" in shock_df.columns
        else None
    )

    records: list[dict[str, Any]] = []
    margin = pd.Timedelta(hours=margin_hours)

    for _, row in out.iterrows():
        s = pd.Timestamp(row["start_time"])
        e = pd.Timestamp(row["end_time"])
        win = df.loc[s - margin : e + margin]

        # 1. ICME (supervised probability if available, else physical cold-plasma heuristic)
        icme_prob = row.get("icme_prob", np.nan)
        if np.isfinite(icme_prob):
            is_icme = bool(icme_prob >= icme_prob_thresh)
        else:
            is_icme = _icme_physical_heuristic(row)

        # 2. Jian-style SIR score on extended margin window
        sir_info = compute_sir_score(win)
        is_sir = bool(sir_info["sir_score"] >= sir_min_score)

        # 3. HSS: sustained Vsw >= hss_v_thresh for >= hss_min_hours, not ICME
        high_v_hours = int((win["Vsw_kms"] >= hss_v_thresh).sum()) if "Vsw_kms" in win.columns else 0
        is_hss = bool((not is_icme) and high_v_hours >= hss_min_hours)

        # 4. Shock-driven: simultaneous leading-edge jump OR CfA shock match within +/-3h
        lead_win = df.loc[s - pd.Timedelta(hours=3) : s + pd.Timedelta(hours=3)]
        jump_shock = False
        if {"dV_dt", "dB_dt", "dNp_dt", "dTp_dt"}.issubset(lead_win.columns) and not lead_win.empty:
            jump_shock = bool(
                (lead_win["dV_dt"].max() >= 40.0)
                and (lead_win["dB_dt"].max() >= 3.0)
                and (lead_win["dNp_dt"].max() >= 3.0)
                and (lead_win["dTp_dt"].max() > 0.0)
            )
        cat_shock = False
        if shock_times is not None and len(shock_times) > 0:
            lo_t = np.datetime64(s - pd.Timedelta(hours=3), "ns")
            hi_t = np.datetime64(e + pd.Timedelta(hours=3), "ns")
            cat_shock = bool(((shock_times >= lo_t) & (shock_times <= hi_t)).any())
        is_shock = bool(jump_shock or cat_shock)

        records.append(
            {
                "rule_icme": is_icme,
                "rule_sir": is_sir,
                "rule_hss": is_hss,
                "rule_shock": is_shock,
                "hss_high_v_hours": high_v_hours,
                **sir_info,
            }
        )

    rule_df = pd.DataFrame(records, index=out.index)
    for col in rule_df.columns:
        out[col] = rule_df[col]

    # CIR recurrence check: SIR (or HSS) recurring ~27 days earlier or later
    stream_mask = out["rule_sir"] | out["rule_hss"]
    stream_times = pd.to_datetime(out.loc[stream_mask, "start_time"]).to_numpy(dtype="datetime64[ns]")
    min_dt = np.timedelta64(int((cir_period_days - cir_tol_days) * 24), "h")
    max_dt = np.timedelta64(int((cir_period_days + cir_tol_days) * 24), "h")

    rule_cir: list[bool] = []
    for idx, row in out.iterrows():
        if not bool(row["rule_sir"]):
            rule_cir.append(False)
            continue
        t0 = np.datetime64(pd.Timestamp(row["start_time"]), "ns")
        diffs = np.abs(stream_times - t0)
        recurrent = bool(((diffs >= min_dt) & (diffs <= max_dt)).any())
        rule_cir.append(recurrent)
    out["rule_cir"] = rule_cir

    # Final class assignment (preserving SIR+HSS as natural stream pair; flagging Mixed when distinct drivers combine)
    classes: list[str] = []
    for _, row in out.iterrows():
        icme_f = bool(row["rule_icme"])
        sir_f = bool(row["rule_sir"])
        cir_f = bool(row["rule_cir"])
        hss_only_f = bool(row["rule_hss"]) and not sir_f
        shock_f = bool(row["rule_shock"])

        active_drivers = sum([icme_f, sir_f, hss_only_f, shock_f])
        if active_drivers >= 2:
            classes.append("Mixed")
        elif icme_f:
            classes.append("ICME")
        elif cir_f:
            classes.append("CIR")
        elif sir_f:
            classes.append("SIR")
        elif bool(row["rule_hss"]):
            classes.append("HSS")
        elif shock_f:
            classes.append("Shock-driven")
        else:
            classes.append("Unclassified")

    out["physical_class"] = classes
    return out


def dst_storm_category(dst_min: float) -> str:
    """Classify minimum Dst (nT) into Quiet / Weak / Moderate / Intense."""
    if not np.isfinite(dst_min):
        return "Unknown"
    if dst_min > -30.0:
        return "Quiet"
    if dst_min > -50.0:
        return "Weak"
    if dst_min > -100.0:
        return "Moderate"
    return "Intense"


def tag_dst_geoeffectiveness(
    intervals_df: pd.DataFrame,
    df: pd.DataFrame,
    post_window_hours: int = 12,
    geoeffective_thresh: float = -50.0,
) -> pd.DataFrame:
    """Tag each interval with min Dst (including short post-interval lag) and geoeffectiveness."""
    out = intervals_df.copy()
    if out.empty:
        for col in ("dst_min_in_interval", "dst_min", "dst_min_time", "dst_class", "geoeffective"):
            out[col] = pd.Series(dtype=object)
        return out

    dst_in_list: list[float] = []
    dst_min_list: list[float] = []
    dst_time_list: list[pd.Timestamp | pd.NaT] = []
    dst_class_list: list[str] = []
    geo_list: list[bool] = []

    post_delta = pd.Timedelta(hours=post_window_hours)

    for _, row in out.iterrows():
        s = pd.Timestamp(row["start_time"])
        e = pd.Timestamp(row["end_time"])

        in_sub = df.loc[s:e, "Dst_nT"].dropna() if "Dst_nT" in df.columns else pd.Series(dtype=float)
        lag_sub = df.loc[s : e + post_delta, "Dst_nT"].dropna() if "Dst_nT" in df.columns else pd.Series(dtype=float)

        in_min = float(in_sub.min()) if not in_sub.empty else float("nan")
        lag_min = float(lag_sub.min()) if not lag_sub.empty else float("nan")
        lag_time = lag_sub.idxmin() if not lag_sub.empty else pd.NaT

        dst_in_list.append(in_min)
        dst_min_list.append(lag_min)
        dst_time_list.append(lag_time)
        dst_class_list.append(dst_storm_category(lag_min))
        geo_list.append(bool(np.isfinite(lag_min) and lag_min <= geoeffective_thresh))

    out["dst_min_in_interval"] = dst_in_list
    out["dst_min"] = dst_min_list
    out["dst_min_time"] = dst_time_list
    out["dst_class"] = dst_class_list
    out["geoeffective"] = geo_list
    return out


def sample_non_flagged_dst_baseline(
    df: pd.DataFrame,
    intervals_df: pd.DataFrame,
    post_window_hours: int = 12,
    buffer_hours: int = 24,
    n_samples: int = 500,
    geoeffective_thresh: float = -50.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample quiet/non-flagged windows of matched duration to establish a baseline Dst rate."""
    if "Dst_nT" not in df.columns or df.empty:
        return pd.DataFrame()

    excluded = pd.Series(False, index=df.index)
    buf = pd.Timedelta(hours=buffer_hours)
    for _, row in intervals_df.iterrows():
        s = pd.Timestamp(row["start_time"]) - buf
        e = pd.Timestamp(row["end_time"]) + buf
        excluded.loc[s:e] = True

    durations = (
        intervals_df["duration_hours"].dropna().astype(int).to_numpy()
        if not intervals_df.empty and "duration_hours" in intervals_df.columns
        else np.array([12])
    )
    rng = np.random.default_rng(random_state)

    candidate_starts = df.index[~excluded]
    if len(candidate_starts) == 0:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    max_attempts = n_samples * 10
    attempts = 0

    while len(rows) < n_samples and attempts < max_attempts:
        attempts += 1
        s = pd.Timestamp(rng.choice(candidate_starts))
        dur = int(rng.choice(durations))
        e = s + pd.Timedelta(hours=max(dur - 1, 0))
        win = df.loc[s : e + pd.Timedelta(hours=post_window_hours)]
        if win.empty or excluded.loc[s:e].any():
            continue
        dst_vals = win["Dst_nT"].dropna()
        if dst_vals.empty:
            continue
        d_min = float(dst_vals.min())
        rows.append(
            {
                "start_time": s,
                "end_time": e,
                "duration_hours": dur,
                "dst_min": d_min,
                "dst_class": dst_storm_category(d_min),
                "geoeffective": bool(d_min <= geoeffective_thresh),
            }
        )

    return pd.DataFrame(rows)
