Dashboard
 · PY
"""Interactive Streamlit dashboard for Solar Wind Anomaly Detection & Space Weather Analysis."""
 
from __future__ import annotations
 
import sys
from pathlib import Path
 
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
 
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
 
from app.solar_system_component import render_solar_system_explorer
from src.classify import tag_dst_geoeffectiveness
from src.data_io import PROCESSED_DATA_DIR, load_catalogue, load_processed_omni, load_raw_omni, preprocess_omni
from src.detect_ml import threshold_from_contamination
from src.detect_stats import DEFAULT_THRESHOLDS
from src.features import add_physical_features
from src.intervals import intervals_to_mask, scores_to_intervals
 
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
 
TAB_EXPLORER = "3D Orbit & Time Explorer"
TAB_BENCHMARKS = "Our Proposed Architecture & Benchmarks"
TAB_STAGE1 = "Stage 1: Statistics vs. ML Comparison"
 
# Full-screen spinner, visible only while Streamlit is running the script.
# The 0.3 s delay stops it from flashing on very quick updates.
LOADING_OVERLAY_CSS = """
<style>
.stApp:has([data-testid="stStatusWidget"])::before,
.stApp:has([data-testid="stStatusWidget"])::after {
    content: "";
    position: fixed;
    z-index: 999999;
    pointer-events: none;
    opacity: 0;
}
.stApp:has([data-testid="stStatusWidget"])::before {
    inset: 0;
    background: rgba(0, 0, 0, 0.55);
    animation: loader-show 0.2s linear 0.3s forwards;
}
.stApp:has([data-testid="stStatusWidget"])::after {
    top: calc(50% - 32px);
    left: calc(50% - 32px);
    width: 64px;
    height: 64px;
    box-sizing: border-box;
    border-radius: 50%;
    border: 6px solid rgba(34, 197, 94, 0.25);
    border-top-color: #22c55e;
    animation: loader-show 0.2s linear 0.3s forwards, loader-spin 0.9s linear infinite;
}
@keyframes loader-show { to { opacity: 1; } }
@keyframes loader-spin { to { transform: rotate(360deg); } }
</style>
"""
 
 
def _on_compare_toggle() -> None:
    """Jump to the Stage 1 graphs when the comparison is ticked, and back when unticked."""
    if st.session_state["compare_stat_vs_ml"]:
        st.session_state["main_tabs"] = TAB_BENCHMARKS
        st.session_state["stage_tabs"] = TAB_STAGE1
        st.session_state["scroll_to_tabs"] = st.session_state.get("scroll_count", 0) + 1
        st.session_state["scroll_count"] = st.session_state["scroll_to_tabs"]
    else:
        st.session_state["main_tabs"] = TAB_EXPLORER
 
SCORE_LABELS = {
    "stat_mahalanobis": "Statistical: Robust Mahalanobis (Selected)",
    "stat_rolling_z_max": "Statistical: 27-day Rolling Robust Z",
    "stat_robust_z_max": "Statistical: Global Robust Z",
    "stat_global_z_max": "Statistical: Global Z-Score",
    "stat_tukey_max": "Statistical: Tukey IQR Exceedance",
    "stat_rate_of_change": "Statistical: Rate-of-Change (Shock)",
    "ml_if_score": "ML: Isolation Forest",
    "ml_lof_score": "ML: Local Outlier Factor",
    "ml_ocsvm_score": "ML: One-Class SVM",
    "ml_gmm_score": "ML: Gaussian Mixture (NLL)",
    "ml_ae_score": "ML: MLP Autoencoder (MSE)",
}
 
 
@st.cache_data(show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    pq_clean = PROCESSED_DATA_DIR / "omni_hourly_clean.parquet"
    if pq_clean.exists():
        df = load_processed_omni(pq_clean)
    else:
        raw_df = load_raw_omni()
        clean_df, _, _ = preprocess_omni(raw_df, max_gap_hours=3)
        df = add_physical_features(clean_df)
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq_clean, index=True)
    scores_path = OUTPUTS_DIR / "scores.parquet"
    scores = pd.read_parquet(scores_path) if scores_path.exists() else None
    if scores is not None:
        scores.index = pd.to_datetime(scores.index).tz_localize(None)
    pq_path = OUTPUTS_DIR / "anomaly_catalogue.parquet"
    csv_path = OUTPUTS_DIR / "anomaly_catalogue.csv"
    if pq_path.exists():
        catalogue = pd.read_parquet(pq_path)
        catalogue["start_time"] = pd.to_datetime(catalogue["start_time"])
        catalogue["end_time"] = pd.to_datetime(catalogue["end_time"])
    elif csv_path.exists():
        catalogue = pd.read_csv(csv_path, parse_dates=["start_time", "end_time"])
    else:
        catalogue = None
    return df, scores, catalogue
 
 
@st.cache_data(show_spinner=False)
def build_daily_orbit_summary(
    df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    master_cat: pd.DataFrame | None,
) -> pd.DataFrame:
    """Precompute daily solar wind, Dst, and anomaly summary for the Solar System orbit explorer."""
    daily = df[["Vsw_kms", "Np_cm3", "B_nT"]].resample("1D").mean()
    daily["Bz_min_day"] = df["Bz_GSM_nT"].resample("1D").min()
    daily["Dst_min_day"] = df["Dst_nT"].resample("1D").min()
    if scores_df is not None and "stat_mahalanobis" in scores_df.columns:
        daily["mahal_max"] = scores_df["stat_mahalanobis"].resample("1D").max()
    else:
        daily["mahal_max"] = np.nan
 
    daily["flagged"] = False
    daily["physical_class"] = ""
    if master_cat is not None and not master_cat.empty:
        # Priority order if multiple events fall on the same UTC day
        prio = {"ICME": 0, "Mixed": 1, "CIR": 2, "SIR": 3, "HSS": 4, "Shock-driven": 5, "Unclassified": 6}
        best_prio: dict[pd.Timestamp, int] = {}
        for _, row in master_cat.iterrows():
            s_day = pd.Timestamp(row["start_time"]).floor("D")
            e_day = pd.Timestamp(row["end_time"]).floor("D")
            cls_name = str(row.get("physical_class", "Anomaly") or "Anomaly")
            p_val = prio.get(cls_name, 7)
            for d in pd.date_range(s_day, e_day, freq="1D"):
                if d in daily.index:
                    daily.at[d, "flagged"] = True
                    if d not in best_prio or p_val < best_prio[d]:
                        best_prio[d] = p_val
                        daily.at[d, "physical_class"] = cls_name
    return daily
 
 
def _build_orbit_payload(
    daily_df: pd.DataFrame,
    master_cat: pd.DataFrame | None,
    selected_date: pd.Timestamp,
) -> dict:
    """Build JSON-serializable payload for a single Earth orbital year."""
    years = sorted({int(y) for y in daily_df.index.year if y <= 2017} | {int(selected_date.year)})
    yr = int(selected_date.year)
    yr_sub = daily_df[daily_df.index.year == yr]
    if yr_sub.empty:
        yr = years[0]
        yr_sub = daily_df[daily_df.index.year == yr]
 
    def _clean(val: object) -> float | None:
        if val is None or pd.isna(val):
            return None
        return round(float(val), 2)
 
    days_list = []
    date_to_idx: dict[str, int] = {}
    for idx, (ts, row) in enumerate(yr_sub.iterrows()):
        d_str = ts.strftime("%Y-%m-%d")
        date_to_idx[d_str] = idx
        days_list.append(
            {
                "date": d_str,
                "vsw": _clean(row["Vsw_kms"]),
                "np": _clean(row["Np_cm3"]),
                "b": _clean(row["B_nT"]),
                "bz": _clean(row["Bz_min_day"]),
                "dst": _clean(row["Dst_min_day"]),
                "mahal": _clean(row["mahal_max"]),
                "flagged": bool(row["flagged"]),
                "cls": str(row["physical_class"] or ""),
            }
        )
 
    events_list = []
    if master_cat is not None and not master_cat.empty:
        ev_yr = master_cat[pd.to_datetime(master_cat["start_time"]).dt.year == yr]
        for _, ev in ev_yr.iterrows():
            d_str = pd.Timestamp(ev["start_time"]).strftime("%Y-%m-%d")
            if d_str in date_to_idx:
                events_list.append(
                    {
                        "doy_idx": date_to_idx[d_str],
                        "cls": str(ev.get("physical_class", "Unclassified") or "Unclassified"),
                        "dst": _clean(ev.get("dst_min")),
                    }
                )
 
    return {
        "years": years,
        "selected_year": yr,
        "selected_date": selected_date.strftime("%Y-%m-%d"),
        "days": days_list,
        "events": events_list,
    }
 
 
@st.cache_data(show_spinner=False)
def compute_superposed_epoch_icme(
    df: pd.DataFrame,
    icme_df: pd.DataFrame | None,
    master_cat: pd.DataFrame | None,
    cycle_scope: str = "All (1996–2018)",
    hours_before: int = 24,
    hours_after: int = 48,
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]], int, int]:
    """Compute median & IQR superposed-epoch profiles for Actual vs Predicted ICMEs."""
    rel_hours = np.arange(-hours_before, hours_after + 1)
    vars_spec = ["Vsw_kms", "B_nT", "Tp_Texp_ratio", "Dst_nT"]
 
    def _filter_scope(ts_series: pd.Series) -> pd.Series:
        ts = pd.to_datetime(ts_series).dropna()
        ts = ts[(ts >= df.index.min()) & (ts <= df.index.max())]
        cutoff = pd.Timestamp("2009-12-31 23:59:59")
        if cycle_scope.startswith("Train"):
            ts = ts[ts <= cutoff]
        elif cycle_scope.startswith("Held-out"):
            ts = ts[ts > cutoff]
        return ts
 
    def _aggregate_epochs(start_times: pd.Series) -> tuple[dict[str, dict[str, np.ndarray]], int]:
        if start_times.empty:
            return {}, 0
        idx_map = {ts: i for i, ts in enumerate(df.index)}
        n_rows = len(df)
        valid_indices = [idx_map.get(pd.Timestamp(t).floor("h")) for t in start_times]
        valid_indices = [i for i in valid_indices if i is not None]
        if not valid_indices:
            return {}, 0
 
        base_idx = np.asarray(valid_indices, dtype=int)[:, None] + rel_hours[None, :]
        in_bounds = (base_idx >= 0) & (base_idx < n_rows)
        safe_idx = np.clip(base_idx, 0, n_rows - 1)
 
        out_stats: dict[str, dict[str, np.ndarray]] = {}
        for col in vars_spec:
            if col not in df.columns:
                continue
            arr_vals = df[col].to_numpy(dtype=float)
            mat = np.where(in_bounds, arr_vals[safe_idx], np.nan)
            out_stats[col] = {
                "median": np.nanmedian(mat, axis=0),
                "q25": np.nanpercentile(mat, 25, axis=0),
                "q75": np.nanpercentile(mat, 75, axis=0),
            }
        return out_stats, len(valid_indices)
 
    actual_starts = (
        _filter_scope(icme_df["icme_start"])
        if icme_df is not None and not icme_df.empty and "icme_start" in icme_df.columns
        else pd.Series(dtype="datetime64[ns]")
    )
    if master_cat is not None and not master_cat.empty:
        if "physical_class" in master_cat.columns:
            pred_rows = master_cat[master_cat["physical_class"] == "ICME"]
        elif "icme_prob" in master_cat.columns:
            pred_rows = master_cat[master_cat["icme_prob"] >= 0.5]
        else:
            pred_rows = master_cat.iloc[0:0]
        pred_starts = _filter_scope(pred_rows["start_time"])
    else:
        pred_starts = pd.Series(dtype="datetime64[ns]")
 
    actual_stats, n_actual = _aggregate_epochs(actual_starts)
    pred_stats, n_pred = _aggregate_epochs(pred_starts)
    return rel_hours, {"actual": actual_stats, "predicted": pred_stats}, n_actual, n_pred
 
 
def _render_stage1_comparison(fig_dir: Path) -> None:
    """Render Stage 1 Statistics vs. ML benchmark table and comparison plots."""
    comp_path = OUTPUTS_DIR / "method_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        st.markdown(
            "**Why Statistics (Mahalanobis) beat ML:** Standard unsupervised ML models miss roughly half of real solar eruptions (ICMEs). "
            "Even after tuning Isolation Forest up to match the same alert rate, **Robust Mahalanobis** still detects more real events with higher precision and fewer false alarms."
        )
        st.dataframe(comp_df, use_container_width=True)
 
    p_ml_vs_m = fig_dir / "05_ml_vs_mahalanobis_comparison.png"
    if p_ml_vs_m.exists():
        st.image(str(p_ml_vs_m), caption="Stage 1 Comparison: Robust Mahalanobis vs Unsupervised ML Models", use_container_width=True)
 
    c1, c2 = st.columns(2)
    with c1:
        p_jacc = fig_dir / "06_method_jaccard_heatmap.png"
        if p_jacc.exists():
            st.image(str(p_jacc), caption="Agreement Between Detectors (Jaccard Overlap)", use_container_width=True)
        p_stat_s = fig_dir / "04_stat_threshold_sensitivity.png"
        if p_stat_s.exists():
            st.image(str(p_stat_s), caption="Statistical Threshold Sensitivity (Alert Rate vs ICME Recall)", use_container_width=True)
    with c2:
        p_if_s = fig_dir / "05_if_contamination_sensitivity.png"
        if p_if_s.exists():
            st.image(str(p_if_s), caption="Isolation Forest Contamination Sensitivity", use_container_width=True)
 
 
def _render_benchmarks_tab() -> None:
    """Render Our Proposed Architecture, Stage 1/2 comparison tables, and all summary figures."""
    st.subheader("Our Proposed Architecture: Robust Mahalanobis + Logistic Regression")
    st.caption(
        "Comparison across 22 years of hourly solar wind data (1996-2018) showing why Robust Mahalanobis "
        "outperforms unsupervised ML models and why Logistic Regression is used to identify ICMEs."
    )
 
    fig_dir = OUTPUTS_DIR / "figures"
    tab_s1, tab_s2, tab_s3 = st.tabs(
        [
            TAB_STAGE1,
            "Stage 2: Logistic Regression Training & Eval",
            "Stage 3 & 4: Event Types, Storms & Case Studies",
        ],
        key="stage_tabs",
        on_change="rerun",
    )
 
    with tab_s1:
        _render_stage1_comparison(fig_dir)
 
    with tab_s2:
        cv_path = OUTPUTS_DIR / "icme_cv_results.csv"
        test_path = OUTPUTS_DIR / "icme_test_results.csv"
        c1, c2 = st.columns(2)
        with c1:
            if cv_path.exists():
                st.markdown("**Cycle 23 TimeSeriesSplit CV (1996–2009)** — `logistic_regression` selected (highest CV PR-AUC `0.9142`)")
                st.dataframe(pd.read_csv(cv_path), use_container_width=True)
        with c2:
            if test_path.exists():
                st.markdown("**Held-Out Cycle 24 Test (2010–2018)** — `logistic_regression` achieves `0.8807` PR-AUC, `0.9342` ROC-AUC, `90.0%` recall")
                st.dataframe(pd.read_csv(test_path), use_container_width=True)
 
        p_lr = fig_dir / "05_lr_training_and_eval_curves.png"
        if p_lr.exists():
            st.image(str(p_lr), caption="Stage 2 Logistic Regression: Cycle-23 CV Learning Curve, Cycle-24 PR/ROC Curves & Top Weights", use_container_width=True)
 
    with tab_s3:
        c1, c2 = st.columns(2)
        with c1:
            p_cls = fig_dir / "07_physical_class_counts.png"
            if p_cls.exists():
                st.image(str(p_cls), caption="Physical Classes of the 1,178 Mahalanobis Anomalies", use_container_width=True)
            p_drv = fig_dir / "08_dst_drivers.png"
            if p_drv.exists():
                st.image(str(p_drv), caption="Solar Wind Drivers (Southward Bz & Vsw) vs Minimum Dst", use_container_width=True)
        with c2:
            p_box = fig_dir / "08_dst_by_class_boxplot.png"
            if p_box.exists():
                st.image(str(p_box), caption="Minimum Dst Distribution by Physical Class vs Non-Flagged Baseline (19.4x Storm Enrichment)", use_container_width=True)
 
        st.markdown("**Strongest Storm Case Studies (ICME, SIR/CIR, Unclassified)**")
        cc1, cc2, cc3 = st.columns(3)
        for col_box, fname, cap in [
            (cc1, "08_case_icme.png", "Strongest ICME (EV_0527, Dst -422 nT)"),
            (cc2, "08_case_sir_cir.png", "Strongest SIR/CIR (EV_0501, Dst -141 nT)"),
            (cc3, "08_case_unclassified.png", "Strongest Unclassified (EV_1026, Dst -107 nT)"),
        ]:
            fp = fig_dir / fname
            if fp.exists():
                col_box.image(str(fp), caption=cap, use_container_width=True)
 
 
def downsample_for_plot(df_slice: pd.DataFrame, max_points: int = 12000) -> tuple[pd.DataFrame, bool]:
    """Resample long slices for responsive Plotly rendering while preserving peak extremes."""
    if len(df_slice) <= max_points:
        return df_slice, False
    step_hours = max(2, int(np.ceil(len(df_slice) / max_points)))
    # Use mean for normal visualization over multi-year spans
    numeric_cols = df_slice.select_dtypes(include=[np.number]).columns
    down = df_slice[numeric_cols].resample(f"{step_hours}h").mean()
    return down, True
 
 
def main() -> None:
    st.set_page_config(
        page_title="Solar Wind Anomaly Explorer",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <link href="https://api.fontshare.com/v2/css?f[]=synonym@400,500,600,700&f[]=author@400,500,600,700&display=swap" rel="stylesheet">
        <style>
        html, body, .stApp, p, label, input, select, textarea, li, td, th,
        .stMarkdown, [data-testid="stWidgetLabel"], [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {
            font-family: 'Author', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            color: #ffffff;
        }
        span:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(.material-symbols-outlined):not(.material-icons) {
            font-family: 'Author', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        [data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined, .material-icons {
            font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons", sans-serif !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: #000000 !important;
            color: #ffffff !important;
        }
        section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
            background-color: #050505 !important;
            border-right: 1px solid rgba(34, 197, 94, 0.25);
        }
        h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, [data-testid="stHeading"] * {
            font-family: 'Synonym', sans-serif !important;
            color: #22c55e !important;
            letter-spacing: 0.01em;
        }
        .stCaption, [data-testid="stCaptionContainer"], .stMarkdown p small {
            color: #e4e4e7 !important;
            font-family: 'Author', sans-serif !important;
        }
        [data-testid="stMetricLabel"] {
            color: #d4d4d8 !important;
        }
        [data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-family: 'Author', sans-serif !important;
        }
        button[data-baseweb="tab"] {
            color: #d4d4d8 !important;
            font-family: 'Author', sans-serif !important;
            font-weight: 600;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #22c55e !important;
            border-bottom-color: #22c55e !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(LOADING_OVERLAY_CSS, unsafe_allow_html=True)
    st.title("Solar Wind Anomaly Detection")
    st.caption(
        "Interactive view of NASA solar wind data, unusual space-weather events, "
        "ICME classification, and Earth geomagnetic storm impact (Dst)."
    )
    st.success(
        "**Our Proposed Architecture:**\n"
        "- **Stage 1 — Detecting Unusual Events (Robust Mahalanobis):** Spots periods when solar wind speed, density, temperature, and magnetic field jump out of sync together, performing better than all unsupervised ML models we tested.\n"
        "- **Stage 2 — Identifying Solar Eruptions (Logistic Regression):** Classifies which flagged events are **ICMEs** (cold proton plasma relative to speed, strong magnetic field, and smooth field rotation).\n"
        "- **Stage 3 — Physics Criteria for Remaining Events:** Non-ICME events are labeled using physical solar wind rules:\n"
        "  - **SIR (Stream Interaction Region):** Fast solar wind compressing slower wind ahead—identified by a rising speed profile, density pile-up before the boundary, a proton temperature jump afterward, a total pressure peak, and enhanced magnetic field.\n"
        "  - **CIR (Corotating Interaction Region):** An **SIR** that repeats roughly once every full rotation of the Sun.\n"
        "  - **HSS (High-Speed Stream):** Sustained fast wind from coronal holes without an ICME signature.\n"
        "  - **Shock-driven / Mixed / Unclassified:** Simultaneous sharp leading-edge jumps across speed, field, density, and temperature (**Shock-driven**), overlapping drivers (**Mixed**), or partial/weak signatures (**Unclassified**)."
    )
 
    try:
        df, scores_df, master_cat = load_dashboard_data()
    except FileNotFoundError:
        st.error(
            "Processed dataset not found. Run `python run_pipeline.py` from the project root first "
            "to generate `data/processed/omni_hourly_clean.parquet`, `outputs/scores.parquet`, and `outputs/anomaly_catalogue.csv`."
        )
        return
 
    icme_df = load_catalogue("icme", allow_missing=True)
    daily_orbit = build_daily_orbit_summary(df, scores_df, master_cat)
 
    # Sidebar & Orbital State Sync
    st.sidebar.header("View & Detector Settings")
    min_date = df.index.min().date()
    max_date = df.index.max().date()
 
    if "orbit_date" not in st.session_state:
        init_dt = pd.Timestamp("2003-11-20").date()
        st.session_state["orbit_date"] = init_dt if min_date <= init_dt <= max_date else min_date
    if "last_trigger_date" not in st.session_state:
        st.session_state["last_trigger_date"] = None
    if "last_trigger_year" not in st.session_state:
        st.session_state["last_trigger_year"] = None
 
    tab_explorer, tab_benchmarks = st.tabs(
        [TAB_EXPLORER, TAB_BENCHMARKS], key="main_tabs", on_change="rerun"
    )
 
    with tab_benchmarks:
        _render_benchmarks_tab()
        scroll_id = st.session_state.pop("scroll_to_tabs", None)
        if scroll_id:
            # The number makes each script unique, so the browser runs it every time.
            st.html(
                f"<script>/* {scroll_id} */ setTimeout(() => document.querySelector('.st-key-main_tabs')"
                "?.scrollIntoView({behavior: 'smooth'}), 300);</script>",
                unsafe_allow_javascript=True,
            )
 
    with tab_explorer:
        # Render interactive Solar System Orbit Explorer at the top of Tab 1
        sel_ts = pd.Timestamp(st.session_state["orbit_date"])
        orbit_payload = _build_orbit_payload(daily_orbit, master_cat, sel_ts)
        orbit_res = render_solar_system_explorer(orbit_payload, key="helios_solar_system")
 
        picked_date = getattr(orbit_res, "picked_date", None)
        picked_year = getattr(orbit_res, "picked_year", None)
        if picked_date and picked_date != st.session_state["last_trigger_date"]:
            st.session_state["last_trigger_date"] = picked_date
            new_d = pd.Timestamp(picked_date).date()
            if min_date <= new_d <= max_date:
                st.session_state["orbit_date"] = new_d
                st.rerun()
        elif picked_year and picked_year != st.session_state["last_trigger_year"]:
            st.session_state["last_trigger_year"] = picked_year
            cur_d = st.session_state["orbit_date"]
            try:
                new_d = cur_d.replace(year=int(picked_year))
            except ValueError:
                new_d = pd.Timestamp(f"{int(picked_year)}-01-01").date()
            new_d = max(min_date, min(max_date, new_d))
            st.session_state["orbit_date"] = new_d
            st.rerun()
 
        nav_mode = st.sidebar.radio(
            "Time Window Mode",
            options=["Follow Earth Orbit", "Custom Date Range"],
            index=0,
        )
 
        if nav_mode == "Follow Earth Orbit":
            span_choice = st.sidebar.selectbox(
                "Time Window Around Earth Date",
                options=["±3 days", "±7 days", "±15 days", "±30 days", "Full Selected Year"],
                index=1,
            )
            manual_orbit_date = st.sidebar.date_input(
                "Earth Date (UTC)",
                value=st.session_state["orbit_date"],
                min_value=min_date,
                max_value=max_date,
            )
            if manual_orbit_date != st.session_state["orbit_date"]:
                st.session_state["orbit_date"] = manual_orbit_date
                st.rerun()
 
            focus_ts = pd.Timestamp(st.session_state["orbit_date"])
            if span_choice == "Full Selected Year":
                start_dt = max(pd.Timestamp(min_date), pd.Timestamp(year=focus_ts.year, month=1, day=1))
                end_dt = min(pd.Timestamp(max_date) + pd.Timedelta(hours=23), pd.Timestamp(year=focus_ts.year, month=12, day=31, hour=23))
            else:
                half_days = int(span_choice.replace("±", "").replace(" days", ""))
                start_dt = max(pd.Timestamp(min_date), focus_ts - pd.Timedelta(days=half_days))
                end_dt = min(pd.Timestamp(max_date) + pd.Timedelta(hours=23), focus_ts + pd.Timedelta(days=half_days, hours=23))
        else:
            default_start = pd.Timestamp("2003-10-01").date()
            if default_start < min_date or default_start > max_date:
                default_start = min_date
            default_end = min(pd.Timestamp("2003-11-30").date(), max_date)
            date_range = st.sidebar.date_input(
                "Date Range (UTC)",
                value=(default_start, default_end),
                min_value=min_date,
                max_value=max_date,
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_dt = pd.Timestamp(date_range[0])
                end_dt = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
            else:
                start_dt = pd.Timestamp(default_start)
                end_dt = pd.Timestamp(default_end) + pd.Timedelta(hours=23)
            focus_ts = pd.Timestamp(st.session_state["orbit_date"])
 
        if start_dt > end_dt:
            st.error("Start date must be on or before end date.")
            return
 
        view_mode = st.sidebar.radio(
            "Event Source",
            options=["Our Architecture", "Other Models"],
            index=0 if master_cat is not None else 1,
        )
 
        compare_stat_vs_ml = st.sidebar.checkbox(
            "Statistics vs ML Comparison",
            value=False,
            key="compare_stat_vs_ml",
            on_change=_on_compare_toggle,
        )
        show_tp_bz = st.sidebar.checkbox("Show Temperature (Tp) & Magnetic Bz", value=True)
 
        df_win = df.loc[start_dt:end_dt]
        primary_intervals = pd.DataFrame()
        comp_intervals = pd.DataFrame()
        primary_mask = pd.Series(False, index=df_win.index)
 
        if view_mode == "Our Architecture" and master_cat is not None:
            win_mask = (master_cat["end_time"] >= start_dt) & (master_cat["start_time"] <= end_dt)
            primary_intervals = master_cat.loc[win_mask].copy()
 
            if "physical_class" in primary_intervals.columns:
                all_classes = sorted(primary_intervals["physical_class"].dropna().unique().tolist())
                chosen_classes = st.sidebar.multiselect(
                    "Filter Event Types", options=all_classes, default=all_classes
                )
                primary_intervals = primary_intervals[primary_intervals["physical_class"].isin(chosen_classes)]
 
            primary_mask = intervals_to_mask(df_win.index, primary_intervals)
            if compare_stat_vs_ml:
                if "found_by_stats" in primary_intervals.columns:
                    comp_intervals = primary_intervals[primary_intervals["found_by_stats"].astype(bool)]
                elif scores_df is not None and "ml_if_score" in scores_df.columns:
                    train_mask = df.index <= pd.Timestamp("2009-12-31 23:59:59")
                    c_hi, c_lo = threshold_from_contamination(
                        scores_df["ml_if_score"], train_mask=train_mask, contamination=0.03, low_contamination=0.05
                    )
                    comp_intervals, _ = scores_to_intervals(
                        df_win,
                        scores_df.loc[start_dt:end_dt, "ml_if_score"],
                        high_thresh=c_hi,
                        low_thresh=c_lo,
                        max_gap_hours=2,
                        min_duration_hours=4,
                        method_name="ml_isolation_forest",
                    )
        else:
            if scores_df is None:
                st.warning("`outputs/scores.parquet` not found. Run `python run_pipeline.py` to compute hourly scores.")
                return
 
            avail_cols = [c for c in SCORE_LABELS if c in scores_df.columns]
            primary_col = st.sidebar.selectbox(
                "Primary Detector",
                options=avail_cols,
                format_func=lambda c: SCORE_LABELS.get(c, c),
                index=avail_cols.index("stat_mahalanobis") if "stat_mahalanobis" in avail_cols else 0,
            )
 
            train_mask = df.index <= pd.Timestamp("2009-12-31 23:59:59")
            if primary_col.startswith("stat_"):
                short_key = primary_col.replace("stat_", "").replace("_max", "")
                default_hi, default_lo = DEFAULT_THRESHOLDS.get(short_key, (3.0, 2.0))
                s_min = float(scores_df[primary_col].quantile(0.50))
                s_max = max(float(scores_df[primary_col].quantile(0.999)), s_min + 0.5)
                hi_default = float(np.clip(default_hi, s_min, s_max))
                hi_thresh = st.sidebar.slider("High Threshold", min_value=s_min, max_value=s_max, value=hi_default)
                if hi_thresh > s_min:
                    lo_default = float(np.clip(default_lo, s_min, hi_thresh))
                    lo_thresh = st.sidebar.slider("Low Threshold (Hysteresis)", min_value=s_min, max_value=hi_thresh, value=lo_default)
                else:
                    lo_thresh = hi_thresh
            else:
                contam = st.sidebar.slider("Training Contamination Quantile", min_value=0.01, max_value=0.15, value=0.03, step=0.005)
                hi_thresh, lo_thresh = threshold_from_contamination(
                    scores_df[primary_col], train_mask=train_mask, contamination=contam, low_contamination=min(0.20, contam * 1.6)
                )
 
            max_gap = st.sidebar.slider("Gap Bridging (hours)", min_value=0, max_value=6, value=2)
            min_dur = st.sidebar.slider("Minimum Duration (hours)", min_value=1, max_value=24, value=4)
 
            win_scores = scores_df.loc[start_dt:end_dt, primary_col]
            primary_intervals, primary_mask = scores_to_intervals(
                df_win,
                win_scores,
                high_thresh=hi_thresh,
                low_thresh=lo_thresh,
                max_gap_hours=max_gap,
                min_duration_hours=min_dur,
                method_name=primary_col,
            )
            primary_intervals = tag_dst_geoeffectiveness(primary_intervals, df)
 
            if compare_stat_vs_ml:
                comp_col = st.sidebar.selectbox(
                    "Comparison Detector",
                    options=avail_cols,
                    format_func=lambda c: SCORE_LABELS.get(c, c),
                    index=avail_cols.index("ml_if_score") if "ml_if_score" in avail_cols else 0,
                )
                if comp_col.startswith("stat_"):
                    c_key = comp_col.replace("stat_", "").replace("_max", "")
                    c_hi, c_lo = DEFAULT_THRESHOLDS.get(c_key, (3.0, 2.0))
                else:
                    c_hi, c_lo = threshold_from_contamination(
                        scores_df[comp_col], train_mask=train_mask, contamination=0.03, low_contamination=0.05
                    )
                comp_intervals, _ = scores_to_intervals(
                    df_win,
                    scores_df.loc[start_dt:end_dt, comp_col],
                    high_thresh=c_hi,
                    low_thresh=c_lo,
                    max_gap_hours=max_gap,
                    min_duration_hours=min_dur,
                    method_name=comp_col,
                )
 
        # Top KPI summary metrics
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Hours Shown", f"{len(df_win):,}")
        k2.metric("Events Found", f"{len(primary_intervals):,}")
        k3.metric("Time Flagged (%)", f"{100.0 * primary_mask.mean():.2f}%")
        if not primary_intervals.empty and "geoeffective" in primary_intervals.columns:
            geo_cnt = int(primary_intervals["geoeffective"].sum())
            k4.metric("Storms (Dst <= -50 nT)", f"{geo_cnt} / {len(primary_intervals)}")
        else:
            k4.metric("Strongest Storm (Min Dst)", f"{df_win['Dst_nT'].min():.0f} nT" if df_win["Dst_nT"].notna().any() else "N/A")
 
        # Build aligned multi-panel Plotly figure
        plot_df, was_downsampled = downsample_for_plot(df_win)
        if was_downsampled:
            st.info(f"Showing resampled view ({len(plot_df):,} points) for responsiveness; zoom into a shorter date range for full 1-hour resolution.")
 
        panels = [
            ("Vsw_kms", "Speed Vsw (km/s)", "#02bfe7"),
            ("Np_cm3", "Density Np (cm^-3)", "#4ade80"),
            ("B_nT", "Magnetic Field |B| (nT)", "#fbbf24"),
        ]
        if show_tp_bz:
            panels.extend(
                [
                    ("Bz_GSM_nT", "North-South Bz (nT)", "#c084fc"),
                    ("Tp_K", "Temperature Tp (K)", "#fb923c"),
                ]
            )
        panels.append(("Dst_nT", "Earth Storm Index Dst (nT)", "#f64137"))
 
        fig = make_subplots(
            rows=len(panels),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            subplot_titles=[p[1] for p in panels],
        )
 
        for r_idx, (col, title, color) in enumerate(panels, start=1):
            if col not in plot_df.columns:
                continue
            fig.add_trace(
                go.Scatter(
                    x=plot_df.index,
                    y=plot_df[col],
                    mode="lines",
                    name=title,
                    line=dict(color=color, width=1.6),
                    showlegend=True,
                ),
                row=r_idx,
                col=1,
            )
            if not was_downsampled and primary_mask.any() and col != "Dst_nT":
                anom_pts = df_win.loc[primary_mask]
                fig.add_trace(
                    go.Scatter(
                        x=anom_pts.index,
                        y=anom_pts[col],
                        mode="markers",
                        name="Anomalous Hours" if r_idx == 1 else None,
                        marker=dict(color="#f64137", size=4.5, opacity=0.85),
                        showlegend=(r_idx == 1),
                    ),
                    row=r_idx,
                    col=1,
                )
 
        # Storm thresholds on Dst panel & Earth Orbital Marker + clear legend entries
        dst_row = len(panels)
        fig.add_hline(y=-50, line_dash="dash", line_color="#fbbf24", row=dst_row, col=1)
        fig.add_hline(y=-100, line_dash="dash", line_color="#f64137", row=dst_row, col=1)
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines",
                name="Moderate Storm (-50 nT)",
                line=dict(color="#fbbf24", width=2, dash="dash"),
            ),
            row=dst_row, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines",
                name="Intense Storm (-100 nT)",
                line=dict(color="#f64137", width=2, dash="dash"),
            ),
            row=dst_row, col=1,
        )
 
        if start_dt <= focus_ts <= end_dt:
            fig.add_vline(
                x=focus_ts + pd.Timedelta(hours=12),
                line_dash="solid",
                line_width=2,
                line_color="#02bfe7",
                row="all",
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="lines",
                    name="Earth Selected Date",
                    line=dict(color="#02bfe7", width=2.2),
                ),
                row=1, col=1,
            )
 
        if not primary_intervals.empty:
            for _, iv in primary_intervals.head(150).iterrows():
                fig.add_vrect(
                    x0=pd.Timestamp(iv["start_time"]),
                    x1=pd.Timestamp(iv["end_time"]) + pd.Timedelta(hours=1),
                    fillcolor="rgba(255, 193, 7, 0.22)",
                    line_width=0,
                    row="all",
                    col=1,
                )
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers",
                    name="Detected Events (Shaded)",
                    marker=dict(symbol="square", size=11, color="rgba(255, 193, 7, 0.65)"),
                ),
                row=1, col=1,
            )
 
        if compare_stat_vs_ml and not comp_intervals.empty:
            for _, iv in comp_intervals.head(150).iterrows():
                fig.add_vrect(
                    x0=pd.Timestamp(iv["start_time"]),
                    x1=pd.Timestamp(iv["end_time"]) + pd.Timedelta(hours=1),
                    fillcolor="rgba(2, 191, 231, 0.14)",
                    line_width=1,
                    line_dash="dot",
                    line_color="rgba(2, 191, 231, 0.70)",
                    row="all",
                    col=1,
                )
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers",
                    name="ML Overlay (Isolation Forest)",
                    marker=dict(symbol="square-open", size=11, color="#02bfe7", line=dict(width=1.5)),
                ),
                row=1, col=1,
            )
 
        fig.update_layout(
            height=190 * len(panels),
            margin=dict(l=45, r=20, t=75, b=35),
            hovermode="x unified",
            paper_bgcolor="#000000",
            plot_bgcolor="#050505",
            font=dict(family="Author, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color="#ffffff", size=12),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.03,
                xanchor="left",
                x=0,
                bgcolor="#0a0a0a",
                bordercolor="rgba(34, 197, 94, 0.35)",
                borderwidth=1,
                font=dict(family="Author, sans-serif", color="#ffffff", size=11),
            ),
        )
        fig.update_xaxes(gridcolor="rgba(255, 255, 255, 0.12)", zerolinecolor="rgba(255, 255, 255, 0.2)")
        fig.update_yaxes(gridcolor="rgba(255, 255, 255, 0.12)", zerolinecolor="rgba(255, 255, 255, 0.2)")
        st.plotly_chart(fig, use_container_width=True)
 
        # Show Stage 1 Statistics vs ML comparison plots directly when checkbox is enabled
        if compare_stat_vs_ml:
            st.divider()
            st.subheader("Statistics vs. ML Comparison (Stage 1)")
            _render_stage1_comparison(OUTPUTS_DIR / "figures")
 
        # Superposed Epoch Analysis: Actual vs Predicted ICMEs in 1 unified graph
        st.subheader("Superposed Epoch Analysis: Actual vs. Predicted ICMEs")
        sea_col1, sea_col2 = st.columns([2, 1])
        with sea_col1:
            st.caption(
                "Median (lines) and interquartile range (25th–75th pct shading) aligned to event start (t = 0 h), "
                "comparing Richardson & Cane catalogued ICMEs against Mahalanobis + Logistic Regression predicted ICMEs."
            )
        with sea_col2:
            sea_scope = st.selectbox(
                "Epoch Comparison Split",
                options=["All (1996–2018)", "Held-out Cycle 24 (2010–2018)", "Train Cycle 23 (1996–2009)"],
                index=0,
                key="sea_scope_select",
            )
 
        rel_h, sea_data, n_actual_icme, n_pred_icme = compute_superposed_epoch_icme(
            df, icme_df, master_cat, cycle_scope=sea_scope
        )
        if n_actual_icme == 0 and n_pred_icme == 0:
            st.info("No Actual or Predicted ICME events available for Superposed Epoch Analysis.")
        else:
            sea_specs = [
                ("Vsw_kms", "Vsw (km/s)"),
                ("B_nT", "|B| (nT)"),
                ("Tp_Texp_ratio", "Tp / Texp"),
                ("Dst_nT", "Dst (nT)"),
            ]
            sea_fig = make_subplots(
                rows=len(sea_specs),
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                subplot_titles=[lbl for _, lbl in sea_specs],
            )
            for r_i, (col, _) in enumerate(sea_specs, start=1):
                act = sea_data["actual"].get(col)
                prd = sea_data["predicted"].get(col)
 
                if act is not None:
                    sea_fig.add_trace(
                        go.Scatter(
                            x=np.concatenate([rel_h, rel_h[::-1]]),
                            y=np.concatenate([act["q75"], act["q25"][::-1]]),
                            fill="toself",
                            fillcolor="rgba(148, 103, 189, 0.16)",
                            line=dict(color="rgba(0,0,0,0)"),
                            hoverinfo="skip",
                            showlegend=False,
                        ),
                        row=r_i,
                        col=1,
                    )
                    sea_fig.add_trace(
                        go.Scatter(
                            x=rel_h,
                            y=act["median"],
                            mode="lines",
                            name=f"Actual ICMEs (R&C, n={n_actual_icme})",
                            line=dict(color="#9467bd", width=2.4),
                            showlegend=(r_i == 1),
                        ),
                        row=r_i,
                        col=1,
                    )
 
                if prd is not None:
                    sea_fig.add_trace(
                        go.Scatter(
                            x=np.concatenate([rel_h, rel_h[::-1]]),
                            y=np.concatenate([prd["q75"], prd["q25"][::-1]]),
                            fill="toself",
                            fillcolor="rgba(255, 127, 14, 0.16)",
                            line=dict(color="rgba(0,0,0,0)"),
                            hoverinfo="skip",
                            showlegend=False,
                        ),
                        row=r_i,
                        col=1,
                    )
                    sea_fig.add_trace(
                        go.Scatter(
                            x=rel_h,
                            y=prd["median"],
                            mode="lines",
                            name=f"Predicted ICMEs (Mahal+LR, n={n_pred_icme})",
                            line=dict(color="#ff7f0e", width=2.4, dash="dash"),
                            showlegend=(r_i == 1),
                        ),
                        row=r_i,
                        col=1,
                    )
 
                if col == "Tp_Texp_ratio":
                    sea_fig.add_hline(y=0.5, line_dash="dot", line_color="#aeb0b5", row=r_i, col=1)
                    sea_fig.add_trace(
                        go.Scatter(
                            x=[None], y=[None], mode="lines",
                            name="Cold Plasma Threshold (Tp/Texp = 0.5)",
                            line=dict(color="#aeb0b5", width=1.8, dash="dot"),
                        ),
                        row=r_i, col=1,
                    )
                if col == "Dst_nT":
                    sea_fig.add_hline(y=-50, line_dash="dot", line_color="#f64137", row=r_i, col=1)
                    sea_fig.add_trace(
                        go.Scatter(
                            x=[None], y=[None], mode="lines",
                            name="Storm Threshold (Dst = -50 nT)",
                            line=dict(color="#f64137", width=1.8, dash="dot"),
                        ),
                        row=r_i, col=1,
                    )
 
            sea_fig.add_vline(x=0, line_dash="dash", line_color="#02bfe7", line_width=1.5, row="all", col=1)
            sea_fig.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="lines",
                    name="Event Start (t = 0 h)",
                    line=dict(color="#02bfe7", width=1.8, dash="dash"),
                ),
                row=1, col=1,
            )
            sea_fig.update_xaxes(title_text="Hours Relative to Event Start (t = 0 h)", row=len(sea_specs), col=1, gridcolor="rgba(255, 255, 255, 0.12)")
            sea_fig.update_yaxes(gridcolor="rgba(255, 255, 255, 0.12)")
            sea_fig.update_layout(
                height=650,
                margin=dict(l=45, r=20, t=60, b=40),
                hovermode="x unified",
                paper_bgcolor="#000000",
                plot_bgcolor="#050505",
                font=dict(family="Author, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color="#ffffff", size=12),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.03,
                    xanchor="left",
                    x=0,
                    bgcolor="#0a0a0a",
                    bordercolor="rgba(34, 197, 94, 0.35)",
                    borderwidth=1,
                    font=dict(family="Author, sans-serif", color="#ffffff", size=11),
                ),
            )
            st.plotly_chart(sea_fig, use_container_width=True)
 
        # Summary Table & CSV Download
        st.subheader("Detected Anomalous Intervals Summary")
        display_cols = [
            c
            for c in [
                "interval_id",
                "start_time",
                "end_time",
                "duration_hours",
                "physical_class",
                "icme_prob",
                "icme_model",
                "mean_score",
                "peak_score",
                "Vsw_max",
                "Np_max",
                "Tp_max",
                "B_max",
                "Bz_min",
                "dst_min",
                "dst_class",
                "geoeffective",
            ]
            if c in primary_intervals.columns
        ]
 
        if primary_intervals.empty:
            st.info("No anomalous intervals fall within the selected window and filter settings.")
        else:
            st.dataframe(primary_intervals[display_cols], use_container_width=True)
            csv_bytes = primary_intervals.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Intervals CSV",
                data=csv_bytes,
                file_name="solar_wind_anomalous_intervals.csv",
                mime="text/csv",
            )
 
 
if __name__ == "__main__":
    main()
