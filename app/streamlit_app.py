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

from src.classify import tag_dst_geoeffectiveness
from src.data_io import PROCESSED_DATA_DIR, load_catalogue, load_processed_omni
from src.detect_ml import threshold_from_contamination
from src.detect_stats import DEFAULT_THRESHOLDS
from src.intervals import intervals_to_mask, scores_to_intervals

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SCORE_LABELS = {
    "stat_rolling_z_max": "Statistical: 27-day Rolling Robust Z",
    "stat_robust_z_max": "Statistical: Global Robust Z",
    "stat_global_z_max": "Statistical: Global Z-Score",
    "stat_mahalanobis": "Statistical: Robust Mahalanobis",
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
    df = load_processed_omni(PROCESSED_DATA_DIR / "omni_hourly_clean.parquet")
    scores_path = OUTPUTS_DIR / "scores.parquet"
    scores = pd.read_parquet(scores_path) if scores_path.exists() else None
    if scores is not None:
        scores.index = pd.to_datetime(scores.index).tz_localize(None)
    cat_path = OUTPUTS_DIR / "anomaly_catalogue.csv"
    catalogue = pd.read_csv(cat_path, parse_dates=["start_time", "end_time"]) if cat_path.exists() else None
    return df, scores, catalogue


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
    st.title("Solar Wind Anomaly Detection & Space Weather Explorer")
    st.caption(
        "Interactive visualization of NASA OMNI hourly solar wind parameters, statistical vs. ML "
        "anomaly intervals, physical driver classes, and Kyoto Dst geomagnetic activity."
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
    sir_df = load_catalogue("sir", allow_missing=True)
    shock_df = load_catalogue("shock", allow_missing=True)

    # Sidebar controls
    st.sidebar.header("View & Detector Settings")
    min_date = df.index.min().date()
    max_date = df.index.max().date()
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

    if start_dt > end_dt:
        st.error("Start date must be on or before end date.")
        return

    view_mode = st.sidebar.radio(
        "Interval Source",
        options=["Precomputed Master Catalogue", "Interactive Detector Tuning"],
        index=0 if master_cat is not None else 1,
    )

    compare_stat_vs_ml = st.sidebar.checkbox("Overlay Stat vs ML Comparison", value=True)
    show_tp_bz = st.sidebar.checkbox("Include Tp & Bz Panels", value=True)
    show_catalogues = st.sidebar.checkbox("Overlay Reference Catalogues (if loaded)", value=True)

    df_win = df.loc[start_dt:end_dt]
    primary_intervals = pd.DataFrame()
    comp_intervals = pd.DataFrame()
    primary_mask = pd.Series(False, index=df_win.index)

    if view_mode == "Precomputed Master Catalogue" and master_cat is not None:
        win_mask = (master_cat["end_time"] >= start_dt) & (master_cat["start_time"] <= end_dt)
        primary_intervals = master_cat.loc[win_mask].copy()

        if "physical_class" in primary_intervals.columns:
            all_classes = sorted(primary_intervals["physical_class"].dropna().unique().tolist())
            chosen_classes = st.sidebar.multiselect(
                "Filter Physical Classes", options=all_classes, default=all_classes
            )
            primary_intervals = primary_intervals[primary_intervals["physical_class"].isin(chosen_classes)]

        primary_mask = intervals_to_mask(df_win.index, primary_intervals)
        if compare_stat_vs_ml and "found_by_stats" in primary_intervals.columns:
            comp_intervals = primary_intervals[primary_intervals["found_by_stats"].astype(bool)]
    else:
        if scores_df is None:
            st.warning("`outputs/scores.parquet` not found. Run `python run_pipeline.py` to compute hourly scores.")
            return

        avail_cols = [c for c in SCORE_LABELS if c in scores_df.columns]
        primary_col = st.sidebar.selectbox(
            "Primary Detector",
            options=avail_cols,
            format_func=lambda c: SCORE_LABELS.get(c, c),
            index=avail_cols.index("ml_if_score") if "ml_if_score" in avail_cols else 0,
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
            contam = st.sidebar.slider("Training Contamination Quantile", min_value=0.005, max_value=0.10, value=0.03, step=0.005)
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
                index=avail_cols.index("stat_rolling_z_max") if "stat_rolling_z_max" in avail_cols else 0,
            )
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
    k1.metric("Hours in Window", f"{len(df_win):,}")
    k2.metric("Detected Intervals", f"{len(primary_intervals):,}")
    k3.metric("Flagged Time (%)", f"{100.0 * primary_mask.mean():.2f}%")
    if not primary_intervals.empty and "geoeffective" in primary_intervals.columns:
        geo_cnt = int(primary_intervals["geoeffective"].sum())
        k4.metric("Geoeffective (Dst <= -50 nT)", f"{geo_cnt} / {len(primary_intervals)}")
    else:
        k4.metric("Min Dst in Window", f"{df_win['Dst_nT'].min():.0f} nT" if df_win["Dst_nT"].notna().any() else "N/A")

    # Build aligned multi-panel Plotly figure
    plot_df, was_downsampled = downsample_for_plot(df_win)
    if was_downsampled:
        st.info(f"Showing resampled view ({len(plot_df):,} points) for responsiveness; zoom into a shorter date range for full 1-hour resolution.")

    panels = [
        ("Vsw_kms", "Vsw (km/s)", "#1f77b4"),
        ("Np_cm3", "Np (cm⁻³)", "#2ca02c"),
        ("B_nT", "|B| (nT)", "#ff7f0e"),
    ]
    if show_tp_bz:
        panels.extend(
            [
                ("Bz_GSM_nT", "Bz GSM (nT)", "#9467bd"),
                ("Tp_K", "Tp (K)", "#8c564b"),
            ]
        )
    panels.append(("Dst_nT", "Dst (nT)", "#d62728"))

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
                line=dict(color=color, width=1.4),
                showlegend=(r_idx == 1),
            ),
            row=r_idx,
            col=1,
        )
        # Highlight anomalous points at full resolution when not heavily downsampled
        if not was_downsampled and primary_mask.any() and col != "Dst_nT":
            anom_pts = df_win.loc[primary_mask]
            fig.add_trace(
                go.Scatter(
                    x=anom_pts.index,
                    y=anom_pts[col],
                    mode="markers",
                    name="Anomalous Hours" if r_idx == 1 else None,
                    marker=dict(color="crimson", size=4, opacity=0.75),
                    showlegend=(r_idx == 1),
                ),
                row=r_idx,
                col=1,
            )

    # Storm thresholds on Dst panel
    dst_row = len(panels)
    fig.add_hline(y=-50, line_dash="dash", line_color="orange", row=dst_row, col=1)
    fig.add_hline(y=-100, line_dash="dash", line_color="red", row=dst_row, col=1)

    # Shaded continuous intervals (capped to keep Plotly snappy on 22-year full view)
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

    if compare_stat_vs_ml and not comp_intervals.empty:
        for _, iv in comp_intervals.head(150).iterrows():
            fig.add_vrect(
                x0=pd.Timestamp(iv["start_time"]),
                x1=pd.Timestamp(iv["end_time"]) + pd.Timedelta(hours=1),
                fillcolor="rgba(31, 119, 180, 0.12)",
                line_width=1,
                line_dash="dot",
                line_color="rgba(31, 119, 180, 0.55)",
                row="all",
                col=1,
            )

    # Optional external catalogue overlays
    if show_catalogues and icme_df is not None and not icme_df.empty:
        icme_sub = icme_df[(icme_df["icme_end"] >= start_dt) & (icme_df["icme_start"] <= end_dt)]
        for _, ev in icme_sub.head(60).iterrows():
            fig.add_vrect(
                x0=pd.Timestamp(ev["icme_start"]),
                x1=pd.Timestamp(ev["icme_end"]),
                fillcolor="rgba(148, 103, 189, 0.10)",
                line_width=1,
                line_color="purple",
                row="all",
                col=1,
            )

    if show_catalogues and shock_df is not None and not shock_df.empty and "shock_time" in shock_df.columns:
        shk_sub = shock_df[(shock_df["shock_time"] >= start_dt) & (shock_df["shock_time"] <= end_dt)]
        for ts in shk_sub["shock_time"].head(60):
            fig.add_vline(x=pd.Timestamp(ts), line_dash="dot", line_color="black", opacity=0.5, row="all", col=1)

    if show_catalogues and sir_df is not None and not sir_df.empty and {"start_time", "end_time"}.issubset(sir_df.columns):
        sir_sub = sir_df[(sir_df["end_time"] >= start_dt) & (sir_df["start_time"] <= end_dt)]
        for _, ev in sir_sub.head(60).iterrows():
            fig.add_vrect(
                x0=pd.Timestamp(ev["start_time"]),
                x1=pd.Timestamp(ev["end_time"]),
                fillcolor="rgba(44, 160, 44, 0.10)",
                line_width=1,
                line_color="green",
                row="all",
                col=1,
            )

    fig.update_layout(
        height=180 * len(panels),
        margin=dict(l=40, r=20, t=40, b=30),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary Table & CSV Download
    st.subheader("Detected Anomalous Intervals Summary")
    display_cols = [
        c
        for c in [
            "interval_id",
            "start_time",
            "end_time",
            "duration_hours",
            "found_by",
            "physical_class",
            "icme_prob",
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
