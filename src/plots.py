"""Figure generation for EDA, detector benchmarks, training curves, physical classes, and case studies."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import TimeSeriesSplit

from src.classify import INTERVAL_FEATURE_COLS, _make_icme_pipeline
from src.detect_ml import contamination_sensitivity
from src.evaluate import compute_hourly_agreement, evaluate_against_catalogue
from src.intervals import scores_to_intervals


def generate_eda_figures(
    fig_dir: Path,
    df: pd.DataFrame,
    yearly_quality: pd.DataFrame,
    icme_df: pd.DataFrame | None = None,
) -> None:
    """Generate preprocessing and EDA figures (Notebooks 02 and 03)."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 02_yearly_missingness.png
    pct_cols = [c for c in yearly_quality.columns if c.endswith("_missing_pct")]
    if pct_cols:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        for col in pct_cols:
            ax.plot(yearly_quality["year"], yearly_quality[col], marker="o", label=col.replace("_missing_pct", ""))
        ax.set_title("Per-Year Missingness Before Short-Gap Interpolation")
        ax.set_xlabel("Year")
        ax.set_ylabel("Missing (%)")
        ax.grid(alpha=0.3)
        ax.legend(ncol=3)
        plt.tight_layout()
        fig.savefig(fig_dir / "02_yearly_missingness.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 03_parameter_distributions.png
    plot_specs = [
        ("Vsw_kms", "Solar Wind Speed Vsw (km/s)"),
        ("log10_Np", "log10 Proton Density Np (cm^-3)"),
        ("log10_Tp", "log10 Proton Temperature Tp (K)"),
        ("B_nT", "IMF Magnitude |B| (nT)"),
        ("Bz_GSM_nT", "IMF Bz GSM (nT)"),
        ("Dst_nT", "Geomagnetic Dst (nT)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (col, title) in zip(axes.ravel(), plot_specs):
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        ax.hist(vals, bins=60, density=True, alpha=0.8, color="steelblue", edgecolor="white", linewidth=0.3)
        ax.axvline(vals.median(), color="crimson", linestyle="--", linewidth=1.2, label=f"med={vals.median():.2f}")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_parameter_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 03_solar_cycle_drift.png
    yearly_med = df.groupby(df.index.year)[["Vsw_kms", "B_nT", "Np_cm3"]].median()
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(yearly_med.index, yearly_med["Vsw_kms"], marker="o")
    axes[0].set_ylabel("Median Vsw (km/s)")
    axes[0].set_title("Solar-Cycle Drift Across 1996-2018 (Yearly Medians)")
    axes[1].plot(yearly_med.index, yearly_med["B_nT"], marker="o", color="darkorange")
    axes[1].set_ylabel("Median |B| (nT)")
    axes[2].plot(yearly_med.index, yearly_med["Np_cm3"], marker="o", color="seagreen")
    axes[2].set_ylabel("Median Np (cm^-3)")
    axes[2].set_xlabel("Year")
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_solar_cycle_drift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 03_halloween_2003_timeseries.png
    sub = df.loc["2003-10-27":"2003-11-02"]
    if not sub.empty:
        fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True)
        for ax, (col, label, color) in zip(
            axes,
            [
                ("Vsw_kms", "Vsw (km/s)", "tab:blue"),
                ("Np_cm3", "Np (cm^-3)", "tab:green"),
                ("B_nT", "|B| (nT)", "tab:orange"),
                ("Bz_GSM_nT", "Bz GSM (nT)", "tab:purple"),
                ("Dst_nT", "Dst (nT)", "tab:red"),
            ],
        ):
            ax.plot(sub.index, sub[col], color=color, linewidth=1.2)
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].set_title("Halloween 2003 Extreme Solar Wind & Geomagnetic Storm")
        plt.tight_layout()
        fig.savefig(fig_dir / "03_halloween_2003_timeseries.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 03_vsw_autocorrelation_27d.png
    v_clean = df["Vsw_kms"].interpolate(limit=6).dropna()
    lags_days = np.arange(1, 36)
    acf_vals = [v_clean.autocorr(lag=int(d * 24)) for d in lags_days]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(lags_days, acf_vals, marker="o", markersize=4)
    ax.axvline(27, color="crimson", linestyle="--", label="27-day solar rotation")
    ax.set_title("Solar Wind Speed (Vsw) Autocorrelation by Lag (Days)")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_vsw_autocorrelation_27d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 03_superposed_epoch_icme.png
    if icme_df is not None and not icme_df.empty:
        valid_icme = icme_df.dropna(subset=["icme_start", "icme_end"])
        rel_hours = np.arange(-24, 49)
        epoch_v, epoch_b, epoch_tp_ratio = [], [], []
        for t0 in valid_icme["icme_start"]:
            t_grid = pd.Timestamp(t0).floor("h") + pd.to_timedelta(rel_hours, unit="h")
            sub_ep = df.reindex(t_grid)
            epoch_v.append(sub_ep["Vsw_kms"].to_numpy())
            epoch_b.append(sub_ep["B_nT"].to_numpy())
            epoch_tp_ratio.append(sub_ep["Tp_Texp_ratio"].to_numpy())

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, arr, ylabel in zip(
            axes,
            [epoch_v, epoch_b, epoch_tp_ratio],
            ["Vsw (km/s)", "|B| (nT)", "Tp / Texp"],
        ):
            mat = np.vstack(arr)
            ax.plot(rel_hours, np.nanmedian(mat, axis=0), label="Median")
            ax.fill_between(rel_hours, np.nanpercentile(mat, 25, axis=0), np.nanpercentile(mat, 75, axis=0), alpha=0.25, label="IQR")
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_title("Superposed Epoch Analysis Around ICME Start (t = 0)")
        axes[-1].set_xlabel("Hours Relative to ICME Start")
        plt.tight_layout()
        fig.savefig(fig_dir / "03_superposed_epoch_icme.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def generate_detector_comparison_figures(
    fig_dir: Path,
    df: pd.DataFrame,
    stat_scores: pd.DataFrame,
    ml_scores: pd.DataFrame,
    train_mask: pd.Series,
    comp_df: pd.DataFrame,
    masks_for_jaccard: dict[str, pd.Series],
    icme_df: pd.DataFrame | None = None,
) -> None:
    """Generate Stage 1 statistical sensitivity, ML contamination sensitivity, Jaccard, and Mahalanobis-vs-ML plots."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 04_stat_threshold_sensitivity.png
    if "stat_rolling_z_max" in stat_scores.columns:
        sens_rows = []
        for hi in (2.5, 3.0, 3.2, 3.5, 4.0, 4.5):
            lo = round(hi * 0.68, 2)
            iv, mask = scores_to_intervals(df, stat_scores["stat_rolling_z_max"], high_thresh=hi, low_thresh=lo, max_gap_hours=2, min_duration_hours=4)
            row = {"high_thresh": hi, "flagged_pct": round(100.0 * mask.mean(), 3)}
            if icme_df is not None and not icme_df.empty:
                ev_sum, _ = evaluate_against_catalogue(iv, icme_df, "icme_start", "icme_end", tolerance_hours=6, index=df.index)
                row["icme_recall"] = ev_sum["event_recall"]
            sens_rows.append(row)
        sens_df = pd.DataFrame(sens_rows)

        fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
        ax1.plot(sens_df["high_thresh"], sens_df["flagged_pct"], marker="o", color="tab:blue", label="Flagged Time (%)")
        ax1.set_xlabel("Rolling Robust Z-Score High Threshold")
        ax1.set_ylabel("Flagged Time (%)", color="tab:blue")
        if "icme_recall" in sens_df.columns:
            ax2 = ax1.twinx()
            ax2.plot(sens_df["high_thresh"], sens_df["icme_recall"], marker="s", color="tab:red", label="ICME Recall")
            ax2.set_ylabel("ICME Event Recall", color="tab:red")
        ax1.set_title("Statistical Threshold Sensitivity: Alert Rate vs ICME Recall")
        ax1.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(fig_dir / "04_stat_threshold_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 05_if_contamination_sensitivity.png
    if "ml_if_score" in ml_scores.columns:
        sens = contamination_sensitivity(
            df,
            ml_scores["ml_if_score"],
            train_mask=train_mask,
            contaminations=(0.01, 0.02, 0.03, 0.05, 0.08, 0.09, 0.10),
            method_name="ml_isolation_forest",
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(sens["contamination"] * 100, sens["n_intervals"], marker="o", color="#1f77b4", linewidth=2)
        ax.axvline(3.0, color="gray", linestyle="--", label="Baseline (3%)")
        ax.axvline(9.0, color="#2ca02c", linestyle=":", label="Rate-matched (9%)")
        ax.set_xlabel("Training Contamination Quantile (%)")
        ax.set_ylabel("Detected Intervals")
        ax.set_title("Isolation Forest Contamination Sensitivity")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(fig_dir / "05_if_contamination_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 05_ml_vs_mahalanobis_comparison.png
    target_order = [
        "stat_mahalanobis",
        "ml_isolation_forest_c09",
        "ml_ocsvm",
        "ml_gmm",
        "ml_autoencoder",
        "ml_isolation_forest",
        "ml_lof",
    ]
    sub_comp = comp_df[comp_df["method"].isin(target_order)].copy()
    sub_comp["order"] = sub_comp["method"].map({m: i for i, m in enumerate(target_order)})
    sub_comp = sub_comp.sort_values("order")
    if not sub_comp.empty:
        pretty = {
            "stat_mahalanobis": "Mahalanobis\n(Selected)",
            "ml_isolation_forest_c09": "IsoForest\n(c=0.09)",
            "ml_ocsvm": "One-Class SVM\n(c=0.03)",
            "ml_gmm": "GMM\n(c=0.03)",
            "ml_autoencoder": "Autoencoder\n(c=0.03)",
            "ml_isolation_forest": "IsoForest\n(c=0.03)",
            "ml_lof": "LOF\n(c=0.03)",
        }
        colors = ["#0b6e4f" if m == "stat_mahalanobis" else ("#2b7bba" if m == "ml_isolation_forest_c09" else "#7f8c8d") for m in sub_comp["method"]]
        x = np.arange(len(sub_comp))
        xlabels = [pretty.get(m, m) for m in sub_comp["method"]]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
        panels = [
            ("icme_recall", "ICME Event Recall (±6 h)", 1.05),
            ("hourly_icme_f1", "Hourly ICME F1-Score", 0.62),
            ("pr_auc", "Hourly ICME PR-AUC", 0.58),
        ]
        for ax, (col, title, ymax) in zip(axes, panels):
            if col not in sub_comp.columns:
                continue
            vals = sub_comp[col].fillna(0.0).to_numpy(dtype=float)
            bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="white")
            for b_rect, v in zip(bars, vals):
                ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + ymax * 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, rotation=22, ha="right", fontsize=8.5)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylim(0, max(ymax, float(vals.max()) * 1.16))
            ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Stage 1 Comparison: Robust Mahalanobis vs Unsupervised ML Models", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        fig.savefig(fig_dir / "05_ml_vs_mahalanobis_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 06_method_jaccard_heatmap.png
    names = list(masks_for_jaccard.keys())
    if names:
        jacc = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                jacc[i, j] = compute_hourly_agreement(masks_for_jaccard[a], masks_for_jaccard[b])["jaccard"]
        fig, ax = plt.subplots(figsize=(7.5, 6.0))
        im = ax.imshow(jacc, cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{jacc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
        fig.colorbar(im, ax=ax, label="Hourly Jaccard Overlap")
        ax.set_title("Pairwise Detector Agreement (Hourly Jaccard)")
        plt.tight_layout()
        fig.savefig(fig_dir / "06_method_jaccard_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def generate_stage2_training_figures(
    fig_dir: Path,
    events_df: pd.DataFrame,
    train_end: str = "2009-12-31 23:59:59",
) -> None:
    """Plot Stage 2 Logistic Regression CV learning curve, held-out PR/ROC curves, and top coefficients."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "is_icme_true" not in events_df.columns or events_df["is_icme_true"].isna().all():
        return

    labeled = events_df.dropna(subset=["is_icme_true"]).sort_values("start_time").reset_index(drop=True).copy()
    labeled["is_icme_true"] = labeled["is_icme_true"].astype(int)
    feat_cols = [c for c in INTERVAL_FEATURE_COLS if c in labeled.columns]

    cutoff = pd.Timestamp(train_end)
    tr_mask = pd.to_datetime(labeled["start_time"]) <= cutoff
    tr_df = labeled.loc[tr_mask]
    te_df = labeled.loc[~tr_mask]
    if len(tr_df) < 25 or len(te_df) < 10:
        return

    X_tr, y_tr = tr_df[feat_cols], tr_df["is_icme_true"].to_numpy()
    X_te, y_te = te_df[feat_cols], te_df["is_icme_true"].to_numpy()

    # 1. TimeSeriesSplit fold-by-fold learning curve for Logistic Regression
    tscv = TimeSeriesSplit(n_splits=5)
    fold_sizes, tr_pr, va_pr, va_roc = [], [], [], []
    for ti, vi in tscv.split(X_tr):
        pipe = _make_icme_pipeline("logistic_regression", random_state=42)
        pipe.fit(X_tr.iloc[ti], y_tr[ti])
        p_tr = pipe.predict_proba(X_tr.iloc[ti])[:, 1]
        p_va = pipe.predict_proba(X_tr.iloc[vi])[:, 1]
        fold_sizes.append(len(ti))
        tr_pr.append(float(average_precision_score(y_tr[ti], p_tr)))
        va_pr.append(float(average_precision_score(y_tr[vi], p_va)))
        va_roc.append(float(roc_auc_score(y_tr[vi], p_va)))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # Panel A: TimeSeriesSplit learning curve
    ax = axes[0, 0]
    ax.plot(fold_sizes, tr_pr, marker="o", linewidth=2, color="#1f77b4", label="Train PR-AUC")
    ax.plot(fold_sizes, va_pr, marker="s", linewidth=2, color="#d62728", label="Validation PR-AUC (Next Fold)")
    ax.plot(fold_sizes, va_roc, marker="^", linestyle="--", linewidth=1.8, color="#2ca02c", label="Validation ROC-AUC")
    ax.set_title("A. Logistic Regression Cycle-23 TimeSeriesSplit Training Curve", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Intervals (Cumulative Expanding Window)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.75, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Fit all 3 models on full Cycle 23 and evaluate on held-out Cycle 24
    model_specs = [
        ("logistic_regression", "Logistic Regression (Selected)", "#d62728"),
        ("random_forest", "Random Forest", "#1f77b4"),
        ("gradient_boosting", "HistGradientBoosting", "#2ca02c"),
    ]
    lr_full_pipe = None
    ax_pr = axes[0, 1]
    ax_roc = axes[1, 0]

    for m_name, label, clr in model_specs:
        pipe = _make_icme_pipeline(m_name, random_state=42)
        pipe.fit(X_tr, y_tr)
        if m_name == "logistic_regression":
            lr_full_pipe = pipe
        probs = pipe.predict_proba(X_te)[:, 1]
        prec, rec, _ = precision_recall_curve(y_te, probs)
        ap = average_precision_score(y_te, probs)
        fpr, tpr, _ = roc_curve(y_te, probs)
        ra = roc_auc_score(y_te, probs)
        lw = 2.4 if m_name == "logistic_regression" else 1.7
        ax_pr.plot(rec, prec, color=clr, linewidth=lw, label=f"{label} (AP={ap:.4f})")
        ax_roc.plot(fpr, tpr, color=clr, linewidth=lw, label=f"{label} (AUC={ra:.4f})")

    ax_pr.set_title("B. Held-Out Cycle 24 (2010–2018) Precision–Recall Curve", fontsize=11, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(fontsize=8.5, loc="lower left")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax_roc.set_title("C. Held-Out Cycle 24 (2010–2018) ROC Curve", fontsize=11, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(fontsize=8.5, loc="lower right")

    # Panel D: Top 12 Standardized Logistic Regression Coefficients
    ax_coef = axes[1, 1]
    if lr_full_pipe is not None:
        coefs = pd.Series(lr_full_pipe.named_steps["clf"].coef_[0], index=feat_cols)
        top12 = coefs.reindex(coefs.abs().sort_values(ascending=False).head(12).index).sort_values()
        bar_clrs = ["#1f77b4" if v < 0 else "#d62728" for v in top12.values]
        ax_coef.barh(top12.index, top12.values, color=bar_clrs, alpha=0.88)
        ax_coef.axvline(0.0, color="black", linewidth=1)
        ax_coef.set_title("D. Top 12 Standardized Logistic Regression Weights", fontsize=11, fontweight="bold")
        ax_coef.set_xlabel("Standardized Log-Odds Coefficient")
        ax_coef.grid(axis="x", alpha=0.3)

    fig.suptitle("Stage 2 ICME Classifier (Trained on Mahalanobis Intervals): Training & Evaluation Curves",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(fig_dir / "05_lr_training_and_eval_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_stage3_stage4_figures(
    fig_dir: Path,
    df: pd.DataFrame,
    master: pd.DataFrame,
    baseline_dst: pd.DataFrame,
) -> None:
    """Generate Stage 3 class counts, Stage 4 Dst boxplots & drivers, and case study figures (Notebooks 07 & 08)."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 07_physical_class_counts.png
    if not master.empty and "physical_class" in master.columns:
        counts = master["physical_class"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4.2))
        bars = ax.bar(counts.index, counts.values, color="teal", edgecolor="black", alpha=0.88)
        for b_rect, v in zip(bars, counts.values):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 8, str(int(v)), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title("Physical Classes of Mahalanobis Anomalies (n = 1,178)")
        ax.set_ylabel("Number of events")
        ax.set_ylim(0, float(counts.max()) * 1.15)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(fig_dir / "07_physical_class_counts.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 08_dst_by_class_boxplot.png
    classes = sorted(master["physical_class"].dropna().unique())
    box_data = [master.loc[master["physical_class"] == c, "dst_min"].dropna().to_numpy() for c in classes]
    labels = list(classes)
    if not baseline_dst.empty:
        box_data.append(baseline_dst["dst_min"].dropna().to_numpy())
        labels.append("Baseline (Not flagged)")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(box_data, showfliers=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20)
    ax.axhline(-50, color="orange", linestyle="--", label="Moderate storm (-50 nT)")
    ax.axhline(-100, color="red", linestyle="--", label="Intense storm (-100 nT)")
    ax.set_ylabel("Minimum Dst (nT)")
    ax.set_title("Minimum Dst Distribution by Solar Wind Structure Class vs Non-flagged Baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "08_dst_by_class_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 08_dst_drivers.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(master["Bz_min"], master["dst_min"], alpha=0.45, s=18, c="tab:purple")
    axes[0].set_xlabel("Interval Minimum Bz GSM (nT)")
    axes[0].set_ylabel("Minimum Dst (nT)")
    axes[0].set_title("Dst Min vs Southward Bz")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(master["Vsw_max"], master["dst_min"], alpha=0.45, s=18, c="tab:blue")
    axes[1].set_xlabel("Interval Maximum Vsw (km/s)")
    axes[1].set_ylabel("Minimum Dst (nT)")
    axes[1].set_title("Dst Min vs Peak Solar Wind Speed")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "08_dst_drivers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Case studies: strongest storm for ICME, SIR/CIR, Unclassified
    def _plot_case_study(row: pd.Series, title: str, filename: str) -> None:
        s = pd.Timestamp(row["start_time"]) - pd.Timedelta(hours=18)
        e = pd.Timestamp(row["end_time"]) + pd.Timedelta(hours=24)
        sub = df.loc[s:e]
        fig, axes = plt.subplots(5, 1, figsize=(12, 9.5), sharex=True)
        for ax, (col, lbl, clr) in zip(
            axes,
            [
                ("Vsw_kms", "Vsw (km/s)", "tab:blue"),
                ("Np_cm3", "Np (cm^-3)", "tab:green"),
                ("B_nT", "|B| (nT)", "tab:orange"),
                ("Bz_GSM_nT", "Bz (nT)", "tab:purple"),
                ("Dst_nT", "Dst (nT)", "tab:red"),
            ],
        ):
            ax.plot(sub.index, sub[col], color=clr)
            ax.axvspan(pd.Timestamp(row["start_time"]), pd.Timestamp(row["end_time"]), color="gold", alpha=0.25)
            ax.set_ylabel(lbl)
            ax.grid(alpha=0.3)
        axes[0].set_title(title)
        plt.tight_layout()
        fig.savefig(fig_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    cases = {"ICME": ["ICME"], "SIR/CIR": ["CIR", "SIR"], "Unclassified": ["Unclassified"]}
    for name, cls_list in cases.items():
        sub_cat = master[master["physical_class"].isin(cls_list)].dropna(subset=["dst_min"])
        if sub_cat.empty:
            continue
        r = sub_cat.sort_values("dst_min").iloc[0]
        _plot_case_study(
            r,
            f"{name} ({r['interval_id']}): strongest storm (min Dst = {r['dst_min']:.0f} nT)",
            f"08_case_{name.replace('/', '_').lower()}.png",
        )
