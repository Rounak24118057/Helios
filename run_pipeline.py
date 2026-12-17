"""End-to-end pipeline: Mahalanobis Stage 1 detection, Logistic Regression ICME classifier, and Dst tagging."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src.classify import (
    build_hourly_icme_labels,
    classify_physical_origins,
    label_intervals_with_icme,
    sample_non_flagged_dst_baseline,
    tag_dst_geoeffectiveness,
    train_icme_classifier,
)
from src.data_io import (
    PROCESSED_DATA_DIR,
    fetch_icme_catalogue,
    load_catalogue,
    load_raw_omni,
    preprocess_omni,
    save_processed_omni,
)
from src.detect_ml import ML_SCORE_COLS, compute_ml_scores, detect_ml
from src.detect_stats import METHOD_SCORE_COL, compute_stat_scores, detect_stats_with_scores
from src.evaluate import (
    compute_hourly_agreement,
    evaluate_against_catalogue,
    validate_rules_against_catalogues,
)
from src.features import build_feature_table
from src.plots import (
    generate_detector_comparison_figures,
    generate_eda_figures,
    generate_stage2_training_figures,
    generate_stage3_stage4_figures,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Solar Wind Anomaly Detection pipeline (Mahalanobis + LR).")
    parser.add_argument("--input", type=str, default=None, help="Path to raw OMNI CSV.")
    parser.add_argument(
        "--fetch-catalogues",
        action="store_true",
        help="Download the Richardson & Cane ICME catalogue before running.",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default="2009-12-31 23:59:59",
        help="End timestamp of training/development period (Cycle 23).",
    )
    parser.add_argument("--min-duration", type=int, default=4, help="Minimum interval duration (hours).")
    parser.add_argument("--max-gap", type=int, default=2, help="Max normal hours bridged inside intervals.")
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Skip running the comparative statistical/ML benchmark detectors.",
    )
    parser.add_argument(
        "--keep-outputs",
        action="store_true",
        help="Do not delete existing outputs/ folder before running.",
    )
    return parser.parse_args()


def _clear_outputs_dir(out_dir: Path) -> None:
    """Delete contents of outputs/ without crashing on externally locked files."""
    if not out_dir.exists():
        return
    for item in out_dir.iterdir():
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        except PermissionError as exc:
            print(f"Warning: could not delete locked file {item.name} ({exc}); will overwrite/write alongside.")


def main() -> None:
    args = parse_args()
    if not args.keep_outputs and OUTPUTS_DIR.exists():
        print("Deleting existing outputs/ folder...")
        _clear_outputs_dir(OUTPUTS_DIR)

    fig_dir = OUTPUTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading and preprocessing raw OMNI hourly observations...")
    raw_df = load_raw_omni(args.input)
    clean_df, clean_report, yearly_quality = preprocess_omni(raw_df, max_gap_hours=3)
    df = build_feature_table(clean_df)

    save_processed_omni(df)
    clean_report.to_csv(PROCESSED_DATA_DIR / "clean_report.csv", index=False)
    yearly_quality.to_csv(PROCESSED_DATA_DIR / "data_quality_summary.csv", index=False)

    if args.fetch_catalogues:
        print("Fetching Richardson & Cane ICME catalogue...")
        fetch_icme_catalogue()

    icme_df = load_catalogue("icme", allow_missing=True)
    sir_df = load_catalogue("sir", allow_missing=True)
    shock_df = load_catalogue("shock", allow_missing=True)

    train_mask = pd.Series(df.index <= pd.Timestamp(args.train_end), index=df.index)
    generate_eda_figures(fig_dir, df, yearly_quality, icme_df=icme_df)

    print("[2/6] Running Stage 1 production detector (Robust Mahalanobis)...")
    stat_scores = compute_stat_scores(df, train_mask=train_mask)
    events, mahal_mask, _ = detect_stats_with_scores(
        df,
        params={
            "method": "mahalanobis",
            "train_mask": train_mask,
            "min_duration_hours": args.min_duration,
            "max_gap_hours": args.max_gap,
        },
        precomputed_scores=stat_scores,
    )
    print(f"    Mahalanobis detected {len(events)} anomalous intervals ({100.0 * mahal_mask.mean():.3f}% hours flagged).")

    if not args.skip_benchmarks:
        print("[3/6] Benchmarking alternative statistical & unsupervised ML detectors vs Mahalanobis...")
        method_intervals: dict[str, pd.DataFrame] = {"stat_mahalanobis": events}
        method_masks: dict[str, pd.Series] = {"stat_mahalanobis": mahal_mask}
        method_scores: dict[str, pd.Series] = {"stat_mahalanobis": stat_scores[METHOD_SCORE_COL["mahalanobis"]]}

        for stat_m in ("global_z", "robust_z", "rolling_z", "tukey", "rate_of_change"):
            iv, mask, _ = detect_stats_with_scores(
                df,
                params={
                    "method": stat_m,
                    "train_mask": train_mask,
                    "min_duration_hours": args.min_duration,
                    "max_gap_hours": args.max_gap,
                },
                precomputed_scores=stat_scores,
            )
            key = f"stat_{stat_m}"
            method_intervals[key] = iv
            method_masks[key] = mask
            method_scores[key] = stat_scores[METHOD_SCORE_COL[stat_m]]

        ml_models = ("isolation_forest", "lof", "ocsvm", "gmm", "autoencoder")
        ml_scores = compute_ml_scores(df, train_mask=train_mask, models=ml_models, contamination=0.03)
        for ml_m in ml_models:
            s_col = ML_SCORE_COLS[ml_m]
            iv, mask, s_ser = detect_ml(
                df,
                scores=ml_scores[s_col],
                method=ml_m,
                train_mask=train_mask,
                contamination=0.03,
                low_contamination=0.05,
                max_gap_hours=args.max_gap,
                min_duration_hours=args.min_duration,
            )
            key = f"ml_{ml_m}"
            method_intervals[key] = iv
            method_masks[key] = mask
            method_scores[key] = s_ser

        # Also benchmark Isolation Forest at rate-matched contamination=0.09 (Notebook 05)
        iv_if09, mask_if09, s_if09 = detect_ml(
            df,
            scores=ml_scores["ml_if_score"],
            method="isolation_forest",
            train_mask=train_mask,
            contamination=0.09,
            low_contamination=0.144,
            max_gap_hours=args.max_gap,
            min_duration_hours=args.min_duration,
        )
        method_intervals["ml_isolation_forest_c09"] = iv_if09
        method_masks["ml_isolation_forest_c09"] = mask_if09
        method_scores["ml_isolation_forest_c09"] = s_if09

        all_scores = pd.concat([stat_scores, ml_scores], axis=1)
        all_scores.to_parquet(OUTPUTS_DIR / "scores.parquet", index=True)

        y_icme = (
            build_hourly_icme_labels(df.index, icme_df).to_numpy(dtype=int)
            if icme_df is not None and not icme_df.empty
            else None
        )
        comp_rows = []
        for name, iv_df in method_intervals.items():
            agree = compute_hourly_agreement(method_masks[name], mahal_mask)
            row: dict[str, object] = {
                "method": name,
                "n_intervals": len(iv_df),
                "flagged_hours": int(method_masks[name].sum()),
                "median_duration_h": float(iv_df["duration_hours"].median()) if not iv_df.empty else 0.0,
                "alert_rate_pct": agree["alert_rate_a_pct"],
                "jaccard_vs_mahalanobis": agree["jaccard"],
            }
            if icme_df is not None and not icme_df.empty:
                icme_sum, _ = evaluate_against_catalogue(
                    iv_df, icme_df, cat_start_col="icme_start", cat_end_col="icme_end", tolerance_hours=6, index=df.index
                )
                row["icme_recall"] = icme_sum["event_recall"]
                row["icme_precision_proxy"] = icme_sum["interval_match_rate"]
            if y_icme is not None:
                m_int = method_masks[name].to_numpy(dtype=int)
                s_ser = method_scores[name]
                valid_s = s_ser.notna().to_numpy(dtype=bool)
                row["hourly_icme_precision"] = round(float(precision_score(y_icme, m_int, zero_division=0)), 4)
                row["hourly_icme_recall"] = round(float(recall_score(y_icme, m_int, zero_division=0)), 4)
                row["hourly_icme_f1"] = round(float(f1_score(y_icme, m_int, zero_division=0)), 4)
                row["pr_auc"] = round(float(average_precision_score(y_icme[valid_s], s_ser.to_numpy(dtype=float)[valid_s])), 4)
                row["roc_auc"] = round(float(roc_auc_score(y_icme[valid_s], s_ser.to_numpy(dtype=float)[valid_s])), 4)
            comp_rows.append(row)

        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(OUTPUTS_DIR / "method_comparison.csv", index=False)

        jaccard_masks = {
            "stat_rolling_z": method_masks["stat_rolling_z"],
            "stat_mahalanobis": method_masks["stat_mahalanobis"],
            "ml_isolation_forest": method_masks["ml_isolation_forest"],
            "ml_lof": method_masks["ml_lof"],
            "ml_ocsvm": method_masks["ml_ocsvm"],
        }
        generate_detector_comparison_figures(
            fig_dir=fig_dir,
            df=df,
            stat_scores=stat_scores,
            ml_scores=ml_scores,
            train_mask=train_mask,
            comp_df=comp_df,
            masks_for_jaccard=jaccard_masks,
            icme_df=icme_df,
        )
    else:
        print("[3/6] Skipping comparative detector benchmarks (--skip-benchmarks set).")
        stat_scores.to_parquet(OUTPUTS_DIR / "scores.parquet", index=True)

    print("[4/6] Training Stage 2 Logistic Regression ICME classifier on Mahalanobis anomalies ONLY...")
    if icme_df is not None and not icme_df.empty:
        events = label_intervals_with_icme(events, icme_df)
        events, cv_df, test_df, _ = train_icme_classifier(
            events,
            train_end=args.train_end,
            model_names=("logistic_regression", "random_forest", "gradient_boosting"),
        )
        if not cv_df.empty:
            cv_df.to_csv(OUTPUTS_DIR / "icme_cv_results.csv", index=False)
        if not test_df.empty:
            test_df.to_csv(OUTPUTS_DIR / "icme_test_results.csv", index=False)
        generate_stage2_training_figures(fig_dir, events, train_end=args.train_end)
        print(f"    Selected Stage 2 model: {events['icme_model'].iloc[0]}")
    else:
        events["icme_prob"] = float("nan")
        events["icme_model"] = "none"

    events = events.sort_values("start_time").reset_index(drop=True)
    events["interval_id"] = [f"EV_{i + 1:04d}" for i in range(len(events))]

    print("[5/6] Running Stage 3 physical rules on non-ICME Mahalanobis events (Notebook 07 logic)...")
    if events["icme_prob"].notna().any():
        is_icme = events["icme_prob"] >= 0.5
        icme_part = events[is_icme].copy()
        icme_part["physical_class"] = "ICME"
        icme_part["rule_icme"] = True
        rest = classify_physical_origins(
            events[~is_icme],
            df,
            shock_df=None,
            margin_hours=18,
            sir_min_score=3,
        )
        master = pd.concat([icme_part, rest], ignore_index=True).sort_values("start_time").reset_index(drop=True)
        for col in ("rule_icme", "rule_sir", "rule_cir", "rule_hss", "rule_shock"):
            if col in master.columns:
                master[col] = master[col].eq(True)
    else:
        master = classify_physical_origins(events, df, shock_df=None, margin_hours=18, sir_min_score=3)

    rule_val = validate_rules_against_catalogues(master, icme_df=icme_df, sir_df=sir_df, shock_df=shock_df)
    if not rule_val.empty:
        rule_val.to_csv(OUTPUTS_DIR / "rule_validation.csv", index=False)

    print("[6/6] Running Stage 4 Dst geoeffectiveness tagging & generating Stage 3/4/Case-Study figures...")
    master = tag_dst_geoeffectiveness(master, df, post_window_hours=12)
    baseline_dst = sample_non_flagged_dst_baseline(df, master, n_samples=500)
    if not baseline_dst.empty:
        baseline_dst.to_csv(OUTPUTS_DIR / "dst_baseline.csv", index=False)

    master.to_parquet(OUTPUTS_DIR / "anomaly_catalogue.parquet", index=False)
    generate_stage3_stage4_figures(fig_dir, df, master, baseline_dst)

    cat_csv_path = OUTPUTS_DIR / "anomaly_catalogue.csv"
    try:
        master.to_csv(cat_csv_path, index=False)
        saved_cat = cat_csv_path
    except PermissionError:
        fallback_csv = OUTPUTS_DIR / "anomaly_catalogue_latest.csv"
        master.to_csv(fallback_csv, index=False)
        saved_cat = fallback_csv
        print(f"Warning: {cat_csv_path.name} is locked; wrote {fallback_csv.name} instead.")

    print(f"Done. Saved {len(master)} Mahalanobis-detected intervals to {saved_cat} and {OUTPUTS_DIR / 'anomaly_catalogue.parquet'}.")


if __name__ == "__main__":
    main()
