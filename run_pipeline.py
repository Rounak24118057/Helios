"""End-to-end pipeline for solar wind anomaly detection, classification, and Dst tagging."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.classify import (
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
from src.intervals import merge_method_intervals

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Solar Wind Anomaly Detection pipeline.")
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
    parser.add_argument("--contamination", type=float, default=0.03, help="ML contamination quantile.")
    parser.add_argument("--min-duration", type=int, default=4, help="Minimum interval duration (hours).")
    parser.add_argument("--max-gap", type=int, default=2, help="Max normal hours bridged inside intervals.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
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

    train_mask = df.index <= pd.Timestamp(args.train_end)

    print("[2/6] Running Stage 1A statistical anomaly detectors...")
    stat_scores = compute_stat_scores(df, train_mask=train_mask)
    method_intervals: dict[str, pd.DataFrame] = {}
    method_masks: dict[str, pd.Series] = {}
    method_score_map: dict[str, pd.Series] = {}

    for stat_m in ("rolling_z", "robust_z", "global_z", "mahalanobis", "tukey", "rate_of_change"):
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
        method_score_map[key] = stat_scores[METHOD_SCORE_COL[stat_m]]

    print("[3/6] Running Stage 1B unsupervised ML anomaly detectors...")
    ml_models = ("isolation_forest", "lof", "ocsvm", "gmm", "autoencoder")
    ml_scores = compute_ml_scores(
        df,
        train_mask=train_mask,
        models=ml_models,
        contamination=args.contamination,
    )
    for ml_m in ml_models:
        s_col = ML_SCORE_COLS[ml_m]
        iv, mask, s_ser = detect_ml(
            df,
            scores=ml_scores[s_col],
            method=ml_m,
            train_mask=train_mask,
            contamination=args.contamination,
            low_contamination=min(0.20, args.contamination * 1.6),
            max_gap_hours=args.max_gap,
            min_duration_hours=args.min_duration,
        )
        key = f"ml_{ml_m}"
        method_intervals[key] = iv
        method_masks[key] = mask
        method_score_map[key] = s_ser

    all_scores = pd.concat([stat_scores, ml_scores], axis=1)
    all_scores.to_parquet(OUTPUTS_DIR / "scores.parquet", index=True)

    print("[4/6] Merging intervals and comparing detection techniques...")
    selected_for_master = {
        "stat_rolling_z": method_intervals["stat_rolling_z"],
        "stat_mahalanobis": method_intervals["stat_mahalanobis"],
        "ml_isolation_forest": method_intervals["ml_isolation_forest"],
        "ml_lof": method_intervals["ml_lof"],
        "ml_ocsvm": method_intervals["ml_ocsvm"],
    }
    master = merge_method_intervals(
        df,
        method_intervals=selected_for_master,
        min_duration_hours=args.min_duration,
        max_gap_hours=1,
        method_scores={k: method_score_map[k] for k in selected_for_master},
    )

    comp_rows = []
    ref_mask = method_masks["ml_isolation_forest"]
    for name, iv_df in method_intervals.items():
        agree = compute_hourly_agreement(method_masks[name], ref_mask)
        row = {
            "method": name,
            "n_intervals": len(iv_df),
            "median_duration_h": float(iv_df["duration_hours"].median()) if not iv_df.empty else 0.0,
            "alert_rate_pct": agree["alert_rate_a_pct"],
            "jaccard_vs_if": agree["jaccard"],
        }
        if icme_df is not None and not icme_df.empty:
            icme_sum, _ = evaluate_against_catalogue(
                iv_df, icme_df, cat_start_col="icme_start", cat_end_col="icme_end", tolerance_hours=6, index=df.index
            )
            row["icme_recall"] = icme_sum["event_recall"]
        if sir_df is not None and not sir_df.empty:
            sir_sum, _ = evaluate_against_catalogue(
                iv_df, sir_df, cat_start_col="start_time", cat_end_col="end_time", tolerance_hours=12, index=df.index
            )
            row["sir_recall"] = sir_sum["event_recall"]
        if shock_df is not None and not shock_df.empty:
            shk_sum, _ = evaluate_against_catalogue(
                iv_df, shock_df, cat_start_col="shock_time", cat_end_col=None, tolerance_hours=3, index=df.index
            )
            row["shock_recall"] = shk_sum["event_recall"]
        comp_rows.append(row)

    pd.DataFrame(comp_rows).to_csv(OUTPUTS_DIR / "method_comparison.csv", index=False)

    print("[5/6] Running Stage 2 ICME classifier and Stage 3 physical rules...")
    if icme_df is not None and not icme_df.empty:
        master = label_intervals_with_icme(master, icme_df)
        master, cv_df, test_df, _ = train_icme_classifier(master, train_end=args.train_end)
        if not cv_df.empty:
            cv_df.to_csv(OUTPUTS_DIR / "icme_cv_results.csv", index=False)
        if not test_df.empty:
            test_df.to_csv(OUTPUTS_DIR / "icme_test_results.csv", index=False)
    else:
        master["icme_prob"] = float("nan")

    master = classify_physical_origins(master, df, shock_df=shock_df)
    rule_val = validate_rules_against_catalogues(master, icme_df=icme_df, sir_df=sir_df, shock_df=shock_df)
    if not rule_val.empty:
        rule_val.to_csv(OUTPUTS_DIR / "rule_validation.csv", index=False)

    print("[6/6] Running Stage 4 Dst geoeffectiveness tagging and saving master catalogue...")
    master = tag_dst_geoeffectiveness(master, df)
    baseline_dst = sample_non_flagged_dst_baseline(df, master, n_samples=500)
    if not baseline_dst.empty:
        baseline_dst.to_csv(OUTPUTS_DIR / "dst_baseline.csv", index=False)

    master.to_csv(OUTPUTS_DIR / "anomaly_catalogue.csv", index=False)
    master.to_parquet(OUTPUTS_DIR / "anomaly_catalogue.parquet", index=False)
    print(f"Done. Saved {len(master)} anomalous intervals to {OUTPUTS_DIR / 'anomaly_catalogue.csv'}.")


if __name__ == "__main__":
    main()
