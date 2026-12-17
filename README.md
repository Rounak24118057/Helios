# Helios — Solar Wind Anomaly Detection & Space Weather Explorer

Automated detection, classification, and geomagnetic impact analysis of unusual solar wind conditions across 22 years of NASA OMNI hourly observations (`1996–2018`).

## Architecture

1. **Preprocessing & Feature Engineering (`src/data_io.py`, `src/features.py`):** Cleans `omni_hourly_1996_2018.csv` (`192,888` hours), interpolates short interior gaps (`<= 3` h), and computes `76` physical and rolling solar wind features (excluding `Dst_nT`).
2. **Stage 1 — Robust Mahalanobis Anomaly Detection (`src/detect_stats.py`, `src/intervals.py`):** Multivariate `MinCovDet` calibrated on Cycle 23 (`1996–2009`) over `[Vsw_kms, log10_Np, log10_Tp, B_nT, Bz_GSM_nT]`, detecting **`1,178` anomalous intervals** (`87.25%` ICME event recall, `0.5126` hourly F1, `0.4811` PR-AUC) and outperforming all five tested unsupervised ML detectors (`Isolation Forest`, `LOF`, `One-Class SVM`, `GMM`, `Autoencoder`).
3. **Stage 2 — Supervised ICME Classifier (`src/classify.py`):** `LogisticRegression` trained exclusively on Cycle 23 Mahalanobis intervals (`CV PR-AUC 0.9142`; Cycle 24 held-out `PR-AUC 0.8807`, `ROC-AUC 0.9342`, `90.0%` recall), identifying **`512` ICMEs**.
4. **Stage 3 & 4 — Physical Rules & Dst Geoeffectiveness (`src/classify.py`):** Applies Jian-style physical rules to the remaining `666` non-ICME events (`CIR`, `SIR`, `Mixed`, `HSS`, `Shock-driven`, `Unclassified`) and tags Kyoto `Dst_nT` storm responses (`38.79%` geoeffective vs. `2.00%` quiet baseline — **`19.4x` storm enrichment**).

## Running Locally

```bash
pip install -r requirements.txt
python run_pipeline.py
streamlit run app/streamlit_app.py
```

## Dashboard (`app/streamlit_app.py`)

- **3D Orbit & Time Explorer:** Interactive 3D Solar System explorer (`app/solar_system_component.py`) where dragging Earth along its orbit selects dates across `1996–2018`, synced with solar wind & `Dst` telemetry plots, Actual vs. Predicted ICME Superposed Epoch Analysis, and interval export.
- **Our Proposed Architecture & Benchmarks:** Side-by-side Stage 1 comparison (`method_comparison.csv`), Stage 2 Logistic Regression training/evaluation curves, and Stage 3/4 storm case studies.
