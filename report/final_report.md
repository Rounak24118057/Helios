# Detection of Unusual Variations in Solar Wind Conditions Using Statistical and Machine Learning Techniques

**100-Hour Research Project — Final Evaluation Report**

---

## 1. Introduction and Scientific Background

The Sun continuously emits a magnetized plasma stream—the solar wind—carrying the Interplanetary Magnetic Field (IMF) throughout the heliosphere. While quiet solar wind exhibits smooth baseline fluctuations, transient and corotating heliospheric structures drive large deviations in flow speed ($V_{sw}$), proton number density ($N_p$), proton temperature ($T_p$), total magnetic field strength ($|B|$), and the Geocentric Solar Magnetospheric (GSM) north-south component ($B_z$).

### Key Solar Wind Structures and Signatures

| Structure | Physical Mechanism | $V_{sw}$ | $N_p$ | $T_p$ | $\|B\|$ & $B_z$ |
|---|---|---|---|---|---|
| **ICME** | Magnetized coronal mass ejection propagating in solar wind | Elevated or declining; often with preceding turbulent sheath | Low inside flux rope; enhanced in sheath | **Depressed** ($T_p / T_{\text{exp}} < 0.5$) | Enhanced $\|B\|$, smooth field rotation, low plasma $\beta$ |
| **HSS** | Fast plasma escaping open coronal-hole field lines | Sustained high speed ($\ge 500\text{–}600$ km/s) | Low to moderate | **Elevated** (hot) | Moderate $\|B\|$ with Alfvénic fluctuations |
| **SIR / CIR** | Fast wind compressing slower wind ahead (~27-day recurrence for CIRs) | Gradual speed rise ($\Delta V \ge 100$ km/s) | Density pile-up ahead of stream interface | Temperature rise after interface | Total perpendicular pressure ($P_t$) peak and enhanced $\|B\|$ |
| **Interplanetary Shock** | Disturbance exceeding local magnetosonic wave speed | Abrupt step jump | Abrupt jump | Abrupt jump | Abrupt jump in $\|B\|$ |

When strongly southward IMF ($B_z < 0$) persists alongside elevated speed, dayside magnetic reconnection injects energy into Earth's magnetosphere, driving ring-current intensification measured by negative excursions of the **Dst index**.

---

## 2. Problem Statement and Objectives

Manual inspection of decades of continuous spacecraft telemetry is infeasible. This project implements an automated, reproducible computational framework to:

1. Clean and engineer physical features from historical NASA OMNI hourly observations (`1996–2018`).
2. Detect unusual solar wind hours using single-parameter and multivariate statistical techniques as well as unsupervised machine learning models.
3. Group flagged observations into physically meaningful continuous intervals via persistence filtering.
4. Classify detected intervals into likely physical origins (supervised ICME classification + rule-based SIR/CIR, HSS, and shock attribution).
5. Quantify geomagnetic effectiveness using Kyoto Dst (strictly held out from detection features) and provide an interactive Streamlit visualization dashboard.

---

## 3. Data Acquisition, Preprocessing, and Quality

- **Primary Dataset:** `omni_hourly_1996_2018.csv` (`1996-01-01 00:00` to `2018-01-01 23:00 UTC`, **192,888 hourly rows**). See [DATA_SOURCES.md](../DATA_SOURCES.md).
- **Reference ICME Catalogue:** Scraped Richardson & Cane near-Earth ICME table into `data/catalogues/icme_full.csv` (**643 events**, 1996–present; 502 events falling within the 1996–2018 OMNI span for overlap analysis). Note: Jian L1 SIR (`sir_jian.csv`) and CfA Shock (`shocks_cfa.csv`) external CSVs were not present locally, so Stage 3 SIR/CIR and shock rules operate purely on physical criteria and await external list cross-validation if added later.
- **Missingness Before Interpolation (`data/processed/clean_report.csv`):**
  - `B_nT` and `Bz_GSM_nT`: 277 missing hours (`0.144%`)
  - `Vsw_kms`: 471 missing hours (`0.244%`)
  - `Tp_K`: 4,576 missing hours (`2.372%`)
  - `Np_cm3`: 5,069 missing hours (`2.628%`)
  - `Dst_nT`: 0 missing hours (`0.0%`)
  - Highest plasma missingness occurred during Solar Cycle 23 maximum (`2000`: 8.73%, `2001`: 12.28%, `2002`: 12.40% for `Tp_K`/`Np_cm3`).
- **Gap Policy & Derived Features (`src/data_io.py`, `src/features.py`):** Interior gaps $\le 3$ hours were linearly interpolated; longer outages stayed `NaN`. Physical derived variables ($P_{\text{dyn}}, P_{\text{th}}, P_{\text{mag}}, P_t, \beta_p, T_{\text{exp}}, T_p/T_{\text{exp}}, E_y$, 1 h derivatives) and 3/6/12 h rolling context features yielded **76 detection features**, strictly excluding `Dst_nT`.

---

## 4. Exploratory Data Analysis Findings

Executed in `notebooks/03_eda.ipynb` (figures saved in `outputs/figures/`):

- **Distributions & Solar-Cycle Drift:** $N_p$, $T_p$, and $|B|$ exhibit heavy right tails, justifying $\log_{10}$ transforms and robust median/MAD scaling (`03_parameter_distributions.png`). Yearly medians shift noticeably between Solar Cycle 23 (`1996–2009`) and weaker Cycle 24 (`2010–2018`, `03_solar_cycle_drift.png`).
- **27-Day Solar Rotation Recurrence:** Speed autocorrelation shows a clear secondary peak near lag **27 days** (`03_vsw_autocorrelation_27d.png`), confirming recurring coronal-hole streams / CIRs.
- **Superposed-Epoch ICME Profile:** Averaging across catalogued ICME start times (`03_superposed_epoch_icme.png`) shows depressed $T_p / T_{\text{exp}}$ ($< 0.5$) and elevated $|B|$ inside ICME ejecta, confirming why `Tp_Texp_ratio` and $|B|$ are top discriminators.

---

## 5. Methodology

### 5.1 Statistical Anomaly Detection (`src/detect_stats.py`)
- **Single-Parameter:** Global z-score, global robust z-score (median/MAD), **27-day rolling robust z-score** (to adapt to solar-cycle drift), Tukey IQR exceedance, 1 h rate-of-change shock score, and sustained negative $B_z$.
- **Multivariate Baseline:** Robust Mahalanobis distance via `MinCovDet` on `[Vsw_kms, log10_Np, log10_Tp, B_nT, Bz_GSM_nT]`.

### 5.2 Machine Learning Detection (`src/detect_ml.py`)
- **Unsupervised Justification:** Event catalogues are partial and space-weather anomalies span heterogeneous physical regimes; therefore Stage 1 must detect departures from typical solar wind behaviour without requiring complete labels.
- **Models Evaluated:** Isolation Forest (primary), Local Outlier Factor (`novelty=True`), subsampled RBF One-Class SVM, Gaussian Mixture Model (negative log-likelihood), and MLP Autoencoder (MSE), trained strictly on Cycle 23 (`1996–2009`) with `RobustScaler` and quantile-based hysteresis thresholds (`contamination = 0.03`, `low_contamination = 0.05`).

### 5.3 Interval Building (`src/intervals.py`)
- Hourly scores are converted into intervals via **dual-threshold hysteresis**, **gap bridging** (`max_gap_hours = 2`), and **minimum duration filtering** (`min_duration_hours = 4`).

### 5.4 Supervised ICME Classifier & Physical Rules (`src/classify.py`)
- **Stage 2:** Time-ordered (`TimeSeriesSplit` CV on `1996–2009`; held-out test on `2010–2018`) classification comparing `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` on interval-level physical features.
- **Stage 3 (Weak Labels):** Hierarchical rules over each interval $\pm 18$ h: (1) supervised ICME probability $\ge 0.5$, (2) 5-point Jian-style SIR score $\ge 3$ with 27-day CIR recurrence check, (3) HSS ($V_{sw} \ge 500$ km/s for $\ge 12$ h outside ICME), (4) Shock-driven leading jumps, (5) Mixed, and (6) Unclassified.

---

## 6. Results

### 6.1 Stage 1 Detector Comparison (`outputs/method_comparison.csv`)

| Method | Intervals | Median Dur (h) | Alert Rate (%) | Jaccard vs IF | ICME Event Recall ($\pm 6$ h) |
|---|---:|---:|---:|---:|---:|
| `stat_rolling_z` | 1,277 | 12.0 | 11.356 | 0.2512 | 0.7351 |
| `stat_robust_z` | 993 | 11.0 | 9.072 | 0.3260 | 0.7311 |
| `stat_global_z` | 651 | 11.0 | 5.746 | 0.4460 | 0.5956 |
| `stat_mahalanobis` | 1,208 | 11.0 | 10.688 | 0.2852 | **0.8745** |
| `stat_tukey` | 1,688 | 11.0 | 17.184 | 0.1861 | 0.8884 |
| `stat_rate_of_change` | 3,436 | 8.0 | 18.424 | 0.1379 | 0.8924 |
| `ml_isolation_forest` | 447 | 11.0 | 3.263 | 1.0000 | 0.4761 |
| `ml_lof` | 561 | 7.0 | 2.896 | 0.2310 | 0.4522 |
| `ml_ocsvm` | 502 | 8.0 | 2.897 | 0.5773 | **0.5239** |
| `ml_gmm` | 468 | 9.0 | 2.974 | 0.5282 | 0.5060 |
| `ml_autoencoder` | 540 | 8.0 | 3.022 | 0.5245 | 0.5060 |

Stratifying `stat_rolling_z` recall by ICME speed (`notebooks/04_stat_detection.ipynb`) confirms higher detection on stronger transients: **Weak (<450 km/s):** `68.71%` (213/310), **Moderate (450–600 km/s):** `80.27%` (118/147), **Fast ($\ge 600$ km/s):** `84.44%` (38/45).

Merging `stat_rolling_z`, `stat_mahalanobis`, `ml_isolation_forest`, `ml_lof`, and `ml_ocsvm` yields **1,714 master intervals** (median duration **12.0 h**, mean **18.84 h**): **1,000** `stats_only`, **541** `both`, and **173** `ml_only`.

### 6.2 Stage 2 Supervised ICME Classifier (`outputs/icme_cv_results.csv`, `outputs/icme_test_results.csv`)

On the **1,714 merged master intervals** (895 Cycle 23 train / 635 Cycle 24 held-out test, excluding unlabelled boundary spans):

| Model | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_forest` *(selected)* | **0.8729** | **0.9405** | 0.8655 | **0.9548** | 0.7151 | 0.8750 | **0.7870** |
| `logistic_regression` | 0.8684 | 0.9342 | **0.8674** | 0.9535 | 0.6402 | **0.9013** | 0.7486 |
| `gradient_boosting` | 0.8537 | 0.9238 | 0.8618 | 0.9531 | **0.7182** | 0.8553 | 0.7808 |

On the cleaner subset of Isolation-Forest intervals (`notebooks/05_ml_detection_and_icme_classifier.ipynb`, 146 Cycle 24 test intervals), `RandomForestClassifier` achieves **Test PR-AUC `0.9480`**, **ROC-AUC `0.9701`**, and **F1 `0.8673`**, outperforming the hourly-then-averaged `HistGradientBoostingClassifier` (`PR-AUC 0.9448`, `F1 0.8065`).

### 6.3 Stage 3 Physical Origin & Stage 4 Dst Geoeffectiveness

| Physical Class | Intervals | Geoeffective Rate ($\text{Dst} \le -50$ nT) | Median $\text{Dst}_{\min}$ (nT) | Strongest $\text{Dst}_{\min}$ (nT) |
|---|---:|---:|---:|---:|
| `CIR` | 799 | 21.15% | -31.0 | -141.0 |
| `Mixed` | 401 | **57.86%** | **-59.0** | **-422.0** |
| `Unclassified` | 214 | 4.67% | -15.0 | -353.0 |
| `ICME` | 163 | 23.93% | -31.0 | -383.0 |
| `HSS` | 87 | 19.54% | -31.0 | -82.0 |
| `SIR` | 47 | 23.40% | -33.0 | -96.0 |
| `Shock-driven` | 3 | 0.00% | -21.0 | -45.0 |
| **All Flagged Intervals** | **1,714** | **27.89%** | **-32.0** | **-422.0** |
| **Quiet Baseline (`n=500`)** | **500** | **3.40%** | **-17.0** | — |

Flagged anomalous intervals exhibit an **8.2× higher geoeffective storm rate** (`27.89%`) than matched-duration non-flagged intervals (`3.40%`). Across all intervals, $\text{Dst}_{\min}$ correlates most strongly with $B_{z,\min}$ ($r = 0.7614$), $|B|_{\max}$ ($r = -0.6935$), duration ($r = -0.4946$), and $V_{sw,\max}$ ($r = -0.4646$).

### 6.4 Selected Case Studies

1. **Intense Mixed ICME + Shock Superstorm (`MASTER_0672`):** `2003-11-20 08:00` to `2003-11-21 09:00` (26 h), `icme_prob = 0.956`, $V_{sw,\max} = 703$ km/s, $|B|_{\max} = 55.8$ nT, $B_{z,\min} = -45.9$ nT, $\text{Dst}_{\min} = -422$ nT.
2. **Fast Halloween 2003 ICME (`MASTER_0666`):** `2003-10-30 17:00` to `2003-11-02 01:00` (57 h), `icme_prob = 0.960`, $V_{sw,\max} = 1,189$ km/s, $|B|_{\max} = 38.0$ nT, $B_{z,\min} = -28.2$ nT, $\text{Dst}_{\min} = -383$ nT.
3. **Clean Recurrent CIR (`MASTER_1420`):** `2014-01-13 02:00` to `2014-01-14 15:00` (38 h), `sir_score = 5/5`, $V_{sw,\max} = 878$ km/s, $|B|_{\max} = 11.6$ nT, mild geomagnetic response ($\text{Dst}_{\min} = -20$ nT due to weak $B_{z,\min} = -2.9$ nT).
4. **Unclassified Telemetry-Drop Extreme Storm (`MASTER_0665`):** `2003-10-29 06:00` to `2003-10-30 06:00` (25 h), $|B|_{\max} = 47.3$ nT, $B_{z,\min} = -24.6$ nT, $\text{Dst}_{\min} = -353$ nT, while $V_{sw}$ and $N_p$ were `NaN` during plasma instrument saturation—highlighting why magnetometer-only detection still captures the first Halloween superstorm even when supervised plasma classification fails.

---

## 7. Validation and Model Selection

- **Stage 1 Selection:** Among unsupervised detectors at ~3% alert rate, **One-Class SVM** (`52.39%` ICME recall) and **Isolation Forest** (`47.61%` recall, cleanly separating extreme multi-feature transients) provide high-precision anomaly candidates, while **Robust Mahalanobis** (`87.45%` recall at `10.69%` alert rate) and **27-day Rolling Robust Z-Score** (`73.51%` recall, cycle-adaptive) provide broader event coverage. Combining both in the master catalogue captures complementary statistical and ML detections.
- **Stage 2 Selection:** `RandomForestClassifier` achieved the highest Cycle 23 CV PR-AUC (`0.8729`) and Cycle 24 held-out F1 (`0.7870` on merged intervals; `0.8673` on Isolation Forest intervals), demonstrating strong generalization across solar-cycle shift.

---

## 8. Interactive Visualization Application

The Streamlit dashboard (`app/streamlit_app.py`) renders shared-axis Plotly panels for $V_{sw}, N_p, |B|, B_z, T_p$, and $\text{Dst}$, with automatic anomaly markers, shaded continuous interval bands, statistical vs. ML overlay comparisons, interactive threshold/duration/gap sliders, optional ICME catalogue shading, and CSV export.

---

## 9. Limitations

1. **Incomplete Catalogues:** Unmatched detections can be genuine uncatalogued structures rather than false positives; external Jian SIR and CfA shock CSVs were not present locally for quantitative Stage 3 rule precision/recall scoring.
2. **Hourly Averaging:** 1-hour OMNI averages smear sharp interplanetary shocks (`Shock-driven` standalone count = 3; most shocks appear inside `Mixed` ICME/SIR sheaths).
3. **Plasma Telemetry Dropouts During Extreme Storms:** As shown by `MASTER_0665` (`2003-10-29`), missing $V_{sw}/N_p$ prevents plasma-dependent rules and supervised classifiers from firing.
4. **Solar-Cycle Shift & Weak Labels:** Cycle 24 is substantially weaker than Cycle 23; Stage 3 CIR/SIR/HSS tags are interpretable heuristics rather than ground-truth labels.

---

## 10. Conclusions and Future Work

The end-to-end framework successfully automates anomaly detection across 22 years of OMNI observations (`1,714` intervals, `8.2×` geoeffective storm enrichment over background) and generalizes reliably across solar cycles for ICME identification (`ROC-AUC 0.9548`). Future extensions should incorporate 1-min/5-min high-resolution OMNI for shock sharpness, ingest the Jian SIR and CfA shock tables into `data/catalogues/`, and add a magnetometer-only fallback classifier for plasma-dropout storms.

---

## 11. References and Data Sources

1. King, J. H., & Papitashvili, N. E. (2005), *J. Geophys. Res.*, 110, A02104.
2. Richardson, I. G., & Cane, H. V. (2010), *Solar Physics*, 264, 189–237.
3. Jian, L., Russell, C. T., Luhmann, J. G., & Skoug, R. M. (2006), *Solar Physics*, 239, 337–392.
4. Grandin, M., Aikio, A. T., & Kozlovsky, A. (2019), *J. Geophys. Res. Space Physics*, 124, 3871–3892.
5. Zhang, J., et al. (2007), *J. Geophys. Res.*, 112, A10102.
6. Lopez, R. E. (1987), *J. Geophys. Res.*, 92, 11189–11194.
7. Data archives: NASA SPDF OMNIWeb, WDC for Geomagnetism (Kyoto), Richardson & Cane ICME table — detailed in [DATA_SOURCES.md](../DATA_SOURCES.md).
