# Detection of Unusual Variations in Solar Wind Conditions Using Statistical and Machine Learning Techniques

**Research Project — Final Technical Report & Architecture Summary**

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
2. Benchmark single-parameter statistical detectors, multivariate **Robust Mahalanobis distance**, and five unsupervised ML anomaly detectors (`Isolation Forest`, `LOF`, `One-Class SVM`, `GMM`, `Autoencoder`), selecting the strongest Stage 1 detector (**Robust Mahalanobis**).
3. Group flagged observations into physically meaningful continuous intervals via persistence filtering.
4. Train a supervised **Logistic Regression** ICME classifier exclusively on Mahalanobis-detected intervals, and apply Jian-style physical rules to classify remaining non-ICME intervals (`CIR`, `SIR`, `HSS`, `Mixed`, `Shock-driven`, `Unclassified`).
5. Quantify geomagnetic effectiveness using Kyoto Dst (strictly held out from all detection features) and expose the results through an interactive Streamlit dashboard (`app/streamlit_app.py`).

---

## 3. Data Acquisition, Preprocessing, and Exploratory Findings

- **Primary Dataset:** `omni_hourly_1996_2018.csv` (`1996-01-01 00:00` to `2018-01-01 23:00 UTC`, **192,888 hourly rows**). See [DATA_SOURCES.md](../DATA_SOURCES.md).
- **Reference ICME Catalogue:** Scraped Richardson & Cane near-Earth ICME table into `data/catalogues/icme_full.csv` (**643 events**, 1996–present; **502 events** falling within `1996–2018`). External Jian L1 SIR (`sir_jian.csv`) and CfA Shock (`shocks_cfa.csv`) CSVs were not present locally, so Stage 3 SIR/CIR and shock rules operate on physical criteria.
- **Missingness Before Interpolation (`data/processed/clean_report.csv`, `outputs/figures/02_yearly_missingness.png`):**
  - `B_nT` and `Bz_GSM_nT`: 277 missing hours (`0.144%`)
  - `Vsw_kms`: 471 missing hours (`0.244%`)
  - `Tp_K`: 4,576 missing hours (`2.372%`)
  - `Np_cm3`: 5,069 missing hours (`2.628%`)
  - `Dst_nT`: 0 missing hours (`0.0%`)
  - Peak plasma missingness occurred during Solar Cycle 23 maximum (`2000`: 8.73%, `2001`: 12.28%, `2002`: 12.40% for `Tp_K`/`Np_cm3`).
- **Gap Policy & Derived Features (`src/data_io.py`, `src/features.py`):** Interior gaps $\le 3$ hours were linearly interpolated; longer outages stayed `NaN`. Physical derived variables ($P_{\text{dyn}}, P_{\text{th}}, P_{\text{mag}}, P_t, \beta_p, T_{\text{exp}}, T_p/T_{\text{exp}}, E_y$, 1 h derivatives) and 3/6/12 h rolling context features yielded **76 detection features**, strictly excluding `Dst_nT`.
- **EDA Key Findings:**
  - Heavy right tails in $N_p$, $T_p$, and $|B|$ motivate $\log_{10}$ transforms and robust scaling (`03_parameter_distributions.png`), while yearly medians show clear secular drift between Solar Cycle 23 (`1996–2009`) and weaker Cycle 24 (`2010–2018`, `03_solar_cycle_drift.png`).
  - Speed autocorrelation exhibits a clear secondary peak at **lag 27 days** (`03_vsw_autocorrelation_27d.png`), confirming recurring coronal-hole streams / CIRs.
  - Superposed-epoch alignment around 643 ICME start times (`03_superposed_epoch_icme.png`) confirms depressed $T_p/T_{\text{exp}} < 0.5$ and elevated $|B|$ inside ICME ejecta, alongside extreme multi-parameter signatures in the Halloween 2003 storm (`03_halloween_2003_timeseries.png`).

---

## 4. Final Production Architecture (`Mahalanobis + Logistic Regression`)

### 4.1 Stage 1: Robust Mahalanobis Anomaly Detection (`src/detect_stats.py`, `src/intervals.py`)
- Fit `MinCovDet` (Minimum Covariance Determinant) strictly on Cycle 23 (`1996–2009`) over the 5 standardized core parameters `[Vsw_kms, log10_Np, log10_Tp, B_nT, Bz_GSM_nT]`.
- Convert hourly Mahalanobis distance scores into continuous intervals via **dual-threshold hysteresis** (`high_thresh = 5.0`, `low_thresh = 3.5`), **gap bridging** (`max_gap_hours = 2`), and **minimum duration filtering** (`min_duration_hours = 4`).
- Yields **1,178 anomalous intervals** (`EV_0001`–`EV_1178`, `10.385%` of hours, median duration `11.0` h, mean `17.0` h).

### 4.2 Stage 2: Supervised ICME Classification (`src/classify.py`)
- **Trained exclusively on the 1,178 Mahalanobis-detected intervals** (753 Cycle 23 intervals `1996–2009` for training / 5-fold `TimeSeriesSplit` CV; 425 Cycle 24 intervals `2010–2018` held out for testing).
- Intervals are labeled `is_icme_true = 1` when overlapping a Richardson & Cane ICME by $\ge 50\%$ of the ICME's duration or $\ge 30\%$ of the interval's duration.
- Compares `LogisticRegression` (`StandardScaler`, `class_weight="balanced"`), `RandomForestClassifier`, and `HistGradientBoostingClassifier` across 31 interval-level physical features (`Dst_nT` excluded). **`LogisticRegression`** is selected automatically by highest Cycle 23 CV PR-AUC (`0.9142`).

### 4.3 Stage 3 & Stage 4: Physical Rules and Dst Tagging (`src/classify.py`)
- **Stage 3 (Notebook 07 logic):** Intervals with `icme_prob >= 0.5` (**512 intervals**) are classified directly as **`ICME`**. Only the **remaining 666 non-ICME Mahalanobis intervals** are passed to `classify_physical_origins` (margin $\pm 18$ h, 5-point Jian-style SIR score $\ge 3$ with 27-day CIR recurrence check, HSS $V_{sw} \ge 500$ km/s for $\ge 12$ h, Shock-driven leading jumps, Mixed, and Unclassified).
- **Stage 4:** Each interval is tagged with minimum Kyoto Dst across `[start_time, end_time + 12 h]` and compared against 500 matched-duration non-flagged baseline intervals.

---

## 5. Comparison Analysis: Why Robust Mahalanobis Outperformed Unsupervised ML & Other Baselines

We evaluated 6 statistical detectors and 5 unsupervised ML models (`Isolation Forest`, `Local Outlier Factor`, `One-Class SVM`, `Gaussian Mixture Model`, and `MLP Autoencoder`), all trained on Cycle 23 (`1996–2009`) and post-processed with identical persistence filtering (`max_gap_hours = 2`, `min_duration_hours = 4`).

### 5.1 Quantitative Benchmark (`outputs/method_comparison.csv`)

| Method | Intervals | Flagged (%) | Jaccard vs Mahal | ICME Event Recall ($\pm 6$ h) | ICME Prec Proxy | Hourly Precision | Hourly Recall | Hourly F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stat_mahalanobis` *(Selected)*** | **1,178** | **10.385%** | **1.0000** | **0.8725** | 0.3973 | 0.4361 | **0.6217** | **0.5126** | **0.4811** | **0.8771** |
| `stat_global_z` | 651 | 5.746% | 0.4022 | 0.5956 | 0.4547 | 0.3868 | 0.3051 | 0.3411 | 0.2947 | 0.7781 |
| `stat_robust_z` | 993 | 9.072% | 0.5911 | 0.7311 | 0.3807 | 0.3333 | 0.4151 | 0.3698 | 0.3036 | 0.7840 |
| `stat_rolling_z` | 1,277 | 11.356% | 0.4170 | 0.7351 | 0.2976 | 0.2568 | 0.4003 | 0.3128 | 0.2393 | 0.7608 |
| `stat_tukey` | 1,688 | 17.184% | 0.4993 | 0.8884 | 0.2820 | 0.2400 | 0.5662 | 0.3371 | 0.3116 | 0.7857 |
| `stat_rate_of_change` | 3,436 | 18.424% | 0.2476 | 0.8924 | 0.2052 | 0.1420 | 0.3592 | 0.2036 | 0.1099 | 0.5971 |
| `ml_isolation_forest` (`c=0.03`) | 446 | 3.355% | 0.3003 | 0.4781 | 0.4865 | 0.4490 | 0.2068 | 0.2832 | 0.3085 | 0.8317 |
| `ml_lof` (`c=0.03`) | 568 | 2.937% | 0.1483 | 0.4602 | 0.5035 | 0.3695 | 0.1490 | 0.2123 | 0.2144 | 0.7535 |
| `ml_ocsvm` (`c=0.03`) | 503 | 2.936% | 0.2447 | 0.5259 | **0.5427** | **0.4549** | 0.1833 | 0.2613 | 0.1940 | 0.6146 |
| `ml_gmm` (`c=0.03`) | 483 | 3.052% | 0.2312 | 0.5120 | 0.5321 | 0.4276 | 0.1791 | 0.2525 | 0.2703 | 0.8116 |
| `ml_autoencoder` (`c=0.03`) | 554 | 3.126% | 0.2405 | 0.5100 | 0.4910 | 0.4099 | 0.1759 | 0.2461 | 0.2568 | 0.8064 |
| `ml_isolation_forest` (`c=0.09`, rate-matched) | 1,093 | 10.372% | 0.5673 | 0.7550 | 0.3303 | 0.3222 | 0.4588 | 0.3785 | 0.3085 | 0.8317 |

### 5.2 Key Comparison Findings (`05_ml_vs_mahalanobis_comparison.png`, `05_if_contamination_sensitivity.png`, `06_method_jaccard_heatmap.png`)

1. **Higher Recall & Precision at Equal Alert Budget:** At `contamination = 0.03`, all five ML models miss nearly half of catalogued ICMEs (`46.0%–52.6%` recall). Even when increasing Isolation Forest's contamination to **`0.09`** so it flags the exact same fraction of hours as Mahalanobis (`10.372%` vs `10.385%`), **Mahalanobis beats Isolation Forest across every metric**:
   - **ICME Event Recall:** **`87.25%`** vs `75.50%` (**+11.75 pp**)
   - **Hourly ICME Precision:** **`43.61%`** vs `32.22%` (**+11.39 pp**)
   - **Hourly ICME F1:** **`0.5126`** vs `0.3785` (**+13.41 pp**)
   - **Hourly PR-AUC / ROC-AUC:** **`0.4811` / `0.8771`** vs `0.3085` / `0.8317`
2. **Why High-Dimensional ML Models Underperformed Mahalanobis:**
   - **76-feature dilution vs. 5 core physical invariants:** The ML models operate over 76 features (including 60 rolling 3/6/12 h context columns and noisy 1 h derivatives), whereas `MinCovDet` Mahalanobis directly models the joint covariance of `[Vsw_kms, log10_Np, log10_Tp, B_nT, Bz_GSM_nT]`. Because ICMEs and CIRs violate normal plasma correlations (e.g., abnormally low $T_p$ for a given $V_{sw}$, or compressed $N_p$ with rotated $B_z$), covariance-aware Mahalanobis isolates physically coupled anomalies cleanly.
   - **Subsampling & local-density fragility:** `One-Class SVM` (`15k` subsampled rows, `PR-AUC 0.1940`) and `LOF` (`50k` rows, `PR-AUC 0.2144`, Jaccard `0.1483` vs Mahalanobis) lose boundary resolution across 122k+ Cycle 23 hours, while `Autoencoder` (`MLPRegressor`, `max_iter=60`) and `GMM` (`n_components=5`) remain bounded below Mahalanobis (`PR-AUC 0.2568–0.2703`).
   - **Single-parameter statistical detectors** either miss coupled cold-plasma ejecta (`rolling_z`: `73.51%` recall, `0.3128` F1) or over-flag noisy transient spikes (`tukey`: `17.18%` hours; `rate_of_change`: `3,436` intervals, `0.2036` F1).

---

## 6. Stage 2–4 Results on Mahalanobis Anomalies

### 6.1 Stage 2 ICME Classifier (`outputs/icme_cv_results.csv`, `outputs/icme_test_results.csv`, `05_lr_training_and_eval_curves.png`)

Evaluated strictly on the **1,178 Mahalanobis intervals** (625 Cycle 23 CV OOF intervals / 425 Cycle 24 held-out test intervals):

| Model | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`logistic_regression` *(Selected)*** | **0.9142** | **0.9427** | **0.8807** | **0.9342** | 0.7068 | **0.9000** | 0.7918 |
| `random_forest` | 0.9028 | 0.9400 | 0.8732 | 0.9314 | 0.7500 | 0.8800 | **0.8098** |
| `gradient_boosting` | 0.8798 | 0.9270 | 0.8596 | 0.9276 | **0.7633** | 0.8600 | 0.8088 |

- **Training & Generalization (`05_lr_training_and_eval_curves.png`):** Across cumulative `TimeSeriesSplit` folds (`123 → 625` training intervals), `LogisticRegression` tracks closely without overfitting (`CV PR-AUC 0.9142`, `Test PR-AUC 0.8807`, `Test ROC-AUC 0.9342`), outperforming `RandomForest` and `HistGradientBoosting` on both CV and held-out PR-AUC/ROC-AUC and recovering **`90.0%`** of Cycle 24 Mahalanobis ICMEs (`135/150`).
- **Stage 3 Rule Check (`outputs/rule_validation.csv`):** The 512 ICME-flagged intervals achieve `78.91%` catalogue match precision proxy and `62.99%` recall across all 643 Richardson & Cane events (`1996–present`).

### 6.2 Stage 3 Physical Classes & Stage 4 Dst Geoeffectiveness (`07_physical_class_counts.png`, `08_dst_by_class_boxplot.png`, `08_dst_drivers.png`)

| Physical Class | Intervals | Geoeffective Rate ($\text{Dst} \le -50$ nT) | Median $\text{Dst}_{\min}$ (nT) | Strongest $\text{Dst}_{\min}$ (nT) |
|---|---:|---:|---:|---:|
| `ICME` | **512** | **50.59%** | **-50.0** | **-422.0** |
| `CIR` | 392 | 31.38% | -35.0 | -141.0 |
| `SIR` | 117 | 23.08% | -32.0 | -124.0 |
| `Mixed` | 79 | 45.57% | -43.0 | -122.0 |
| `Unclassified` | 64 | 9.38% | -17.5 | -107.0 |
| `HSS` | 12 | 50.00% | -49.0 | -68.0 |
| `Shock-driven` | 2 | 0.00% | -33.0 | -45.0 |
| **All Flagged Intervals** | **1,178** | **38.79%** | **-39.0** | **-422.0** |
| **Quiet Baseline (`n=500`)** | **500** | **2.00%** | **-17.0** | — |

- Flagged Mahalanobis intervals exhibit a **19.4× higher geoeffective storm rate** (`38.79%`) than matched-duration non-flagged baseline windows (`2.00%`).

### 6.3 Selected Case Studies (`08_case_icme.png`, `08_case_sir_cir.png`, `08_case_unclassified.png`)

1. **Strongest ICME Superstorm (`EV_0527`, `08_case_icme.png`):** `2003-11-20 08:00` to `2003-11-21 09:00` (26 h), `icme_prob = 1.000`, $V_{sw,\max} = 703$ km/s, $|B|_{\max} = 55.8$ nT, $B_{z,\min} = -45.9$ nT, $\text{Dst}_{\min} = -422$ nT.
2. **Strongest SIR/CIR Storm (`EV_0501`, `08_case_sir_cir.png`):** `2003-06-18 05:00` to `2003-06-18 22:00` (18 h), `icme_prob = 0.426`, $V_{sw,\max} = 631$ km/s, $|B|_{\max} = 19.7$ nT, $B_{z,\min} = -16.8$ nT, $\text{Dst}_{\min} = -141$ nT.
3. **Strongest Unclassified Storm (`EV_1026`, `08_case_unclassified.png`):** `2015-01-06 17:00` to `2015-01-07 00:00` (8 h), `icme_prob = 0.388`, $V_{sw,\max} = 499$ km/s, $|B|_{\max} = 11.5$ nT; flagged during the initial northward-IMF compression ($B_{z,\min} = +4.5$ nT inside the 8 h window), while the $+12$ h post-interval lag captures the following southward IMF excursion driving $\text{Dst}_{\min} = -107$ nT.

---

## 7. Complete Figure Index (`outputs/figures/`)

- **Preprocessing & EDA:** `02_yearly_missingness.png`, `03_parameter_distributions.png`, `03_solar_cycle_drift.png`, `03_halloween_2003_timeseries.png`, `03_vsw_autocorrelation_27d.png`, `03_superposed_epoch_icme.png`
- **Stage 1 Comparison & Sensitivity:** `04_stat_threshold_sensitivity.png`, `05_if_contamination_sensitivity.png`, `05_ml_vs_mahalanobis_comparison.png`, `06_method_jaccard_heatmap.png`
- **Stage 2 Training & Evaluation Curves:** `05_lr_training_and_eval_curves.png`
- **Stage 3 & Stage 4 + Case Studies:** `07_physical_class_counts.png`, `08_dst_by_class_boxplot.png`, `08_dst_drivers.png`, `08_case_icme.png`, `08_case_sir_cir.png`, `08_case_unclassified.png`

---

## 8. Limitations & Future Work

1. **Plasma-Dropout Telemetry Blindness:** Because `MinCovDet` Mahalanobis requires all 5 core parameters (`Vsw`, `Np`, `Tp`, `|B|`, `Bz`), extreme storms with plasma instrument saturation (e.g., `2003-10-29`, $\text{Dst} = -353$ nT) drop out unless paired with a magnetometer-only fallback.
2. **External SIR/Shock Ground-Truth Tables:** Ingesting `sir_jian.csv` and `shocks_cfa.csv` into `data/catalogues/` will allow automated precision/recall scoring for Stage 3 non-ICME rules.
3. **Hourly Averaging & Cycle Shift:** 1-hour OMNI averages smooth sharp interplanetary shocks (`Shock-driven` standalone count = 2), and `class_weight="balanced"` in Logistic Regression biases `icme_prob` slightly upward during solar minimum.

---

## 9. References

1. King, J. H., & Papitashvili, N. E. (2005), *J. Geophys. Res.*, 110, A02104.
2. Richardson, I. G., & Cane, H. V. (2010), *Solar Physics*, 264, 189–237.
3. Jian, L., Russell, C. T., Luhmann, J. G., & Skoug, R. M. (2006), *Solar Physics*, 239, 337–392.
4. Grandin, M., Aikio, A. T., & Kozlovsky, A. (2019), *J. Geophys. Res. Space Physics*, 124, 3871–3892.
5. Lopez, R. E. (1987), *J. Geophys. Res.*, 92, 11189–11194.
6. Data archives: NASA SPDF OMNIWeb, WDC for Geomagnetism (Kyoto), Richardson & Cane ICME table — detailed in [DATA_SOURCES.md](../DATA_SOURCES.md).
