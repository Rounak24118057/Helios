# Roadmap: Detection of Unusual Variations in Solar Wind Conditions

**Project:** 100-Hour Research Project, Space Weather
**Goal:** Build an automated framework that finds unusual solar wind intervals, explains what caused them (ICME, HSS, SIR/CIR, shock), checks whether they were geoeffective (Dst), and shows everything in a dashboard.

> Link, coverage and threshold notes in this file come from discussion and memory. Verify each data source and each numeric threshold before relying on it, and state your final choices in the report.

---

## 1. The Plan at a Glance

```
OMNI hourly data ──► clean + features ──► Stage 1: unsupervised anomaly scores
                                                   │
                                      persistence filter (hysteresis, gap bridging, min duration)
                                                   │
                                          anomalous INTERVALS (ranges)
                                                   │
                         Stage 2: supervised ICME vs non-ICME (one row per interval)
                                                   │
                         ┌─────────────────────────┴───────────────────┐
                       ICME                                    non-ICME
                                                                  │
                                         Stage 3: rules (Jian-style SIR score, HSS, shock)
                                                                  │
                                       SIR/CIR · HSS · shock-driven · mixed · unclassified
                                                   │
                         Stage 4: tag each interval with Dst (min Dst, geoeffective class)
                                                   │
                      Catalogue (CSV) ──► comparison of methods ──► Streamlit dashboard
```

**Design decisions made so far**
1. Anomaly detection is **unsupervised**: the event catalogues are incomplete, so "not in a catalogue" does not mean "normal".
2. Isolated flagged hours are treated as noise. Real events last several hours, so flagged hours are merged into **ranges (intervals)**.
3. The ICME classifier is **supervised** and works on **one data point per interval**.
4. Jian-style SIR criteria need **ranges**, not single hours (they describe a pressure peak, speed rise, density pile-up, etc.).
5. Dst is used as a **measurement to tag intervals**, not as a model input.
6. Labels for rules (HSS/SIR) are "weak labels" built by you. They are used to **interpret** detections, not to score the detector.

---

## 2. Mapping to the Problem Statement

### 2.1 Objectives (PS Section 3)

| # | PS objective | Where it is covered |
|---|---|---|
| 1 | Understand solar wind physics and the phenomena behind variations | Phase 0 |
| 2 | Acquire historical data (NASA databases, WDC Kyoto for magnetosphere) | Phase 1 |
| 3 | Preprocessing and EDA | Phases 2 and 3 |
| 4 | Statistical techniques for unusual variations in single parameters | Phase 4 |
| 5 | ML for multi-parameter unusual patterns | Phase 5 |
| 6 | Compare statistical and ML anomalies | Phase 6 |
| 7 | Investigate physical origins using event catalogues | Phase 7 |
| 8 | Relate anomalies to geomagnetic activity (Dst) | Phase 8 |
| 9 | Visualization tool highlighting unusual intervals | Phase 10 |

### 2.2 Methodology (PS Section 5)

| PS step | Where it is covered |
|---|---|
| 1 Data acquisition | Phase 1 |
| 2 Preprocessing (cleaning, outliers) | Phase 2 |
| 3 Threshold statistics or ML (justify supervised vs unsupervised, justify model) | Phases 4, 5; Section 1 |
| 4 Comparison of detection techniques | Phase 6 |
| 5 Identify intervals; report time interval and properties (max of each parameter, etc.) | Phase 6 (interval table) |
| 6 Physical interpretation (CME, HSS, CIR) | Phase 7 |
| 7 Dst comparison, deduce which were geoeffective | Phase 8 |
| Final validation and evaluation using different approaches, pick best model | Phase 9 |

### 2.3 Expected outcomes and deliverables (PS Sections 7 and 11)

| PS item | File or artifact |
|---|---|
| Processed dataset | `data/processed/omni_hourly_clean.parquet` (+ CSV) |
| Statistical algorithm | `src/detect_stats.py`, notebook `04_*` |
| ML model | `src/detect_ml.py`, notebook `05_*` |
| Comparison of both | notebook `06_*`, report section |
| Catalogue of unusual intervals | `outputs/anomaly_catalogue.csv` |
| Physical-origin investigation | `src/classify.py`, notebook `07_*` |
| Anomaly vs geomagnetic activity | notebook `08_*`, report section |
| Interactive tool (optional, extra credit) | `app/streamlit_app.py` |
| Python source code | whole repo |
| Final report (methodology, results, limitations, conclusions) | `report/final_report.md` (or PDF) |

---

## 3. Time Budget (100 hours)

| Phase | PS category | Hours |
|---|---|---|
| 0. Background reading | Introduction to solar wind and space weather | 10 |
| 1. Data acquisition | Data acquisition and preprocessing | 8 |
| 2. Preprocessing | Data acquisition and preprocessing | 7 |
| 3. EDA | Exploratory data analysis | 15 |
| 4. Statistical detection | Statistical anomaly detection | 15 |
| 5. ML detection + ICME classifier | Machine learning implementation | 20 |
| 6. Intervals and method comparison | Physical interpretation and geomagnetic comparison | 5 |
| 7. Physical classification (rules) | Physical interpretation and geomagnetic comparison | 5 |
| 8. Dst / geoeffectiveness | Physical interpretation and geomagnetic comparison | 5 |
| 9. Validation and evaluation | (inside ML and Visualization/documentation hours) | counted within 5 and 11 |
| 10. Dashboard (optional) | Visualization, documentation, presentation | 4 |
| 11. Report and presentation | Visualization, documentation, presentation | 6 |
| **Total** | | **100** |

Phase 9 has no separate allocation. Evaluation work is spread across Phase 5 (model comparison) and Phase 11 (final results). If time runs short, cut the dashboard polish or the optional extras first, not the evaluation.

---

## 4. Phase-by-Phase Roadmap

### Phase 0: Background (10 h)

**Goal:** Know enough physics to justify every choice.

- [ ] Solar wind basics: speed, density, temperature, IMF, GSM coordinates, why Bz matters.
- [ ] Structures (from the PS): **CMEs/ICMEs**, **HSSs**, **interplanetary shocks**, **SIRs/CIRs**.
- [ ] Signatures to memorize:
  - **ICME:** low proton temperature (Tp well below expected for that speed), enhanced and smoothly rotating |B|, low plasma beta; often preceded by a shock and a turbulent sheath.
  - **HSS:** sustained high speed from coronal holes, hot, with Alfvénic fluctuations in |B| components.
  - **SIR/CIR:** compression where fast wind catches slow wind; pressure peak at the stream interface, density pile-up before it, speed rise, temperature rise after. A CIR recurs for 2 or more solar rotations (about 27 days).
  - **Shock:** abrupt simultaneous jump in V, Np, |B|, Tp.
- [ ] How Bz and speed drive geomagnetic storms; what Dst measures; storm thresholds.
- [ ] Papers to skim: Richardson and Cane (ICME catalogue), Jian et al. (2006, SIR properties), Grandin et al. (2019, HSS and SIR), Zhang et al. (2007, storm drivers).

**Output:** a half-page glossary and a table of "signature per structure" for the report introduction.

---

### Phase 1: Data Acquisition (8 h)

**Sources**

| Need | Source |
|---|---|
| V, Np, Tp, \|B\|, Bz (GSM), Dst, Kp | NASA OMNIWeb, hourly OMNI2 (also 1-min/5-min high-res OMNI for shocks) |
| Dst (final/provisional/real-time) | WDC for Geomagnetism, Kyoto (cross-check against OMNI's Dst column) |
| ICMEs | Richardson and Cane near-Earth ICME list (full 1996-2026 table; a 2015+ CSV with disturbance, ICME start, ICME end was already built) |
| Shocks | Harvard CfA Interplanetary Shock Database (Wind/ACE), plus ACE disturbances list |
| SIR/CIR | Jian near-Earth L1 list (1995-2009); Jian STEREO level-3 lists (not at Earth, use for cross-checks); Grandin et al. (2019) lists |
| HSS | Grandin et al. (2019); or your own rules |
| CME source associations (optional) | CDAW LASCO, CCMC DONKI |
| Storm context (optional) | NOAA SWPC |

**Tasks**
- [ ] Download OMNI hourly for the chosen years (see Section 5). Save the raw files untouched in `data/raw/`.
- [ ] Parse the OMNI format file carefully; keep a column dictionary.
- [ ] Re-scrape the **full** ICME table (1996-2026) into `data/catalogues/icme_full.csv` with ISO timestamps.
- [ ] Download the shock list and the Jian SIR list; convert to tidy CSVs (parse PDF or text, note any manual cleaning).
- [ ] Write a script that regenerates everything, and record download dates and versions.

**Output:** `data/raw/`, `data/catalogues/*.csv`, and a `DATA_SOURCES.md` with URLs, versions and access dates.

---

### Phase 2: Preprocessing (7 h)

- [ ] Replace OMNI **fill values** with NaN (each variable has its own fill code; read the format description).
- [ ] Build a proper datetime index (UT), check for duplicates and missing hours.
- [ ] Measure missingness per year and per variable; decide a **gap policy** (for example interpolate gaps of 1-3 hours, leave longer gaps as NaN and exclude them).
- [ ] Outlier handling: separate **data errors** (physically impossible values) from **real extremes** (large storms). Remove only the first kind; real extremes are what you are trying to detect.
- [ ] Transforms: log10 for Np and Tp; optionally scale with robust scaling (median/IQR).
- [ ] Derived quantities:
  - Dynamic pressure: Pdyn ≈ 1.67e-6 · Np · V² (nPa, with Np in cm⁻³ and V in km/s)
  - Total perpendicular pressure Pt (thermal + magnetic)
  - Plasma beta
  - Expected temperature Texp as a function of V, and the ratio Tp/Texp (Lopez relation as used by Richardson and Cane; check the exact coefficients in the papers)
  - Time derivatives dV/dt, d|B|/dt, dNp/dt
- [ ] Merge Dst (kept in a separate column and **excluded from detection features**).

**Output:** `omni_hourly_clean.parquet`, a data-quality summary table for the report.

---

### Phase 3: Exploratory Data Analysis (15 h)

- [ ] Distributions of V, Np, Tp, |B|, Bz: histograms (log scale where appropriate), skewness, heavy tails.
- [ ] Per-year and per-solar-cycle statistics; plot yearly medians against the sunspot cycle.
- [ ] Time series for quiet periods and for known events (for example the Halloween 2003 storm, 2024-05 events) to see what real structures look like in these five parameters.
- [ ] Correlations: Pearson/Spearman, lagged correlation, V vs Tp relation, V vs |B|.
- [ ] **Overlay catalogue events** on the data: average (superposed-epoch) profiles of V, Np, Tp, |B|, Bz around ICME start times and around SIR/shock times. This tells you which features discriminate each class.
- [ ] ICME duration distribution (end minus start): needed to choose the minimum interval length in Phase 4.
- [ ] Look at autocorrelation and seasonality (27-day recurrence, solar-cycle drift).
- [ ] Note limitations: hourly smoothing, OMNI time-shifting to the bow shock.

**Output:** EDA notebook with 10 to 15 clear figures; a one-page "what normal looks like and what drifts" summary.

---

### Phase 4: Statistical Anomaly Detection (15 h)

**Single-parameter methods (PS objective 4)**
- [ ] Global z-score and **robust z-score** (median, MAD).
- [ ] **Rolling-window** robust z-score (for example a 27-day window) to handle solar-cycle drift.
- [ ] IQR/Tukey fences on log-transformed variables.
- [ ] Rate-of-change thresholds on dV/dt, d|B|/dt (good for shocks).
- [ ] Bz-specific rule: sustained strongly negative Bz.

**Multi-parameter statistical baseline**
- [ ] **Mahalanobis distance** on the feature vector using a robust covariance estimate (for example MinCovDet).
- [ ] Combined score: for example the number of parameters beyond threshold at once.

**Turning scores into intervals (noise removal using persistence)**
- [ ] **Hysteresis:** start an interval above a high threshold, extend while above a lower one.
- [ ] **Gap bridging:** join two flagged runs separated by 1-2 normal hours.
- [ ] **Minimum duration:** choose from the ICME duration distribution (Phase 3), below its short tail; report how results change as you vary it.
- [ ] Store each interval: start, end, duration, peak score, per-parameter max/min.

**Output:** a function `detect_stats(df, params) -> intervals`, threshold sensitivity plots.

---

### Phase 5: Machine Learning (20 h)

#### 5A. Unsupervised anomaly detection (about 10 h)

Justification to write in the report: labels are incomplete, anomalies are rare and heterogeneous, and the PS defines the task as deviation from typical behaviour, which is anomaly detection.

- [ ] **Isolation Forest** (main model).
- [ ] **Local Outlier Factor.**
- [ ] **One-Class SVM** (subsample if too slow).
- [ ] Optional: **Gaussian Mixture** log-likelihood, or an **autoencoder** reconstruction error.
- [ ] Features: current values plus context (rolling mean/std/min/max over 3, 6, 12 h; gradients; Tp/Texp; Pdyn; beta). Single-hour values miss jumps.
- [ ] Fit on a defined "normal" training period; handle solar-cycle drift (per-year fitting or rolling baseline).
- [ ] Choose the contamination/threshold by sensitivity analysis, since there is no true value; show results across a range.
- [ ] Apply the same interval-building step as Phase 4.

#### 5B. Supervised ICME vs non-ICME classifier (about 8 h)

Unit of classification: **one row per detected interval.**

- [ ] **Labels:** an interval is "ICME" if it overlaps a catalogued ICME by a set fraction (for example more than 50% of the catalogue event); otherwise "non-ICME". Decide how to treat an interval covering two events and an event split across two intervals.
- [ ] **Interval features:** mean/max/min/std of each parameter; mean Tp/Texp; min Bz; |B| enhancement; field rotation measure; beta; duration; leading-edge jump size.
- [ ] **Models:** logistic regression, random forest, gradient boosting. Small data (a few hundred ICME intervals) so keep models simple.
- [ ] **Alternative to compare:** hourly classifier (more data), then average probabilities over each interval.
- [ ] **Training scope:** train on all hours/intervals and score only inside detected intervals; compare with training on detected intervals only.
- [ ] **Validation:** **time-ordered** cross-validation and a held-out later period; never a random split (hourly data is autocorrelated).
- [ ] **Metrics:** PR-AUC, event-level recall and precision with a tolerance window for boundaries, confusion matrix. Avoid plain accuracy (heavy class imbalance).

#### 5C. Notes

- Rule-derived labels must not be used to train a model on the same features (circular). Catalogue labels (ICME, Jian SIR list, Dst) are fine because they use information beyond your five parameters.
- Optional bonus: a Dst-prediction model (Burton/O'Brien-McPherron-style or gradient boosting on V and Bz). Not required by the PS.

---

### Phase 6: Interval Catalogue and Method Comparison (5 h)

- [ ] Build one table of anomalous intervals per method (stat and ML) with: start, end, duration, max/min of V, Np, Tp, |B|, Bz, peak anomaly score. (PS methodology step 5 and dashboard item 6.)
- [ ] Compare methods:
  - overlap (Jaccard / event-level agreement) between statistical and ML intervals
  - intervals found by one method only: inspect examples
  - flagged-time fraction (how often each method raises an alarm)
- [ ] Merge into a master catalogue with a flag for "found by stats / ML / both".

**Output:** `outputs/anomaly_catalogue.csv` (first version, before classification and Dst).

---

### Phase 7: Physical Interpretation (5 h)

Apply in this order for each interval, using the interval plus a margin of roughly 12-24 h before and after (SIRs extend beyond where the detector flags them):

1. **ICME:** from the Phase 5B classifier (probability reported).
2. **SIR/CIR (Jian-style):** count how many signatures are present and require a minimum, for example at least 3 of 5:
   - speed increase of about 100 km/s or more over 1-2 days
   - total-pressure (Pt) peak with gradual decrease on both sides
   - density pile-up before the stream interface
   - temperature rise after the interface
   - flow deflection / field enhancement
   Tag as **CIR** if the same structure recurs about 27 days later.
3. **HSS:** V above about 500-600 km/s for at least about 12-24 h, not inside an ICME.
4. **Shock-driven:** leading-edge jump in V, Np, |B|, Tp; confirm with the CfA shock list (hourly data smears shocks).
5. **Mixed:** more than one class matches (for example SIR with a shock in front).
6. **Unclassified anomaly:** no rule matches. These can be the interesting finds; inspect a sample by hand.

**Validation of the rules (do this before trusting them)**
- [ ] Apply to 1995-2009 and compare with Jian's L1 SIR list: precision and recall.
- [ ] Compare ICME-labelled intervals with the Richardson/Cane list.
- [ ] Compare shock flags with the CfA list.
- [ ] Vary thresholds and report sensitivity.

**Output:** a `class` column and supporting numbers (which rules fired) in the catalogue. Call these "weak labels" in the report.

---

### Phase 8: Geomagnetic Activity (5 h)

- [ ] For each interval, compute **min Dst** inside the interval and in a short window after its end (storms often peak after the structure passes).
- [ ] Classify with stated thresholds, for example: above −30 nT quiet; −30 to −50 weak; −50 to −100 moderate; below −100 intense.
- [ ] Mark **geoeffective** intervals (for example Dst ≤ −50 nT).
- [ ] Compare by class: share of ICME / SIR / HSS / unclassified intervals that were geoeffective; Dst distributions per class (boxplots).
- [ ] Drivers: relation of min Dst to peak southward Bz, speed, and duration.
- [ ] Compare against a **baseline**: Dst distribution at randomly chosen non-flagged times of similar length.
- [ ] Note data status: recent Dst is provisional or real-time and may be revised.
- [ ] Keep Dst out of detector features.

**Output:** geoeffectiveness table and figures; final columns added to the catalogue.

---

### Phase 9: Validation and Evaluation (spread across phases 5 and 11)

PS requirement: validate and evaluate using different approaches to get the best model.

**Compare these detectors**
- Robust z-score, rolling z-score, Mahalanobis
- Isolation Forest, LOF, One-Class SVM, (GMM/autoencoder)

**Evaluation lenses (catalogues are partial truth, so use several)**

| Lens | What to report |
|---|---|
| ICME catalogue | event-level recall (catalogue events overlapped by a flagged interval), with a boundary tolerance |
| Shock list | recall for shock-driven events |
| Jian SIR list (1995-2009) | SIR recall and rule precision |
| Dst | share of flagged intervals with Dst ≤ −50 nT vs the baseline rate |
| Alert rate | fraction of all time flagged; intervals per year |
| Stability | change in results across thresholds, contamination values, window lengths, and years |
| Manual inspection | a sample of flagged intervals that match no catalogue entry; classify as true unusual, noise, or undocumented structure |
| Efficiency | runtime and simplicity |

**Rules**
- Split by time (older years for development, newer for testing); never random.
- Report recall honestly: an event the detector never flags cannot reach later stages, so overall recall is capped by Stage 1.
- Treat unmatched detections as "to inspect", not automatically as false positives.
- Pick the "best" detector as a trade-off (recall on known events, alert rate, stability) and justify it.

**Evaluate the cascade stage by stage and end to end**
- Stage 1 recall → Stage 2 classifier metrics → Stage 3 rule precision/recall → end-to-end recovery of ICME and SIR catalogue events.

---

### Phase 10: Visualization and Dashboard (optional, extra credit, 4 h)

Tools: Python, Plotly, **Streamlit**.

**Required features (PS Section 6)**
1. Time-series display of **V, Np, |B|** (also Tp and Bz).
2. **Automatic highlighting** of anomalous observations.
3. **Comparison** of anomalies from statistical and ML methods (toggle or side-by-side).
4. **Continuous anomalous intervals** drawn as shaded bands.
5. **Dst index** panel aligned with the same time axis.
6. **Summary table**: start time, end time, duration, maximum parameter values for each interval.

**Useful extras**
- Date-range selector and a dropdown to choose method (z-score, Isolation Forest, etc.).
- Sliders for threshold, minimum duration, and gap tolerance.
- Interval class labels (ICME/SIR/HSS/shock/mixed/unclassified), classifier probability, and geoeffectiveness flag.
- Overlay of catalogue events (ICME/shock/SIR) for comparison.
- CSV download of the table.

**Engineering tips**
- Precompute scores and intervals offline and store them in parquet; the app only loads and plots (fast).
- Downsample long ranges for plotting; show full resolution when zoomed.

**Output:** `app/streamlit_app.py`, screenshots and a short demo recording or live demo plan.

---

### Phase 11: Documentation, Report and Presentation (6 h)

**Final report outline**
1. Introduction and scientific background (solar wind, ICME, HSS, SIR/CIR, shocks, geomagnetic effects)
2. Problem statement and objectives
3. Data (sources, periods, preprocessing, quality)
4. EDA findings
5. Methods
   - statistical detection
   - ML detection (with the supervised vs unsupervised justification)
   - interval building
   - ICME classifier
   - rule-based classification
6. Results
   - catalogue of intervals
   - method comparison
   - physical interpretation (with case studies)
   - geomagnetic comparison
7. Validation and model selection
8. Dashboard description (if built)
9. Limitations (partial catalogues, hourly resolution, weak labels, distribution shift, provisional Dst)
10. Conclusions and future work
11. References and data-source list

**Case studies:** pick 3 to 5 intervals (for example one ICME with a strong storm, one clean SIR/HSS, one unclassified) and show plots with physical commentary.

---

## 5. Data Periods and Splits

| Period | Role | Labels available |
|---|---|---|
| **1996-2009** | Develop / train (rules and classifier). Covers most of solar cycle 23: lots of ICMEs 2000-2003, lots of HSS and CIRs 2003-2008. | ICME (Richardson/Cane), SIR (Jian L1 list), shocks (CfA) |
| **2010-2018** | Held-out test; cycle 24 is weaker, so this tests distribution shift. | ICME; SIR/HSS via Grandin et al. (verify coverage) |
| **2019-2026** | Demo and final catalogue; recent events in the app. | ICME real; other classes from your rules |

Notes
- Simplest option if time is short: train 1996-2009, test 2010-2018.
- The 2007-2009 solar minimum has very few ICMEs; keep it, but do not judge the ICME classifier on it alone.
- ACE had not launched in 1996-1997; OMNI used other spacecraft then, so quality may differ.
- Always split by time.

---

## 6. Software and Repo Structure

**Stack (from the PS):** Python 3; NumPy, Pandas; Matplotlib, Plotly; SciPy; scikit-learn; Streamlit (optional); Jupyter / Colab / VS Code. No special hardware needed.

```
solar-wind-anomaly/
├── data/
│   ├── raw/                 # untouched downloads
│   ├── catalogues/          # ICME, shock, SIR, HSS CSVs
│   └── processed/           # clean OMNI parquet/CSV
├── notebooks/
│   ├── 01_background_and_data.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_stat_detection.ipynb
│   ├── 05_ml_detection_and_icme_classifier.ipynb
│   ├── 06_intervals_and_comparison.ipynb
│   ├── 07_physical_classification.ipynb
│   └── 08_dst_geoeffectiveness.ipynb
├── src/
│   ├── data_io.py           # download, parse, fill-value handling
│   ├── features.py          # derived quantities, rolling features
│   ├── detect_stats.py
│   ├── detect_ml.py
│   ├── intervals.py         # hysteresis, gap bridging, min duration
│   ├── classify.py          # ICME classifier + SIR/HSS/shock rules
│   └── evaluate.py          # catalogue matching, metrics
├── app/
│   └── streamlit_app.py
├── outputs/
│   ├── anomaly_catalogue.csv
│   └── figures/
├── report/
│   └── final_report.md
├── DATA_SOURCES.md
└── README.md
```

---

## 7. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Weak ICMEs (about 350-450 km/s, |B| below 10 nT) are missed by the detector | Test Stage 1 recall early; add context features; report recall by event strength |
| Distribution shift between cycle 23 and 24 | Time-based test; per-year or rolling baselines; report the drop honestly |
| Interval-building choices change all later numbers | Tune from ICME duration data; show sensitivity |
| Circular evaluation (rules vs same features) | Keep catalogue labels for scoring; rule labels only for interpretation |
| Small ICME sample for the classifier | Simple models; hourly-then-average alternative; time-ordered CV |
| Hourly data smears shocks | Use CfA shock list, or 1-min/5-min OMNI |
| Overlapping structures | "Mixed" class; margin around intervals |
| Provisional Dst may be revised | State data status; re-download near submission |
| Time overruns | Dashboard and optional models are the first to cut |

**Do this first (de-risking, about 3-4 h):** run the robust z-score baseline on OMNI and check what share of catalogued ICMEs fall inside flagged intervals. If recall is poor, fix the features before building the classifier and rules.

---

## 8. Milestone Checklist

- [ ] M1: Data downloaded; full ICME list built; sources documented
- [ ] M2: Clean OMNI dataset with derived features
- [ ] M3: EDA notebook with superposed-epoch plots
- [ ] M4: Statistical detector and interval builder working
- [ ] M5: Baseline recall check against ICME catalogue (go/no-go for Stage 1)
- [ ] M6: Unsupervised ML detectors compared
- [ ] M7: ICME interval classifier validated on later years
- [ ] M8: Rules validated against Jian SIR list and shock list
- [ ] M9: Dst tagging and geoeffectiveness analysis
- [ ] M10: Master anomaly catalogue (CSV) complete
- [ ] M11: Model comparison and final selection justified
- [ ] M12: Dashboard (optional) running
- [ ] M13: Final report, code, and processed data packaged

---

## 9. Final Submission Checklist (PS Section 11)

- [ ] Python source code (acquisition, processing, anomaly detection)
- [ ] Processed solar wind dataset
- [ ] Results from statistical and ML detection
- [ ] Catalogue of identified anomalous intervals
- [ ] Comparative analysis of detection techniques
- [ ] Brief scientific interpretation of selected intervals
- [ ] Final report: methodology, results, limitations, conclusions
- [ ] Demonstration of the visualization app or analysis framework (optional, extra credit)
