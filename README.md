# Helios — Solar Wind Anomaly Detection & Space Weather Explorer

Helios finds unusual events in the solar wind, works out what kind of event each one is, and checks whether it caused a geomagnetic storm at Earth. It uses 22 years (1996–2018) of hourly NASA OMNI data and comes with an interactive dashboard where you can drag Earth around its orbit and see what the solar wind was doing on any day.

---

## The idea in plain words

The Sun constantly blows a stream of charged particles, the **solar wind**, past Earth. Usually it is calm. Sometimes it gets fast, dense, hot or strongly magnetised, and when its magnetic field points south it can shake Earth's magnetic field. That shaking is a **geomagnetic storm**, measured by the **Dst index** (more negative = stronger storm; below −50 nT is a storm).

Helios answers four questions, one stage each:

| Stage | Question | Method |
|---|---|---|
| 1 | *When was the solar wind unusual?* | **Robust Mahalanobis distance** on speed, density, temperature, magnetic field strength and Bz. It flags hours where these values are jointly out of the ordinary. Result: **1,178 anomalous intervals**. |
| 2 | *Which of these were solar eruptions (ICMEs)?* | **Logistic Regression** trained on 1996–2009 and tested on 2010–2018. Result: **512 ICMEs**. |
| 3 | *What are the rest?* | **Physics rules** label them SIR, CIR, HSS, Shock-driven, Mixed or Unclassified. |
| 4 | *Did it cause a storm?* | Each event is matched to the lowest Dst value around it. 38.8% of events were storms, against 2.0% of quiet hours: **19.4× enrichment**. |

Helios also tests five unsupervised ML detectors (Isolation Forest, LOF, One-Class SVM, Gaussian Mixture, Autoencoder) against the statistical approach. Robust Mahalanobis performed best (details below).

**Glossary**

- **ICME**: Interplanetary Coronal Mass Ejection, a cloud of magnetised plasma thrown out by the Sun. Usually the cause of the biggest storms.
- **SIR / CIR**: Stream Interaction Region / Corotating Interaction Region. Fast wind catching up with slow wind and compressing it. A CIR is an SIR that comes back about every 27 days as the Sun rotates.
- **HSS**: High-Speed Stream, a long stretch of fast wind from a coronal hole.
- **Dst**: the storm index from Kyoto (nT). Below −50 is a storm, below −100 is intense.

---

## Quick start

You need Python 3.10 or newer and `git`.

```bash
git clone https://github.com/Rounak24118057/Helios.git
cd Helios

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dashboard opens at <http://localhost:8501>. **You do not need to run the pipeline first**: the finished results (`outputs/`) are already in the repo.

---

## What to run to get what

| I want to… | Run | You get |
|---|---|---|
| Explore the results interactively | `streamlit run app/streamlit_app.py` | The dashboard in your browser |
| Re-create every result from the raw data | `python run_pipeline.py` | A fresh `outputs/` folder (catalogue, scores, tables, figures) and `data/processed/` |
| Same, but quicker | `python run_pipeline.py --skip-benchmarks` | Only the production detector, with no comparison against other methods. The Statistics vs ML tables and figures are not refreshed. |
| Re-download the ICME reference list | `python run_pipeline.py --fetch-catalogues` | Updates `data/catalogues/icme_full.csv` from the Richardson & Cane website (needs internet) |
| Use my own data file | `python run_pipeline.py --input path/to/file.csv` | Same pipeline on your CSV (same columns as `omni_hourly_1996_2018.csv`) |
| Keep my old outputs | `python run_pipeline.py --keep-outputs` | By default the pipeline **deletes `outputs/` first**. This flag stops that. |
| Follow the analysis step by step | `jupyter notebook notebooks/` | Notebooks 01–08, in order |
| Read the full write-up | open `report/final_report.md` | Method, results, limitations, references |

Other pipeline options: `--train-end` (end of the training period, default `2009-12-31 23:59:59`), `--min-duration` (shortest event in hours, default 4), `--max-gap` (gap bridged inside an event in hours, default 2).

### What the pipeline does

`run_pipeline.py` prints its progress in six steps:

1. Load and clean the OMNI data, fill short gaps and build features
2. Run the Stage 1 Robust Mahalanobis detector
3. Benchmark the other statistical and ML detectors
4. Train the Stage 2 ICME classifier
5. Apply the Stage 3 physical rules to the non-ICME events
6. Tag storms (Stage 4) and draw the figures

---

## The dashboard

**Tab 1: 3D Orbit & Time Explorer**

- A 3D solar system. Drag Earth along its orbit to pick a date, or use the year selector, *Play Orbit*, and the preset buttons (Halloween 2003, Nov 2003, St. Patrick's Day 2015).
- Time-series plots of speed, density, field strength, Bz, temperature and Dst. Detected events are shaded.
- Superposed Epoch Analysis: the average behaviour around catalogued ICMEs compared with the ICMEs Helios predicted.
- A table of the detected events in the window, with a CSV download.

**Sidebar controls**

- **Time Window Mode**: follow Earth's orbit (±3 days to a full year) or pick a custom date range.
- **Event Source**: *Our Architecture* (the final catalogue, with a filter by event type) or *Other Models* (choose any of the 11 detectors and tune its thresholds).
- **Statistics vs ML Comparison**: tick it to jump straight to the Stage 1 comparison graphs. Untick it to return to the explorer.

**Tab 2: Our Proposed Architecture & Benchmarks**

- Stage 1: statistics vs ML comparison table and plots
- Stage 2: Logistic Regression training and evaluation
- Stage 3 and 4: event types, storm statistics and case studies (e.g. the strongest ICME, Dst −422 nT)

---

## Results at a glance

**Stage 1: Robust Mahalanobis vs the alternatives** (full table in `outputs/method_comparison.csv`)

| Method | Intervals | ICME event recall | Hourly F1 | PR-AUC |
|---|---|---|---|---|
| **Robust Mahalanobis** | 1,178 | **0.873** | **0.513** | **0.481** |
| Isolation Forest | 446 | 0.478 | 0.283 | 0.309 |
| LOF | 568 | 0.460 | 0.212 | 0.214 |
| One-Class SVM | 503 | 0.526 | 0.261 | 0.194 |
| Gaussian Mixture | 483 | 0.512 | 0.253 | 0.270 |
| Autoencoder | 554 | 0.510 | 0.246 | 0.257 |

The ML models catch about half of the real ICMEs. Even with Isolation Forest tuned to raise a similar number of alerts (`ml_isolation_forest_c09`), it still scores lower than Mahalanobis.

**Stage 2: ICME classifier on the held-out 2010–2018 test set** (`outputs/icme_test_results.csv`)

| Model | PR-AUC | ROC-AUC | Recall |
|---|---|---|---|
| **Logistic Regression** | **0.881** | **0.934** | 0.90 |
| Random Forest | 0.873 | 0.931 | 0.88 |
| Gradient Boosting | 0.860 | 0.928 | 0.86 |

---

## Project layout

```
Helios/
├── app/
│   ├── streamlit_app.py            # the dashboard
│   └── solar_system_component.py   # the 3D orbit explorer
├── src/
│   ├── data_io.py                  # load, clean and save data; fetch the ICME list
│   ├── features.py                 # physical features (pressures, Tp/Texp, rolling stats…)
│   ├── detect_stats.py             # Mahalanobis, Z-scores, Tukey, rate-of-change
│   ├── detect_ml.py                # Isolation Forest, LOF, OC-SVM, GMM, Autoencoder
│   ├── intervals.py                # turn hourly scores into events (thresholds, gap bridging)
│   ├── classify.py                 # ICME classifier, physical rules, Dst tagging
│   ├── evaluate.py                 # recall, precision and agreement metrics
│   └── plots.py                    # all figures
├── notebooks/                      # 01–08, the analysis step by step
├── data/catalogues/icme_full.csv   # Richardson & Cane ICME list (643 events)
├── omni_hourly_1996_2018.csv       # input data: 192,888 hourly rows
├── outputs/                        # ready-made results (see below)
├── report/final_report.md          # the full technical report
├── DATA_SOURCES.md                 # where the data comes from
├── run_pipeline.py                 # runs everything end to end
└── requirements.txt
```

### Output files

| File | What it holds |
|---|---|
| `outputs/anomaly_catalogue.csv` / `.parquet` | **The main result.** One row per detected event: times, peak values, event type, ICME probability, minimum Dst and storm class. |
| `outputs/scores.parquet` | Hourly anomaly score from every detector |
| `outputs/method_comparison.csv` | Stage 1 benchmark table |
| `outputs/icme_cv_results.csv`, `icme_test_results.csv` | Stage 2 training and held-out test scores |
| `outputs/rule_validation.csv` | Physical-rule labels checked against reference lists |
| `outputs/dst_baseline.csv` | Dst of quiet periods, used for the 19.4× comparison |
| `outputs/figures/` | All the plots |

---

## Using the results in your own code

```python
import pandas as pd

events = pd.read_parquet("outputs/anomaly_catalogue.parquet")

# Strong ICME-driven storms
big = events[(events.physical_class == "ICME") & (events.dst_min <= -100)]
print(big[["interval_id", "start_time", "end_time", "dst_min"]])

# Hourly scores from all detectors
scores = pd.read_parquet("outputs/scores.parquet")
```

---

## Data sources

- **Solar wind and Dst:** NASA OMNI2 hourly data (SPDF OMNIWeb), with Dst from WDC Kyoto
- **ICME reference list:** Richardson & Cane near-Earth ICME catalogue

Links, column definitions and data limitations are in [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Limitations

- Hourly averages smooth out sharp shock fronts, so very fast structures are partly missed.
- The ICME classifier is trained against a human-made catalogue, so it inherits that catalogue's biases.
- Rule-based labels (SIR, CIR, HSS, Shock-driven) are physical heuristics, not ground truth.
- The data stops at 2018-01-01.

See section 8 of `report/final_report.md` for more.

## Troubleshooting

- **`SyntaxError: invalid non-printable character U+00A0`**: invisible non-breaking spaces came in when the code was pasted. Re-download the file instead of copying text from a web page or chat.
- **`Processed dataset not found`** in the dashboard: run `python run_pipeline.py`.
- **Tabs or the spinner do not behave as described**: upgrade Streamlit with `pip install -U streamlit`. The tab switching and loading spinner were tested on Streamlit 1.68.
- **Fonts look different offline**: the dashboard loads its fonts from Fontshare. Without internet it falls back to system fonts.
- **`--fetch-catalogues` fails**: it needs internet access to the Caltech website. The ICME list is already in `data/catalogues/`, so you can skip it.
