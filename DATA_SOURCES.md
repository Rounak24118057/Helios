# Data Sources and Provenance

This document records the datasets, schema, fill-value conventions, and external reference catalogues used in the Solar Wind Anomaly Detection project.

> **Verification Note:** URLs, access dates, and coverage details should be verified and updated with exact download timestamps whenever external files are fetched or refreshed.

---

## 1. Primary Solar Wind & Geomagnetic Dataset (NASA OMNI2 / WDC Kyoto)

- **Local Workspace File:** `omni_hourly_1996_2018.csv`
- **Temporal Coverage:** `1996-01-01 00:00 UTC` to `2018-01-01 23:00 UTC` (192,888 hourly rows)
- **Original Source:** NASA Space Physics Data Facility (SPDF) OMNIWeb Plus — Low-Resolution (Hourly) OMNI2 Dataset
  - URL: https://omniweb.gsfc.nasa.gov/form/dx1.html
  - FTP/HTTP Archive: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
  - Format Documentation: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
- **Geomagnetic Dst Source:** World Data Center for Geomagnetism, Kyoto (also mirrored in OMNI2)
  - URL: https://wdc.kugi.kyoto-u.ac.jp/dstdir/
  - Status note: Historical Dst up to ~2016–2018 is typically *final*; recent years (if extended to 2019–2026) may be *provisional* or *real-time* and subject to revision.

### Schema of `omni_hourly_1996_2018.csv`

| Column | Physical Parameter | Symbol | Units | OMNI2 Fill Value | Physical Valid Range Used |
|---|---|---|---|---|---|
| `datetime_utc` | Observation timestamp (UTC, start of hour) | $t$ | ISO datetime | — | `1996-01-01` – `2018-01-01` |
| `year` | Calendar year | — | yr | — | `1996–2018` |
| `doy` | Day of year | — | day | — | `1–366` |
| `hour` | Hour of day (UT) | — | h | — | `0–23` |
| `B_nT` | IMF scalar magnitude | $\|B\|$ | nT | `999.9` | `(0, 300]` |
| `Bz_GSM_nT` | IMF north-south component (GSM) | $B_z$ | nT | `999.9` | `[-300, 300]` |
| `Tp_K` | Proton temperature | $T_p$ | K | `9999999.` | `(0, 9999999)` |
| `Np_cm3` | Proton number density | $N_p$ | $\text{cm}^{-3}$ | `999.9` | `(0, 500]` |
| `Vsw_kms` | Solar wind bulk flow speed | $V_{sw}$ | km/s | `9999.` | `(100, 3000]` |
| `Dst_nT` | Disturbance Storm Time index | $\text{Dst}$ | nT | `99999` | `[-1000, 300]` |

### Data Limitations Noted in Literature
- **Time-shifting:** OMNI observations (primarily Wind and ACE at L1; IMP-8 / Geotail in 1996–1997 prior to ACE launch) are ballistically propagated to Earth's bow shock nose, introducing timing uncertainty of ~5–20 minutes.
- **Hourly averaging:** 1-hour averages smooth sharp interplanetary shock fronts and rapid magnetic discontinuities; 1-min or 5-min high-resolution OMNI is recommended if sub-hourly shock sharpness is studied.
- **1996–1997 coverage:** ACE launched in August 1997 (science data starting early 1998), so 1996–1997 relies on Wind/IMP-8 and exhibits different missingness characteristics.

---

## 2. Reference Event Catalogues (`data/catalogues/`)

| Catalogue | Target File | Source & URL | Coverage | Primary Columns Expected |
|---|---|---|---|---|
| **Richardson & Cane ICME List** | `data/catalogues/icme_full.csv` | Near-Earth ICMEs (Richardson & Cane 2010, *Solar Phys.* 264, 189; updated online) — https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm | 1996–present | `icme_id`, `disturbance_time`, `icme_start`, `icme_end`, `v_mean`, `b_mean`, `dst_min` |
| **Harvard CfA Interplanetary Shock DB** | `data/catalogues/shocks_cfa.csv` | CfA Wind/ACE Shock List — https://lweb.cfa.harvard.edu/shocks/wi_data/ and `ac_data/` | 1995–present | `shock_time`, `spacecraft`, `v_jump`, `b_ratio`, `mach_ms` |
| **Jian Near-Earth L1 SIR List** | `data/catalogues/sir_jian.csv` | Jian et al. (2006, *Solar Phys.* 239, 337) L1 Stream Interaction Regions — https://www-ssc.igpp.ucla.edu/~jlan/ACE/Level3/SIR_List_from_Lan_Jian.pdf (or UCLan/UCLA mirror) | 1995–2009 | `sir_id`, `start_time`, `stream_interface_time`, `end_time`, `pt_max`, `v_max` |
| **Grandin HSS/SIR List (Optional)** | `data/catalogues/hss_grandin.csv` | Grandin et al. (2019, *JGR Space Physics*, 124, 3871) | 1995–2017 | `start_time`, `end_time`, `v_max` |
| **Additional Context (Optional)** | — | CDAW LASCO CME Catalogue (https://cdaw.gsfc.nasa.gov/CME_list/), NASA CCMC DONKI, NOAA SWPC | — | Solar source & operational alerts |

---

## 3. Access Log

| Dataset | Access / Build Date | Version / Notes |
|---|---|---|
| `omni_hourly_1996_2018.csv` | Provided in workspace | Hourly OMNI2 extract (`1996-01-01` to `2018-01-01`) |
| `icme_full.csv` | `2026-12-16` | Scraped 643 events from Richardson & Cane online table |
| `shocks_cfa.csv` | *Pending manual/script fetch* | CfA Wind & ACE shock tables |
| `sir_jian.csv` | *Pending manual/script fetch* | Jian et al. (2006) L1 SIR table (1995–2009) |
