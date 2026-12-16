"""Data acquisition, OMNI fill-value cleaning, gap handling, and catalogue I/O."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CATALOGUES_DIR = PROJECT_ROOT / "data" / "catalogues"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

SOLAR_WIND_COLS = ["B_nT", "Bz_GSM_nT", "Tp_K", "Np_cm3", "Vsw_kms"]
DST_COL = "Dst_nT"
CORE_PARAM_COLS = SOLAR_WIND_COLS + [DST_COL]

# Physical bounds and OMNI2 fill-value cutoffs (verify against omni2.text if adding fields)
VALID_BOUNDS: dict[str, tuple[float, float]] = {
    "B_nT": (0.0, 300.0),         # Fill = 999.9; strictly > 0
    "Bz_GSM_nT": (-300.0, 300.0), # Fill = 999.9
    "Tp_K": (0.0, 9_999_998.0),   # Fill = 9999999.; strictly > 0
    "Np_cm3": (0.0, 500.0),       # Fill = 999.9; strictly > 0
    "Vsw_kms": (100.0, 3000.0),   # Fill = 9999.
    "Dst_nT": (-1000.0, 300.0),   # Fill = 99999
}

STRICTLY_POSITIVE_COLS = {"B_nT", "Tp_K", "Np_cm3", "Vsw_kms"}


def resolve_raw_omni_path(path: str | Path | None = None) -> Path:
    """Locate the raw OMNI hourly CSV file in explicit path, data/raw, or project root."""
    if path is not None:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"OMNI file not found at: {resolved}")
        return resolved

    candidates = [
        RAW_DATA_DIR / "omni_hourly_1996_2018.csv",
        PROJECT_ROOT / "omni_hourly_1996_2018.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raw_csvs = sorted(RAW_DATA_DIR.glob("omni*.csv")) if RAW_DATA_DIR.exists() else []
    if raw_csvs:
        return raw_csvs[0]

    raise FileNotFoundError(
        "Could not find omni_hourly_1996_2018.csv in data/raw/ or project root."
    )


def load_raw_omni(path: str | Path | None = None) -> pd.DataFrame:
    """Load raw OMNI hourly CSV onto a continuous tz-naive UTC hourly DatetimeIndex."""
    csv_path = resolve_raw_omni_path(path)
    df = pd.read_csv(csv_path)

    if "datetime_utc" in df.columns:
        dt = pd.to_datetime(df["datetime_utc"], utc=True, errors="coerce").dt.tz_localize(None)
    elif {"year", "doy", "hour"}.issubset(df.columns):
        base = pd.to_datetime(df["year"].astype(int).astype(str) + "-01-01", format="%Y-%m-%d")
        dt = base + pd.to_timedelta(df["doy"].astype(int) - 1, unit="D") + pd.to_timedelta(df["hour"].astype(int), unit="h")
    else:
        raise ValueError("Input CSV must contain 'datetime_utc' or ('year', 'doy', 'hour').")

    df = df.assign(datetime_utc=dt).dropna(subset=["datetime_utc"])
    df = df.sort_values("datetime_utc").drop_duplicates(subset=["datetime_utc"], keep="first")
    df = df.set_index("datetime_utc")

    # Reindex to an explicit 1-hour grid so missing timestamps are visible
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="1h", name="datetime_utc")
    df = df.reindex(full_index)
    df["year"] = df.index.year
    df["doy"] = df.index.dayofyear
    df["hour"] = df.index.hour
    return df


def clean_omni_values(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace OMNI fill values and unphysical outliers with NaN while preserving real extremes."""
    out = df.copy()
    records: list[dict[str, Any]] = []

    for col, (low, high) in VALID_BOUNDS.items():
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce")
        initial_nan = int(series.isna().sum())

        if col in STRICTLY_POSITIVE_COLS:
            invalid_mask = series.notna() & ((series <= low) | (series > high))
        else:
            invalid_mask = series.notna() & ((series < low) | (series > high))

        n_invalid = int(invalid_mask.sum())
        series = series.mask(invalid_mask, np.nan)
        out[col] = series

        records.append(
            {
                "column": col,
                "initial_missing": initial_nan,
                "fill_or_invalid_removed": n_invalid,
                "total_missing_after_clean": int(series.isna().sum()),
                "pct_missing_after_clean": round(100.0 * series.isna().mean(), 3),
            }
        )

    report = pd.DataFrame(records)
    return out, report


def missingness_summary(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Compute per-year missingness counts and percentages across selected columns."""
    target_cols = [c for c in (cols or CORE_PARAM_COLS) if c in df.columns]
    grouped = df.groupby(df.index.year)

    rows: list[dict[str, Any]] = []
    for year, sub in grouped:
        row: dict[str, Any] = {"year": int(year), "total_hours": len(sub)}
        for col in target_cols:
            miss = int(sub[col].isna().sum())
            row[f"{col}_missing"] = miss
            row[f"{col}_missing_pct"] = round(100.0 * miss / len(sub), 2)
        rows.append(row)

    return pd.DataFrame(rows)


def interpolate_short_gaps(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    max_gap_hours: int = 3,
) -> pd.DataFrame:
    """Linearly interpolate only interior gaps up to max_gap_hours; keep longer gaps as NaN."""
    out = df.copy()
    target_cols = [c for c in (cols or SOLAR_WIND_COLS) if c in out.columns]
    any_interp = pd.Series(False, index=out.index)

    for col in target_cols:
        was_na = out[col].isna()
        # Identify contiguous NaN run lengths so we only fill runs <= max_gap_hours
        run_id = (was_na != was_na.shift()).cumsum()
        run_lengths = was_na.groupby(run_id).transform("sum")
        fillable = was_na & (run_lengths <= max_gap_hours)

        interpolated = out[col].interpolate(method="linear", limit_area="inside")
        filled_mask = fillable & interpolated.notna()
        out[col] = out[col].where(~filled_mask, interpolated)
        out[f"{col}_interpolated"] = filled_mask
        any_interp = any_interp | filled_mask

    out["any_sw_interpolated"] = any_interp
    return out


def preprocess_omni(
    df: pd.DataFrame,
    max_gap_hours: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full cleaning, missingness reporting, and short-gap interpolation."""
    cleaned, clean_report = clean_omni_values(df)
    yearly_quality = missingness_summary(cleaned)
    processed = interpolate_short_gaps(cleaned, cols=SOLAR_WIND_COLS, max_gap_hours=max_gap_hours)
    return processed, clean_report, yearly_quality


def save_processed_omni(
    df: pd.DataFrame,
    parquet_path: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Persist processed OMNI DataFrame to Parquet and CSV in data/processed/."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pq_out = Path(parquet_path) if parquet_path else PROCESSED_DATA_DIR / "omni_hourly_clean.parquet"
    csv_out = Path(csv_path) if csv_path else PROCESSED_DATA_DIR / "omni_hourly_clean.csv"
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    csv_out.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(pq_out, index=True)
    df.to_csv(csv_out, index=True)
    return pq_out, csv_out


def load_processed_omni(path: str | Path | None = None) -> pd.DataFrame:
    """Load preprocessed OMNI dataset from Parquet or CSV with DatetimeIndex."""
    target = Path(path) if path else PROCESSED_DATA_DIR / "omni_hourly_clean.parquet"
    if not target.exists():
        csv_fallback = PROCESSED_DATA_DIR / "omni_hourly_clean.csv"
        if path is None and csv_fallback.exists():
            target = csv_fallback
        else:
            raise FileNotFoundError(f"Processed OMNI dataset not found at {target}")

    if target.suffix.lower() == ".parquet":
        df = pd.read_parquet(target)
        if not isinstance(df.index, pd.DatetimeIndex):
            if "datetime_utc" in df.columns:
                df["datetime_utc"] = pd.to_datetime(df["datetime_utc"])
                df = df.set_index("datetime_utc")
            else:
                df.index = pd.to_datetime(df.index)
    else:
        df = pd.read_csv(target, parse_dates=["datetime_utc"], index_col="datetime_utc")

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "datetime_utc"
    return df.sort_index()


def download_omni2_yearly(
    years: list[int] | range,
    out_dir: str | Path | None = None,
    timeout: int = 30,
) -> list[Path]:
    """Download raw yearly OMNI2 ASCII files from NASA SPDF."""
    dest_dir = Path(out_dir) if out_dir else RAW_DATA_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    base_url = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"

    for yr in years:
        filename = f"omni2_{int(yr)}.dat"
        url = f"{base_url}/{filename}"
        out_path = dest_dir / filename
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        saved.append(out_path)
    return saved


def parse_omni2_ascii(
    path: str | Path,
    col_indices: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Parse a raw NASA OMNI2 hourly ASCII file into the standard project schema.

    Default 0-based field indices correspond to NASA OMNI2 format (verify against omni2.text):
    0:year, 1:doy, 2:hour, 8:|B|, 16:Bz_GSM, 22:Tp, 23:Np, 24:Vsw, 40:Dst.
    """
    idx_map = col_indices or {
        "year": 0,
        "doy": 1,
        "hour": 2,
        "B_nT": 8,
        "Bz_GSM_nT": 16,
        "Tp_K": 22,
        "Np_cm3": 23,
        "Vsw_kms": 24,
        "Dst_nT": 40,
    }
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    out = pd.DataFrame({name: raw.iloc[:, col_idx] for name, col_idx in idx_map.items()})
    base = pd.to_datetime(out["year"].astype(int).astype(str) + "-01-01", format="%Y-%m-%d")
    dt = base + pd.to_timedelta(out["doy"].astype(int) - 1, unit="D") + pd.to_timedelta(out["hour"].astype(int), unit="h")
    out.insert(0, "datetime_utc", dt)
    return out


def _parse_rc_timestamp(text: str, default_year: int | None = None) -> pd.Timestamp | pd.NaT:
    """Parse Richardson & Cane ICME table timestamps such as '2003/10/29 0611'."""
    if not isinstance(text, str):
        return pd.NaT
    cleaned = re.sub(r"\([^)]*\)", "", text).strip()
    m = re.search(r"(\d{4})/(\d{2})/(\d{2})\s+(\d{2}):?(\d{2})", cleaned)
    if m:
        y, mo, d, hh, mm = map(int, m.groups())
        return pd.Timestamp(year=y, month=mo, day=d, hour=min(hh, 23), minute=min(mm, 59))
    if default_year is not None:
        m2 = re.search(r"(\d{2})/(\d{2})\s+(\d{2}):?(\d{2})", cleaned)
        if m2:
            mo, d, hh, mm = map(int, m2.groups())
            return pd.Timestamp(year=default_year, month=mo, day=d, hour=min(hh, 23), minute=min(mm, 59))
    return pd.NaT


def _extract_first_float(text: str) -> float:
    """Extract first numeric token from a Richardson & Cane cell (ignoring qualifiers like 'S')."""
    if not isinstance(text, str):
        return np.nan
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else np.nan


def fetch_icme_catalogue(
    out_path: str | Path | None = None,
    url: str = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm",
    timeout: int = 30,
) -> pd.DataFrame:
    """Scrape and normalize the Richardson & Cane near-Earth ICME table to CSV."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    rows: list[dict[str, Any]] = []
    event_idx = 0
    for tr in soup.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(cells) < 3:
            continue
        dist_ts = _parse_rc_timestamp(cells[0])
        if pd.isna(dist_ts):
            continue
        icme_start = _parse_rc_timestamp(cells[1], default_year=dist_ts.year)
        icme_end = _parse_rc_timestamp(cells[2], default_year=dist_ts.year)
        if pd.isna(icme_start) or pd.isna(icme_end):
            continue
        if icme_end < icme_start:
            icme_end = icme_end + pd.DateOffset(years=1)

        event_idx += 1
        # Data rows in Richardson & Cane HTML table expand colspan=2 headers into 18 cells:
        # 11=V_ICME, 12=V_max, 13=B_mean, 15=Dst_min
        v_mean = _extract_first_float(cells[11]) if len(cells) > 11 else np.nan
        v_max = _extract_first_float(cells[12]) if len(cells) > 12 else np.nan
        b_mean = _extract_first_float(cells[13]) if len(cells) > 13 else np.nan
        dst_min = _extract_first_float(cells[15]) if len(cells) > 15 else np.nan

        rows.append(
            {
                "icme_id": f"RC_{event_idx:04d}",
                "disturbance_time": dist_ts,
                "icme_start": icme_start,
                "icme_end": icme_end,
                "duration_hours": round((icme_end - icme_start).total_seconds() / 3600.0, 2),
                "v_mean": v_mean,
                "v_max": v_max,
                "b_mean": b_mean,
                "dst_min": dst_min,
            }
        )

    icme_df = pd.DataFrame(rows)
    dest = Path(out_path) if out_path else CATALOGUES_DIR / "icme_full.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    icme_df.to_csv(dest, index=False)
    return icme_df


def load_catalogue(
    kind: str,
    path: str | Path | None = None,
    allow_missing: bool = True,
) -> pd.DataFrame | None:
    """Load an external reference catalogue ('icme', 'sir', 'shock', 'hss') with UTC timestamps."""
    default_names = {
        "icme": "icme_full.csv",
        "sir": "sir_jian.csv",
        "shock": "shocks_cfa.csv",
        "hss": "hss_grandin.csv",
    }
    if kind not in default_names:
        raise ValueError(f"Unknown catalogue kind '{kind}'. Expected one of {list(default_names)}.")

    target = Path(path) if path else CATALOGUES_DIR / default_names[kind]
    if not target.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Catalogue '{kind}' not found at {target}")

    df = pd.read_csv(target)
    time_cols = [c for c in df.columns if "time" in c.lower() or c.endswith("_start") or c.endswith("_end")]
    for col in time_cols:
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce").dt.tz_localize(None)
    return df
