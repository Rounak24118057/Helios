"""Physical derived quantities and rolling context features for solar wind data.

Note: Dst_nT is deliberately excluded from all detection feature sets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Physical constants in SI-to-nPa unit conversions
PROTON_MASS_KG = 1.67262192369e-27
BOLTZMANN_J_K = 1.380649e-23
MU0_H_M = 4.0 * np.pi * 1e-7

# Unit-converted factors:
# Pdyn [nPa] = m_p * (Np * 1e6 m^-3) * (V * 1e3 m/s)^2 * 1e9 = 1.6726e-6 * Np * V^2
PDYN_COEFF = PROTON_MASS_KG * 1e21
# Pth,p [nPa] = (Np * 1e6) * k_B * Tp * 1e9 = 1.380649e-8 * Np * Tp
PTH_COEFF = BOLTZMANN_J_K * 1e15
# Pmag [nPa] = (B * 1e-9)^2 / (2 * mu_0) * 1e9 = B^2 / (2 * mu_0 * 1e9) ≈ 3.97887e-4 * B^2
PMAG_COEFF = 1e-9 / (2.0 * MU0_H_M)

NON_FEATURE_COLS = {
    "datetime_utc",
    "year",
    "doy",
    "hour",
    "Dst_nT",
    "any_sw_interpolated",
    "B_nT_interpolated",
    "Bz_GSM_nT_interpolated",
    "Tp_K_interpolated",
    "Np_cm3_interpolated",
    "Vsw_kms_interpolated",
}


def expected_proton_temperature(vsw_kms: pd.Series) -> pd.Series:
    """Compute Lopez (1987) / Richardson & Cane expected proton temperature T_exp in Kelvin.

    For Vsw < 500 km/s:  T_exp = (0.031 * Vsw - 5.1)^2 * 1e3 K
    For Vsw >= 500 km/s: T_exp = (0.51 * Vsw - 142.0) * 1e3 K
    """
    v = vsw_kms.astype(float)
    low_branch = np.square(np.maximum(0.031 * v - 5.1, 0.5)) * 1e3
    high_branch = np.maximum(0.51 * v - 142.0, 1.0) * 1e3
    texp = np.where(v < 500.0, low_branch, high_branch)
    return pd.Series(np.where(v.notna(), texp, np.nan), index=vsw_kms.index, name="Texp_K")


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add log transforms, pressures, plasma beta, Tp/Texp, electric field, and 1h derivatives."""
    out = df.copy()

    v = out["Vsw_kms"].astype(float)
    np_cm3 = out["Np_cm3"].astype(float)
    tp = out["Tp_K"].astype(float)
    b = out["B_nT"].astype(float)
    bz = out["Bz_GSM_nT"].astype(float)

    # Log10 transforms for right-skewed positive plasma quantities
    out["log10_Np"] = np.where(np_cm3 > 0, np.log10(np_cm3), np.nan)
    out["log10_Tp"] = np.where(tp > 0, np.log10(tp), np.nan)

    # Pressures (nPa)
    out["Pdyn_nPa"] = PDYN_COEFF * np_cm3 * np.square(v)
    out["Pth_nPa"] = PTH_COEFF * np_cm3 * tp
    out["Pmag_nPa"] = PMAG_COEFF * np.square(b)
    out["Pt_nPa"] = out["Pth_nPa"] + out["Pmag_nPa"]

    # Proton plasma beta
    out["beta_p"] = np.where(out["Pmag_nPa"] > 0, out["Pth_nPa"] / out["Pmag_nPa"], np.nan)
    out["log10_beta_p"] = np.where(out["beta_p"] > 0, np.log10(out["beta_p"]), np.nan)

    # Expected temperature & cold-plasma ICME ratio
    out["Texp_K"] = expected_proton_temperature(v)
    out["Tp_Texp_ratio"] = np.where(out["Texp_K"] > 0, tp / out["Texp_K"], np.nan)
    out["log10_Tp_Texp"] = np.where(out["Tp_Texp_ratio"] > 0, np.log10(out["Tp_Texp_ratio"]), np.nan)

    # Dawn-dusk solar wind electric field proxy Ey = -V * Bz * 1e-3 (mV/m)
    out["Ey_mVm"] = -v * bz * 1e-3
    out["Bz_south_nT"] = np.maximum(-bz, 0.0)

    # Causal 1-hour backward differences (sharp leading-edge shock / sheath indicators)
    out["dV_dt"] = v.diff()
    out["dB_dt"] = b.diff()
    out["dNp_dt"] = np_cm3.diff()
    out["dTp_dt"] = tp.diff()
    out["dBz_dt"] = bz.diff()

    out["abs_dV_dt"] = out["dV_dt"].abs()
    out["abs_dB_dt"] = out["dB_dt"].abs()
    out["abs_dNp_dt"] = out["dNp_dt"].abs()

    return out


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (3, 6, 12),
    cols: tuple[str, ...] = ("Vsw_kms", "B_nT", "Bz_GSM_nT", "log10_Np", "log10_Tp"),
) -> pd.DataFrame:
    """Add causal rolling mean, std, min, and max context features over specified hour windows."""
    out = df.copy()
    available = [c for c in cols if c in out.columns]
    new_cols: dict[str, pd.Series] = {}

    for w in windows:
        min_p = max(1, w // 2)
        for col in available:
            roll = out[col].rolling(window=w, min_periods=min_p)
            new_cols[f"{col}_roll{w}h_mean"] = roll.mean()
            new_cols[f"{col}_roll{w}h_std"] = roll.std().fillna(0.0)
            new_cols[f"{col}_roll{w}h_min"] = roll.min()
            new_cols[f"{col}_roll{w}h_max"] = roll.max()

    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def build_feature_table(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (3, 6, 12),
) -> pd.DataFrame:
    """Build complete physical and rolling context feature DataFrame."""
    with_phys = add_physical_features(df)
    return add_rolling_features(with_phys, windows=windows)


def get_detection_feature_columns(
    df: pd.DataFrame,
    include_rolling: bool = True,
) -> list[str]:
    """Return numeric feature column names for Stage 1 detectors, strictly excluding Dst_nT."""
    base_features = [
        "Vsw_kms",
        "B_nT",
        "Bz_GSM_nT",
        "log10_Np",
        "log10_Tp",
        "Pdyn_nPa",
        "Pt_nPa",
        "log10_beta_p",
        "log10_Tp_Texp",
        "Ey_mVm",
        "dV_dt",
        "dB_dt",
        "dNp_dt",
        "abs_dV_dt",
        "abs_dB_dt",
        "abs_dNp_dt",
    ]
    selected = [c for c in base_features if c in df.columns]

    if include_rolling:
        roll_cols = [
            c for c in df.columns
            if "_roll" in c and c not in NON_FEATURE_COLS and "Dst" not in c
        ]
        selected.extend(roll_cols)

    return [c for c in selected if c not in NON_FEATURE_COLS and "Dst" not in c]
