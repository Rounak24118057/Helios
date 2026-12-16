"""Unsupervised machine learning anomaly detectors for solar wind time series."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from src.features import get_detection_feature_columns
from src.intervals import scores_to_intervals

ML_SCORE_COLS = {
    "isolation_forest": "ml_if_score",
    "lof": "ml_lof_score",
    "ocsvm": "ml_ocsvm_score",
    "gmm": "ml_gmm_score",
    "autoencoder": "ml_ae_score",
}

CORE_REQUIRED_COLS = ["Vsw_kms", "B_nT", "Bz_GSM_nT", "log10_Np", "log10_Tp"]


def _prepare_ml_matrices(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    train_mask: pd.Series | None = None,
    rolling_baseline_hours: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.Series, list[str]]:
    """Prepare scaled feature matrices (X_train, X_all, valid_mask, used_cols) without leakage."""
    cols = feature_cols or get_detection_feature_columns(df, include_rolling=True)
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise ValueError("No valid ML feature columns found.")

    req = [c for c in CORE_REQUIRED_COLS if c in df.columns]
    valid_mask = df[req].notna().all(axis=1) if req else df[cols].notna().all(axis=1)
    fit_mask = valid_mask & train_mask if train_mask is not None else valid_mask

    if not fit_mask.any():
        raise ValueError("No valid training rows available for ML anomaly detection.")

    feat_df = df.loc[valid_mask, cols].astype(float)
    if rolling_baseline_hours is not None and rolling_baseline_hours > 1:
        roll_med = feat_df.rolling(
            window=rolling_baseline_hours,
            min_periods=max(24, rolling_baseline_hours // 4),
            center=False,
        ).median()
        feat_df = feat_df - roll_med.fillna(feat_df.median())

    train_sub_mask = fit_mask.loc[valid_mask].to_numpy(dtype=bool)
    raw_all = feat_df.to_numpy(dtype=float)
    raw_train = raw_all[train_sub_mask]

    imputer = SimpleImputer(strategy="median")
    raw_train_imp = imputer.fit_transform(raw_train)
    raw_all_imp = imputer.transform(raw_all)

    scaler = RobustScaler()
    X_train = scaler.fit_transform(raw_train_imp)
    X_all = scaler.transform(raw_all_imp)

    # Clip extreme standardized values lightly only during training stability? No—preserve extremes!
    return X_train, X_all, valid_mask, cols


def _subsample_rows(X: np.ndarray, max_samples: int, random_state: int = 42) -> np.ndarray:
    """Uniformly subsample rows without replacement when len(X) > max_samples."""
    if len(X) <= max_samples:
        return X
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=max_samples, replace=False)
    return X[idx]


def fit_score_isolation_forest(
    X_train: np.ndarray,
    X_all: np.ndarray,
    contamination: float = 0.03,
    n_estimators: int = 200,
    random_state: int = 42,
) -> np.ndarray:
    """Fit Isolation Forest and return anomaly scores (higher = more anomalous)."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return -model.decision_function(X_all)


def fit_score_lof(
    X_train: np.ndarray,
    X_all: np.ndarray,
    n_neighbors: int = 35,
    contamination: float = 0.03,
    max_train_samples: int = 50000,
    random_state: int = 42,
) -> np.ndarray:
    """Fit novelty Local Outlier Factor and return anomaly scores (higher = more anomalous)."""
    X_fit = _subsample_rows(X_train, max_samples=max_train_samples, random_state=random_state)
    model = LocalOutlierFactor(
        n_neighbors=min(n_neighbors, max(5, len(X_fit) - 1)),
        contamination=contamination,
        novelty=True,
        n_jobs=-1,
    )
    model.fit(X_fit)
    return -model.decision_function(X_all)


def fit_score_ocsvm(
    X_train: np.ndarray,
    X_all: np.ndarray,
    nu: float = 0.03,
    gamma: str | float = "scale",
    max_train_samples: int = 15000,
    random_state: int = 42,
) -> np.ndarray:
    """Fit subsampled RBF One-Class SVM and return anomaly scores (higher = more anomalous)."""
    X_fit = _subsample_rows(X_train, max_samples=max_train_samples, random_state=random_state)
    model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
    model.fit(X_fit)
    return -model.decision_function(X_all)


def fit_score_gmm(
    X_train: np.ndarray,
    X_all: np.ndarray,
    n_components: int = 5,
    max_train_samples: int = 50000,
    random_state: int = 42,
) -> np.ndarray:
    """Fit Gaussian Mixture Model and return negative log-likelihood as anomaly score."""
    X_fit = _subsample_rows(X_train, max_samples=max_train_samples, random_state=random_state)
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-4,
        random_state=random_state,
    )
    model.fit(X_fit)
    return -model.score_samples(X_all)


def fit_score_autoencoder(
    X_train: np.ndarray,
    X_all: np.ndarray,
    hidden_layer_sizes: tuple[int, ...] = (16, 6, 16),
    max_iter: int = 60,
    max_train_samples: int = 60000,
    random_state: int = 42,
) -> np.ndarray:
    """Fit an MLP bottleneck autoencoder and return per-hour reconstruction MSE."""
    X_fit = _subsample_rows(X_train, max_samples=max_train_samples, random_state=random_state)
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        max_iter=max_iter,
        early_stopping=(len(X_fit) >= 50),
        validation_fraction=0.1,
        random_state=random_state,
    )
    model.fit(X_fit, X_fit)
    recon = model.predict(X_all)
    return np.mean(np.square(X_all - recon), axis=1)


def compute_ml_scores(
    df: pd.DataFrame,
    train_mask: pd.Series | None = None,
    feature_cols: list[str] | None = None,
    models: tuple[str, ...] = ("isolation_forest", "lof", "ocsvm", "gmm", "autoencoder"),
    contamination: float = 0.03,
    rolling_baseline_hours: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit selected unsupervised ML detectors on train_mask and return aligned hourly scores."""
    X_train, X_all, valid_mask, _ = _prepare_ml_matrices(
        df=df,
        feature_cols=feature_cols,
        train_mask=train_mask,
        rolling_baseline_hours=rolling_baseline_hours,
    )

    out = pd.DataFrame(index=df.index)
    for model_name in models:
        if model_name not in ML_SCORE_COLS:
            raise ValueError(f"Unknown ML model '{model_name}'. Choose from {list(ML_SCORE_COLS)}.")
        col_name = ML_SCORE_COLS[model_name]

        if model_name == "isolation_forest":
            raw_scores = fit_score_isolation_forest(
                X_train, X_all, contamination=contamination, random_state=random_state
            )
        elif model_name == "lof":
            raw_scores = fit_score_lof(
                X_train, X_all, contamination=contamination, random_state=random_state
            )
        elif model_name == "ocsvm":
            raw_scores = fit_score_ocsvm(
                X_train, X_all, nu=contamination, random_state=random_state
            )
        elif model_name == "gmm":
            raw_scores = fit_score_gmm(X_train, X_all, random_state=random_state)
        else:
            raw_scores = fit_score_autoencoder(X_train, X_all, random_state=random_state)

        series = pd.Series(np.nan, index=df.index, dtype=float, name=col_name)
        series.loc[valid_mask] = raw_scores
        out[col_name] = series

    return out


def threshold_from_contamination(
    scores: pd.Series,
    train_mask: pd.Series | None = None,
    contamination: float = 0.03,
    low_contamination: float = 0.05,
) -> tuple[float, float]:
    """Derive quantile-based hysteresis thresholds from training scores (scale/offset invariant)."""
    ref = scores[train_mask] if train_mask is not None else scores
    valid = ref.dropna()
    if valid.empty:
        raise ValueError("Cannot derive contamination threshold from empty score series.")
    hi_q = float(np.clip(1.0 - contamination, 0.5, 0.999))
    lo_q = float(np.clip(1.0 - max(low_contamination, contamination), 0.4, hi_q))
    high_thresh = float(np.nanquantile(valid, hi_q))
    low_thresh = float(np.nanquantile(valid, lo_q))
    return high_thresh, low_thresh


def detect_ml(
    df: pd.DataFrame,
    scores: pd.Series | None = None,
    method: str = "isolation_forest",
    train_mask: pd.Series | None = None,
    contamination: float = 0.03,
    low_contamination: float = 0.05,
    max_gap_hours: int = 2,
    min_duration_hours: int = 4,
    feature_cols: list[str] | None = None,
    rolling_baseline_hours: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Run ML anomaly detection and return (intervals_df, flagged_mask, scores_series)."""
    if scores is None:
        score_df = compute_ml_scores(
            df=df,
            train_mask=train_mask,
            feature_cols=feature_cols,
            models=(method,),
            contamination=contamination,
            rolling_baseline_hours=rolling_baseline_hours,
            random_state=random_state,
        )
        scores_series = score_df[ML_SCORE_COLS[method]]
    else:
        scores_series = scores

    high_thresh, low_thresh = threshold_from_contamination(
        scores_series,
        train_mask=train_mask,
        contamination=contamination,
        low_contamination=low_contamination,
    )
    intervals_df, flagged_mask = scores_to_intervals(
        df=df,
        scores=scores_series,
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        max_gap_hours=max_gap_hours,
        min_duration_hours=min_duration_hours,
        method_name=f"ml_{method}",
    )
    return intervals_df, flagged_mask, scores_series


def contamination_sensitivity(
    df: pd.DataFrame,
    scores: pd.Series,
    train_mask: pd.Series | None = None,
    contaminations: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
    max_gap_hours: int = 2,
    min_duration_hours: int = 4,
    method_name: str = "ml",
) -> pd.DataFrame:
    """Evaluate interval count, flagged fraction, and mean duration across contamination levels."""
    rows: list[dict[str, Any]] = []
    n_valid = int(scores.notna().sum())

    for c in contaminations:
        low_c = min(0.20, c * 1.6)
        hi_t, lo_t = threshold_from_contamination(
            scores, train_mask=train_mask, contamination=c, low_contamination=low_c
        )
        iv_df, mask = scores_to_intervals(
            df=df,
            scores=scores,
            high_thresh=hi_t,
            low_thresh=lo_t,
            max_gap_hours=max_gap_hours,
            min_duration_hours=min_duration_hours,
            method_name=method_name,
        )
        rows.append(
            {
                "contamination": c,
                "high_thresh": hi_t,
                "low_thresh": lo_t,
                "n_intervals": len(iv_df),
                "flagged_hours": int(mask.sum()),
                "flagged_pct": round(100.0 * mask.sum() / max(n_valid, 1), 3),
                "median_duration_h": float(iv_df["duration_hours"].median()) if not iv_df.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)
