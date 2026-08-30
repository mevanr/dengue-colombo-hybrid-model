

# -*- coding: utf-8 -*-

"""
Hybrid Mechanistic-Machine Learning Framework for Dengue Dynamics in Urban Sri Lanka
===================================================================================

Reference: Dissanayake, S., Rajakaruna, M.A., Sriprathapan, K., Rajakaruna, R.S., 
           Rajakaruna, H., de Silva, W.A.P.P., Rajakaruna, H. (2026). Hybridizing mechanistic 
           epidemiology with machine learning to understand dengue dynamics in 
           urban Sri Lanka.

Model Components:
- SEIRS-SEI mechanistic model with climate forcing and gravity-based commuter coupling
- Multiple imputation for missing entomological indices (2015-2022)
- MAP parameter estimation with informative priors
- ML residual correction (Random Forest/XGBoost) with walk-forward validation
- Growth rate decomposition (local vs importation)
- Counterfactual intervention scenarios (40% and 80% intensity)

Author: M.A. Rajakaruna
"""

import os
import warnings
import shutil
import gc
import errno
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import spearmanr, pearsonr, linregress

from scipy.optimize import minimize
from scipy.stats import nbinom
from scipy.ndimage import gaussian_filter
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

# Set global font sizes for publication-ready plots
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 9.5,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "figure.titlesize": 15,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
})

warnings.filterwarnings("ignore")

# ---------------------------
# Optional XGBoost
# ---------------------------
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Data paths
    "DATA_PATH": r"D:/Dengue_Github_Repository/data_dengu_2015_2025_FINAL_Imputed.csv",
    "OUT_DIR": r"D:/Dengue_Github_Repository/FINAL_POLICY_GRADE_HYBRID_OUTPUT_FIXED_Final_01Aug2026",
    
    # Temporal splits
    "TRAIN_END": "2020-8-01",
    "VAL_END": "2023-12-01",

    # Model settings
    "DT": 1.0,
    "N_STARTS": 1, #100
    "MAXITER": 6000,
    "N_BOOT": 0,
    "BOOT_SEED": 42,

    # Human immunity waning
    "USE_WANING": True,
    "OMEGA_H_INIT": 0.03,

    # Vertical (transovarial) transmission probability
    "VT_PROB": 0.01,

    # ML settings
    "LAG_MAX":  6, # 6 [3, 6] # 4 [],
    "ROLL_WINDOWS": [],

    # Output
    "SAVE_FIGS": True,
    "FIG_DPI": 300,
    "SAVE_VECTOR_FIGS": True,
    "SAVE_SVG_FIGS": False,
    "SHOW_FIGS": True,
    "MIN_FREE_SPACE_MB_FOR_FIGURE": 200,
    "FAIL_ON_FIGURE_SAVE_ERROR": False,

    # Low-disk protection. If the configured output drive has less than this
    # amount of free space, all outputs are redirected to a folder under the
    # current Windows user's Documents directory (normally on C:).
    "AUTO_FALLBACK_OUTPUT_DIR": True,
    "MIN_FREE_SPACE_MB_FOR_OUTPUT_DIR": 500,
    "FALLBACK_OUTPUT_SUBDIR": "Dengue_Hybrid_Output_Oct2025_Jul2026",

    # Evaluation mode
    "WALK_FORWARD_EVAL": True,

    # Unified 12-month hybrid forecast settings
    "FORECAST_MONTHS": 12,
    "FORECAST_BOOTSTRAPS": 200,
    "FORECAST_LOG_SD": 0.25,
    "FORECAST_SEED": 2026,

    # MAP regularization
    "USE_MAP_PRIORS": True,
    "MAP_WEIGHT": 1.0,

    # Revised Priors
    "PRIOR_LOGN": {
        "sigma_h": {"mu": 4.461, "sd": 0.5},
        "gamma_h": {"mu": 0.918, "sd": 0.4},
        "omega_h": {"mu": 0.0249, "sd": 0.5},
        "k": {"mu": 4.763, "sd": 0.6},
        "m0": {"mu": 0.217, "sd": 0.6},
        "eta": {"mu": 0.212, "sd": 0.8},
        "scale_factor": {"mu": 5.370, "sd": 0.5},
    },

    "PRIOR_LOGITN": {
        "rho": {"mu": 0.853, "sd": 0.8},
        "b_mh": {"mu": 0.00556, "sd": 1.0},
        "b_hm": {"mu": 0.170, "sd": 0.8},
    },

    # Intervention start date
    "INTERVENTION_START": "2025-11-01",

    # Gravity commuter model settings
    "COMMUTER_POOL": 1.5e6,
    "VIS_HOURS_IN_CMC": 4.0,
    "MOSQ_ACTIVE_HOURS": 12.0,
    "TAU_INF_DAYS": 7.0,
    "GRAVITY_BETA": 1.5,
    "AREA_DIST_KM": {1: 10.0, 2: 25.0, 3: 70.0},
}

# ============================================================================
# REVISED BOUNDS
# ============================================================================
PARAM_NAMES = ["b_mh", "b_hm", "eta", "rho", "sigma_h", "gamma_h", "m0", "k", "omega_h", "scale_factor"]

BOUNDS = [
    (-10, 0),          # b_mh_logit
    (-6, 3),           # b_hm_logit
    (-4, 0.5),         # log_eta
    (-2, 4.5),         # rho_logit
    (-1, 4),           # log_sigma_h
    (-3, 2.5),         # log_gamma_h
    (-5, 2),           # log_m0
    (-1, 4),           # log_k
    (-6, 0),           # log_omega_h
    (-1, 4),           # log_scale_factor
]


# ============================================================================
# FIXED EXTERNAL OBSERVATIONS
# ============================================================================

# Canonical external observations. October 2025 is read from the main dataset;
OBSERVED_NOV2025_JUL2026 = {
    "2025-11-01": 321,  # November 2025 CMC cases
    "2025-12-01": 468,  # December 2025 CMC cases
    "2026-01-01": 591,
    "2026-02-01": 371,
    "2026-03-01": 313,
    "2026-04-01": 234,
    "2026-05-01": 268,
    "2026-06-01": 620,
    "2026-07-01": 937,
}


EXTERNAL_VALIDATION_START = pd.Timestamp("2025-10-01")
EXTERNAL_VALIDATION_END = pd.Timestamp("2026-07-01")
EXTERNAL_VALIDATION_LABEL = "Oct 2025-Jul 2026"

OBSERVED_2026 = {
    date: value
    for date, value in OBSERVED_NOV2025_JUL2026.items()
    if pd.Timestamp(date).year == 2026 and np.isfinite(value)
}

MODEL_SPECS = [
    ("Mechanistic", "mech_mean_cases", "#2E7D32"),
    ("Hybrid", "hybrid_cases", "#1565C0"),
    ("Pure ML", "pureML_cases", "#EF6C00"),
]

MODEL_COLOR = {name: color for name, _col, color in MODEL_SPECS}
OBSERVED_COLOR = "#212121"
EXTERNAL_2026_COLOR = "#C62828"
OBSERVED_NOV2025_COLOR = "#D32F2F"  # Red for Oct 2025-Jul 2026 observations

# ============================================================================
# UTILITIES
# ============================================================================

def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def logit(p: float) -> float:
    p = np.clip(float(p), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))

def inv_logit(z: float) -> float:
    z = float(z)
    return 1.0 / (1.0 + np.exp(-z))

def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.maximum(y_true, 1.0)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[Dict]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) < 2:
        return None
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_%": safe_mape(y_true, y_pred),
    }

def _free_disk_space_mb(folder: Path) -> float:
    try:
        return float(shutil.disk_usage(str(folder)).free / (1024.0 ** 2))
    except Exception:
        return float("inf")

def _is_no_space_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, OSError)
        and (getattr(exc, "errno", None) == errno.ENOSPC
             or getattr(exc, "winerror", None) == 112
             or "No space left on device" in str(exc)
             or "There is not enough space on the disk" in str(exc))
    )

def resolve_output_directory(configured_path) -> Path:
    """Choose an output folder with enough free space for figures and tables.

    The configured output directory is retained when it has adequate free space.
    When it does not, outputs are redirected to the current user's Documents
    directory. This prevents a nearly full data drive from silently suppressing
    every publication-resolution figure.
    """
    configured = Path(configured_path).expanduser()
    configured.mkdir(parents=True, exist_ok=True)

    required_mb = float(CONFIG.get("MIN_FREE_SPACE_MB_FOR_OUTPUT_DIR", 500))
    configured_free = _free_disk_space_mb(configured)

    if (not CONFIG.get("AUTO_FALLBACK_OUTPUT_DIR", True)
            or configured_free >= required_mb):
        return configured

    fallback = (
        Path.home()
        / "Documents"
        / str(CONFIG.get(
            "FALLBACK_OUTPUT_SUBDIR",
            "Dengue_Hybrid_Output_Oct2025_Jul2026",
        ))
    )
    fallback.mkdir(parents=True, exist_ok=True)
    fallback_free = _free_disk_space_mb(fallback)

    print(
        f"WARNING: configured output folder has only {configured_free:.1f} MiB free; "
        f"at least {required_mb:.0f} MiB is required for the complete figure set."
    )
    print(f"Redirecting all outputs to: {fallback}")
    print(f"Free space in fallback location: {fallback_free:.1f} MiB")

    if fallback_free < required_mb:
        print(
            "WARNING: the fallback drive is also low on space. CSV files will "
            "still be attempted, but high-resolution figures may be skipped."
        )
    return fallback

def savefig(path: Path, fig=None) -> None:
    if not CONFIG.get("SAVE_FIGS", True):
        return

    fig = plt.gcf() if fig is None else fig
    path = Path(path)
    stem = path.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    free_mb = _free_disk_space_mb(stem.parent)
    reserve_mb = float(CONFIG.get("MIN_FREE_SPACE_MB_FOR_FIGURE", 200))
    if free_mb < reserve_mb:
        print(f"WARNING: skipped figure '{stem.name}' because only {free_mb:.1f} MiB is free.")
        return

    save_errors = []

    if CONFIG.get("SAVE_VECTOR_FIGS", True):
        pdf_path = stem.with_suffix(".pdf")
        try:
            fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        except Exception as exc:
            save_errors.append((pdf_path, exc))
            print(f"WARNING: could not save {pdf_path.name}: {exc}")

    png_path = stem.with_suffix(".png")
    requested_dpi = int(CONFIG.get("FIG_DPI", 300))
    try:
        fig.savefig(png_path, dpi=requested_dpi, bbox_inches="tight", facecolor="white", pil_kwargs={"compress_level": 9})
    except Exception as exc:
        if _is_no_space_error(exc):
            fallback_dpi = max(150, requested_dpi // 2)
            print(f"WARNING: disk space exhausted. Retrying at {fallback_dpi} dpi.")
            try:
                if png_path.exists():
                    png_path.unlink()
                gc.collect()
                if _free_disk_space_mb(stem.parent) >= 25.0:
                    fig.savefig(png_path, dpi=fallback_dpi, bbox_inches="tight", facecolor="white", pil_kwargs={"compress_level": 9})
                else:
                    raise OSError(errno.ENOSPC, "Insufficient free space for fallback PNG")
            except Exception as fallback_exc:
                save_errors.append((png_path, fallback_exc))
                print(f"WARNING: skipped PNG {png_path.name}; free disk space is insufficient.")
        else:
            save_errors.append((png_path, exc))
            print(f"WARNING: could not save {png_path.name}: {exc}")

    if CONFIG.get("SAVE_SVG_FIGS", False):
        svg_path = stem.with_suffix(".svg")
        try:
            fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
        except Exception as exc:
            save_errors.append((svg_path, exc))
            print(f"WARNING: could not save {svg_path.name}: {exc}")

    gc.collect()
    if save_errors and CONFIG.get("FAIL_ON_FIGURE_SAVE_ERROR", False):
        first_path, first_exc = save_errors[0]
        raise RuntimeError(f"Figure saving failed for {first_path}") from first_exc

def show_or_close(fig=None) -> None:
    fig = plt.gcf() if fig is None else fig
    if CONFIG.get("SHOW_FIGS", True):
        plt.show()
    else:
        plt.close(fig)

def finalize_figure(fig, outpath: Path, tight: bool = True) -> None:
    if tight:
        try:
            fig.tight_layout()
        except Exception:
            pass
    savefig(outpath, fig=fig)
    show_or_close(fig)
    plt.close(fig)

def style_publication_axis(ax, title=None, xlabel=None, ylabel=None, grid_axis=None):
    """Apply a restrained journal-style axis format without grid."""
    if title:
        ax.set_title(title, loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(False)
    ax.set_axisbelow(True)

def wrap_label(text: str, width: int = 24) -> str:
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        trial = word if not current else current + " " + word
        if len(trial) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)

def fill_with_medians(X: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    X2 = X.copy()
    for c in X2.columns:
        if X2[c].dtype.kind in "if":
            X2[c] = X2[c].fillna(float(med.get(c, 0.0)))
    return X2

def series_growth_rate(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    g = np.zeros_like(x, dtype=float)
    for t in range(1, len(x)):
        prev = max(x[t - 1], 1e-6)
        g[t] = (x[t] - x[t - 1]) / prev
    return g

def build_future(df: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])

    seasonal_cols = [
        "RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex",
        "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3",
        "import_pressure",
    ]
    seasonal_cols = [c for c in seasonal_cols if c in d.columns]
    monthly = d.groupby("Month")[seasonal_cols].mean(numeric_only=True)

    carry_cols = ["Pop_CMC", "Pop_Area_1", "Pop_Area_2", "Pop_Area_3"]
    carry_cols = [c for c in carry_cols if c in d.columns]

    model_output_cols = [
        "Dengue", "mech_mean_cases", "hybrid_cases", "pureML_cases",
        "foi_local", "foi_total", "import_seed", "import_seed_rate",
        "growth_rate", "growth_rate_local_contrib", "growth_rate_import_contrib",
        "vector_pressure_frac", "import_pressure_frac",
        "resid_mechanistic", "resid_hybrid", "resid_pureML",
    ]

    last = d.iloc[-1].copy()
    last_date = pd.Timestamp(last["date"])
    future_rows = []

    for step in range(1, int(months) + 1):
        future_date = last_date + pd.DateOffset(months=step)
        m = int(future_date.month)
        row = last.copy()
        row["date"] = pd.Timestamp(future_date.year, future_date.month, 1)
        row["Year"] = int(future_date.year)
        row["Month"] = m

        for c in seasonal_cols:
            if m in monthly.index and np.isfinite(monthly.loc[m, c]):
                row[c] = float(monthly.loc[m, c])

        for c in carry_cols:
            row[c] = float(last[c]) if np.isfinite(last[c]) else np.nan

        for c in model_output_cols:
            if c in row.index:
                row[c] = np.nan

        future_rows.append(row)

    fut = pd.DataFrame(future_rows).reset_index(drop=True)

    if "import_pressure" in fut.columns:
        combined_imp = pd.concat([
            pd.to_numeric(d["import_pressure"], errors="coerce"),
            pd.to_numeric(fut["import_pressure"], errors="coerce"),
        ], ignore_index=True)
        lag = combined_imp.shift(1).fillna(0.0)
        fut["import_pressure_lag1"] = lag.iloc[len(d):].to_numpy(dtype=float)

    return fut

# ============================================================================
# KEY FUNCTION: Build observed overlay for Nov 2025 onwards
# ============================================================================

def build_observed_overlay(df_source: pd.DataFrame,
                           start=EXTERNAL_VALIDATION_START,
                           end=EXTERNAL_VALIDATION_END,
                           warn_missing: bool = True) -> pd.DataFrame:
    """
    Assemble observed cases for the canonical October 2025-July 2026 external-validation window.
    This function is called by ALL plotting functions to ensure consistency.
    
    External values overwrite dataframe values only when the external value is finite.
    Missing values are never imputed or guessed.
    """
    start = pd.to_datetime(start)
    end = pd.to_datetime(end)

    d = df_source.copy()
    d["date"] = pd.to_datetime(d["date"])
    
    # Get observed cases from dataframe if available
    if "Dengue" in d.columns:
        hist = d.loc[
            (d["date"] >= start) & (d["date"] <= end),
            ["date", "Dengue"],
        ].rename(columns={"Dengue": "observed_cases"})
        hist["observed_cases"] = pd.to_numeric(hist["observed_cases"], errors="coerce")
        hist = hist.dropna(subset=["observed_cases"])
    else:
        hist = pd.DataFrame(columns=["date", "observed_cases"])

    # Get manual observations from the dictionary
    manual = pd.DataFrame({
        "date": pd.to_datetime(list(OBSERVED_NOV2025_JUL2026.keys())),
        "observed_cases": pd.to_numeric(
            pd.Series(list(OBSERVED_NOV2025_JUL2026.values())), errors="coerce"
        ),
    }).dropna(subset=["observed_cases"])

    # Combine, keeping manual values (they override dataframe values)
    observed = (
        pd.concat([hist, manual], ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")  # keep last = manual values
        .sort_values("date")
    )
    observed = observed[
        (observed["date"] >= start) & (observed["date"] <= end)
    ].reset_index(drop=True)

    expected_dates = pd.date_range(start=start, end=end, freq="MS")
    missing = expected_dates.difference(pd.DatetimeIndex(observed["date"]))
    if warn_missing and len(missing) > 0:
        print(
            "WARNING: observed case values are missing for: "
            + ", ".join(d.strftime("%b %Y") for d in missing)
            + ". Add them to OBSERVED_NOV2025_JUL2026 to display all months."
        )
    return observed


# ============================================================================
# CORRELATION MATRIX (SPEARMAN)
# ============================================================================

def create_lagged_variables(df: pd.DataFrame, lag_max: int = 2) -> pd.DataFrame:
    df_lagged = df.copy()
    
    for lag in range(1, lag_max + 1):
        df_lagged[f'Cases_lag_{lag}'] = df_lagged['Dengue'].shift(lag)
    
    climate_vars = ['RainFall', 'Tem', 'RelHumid', 'PrIndex', 'CnIndex']
    for var in climate_vars:
        if var in df_lagged.columns:
            for lag in range(1, lag_max + 1):
                df_lagged[f'{var}_lag_{lag}'] = df_lagged[var].shift(lag)
    
    if 'import_pressure' in df_lagged.columns:
        df_lagged['import_pressure_lag_1'] = df_lagged['import_pressure'].shift(1)
    
    return df_lagged

def plot_correlation_matrix(df: pd.DataFrame, out_dir: Path, lag_max: int = 2) -> None:
    df_lagged = create_lagged_variables(df, lag_max)
    
    variables = [
        'Dengue', 'Cases_lag_1', 'Cases_lag_2',
        'import_pressure', 'import_pressure_lag_1',
        'RainFall', 'RainFall_lag_1', 'RainFall_lag_2',
        'Tem', 'Tem_lag_1', 'Tem_lag_2',
        'RelHumid', 'RelHumid_lag_1', 'RelHumid_lag_2',
        'PrIndex', 'PrIndex_lag_1', 'PrIndex_lag_2',
        'CnIndex', 'CnIndex_lag_1', 'CnIndex_lag_2'
    ]
    
    variables = [v for v in variables if v in df_lagged.columns]
    n_vars = len(variables)
    print(f"\nCalculating Spearman correlation matrix for {n_vars} variables...")
    
    corr_matrix = np.zeros((n_vars, n_vars))
    
    for i in range(n_vars):
        for j in range(n_vars):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                valid_mask = df_lagged[variables[i]].notna() & df_lagged[variables[j]].notna()
                x = df_lagged.loc[valid_mask, variables[i]].values
                y = df_lagged.loc[valid_mask, variables[j]].values
                
                if len(x) > 2:
                    corr, _ = spearmanr(x, y)
                    corr_matrix[i, j] = corr
                else:
                    corr_matrix[i, j] = np.nan
    
    fig, ax = plt.subplots(figsize=(14, 12))
    cmap = plt.cm.RdYlBu_r
    im = ax.imshow(corr_matrix, cmap=cmap, aspect='auto', vmin=-1, vmax=1, interpolation='nearest')
    
    ax.set_title(f'Spearman Correlation Matrix (max lag = {lag_max})', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(range(n_vars))
    ax.set_yticks(range(n_vars))
    ax.set_xticklabels(variables, rotation=90, ha='center', fontsize=9)
    ax.set_yticklabels(variables, fontsize=9)
    
    for i in range(n_vars):
        for j in range(n_vars):
            if not np.isnan(corr_matrix[i, j]):
                text_color = 'white' if abs(corr_matrix[i, j]) > 0.6 else 'black'
                ax.text(j, i, f'{corr_matrix[i, j]:.2f}', ha='center', va='center', fontsize=7, color=text_color)
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Spearman's Correlation Coefficient", fontsize=12)
    
    plt.tight_layout()
    savefig(out_dir / "spearman_correlation_matrix.png")
    plt.show()
    
    corr_df = pd.DataFrame(corr_matrix, index=variables, columns=variables)
    corr_df.to_csv(out_dir / "correlation_matrix_spearman.csv")
    print(f"✓ Saved correlation matrix: {out_dir / 'correlation_matrix_spearman.csv'}")


# ============================================================================
# PRIORS (MAP)
# ============================================================================

def nll_lognormal(x: float, mu: float, sd: float) -> float:
    x = max(float(x), 1e-12)
    z = (np.log(x) - np.log(mu)) / max(sd, 1e-12)
    return 0.5 * z * z + np.log(x)

def nll_logitnormal(p: float, mu: float, sd: float) -> float:
    p = np.clip(float(p), 1e-12, 1 - 1e-12)
    z = (logit(p) - logit(mu)) / max(sd, 1e-12)
    return 0.5 * z * z - np.log(np.clip(p * (1 - p), 1e-12, None))

def map_penalty(theta_nat: np.ndarray) -> float:
    if not CONFIG.get("USE_MAP_PRIORS", False):
        return 0.0
    b_mh, b_hm, eta, rho, sigma_h, gamma_h, m0, k, omega_h, scale_factor = theta_nat
    pen = 0.0

    pri_logn = CONFIG["PRIOR_LOGN"]
    pen += nll_lognormal(sigma_h, pri_logn["sigma_h"]["mu"], pri_logn["sigma_h"]["sd"])
    pen += nll_lognormal(gamma_h, pri_logn["gamma_h"]["mu"], pri_logn["gamma_h"]["sd"])
    pen += nll_lognormal(omega_h, pri_logn["omega_h"]["mu"], pri_logn["omega_h"]["sd"])
    pen += nll_lognormal(k, pri_logn["k"]["mu"], pri_logn["k"]["sd"])
    pen += nll_lognormal(m0, pri_logn["m0"]["mu"], pri_logn["m0"]["sd"])
    pen += nll_lognormal(eta, pri_logn["eta"]["mu"], pri_logn["eta"]["sd"])
    pen += nll_lognormal(scale_factor, pri_logn["scale_factor"]["mu"], pri_logn["scale_factor"]["sd"])

    pri_logitn = CONFIG["PRIOR_LOGITN"]
    pen += nll_logitnormal(rho, pri_logitn["rho"]["mu"], pri_logitn["rho"]["sd"])
    pen += nll_logitnormal(b_mh, pri_logitn["b_mh"]["mu"], pri_logitn["b_mh"]["sd"])
    pen += nll_logitnormal(b_hm, pri_logitn["b_hm"]["mu"], pri_logitn["b_hm"]["sd"])

    return float(CONFIG.get("MAP_WEIGHT", 1.0) * pen)


# ============================================================================
# MECHANISTIC MODEL
# ============================================================================

def mosquito_ecology(T: float, Rain: float, Pr_pct: float, Cn_pct: float, Sm: float = None) -> Tuple[float, float, float, float]:
    T = float(T) if np.isfinite(T) else 28.0
    Rain = float(max(Rain, 0.0)) if np.isfinite(Rain) else 100.0
    Pr_pct = float(max(Pr_pct, 0.0)) if np.isfinite(Pr_pct) else 50.0
    Cn_pct = float(max(Cn_pct, 0.0)) if np.isfinite(Cn_pct) else 50.0

    Pr = np.clip(Pr_pct / 100.0, 0.0, 1.0)
    Cn = np.clip(Cn_pct / 100.0, 0.0, 1.0)

    a_day = 0.22 * np.exp(0.05 * (T - 28.0))
    a_day = np.clip(a_day, 0.05, 0.75)
    a = 30.0 * a_day

    mu_day = 0.09 * np.exp(-0.03 * (T - 28.0))
    mu_day = np.clip(mu_day, 0.03, 0.22)
    mu = 30.0 * mu_day

    eip_days = 12.0 * np.exp(-0.04 * (T - 28.0))
    eip_days = np.clip(eip_days, 7.0, 20.0)
    sigma_m = 30.0 / eip_days

    BASE_CAPACITY = 50000
    env_suitability = Pr + Cn + Pr * Cn

    temp_suitability = np.exp(-0.5 * ((T - 28.0) / 5.0) ** 2)
    temp_suitability = np.clip(temp_suitability, 0.3, 1.0)

    rain_effect = np.clip(Rain / 300.0, 0.0, 1.5)
    env_potential = env_suitability * temp_suitability * rain_effect
    K = BASE_CAPACITY * (1.0 + 2.0 * env_potential)

    if Sm is not None and Sm > 0:
        r_max = 100.0 * env_potential
        density_factor = max(1.0 - Sm / K, 0.0)
        if Sm < 100:
            density_factor *= (Sm / 100.0)
        Lambda_raw = r_max * Sm * density_factor
    else:
        habitat = np.exp(0.7 * (Pr - 0.5) + 1.4 * (Cn - 0.5))
        Lambda_raw = (6000.0 + 150.0 * Rain) * habitat

    Lambda = np.clip(Lambda_raw, 100.0, 5.0e5)
    return a, mu, sigma_m, Lambda

def simulate_mech_core(theta: np.ndarray,
                       data: pd.DataFrame,
                       init_state: dict = None,
                       iso: float = 0.0,
                       adult: float = 0.0):
    b_mh, b_hm, eta, rho, sigma_h, gamma_h, m0, k, omega_h, scale_factor = theta
    dt = float(CONFIG["DT"])
    vt = float(np.clip(CONFIG.get("VT_PROB", 0.0), 0.0, 0.5))

    adult = float(np.clip(adult, 0.0, 0.95))

    Nh0 = float(data["Pop_CMC"].iloc[0])
    Nh0 = Nh0 if (np.isfinite(Nh0) and Nh0 > 0) else 1.0e6

    if init_state is None:
        S = 0.99 * Nh0
        E = 0.005 * Nh0
        I = 0.005 * Nh0
        R = max(Nh0 - (S + E + I), 0.0)

        M0 = max(m0 * Nh0, 1.0)
        Sm = 0.90 * M0
        Em = 0.05 * M0
        Im = 0.05 * M0
    else:
        S = float(init_state["S"])
        E = float(init_state["E"])
        I = float(init_state["I"])
        R = float(init_state["R"])
        Sm = float(init_state["Sm"])
        Em = float(init_state["Em"])
        Im = float(init_state["Im"])

    mean_cases = []
    traj = {k: [] for k in ["S", "E", "I", "R", "Sm", "Em", "Im", "M"]}
    foi_components = {"local": [], "import": [], "total": []}
    growth_rate = {"total": [], "local_contrib": [], "import_contrib": []}
    import_seed = []
    import_seed_rate = []

    for t in range(len(data)):
        Nh = float(data["Pop_CMC"].iloc[t])
        if (not np.isfinite(Nh)) or (Nh <= 0):
            Nh = Nh0

        T = float(data["Tem"].iloc[t]) if np.isfinite(data["Tem"].iloc[t]) else 28.0
        Rain = float(data["RainFall"].iloc[t]) if np.isfinite(data["RainFall"].iloc[t]) else 0.0
        Pr = float(data["PrIndex"].iloc[t]) if np.isfinite(data["PrIndex"].iloc[t]) else 50.0
        Cn = float(data["CnIndex"].iloc[t]) if np.isfinite(data["CnIndex"].iloc[t]) else 50.0

        a_base, mu_m_base, sigma_m, Lambda_m = mosquito_ecology(T, Rain, Pr, Cn, Sm=Sm)

        mu_m = mu_m_base * (1.0 + 2.0 * adult)
        a = a_base * (1.0 - 0.5 * adult)

        M = max(Sm + Em + Im, 1.0)

        imp = float(data["import_pressure"].iloc[t]) if ("import_pressure" in data.columns and np.isfinite(data["import_pressure"].iloc[t])) else 0.0

        lambda_local = a * b_mh * (Im / max(Nh + CONFIG["COMMUTER_POOL"], 1.0))

        vis_hours = float(CONFIG.get("VIS_HOURS_IN_CMC", 8.0))
        mosq_hours = float(CONFIG.get("MOSQ_ACTIVE_HOURS", 24.0))
        presence = float(np.clip(vis_hours / max(mosq_hours, 1e-6), 0.0, 1.0))

        commuters_by_area = CONFIG.get("COMMUTERS_BY_AREA", {1: 0.0, 2: 0.0, 3: 0.0})
        tlag = max(t - 1, 0)

        I_vis_month = 0.0
        for i in (1, 2, 3):
            ycol = f"Dengue_Area_{i}"
            pcol = f"Pop_Area_{i}"
            Yi = float(data[ycol].iloc[tlag]) if (ycol in data.columns and np.isfinite(data[ycol].iloc[tlag])) else 0.0
            Ni = float(data[pcol].iloc[tlag]) if (pcol in data.columns and np.isfinite(data[pcol].iloc[tlag]) and data[pcol].iloc[tlag] > 0) else np.nan
            inc_i = (Yi / Ni) if (np.isfinite(Ni) and Ni > 0) else 0.0
            I_vis_month += inc_i * float(commuters_by_area.get(i, 0.0))

        I_vis_eff = I_vis_month * presence

        iso = float(np.clip(iso, 0.0, 0.95))
        I_res_eff = (1.0 - iso) * I

        I_total_for_mosq = I_res_eff + I_vis_eff
        lambda_m = a * b_hm * (I_total_for_mosq / max(Nh + CONFIG["COMMUTER_POOL"], 1.0))

        new_E_local = max(lambda_local * S * dt, 0.0)

        import_rate = min(max(eta * imp, 0.0), 0.5)
        new_E_import = max(import_rate * S * dt, 0.0)

        import_seed.append(new_E_import)
        import_seed_rate.append(import_rate)

        new_E_total = new_E_local + new_E_import

        dS = -new_E_total + omega_h * R * dt
        dE = new_E_total - sigma_h * E * dt
        dI = sigma_h * E * dt - gamma_h * I * dt
        dR = gamma_h * I * dt - omega_h * R * dt

        S = max(S + dS, 0.0)
        E = max(E + dE, 0.0)
        I = max(I + dI, 0.0)
        R = max(R + dR, 0.0)

        total_h = S + E + I + R
        if total_h > 0:
            sc = Nh / total_h
            S *= sc
            E *= sc
            I *= sc
            R *= sc

        Lambda_inf = vt * Lambda_m
        Lambda_sus = (1.0 - vt) * Lambda_m

        dSm = (Lambda_sus - lambda_m * Sm - mu_m * Sm) * dt
        dEm = (lambda_m * Sm + Lambda_inf - sigma_m * Em - mu_m * Em) * dt
        dIm = (sigma_m * Em - mu_m * Im) * dt

        Sm = max(Sm + dSm, 0.0)
        Em = max(Em + dEm, 0.0)
        Im = max(Im + dIm, 0.0)

        mu_cases = max(rho * new_E_total * scale_factor, 1e-6)
        mean_cases.append(mu_cases)

        foi_components["local"].append(float(lambda_local))
        foi_components["import"].append(float(import_rate))
        foi_components["total"].append(float(lambda_local + import_rate))

        if t > 0:
            prev = float(mean_cases[t - 1])
            gr_total = (float(mean_cases[t]) - prev) / prev if prev > 0 else 0.0
            totE = float(new_E_total)
            if totE > 0:
                local_frac = float(new_E_local) / totE
                import_frac = float(new_E_import) / totE
                gr_local = gr_total * local_frac
                gr_import = gr_total * import_frac
            else:
                gr_local = 0.0
                gr_import = 0.0
        else:
            gr_total = 0.0
            gr_local = 0.0
            gr_import = 0.0

        growth_rate["total"].append(float(gr_total))
        growth_rate["local_contrib"].append(float(gr_local))
        growth_rate["import_contrib"].append(float(gr_import))

        traj["S"].append(S)
        traj["E"].append(E)
        traj["I"].append(I)
        traj["R"].append(R)
        traj["Sm"].append(Sm)
        traj["Em"].append(Em)
        traj["Im"].append(Im)
        traj["M"].append(Sm + Em + Im)

    final_state = {"S": S, "E": E, "I": I, "R": R, "Sm": Sm, "Em": Em, "Im": Im}

    return (
        np.array(mean_cases, float),
        traj,
        foi_components,
        growth_rate,
        np.array(import_seed, float),
        np.array(import_seed_rate, float),
        final_state
    )

def simulate_mech(theta: np.ndarray, data: pd.DataFrame):
    out = simulate_mech_core(theta, data, init_state=None)
    return out[:6]

def nb_nll(theta_nat: np.ndarray, data: pd.DataFrame) -> float:
    mu_cases = simulate_mech(theta_nat, data)[0]
    y = data["Dengue"].values.astype(float)

    mu = np.maximum(mu_cases, 1e-6)

    k = max(float(theta_nat[7]), 1e-3)
    r = k
    p = r / (r + mu)

    ll = nbinom.logpmf(y, r, p)
    if np.any(~np.isfinite(ll)):
        return 1e18

    nll = float(-np.sum(ll))
    nll += map_penalty(theta_nat)
    return nll


def nb_nll_components(theta_nat: np.ndarray,
                      data: pd.DataFrame) -> Tuple[float, float, float]:
    """Return total MAP objective, NB negative log-likelihood, and prior penalty."""
    theta_nat = np.asarray(theta_nat, dtype=float)

    mu_cases = np.asarray(simulate_mech(theta_nat, data)[0], dtype=float)
    y = pd.to_numeric(data["Dengue"], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(y) & np.isfinite(mu_cases) & (y >= 0.0)
    if valid.sum() == 0:
        return 1e18, 1e18, np.nan

    y = y[valid]
    mu = np.maximum(mu_cases[valid], 1e-6)

    k_nb = max(float(theta_nat[7]), 1e-6)
    p = k_nb / (k_nb + mu)

    ll = nbinom.logpmf(y, k_nb, p)
    if np.any(~np.isfinite(ll)):
        return 1e18, 1e18, np.nan

    likelihood_nll = float(-np.sum(ll))
    prior_nll = float(map_penalty(theta_nat))
    total = likelihood_nll + prior_nll

    if not np.isfinite(total):
        return 1e18, likelihood_nll, prior_nll

    return float(total), likelihood_nll, prior_nll


# ============================================================================
# PARAMETER TRANSFORMATION AND OPTIMIZATION
# ============================================================================

def transform(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    return np.array([
        inv_logit(z[0]),
        inv_logit(z[1]),
        np.exp(z[2]),
        inv_logit(z[3]),
        np.exp(z[4]),
        np.exp(z[5]),
        np.exp(z[6]),
        np.exp(z[7]),
        np.exp(z[8]),
        np.exp(z[9]),
    ], float)

def obj_unconstrained(z: np.ndarray, data: pd.DataFrame) -> float:
    return nb_nll(transform(z), data)

def natural_parameter_bounds() -> Tuple[np.ndarray, np.ndarray]:
    z_lower = np.array([b[0] for b in BOUNDS], dtype=float)
    z_upper = np.array([b[1] for b in BOUNDS], dtype=float)
    return transform(z_lower), transform(z_upper)

def hessian_ci(res, z_hat: np.ndarray, alpha: float = 0.05) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    try:
        z_hat = np.asarray(z_hat, dtype=float)
        n_params = len(z_hat)

        if not hasattr(res, "hess_inv"):
            print("Warning: optimizer result has no inverse-Hessian approximation.")
            return None

        if hasattr(res.hess_inv, "todense"):
            h_inv = np.asarray(res.hess_inv.todense(), dtype=float)
        else:
            h_inv = np.asarray(res.hess_inv, dtype=float)

        if h_inv.shape != (n_params, n_params):
            print(f"Warning: inverse-Hessian shape mismatch: expected {(n_params, n_params)}, received {h_inv.shape}.")
            return None

        if np.any(~np.isfinite(h_inv)):
            print("Warning: inverse Hessian contains non-finite values.")
            return None

        h_inv = 0.5 * (h_inv + h_inv.T)
        variances = np.diag(h_inv)

        if np.any(variances < -1e-10):
            print("Warning: inverse Hessian has materially negative variances.")
            return None

        se_z = np.sqrt(np.maximum(variances, 0.0))
        if np.any(~np.isfinite(se_z)):
            print("Warning: non-finite optimizer-scale standard errors.")
            return None

        z_critical = float(stats.norm.ppf(1.0 - alpha / 2.0))
        z_lo = z_hat - z_critical * se_z
        z_hi = z_hat + z_critical * se_z

        lower_bounds = np.array([b[0] for b in BOUNDS], dtype=float)
        upper_bounds = np.array([b[1] for b in BOUNDS], dtype=float)

        z_lo = np.maximum(z_lo, lower_bounds)
        z_hi = np.minimum(z_hi, upper_bounds)
        z_lo = np.minimum(z_lo, z_hat)
        z_hi = np.maximum(z_hi, z_hat)

        lo = transform(z_lo)
        hi = transform(z_hi)

        if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)):
            print("Warning: transformed Hessian intervals are non-finite.")
            return None

        return lo, hi

    except Exception as exc:
        print(f"Warning: Hessian CI calculation failed: {exc}")
        return None


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def make_features(df_in: pd.DataFrame,
                  dengue_for_lags=None,
                  lag_max: int = 2,
                  roll_windows=(3,),
                  mode: str = "hybrid") -> pd.DataFrame:
    df2 = df_in.copy()

    if dengue_for_lags is None:
        y_base = pd.to_numeric(df2["Dengue"], errors="coerce").astype(float).values
    else:
        y_base = np.asarray(dengue_for_lags, float)

    X = pd.DataFrame(index=df2.index)

    env = ["RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex"]
    for c in env:
        if c in df2.columns:
            X[c] = pd.to_numeric(df2[c], errors="coerce").astype(float)

    if "import_pressure_lag1" in df2.columns:
        X["import_pressure_lag1"] = pd.to_numeric(df2["import_pressure_lag1"], errors="coerce").astype(float)
    elif "import_pressure" in df2.columns:
        X["import_pressure_lag1"] = pd.to_numeric(df2["import_pressure"], errors="coerce").shift(1).astype(float)
    else:
        X["import_pressure_lag1"] = 0.0

    for i in (1, 2, 3):
        a = f"Dengue_Area_{i}"
        p = f"Pop_Area_{i}"
        if a in df2.columns and p in df2.columns:
            a_num = pd.to_numeric(df2[a], errors="coerce")
            p_num = pd.to_numeric(df2[p], errors="coerce")
            denom = p_num.where(p_num > 0, np.nan)
            inc = (a_num / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            X[f"area{i}_inc"] = inc.astype(float)
        else:
            X[f"area{i}_inc"] = 0.0

    if mode == "hybrid":
        for c in ["mech_mean_cases", "foi_local", "foi_total",
                  "import_seed_rate", "vector_pressure_frac", "import_pressure_frac",
                  "growth_rate", "growth_rate_local_contrib", "growth_rate_import_contrib"]:
            if c in df2.columns:
                X[c] = pd.to_numeric(df2[c], errors="coerce").astype(float)

    if "Month" in df2.columns:
        month = pd.to_numeric(df2["Month"], errors="coerce").fillna(1).astype(int)
    else:
        month = pd.Series(np.ones(len(df2), dtype=int), index=df2.index)

    X["month"] = month
    X["month_sin"] = np.sin(2 * np.pi * X["month"] / 12.0)
    X["month_cos"] = np.cos(2 * np.pi * X["month"] / 12.0)

    yS = pd.Series(y_base, index=df2.index)
    for L in range(1, lag_max + 1):
        X[f"dengue_lag{L}"] = yS.shift(L)

        if mode == "hybrid" and "mech_mean_cases" in df2.columns:
            X[f"mech_lag{L}"] = pd.to_numeric(df2["mech_mean_cases"], errors="coerce").shift(L)
            resid_base = pd.Series(y_base - pd.to_numeric(df2["mech_mean_cases"], errors="coerce").values, index=df2.index)
            X[f"resid_lag{L}"] = resid_base.shift(L)

        for v in ["RainFall", "Tem", "RelHumid", "PrIndex", "CnIndex", "import_pressure_lag1"]:
            if v in X.columns:
                X[f"{v}_lag{L}"] = X[v].shift(L)

    y_past = yS.shift(1)
    for w in roll_windows:
        X[f"dengue_roll_mean{w}"] = y_past.rolling(w, min_periods=2).mean()
        X[f"dengue_roll_std{w}"] = y_past.rolling(w, min_periods=2).std()
        if "RainFall" in df2.columns:
            rf = pd.to_numeric(df2["RainFall"], errors="coerce").shift(1)
            X[f"rain_roll_sum{w}"] = rf.rolling(w, min_periods=2).sum()

    if "Tem" in X.columns and "RainFall" in X.columns:
        X["temp_x_rain"] = X["Tem"] * X["RainFall"]
    if "RelHumid" in X.columns and "RainFall" in X.columns:
        X["humid_x_rain"] = X["RelHumid"] * X["RainFall"]

    return X


# ============================================================================
# ML TRAINING
# ============================================================================

def fit_and_eval_models(Xtr: pd.DataFrame, ytr: np.ndarray,
                        Xva: pd.DataFrame, yva: np.ndarray,
                        task_name: str = "residual") -> Tuple[Dict, str]:
    models = {}

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=4,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=0.60,
        bootstrap=True,
        max_samples=0.80,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(Xtr, ytr)
    pred_va = rf.predict(Xva)
    models["RF"] = {"model": rf, "val": metrics_dict(yva, pred_va)}

    if HAVE_XGB:
        xg = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.02,
            subsample=0.75,
            colsample_bytree=0.70,
            reg_lambda=5.0,
            reg_alpha=1.0,
            min_child_weight=8,
            gamma=0.10,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
        xg.fit(Xtr, ytr)
        pred_va = xg.predict(Xva)
        models["XGB"] = {"model": xg, "val": metrics_dict(yva, pred_va)}

    best = min(models.items(), key=lambda kv: kv[1]["val"]["RMSE"])
    best_name = best[0]

    print(f"\n[{task_name}] Validation metrics (log scale):")
    for k, v in models.items():
        m = v["val"]
        print(f"  {k:4s} | R2={m['R2']:+.3f} | RMSE={m['RMSE']:.4f} | MAE={m['MAE']:.4f}")
    print(f"-> Best {task_name} model: {best_name}")

    return models, best_name


# ============================================================================
# PREDICTION
# ============================================================================

def predict_train_fit(df_full: pd.DataFrame,
                      best_res_model,
                      best_pure_model,
                      hyb_medians: pd.Series,
                      pure_medians: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    Xh_all = make_features(df_full, dengue_for_lags=None, lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="hybrid")
    Xh_all = fill_with_medians(Xh_all, hyb_medians)
    resid_hat = best_res_model.predict(Xh_all)

    mech = np.maximum(pd.to_numeric(df_full["mech_mean_cases"], errors="coerce").values.astype(float), 1e-6)
    log_hyb = np.log1p(mech) + resid_hat
    hyb = np.maximum(np.expm1(log_hyb), 0.0)

    Xp_all = make_features(df_full, dengue_for_lags=None, lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="pure")
    Xp_all = fill_with_medians(Xp_all, pure_medians)
    log_pure = best_pure_model.predict(Xp_all)
    pure = np.maximum(np.expm1(log_pure), 0.0)

    return hyb, pure

def predict_walk_forward_valtest(df_full: pd.DataFrame,
                                 train_mask: pd.Series,
                                 best_res_model,
                                 best_pure_model,
                                 hyb_medians: pd.Series,
                                 pure_medians: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    hyb_fit, pure_fit = predict_train_fit(df_full, best_res_model, best_pure_model, hyb_medians, pure_medians)

    y_pred_h = hyb_fit.copy()
    y_pred_p = pure_fit.copy()

    idx = np.arange(len(df_full))
    train_end_idx = int(np.max(idx[train_mask.values]))

    for t in range(train_end_idx + 1, len(df_full)):
        X_t = make_features(df_full.iloc[:t + 1], dengue_for_lags=y_pred_h[:t + 1], lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="hybrid").iloc[[t]]
        X_t = fill_with_medians(X_t, hyb_medians)

        resid_hat_t = float(best_res_model.predict(X_t)[0])
        mech_t = float(df_full["mech_mean_cases"].iloc[t])
        log_h_t = np.log1p(max(mech_t, 1e-6)) + resid_hat_t
        y_pred_h[t] = max(np.expm1(log_h_t), 0.0)

        X_t2 = make_features(df_full.iloc[:t + 1], dengue_for_lags=y_pred_p[:t + 1], lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="pure").iloc[[t]]
        X_t2 = fill_with_medians(X_t2, pure_medians)

        log_p_t = float(best_pure_model.predict(X_t2)[0])
        y_pred_p[t] = max(np.expm1(log_p_t), 0.0)

    return y_pred_h, y_pred_p


# ============================================================================
# VISUALIZATION HELPERS - FIXED TO INCLUDE OBSERVED OVERLAY
# ============================================================================

def plot_feature_importance(model, feature_names, title: str, outpath: Path, topn: int = 25) -> None:
    plt.figure(figsize=(12, 8))

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:topn]

        plt.barh(range(len(indices)), importances[indices][::-1], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices[::-1]])
        plt.xlabel('Feature Importance', fontsize=13)
        plt.title(title, fontsize=15)

    elif HAVE_XGB and isinstance(model, xgb.XGBRegressor):
        booster = model.get_booster()
        importance_dict = booster.get_score(importance_type='gain')
        if importance_dict:
            feat_imp = pd.Series(importance_dict).sort_values(ascending=False).head(topn)
            feat_imp.plot(kind='barh')
            plt.xlabel('XGBoost Gain', fontsize=13)
            plt.title(title, fontsize=15)

    plt.tight_layout()
    plt.grid(False)
    savefig(outpath)
    plt.show()

def scatter_panel(mask: pd.Series, title: str, outpath: Path, df: pd.DataFrame) -> None:
    y = df.loc[mask, "Dengue"].values
    mech_p = df.loc[mask, "mech_mean_cases"].values
    hyb_p = df.loc[mask, "hybrid_cases"].values
    pure_p = df.loc[mask, "pureML_cases"].values
    mx = max(np.max(y), np.max(mech_p), np.max(hyb_p), np.max(pure_p), 1.0)

    mech_metrics = metrics_dict(y, mech_p)
    hyb_metrics = metrics_dict(y, hyb_p)
    pure_metrics = metrics_dict(y, pure_p)

    plt.figure(figsize=(8, 8))
    plt.scatter(y, mech_p, alpha=0.55, label="Mechanistic", s=30, color='tab:green')
    plt.scatter(y, hyb_p, alpha=0.55, label="Hybrid", s=30, color='tab:blue')
    plt.scatter(y, pure_p, alpha=0.55, label="Pure ML", s=30, color='tab:orange')
    plt.plot([0, mx], [0, mx], linestyle="--", color='gray', linewidth=1)

    if mech_metrics:
        plt.text(0.05, 0.95, f"Mech: R²={mech_metrics['R2']:.3f}, RMSE={mech_metrics['RMSE']:.0f}",
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')
    if hyb_metrics:
        plt.text(0.05, 0.90, f"Hybrid: R²={hyb_metrics['R2']:.3f}, RMSE={hyb_metrics['RMSE']:.0f}",
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')
    if pure_metrics:
        plt.text(0.05, 0.85, f"Pure ML: R²={pure_metrics['R2']:.3f}, RMSE={pure_metrics['RMSE']:.0f}",
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top')

    plt.title(title, fontsize=15)
    plt.xlabel("Observed Cases", fontsize=13)
    plt.ylabel("Predicted Cases", fontsize=13)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(False)
    plt.tight_layout()
    savefig(outpath)
    plt.show()

def comprehensive_test_plots(df: pd.DataFrame, test_mask: pd.Series, out_dir: Path):
    """
    Create comprehensive test plots combining all test data and 2026 observations.
    FIXED: Now includes observed overlay for Nov 2025 onwards.
    """
    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST PLOTS: ALL TEST DATA + 2026 OBSERVATIONS")
    print("=" * 70)
    
    # Get test data
    y_test = df.loc[test_mask, "Dengue"].values
    mech_test = df.loc[test_mask, "mech_mean_cases"].values
    hyb_test = df.loc[test_mask, "hybrid_cases"].values
    pure_test = df.loc[test_mask, "pureML_cases"].values
    dates_test = df.loc[test_mask, "date"].values
    
    # FIXED: Get observed overlay for Nov 2025 onwards
    observed_overlay = build_observed_overlay(df, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END)
    
    # Combine all data for regression plots
    y_all = np.concatenate([y_test, observed_overlay["observed_cases"].values]) if not observed_overlay.empty else y_test
    mech_all = np.concatenate([mech_test, df.loc[df["date"].isin(observed_overlay["date"]), "mech_mean_cases"].values]) if not observed_overlay.empty else mech_test
    hyb_all = np.concatenate([hyb_test, df.loc[df["date"].isin(observed_overlay["date"]), "hybrid_cases"].values]) if not observed_overlay.empty else hyb_test
    pure_all = np.concatenate([pure_test, df.loc[df["date"].isin(observed_overlay["date"]), "pureML_cases"].values]) if not observed_overlay.empty else pure_test
    dates_all = np.concatenate([dates_test, observed_overlay["date"].values]) if not observed_overlay.empty else dates_test
    
    # Create labels for points
    labels = []
    for d in dates_all:
        if pd.to_datetime(d) >= pd.to_datetime("2025-11-01"):
            labels.append('Oct 2025-Jul 2026')
        else:
            labels.append('Test')
    
    # Figure 1: Combined time series with observed overlay
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(dates_test, y_test, 'o-', label='Observed (Test)', linewidth=1.5, markersize=6, color='tab:blue')
    if not observed_overlay.empty:
        ax.plot(observed_overlay["date"], observed_overlay["observed_cases"], 's-', 
                label='Observed (Oct 2025-Jul 2026)', linewidth=2, markersize=8, 
                color=OBSERVED_NOV2025_COLOR, zorder=10)
    ax.plot(dates_test, hyb_test, 'x--', label='Hybrid Pred (Test)', linewidth=1.5, markersize=5, alpha=0.7, color='tab:orange')
    ax.axvline(pd.to_datetime(CONFIG["VAL_END"]), linestyle='--', color='gray', alpha=0.7, label='Val/Test split')
    ax.axvline(pd.to_datetime("2025-11-01"), linestyle=':', color=OBSERVED_NOV2025_COLOR, alpha=0.7, label='Nov 2025 start')
    ax.set_xlabel('Date', fontsize=13)
    ax.set_ylabel('Dengue Cases', fontsize=13)
    ax.set_title('Comprehensive Test & Oct 2025-Jul 2026 Observations', fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(False)
    plt.tight_layout()
    savefig(out_dir / "comprehensive_timeseries_test_Oct2025_Jul2026.png")
    plt.show()
    
    # Figure 2: Scatter plot with all data combined
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Mechanistic
    ax = axes[0]
    ax.scatter(y_all, mech_all, c=['red' if l == 'Oct 2025-Jul 2026' else 'blue' for l in labels], 
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    mx = max(np.max(y_all), np.max(mech_all), 1.0) * 1.1
    ax.plot([0, mx], [0, mx], 'k--', linewidth=1.5, alpha=0.5, label='1:1')
    if len(y_all) > 2:
        reg = linregress(y_all, mech_all)
        x_line = np.linspace(0, mx, 100)
        ax.plot(x_line, reg.intercept + reg.slope * x_line, 'r-', linewidth=2, 
                label=f'R²={reg.rvalue**2:.3f}')
    ax.set_xlabel('Observed Cases', fontsize=12)
    ax.set_ylabel('Mechanistic Predicted', fontsize=12)
    ax.set_title('Mechanistic Model', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(False)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_aspect('equal')
    
    # Hybrid
    ax = axes[1]
    ax.scatter(y_all, hyb_all, c=['red' if l == 'Oct 2025-Jul 2026' else 'blue' for l in labels], 
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax.plot([0, mx], [0, mx], 'k--', linewidth=1.5, alpha=0.5, label='1:1')
    if len(y_all) > 2:
        reg = linregress(y_all, hyb_all)
        x_line = np.linspace(0, mx, 100)
        ax.plot(x_line, reg.intercept + reg.slope * x_line, 'r-', linewidth=2, 
                label=f'R²={reg.rvalue**2:.3f}')
    ax.set_xlabel('Observed Cases', fontsize=12)
    ax.set_ylabel('Hybrid Predicted', fontsize=12)
    ax.set_title('Hybrid Model', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(False)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_aspect('equal')
    
    # Pure ML
    ax = axes[2]
    ax.scatter(y_all, pure_all, c=['red' if l == 'Oct 2025-Jul 2026' else 'blue' for l in labels], 
               alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax.plot([0, mx], [0, mx], 'k--', linewidth=1.5, alpha=0.5, label='1:1')
    if len(y_all) > 2:
        reg = linregress(y_all, pure_all)
        x_line = np.linspace(0, mx, 100)
        ax.plot(x_line, reg.intercept + reg.slope * x_line, 'r-', linewidth=2, 
                label=f'R²={reg.rvalue**2:.3f}')
    ax.set_xlabel('Observed Cases', fontsize=12)
    ax.set_ylabel('Pure ML Predicted', fontsize=12)
    ax.set_title('Pure ML Model', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(False)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_aspect('equal')
    
    fig.suptitle('Comprehensive Test + Oct 2025-Jul 2026: Observed vs Predicted', fontsize=16, fontweight='bold')
    plt.tight_layout()
    savefig(out_dir / "comprehensive_scatter_test_Oct2025_Jul2026.png")
    plt.show()
    
    # Figure 3: Residual plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    residuals = {
        'Mechanistic': y_all - mech_all,
        'Hybrid': y_all - hyb_all,
        'Pure ML': y_all - pure_all
    }
    
    for idx, (model_name, resid) in enumerate(residuals.items()):
        ax = axes[idx]
        ax.plot(dates_all, resid, 'o-', linewidth=1, markersize=4, alpha=0.7)
        ax.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Residual (Obs - Pred)', fontsize=12)
        ax.set_title(f'{model_name} Residuals', fontsize=13, fontweight='bold')
        ax.grid(False)
        
        mean_resid = np.mean(resid)
        std_resid = np.std(resid)
        ax.text(0.02, 0.95, f'Mean: {mean_resid:.1f}\nStd: {std_resid:.1f}', 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    savefig(out_dir / "comprehensive_residuals_test_Oct2025_Jul2026.png")
    plt.show()
    
    # Figure 4: Performance metrics summary
    metrics_summary = []
    for name, pred in [('Mechanistic', mech_all), ('Hybrid', hyb_all), ('Pure ML', pure_all)]:
        m = metrics_dict(y_all, pred)
        if m:
            metrics_summary.append({
                'Model': name,
                'R²': m['R2'],
                'RMSE': m['RMSE'],
                'MAE': m['MAE'],
                'MAPE (%)': m['MAPE_%']
            })
    
    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(out_dir / "comprehensive_test_Oct2025_Jul2026_metrics.csv", index=False)
    print("✓ Saved comprehensive metrics:", out_dir / "comprehensive_test_Oct2025_Jul2026_metrics.csv")
    
    print("\nPerformance Metrics (Test + Oct 2025-Jul 2026 Combined):")
    print("=" * 60)
    print(metrics_df.to_string(index=False))
    print("=" * 60)
    
    return metrics_df


# ============================================================================
# DIAGNOSTIC RESIDUAL AND GROWTH-RATE ANALYSES
# ============================================================================

def _ols_with_inference(X: np.ndarray, y: np.ndarray, names) -> pd.DataFrame:
    """Ordinary least-squares coefficients with classical two-sided t tests."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X = X[valid]
    y = y[valid]
    n, p = X.shape
    if n <= p:
        raise ValueError("Insufficient observations for OLS inference.")
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(resid @ resid)
    dof = n - p
    sigma2 = rss / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(sigma2 * xtx_inv), 0.0))
    t_stat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_value = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    tcrit = float(stats.t.ppf(0.975, df=dof))
    return pd.DataFrame({
        "term": list(names),
        "estimate": beta,
        "standard_error": se,
        "t_statistic": t_stat,
        "p_value": p_value,
        "ci95_lower": beta - tcrit * se,
        "ci95_upper": beta + tcrit * se,
        "n": n,
        "degrees_of_freedom": dof,
    })


def plot_test_residual_distribution(df: pd.DataFrame,
                                    test_mask: pd.Series,
                                    out_dir: Path) -> pd.DataFrame:
    """Overlay test-period residual distributions and save numerical diagnostics."""
    specs = [
        ("Mechanistic", "mech_mean_cases"),
        ("Hybrid", "hybrid_cases"),
        ("PureML", "pureML_cases"),
    ]
    rows = []
    residual_map = {}
    observed = pd.to_numeric(df.loc[test_mask, "Dengue"], errors="coerce").to_numpy(float)

    for model_name, col in specs:
        pred = pd.to_numeric(df.loc[test_mask, col], errors="coerce").to_numpy(float)
        valid = np.isfinite(observed) & np.isfinite(pred)
        resid = observed[valid] - pred[valid]
        residual_map[model_name] = resid
        if len(resid) == 0:
            continue
        shapiro_p = float(stats.shapiro(resid).pvalue) if 3 <= len(resid) <= 5000 else np.nan
        rows.append({
            "model": model_name,
            "n": len(resid),
            "mean_residual": float(np.mean(resid)),
            "median_residual": float(np.median(resid)),
            "sd_residual": float(np.std(resid, ddof=1)) if len(resid) > 1 else np.nan,
            "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "mae": float(np.mean(np.abs(resid))),
            "skewness": float(stats.skew(resid, bias=False)) if len(resid) > 2 else np.nan,
            "excess_kurtosis": float(stats.kurtosis(resid, fisher=True, bias=False)) if len(resid) > 3 else np.nan,
            "shapiro_wilk_p": shapiro_p,
        })

    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(out_dir / "test_residual_distribution_summary.csv", index=False)

    all_resid = np.concatenate([v for v in residual_map.values() if len(v)])
    n_bins = int(np.clip(np.ceil(np.sqrt(len(all_resid))), 6, 14))
    bins = np.linspace(float(np.min(all_resid)), float(np.max(all_resid)), n_bins + 1)

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    for model_name, _col in specs:
        resid = residual_map.get(model_name, np.array([]))
        if len(resid):
            ax.hist(resid, bins=bins, alpha=0.48, label=model_name, edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color="0.45", linestyle="--", linewidth=1.2)
    style_publication_axis(
        ax,
        "Residual distribution, held-out test period",
        "Observed minus predicted cases",
        "Frequency",
    )
    ax.legend(loc="upper right")
    finalize_figure(fig, out_dir / "residual_distribution_test_period.png")
    return diagnostics


def _safe_simple_regression(x: np.ndarray, y: np.ndarray) -> Dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.nanstd(x) <= 1e-15:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan,
                "p_value": np.nan, "stderr": np.nan, "n": len(x)}
    reg = linregress(x, y)
    return {
        "slope": float(reg.slope), "intercept": float(reg.intercept),
        "r2": float(reg.rvalue ** 2), "p_value": float(reg.pvalue),
        "stderr": float(reg.stderr), "n": len(x),
    }


def analyze_growth_rate(df: pd.DataFrame,
                        train_mask: pd.Series,
                        val_mask: pd.Series,
                        out_dir: Path) -> Dict:
    """
    Analyze mechanistic case growth against local and imported infection pressure.

    The primary outcome is log growth, log(1+C_t)-log(1+C_{t-1}), which remains
    finite when the previous predicted count is close to zero. The original
    relative growth rate is retained in the exported table for transparency.
    """
    print("\n" + "=" * 70)
    print("GROWTH RATE ANALYSIS: IMPORTATION VS VECTOR-BORNE PRESSURE")
    print("=" * 70)

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    mech = pd.to_numeric(d["mech_mean_cases"], errors="coerce").to_numpy(float)
    raw_growth = series_growth_rate(mech)
    log_growth = np.r_[np.nan, np.diff(np.log1p(np.maximum(mech, 0.0)))]

    growth_df = pd.DataFrame({
        "date": d["date"],
        "growth_rate_raw": raw_growth,
        "growth_rate_log": log_growth,
        "foi_local": pd.to_numeric(d["foi_local"], errors="coerce"),
        "import_seed_rate": pd.to_numeric(d["import_seed_rate"], errors="coerce"),
        "foi_total": pd.to_numeric(d["foi_total"], errors="coerce"),
        "cases": pd.to_numeric(d["Dengue"], errors="coerce"),
        "mech_cases": mech,
        "vector_pressure_frac": pd.to_numeric(d["vector_pressure_frac"], errors="coerce"),
        "import_pressure_frac": pd.to_numeric(d["import_pressure_frac"], errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan)

    # Exact additive decomposition of log growth using contemporaneous FOI shares.
    growth_df["growth_rate_local_contrib"] = (
        growth_df["growth_rate_log"] * growth_df["vector_pressure_frac"]
    )
    growth_df["growth_rate_import_contrib"] = (
        growth_df["growth_rate_log"] * growth_df["import_pressure_frac"]
    )
    growth_df = growth_df.dropna(subset=[
        "growth_rate_log", "foi_local", "import_seed_rate",
        "vector_pressure_frac", "import_pressure_frac",
    ]).reset_index(drop=True)
    growth_df.to_csv(out_dir / "growth_rate_analysis_full.csv", index=False)
    print(f"Growth analysis dataframe shape: {growth_df.shape}")

    simple_specs = [
        ("Import pressure", "import_seed_rate"),
        ("Vector-borne pressure", "foi_local"),
        ("Import fraction", "import_pressure_frac"),
    ]
    simple_rows = []
    for label, col in simple_specs:
        reg = _safe_simple_regression(growth_df[col], growth_df["growth_rate_log"])
        simple_rows.append({"predictor": label, "column": col, **reg})
    simple_df = pd.DataFrame(simple_rows)
    simple_df.to_csv(out_dir / "growth_rate_simple_regressions.csv", index=False)

    # Three-panel pressure figure.
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))
    panel_info = [
        (axes[0], "import_seed_rate", "vector_pressure_frac", "viridis",
         "A) Log growth vs import pressure", "Importation pressure (η × import index)",
         "Vector-borne fraction"),
        (axes[1], "foi_local", "import_pressure_frac", "plasma",
         "B) Log growth vs vector-borne pressure", "Local vector-borne force of infection",
         "Import fraction"),
        (axes[2], "import_pressure_frac", "vector_pressure_frac", "coolwarm",
         "C) Log growth vs import fraction", "Import fraction of total force of infection",
         "Vector-borne fraction"),
    ]
    for ax, xcol, ccol, cmap, title, xlabel, cbar_label in panel_info:
        sc = ax.scatter(growth_df[xcol], growth_df["growth_rate_log"],
                        c=growth_df[ccol], cmap=cmap, alpha=0.72,
                        s=34, edgecolor="none")
        reg = _safe_simple_regression(growth_df[xcol], growth_df["growth_rate_log"])
        if np.isfinite(reg["slope"]):
            xs = np.linspace(growth_df[xcol].min(), growth_df[xcol].max(), 200)
            ax.plot(xs, reg["intercept"] + reg["slope"] * xs,
                    color="#D32F2F", linestyle="--", linewidth=1.7,
                    label=f"Slope={reg['slope']:.3g}, R²={reg['r2']:.3f}, p={reg['p_value']:.3g}")
        ax.axhline(0.0, linestyle="--", color="0.65", linewidth=1.0)
        style_publication_axis(ax, title, xlabel, "Monthly log case growth")
        ax.legend(loc="best", fontsize=8.2)
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(cbar_label)
    fig.tight_layout()
    finalize_figure(fig, out_dir / "growth_rate_vs_pressures.png", tight=False)

    # Decomposition over time.
    fig, ax = plt.subplots(figsize=(14.5, 6.0))
    ax.plot(growth_df["date"], growth_df["growth_rate_log"],
            label="Total log growth", linewidth=2.1)
    ax.plot(growth_df["date"], growth_df["growth_rate_local_contrib"],
            label="Local contribution", linewidth=1.5)
    ax.plot(growth_df["date"], growth_df["growth_rate_import_contrib"],
            label="Import contribution", linewidth=1.5)
    ax.axhline(0.0, linestyle="--", color="0.6", linewidth=1.0)
    ax.axvline(pd.to_datetime(CONFIG["TRAIN_END"]), linestyle="--", color="0.55", linewidth=1.2, label="Train/validation split")
    ax.axvline(pd.to_datetime(CONFIG["VAL_END"]), linestyle=":", color="0.35", linewidth=1.4, label="Validation/test split")
    style_publication_axis(ax,
        "Case growth decomposition: local versus import contributions",
        "Date", "Monthly log growth")
    ax.legend(loc="upper right", ncol=2)
    finalize_figure(fig, out_dir / "growth_rate_decomposition.png")

    # FOI composition over time.
    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    ax.stackplot(growth_df["date"], growth_df["vector_pressure_frac"],
                 growth_df["import_pressure_frac"],
                 labels=["Vector-borne fraction", "Import fraction"], alpha=0.78)
    ax.axvline(pd.to_datetime(CONFIG["TRAIN_END"]), linestyle="--", color="0.5", linewidth=1.2)
    ax.axvline(pd.to_datetime(CONFIG["VAL_END"]), linestyle=":", color="0.35", linewidth=1.4)
    ax.set_ylim(0, 1.02)
    style_publication_axis(ax, "Force of infection composition over time",
                           "Date", "Fraction of total force of infection")
    ax.legend(loc="upper right")
    finalize_figure(fig, out_dir / "foi_composition.png")

    # Binned response surface. Empty cells are masked rather than treated as zero.
    qx = growth_df["foi_local"].quantile([0.01, 0.99]).to_numpy(float)
    qy = growth_df["import_seed_rate"].quantile([0.01, 0.99]).to_numpy(float)
    x_edges = np.linspace(qx[0], qx[1], 22)
    y_edges = np.linspace(qy[0], qy[1], 22)
    weighted, _, _ = np.histogram2d(
        growth_df["foi_local"], growth_df["import_seed_rate"],
        bins=[x_edges, y_edges], weights=growth_df["growth_rate_log"])
    counts, _, _ = np.histogram2d(
        growth_df["foi_local"], growth_df["import_seed_rate"],
        bins=[x_edges, y_edges])
    mean_surface = np.divide(weighted, counts,
                             out=np.full_like(weighted, np.nan, dtype=float),
                             where=counts > 0)
    smooth_num = gaussian_filter(np.nan_to_num(mean_surface, nan=0.0), sigma=0.8)
    smooth_den = gaussian_filter(np.isfinite(mean_surface).astype(float), sigma=0.8)
    smooth = np.divide(smooth_num, smooth_den,
                       out=np.full_like(smooth_num, np.nan), where=smooth_den > 0.08)

    fig, ax = plt.subplots(figsize=(9.4, 7.3))
    mesh = ax.pcolormesh(x_edges, y_edges, smooth.T, shading="auto", cmap="RdYlBu_r")
    finite = np.isfinite(smooth)
    if finite.sum() >= 8:
        xc = (x_edges[:-1] + x_edges[1:]) / 2
        yc = (y_edges[:-1] + y_edges[1:]) / 2
        levels = np.linspace(np.nanpercentile(smooth, 15), np.nanpercentile(smooth, 85), 5)
        if np.unique(levels).size > 1:
            ax.contour(xc, yc, smooth.T, levels=levels, colors="0.2", linewidths=0.8, alpha=0.65)
    ax.scatter(growth_df["foi_local"], growth_df["import_seed_rate"],
               s=9, facecolor="none", edgecolor="0.25", linewidth=0.35, alpha=0.35)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Mean monthly log growth")
    style_publication_axis(ax, "Growth-rate response surface",
                           "Local vector-borne force of infection",
                           "Importation pressure (rate)")
    finalize_figure(fig, out_dir / "growth_rate_response_surface.png")

    # Multiple regression with valid coefficient-level inference.
    X = np.column_stack([
        np.ones(len(growth_df)),
        growth_df["foi_local"].to_numpy(float),
        growth_df["import_seed_rate"].to_numpy(float),
    ])
    y = growth_df["growth_rate_log"].to_numpy(float)
    coef_df = _ols_with_inference(X, y, ["Intercept", "Local vector pressure", "Import pressure"])
    yhat = X @ coef_df["estimate"].to_numpy(float)
    sse = float(np.sum((y - yhat) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    n, p = X.shape
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p) if n > p else np.nan
    coef_df["model_R2"] = r2
    coef_df["model_adjusted_R2"] = adj_r2
    coef_df.to_csv(out_dir / "growth_rate_multiple_regression_coefficients.csv", index=False)

    print("\nMULTIPLE LINEAR REGRESSION: log growth = β0 + β1·local + β2·import")
    print(coef_df[["term", "estimate", "standard_error", "p_value", "ci95_lower", "ci95_upper"]].to_string(index=False))
    print(f"R²={r2:.4f}; adjusted R²={adj_r2:.4f}; n={n}")

    beta = coef_df.set_index("term")["estimate"]
    return {
        "vector_coef": float(beta["Local vector pressure"]),
        "import_coef": float(beta["Import pressure"]),
        "intercept": float(beta["Intercept"]),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "vector_p_value": float(coef_df.loc[coef_df["term"] == "Local vector pressure", "p_value"].iloc[0]),
        "import_p_value": float(coef_df.loc[coef_df["term"] == "Import pressure", "p_value"].iloc[0]),
        "n_obs": int(n),
        "growth_df": growth_df,
        "simple_regressions": simple_df,
        "coefficient_table": coef_df,
    }


# ============================================================================
# SCENARIO CONTROL ANALYSIS
# ============================================================================

def build_scenario_config():
    levels = [0.40, 0.80]
    scenario_specs = []

    for lev in levels:
        pct = int(round(100 * lev))

        scenario_specs.append({
            "key": f"larvicide_{pct}",
            "family": "Anti-larval spray in CMC",
            "level": pct,
            "label": f"Anti-larval spray {pct}% (Pr,Cn)",
            "params": {"pr_red": lev, "cn_red": lev}
        })

        scenario_specs.append({
            "key": f"adult_control_{pct}",
            "family": "Habitat destruction / adult mosquito control in CMC",
            "level": pct,
            "label": f"Adult mosquito control {pct}%",
            "params": {"adult": lev}
        })

        scenario_specs.append({
            "key": f"human_spray_{pct}",
            "family": "Human anti-mosquito spray / repellents in CMC",
            "level": pct,
            "label": f"Human anti-mosquito spray {pct}%",
            "params": {"nets": lev}
        })

        scenario_specs.append({
            "key": f"isolation_country_{pct}",
            "family": "Dengue patient isolation in CMC + country",
            "level": pct,
            "label": f"Isolation CMC+country {pct}%",
            "params": {"iso": lev, "national_iso": lev}
        })

        scenario_specs.append({
            "key": f"vaccination_country_{pct}",
            "family": "Vaccination in country",
            "level": pct,
            "label": f"Vaccination country {pct}%",
            "params": {"vax": lev, "national_vax": lev}
        })

    return scenario_specs

def run_scenario(df, theta,
                 nets=0.0,
                 pr_red=0.0,
                 cn_red=0.0,
                 habitat=0.0,
                 adult=0.0,
                 vax=0.0,
                 iso=0.0,
                 national_iso=0.0,
                 national_vax=0.0,
                 start_date=None):
    d = df.copy(deep=True)
    d["date"] = pd.to_datetime(d["date"])

    scenario_float_cols = [
        "Dengue",
        "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3",
        "Pop_CMC", "Pop_Area_1", "Pop_Area_2", "Pop_Area_3",
        "RainFall", "RainDays", "Tem", "RelHumid",
        "PrIndex", "CnIndex",
        "import_pressure", "import_pressure_lag1",
        "mech_mean_cases", "hybrid_cases", "pureML_cases",
        "foi_local", "foi_total", "import_seed", "import_seed_rate",
        "growth_rate", "growth_rate_local_contrib", "growth_rate_import_contrib",
        "vector_pressure_frac", "import_pressure_frac",
    ]
    for c in scenario_float_cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)

    if start_date is None:
        start_date = d["date"].min()
    start_date = pd.to_datetime(start_date)

    pre_mask = d["date"] < start_date
    post_mask = d["date"] >= start_date

    pr_red = float(np.clip(pr_red, 0.0, 0.95))
    cn_red = float(np.clip(cn_red, 0.0, 0.95))
    adult = float(np.clip(adult if adult > 0 else habitat, 0.0, 0.95))
    nets = float(np.clip(nets, 0.0, 0.95))
    iso = float(np.clip(iso, 0.0, 0.95))
    national_iso = float(np.clip(national_iso, 0.0, 0.95))
    vax = float(np.clip(vax, 0.0, 0.95))
    national_vax = float(np.clip(national_vax, 0.0, 0.95))

    if pr_red > 0 and "PrIndex" in d.columns:
        d.loc[post_mask, "PrIndex"] = d.loc[post_mask, "PrIndex"] * (1.0 - pr_red)
    if cn_red > 0 and "CnIndex" in d.columns:
        d.loc[post_mask, "CnIndex"] = d.loc[post_mask, "CnIndex"] * (1.0 - cn_red)

    national_factor = (1.0 - national_iso) * (1.0 - national_vax)

    if national_factor < 1.0:
        for i in (1, 2, 3):
            ycol = f"Dengue_Area_{i}"
            if ycol in d.columns:
                d.loc[post_mask, ycol] = d.loc[post_mask, ycol] * national_factor

        if "import_pressure" in d.columns:
            d.loc[post_mask, "import_pressure"] = d.loc[post_mask, "import_pressure"] * national_factor

        if "import_pressure_lag1" in d.columns and "import_pressure" in d.columns:
            d["import_pressure_lag1"] = d["import_pressure"].shift(1).fillna(float(d["import_pressure"].iloc[0]))

    theta_post = np.array(theta, float).copy()

    if nets > 0:
        theta_post[0] = float(theta[0]) * (1.0 - nets)

    if pre_mask.any():
        out_pre = simulate_mech_core(
            theta_post,
            d.loc[pre_mask].reset_index(drop=True),
            init_state=None,
            iso=0.0,
            adult=0.0
        )
        mu_pre, traj_pre, foi_pre, growth_pre, imp_pre, imp_rate_pre, state_pre = out_pre
    else:
        mu_pre = np.array([], float)
        traj_pre = {k: [] for k in ["S", "E", "I", "R", "Sm", "Em", "Im", "M"]}
        foi_pre = {"local": [], "import": [], "total": []}
        growth_pre = {"total": [], "local_contrib": [], "import_contrib": []}
        state_pre = None

    out_post = simulate_mech_core(
        theta_post,
        d.loc[post_mask].reset_index(drop=True),
        init_state=state_pre,
        iso=iso,
        adult=adult
    )
    mu_post, traj_post, foi_post, growth_post, imp_post, imp_rate_post, _state_post = out_post

    mu = np.concatenate([mu_pre, mu_post])

    if vax > 0:
        idx0 = len(mu_pre)
        mu[idx0:] = mu[idx0:] * (1.0 - vax)

    traj = {k: traj_pre[k] + traj_post[k] for k in traj_post.keys()}
    foi = {k: foi_pre[k] + foi_post[k] for k in foi_post.keys()}
    growth = {k: growth_pre[k] + growth_post[k] for k in growth_post.keys()}

    return mu, traj, foi, growth

def plot_intervention_impact(df: pd.DataFrame,
                             theta_hat: np.ndarray,
                             out_dir: Path,
                             obs_overlay: Optional[pd.DataFrame] = None):
    print("\n" + "=" * 70)
    print("INTERVENTION IMPACT ANALYSIS (Starting November 2025)")
    print("=" * 70)

    d = df.copy(deep=True)
    d["date"] = pd.to_datetime(d["date"])
    intervention_start = pd.to_datetime(CONFIG["INTERVENTION_START"])
    post_mask = d["date"] >= intervention_start
    post_indices = np.where(post_mask.to_numpy(dtype=bool))[0]
    scenario_specs = build_scenario_config()

    if len(post_indices) == 0:
        print("WARNING: no rows are available after the intervention start date.")
        empty_results = pd.DataFrame({
            "date": d["date"],
            "baseline_cases": np.nan,
            "baseline_growth": np.nan,
        })
        empty_results.to_csv(out_dir / "intervention_analysis.csv", index=False)
        return empty_results

    base_cases, base_traj, base_foi, base_growth = run_scenario(
        d, theta_hat,
        nets=0.0, pr_red=0.0, cn_red=0.0, habitat=0.0, adult=0.0,
        vax=0.0, iso=0.0, national_iso=0.0, national_vax=0.0,
        start_date=intervention_start,
    )
    base_growth_total = series_growth_rate(base_cases)

    scenario_results = {}
    summary_rows = []
    for spec in scenario_specs:
        cases, traj, foi, growth = run_scenario(
            d, theta_hat,
            start_date=intervention_start,
            **spec["params"],
        )
        growth_total = series_growth_rate(cases)
        scenario_results[spec["key"]] = {
            "cases": cases,
            "traj": traj,
            "foi": foi,
            "growth": growth,
            "growth_total": growth_total,
            "label": spec["label"],
            "family": spec["family"],
            "level": spec["level"],
        }

        total_base = float(np.sum(base_cases[post_indices]))
        total_scenario = float(np.sum(cases[post_indices]))
        case_reduction = 100.0 * (1.0 - total_scenario / max(total_base, 1.0))
        avg_growth_base = float(np.mean(base_growth_total[post_indices]))
        avg_growth_scenario = float(np.mean(growth_total[post_indices]))
        growth_reduction = (
            100.0 * (1.0 - avg_growth_scenario / avg_growth_base)
            if np.isfinite(avg_growth_base) and abs(avg_growth_base) > 1e-8
            else np.nan
        )

        summary_rows.append({
            "scenario_key": spec["key"],
            "family": spec["family"],
            "level_percent": spec["level"],
            "label": spec["label"],
            "total_cases_baseline": total_base,
            "total_cases_scenario": total_scenario,
            "case_reduction_percent": case_reduction,
            "avg_growth_baseline": avg_growth_base,
            "avg_growth_scenario": avg_growth_scenario,
            "growth_reduction_percent": growth_reduction,
        })

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["family", "level_percent"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(out_dir / "intervention_summary_long.csv", index=False)

    intervention_results = pd.DataFrame({
        "date": d["date"],
        "baseline_cases": base_cases,
        "baseline_growth": base_growth_total,
    })
    for spec in scenario_specs:
        key = spec["key"]
        intervention_results[f"{key}_cases"] = scenario_results[key]["cases"]
        intervention_results[f"{key}_growth"] = scenario_results[key]["growth_total"]
    intervention_results.to_csv(out_dir / "intervention_analysis.csv", index=False)

    color_map = {
        "Anti-larval spray in CMC": "#2E7D32",
        "Habitat destruction / adult mosquito control in CMC": "#EF6C00",
        "Human anti-mosquito spray / repellents in CMC": "#1565C0",
        "Dengue patient isolation in CMC + country": "#C62828",
        "Vaccination in country": "#7E57C2",
    }
    linestyle_map = {40: "--", 80: "-"}

    if obs_overlay is None:
        obs_overlay = build_observed_overlay(
            d, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END, warn_missing=False
        )
    else:
        obs_overlay = obs_overlay.copy()
        obs_overlay["date"] = pd.to_datetime(obs_overlay["date"])

    def draw_scenario_figure(mask: pd.Series, title: str, filename: str) -> None:
        indices = np.where(mask.to_numpy(dtype=bool))[0]
        fig, ax = plt.subplots(figsize=(14.5, 6.6))
        ax.plot(
            d.loc[mask, "date"], base_cases[indices],
            color="black", linewidth=2.5, label="Baseline",
        )
        for spec in scenario_specs:
            ax.plot(
                d.loc[mask, "date"],
                scenario_results[spec["key"]]["cases"][indices],
                color=color_map[spec["family"]],
                linestyle=linestyle_map[spec["level"]],
                linewidth=1.65,
                alpha=0.96,
                label=spec["label"],
            )

        # FIXED: Use obs_overlay for Oct 2025-Jul 2026 data
        if obs_overlay is not None and not obs_overlay.empty:
            obs = obs_overlay[
                (obs_overlay["date"] >= d.loc[mask, "date"].min())
                & (obs_overlay["date"] <= d.loc[mask, "date"].max())
            ]
            if not obs.empty:
                ax.plot(
                    obs["date"], obs["observed_cases"],
                    color=OBSERVED_NOV2025_COLOR, linewidth=2.2,
                    marker="o", markersize=6.2,
                    markerfacecolor="white", markeredgewidth=1.2,
                    label="Observed cases (Oct 2025-Jul 2026)",
                    zorder=8,
                )

        ax.axvline(
            intervention_start, color="#D32F2F", linestyle=":",
            linewidth=2.0, label="Intervention start",
        )
        style_publication_axis(ax, title, "Date", "Monthly dengue cases", grid_axis=None)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, 1.18),
            ncol=3, fontsize=8.5, frameon=True,
        )
        fig.subplots_adjust(top=0.78)
        savefig(out_dir / filename, fig=fig)
        show_or_close(fig)
        plt.close(fig)

    draw_scenario_figure(
        d["date"] >= pd.to_datetime("2023-01-01"),
        "Mechanistic intervention scenarios with observed cases (Oct 2025-Jul 2026)",
        "scenario_cases_all_with_observed.png",
    )
    draw_scenario_figure(
        (d["date"] >= pd.to_datetime("2025-11-01"))
        & (d["date"] <= pd.to_datetime("2026-07-01")),
        "Mechanistic intervention scenarios, Oct 2025-Jul 2026",
        "scenario_cases_zoom_Oct2025_Jul2026_with_observed.png",
    )

    families = summary_df["family"].drop_duplicates().tolist()
    x = np.arange(len(families), dtype=float)
    width = 0.35
    case40 = [
        float(summary_df[(summary_df["family"] == fam) & (summary_df["level_percent"] == 40)]["case_reduction_percent"].iloc[0])
        for fam in families
    ]
    case80 = [
        float(summary_df[(summary_df["family"] == fam) & (summary_df["level_percent"] == 80)]["case_reduction_percent"].iloc[0])
        for fam in families
    ]

    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    bars40 = ax.bar(x - width / 2, case40, width, label="40% control",
                    color="#5B9BD5", edgecolor="0.2", linewidth=0.5)
    bars80 = ax.bar(x + width / 2, case80, width, label="80% control",
                    color="#ED7D31", edgecolor="0.2", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([wrap_label(f, width=22) for f in families])
    ax.axhline(0.0, color="0.45", linewidth=0.8)
    style_publication_axis(
        ax,
        "Projected case reduction by intervention family",
        "Intervention family",
        "Case reduction (%)",
        grid_axis=None,
    )
    ax.legend(loc="upper left")
    for bars in (bars40, bars80):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.margins(y=0.12)
    finalize_figure(fig, out_dir / "scenario_case_reduction_bar.png")

    print(f"✓ Saved intervention analysis: {out_dir / 'intervention_analysis.csv'}")
    print(f"✓ Saved intervention summary: {out_dir / 'intervention_summary_long.csv'}")
    return intervention_results


# ============================================================================
# HYBRID FORECAST
# ============================================================================

def hybrid_forecast_distribution(df_all: pd.DataFrame,
                                 mu_cases: np.ndarray,
                                 hybrid_model,
                                 medians: pd.Series,
                                 months: int = 12,
                                 B: Optional[int] = None,
                                 log_sd: Optional[float] = None,
                                 seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    months = int(months)
    B = int(CONFIG.get("FORECAST_BOOTSTRAPS", 200) if B is None else B)
    log_sd = float(CONFIG.get("FORECAST_LOG_SD", 0.25) if log_sd is None else log_sd)
    seed = int(CONFIG.get("FORECAST_SEED", 2026) if seed is None else seed)

    if months < 1:
        raise ValueError("months must be at least 1")
    if B < 2:
        raise ValueError("B must be at least 2 to calculate a predictive interval")
    if len(df_all) < months:
        raise ValueError("df_all contains fewer rows than the requested forecast months")

    mu_cases = np.asarray(mu_cases, dtype=float)
    if len(mu_cases) != len(df_all):
        raise ValueError("mu_cases and df_all must have the same length")

    X_all = make_features(
        df_all,
        dengue_for_lags=None,
        lag_max=CONFIG["LAG_MAX"],
        roll_windows=CONFIG["ROLL_WINDOWS"],
        mode="hybrid",
    )
    feature_names = list(
        getattr(hybrid_model, "feature_names_in_", list(medians.index))
    )
    X_all = X_all.reindex(columns=feature_names)
    X_all = fill_with_medians(X_all, medians)

    residual_hat = np.asarray(hybrid_model.predict(X_all), dtype=float)
    base_log = np.log1p(np.maximum(mu_cases, 1e-6)) + residual_hat
    future_base_log = base_log[-months:]
    deterministic_center = np.maximum(np.expm1(future_base_log), 0.0)

    rng = np.random.default_rng(seed)
    eps = rng.normal(loc=0.0, scale=log_sd, size=(B, months))
    draws = np.maximum(np.expm1(future_base_log[None, :] + eps), 0.0)

    mean_forecast = np.mean(draws, axis=0)
    lower_90 = np.percentile(draws, 5.0, axis=0)
    upper_90 = np.percentile(draws, 95.0, axis=0)
    return mean_forecast, lower_90, upper_90, deterministic_center

def forecast_with_ci(df, theta, hybrid_model, medians, B=None):
    months = int(CONFIG.get("FORECAST_MONTHS", 12))
    future = build_future(df, months)
    df_all = pd.concat([df, future], ignore_index=True)

    mu = simulate_mech(theta, df_all)[0]
    df_all["mech_mean_cases"] = np.asarray(mu, dtype=float)

    mean_f, lo_f, hi_f, _center = hybrid_forecast_distribution(
        df_all=df_all,
        mu_cases=mu,
        hybrid_model=hybrid_model,
        medians=medians,
        months=months,
        B=B,
    )
    return future["date"].reset_index(drop=True), mean_f, lo_f, hi_f


# ============================================================================
# EXTENDED PREDICTIONS WITH FUTURE
# ============================================================================

def extend_predictions_with_future(df_hist: pd.DataFrame,
                                   theta_hat: np.ndarray,
                                   best_res_model,
                                   best_pure_model,
                                   hyb_medians: pd.Series,
                                   pure_medians: pd.Series,
                                   months: int = 12) -> pd.DataFrame:
    historical = df_hist.copy().reset_index(drop=True)
    historical["date"] = pd.to_datetime(historical["date"])
    future = build_future(historical, months=months)
    extended = pd.concat([historical, future], ignore_index=True)
    extended["date"] = pd.to_datetime(extended["date"])

    numeric_cols = [
        "Dengue", "RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex",
        "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3",
        "Pop_CMC", "Pop_Area_1", "Pop_Area_2", "Pop_Area_3",
        "import_pressure", "import_pressure_lag1",
    ]
    for col in numeric_cols:
        if col in extended.columns:
            extended[col] = pd.to_numeric(extended[col], errors="coerce").astype(float)

    mech_out = simulate_mech(theta_hat, extended)
    mu_cases, _traj, foi, growth, imp_seed, imp_rate = mech_out
    extended["mech_mean_cases"] = np.asarray(mu_cases, dtype=float)
    extended["foi_local"] = np.asarray(foi["local"], dtype=float)
    extended["foi_total"] = np.asarray(foi["total"], dtype=float)
    extended["import_seed"] = np.asarray(imp_seed, dtype=float)
    extended["import_seed_rate"] = np.asarray(imp_rate, dtype=float)
    extended["growth_rate"] = np.asarray(growth["total"], dtype=float)
    extended["growth_rate_local_contrib"] = np.asarray(growth["local_contrib"], dtype=float)
    extended["growth_rate_import_contrib"] = np.asarray(growth["import_contrib"], dtype=float)
    denominator = (
        extended["foi_local"].to_numpy(dtype=float)
        + extended["import_seed_rate"].to_numpy(dtype=float)
        + 1e-12
    )
    extended["vector_pressure_frac"] = extended["foi_local"].to_numpy(dtype=float) / denominator
    extended["import_pressure_frac"] = extended["import_seed_rate"].to_numpy(dtype=float) / denominator

    n_hist = len(historical)
    n_total = len(extended)

    # Hybrid forecast
    hybrid_pred = np.full(n_total, np.nan, dtype=float)
    hybrid_lo = np.full(n_total, np.nan, dtype=float)
    hybrid_hi = np.full(n_total, np.nan, dtype=float)
    hybrid_center = np.full(n_total, np.nan, dtype=float)

    hybrid_pred[:n_hist] = pd.to_numeric(
        historical["hybrid_cases"], errors="coerce"
    ).to_numpy(dtype=float)

    mean_f, lo_f, hi_f, center_f = hybrid_forecast_distribution(
        df_all=extended,
        mu_cases=np.asarray(mu_cases, dtype=float),
        hybrid_model=best_res_model,
        medians=hyb_medians,
        months=months,
        B=CONFIG.get("FORECAST_BOOTSTRAPS", 200),
        log_sd=CONFIG.get("FORECAST_LOG_SD", 0.25),
        seed=CONFIG.get("FORECAST_SEED", 2026),
    )
    hybrid_pred[n_hist:] = mean_f
    hybrid_lo[n_hist:] = lo_f
    hybrid_hi[n_hist:] = hi_f
    hybrid_center[n_hist:] = center_f

    # Pure ML forecast
    pure_pred = np.full(n_total, np.nan, dtype=float)
    pure_pred[:n_hist] = pd.to_numeric(
        historical["pureML_cases"], errors="coerce"
    ).to_numpy(dtype=float)
    pure_features = list(
        getattr(best_pure_model, "feature_names_in_", list(pure_medians.index))
    )

    for t in range(n_hist, n_total):
        Xp = make_features(
            extended.iloc[:t + 1].copy(),
            dengue_for_lags=pure_pred[:t + 1],
            lag_max=CONFIG["LAG_MAX"],
            roll_windows=CONFIG["ROLL_WINDOWS"],
            mode="pure",
        ).iloc[[t]]
        Xp = Xp.reindex(columns=pure_features)
        Xp = fill_with_medians(Xp, pure_medians)
        pure_pred[t] = max(np.expm1(float(best_pure_model.predict(Xp)[0])), 0.0)

    extended["hybrid_cases"] = hybrid_pred
    extended["hybrid_pi90_lo"] = hybrid_lo
    extended["hybrid_pi90_hi"] = hybrid_hi
    extended["hybrid_deterministic_center"] = hybrid_center
    extended["pureML_cases"] = pure_pred
    extended["forecast_source"] = np.where(
        np.arange(n_total) < n_hist,
        "historical fitted/walk-forward prediction",
        "unified 12-month forecast",
    )
    return extended


# ============================================================================
# EXTERNAL VALIDATION FIGURES - FIXED TO SHOW NOV 2025+ DATA
# ============================================================================

def build_2026_prediction_table(df_extended: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    Build the single authoritative external-validation table for October 2025-July 2026.

    October 2025 is obtained from the historical dataset row. October 2025-July 2026
    are obtained from the manual observation dictionary, with finite manual values
    overriding any duplicate dataframe values. All figures and metrics use this table.
    """
    ext = df_extended.copy()
    ext["date"] = pd.to_datetime(ext["date"])

    observed = build_observed_overlay(
        ext, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END,
        warn_missing=True,
    )
    expected = pd.date_range(EXTERNAL_VALIDATION_START, EXTERNAL_VALIDATION_END, freq="MS")
    missing_obs = expected.difference(pd.DatetimeIndex(observed["date"]))
    if len(missing_obs) > 0:
        raise RuntimeError(
            "External-validation observations are missing for: "
            + ", ".join(d.strftime("%Y-%m-%d") for d in missing_obs)
        )

    prediction_cols = [
        "date", "mech_mean_cases", "hybrid_cases", "pureML_cases",
        "hybrid_pi90_lo", "hybrid_pi90_hi", "hybrid_deterministic_center",
        "forecast_source",
    ]
    prediction_cols = [c for c in prediction_cols if c in ext.columns]
    predictions = (
        ext[prediction_cols].copy()
        .drop_duplicates("date", keep="last")
    )

    table = observed.merge(predictions, on="date", how="left", validate="one_to_one")
    table = table.sort_values("date").reset_index(drop=True)
    required_prediction_cols = ["mech_mean_cases", "hybrid_cases", "pureML_cases"]
    if table[required_prediction_cols].isna().any().any():
        missing = table.loc[
            table[required_prediction_cols].isna().any(axis=1), "date"
        ]
        raise RuntimeError(
            "Missing model predictions for external-validation dates: "
            + ", ".join(d.strftime("%Y-%m-%d") for d in missing)
        )

    table["month"] = table["date"].dt.strftime("%b")
    table["month_year"] = table["date"].dt.strftime("%b %Y")
    table["year_month"] = table["date"].dt.strftime("%Y-%m")
    table["period_role"] = np.where(
        table["date"] <= pd.Timestamp(df_extended.loc[df_extended["Dengue"].notna(), "date"].max()),
        "historical observed month",
        "prospective forecast month",
    )
    table["hybrid_error_observed_minus_predicted"] = table["observed_cases"] - table["hybrid_cases"]
    table["hybrid_absolute_error"] = np.abs(table["hybrid_error_observed_minus_predicted"])
    table.to_csv(out_dir / "external_validation_Oct2025_Jul2026_predictions.csv", index=False)

    metric_rows = []
    y = table["observed_cases"].to_numpy(dtype=float)
    for model_name, model_col, _color in MODEL_SPECS:
        pred = table[model_col].to_numpy(dtype=float)
        m = metrics_dict(y, pred)
        reg = linregress(y, pred)
        metric_rows.append({
            "Model": model_name,
            "validation_period": EXTERNAL_VALIDATION_LABEL,
            "n_months": len(y),
            "predictive_R2": m["R2"],
            "regression_R2": float(reg.rvalue ** 2),
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
            "MAPE_percent": m["MAPE_%"],
            "regression_slope": float(reg.slope),
            "regression_intercept": float(reg.intercept),
            "Pearson_r": float(reg.rvalue),
            "regression_p_value": float(reg.pvalue),
            "mean_bias_predicted_minus_observed": float(np.mean(pred - y)),
            "observed_total": float(np.sum(y)),
            "predicted_total": float(np.sum(pred)),
        })
    metrics_external = pd.DataFrame(metric_rows)
    metrics_external.to_csv(
        out_dir / "external_validation_Oct2025_Jul2026_metrics_all_models.csv", index=False
    )
    return table


def plot_single_model_test_plus_2026(
        df_hist: pd.DataFrame,
        test_mask: pd.Series,
        table_2026: pd.DataFrame,
        model_name: str,
        model_col: str,
        model_color: str,
        out_dir: Path,
) -> pd.DataFrame:
    """
    Observed-versus-predicted scatter plot for:

    1. Original held-out test period.
    2. Prospective external period not already included in the test set.
    3. Combined test + prospective external period.

    The figure reports:
    - Regression R² = Pearson r²
    - Predictive R² = sklearn r2_score
    - Calibration slope, ideal value = 1
    - Calibration intercept, ideal value = 0
    - Lin's concordance correlation coefficient, ideal value = 1
    - RMSE

    Two fitted regression lines are shown:
    - Test-only regression
    - Combined test + prospective regression

    The dashed diagonal is the ideal 1:1 agreement line.
    """

    # ======================================================================
    # Internal helper: Lin's concordance correlation coefficient
    # ======================================================================
    def concordance_correlation_coefficient(observed, predicted):
        """
        Lin's concordance correlation coefficient.

        CCC = 1 means perfect agreement around the 1:1 line.
        """
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)

        valid = np.isfinite(observed) & np.isfinite(predicted)
        observed = observed[valid]
        predicted = predicted[valid]

        if len(observed) < 2:
            return np.nan

        mean_observed = float(np.mean(observed))
        mean_predicted = float(np.mean(predicted))

        variance_observed = float(np.var(observed, ddof=1))
        variance_predicted = float(np.var(predicted, ddof=1))
        covariance = float(
            np.cov(observed, predicted, ddof=1)[0, 1]
        )

        denominator = (
            variance_observed
            + variance_predicted
            + (mean_observed - mean_predicted) ** 2
        )

        if not np.isfinite(denominator) or denominator <= 0:
            return np.nan

        return float(2.0 * covariance / denominator)

    # ======================================================================
    # Internal helper: regression statistics
    # ======================================================================
    def calculate_regression_statistics(observed, predicted):
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)

        valid = np.isfinite(observed) & np.isfinite(predicted)
        observed = observed[valid]
        predicted = predicted[valid]

        if len(observed) < 2:
            raise ValueError(
                "At least two finite observed-predicted pairs are required."
            )

        if np.std(observed) <= 1e-12:
            raise ValueError(
                "Observed values have no variation; regression is undefined."
            )

        if np.std(predicted) <= 1e-12:
            raise ValueError(
                "Predicted values have no variation; regression is undefined."
            )

        regression = linregress(observed, predicted)
        predictive_metrics = metrics_dict(observed, predicted)
        ccc = concordance_correlation_coefficient(
            observed,
            predicted,
        )

        return {
            "regression": regression,
            "n": int(len(observed)),
            "regression_R2": float(regression.rvalue ** 2),
            "predictive_R2": float(predictive_metrics["R2"]),
            "slope": float(regression.slope),
            "intercept": float(regression.intercept),
            "Pearson_r": float(regression.rvalue),
            "regression_p_value": float(regression.pvalue),
            "slope_standard_error": float(regression.stderr),
            "Lin_CCC": float(ccc),
            "RMSE": float(predictive_metrics["RMSE"]),
            "MAE": float(predictive_metrics["MAE"]),
            "MAPE_percent": float(predictive_metrics["MAPE_%"]),
        }

    # ======================================================================
    # Prepare original held-out test data
    # ======================================================================
    required_historical_columns = [
        "date",
        "Dengue",
        model_col,
    ]

    missing_historical_columns = [
        column
        for column in required_historical_columns
        if column not in df_hist.columns
    ]

    if missing_historical_columns:
        raise KeyError(
            "Historical dataframe is missing required columns: "
            + ", ".join(missing_historical_columns)
        )

    test_data = df_hist.loc[
        test_mask,
        required_historical_columns,
    ].copy()

    test_data["date"] = pd.to_datetime(
        test_data["date"],
        errors="coerce",
    )
    test_data["Dengue"] = pd.to_numeric(
        test_data["Dengue"],
        errors="coerce",
    )
    test_data[model_col] = pd.to_numeric(
        test_data[model_col],
        errors="coerce",
    )

    test_data = (
        test_data
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["date", "Dengue", model_col])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(test_data) < 2:
        print(
            f"WARNING: fewer than two held-out test observations were "
            f"available for {model_name}."
        )
        return pd.DataFrame()

    # ======================================================================
    # Prepare external-validation data
    # ======================================================================
    required_external_columns = [
        "date",
        "observed_cases",
        model_col,
    ]

    missing_external_columns = [
        column
        for column in required_external_columns
        if column not in table_2026.columns
    ]

    if missing_external_columns:
        raise KeyError(
            "External-validation table is missing required columns: "
            + ", ".join(missing_external_columns)
        )

    external_data = table_2026[
        required_external_columns
    ].copy()

    external_data["date"] = pd.to_datetime(
        external_data["date"],
        errors="coerce",
    )
    external_data["observed_cases"] = pd.to_numeric(
        external_data["observed_cases"],
        errors="coerce",
    )
    external_data[model_col] = pd.to_numeric(
        external_data[model_col],
        errors="coerce",
    )

    external_data = (
        external_data
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["date", "observed_cases", model_col])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    external_data["month"] = (
        external_data["date"].dt.strftime("%b")
    )

    # ======================================================================
    # Remove dates already included in the original held-out test period
    #
    # This prevents October 2025 or other overlapping months from being
    # included twice in the combined analysis.
    # ======================================================================
    test_dates = pd.DatetimeIndex(test_data["date"])

    prospective_data = external_data.loc[
        ~external_data["date"].isin(test_dates)
    ].copy()

    prospective_data = (
        prospective_data
        .sort_values("date")
        .reset_index(drop=True)
    )

    # ======================================================================
    # Convert data to arrays
    # ======================================================================
    test_observed = test_data[
        "Dengue"
    ].to_numpy(dtype=float)

    test_predicted = test_data[
        model_col
    ].to_numpy(dtype=float)

    prospective_observed = prospective_data[
        "observed_cases"
    ].to_numpy(dtype=float)

    prospective_predicted = prospective_data[
        model_col
    ].to_numpy(dtype=float)

    combined_observed = np.concatenate([
        test_observed,
        prospective_observed,
    ])

    combined_predicted = np.concatenate([
        test_predicted,
        prospective_predicted,
    ])

    # ======================================================================
    # Calculate test-only and combined statistics
    # ======================================================================
    test_statistics = calculate_regression_statistics(
        test_observed,
        test_predicted,
    )

    combined_statistics = calculate_regression_statistics(
        combined_observed,
        combined_predicted,
    )

    test_regression = test_statistics["regression"]
    combined_regression = combined_statistics["regression"]

    # ======================================================================
    # Save complete numerical results
    # ======================================================================
    metrics_table = pd.DataFrame([
        {
            "Model": model_name,
            "Period": "Held-out test",
            "n": test_statistics["n"],

            "regression_R2": test_statistics["regression_R2"],
            "predictive_R2": test_statistics["predictive_R2"],

            "calibration_slope": test_statistics["slope"],
            "ideal_slope": 1.0,
            "slope_minus_1": test_statistics["slope"] - 1.0,

            "calibration_intercept": test_statistics["intercept"],
            "ideal_intercept": 0.0,
            "intercept_minus_0": test_statistics["intercept"],

            "Lin_CCC": test_statistics["Lin_CCC"],
            "Pearson_r": test_statistics["Pearson_r"],
            "regression_p_value": test_statistics[
                "regression_p_value"
            ],
            "slope_standard_error": test_statistics[
                "slope_standard_error"
            ],

            "RMSE": test_statistics["RMSE"],
            "MAE": test_statistics["MAE"],
            "MAPE_percent": test_statistics["MAPE_percent"],
        },
        {
            "Model": model_name,
            "Period": "Held-out test plus prospective external",
            "n": combined_statistics["n"],

            "regression_R2": combined_statistics[
                "regression_R2"
            ],
            "predictive_R2": combined_statistics[
                "predictive_R2"
            ],

            "calibration_slope": combined_statistics["slope"],
            "ideal_slope": 1.0,
            "slope_minus_1": (
                combined_statistics["slope"] - 1.0
            ),

            "calibration_intercept": combined_statistics[
                "intercept"
            ],
            "ideal_intercept": 0.0,
            "intercept_minus_0": combined_statistics[
                "intercept"
            ],

            "Lin_CCC": combined_statistics["Lin_CCC"],
            "Pearson_r": combined_statistics["Pearson_r"],
            "regression_p_value": combined_statistics[
                "regression_p_value"
            ],
            "slope_standard_error": combined_statistics[
                "slope_standard_error"
            ],

            "RMSE": combined_statistics["RMSE"],
            "MAE": combined_statistics["MAE"],
            "MAPE_percent": combined_statistics[
                "MAPE_percent"
            ],
        },
    ])

    safe_model_name = (
        str(model_col)
        .replace(" ", "_")
        .replace("/", "_")
    )

    metrics_path = (
        Path(out_dir)
        / f"agreement_metrics_test_plus_external_{safe_model_name}.csv"
    )

    metrics_table.to_csv(
        metrics_path,
        index=False,
    )

    # ======================================================================
    # Set common x and y limits
    # ======================================================================
    upper_limit = 1.08 * max(
        float(np.nanmax(combined_observed)),
        float(np.nanmax(combined_predicted)),
        1.0,
    )

    regression_x = np.linspace(
        0.0,
        upper_limit,
        300,
    )

    # ======================================================================
    # Create figure
    # ======================================================================
    fig, ax = plt.subplots(
        figsize=(7.7, 7.0)
    )

    # Held-out test observations
    ax.scatter(
        test_observed,
        test_predicted,
        s=48,
        marker="o",
        facecolor=model_color,
        edgecolor="white",
        linewidth=0.65,
        alpha=0.70,
        label=(
            f"Held-out test period "
            f"(n={len(test_observed)})"
        ),
        zorder=3,
    )

    # Prospective external observations
    if len(prospective_data) > 0:
        ax.scatter(
            prospective_observed,
            prospective_predicted,
            s=105,
            marker="D",
            facecolor=EXTERNAL_2026_COLOR,
            edgecolor="black",
            linewidth=0.75,
            alpha=0.96,
            label=(
                f"Prospective external period "
                f"(n={len(prospective_observed)})"
            ),
            zorder=6,
        )

        # Add month labels
        for row in prospective_data.itertuples(index=False):
            ax.annotate(
                str(row.month),
                xy=(
                    float(row.observed_cases),
                    float(getattr(row, model_col)),
                ),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=8.3,
                color="0.12",
                zorder=7,
            )

    # ======================================================================
    # Ideal 1:1 agreement line
    # ======================================================================
    ax.plot(
        regression_x,
        regression_x,
        color="0.48",
        linestyle="--",
        linewidth=1.45,
        label="Ideal 1:1 agreement: predicted = observed",
        zorder=1,
    )

    # ======================================================================
    # Test-only fitted regression line
    # ======================================================================
    test_regression_y = (
        test_regression.intercept
        + test_regression.slope * regression_x
    )

    ax.plot(
        regression_x,
        test_regression_y,
        color=model_color,
        linestyle=":",
        linewidth=1.9,
        label=(
            "Test regression: "
            f"y={test_regression.intercept:.1f}"
            f"{test_regression.slope:+.3f}x; "
            f"R²={test_statistics['regression_R2']:.3f}"
        ),
        zorder=2,
    )

    # ======================================================================
    # Combined fitted regression line
    # ======================================================================
    combined_regression_y = (
        combined_regression.intercept
        + combined_regression.slope * regression_x
    )

    ax.plot(
        regression_x,
        combined_regression_y,
        color="0.10",
        linestyle="-",
        linewidth=2.05,
        label=(
            "Test + external regression: "
            f"y={combined_regression.intercept:.1f}"
            f"{combined_regression.slope:+.3f}x; "
            f"R²={combined_statistics['regression_R2']:.3f}"
        ),
        zorder=4,
    )

    # ======================================================================
    # Axis formatting
    # ======================================================================
    ax.set_xlim(
        0.0,
        upper_limit,
    )
    ax.set_ylim(
        0.0,
        upper_limit,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    style_publication_axis(
        ax,
        (
            f"{model_name}: held-out test and prospective "
            f"external validation"
        ),
        "Observed monthly cases",
        "Predicted monthly cases",
        grid_axis=None,
    )

    # ======================================================================
    # Statistics box
    # ======================================================================
    statistics_text = (
        "Held-out test\n"
        f"Regression R² = "
        f"{test_statistics['regression_R2']:.3f}\n"
        f"Predictive R² = "
        f"{test_statistics['predictive_R2']:.3f}\n"
        f"Slope = {test_statistics['slope']:.3f} "
        f"(ideal 1.000)\n"
        f"Intercept = {test_statistics['intercept']:.1f} "
        f"(ideal 0.0)\n"
        f"CCC = {test_statistics['Lin_CCC']:.3f}\n"
        f"RMSE = {test_statistics['RMSE']:.1f}\n"
        "\n"
        "Test + prospective external\n"
        f"Regression R² = "
        f"{combined_statistics['regression_R2']:.3f}\n"
        f"Predictive R² = "
        f"{combined_statistics['predictive_R2']:.3f}\n"
        f"Slope = {combined_statistics['slope']:.3f} "
        f"(ideal 1.000)\n"
        f"Intercept = {combined_statistics['intercept']:.1f} "
        f"(ideal 0.0)\n"
        f"CCC = {combined_statistics['Lin_CCC']:.3f}\n"
        f"RMSE = {combined_statistics['RMSE']:.1f}"
    )

    ax.text(
        0.98,
        0.025,
        statistics_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.42",
            facecolor="white",
            edgecolor="0.50",
            linewidth=0.8,
            alpha=0.95,
        ),
        zorder=10,
    )

    # ======================================================================
    # Legend
    # ======================================================================
    ax.legend(
        loc="upper left",
        fontsize=7.8,
        frameon=True,
        framealpha=0.95,
    )

    # ======================================================================
    # Save and display
    # ======================================================================
    figure_path = (
        Path(out_dir)
        / f"scatter_test_plus_external_agreement_{safe_model_name}.png"
    )

    finalize_figure(
        fig,
        figure_path,
    )

    print(
        f"✓ Saved {model_name} agreement figure: "
        f"{figure_path}"
    )
    print(
        f"✓ Saved {model_name} agreement metrics: "
        f"{metrics_path}"
    )

    print(
        f"\n{model_name} — held-out test:"
        f"\n  Regression R² = "
        f"{test_statistics['regression_R2']:.4f}"
        f"\n  Predictive R² = "
        f"{test_statistics['predictive_R2']:.4f}"
        f"\n  Slope = {test_statistics['slope']:.4f}"
        f"\n  Intercept = {test_statistics['intercept']:.4f}"
        f"\n  Lin CCC = {test_statistics['Lin_CCC']:.4f}"
    )

    print(
        f"\n{model_name} — test plus prospective external:"
        f"\n  Regression R² = "
        f"{combined_statistics['regression_R2']:.4f}"
        f"\n  Predictive R² = "
        f"{combined_statistics['predictive_R2']:.4f}"
        f"\n  Slope = {combined_statistics['slope']:.4f}"
        f"\n  Intercept = {combined_statistics['intercept']:.4f}"
        f"\n  Lin CCC = {combined_statistics['Lin_CCC']:.4f}"
    )

    return metrics_table
    # ----------------------------------------------------------------------
    # Determine common plotting range
    # ----------------------------------------------------------------------
    upper = 1.08 * max(
        float(np.nanmax(combined_obs)),
        float(np.nanmax(combined_pred)),
        1.0,
    )

    xline = np.linspace(
        0.0,
        upper,
        300,
    )

    # ----------------------------------------------------------------------
    # Create figure
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(
        figsize=(7.4, 6.7)
    )

    # Original held-out test observations
    ax.scatter(
        test_obs,
        test_pred,
        s=48,
        marker="o",
        facecolor=model_color,
        edgecolor="white",
        linewidth=0.65,
        alpha=0.68,
        label=f"Held-out test period (n={len(test_obs)})",
        zorder=3,
    )

    # Prospective external observations
    if len(prospective_data) > 0:
        ax.scatter(
            prospective_obs,
            prospective_pred,
            s=100,
            marker="D",
            facecolor=EXTERNAL_2026_COLOR,
            edgecolor="black",
            linewidth=0.70,
            alpha=0.95,
            label=(
                f"Prospective external period "
                f"(n={len(prospective_obs)})"
            ),
            zorder=5,
        )

        # Add month labels to prospective observations
        for row in prospective_data.itertuples(index=False):
            observed_value = float(row.observed_cases)
            predicted_value = float(getattr(row, model_col))

            ax.annotate(
                row.month,
                xy=(observed_value, predicted_value),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=8.3,
                color="0.15",
                zorder=6,
            )

    # One-to-one agreement line
    ax.plot(
        [0.0, upper],
        [0.0, upper],
        color="0.50",
        linestyle="--",
        linewidth=1.25,
        label="1:1 agreement",
        zorder=1,
    )

    # Test-only regression line
    ax.plot(
        xline,
        test_reg.intercept + test_reg.slope * xline,
        color=model_color,
        linestyle=":",
        linewidth=1.8,
        label=(
            f"Test regression "
            f"(R²={test_regression_r2:.3f})"
        ),
        zorder=2,
    )

    # Combined test plus prospective regression line
    ax.plot(
        xline,
        combined_reg.intercept + combined_reg.slope * xline,
        color="0.12",
        linestyle="-",
        linewidth=1.9,
        label=(
            f"Test + prospective regression "
            f"(R²={combined_regression_r2:.3f})"
        ),
        zorder=4,
    )

    # ----------------------------------------------------------------------
    # Axes and title
    # ----------------------------------------------------------------------
    ax.set_xlim(
        0.0,
        upper,
    )
    ax.set_ylim(
        0.0,
        upper,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    style_publication_axis(
        ax,
        (
            f"{model_name}: held-out test and prospective "
            f"external validation"
        ),
        "Observed monthly cases",
        "Predicted monthly cases",
        grid_axis=None,
    )

    # ----------------------------------------------------------------------
    # Statistics annotation
    # ----------------------------------------------------------------------
    statistics_text = (
        f"Test regression R² = {test_regression_r2:.3f} "
        f"(n={len(test_obs)})\n"
        f"Test + prospective regression R² = "
        f"{combined_regression_r2:.3f} "
        f"(n={len(combined_obs)})\n"
        f"Test RMSE = {test_metrics['RMSE']:.1f}\n"
        f"Combined RMSE = {combined_metrics['RMSE']:.1f}"
    )

    ax.text(
        0.98,
        0.03,
        statistics_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.7,
        bbox=dict(
            boxstyle="round,pad=0.40",
            facecolor="white",
            edgecolor="0.55",
            linewidth=0.8,
            alpha=0.94,
        ),
        zorder=10,
    )

    ax.legend(
        loc="upper left",
        fontsize=8.1,
        frameon=True,
        framealpha=0.95,
    )

    # ----------------------------------------------------------------------
    # Save and display figure
    # ----------------------------------------------------------------------
    figure_path = (
        Path(out_dir)
        / f"scatter_test_plus_external_regression_{safe_model_name}.png"
    )

    finalize_figure(
        fig,
        figure_path,
    )

    print(
        f"✓ Saved {model_name} regression figure: {figure_path}"
    )
    print(
        f"✓ Saved {model_name} regression metrics: {metrics_path}"
    )

    return metrics_table


def plot_single_model_2026_scatter(table_2026: pd.DataFrame,
                                   model_name: str,
                                   model_col: str,
                                   model_color: str,
                                   out_dir: Path) -> None:
    """Stand-alone Oct 2025-Jul 2026 observed-versus-predicted regression figure."""
    obs = table_2026["observed_cases"].to_numpy(dtype=float)
    pred = table_2026[model_col].to_numpy(dtype=float)
    metric = metrics_dict(obs, pred); reg = linregress(obs, pred)
    upper = 1.08 * max(float(np.max(obs)), float(np.max(pred)), 1.0)
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(obs, pred, s=95, color=model_color, edgecolor="black", linewidth=0.6, zorder=4)
    for row in table_2026.itertuples(index=False):
        ax.annotate(row.month, (row.observed_cases, getattr(row, model_col)),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.plot([0, upper], [0, upper], color="0.5", linestyle="--", linewidth=1.25, label="1:1 agreement")
    xline = np.linspace(0, upper, 200)
    ax.plot(xline, reg.intercept + reg.slope * xline, color=EXTERNAL_2026_COLOR, linewidth=1.8, label="Regression")
    ax.set_xlim(0, upper); ax.set_ylim(0, upper); ax.set_aspect("equal", adjustable="box")
    style_publication_axis(ax, f"{model_name}: external validation, {EXTERNAL_VALIDATION_LABEL}",
                           "Observed monthly cases", "Predicted monthly cases")
    ax.text(0.98, 0.03,
            f"Predictive R² = {metric['R2']:.3f}\nRegression R² = {reg.rvalue ** 2:.3f}\n"
            f"RMSE = {metric['RMSE']:.1f}\nMAE = {metric['MAE']:.1f}\n"
            f"MAPE = {metric['MAPE_%']:.1f}%\nSlope = {reg.slope:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.7,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.55", alpha=0.92))
    ax.legend(loc="upper left", fontsize=8.7)
    finalize_figure(fig, out_dir / f"scatter_Oct2025_Jul2026_{model_col}.png")

def plot_single_model_2026_bar(table_2026: pd.DataFrame,
                               model_name: str,
                               model_col: str,
                               model_color: str,
                               out_dir: Path) -> None:
    """Stand-alone paired bar chart for October 2025-July 2026."""
    obs = table_2026["observed_cases"].to_numpy(dtype=float)
    pred = table_2026[model_col].to_numpy(dtype=float)
    x = np.arange(len(table_2026), dtype=float); width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    bars_obs = ax.bar(x-width/2, obs, width, color=OBSERVED_COLOR, edgecolor="0.15", linewidth=0.5, label="Observed")
    bars_pred = ax.bar(x+width/2, pred, width, color=model_color, edgecolor="0.15", linewidth=0.5, label=f"{model_name} prediction")
    ax.set_xticks(x); ax.set_xticklabels(table_2026["month_year"], rotation=35, ha="right")
    style_publication_axis(ax, f"{model_name}: observed and predicted cases, {EXTERNAL_VALIDATION_LABEL}", "Month", "Monthly dengue cases")
    ax.legend(loc="upper left"); ax.margins(y=0.12)
    for bars in (bars_obs, bars_pred):
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=7.3)
    finalize_figure(fig, out_dir / f"bar_Oct2025_Jul2026_{model_col}.png")

def plot_2026_all_models_bar(table_2026: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart comparing all models for October 2025-July 2026."""
    x = np.arange(len(table_2026), dtype=float); width = 0.19
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    ax.bar(x-1.5*width, table_2026["observed_cases"], width, color=OBSERVED_COLOR, label="Observed")
    ax.bar(x-0.5*width, table_2026["mech_mean_cases"], width, color=MODEL_COLOR["Mechanistic"], label="Mechanistic")
    ax.bar(x+0.5*width, table_2026["hybrid_cases"], width, color=MODEL_COLOR["Hybrid"], label="Hybrid")
    ax.bar(x+1.5*width, table_2026["pureML_cases"], width, color=MODEL_COLOR["Pure ML"], label="Pure ML")
    ax.set_xticks(x); ax.set_xticklabels(table_2026["month_year"], rotation=35, ha="right")
    style_publication_axis(ax, f"External validation: observed and predicted cases, {EXTERNAL_VALIDATION_LABEL}", "Month", "Monthly dengue cases")
    ax.legend(loc="upper left", ncol=2)
    finalize_figure(fig, out_dir / "bar_Oct2025_Jul2026_all_models.png")

def plot_2026_all_models_timeseries(table_2026: pd.DataFrame, out_dir: Path) -> None:
    """Stand-alone line graph for October 2025-July 2026 external validation."""
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.plot(table_2026["date"], table_2026["observed_cases"], marker="o", color=OBSERVED_COLOR, linewidth=2.4, label="Observed")
    for model_name, model_col, color in MODEL_SPECS:
        ax.plot(table_2026["date"], table_2026[model_col], marker="o", color=color, label=model_name)
    ax.axvline(pd.Timestamp("2025-11-01"), color="0.45", linestyle=":", linewidth=1.2, label="Prospective forecast begins")
    style_publication_axis(ax, f"External validation of monthly dengue predictions, {EXTERNAL_VALIDATION_LABEL}", "Month", "Monthly dengue cases")
    ax.legend(loc="upper left", ncol=2)
    finalize_figure(fig, out_dir / "timeseries_Oct2025_Jul2026_all_models.png")

def plot_test_scatter_standalone(df_hist: pd.DataFrame,
                                 test_mask: pd.Series,
                                 model_name: str,
                                 model_col: str,
                                 model_color: str,
                                 out_dir: Path) -> None:
    """Stand-alone held-out test scatter for one model."""
    obs = pd.to_numeric(df_hist.loc[test_mask, "Dengue"], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(df_hist.loc[test_mask, model_col], errors="coerce").to_numpy(dtype=float)
    metric = metrics_dict(obs, pred)
    reg = linregress(obs, pred)
    upper = 1.08 * max(float(np.max(obs)), float(np.max(pred)), 1.0)

    fig, ax = plt.subplots(figsize=(6.3, 5.9))
    ax.scatter(obs, pred, s=60, color=model_color,
               edgecolor="black", linewidth=0.45, alpha=0.78)
    ax.plot([0, upper], [0, upper], color="0.5", linestyle="--",
            linewidth=1.25, label="1:1 agreement")
    xline = np.linspace(0, upper, 200)
    ax.plot(xline, reg.intercept + reg.slope * xline,
            color="0.15", linewidth=1.5, label="Regression")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect("equal", adjustable="box")
    style_publication_axis(
        ax,
        f"{model_name}: observed versus predicted, held-out test period",
        "Observed monthly cases",
        "Predicted monthly cases",
        grid_axis=None,
    )
    ax.text(
        0.98, 0.03,
        f"R² = {metric['R2']:.3f}\nRMSE = {metric['RMSE']:.1f}\n"
        f"MAE = {metric['MAE']:.1f}\nMAPE = {metric['MAPE_%']:.1f}%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="0.55", alpha=0.92),
    )
    ax.legend(loc="upper left", fontsize=8.7)
    finalize_figure(fig, out_dir / f"scatter_test_{model_col}_standalone.png")

def plot_unified_hybrid_forecast(df_hist: pd.DataFrame,
                                 df_extended: pd.DataFrame,
                                 out_dir: Path) -> pd.DataFrame:
    """
    Plot and save the authoritative 12-month hybrid forecast.
    FIXED: Now includes observed overlay for Nov 2025 onwards.
    """
    hist = df_hist.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    ext = df_extended.copy()
    ext["date"] = pd.to_datetime(ext["date"])

    last_hist_date = hist["date"].max()
    forecast = ext.loc[ext["date"] > last_hist_date].copy().sort_values("date")
    months = int(CONFIG.get("FORECAST_MONTHS", 12))
    forecast = forecast.head(months).reset_index(drop=True)

    needed = ["hybrid_cases", "hybrid_pi90_lo", "hybrid_pi90_hi"]
    if forecast[needed].isna().any().any():
        raise RuntimeError("Unified hybrid forecast contains missing central or PI values")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        hist["date"], hist["hybrid_cases"],
        label="Historical", linewidth=2.0, color="tab:blue",
    )
    ax.plot(
        forecast["date"], forecast["hybrid_cases"],
        label="Forecast", linewidth=2.2, color="tab:red",
    )
    ax.fill_between(
        forecast["date"],
        forecast["hybrid_pi90_lo"],
        forecast["hybrid_pi90_hi"],
        alpha=0.30, label="90% PI", color="tab:red",
    )
    
    # FIXED: Add observed overlay for Nov 2025 onwards
    observed_overlay = build_observed_overlay(
        ext, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END, warn_missing=False
    )
    if not observed_overlay.empty:
        ax.scatter(
            observed_overlay["date"], observed_overlay["observed_cases"],
            color=OBSERVED_NOV2025_COLOR, s=80,
            marker="s", edgecolor="black", linewidth=0.8,
            label="Observed (Oct 2025-Jul 2026)", zorder=10,
        )
        # Also connect with line
        ax.plot(
            observed_overlay["date"], observed_overlay["observed_cases"],
            color=OBSERVED_NOV2025_COLOR, linewidth=1.5, alpha=0.5,
            linestyle="--", zorder=9
        )
    
    ax.axvline(
        pd.to_datetime(CONFIG["INTERVENTION_START"]),
        color="red", linestyle=":", linewidth=1.5,
        label="Interventions start",
    )
    style_publication_axis(
        ax,
        "12-Month Dengue Forecast (Hybrid + CI)",
        "Date",
        "Monthly dengue cases",
        grid_axis=None,
    )
    ax.legend(loc="upper left")
    finalize_figure(fig, out_dir / "forecast_ci.png")

    forecast_out = forecast[[
        "date", "mech_mean_cases", "hybrid_cases",
        "hybrid_pi90_lo", "hybrid_pi90_hi",
        "hybrid_deterministic_center", "pureML_cases",
    ]].copy()
    forecast_out.to_csv(out_dir / "hybrid_forecast_12_months.csv", index=False)
    return forecast_out

def audit_2026_hybrid_consistency(df_extended: pd.DataFrame,
                                  table_2026: pd.DataFrame,
                                  out_dir: Path,
                                  tolerance: float = 1e-10) -> pd.DataFrame:
    canonical = df_extended[["date", "hybrid_cases"]].copy()
    canonical["date"] = pd.to_datetime(canonical["date"])
    canonical = canonical.rename(columns={"hybrid_cases": "hybrid_from_extended"})

    audit = table_2026[["date", "hybrid_cases"]].copy().rename(
        columns={"hybrid_cases": "hybrid_from_2026_table"}
    )
    audit = audit.merge(canonical, on="date", how="left", validate="one_to_one")
    audit["absolute_difference"] = np.abs(
        audit["hybrid_from_2026_table"] - audit["hybrid_from_extended"]
    )
    audit["consistent"] = audit["absolute_difference"] <= float(tolerance)
    audit.to_csv(out_dir / "hybrid_forecast_consistency_audit_2026.csv", index=False)

    if not bool(audit["consistent"].all()):
        bad = audit.loc[~audit["consistent"], ["date", "absolute_difference"]]
        raise RuntimeError(
            "Hybrid forecast inconsistency detected:\n" + bad.to_string(index=False)
        )

    print("✓ Hybrid consistency audit passed: forecast graph, 2026 plots, tables, and metrics use identical values.")
    return audit

def create_all_2026_model_figures(df_hist: pd.DataFrame,
                                  test_mask: pd.Series,
                                  theta_hat: np.ndarray,
                                  best_res_model,
                                  best_pure_model,
                                  hyb_medians: pd.Series,
                                  pure_medians: pd.Series,
                                  out_dir: Path) -> tuple:
    """Generate, display and save the complete requested professional figure set."""
    print("\n" + "=" * 70)
    print("EXTERNAL OCT 2025-JUL 2026 VALIDATION AND STAND-ALONE FIGURES")
    print("=" * 70)

    extended = extend_predictions_with_future(
        df_hist=df_hist,
        theta_hat=theta_hat,
        best_res_model=best_res_model,
        best_pure_model=best_pure_model,
        hyb_medians=hyb_medians,
        pure_medians=pure_medians,
        months=int(CONFIG.get("FORECAST_MONTHS", 12)),
    )
    table_2026 = build_2026_prediction_table(extended, out_dir)  # canonical Oct 2025-Jul 2026 table
    plot_unified_hybrid_forecast(df_hist, extended, out_dir)
    audit_2026_hybrid_consistency(extended, table_2026, out_dir)

    for model_name, model_col, color in MODEL_SPECS:
        plot_test_scatter_standalone(
            df_hist, test_mask, model_name, model_col, color, out_dir
        )
        plot_single_model_test_plus_2026(
            df_hist, test_mask, table_2026,
            model_name, model_col, color, out_dir,
        )
        plot_single_model_2026_scatter(
            table_2026, model_name, model_col, color, out_dir
        )
        plot_single_model_2026_bar(
            table_2026, model_name, model_col, color, out_dir
        )

    plot_2026_all_models_bar(table_2026, out_dir)
    plot_2026_all_models_timeseries(table_2026, out_dir)

    extended.to_csv(out_dir / "model_predictions_extended_through_Jul2026.csv", index=False)
    print(f"✓ Saved external-validation prediction table and all professional figures to {out_dir}")
    return extended, table_2026

# ============================================================================
# PARAMETER SENSITIVITY ANALYSIS
# ============================================================================

def run_parameter_sensitivity(df: pd.DataFrame,
                              theta_hat: np.ndarray,
                              out_dir: Path,
                              start_date=None,
                              perturbations=(-0.20, -0.10, 0.0, 0.10, 0.20)) -> pd.DataFrame:
    """
    One-at-a-time mechanistic parameter sensitivity analysis.
    """
    print("\n" + "=" * 70)
    print("PARAMETER SENSITIVITY ANALYSIS: STAND-ALONE PROFILES")
    print("=" * 70)

    d = df.copy(deep=True)
    d["date"] = pd.to_datetime(d["date"])
    start_date = pd.to_datetime(
        CONFIG["INTERVENTION_START"] if start_date is None else start_date
    )

    post_mask = d["date"] >= start_date
    if not post_mask.any():
        post_mask = pd.Series(np.ones(len(d), dtype=bool), index=d.index)
        start_date = d["date"].min()

    selected = post_mask.to_numpy(dtype=bool)
    base_cases = np.asarray(simulate_mech(theta_hat, d)[0], dtype=float)
    base_total = float(np.sum(base_cases[selected]))
    base_peak = float(np.max(base_cases[selected]))
    base_mean = float(np.mean(base_cases[selected]))

    rows = []
    for idx, name in enumerate(PARAM_NAMES):
        for pct in perturbations:
            pct = float(pct)
            theta_p = np.array(theta_hat, dtype=float).copy()

            if np.isclose(pct, 0.0):
                cases = base_cases.copy()
            else:
                theta_p[idx] = max(theta_p[idx] * (1.0 + pct), 1e-12)
                if name in {"b_mh", "b_hm", "rho"}:
                    theta_p[idx] = float(np.clip(theta_p[idx], 1e-9, 0.999999))
                cases = np.asarray(simulate_mech(theta_p, d)[0], dtype=float)

            total = float(np.sum(cases[selected]))
            peak = float(np.max(cases[selected]))
            mean = float(np.mean(cases[selected]))

            rows.append({
                "parameter": name,
                "baseline_value": float(theta_hat[idx]),
                "perturbation_percent": 100.0 * pct,
                "perturbed_value": float(theta_p[idx]),
                "baseline_total_cases": base_total,
                "scenario_total_cases": total,
                "percent_change_total_cases": 100.0 * (total - base_total) / max(base_total, 1e-9),
                "baseline_peak_cases": base_peak,
                "scenario_peak_cases": peak,
                "percent_change_peak_cases": 100.0 * (peak - base_peak) / max(base_peak, 1e-9),
                "baseline_mean_cases": base_mean,
                "scenario_mean_cases": mean,
                "percent_change_mean_cases": 100.0 * (mean - base_mean) / max(base_mean, 1e-9),
                "period_start": start_date.strftime("%Y-%m-%d"),
                "period_end": d.loc[post_mask, "date"].max().strftime("%Y-%m-%d"),
            })

    result = pd.DataFrame(rows)
    result.to_csv(out_dir / "parameter_sensitivity_cases.csv", index=False)

    ranked = (
        result.groupby("parameter", as_index=False)
        .agg(
            max_abs_change_total_cases_percent=("percent_change_total_cases", lambda s: float(np.max(np.abs(s)))),
            max_abs_change_peak_cases_percent=("percent_change_peak_cases", lambda s: float(np.max(np.abs(s)))),
            max_abs_change_mean_cases_percent=("percent_change_mean_cases", lambda s: float(np.max(np.abs(s)))),
        )
        .sort_values("max_abs_change_total_cases_percent", ascending=False)
    )
    ranked.to_csv(out_dir / "parameter_sensitivity_ranked_summary.csv", index=False)

    print(f"✓ Saved parameter sensitivity table: {out_dir / 'parameter_sensitivity_cases.csv'}")
    return result


# ============================================================================
# MAP-OBJECTIVE ONE-AT-A-TIME PARAMETER SENSITIVITY
# ============================================================================

def run_parameter_objective_oat(
        df_fit: pd.DataFrame,
        theta_hat: np.ndarray,
        out_dir: Path,
        fitted_objective: Optional[float] = None,
        multipliers=(
            0.25, 0.50, 0.75,
            0.85, 0.90, 0.95,
            1.00,
            1.05, 1.10, 1.15,
            1.25, 1.50, 2.00,
        ),
        negative_tolerance: float = 1e-5,
) -> pd.DataFrame:
    """
    One-at-a-time sensitivity of the MAP objective.

    IMPORTANT
    ---------
    df_fit must be exactly the same dataset used to estimate theta_hat.
    In this script that dataset is the training dataframe.
    """
    print("\n" + "=" * 70)
    print("MAP-OBJECTIVE ONE-AT-A-TIME PARAMETER SENSITIVITY")
    print("=" * 70)

    d = df_fit.copy(deep=True)
    d["Dengue"] = pd.to_numeric(d["Dengue"], errors="coerce")
    d = d.loc[np.isfinite(d["Dengue"])].reset_index(drop=True)

    theta_hat = np.asarray(theta_hat, dtype=float).copy()
    if theta_hat.shape != (len(PARAM_NAMES),):
        raise ValueError(
            f"theta_hat must have shape ({len(PARAM_NAMES)},), "
            f"but received {theta_hat.shape}."
        )

    nat_lo, nat_hi = natural_parameter_bounds()

    # Recalculate the baseline inside the same function and on the same data.
    base_obj, base_likelihood, base_prior = nb_nll_components(theta_hat, d)

    print(f"Rows used in sensitivity objective: {len(d)}")
    print(f"Recalculated baseline MAP objective: {base_obj:.10f}")
    print(f"  NB negative log-likelihood:        {base_likelihood:.10f}")
    print(f"  MAP prior penalty:                 {base_prior:.10f}")

    if fitted_objective is not None:
        discrepancy = float(base_obj - fitted_objective)
        print(f"Optimizer-reported objective:        {fitted_objective:.10f}")
        print(f"Recalculated minus optimizer value:  {discrepancy:+.6e}")

        if abs(discrepancy) > 1e-4:
            raise RuntimeError(
                "Baseline objective mismatch. The sensitivity analysis is not "
                "using exactly the same data/objective as model fitting. "
                f"Difference = {discrepancy:+.6e}"
            )

    rows = []

    for i, name in enumerate(PARAM_NAMES):
        for multiplier in multipliers:
            multiplier = float(multiplier)

            theta_p = theta_hat.copy()
            requested_value = float(theta_hat[i] * multiplier)
            applied_value = float(np.clip(requested_value, nat_lo[i], nat_hi[i]))
            theta_p[i] = applied_value

            objective, likelihood_nll, prior_nll = nb_nll_components(theta_p, d)

            rows.append({
                "parameter": name,
                "parameter_role": (
                    "negative-binomial observation dispersion"
                    if name == "k"
                    else "mechanistic/dynamic or reporting parameter"
                ),
                "multiplier": multiplier,
                "baseline_value": float(theta_hat[i]),
                "requested_value": requested_value,
                "perturbed_value": applied_value,
                "baseline_objective": base_obj,
                "objective": objective,
                "delta_objective": float(objective - base_obj),
                "baseline_likelihood_nll": base_likelihood,
                "likelihood_nll": likelihood_nll,
                "delta_likelihood_nll": float(likelihood_nll - base_likelihood),
                "baseline_prior_penalty": base_prior,
                "prior_penalty": prior_nll,
                "delta_prior_penalty": float(prior_nll - base_prior),
                "hit_lower_bound": bool(
                    np.isclose(applied_value, nat_lo[i], rtol=1e-9, atol=1e-12)
                ),
                "hit_upper_bound": bool(
                    np.isclose(applied_value, nat_hi[i], rtol=1e-9, atol=1e-12)
                ),
                "value_was_clipped": bool(
                    not np.isclose(
                        requested_value, applied_value,
                        rtol=1e-10, atol=1e-12,
                    )
                ),
            })

    out = pd.DataFrame(rows)

    baseline_rows = out[np.isclose(out["multiplier"], 1.0)].copy()
    maximum_baseline_error = float(
        np.max(np.abs(baseline_rows["delta_objective"]))
    )
    print(
        "Maximum |delta objective| at multiplier 1.0: "
        f"{maximum_baseline_error:.6e}"
    )

    if maximum_baseline_error > 1e-8:
        raise RuntimeError(
            "Multiplier 1.0 does not reproduce the baseline objective. "
            "Check parameter copying and objective evaluation."
        )

    improved = out[
        out["delta_objective"] < -abs(float(negative_tolerance))
    ].copy()

    if not improved.empty:
        print("\nWARNING: some OAT perturbations improve the training MAP objective:")
        print(
            improved[
                [
                    "parameter", "multiplier", "perturbed_value",
                    "delta_objective", "delta_likelihood_nll",
                    "delta_prior_penalty",
                ]
            ]
            .sort_values("delta_objective")
            .to_string(index=False)
        )
        print(
            "\nThis indicates incomplete optimization, a local optimum, "
            "or a flat/numerically irregular objective surface."
        )
    else:
        print(
            "✓ No OAT perturbation improved the fitted training MAP objective "
            f"beyond tolerance {negative_tolerance:g}."
        )

    out.to_csv(
        out_dir / "parameter_sensitivity_objective_oat.csv",
        index=False,
    )

    summary = (
        out.groupby("parameter", as_index=False)
        .agg(
            minimum_delta_objective=("delta_objective", "min"),
            maximum_delta_objective=("delta_objective", "max"),
            maximum_absolute_delta_objective=(
                "delta_objective",
                lambda x: float(np.max(np.abs(x))),
            ),
            any_bound_clipping=("value_was_clipped", "any"),
        )
        .sort_values(
            "maximum_absolute_delta_objective",
            ascending=False,
        )
    )
    summary.to_csv(
        out_dir / "parameter_sensitivity_objective_oat_summary.csv",
        index=False,
    )

    plot_labels = {
        "b_mh": r"$b_{mh}$",
        "b_hm": r"$b_{hm}$",
        "eta": r"$\eta$",
        "rho": r"$\rho$",
        "sigma_h": r"$\sigma_h$",
        "gamma_h": r"$\gamma_h$",
        "m0": r"$m_0$",
        "k": r"$k_{\mathrm{NB}}$",
        "omega_h": r"$\omega_h$",
        "scale_factor": r"$\alpha$",
    }

    fig, axes = plt.subplots(
        2, 5, figsize=(18.0, 8.4), sharex=True
    )

    for ax, name in zip(axes.flat, PARAM_NAMES):
        tmp = (
            out.loc[out["parameter"] == name]
            .sort_values("multiplier")
            .copy()
        )

        ax.plot(
            tmp["multiplier"],
            tmp["delta_objective"],
            marker="o",
            linewidth=1.8,
            color="#2F75B5",
        )

        clipped = tmp["value_was_clipped"].to_numpy(dtype=bool)
        if clipped.any():
            ax.scatter(
                tmp.loc[clipped, "multiplier"],
                tmp.loc[clipped, "delta_objective"],
                marker="x",
                s=55,
                color="#C62828",
                zorder=5,
                label="Bound-clipped",
            )

        ax.axhline(
            0.0, color="0.5", linestyle="--", linewidth=0.9
        )
        ax.axvline(
            1.0, color="0.72", linestyle=":", linewidth=0.9
        )
        ax.set_title(
            plot_labels.get(name, name),
            fontsize=11.0,
            fontweight="normal",
        )
        ax.set_xlabel("Multiplier")
        ax.set_ylabel(r"$\Delta$ MAP objective")
        ax.grid(False)

        if clipped.any():
            ax.legend(fontsize=7.0, loc="best")

    fig.suptitle(
        "One-at-a-time perturbation of the training MAP objective",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )

    finalize_figure(
        fig,
        out_dir / "parameter_sensitivity_objective_oat.png",
    )

    print(
        "✓ Saved objective sensitivity: "
        f"{out_dir / 'parameter_sensitivity_objective_oat.csv'}"
    )
    return out


# ============================================================================
# INTERVENTION ROBUSTNESS
# ============================================================================

def run_intervention_robustness(df_ext: pd.DataFrame,
                                theta_hat: np.ndarray,
                                out_dir: Path,
                                scales=(0.80, 0.90, 1.00, 1.10, 1.20)) -> pd.DataFrame:
    """
    Evaluate intervention-effect robustness across global parameter scaling.
    """
    print("\n" + "=" * 70)
    print("INTERVENTION ROBUSTNESS / PARAMETER SENSITIVITY")
    print("=" * 70)

    d = df_ext.copy(deep=True)
    d["date"] = pd.to_datetime(d["date"])
    intervention_start = pd.to_datetime(CONFIG["INTERVENTION_START"])
    post_mask = d["date"] >= intervention_start
    post_indices = np.where(post_mask.to_numpy(dtype=bool))[0]
    if len(post_indices) == 0:
        print("WARNING: No post-intervention rows were available for robustness analysis.")
        return pd.DataFrame()

    specs = build_scenario_config()
    rows = []

    for scale in scales:
        theta_s = np.array(theta_hat, dtype=float).copy() * float(scale)
        for idx in [0, 1, 3]:
            theta_s[idx] = float(np.clip(theta_s[idx], 1e-9, 0.999999))

        base_cases, *_ = run_scenario(
            d, theta_s,
            nets=0.0, pr_red=0.0, cn_red=0.0, habitat=0.0, adult=0.0,
            vax=0.0, iso=0.0, national_iso=0.0, national_vax=0.0,
            start_date=intervention_start,
        )
        base_total = float(np.sum(base_cases[post_indices]))

        for spec in specs:
            cases, *_ = run_scenario(
                d, theta_s, start_date=intervention_start, **spec["params"]
            )
            total = float(np.sum(cases[post_indices]))
            rows.append({
                "theta_scale": float(scale),
                "scenario_key": spec["key"],
                "family": spec["family"],
                "level_percent": int(spec["level"]),
                "label": spec["label"],
                "baseline_total_cases": base_total,
                "scenario_total_cases": total,
                "case_reduction_percent": 100.0 * (1.0 - total / max(base_total, 1.0)),
                "period_start": intervention_start.strftime("%Y-%m-%d"),
                "period_end": d.loc[post_mask, "date"].max().strftime("%Y-%m-%d"),
            })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "intervention_robustness_summary.csv", index=False)
    print(f"✓ Saved intervention robustness: {out_dir / 'intervention_robustness_summary.csv'}")
    return out


# ============================================================================
# PLOT INTERVENTION ROBUSTNESS ENVELOPE
# ============================================================================

def plot_intervention_robustness_envelope(robustness_df: pd.DataFrame,
                                          out_dir: Path) -> None:
    """Create the requested compact intervention-robustness point figure."""
    if robustness_df is None or robustness_df.empty:
        return
    summary = (robustness_df.groupby(["family", "level_percent"], as_index=False)
               ["case_reduction_percent"].agg(mean="mean", minimum="min", maximum="max"))
    summary["label"] = summary["family"] + "\n" + summary["level_percent"].astype(int).astype(str) + "%"
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(13.6, 6.3))
    yerr = np.vstack([summary["mean"] - summary["minimum"], summary["maximum"] - summary["mean"]])
    ax.errorbar(x, summary["mean"], yerr=yerr, fmt="o", markersize=7,
                capsize=4, linewidth=1.3, color="#2F75B5")
    ax.axhline(0, color="0.45", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["label"], rotation=42, ha="right")
    style_publication_axis(
        ax, "Intervention robustness across ±20% global parameter scaling",
        "Intervention scenario", "Case reduction (%)", grid_axis=None
    )
    ax.margins(x=0.04, y=0.12)
    finalize_figure(fig, out_dir / "intervention_robustness_envelope.png")


# ============================================================================
# PLOT INTERVENTION TIMESERIES ALL MODELS
# ============================================================================

def plot_intervention_timeseries_all_models(df_extended: pd.DataFrame,
                                            intervention_results: pd.DataFrame,
                                            out_dir: Path,
                                            start=EXTERNAL_VALIDATION_START,
                                            end=EXTERNAL_VALIDATION_END) -> None:
    """
    Show intervention trajectories for Mechanistic, Hybrid, and Pure ML baselines.
    """
    start, end = pd.to_datetime(start), pd.to_datetime(end)
    ext = df_extended.copy(); ext["date"] = pd.to_datetime(ext["date"])
    ir = intervention_results.copy(); ir["date"] = pd.to_datetime(ir["date"])
    merged = ext.merge(ir, on="date", how="inner", suffixes=("", "_scenario"))
    merged = merged[(merged["date"] >= start) & (merged["date"] <= end)].copy()
    if merged.empty:
        print("WARNING: no overlapping rows for intervention plots across all models.")
        return

    observed = build_observed_overlay(merged, start=start, end=end, warn_missing=False)
    scenario_cols = [c for c in ir.columns if c.endswith("_cases") and c != "baseline_cases"]
    
    family_colors = {
        "larvicide": "#2E7D32", "adult_control": "#EF6C00",
        "human_spray": "#1565C0", "isolation_country": "#C62828",
        "vaccination_country": "#7E57C2",
    }
    
    def scenario_style(col):
        key = col[:-6]
        family = next((k for k in family_colors if key.startswith(k)), key)
        level = 80 if key.endswith("80") else 40
        return family_colors.get(family, "0.4"), ("-" if level == 80 else "--"), key.replace("_", " ").title()

    model_bases = [
        ("Mechanistic", "mech_mean_cases", MODEL_COLOR["Mechanistic"]),
        ("Hybrid", "hybrid_cases", MODEL_COLOR["Hybrid"]),
        ("Pure ML", "pureML_cases", MODEL_COLOR["Pure ML"]),
    ]
    safe_base = np.maximum(merged["baseline_cases"].to_numpy(dtype=float), 1e-9)
    for model_name, model_col, base_color in model_bases:
        fig, ax = plt.subplots(figsize=(14.2, 6.8))
        baseline = merged[model_col].to_numpy(dtype=float)
        ax.plot(merged["date"], baseline, color=base_color, linewidth=3.0,
                marker="o", markersize=4.5, label=f"{model_name} baseline", zorder=5)
        for col in scenario_cols:
            ratio = np.clip(merged[col].to_numpy(dtype=float) / safe_base, 0.0, 3.0)
            projected = merged[col].to_numpy(dtype=float) if model_name == "Mechanistic" else baseline * ratio
            color, ls, label = scenario_style(col)
            ax.plot(merged["date"], projected, color=color, linestyle=ls,
                    linewidth=1.5, alpha=0.92, label=label)
        if not observed.empty:
            ax.plot(observed["date"], observed["observed_cases"], color="#111111",
                    linewidth=2.6, marker="D", markersize=6.2,
                    markerfacecolor="#FFD54F", markeredgecolor="#111111",
                    label="Observed cases", zorder=10)
        note = ("Direct mechanistic counterfactuals" if model_name == "Mechanistic"
                else "Mechanistic relative intervention effects applied to model baseline")
        style_publication_axis(ax,
            f"{model_name} intervention trajectories with observed 2026 data",
            "Month", "Monthly dengue cases", grid_axis=None)
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.92))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=4, fontsize=7.8)
        fig.subplots_adjust(top=0.75)
        savefig(out_dir / f"intervention_timeseries_{model_col}_Oct2025_Jul2026.png", fig=fig)
        show_or_close(fig); plt.close(fig)

    print("✓ Saved intervention time-series figures for Mechanistic, Hybrid, and Pure ML.")


# ============================================================================
# PLOT BASELINE PREDICTIONS NOV 2025-JUL 2026
# ============================================================================

def plot_baseline_predictions_nov2025_jul2026(df_extended: pd.DataFrame,
                                               out_dir: Path,
                                               start=EXTERNAL_VALIDATION_START,
                                               end=EXTERNAL_VALIDATION_END) -> pd.DataFrame:
    """
    Create stand-alone Mechanistic, Hybrid and Pure-ML baseline prediction plots
    with observed data overlaid for Oct 2025-Jul 2026.
    """
    start = pd.to_datetime(start)
    end = pd.to_datetime(end)

    pred = df_extended.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    pred = pred[(pred["date"] >= start) & (pred["date"] <= end)].copy()
    observed = build_observed_overlay(pred, start=start, end=end, warn_missing=True)

    output = pred[["date", "mech_mean_cases", "hybrid_cases", "pureML_cases"]].copy()
    output = output.merge(observed, on="date", how="left")
    output["month"] = output["date"].dt.strftime("%b\n%Y")
    output.to_csv(out_dir / "observed_and_predicted_Oct2025_Jul2026.csv", index=False)
    observed.to_csv(out_dir / "observed_overlay_Oct2025_Jul2026.csv", index=False)

    for model_name, model_col, color in MODEL_SPECS:
        fig, ax = plt.subplots(figsize=(9.4, 5.2))
        ax.plot(
            output["date"], output[model_col],
            color=color, linewidth=2.25, marker="o", markersize=4.8,
            label=f"{model_name} baseline prediction",
        )
        valid = output["observed_cases"].notna()
        if valid.any():
            ax.plot(
                output.loc[valid, "date"], output.loc[valid, "observed_cases"],
                color=OBSERVED_COLOR, linewidth=2.25,
                marker="o", markersize=6.2,
                markerfacecolor="white", markeredgewidth=1.2,
                label="Observed cases",
                zorder=5,
            )

        style_publication_axis(
            ax,
            f"{model_name}: baseline prediction and observed cases, Oct 2025-Jul 2026",
            "Month",
            "Monthly dengue cases",
            grid_axis=None,
        )
        ax.legend(loc="upper left", fontsize=9)
        ax.tick_params(axis="x", rotation=0)

        if valid.sum() >= 2:
            metric = metrics_dict(
                output.loc[valid, "observed_cases"].to_numpy(dtype=float),
                output.loc[valid, model_col].to_numpy(dtype=float),
            )
            ax.text(
                0.98, 0.03,
                f"n = {int(valid.sum())}\nR² = {metric['R2']:.3f}\n"
                f"RMSE = {metric['RMSE']:.1f}\nMAE = {metric['MAE']:.1f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="0.55", alpha=0.92),
            )
        finalize_figure(
            fig,
            out_dir / f"baseline_prediction_{model_col}_Oct2025_Jul2026.png",
        )

    fig, ax = plt.subplots(figsize=(10.8, 5.7))
    for model_name, model_col, color in MODEL_SPECS:
        ax.plot(output["date"], output[model_col], color=color,
                linewidth=1.9, marker="o", markersize=4.2, label=model_name)
    valid = output["observed_cases"].notna()
    if valid.any():
        ax.plot(
            output.loc[valid, "date"], output.loc[valid, "observed_cases"],
            color=OBSERVED_COLOR, linewidth=2.5,
            marker="o", markersize=6.5,
            markerfacecolor="white", markeredgewidth=1.2,
            label="Observed cases", zorder=6,
        )
    style_publication_axis(
        ax,
        "Observed cases and baseline predictions from all models, Oct 2025-Jul 2026",
        "Month",
        "Monthly dengue cases",
        grid_axis=None,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    finalize_figure(fig, out_dir / "baseline_predictions_all_models_Oct2025_Jul2026.png")

    x = np.arange(len(output), dtype=float)
    width = 0.19
    fig, ax = plt.subplots(figsize=(11.3, 5.9))
    ax.bar(x - 1.5 * width, output["observed_cases"], width,
           color=OBSERVED_COLOR, label="Observed")
    ax.bar(x - 0.5 * width, output["mech_mean_cases"], width,
           color=MODEL_COLOR["Mechanistic"], label="Mechanistic")
    ax.bar(x + 0.5 * width, output["hybrid_cases"], width,
           color=MODEL_COLOR["Hybrid"], label="Hybrid")
    ax.bar(x + 1.5 * width, output["pureML_cases"], width,
           color=MODEL_COLOR["Pure ML"], label="Pure ML")
    ax.set_xticks(x)
    ax.set_xticklabels(output["month"])
    style_publication_axis(
        ax,
        "Observed and predicted monthly cases, Oct 2025-Jul 2026",
        "Month",
        "Monthly dengue cases",
        grid_axis=None,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    finalize_figure(fig, out_dir / "bar_all_models_Oct2025_Jul2026.png")

    print(f"✓ Saved Oct 2025-Jul 2026 model comparison figures and table to {out_dir}")
    return output
# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    print("=" * 70)
    print("POLICY-GRADE HYBRID DENGUE MODEL WITH GROWTH RATE ANALYSIS")
    print("FIXED: Observed data from October 2025 through July 2026 on ALL graphs")
    print("=" * 70)

    out_dir = resolve_output_directory(CONFIG["OUT_DIR"])
    CONFIG["OUT_DIR"] = str(out_dir)
    print(f"Output directory: {out_dir}")

    print("\n" + "=" * 70)
    print("LOADING AND PREPROCESSING DATA")
    print("=" * 70)

    df = pd.read_csv(CONFIG["DATA_PATH"])
    print(f"Original dataset shape: {df.shape}")

    num_cols = ["Dengue", "RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex",
                "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3",
                "Pop_CMC", "Pop_Area_1", "Pop_Area_2", "Pop_Area_3"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["date"] = pd.to_datetime(df["Year"].astype(str) + "-" + df["Month"].astype(str) + "-01")
    df = df.sort_values("date").reset_index(drop=True)

    # Gravity-model commuter allocation
    pop_med = {}
    for i in (1, 2, 3):
        col = f"Pop_Area_{i}"
        v = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series([np.nan])
        pop_med[i] = float(np.nanmedian(v.values)) if np.isfinite(np.nanmedian(v.values)) else 1.0

    beta = float(CONFIG.get("GRAVITY_BETA", 1.5))
    dists = CONFIG.get("AREA_DIST_KM", {1: 10.0, 2: 25.0, 3: 70.0})
    N_total = float(CONFIG.get("COMMUTER_POOL", 1.5e6))

    raw = []
    for i in (1, 2, 3):
        di = float(dists.get(i, 50.0))
        Pi = float(pop_med.get(i, 1.0))
        raw.append(Pi / max(di, 1e-6) ** beta)
    raw = np.array(raw, float)
    raw = np.where(np.isfinite(raw) & (raw > 0), raw, 0.0)
    Z = float(raw.sum()) if raw.sum() > 0 else 1.0
    shares = raw / Z

    commuters_by_area = {i: N_total * float(shares[i - 1]) for i in (1, 2, 3)}
    CONFIG["COMMUTERS_BY_AREA"] = commuters_by_area

    print("\nGravity commuter allocation (daily):")
    for i in (1, 2, 3):
        print(f"  Area {i}: {CONFIG['COMMUTERS_BY_AREA'][i]:,.0f} commuters/day  "
              f"(share={shares[i-1]*100:.1f}%, dist={dists[i]} km, Pop_med={pop_med[i]:,.0f})")

    print(f"Date range: {df.date.min()} to {df.date.max()}")
    print(f"Total months: {len(df)}")

    print("\nCalculating spatial import pressure...")
    for i in (1, 2, 3):
        df[f"pi{i}"] = df[f"Dengue_Area_{i}"] / df[f"Pop_Area_{i}"].replace(0, np.nan)

    w1, w2, w3 = np.exp(-10 / 200), np.exp(-20 / 200), np.exp(-50 / 200)
    df["import_pressure"] = w1 * df.pi1.fillna(0) + w2 * df.pi2.fillna(0) + w3 * df.pi3.fillna(0)
    df["import_pressure_lag1"] = df["import_pressure"].shift(1).fillna(0.0)

    train_end = pd.to_datetime(CONFIG["TRAIN_END"])
    val_end = pd.to_datetime(CONFIG["VAL_END"])

    train_mask = df["date"] <= train_end
    val_mask = (df["date"] > train_end) & (df["date"] <= val_end)
    test_mask = df["date"] > val_end

    train = df[train_mask].copy()
    val = df[val_mask].copy()
    test = df[test_mask].copy()

    print("\n" + "=" * 70)
    print("DATA SPLITTING")
    print("=" * 70)
    print(f"Training:   {len(train)} months ({train.date.min()} to {train.date.max()})")
    print(f"Validation: {len(val)} months ({val.date.min()} to {val.date.max()})")
    print(f"Test:       {len(test)} months ({test.date.min()} to {test.date.max()})")

    print("\n" + "=" * 70)
    print("FITTING MECHANISTIC MODEL (SEIRS–SEI + climate + spatial + SCALE FACTOR)")
    print("=" * 70)

    z0 = np.array([
        logit(0.00556),
        logit(0.170),
        np.log(0.212),
        logit(0.853),
        np.log(4.461),
        np.log(0.918),
        np.log(0.217),
        np.log(4.763),
        np.log(0.0249),
        np.log(5.370),
    ], float)

    best_res = None
    best_fun = np.inf
    rng = np.random.default_rng(123)

    z_lower = np.array([b[0] for b in BOUNDS], dtype=float)
    z_upper = np.array([b[1] for b in BOUNDS], dtype=float)

    # Always evaluate the scientifically specified initial point first.
    starts = [z0.copy()]
    for _ in range(max(int(CONFIG["N_STARTS"]) - 1, 0)):
        candidate = z0 + rng.normal(0.0, 0.6, size=len(z0))
        starts.append(np.clip(candidate, z_lower, z_upper))

    for s, z_start in enumerate(starts, start=1):
        start_obj = float(obj_unconstrained(z_start, train))

        res_s = minimize(
            obj_unconstrained,
            z_start,
            args=(train,),
            method="L-BFGS-B",
            bounds=BOUNDS,
            options={
                "maxiter": int(CONFIG["MAXITER"]),
                "ftol": 1e-12,
                "gtol": 1e-7,
                "maxls": 50,
            },
        )

        print(
            f"Start {s:02d}/{len(starts):02d}: "
            f"initial={start_obj:.6f}, "
            f"final={float(res_s.fun):.6f}, "
            f"success={res_s.success}"
        )

        if np.isfinite(res_s.fun) and float(res_s.fun) < best_fun:
            best_fun = float(res_s.fun)
            best_res = res_s

    if best_res is None:
        raise RuntimeError(
            "Mechanistic optimization failed in every start: "
            "no finite objective value was returned."
        )

    # Final polishing run from the best multistart solution.
    polished_res = minimize(
        obj_unconstrained,
        np.asarray(best_res.x, dtype=float),
        args=(train,),
        method="L-BFGS-B",
        bounds=BOUNDS,
        options={
            "maxiter": int(CONFIG["MAXITER"]),
            "ftol": 1e-14,
            "gtol": 1e-8,
            "maxls": 100,
        },
    )

    if np.isfinite(polished_res.fun) and float(polished_res.fun) <= float(best_res.fun):
        res = polished_res
    else:
        res = best_res
    z_hat = np.asarray(res.x, dtype=float)
    theta_hat = transform(z_hat)

    print("\nFITTED PARAMETERS (natural space):")
    print("-" * 60)
    for n, v in zip(PARAM_NAMES, theta_hat):
        print(f"{n:10s}: {v:.6f}")
    print(f"\nOptimization success: {res.success}")
    print(f"Optimization message: {res.message}")
    print(f"Final objective (NLL+MAP): {res.fun:.3f}")

    z_lower = np.array([b[0] for b in BOUNDS], dtype=float)
    z_upper = np.array([b[1] for b in BOUNDS], dtype=float)
    boundary_tol = 1e-4
    for i, name in enumerate(PARAM_NAMES):
        if abs(z_hat[i] - z_lower[i]) <= boundary_tol:
            print(f"Warning: {name} is at/near its LOWER optimizer bound.")
        if abs(z_hat[i] - z_upper[i]) <= boundary_tol:
            print(f"Warning: {name} is at/near its UPPER optimizer bound.")

    mu_cases, traj, foi_components, growth_rate, import_seed, import_seed_rate = simulate_mech(theta_hat, df)

    df["mech_mean_cases"] = mu_cases
    df["foi_local"] = np.asarray(foi_components["local"], float)
    df["foi_total"] = np.asarray(foi_components["total"], float)
    df["import_seed"] = np.asarray(import_seed, float)
    df["import_seed_rate"] = np.asarray(import_seed_rate, float)

    df["growth_rate"] = np.asarray(growth_rate["total"], float)
    df["growth_rate_local_contrib"] = np.asarray(growth_rate["local_contrib"], float)
    df["growth_rate_import_contrib"] = np.asarray(growth_rate["import_contrib"], float)

    den = df["foi_local"].values + df["import_seed_rate"].values + 1e-9
    df["vector_pressure_frac"] = df["foi_local"].values / den
    df["import_pressure_frac"] = df["import_seed_rate"].values / den

    print("\n" + "=" * 70)
    print("PARAMETER CONFIDENCE INTERVALS")
    print("=" * 70)

    ci_hess = hessian_ci(res, z_hat)
    if ci_hess is None:
        print("Hessian-based CI unavailable (numerically unstable).")
    else:
        lo, hi = ci_hess
        print("Bound-respecting Hessian-propagated (approx) 95% CI:")
        print("-" * 60)
        natural_lo, natural_hi = natural_parameter_bounds()
        for i, (n, v, a, b) in enumerate(zip(PARAM_NAMES, theta_hat, lo, hi)):
            bound_note = ""
            if np.isclose(a, natural_lo[i], rtol=1e-6, atol=1e-10):
                bound_note += " [lower CI at bound]"
            if np.isclose(b, natural_hi[i], rtol=1e-6, atol=1e-10):
                bound_note += " [upper CI at bound]"
            print(f"{n:10s}: {v:10.6f}   [{a:10.6f}, {b:10.6f}]{bound_note}")
        print("Note: eta is a positive importation-coupling coefficient, not a probability.")

    print("\n" + "=" * 70)
    print("CREATING ML FEATURES")
    print("=" * 70)

    X_all_hybrid = make_features(df, lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="hybrid")
    X_all_pure = make_features(df, lag_max=CONFIG["LAG_MAX"], roll_windows=CONFIG["ROLL_WINDOWS"], mode="pure")

    Xh_train = X_all_hybrid[train_mask].copy()
    Xh_val = X_all_hybrid[val_mask].copy()
    Xh_test = X_all_hybrid[test_mask].copy()

    Xp_train = X_all_pure[train_mask].copy()
    Xp_val = X_all_pure[val_mask].copy()
    Xp_test = X_all_pure[test_mask].copy()

    obs_cases = pd.to_numeric(df["Dengue"], errors="coerce").fillna(0.0).values.astype(float)
    mech_cases = np.maximum(pd.to_numeric(df["mech_mean_cases"], errors="coerce").fillna(0.0).values.astype(float), 1e-6)

    y_resid = np.log1p(obs_cases) - np.log1p(mech_cases)
    y_pure = np.log1p(obs_cases)

    yr_train, yr_val, yr_test = y_resid[train_mask], y_resid[val_mask], y_resid[test_mask]
    yp_train, yp_val, yp_test = y_pure[train_mask], y_pure[val_mask], y_pure[test_mask]

    hyb_medians = Xh_train.median(numeric_only=True)
    pure_medians = Xp_train.median(numeric_only=True)

    Xh_train = fill_with_medians(Xh_train, hyb_medians)
    Xh_val = fill_with_medians(Xh_val, hyb_medians)
    Xh_test = fill_with_medians(Xh_test, hyb_medians)

    Xp_train = fill_with_medians(Xp_train, pure_medians)
    Xp_val = fill_with_medians(Xp_val, pure_medians)
    Xp_test = fill_with_medians(Xp_test, pure_medians)

    print(f"Xh_train: {Xh_train.shape} | Xh_val: {Xh_val.shape} | Xh_test: {Xh_test.shape}")
    print(f"Xp_train: {Xp_train.shape} | Xp_val: {Xp_val.shape} | Xp_test: {Xp_test.shape}")

    res_models, best_res_name = fit_and_eval_models(Xh_train, yr_train, Xh_val, yr_val, "Residual")
    pure_models, best_pure_name = fit_and_eval_models(Xp_train, yp_train, Xp_val, yp_val, "PureML")

    best_res_model = res_models[best_res_name]["model"]
    best_pure_model = pure_models[best_pure_name]["model"]

    Xh_trval = pd.concat([Xh_train, Xh_val], axis=0)
    Xp_trval = pd.concat([Xp_train, Xp_val], axis=0)
    yr_trval = np.concatenate([yr_train, yr_val])
    yp_trval = np.concatenate([yp_train, yp_val])

    best_res_model.fit(Xh_trval, yr_trval)
    best_pure_model.fit(Xp_trval, yp_trval)

    import joblib
    joblib.dump(best_res_model, out_dir / "best_hybrid_residual_model.pkl")
    joblib.dump(best_pure_model, out_dir / "best_pure_model.pkl")
    print("✓ Saved optimized ML models")

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE PLOTS")
    print("=" * 70)

    hyb_feature_names = Xh_train.columns.tolist()
    pure_feature_names = Xp_train.columns.tolist()

    plot_feature_importance(best_res_model, hyb_feature_names,
                            "Hybrid Model Feature Importance",
                            out_dir / "feature_importance_hybrid.png")

    plot_feature_importance(best_pure_model, pure_feature_names,
                            "Pure ML Model Feature Importance",
                            out_dir / "feature_importance_pure.png")

    if HAVE_XGB and isinstance(best_res_model, xgb.XGBRegressor):
        plot_feature_importance(best_res_model, hyb_feature_names,
                                "Hybrid Model Feature Importance (XGB Gain)",
                                out_dir / "featimp_hybrid_gain.png", topn=25)

    print("\n" + "=" * 70)
    print("GENERATING PREDICTIONS")
    print("=" * 70)

    if CONFIG["WALK_FORWARD_EVAL"]:
        hybrid_cases, pure_cases = predict_walk_forward_valtest(
            df_full=df,
            train_mask=train_mask,
            best_res_model=best_res_model,
            best_pure_model=best_pure_model,
            hyb_medians=hyb_medians,
            pure_medians=pure_medians
        )
    else:
        hybrid_cases, pure_cases = predict_train_fit(
            df_full=df,
            best_res_model=best_res_model,
            best_pure_model=best_pure_model,
            hyb_medians=hyb_medians,
            pure_medians=pure_medians
        )

    df["hybrid_cases"] = hybrid_cases
    df["pureML_cases"] = pure_cases

    print("\n" + "=" * 70)
    print("MODEL EVALUATION (Case scale)")
    print("=" * 70)

    metrics_rows = []
    for split_name, mask in [("Train", train_mask), ("Validation", val_mask), ("Test", test_mask)]:
        y = df.loc[mask, "Dengue"].values
        print(f"\n{split_name}:")
        print("-" * 58)
        for model_name, col in [("Mechanistic", "mech_mean_cases"),
                                ("Hybrid", "hybrid_cases"),
                                ("PureML", "pureML_cases")]:
            m = metrics_dict(y, df.loc[mask, col].values)
            if m:
                metrics_rows.append({"Split": split_name, "Model": model_name, **m})
                print(f"{model_name:11s} | R²={m['R2']:+7.3f} | RMSE={m['RMSE']:8.1f} | "
                      f"MAE={m['MAE']:8.1f} | MAPE={m['MAPE_%']:6.1f}%")
    metrics_df = pd.DataFrame(metrics_rows)

    # Generate correlation matrix plot
    print("\n" + "=" * 70)
    print("GENERATING SPEARMAN CORRELATION MATRIX")
    print("=" * 70)
    plot_correlation_matrix(df, out_dir, lag_max=CONFIG["LAG_MAX"])

    growth_results = analyze_growth_rate(df, train_mask, val_mask, out_dir)

    # FIXED: The main timeseries plot now includes observed overlay for Oct 2025-Jul 2026
    print("\n" + "=" * 70)
    print("GENERATING PLOTS WITH NOV 2025+ OBSERVED DATA")
    print("=" * 70)

    # Timeseries plot with original colors AND observed overlay for Oct 2025-Jul 2026
    plt.figure(figsize=(16, 6))
    plt.plot(df["date"], df["Dengue"], label="Observed (Historical)", linewidth=2, color='tab:blue')
    plt.plot(df["date"], df["mech_mean_cases"], label="Mechanistic", linewidth=1.5, linestyle="--", alpha=0.9, color='tab:green')
    plt.plot(df["date"], df["hybrid_cases"], label="Hybrid", linewidth=1.8, alpha=0.95, color='tab:red')
    plt.plot(df["date"], df["pureML_cases"], label="Pure ML", linewidth=1.5, alpha=0.9, color='tab:orange')
    
    # FIXED: Add observed overlay for Nov 2025 onwards
    observed_overlay = build_observed_overlay(df, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END, warn_missing=True)
    if not observed_overlay.empty:
        plt.plot(observed_overlay["date"], observed_overlay["observed_cases"], 
                 label="Observed (Oct 2025-Jul 2026)", linewidth=2.5, color=OBSERVED_NOV2025_COLOR, 
                 marker='s', markersize=8, linestyle='-', zorder=10)
    
    plt.axvline(train_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7, label='Train/Val split')
    plt.axvline(val_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7, label='Val/Test split')
    plt.axvline(pd.to_datetime("2025-11-01"), linestyle=":", linewidth=1.5, color=OBSERVED_NOV2025_COLOR, alpha=0.7, label='Nov 2025 start')
    
    plt.title("CMC Dengue: historical observed and fitted model trajectories with Oct 2025-Jul 2026 observations", fontsize=16)
    plt.ylabel("Cases", fontsize=14)
    plt.xlabel("Date", fontsize=14)
    plt.legend(loc="upper left", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "timeseries_models.png")
    plt.show()

    scatter_panel(test_mask, "Observed vs Predicted (Test)", out_dir / "scatter_test.png", df)

    # Residuals plot
    df["resid_mechanistic"] = df["Dengue"] - df["mech_mean_cases"]
    df["resid_hybrid"] = df["Dengue"] - df["hybrid_cases"]
    df["resid_pureML"] = df["Dengue"] - df["pureML_cases"]

    # Held-out test residual histogram and numerical residual diagnostics.
    residual_diagnostics = plot_test_residual_distribution(df, test_mask, out_dir)

    plt.figure(figsize=(16, 4.8))
    plt.plot(df["date"], df["resid_mechanistic"], label="Mechanistic", color="tab:green", linewidth=1.2, alpha=0.85)
    plt.plot(df["date"], df["resid_hybrid"], label="Hybrid", color="tab:red", linewidth=1.4, alpha=0.95)
    plt.plot(df["date"], df["resid_pureML"], label="Pure ML", color="tab:orange", linewidth=1.2, alpha=0.85)
    plt.axhline(0, linestyle="--", color="gray", linewidth=1.2, alpha=0.85)
    plt.axvline(train_end, linestyle="--", linewidth=1.5, color="gray", alpha=0.7)
    plt.axvline(val_end, linestyle="--", linewidth=1.5, color="gray", alpha=0.7)
    plt.axvline(pd.to_datetime("2025-11-01"), linestyle=":", linewidth=1.5, color=OBSERVED_NOV2025_COLOR, alpha=0.7, label='Nov 2025 start')
    plt.title("Model residuals over time", fontsize=14)
    plt.ylabel("Observed - predicted cases", fontsize=12)
    plt.xlabel("Date", fontsize=12)
    plt.legend(loc="best", fontsize=11)
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "residuals_all_models.png")
    plt.show()

    print("\n" + "=" * 70)
    print("RUNNING INTERVENTION ANALYSIS (Starting November 2025)")
    print("=" * 70)

    future = build_future(df, 12)
    df_ext = pd.concat([df, future]).reset_index(drop=True)

    float_cols_ext = [
        "Dengue", "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3",
        "Pop_CMC", "Pop_Area_1", "Pop_Area_2", "Pop_Area_3",
        "RainFall", "RainDays", "Tem", "RelHumid",
        "PrIndex", "CnIndex", "import_pressure",
        "mech_mean_cases", "hybrid_cases", "pureML_cases",
        "foi_local", "foi_total", "import_seed", "import_seed_rate",
        "growth_rate", "growth_rate_local_contrib", "growth_rate_import_contrib",
        "vector_pressure_frac", "import_pressure_frac",
    ]
    for c in float_cols_ext:
        if c in df_ext.columns:
            df_ext[c] = pd.to_numeric(df_ext[c], errors="coerce").astype(float)

    df_ext["import_pressure_lag1"] = df_ext["import_pressure"].shift(1).fillna(0.0)

    observed_overlay = build_observed_overlay(
        df_ext, start=EXTERNAL_VALIDATION_START, end=EXTERNAL_VALIDATION_END, warn_missing=True
    )
    intervention_results = plot_intervention_impact(
        df_ext, theta_hat, out_dir, obs_overlay=observed_overlay
    )

    # Run parameter sensitivity analysis
    parameter_sensitivity = run_parameter_sensitivity(
        df_ext, theta_hat, out_dir, start_date=CONFIG["INTERVENTION_START"]
    )

    parameter_objective_sensitivity = run_parameter_objective_oat(
        df_fit=train,
        theta_hat=theta_hat,
        out_dir=out_dir,
        fitted_objective=float(res.fun),
    )

    # Run intervention robustness
    intervention_robustness = run_intervention_robustness(df_ext, theta_hat, out_dir)
    plot_intervention_robustness_envelope(intervention_robustness, out_dir)

    # Generate unified forecast and validation figures
    df_extended_2026, external_validation_2026 = create_all_2026_model_figures(
        df_hist=df,
        test_mask=test_mask,
        theta_hat=theta_hat,
        best_res_model=best_res_model,
        best_pure_model=best_pure_model,
        hyb_medians=hyb_medians,
        pure_medians=pure_medians,
        out_dir=out_dir,
    )

    # Baseline predictions with observed overlay
    model_comparison_Oct2025_Jul2026 = plot_baseline_predictions_nov2025_jul2026(
        df_extended=df_extended_2026,
        out_dir=out_dir,
        start=EXTERNAL_VALIDATION_START,
        end=EXTERNAL_VALIDATION_END,
    )

    plot_intervention_timeseries_all_models(
        df_extended=df_extended_2026,
        intervention_results=intervention_results,
        out_dir=out_dir,
        start=EXTERNAL_VALIDATION_START,
        end=EXTERNAL_VALIDATION_END,
    )

    print("\n" + "=" * 70)
    print("SAVING OUTPUTS")
    print("=" * 70)

    out_cols = ["date", "Year", "Month", "Dengue", "mech_mean_cases", "hybrid_cases",
                "pureML_cases", "foi_local", "import_seed_rate", "foi_total",
                "growth_rate", "growth_rate_local_contrib", "growth_rate_import_contrib",
                "vector_pressure_frac", "import_pressure_frac",
                "RainFall", "Tem", "RelHumid", "PrIndex", "CnIndex", "import_pressure"]
    out_cols = [c for c in out_cols if c in df.columns]
    out_df = df[out_cols].copy()

    out_df["err_mech"] = out_df["Dengue"] - out_df["mech_mean_cases"]
    out_df["err_hybrid"] = out_df["Dengue"] - out_df["hybrid_cases"]
    out_df["err_pure"] = out_df["Dengue"] - out_df["pureML_cases"]

    out_csv = out_dir / "policygrade_hybrid_outputs.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"✓ Saved predictions: {out_csv}")

    metrics_path = out_dir / "metrics_train_val_test.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"✓ Saved metrics: {metrics_path}")

    natural_bound_lo, natural_bound_hi = natural_parameter_bounds()
    param_df = pd.DataFrame({
        "param": PARAM_NAMES,
        "estimate": theta_hat,
        "natural_bound_lo": natural_bound_lo,
        "natural_bound_hi": natural_bound_hi,
    })
    if ci_hess is not None:
        lo, hi = ci_hess
        param_df["hess_lo"] = lo
        param_df["hess_hi"] = hi
        param_df["ci_hits_lower_bound"] = np.isclose(
            lo, natural_bound_lo, rtol=1e-6, atol=1e-10
        )
        param_df["ci_hits_upper_bound"] = np.isclose(
            hi, natural_bound_hi, rtol=1e-6, atol=1e-10
        )
    param_path = out_dir / "mechanistic_params_with_CI.csv"
    param_df.to_csv(param_path, index=False)
    print(f"✓ Saved parameters: {param_path}")

    growth_out = growth_results["growth_df"][[
        "date", "growth_rate_raw", "growth_rate_log",
        "growth_rate_local_contrib", "growth_rate_import_contrib",
        "foi_local", "import_seed_rate", "foi_total",
        "vector_pressure_frac", "import_pressure_frac", "cases", "mech_cases"
    ]]
    growth_out.to_csv(out_dir / "growth_rate_analysis.csv", index=False)
    print(f"✓ Saved growth rate analysis: {out_dir / 'growth_rate_analysis.csv'}")

    growth_summary = pd.DataFrame({
        "metric": ["vector_coef", "import_coef", "intercept", "r2", "adj_r2",
                   "vector_p_value", "import_p_value", "n_obs"],
        "value": [growth_results["vector_coef"], growth_results["import_coef"],
                  growth_results["intercept"], growth_results["r2"],
                  growth_results["adj_r2"], growth_results["vector_p_value"],
                  growth_results["import_p_value"], growth_results["n_obs"]]
    })
    growth_summary.to_csv(out_dir / "growth_rate_regression.csv", index=False)
    print(f"✓ Saved growth rate regression: {out_dir / 'growth_rate_regression.csv'}")

    summary_path = out_dir / "SUMMARY.txt"
    with open(summary_path, "w") as f:
        f.write("POLICY-GRADE HYBRID DENGUE MODEL SUMMARY (CMC)\n")
        f.write("=" * 70 + "\n")
        f.write(f"Run time: {stamp()}\n\n")
        f.write(f"Data file: {CONFIG['DATA_PATH']}\n")
        f.write(f"WALK_FORWARD_EVAL: {CONFIG['WALK_FORWARD_EVAL']}\n")
        f.write(f"XGB available: {HAVE_XGB}\n")
        f.write(f"VT_PROB (fixed): {CONFIG.get('VT_PROB', 0.0)}\n")
        f.write(f"Intervention start: {CONFIG['INTERVENTION_START']}\n\n")
        f.write("Splits:\n")
        f.write(f"  Train <= {train_end.date()} | n={int(train_mask.sum())}\n")
        f.write(f"  Val   <= {val_end.date()}   | n={int(val_mask.sum())}\n")
        f.write(f"  Test  >  {val_end.date()}   | n={int(test_mask.sum())}\n\n")
        f.write("Mechanistic parameters (natural):\n")
        f.write(param_df.to_string(index=False))
        f.write("\n\nMetrics:\n")
        f.write(metrics_df.to_string(index=False))
        f.write("\n\nGrowth analysis:\n")
        f.write(growth_summary.to_string(index=False))
        f.write("\n\nIntervention effectiveness (last time row of intervention output):\n")
        f.write(intervention_results.tail(1).to_string(index=False))
        f.write("\n")

    print(f"✓ Saved summary: {summary_path}")

    print("\n" + "=" * 70)
    print("DONE — POLICY-GRADE HYBRID MODEL COMPLETE")
    print("FIXED: Observed data from October 2025 through July 2026 on ALL graphs")
    print("=" * 70)
    print(f"Output folder:\n  {out_dir}")

if __name__ == "__main__":
    main()