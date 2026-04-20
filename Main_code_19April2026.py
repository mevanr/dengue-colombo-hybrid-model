# -*- coding: utf-8 -*-
"""
Created on Sun Apr 19 20:18:27 2026

@author: mevanr
"""

# -*- coding: utf-8 -*-
"""
Hybrid Mechanistic-Machine Learning Framework for Dengue Dynamics in Urban Sri Lanka
===================================================================================

Reference: Dissanayake, S., Rajakaruna, M.A., Sriprathapan, K., Rajakaruna, R.S., 
           Rajakaruna, H., de Silva, W.A.P.P. (2026). Hybridizing mechanistic 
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
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import spearmanr

from scipy.optimize import minimize
from scipy.stats import nbinom, linregress
from scipy.ndimage import gaussian_filter
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

# Set global font sizes for publication-ready plots
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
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
    "DATA_PATH": r"E:/Dengue_25Jan2025/data_dengu_2015_2025_FINAL_Imputed.csv",
    "OUT_DIR": r"E:/Dengue_25Jan2025/FINAL_POLICY_GRADE_HYBRID_OUTPUT_FIXED_Final",

    # Temporal splits
    "TRAIN_END": "2021-12-01",
    "VAL_END": "2023-12-01",

    # Model settings
    "DT": 1.0,            # months
    "N_STARTS": 1,
    "MAXITER": 3000,
    "N_BOOT": 0,
    "BOOT_SEED": 42,

    # Human immunity waning
    "USE_WANING": True,
    "OMEGA_H_INIT": 0.03,  # ~33 months

    # Vertical (transovarial) transmission probability
    "VT_PROB": 0.01,

    # ML settings
    "LAG_MAX": 2,
    "ROLL_WINDOWS": [3],

    # Output
    "SAVE_FIGS": True,
    "FIG_DPI": 300,

    # Evaluation mode
    "WALK_FORWARD_EVAL": True,

    # MAP regularization
    "USE_MAP_PRIORS": True,
    "MAP_WEIGHT": 1.0,

    # Lognormal priors: log(param) ~ Normal(log(mu), sd)
    "PRIOR_LOGN": {
        "sigma_h": {"mu": 5.0, "sd": 0.3},
        "gamma_h": {"mu": 1.0, "sd": 0.3},
        "omega_h": {"mu": 0.03, "sd": 0.5},
        "k": {"mu": 10.0, "sd": 0.8},
        "m0": {"mu": 1.0, "sd": 1.0},
        "eta": {"mu": 0.05, "sd": 0.5},
        "scale_factor": {"mu": 1.0, "sd": 0.3},
    },

    # Logit-normal priors: logit(p) ~ Normal(logit(mu), sd)
    "PRIOR_LOGITN": {
        "rho": {"mu": 0.2, "sd": 1.2},
        "b_mh": {"mu": 0.02, "sd": 0.8},
        "b_hm": {"mu": 0.05, "sd": 1.5},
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

PARAM_NAMES = ["b_mh", "b_hm", "eta", "rho", "sigma_h", "gamma_h", "m0", "k", "omega_h", "scale_factor"]

BOUNDS = [
    (-9, 2),       # b_mh_logit
    (-7, 2),       # b_hm_logit
    (-6, -1.55),   # log_eta
    (-7, 4),       # rho_logit
    (-3, 4),       # log_sigma_h
    (-3, 3),       # log_gamma_h
    (-2, 3),       # log_m0
    (-3, 6),       # log_k
    (-9, 6),       # log_omega_h
    (-6, 7),       # log_scale_factor
]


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

def savefig(path: Path) -> None:
    if CONFIG["SAVE_FIGS"]:
        plt.savefig(path, dpi=CONFIG["FIG_DPI"], bbox_inches="tight")

def fill_with_medians(X: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    X2 = X.copy()
    for c in X2.columns:
        if X2[c].dtype.kind in "if":
            X2[c] = X2[c].fillna(float(med.get(c, 0.0)))
    return X2

def series_growth_rate(x: np.ndarray) -> np.ndarray:
    """Calculate monthly growth rate from case series."""
    x = np.asarray(x, float)
    g = np.zeros_like(x, dtype=float)
    for t in range(1, len(x)):
        prev = max(x[t - 1], 1e-6)
        g[t] = (x[t] - x[t - 1]) / prev
    return g

def build_future(df, months=12):
    """Build future dataframe for forecasting."""
    base_cols = ["RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex", "import_pressure"]
    monthly = df.groupby("Month")[base_cols].mean(numeric_only=True)

    last = df.iloc[-1].copy()
    future = []

    for i in range(1, months + 1):
        m = ((int(last.Month) + i - 1) % 12) + 1
        y = int(last.Year) + (int(last.Month) + i - 1) // 12

        row = last.copy()
        row["Month"] = m
        row["Year"] = y
        row["date"] = pd.Timestamp(y, m, 1)

        for c in base_cols:
            if c in monthly.columns:
                row[c] = float(monthly.loc[m, c])

        future.append(row)

    fut = pd.DataFrame(future)
    fut["import_pressure_lag1"] = fut["import_pressure"].shift(1).fillna(df["import_pressure"].iloc[-1])
    return fut


# ============================================================================
# CORRELATION MATRIX (SPEARMAN)
# ============================================================================

def create_lagged_variables(df: pd.DataFrame, lag_max: int = 2) -> pd.DataFrame:
    """Create lagged versions of key variables for correlation analysis."""
    df_lagged = df.copy()
    
    # Create lagged cases
    for lag in range(1, lag_max + 1):
        df_lagged[f'Cases_lag_{lag}'] = df_lagged['Dengue'].shift(lag)
    
    # Create lagged climate variables
    climate_vars = ['RainFall', 'Tem', 'RelHumid', 'PrIndex', 'CnIndex']
    for var in climate_vars:
        if var in df_lagged.columns:
            for lag in range(1, lag_max + 1):
                df_lagged[f'{var}_lag_{lag}'] = df_lagged[var].shift(lag)
    
    # Create lagged import pressure
    if 'import_pressure' in df_lagged.columns:
        df_lagged['import_pressure_lag_1'] = df_lagged['import_pressure'].shift(1)
    
    return df_lagged


def plot_correlation_matrix(df: pd.DataFrame, out_dir: Path, lag_max: int = 2) -> None:
    """
    Create and save Spearman correlation matrix heatmap.
    """
    # Create lagged variables
    df_lagged = create_lagged_variables(df, lag_max)
    
    # Select key variables for correlation matrix
    variables = [
        'Dengue', 'Cases_lag_1', 'Cases_lag_2',
        'import_pressure', 'import_pressure_lag_1',
        'RainFall', 'RainFall_lag_1', 'RainFall_lag_2',
        'Tem', 'Tem_lag_1', 'Tem_lag_2',
        'RelHumid', 'RelHumid_lag_1', 'RelHumid_lag_2',
        'PrIndex', 'PrIndex_lag_1', 'PrIndex_lag_2',
        'CnIndex', 'CnIndex_lag_1', 'CnIndex_lag_2'
    ]
    
    # Keep only variables that exist in the dataframe
    variables = [v for v in variables if v in df_lagged.columns]
    
    n_vars = len(variables)
    print(f"\nCalculating Spearman correlation matrix for {n_vars} variables...")
    
    # Initialize correlation matrix
    corr_matrix = np.zeros((n_vars, n_vars))
    
    # Calculate Spearman correlations
    for i in range(n_vars):
        for j in range(n_vars):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                # Remove NaN values for this pair
                valid_mask = df_lagged[variables[i]].notna() & df_lagged[variables[j]].notna()
                x = df_lagged.loc[valid_mask, variables[i]].values
                y = df_lagged.loc[valid_mask, variables[j]].values
                
                if len(x) > 2:
                    corr, _ = spearmanr(x, y)
                    corr_matrix[i, j] = corr
                else:
                    corr_matrix[i, j] = np.nan
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Create custom colormap
    cmap = plt.cm.RdYlBu_r
    
    # Plot correlation matrix
    im = ax.imshow(corr_matrix, cmap=cmap, aspect='auto', 
                   vmin=-1, vmax=1, interpolation='nearest')
    
    # Set labels
    ax.set_title(f'Spearman Correlation Matrix (max lag = {lag_max})', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(range(n_vars))
    ax.set_yticks(range(n_vars))
    ax.set_xticklabels(variables, rotation=90, ha='center', fontsize=9)
    ax.set_yticklabels(variables, fontsize=9)
    
    # Add correlation values in cells
    for i in range(n_vars):
        for j in range(n_vars):
            if not np.isnan(corr_matrix[i, j]):
                text_color = 'white' if abs(corr_matrix[i, j]) > 0.6 else 'black'
                ax.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                       ha='center', va='center', fontsize=7, color=text_color)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Spearman's Correlation Coefficient", fontsize=12)
    
    plt.tight_layout()
    savefig(out_dir / "spearman_correlation_matrix.png")
    plt.show()
    
    # Save correlation matrix to CSV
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
    """Calculate mosquito ecological parameters based on climate and entomology."""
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
    """
    Core SEIRS (human) + SEI (mosquito) simulation.
    """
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

        # Adult mosquito control in CMC
        mu_m = mu_m_base * (1.0 + 2.0 * adult)
        a = a_base * (1.0 - 0.5 * adult)

        M = max(Sm + Em + Im, 1.0)

        imp = float(data["import_pressure"].iloc[t]) if ("import_pressure" in data.columns and np.isfinite(data["import_pressure"].iloc[t])) else 0.0

        # Human FOI from mosquitoes
        lambda_local = a * b_mh * (Im / max(Nh + CONFIG["COMMUTER_POOL"], 1.0))

        # Mosquito FOI from humans (gravity model)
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

def hessian_ci(res, z_hat: np.ndarray, alpha: float = 0.05) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    try:
        Hinv = res.hess_inv.todense() if hasattr(res.hess_inv, "todense") else np.array(res.hess_inv)
        Hinv = np.asarray(Hinv, float)
        if Hinv.shape[0] != len(z_hat):
            return None
        se = np.sqrt(np.maximum(np.diag(Hinv), 0))
        if np.any(~np.isfinite(se)):
            return None

        rng = np.random.default_rng(321)
        Z = rng.normal(loc=z_hat, scale=se, size=(6000, len(z_hat)))
        TH = np.array([transform(z) for z in Z], float)
        lo = np.quantile(TH, alpha / 2, axis=0)
        hi = np.quantile(TH, 1 - alpha / 2, axis=0)
        return lo, hi
    except Exception:
        return None


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def make_features(df_in: pd.DataFrame,
                  dengue_for_lags=None,
                  lag_max: int = 2,
                  roll_windows=(3,),
                  mode: str = "hybrid") -> pd.DataFrame:
    """Create feature matrix for ML models."""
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
    """Fit Random Forest and XGBoost models and evaluate on validation."""
    models = {}

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(Xtr, ytr)
    pred_va = rf.predict(Xva)
    models["RF"] = {"model": rf, "val": metrics_dict(yva, pred_va)}

    if HAVE_XGB:
        xg = xgb.XGBRegressor(
            n_estimators=900,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            reg_alpha=0.5,
            min_child_weight=5,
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
    """Generate predictions using fitted models."""
    Xh_all = make_features(
        df_full, dengue_for_lags=None,
        lag_max=CONFIG["LAG_MAX"],
        roll_windows=CONFIG["ROLL_WINDOWS"],
        mode="hybrid"
    )
    Xh_all = fill_with_medians(Xh_all, hyb_medians)
    resid_hat = best_res_model.predict(Xh_all)

    mech = np.maximum(pd.to_numeric(df_full["mech_mean_cases"], errors="coerce").values.astype(float), 1e-6)
    log_hyb = np.log1p(mech) + resid_hat
    hyb = np.maximum(np.expm1(log_hyb), 0.0)

    Xp_all = make_features(
        df_full, dengue_for_lags=None,
        lag_max=CONFIG["LAG_MAX"],
        roll_windows=CONFIG["ROLL_WINDOWS"],
        mode="pure"
    )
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
    """Walk-forward predictions to prevent look-ahead bias."""
    hyb_fit, pure_fit = predict_train_fit(df_full, best_res_model, best_pure_model, hyb_medians, pure_medians)

    y_pred_h = hyb_fit.copy()
    y_pred_p = pure_fit.copy()

    idx = np.arange(len(df_full))
    train_end_idx = int(np.max(idx[train_mask.values]))

    for t in range(train_end_idx + 1, len(df_full)):
        X_t = make_features(
            df_full.iloc[:t + 1],
            dengue_for_lags=y_pred_h[:t + 1],
            lag_max=CONFIG["LAG_MAX"],
            roll_windows=CONFIG["ROLL_WINDOWS"],
            mode="hybrid"
        ).iloc[[t]]
        X_t = fill_with_medians(X_t, hyb_medians)

        resid_hat_t = float(best_res_model.predict(X_t)[0])
        mech_t = float(df_full["mech_mean_cases"].iloc[t])
        log_h_t = np.log1p(max(mech_t, 1e-6)) + resid_hat_t
        y_pred_h[t] = max(np.expm1(log_h_t), 0.0)

        X_t2 = make_features(
            df_full.iloc[:t + 1],
            dengue_for_lags=y_pred_p[:t + 1],
            lag_max=CONFIG["LAG_MAX"],
            roll_windows=CONFIG["ROLL_WINDOWS"],
            mode="pure"
        ).iloc[[t]]
        X_t2 = fill_with_medians(X_t2, pure_medians)

        log_p_t = float(best_pure_model.predict(X_t2)[0])
        y_pred_p[t] = max(np.expm1(log_p_t), 0.0)

    return y_pred_h, y_pred_p


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def plot_feature_importance(model, feature_names, title: str, outpath: Path, topn: int = 25) -> None:
    """Plot feature importance for tree-based models."""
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
    """Create scatter plot of observed vs predicted cases."""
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


# ============================================================================
# GROWTH RATE ANALYSIS
# ============================================================================

def analyze_growth_rate(df: pd.DataFrame, train_mask: pd.Series, val_mask: pd.Series, out_dir: Path) -> Dict:
    """Analyze growth rate decomposition and regression."""
    print("\n" + "=" * 70)
    print("GROWTH RATE ANALYSIS: IMPORTATION VS VECTOR-BORNE PRESSURE")
    print("=" * 70)

    growth_df = pd.DataFrame({
        "date": df["date"],
        "growth_rate": df["growth_rate"],
        "foi_local": df["foi_local"],
        "import_seed": df["import_seed_rate"],
        "foi_total": df["foi_total"],
        "cases": df["Dengue"],
        "mech_cases": df["mech_mean_cases"],
        "vector_pressure_frac": df["vector_pressure_frac"],
        "import_pressure_frac": df["import_pressure_frac"],
        "growth_rate_local_contrib": df["growth_rate_local_contrib"],
        "growth_rate_import_contrib": df["growth_rate_import_contrib"],
    })

    growth_df = growth_df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Growth analysis dataframe shape: {growth_df.shape}")

    # Figure: Growth Rate vs Pressures (3-panel figure)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    ax1 = axes[0]
    sc1 = ax1.scatter(growth_df["import_seed"], growth_df["growth_rate"],
                      alpha=0.6, c=growth_df["vector_pressure_frac"], cmap="viridis")
    plt.colorbar(sc1, ax=ax1, label="Vector-borne fraction")
    ax1.set_xlabel("Importation Pressure (η·imp) [rate]")
    ax1.set_ylabel("Case Growth Rate (monthly)")
    ax1.set_title("A) Growth Rate vs Import Pressure")
    ax1.axhline(y=0, linestyle="--", color="gray", alpha=0.5)
    if len(growth_df) > 1:
        z = np.polyfit(growth_df["import_seed"], growth_df["growth_rate"], 1)
        p = np.poly1d(z)
        xs = growth_df["import_seed"].sort_values()
        r2 = r2_score(growth_df["growth_rate"], p(growth_df["import_seed"]))
        ax1.plot(xs, p(xs), "r--", alpha=0.8, label=f"Slope = {z[0]:.4f}, R²={r2:.3f}")
        ax1.legend()

    ax2 = axes[1]
    sc2 = ax2.scatter(growth_df["foi_local"], growth_df["growth_rate"],
                      alpha=0.6, c=growth_df["import_pressure_frac"], cmap="plasma")
    plt.colorbar(sc2, ax=ax2, label="Import fraction")
    ax2.set_xlabel("Vector-borne Pressure (a·b_mh·Im/M)")
    ax2.set_ylabel("Case Growth Rate")
    ax2.set_title("B) Growth Rate vs Vector-borne Pressure")
    ax2.axhline(y=0, linestyle="--", color="gray", alpha=0.5)
    if len(growth_df) > 1:
        z2 = np.polyfit(growth_df["foi_local"], growth_df["growth_rate"], 1)
        p2 = np.poly1d(z2)
        xs = growth_df["foi_local"].sort_values()
        r2 = r2_score(growth_df["growth_rate"], p2(growth_df["foi_local"]))
        ax2.plot(xs, p2(xs), "r--", alpha=0.8, label=f"Slope = {z2[0]:.4f}, R²={r2:.3f}")
        ax2.legend()

    ax3 = axes[2]
    sc3 = ax3.scatter(growth_df["import_pressure_frac"], growth_df["growth_rate"],
                      alpha=0.6, c=growth_df["vector_pressure_frac"], cmap="coolwarm")
    plt.colorbar(sc3, ax=ax3, label="Vector-borne fraction")
    ax3.set_xlabel("Import Fraction of FOI")
    ax3.set_ylabel("Case Growth Rate")
    ax3.set_title("C) Growth Rate vs Import Fraction")
    ax3.axhline(y=0, linestyle="--", color="gray", alpha=0.5)
    if len(growth_df) > 1:
        z3 = np.polyfit(growth_df["import_pressure_frac"], growth_df["growth_rate"], 1)
        p3 = np.poly1d(z3)
        xs = growth_df["import_pressure_frac"].sort_values()
        r2 = r2_score(growth_df["growth_rate"], p3(growth_df["import_pressure_frac"]))
        ax3.plot(xs, p3(xs), "r--", alpha=0.8, label=f"Slope = {z3[0]:.4f}, R²={r2:.3f}")
        ax3.legend()

    plt.tight_layout()
    savefig(out_dir / "growth_rate_vs_pressures.png")
    plt.close()

    # Figure: Growth rate decomposition over time
    plt.figure(figsize=(14, 6))
    plt.plot(growth_df["date"], growth_df["growth_rate"], label="Total Growth Rate", linewidth=2, color='tab:blue')
    plt.plot(growth_df["date"], growth_df["growth_rate_local_contrib"], label="Local Contribution", linewidth=1.5, alpha=0.8, color='tab:green')
    plt.plot(growth_df["date"], growth_df["growth_rate_import_contrib"], label="Import Contribution", linewidth=1.5, alpha=0.8, color='tab:orange')
    plt.axhline(y=0, linestyle="--", color="gray", alpha=0.5)
    plt.axvline(pd.to_datetime(CONFIG["TRAIN_END"]), linestyle="--", linewidth=1.5, alpha=0.7, color='gray', label="Train/Val split")
    plt.axvline(pd.to_datetime(CONFIG["VAL_END"]), linestyle="--", linewidth=1.5, alpha=0.7, color='gray', label="Val/Test split")
    plt.title("Case Growth Rate Decomposition: Local vs Import Contributions")
    plt.ylabel("Growth Rate (monthly)")
    plt.xlabel("Date")
    plt.legend(loc="best")
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "growth_rate_decomposition.png")
    plt.close()

    # Figure: FOI composition over time
    plt.figure(figsize=(14, 6))
    plt.stackplot(growth_df["date"],
                  growth_df["vector_pressure_frac"],
                  growth_df["import_pressure_frac"],
                  labels=["Vector-borne fraction", "Import fraction"],
                  alpha=0.7,
                  colors=['tab:green', 'tab:orange'])
    plt.axvline(pd.to_datetime(CONFIG["TRAIN_END"]), linestyle="--", linewidth=1.5, alpha=0.7, color='gray')
    plt.axvline(pd.to_datetime(CONFIG["VAL_END"]), linestyle="--", linewidth=1.5, alpha=0.7, color='gray')
    plt.title("Force of Infection Composition Over Time")
    plt.ylabel("Fraction of Total FOI")
    plt.xlabel("Date")
    plt.legend(loc="upper right")
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "foi_composition.png")
    plt.close()

    # Figure: Growth rate response surface
    plt.figure(figsize=(10, 8))
    x_bins = np.linspace(growth_df["foi_local"].quantile(0.05), growth_df["foi_local"].quantile(0.95), 25)
    y_bins = np.linspace(growth_df["import_seed"].quantile(0.05), growth_df["import_seed"].quantile(0.95), 25)

    H, xedges, yedges = np.histogram2d(
        growth_df["foi_local"], growth_df["import_seed"],
        bins=[x_bins, y_bins], weights=growth_df["growth_rate"]
    )
    counts, _, _ = np.histogram2d(growth_df["foi_local"], growth_df["import_seed"], bins=[x_bins, y_bins])
    counts = np.maximum(counts, 1)
    H_mean = H / counts

    im = plt.imshow(H_mean.T, origin="lower",
                    extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                    aspect="auto", cmap="RdYlBu_r", interpolation="bilinear")
    plt.colorbar(im, label="Mean Growth Rate")

    H_smooth = gaussian_filter(H_mean, sigma=0.5)
    plt.contour(H_smooth.T, levels=5, colors="black", alpha=0.5,
                extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])

    plt.xlabel("Vector-borne Pressure (local)")
    plt.ylabel("Importation Pressure (rate)")
    plt.title("Growth Rate Response Surface")
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "growth_rate_response_surface.png")
    plt.show()

    # Regression analysis (printed to console and saved to CSV)
    print("\n" + "=" * 70)
    print("GROWTH RATE REGRESSION ANALYSIS")
    print("=" * 70)

    X = growth_df[["foi_local", "import_seed"]].values
    y = growth_df["growth_rate"].values
    Xc = np.column_stack([np.ones(len(X)), X])

    beta, _, _, _ = np.linalg.lstsq(Xc, y, rcond=None)
    y_pred = Xc @ beta

    r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    n = len(y)
    k = 2
    adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - k - 1, 1)

    slope_vec, intercept_vec, r_vec, p_vec, se_vec = linregress(growth_df["foi_local"], y)
    slope_imp, intercept_imp, r_imp, p_imp, se_imp = linregress(growth_df["import_seed"], y)

    print("\nMULTIPLE LINEAR REGRESSION: Growth = β0 + β1·Vector + β2·Import")
    print("-" * 70)
    print(f"  Intercept (β0):   {beta[0]:.6f}")
    print(f"  Vector coef (β1): {beta[1]:.6f} (simple p~{p_vec:.6f})")
    print(f"  Import coef (β2): {beta[2]:.6f} (simple p~{p_imp:.6f})")
    print(f"  R²:               {r2:.4f}")
    print(f"  Adjusted R²:      {adj_r2:.4f}")
    print(f"  N observations:   {n}")

    print("\nSENSITIVITY (marginal effects; linear model):")
    d_pp = 0.01
    print(f"  If Δ(foi_local) = +0.01 → Δgrowth ≈ {beta[1] * d_pp:+.6f}")
    print(f"  If Δ(import_seed) = +0.01 → Δgrowth ≈ {beta[2] * d_pp:+.6f}")

    mean_vec = float(np.mean(growth_df["foi_local"]))
    mean_imp = float(np.mean(growth_df["import_seed"]))
    d_vec = 0.01 * mean_vec
    d_imp = 0.01 * mean_imp
    print("\n  1% relative increase from mean level:")
    print(f"    mean(foi_local)={mean_vec:.6g} → Δx={d_vec:.6g} → Δgrowth ≈ {beta[1] * d_vec:+.6f}")
    print(f"    mean(import_seed)={mean_imp:.6g} → Δx={d_imp:.6g} → Δgrowth ≈ {beta[2] * d_imp:+.6f}")

    if abs(beta[2]) > 1e-12:
        print(f"\n  |β1/β2| (per-unit scale): {abs(beta[1] / beta[2]):.2f}× (vector vs import)")

    return {
        "vector_coef": float(beta[1]),
        "import_coef": float(beta[2]),
        "intercept": float(beta[0]),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "vector_p_value": float(p_vec),
        "import_p_value": float(p_imp),
        "n_obs": int(n),
        "growth_df": growth_df
    }


# ============================================================================
# SCENARIO CONTROL ANALYSIS
# ============================================================================

def build_scenario_config():
    """Build configuration for intervention scenarios."""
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
    """
    Run intervention scenario simulation.
    """
    d = df.copy()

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

    # CMC larval/breeding controls
    if pr_red > 0:
        d.loc[post_mask, "PrIndex"] = d.loc[post_mask, "PrIndex"] * (1.0 - pr_red)
    if cn_red > 0:
        d.loc[post_mask, "CnIndex"] = d.loc[post_mask, "CnIndex"] * (1.0 - cn_red)

    # Countrywide controls on imported infectious pressure
    national_factor = (1.0 - national_iso) * (1.0 - national_vax)

    if national_factor < 1.0:
        for i in (1, 2, 3):
            ycol = f"Dengue_Area_{i}"
            if ycol in d.columns:
                d.loc[post_mask, ycol] = d.loc[post_mask, ycol] * national_factor

        if "import_pressure" in d.columns:
            d.loc[post_mask, "import_pressure"] = d.loc[post_mask, "import_pressure"] * national_factor

        if "import_pressure_lag1" in d.columns:
            d["import_pressure_lag1"] = d["import_pressure"].shift(1).fillna(d["import_pressure"].iloc[0])

    # CMC transmission control parameter modification
    theta_post = np.array(theta, float).copy()

    if nets > 0:
        theta_post[0] = float(theta[0]) * (1.0 - nets)

    # Pre-intervention simulation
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

    # Post-intervention simulation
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


def plot_intervention_impact(df: pd.DataFrame, theta_hat: np.ndarray, out_dir: Path):
    """Run and visualize intervention scenarios."""
    print("\n" + "=" * 70)
    print("INTERVENTION IMPACT ANALYSIS (Starting November 2025)")
    print("=" * 70)

    intervention_start = pd.to_datetime(CONFIG["INTERVENTION_START"])
    post_mask = df["date"] >= intervention_start
    post_indices = np.where(post_mask)[0]

    scenario_specs = build_scenario_config()

    if len(post_indices) == 0:
        print("\n" + "!" * 70)
        print("WARNING: No data available after intervention start date!")
        print(f"Intervention start: {intervention_start.strftime('%Y-%m-%d')}")
        print(f"Data ends: {df.date.iloc[-1].strftime('%Y-%m-%d')}")
        print("Cannot generate post-intervention plots.")
        print("!" * 70 + "\n")

        empty_results = pd.DataFrame({
            "date": df["date"],
            "baseline_cases": np.nan,
            "baseline_growth": np.nan
        })
        empty_results.to_csv(out_dir / "intervention_analysis.csv", index=False)
        return empty_results

    # Baseline
    base_cases, base_traj, base_foi, base_growth = run_scenario(
        df, theta_hat,
        nets=0.0, pr_red=0.0, cn_red=0.0, habitat=0.0, adult=0.0,
        vax=0.0, iso=0.0, national_iso=0.0, national_vax=0.0,
        start_date=intervention_start
    )
    base_growth_total = series_growth_rate(base_cases)

    # Run all scenarios
    scenario_results = {}
    summary_rows = []

    for spec in scenario_specs:
        params = spec["params"].copy()
        cases, traj, foi, growth = run_scenario(
            df, theta_hat,
            start_date=intervention_start,
            **params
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
            "level": spec["level"]
        }

        total_base_cases = np.sum(base_cases[post_indices])
        total_sc_cases = np.sum(cases[post_indices])

        pct_reduction = 100.0 * (1.0 - total_sc_cases / max(total_base_cases, 1.0))
        avg_growth_base = np.mean(base_growth_total[post_indices]) if len(post_indices) > 0 else np.nan
        avg_growth_sc = np.mean(growth_total[post_indices]) if len(post_indices) > 0 else np.nan

        if np.isfinite(avg_growth_base) and abs(avg_growth_base) > 1e-8:
            growth_reduction = 100.0 * (1.0 - avg_growth_sc / avg_growth_base)
        else:
            growth_reduction = np.nan

        summary_rows.append({
            "scenario_key": spec["key"],
            "family": spec["family"],
            "level_percent": spec["level"],
            "label": spec["label"],
            "total_cases_baseline": float(total_base_cases),
            "total_cases_scenario": float(total_sc_cases),
            "case_reduction_percent": float(pct_reduction),
            "avg_growth_baseline": float(avg_growth_base) if np.isfinite(avg_growth_base) else np.nan,
            "avg_growth_scenario": float(avg_growth_sc) if np.isfinite(avg_growth_sc) else np.nan,
            "growth_reduction_percent": float(growth_reduction) if np.isfinite(growth_reduction) else np.nan
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(["family", "level_percent"]).reset_index(drop=True)
    summary_df.to_csv(out_dir / "intervention_summary_long.csv", index=False)

    # Wide intervention output
    intervention_results = pd.DataFrame({
        "date": df["date"],
        "baseline_cases": base_cases,
        "baseline_growth": base_growth_total
    })
    for spec in scenario_specs:
        key = spec["key"]
        intervention_results[f"{key}_cases"] = scenario_results[key]["cases"]
        intervention_results[f"{key}_growth"] = scenario_results[key]["growth_total"]

    intervention_results.to_csv(out_dir / "intervention_analysis.csv", index=False)
    print(f"✓ Saved intervention analysis: {out_dir / 'intervention_analysis.csv'}")
    print(f"✓ Saved long intervention summary: {out_dir / 'intervention_summary_long.csv'}")

    # Plot styling with original colors
    color_map = {
        "Anti-larval spray in CMC": "tab:green",
        "Habitat destruction / adult mosquito control in CMC": "tab:orange",
        "Human anti-mosquito spray / repellents in CMC": "tab:blue",
        "Dengue patient isolation in CMC + country": "tab:red",
        "Vaccination in country": "tab:purple",
    }
    linestyle_map = {40: "--", 80: "-"}

    plot_mask = df["date"] >= pd.to_datetime("2023-01-01")
    plot_indices = np.where(plot_mask)[0]

    # Figure 1: All scenario cases
    plt.figure(figsize=(16, 7))
    plt.plot(df.loc[plot_mask, "date"], base_cases[plot_indices], color="black", linewidth=2.5, label="Baseline")
    for spec in scenario_specs:
        key = spec["key"]
        fam = spec["family"]
        lev = spec["level"]
        plt.plot(
            df.loc[plot_mask, "date"],
            scenario_results[key]["cases"][plot_indices],
            color=color_map[fam],
            linestyle=linestyle_map[lev],
            linewidth=1.7,
            alpha=0.95,
            label=spec["label"]
        )
    plt.axvline(intervention_start, color="red", linestyle=":", linewidth=2)
    plt.ylabel("Cases", fontsize=14)
    plt.xlabel("Date", fontsize=14)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3, fontsize=10, frameon=True)
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "scenario_cases_all.png")
    plt.show()

    # Figure 2: Case reduction by intervention family
    families = summary_df["family"].unique().tolist()
    
    # Create multi-line x-labels
    multiline_labels = []
    for fam in families:
        words = fam.split()
        if len(words) <= 3:
            multiline_labels.append(fam)
        else:
            lines = []
            line = []
            for word in words:
                line.append(word)
                if len(line) >= 3:
                    lines.append(' '.join(line))
                    line = []
            if line:
                lines.append(' '.join(line))
            multiline_labels.append('\n'.join(lines))
    
    x = np.arange(len(families))
    width = 0.35

    case40 = []
    case80 = []

    for fam in families:
        row40 = summary_df[(summary_df["family"] == fam) & (summary_df["level_percent"] == 40)].iloc[0]
        row80 = summary_df[(summary_df["family"] == fam) & (summary_df["level_percent"] == 80)].iloc[0]
        case40.append(row40["case_reduction_percent"])
        case80.append(row80["case_reduction_percent"])

    fig, ax = plt.subplots(figsize=(14, 8))
    
    b1 = ax.bar(x - width/2, case40, width, label="40% control", alpha=0.85, color='steelblue')
    b2 = ax.bar(x + width/2, case80, width, label="80% control", alpha=0.85, color='coral')
    
    ax.set_ylabel("Case reduction (%)", fontsize=14)
    ax.set_title("Total case reduction by intervention family", fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(multiline_labels, fontsize=12, ha='center')
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(False, axis='y', alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    for bars in [b1, b2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    savefig(out_dir / "scenario_case_reduction_only.png")
    plt.show()

    # Console summary
    print("\n" + "=" * 70)
    print("INTERVENTION EFFECTIVENESS SUMMARY (Nov 2025 onwards)")
    print("=" * 70)
    print(f"Period: {intervention_start.strftime('%b %Y')} to {df.date.iloc[-1].strftime('%b %Y')}")
    print(f"Total months: {len(post_indices)}")
    print(f"Baseline total cases: {np.sum(base_cases[post_indices]):,.0f}")
    print(f"Baseline avg growth:  {np.mean(base_growth_total[post_indices]):.4f}")
    print("\nScenario summary:")
    for _, rr in summary_df.iterrows():
        print(
            f"  {rr['label']:40s} | "
            f"Cases={rr['total_cases_scenario']:8.0f} | "
            f"Case reduction={rr['case_reduction_percent']:6.1f}% | "
            f"Avg growth={rr['avg_growth_scenario']:+.4f} | "
            f"Growth reduction={rr['growth_reduction_percent']:6.1f}%"
        )

    return intervention_results


def forecast_with_ci(df, theta, hybrid_model, medians, B=200):
    """Generate forecast with confidence intervals."""
    future = build_future(df, 12)
    df_all = pd.concat([df, future]).reset_index(drop=True)

    mu = simulate_mech(theta, df_all)[0]
    df_all["mech_mean_cases"] = mu

    preds = []
    for _ in range(B):
        eps = np.random.normal(0, 0.25, len(df_all))
        X = make_features(df_all, mode="hybrid")
        X = fill_with_medians(X, medians)

        resid = hybrid_model.predict(X) + eps
        y = np.expm1(np.log1p(mu) + resid)
        preds.append(y[-12:])

    P = np.array(preds)
    return future["date"], P.mean(0), np.percentile(P, 5, 0), np.percentile(P, 95, 0)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("POLICY-GRADE HYBRID DENGUE MODEL WITH GROWTH RATE ANALYSIS")
    print("=" * 70)

    out_dir = Path(CONFIG["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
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
        0.0,
        0.0,
        np.log(0.03),
        -1.2,
        np.log(1.2),
        np.log(1.0),
        np.log(1.0),
        np.log(12.0),
        np.log(CONFIG["OMEGA_H_INIT"] if CONFIG["USE_WANING"] else 1e-6),
        np.log(1.0),
    ], float)

    best_res = None
    best_fun = np.inf
    rng = np.random.default_rng(123)

    for s in range(CONFIG["N_STARTS"]):
        z_start = z0 + rng.normal(0, 0.6, size=len(z0))
        z_start = np.array([np.clip(z_start[i], BOUNDS[i][0], BOUNDS[i][1]) for i in range(len(z0))], float)

        res_s = minimize(
            obj_unconstrained,
            z_start,
            args=(train,),
            method="L-BFGS-B",
            bounds=BOUNDS,
            options={"maxiter": CONFIG["MAXITER"]}
        )
        if np.isfinite(res_s.fun) and res_s.fun < best_fun:
            best_fun = float(res_s.fun)
            best_res = res_s

    res = best_res
    z_hat = res.x
    theta_hat = transform(z_hat)

    print("\nFITTED PARAMETERS (natural space):")
    print("-" * 60)
    for n, v in zip(PARAM_NAMES, theta_hat):
        print(f"{n:10s}: {v:.6f}")
    print(f"\nOptimization success: {res.success}")
    print(f"Final objective (NLL+MAP): {res.fun:.3f}")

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
        print("Hessian-propagated (approx) 95% CI:")
        print("-" * 60)
        for n, v, a, b in zip(PARAM_NAMES, theta_hat, lo, hi):
            print(f"{n:10s}: {v:10.6f}   [{a:10.6f}, {b:10.6f}]")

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

    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)

    # Timeseries plot with original colors
    plt.figure(figsize=(16, 6))
    plt.plot(df["date"], df["Dengue"], label="Observed", linewidth=2, color='tab:blue')
    plt.plot(df["date"], df["mech_mean_cases"], label="Mechanistic", linewidth=1.5, linestyle="--", alpha=0.9, color='tab:green')
    plt.plot(df["date"], df["hybrid_cases"], label="Hybrid", linewidth=1.8, alpha=0.95, color='tab:red')
    plt.plot(df["date"], df["pureML_cases"], label="Pure ML", linewidth=1.5, alpha=0.9, color='tab:orange')
    plt.axvline(train_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7)
    plt.axvline(val_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7)
    plt.title("CMC Dengue: Observed vs Mechanistic vs Hybrid vs Pure ML", fontsize=16)
    plt.ylabel("Cases", fontsize=14)
    plt.xlabel("Date", fontsize=14)
    plt.legend(loc="upper left", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "timeseries_models.png")
    plt.show()

    scatter_panel(test_mask, "Observed vs Predicted (Test)", out_dir / "scatter_test.png", df)

    # Residuals plot
    plt.figure(figsize=(16, 4))
    resid = df["Dengue"] - df["hybrid_cases"]
    plt.plot(df["date"], resid, color='tab:purple', linewidth=1)
    plt.axhline(0, linestyle="--", color='gray')
    plt.axvline(train_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7)
    plt.axvline(val_end, linestyle="--", linewidth=1.5, color='gray', alpha=0.7)
    plt.title("Hybrid residuals over time", fontsize=14)
    plt.ylabel("Observed - Predicted", fontsize=12)
    plt.xlabel("Date", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    savefig(out_dir / "residuals_hybrid.png")
    plt.show()

    print("\n" + "=" * 70)
    print("RUNNING INTERVENTION ANALYSIS (Starting November 2025)")
    print("=" * 70)

    future = build_future(df, 12)
    df_ext = pd.concat([df, future]).reset_index(drop=True)
    df_ext["import_pressure_lag1"] = df_ext["import_pressure"].shift(1).fillna(0.0)

    intervention_results = plot_intervention_impact(df_ext, theta_hat, out_dir)

    dates_f, mean_f, lo_f, hi_f = forecast_with_ci(df, theta_hat, best_res_model, hyb_medians)

    plt.figure(figsize=(12, 5))
    plt.plot(df.date, df.hybrid_cases, label="Historical", linewidth=2, color='tab:blue')
    plt.plot(dates_f, mean_f, label="Forecast", linewidth=2, color='tab:red')
    plt.fill_between(dates_f, lo_f, hi_f, alpha=0.3, label="90% PI", color='tab:red')
    plt.axvline(pd.to_datetime(CONFIG["INTERVENTION_START"]), color="red", linestyle=":",
                label="Interventions start")
    plt.title("12-Month Dengue Forecast (Hybrid + CI)", fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(False)
    savefig(out_dir / "forecast_ci.png")
    plt.show()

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

    param_df = pd.DataFrame({"param": PARAM_NAMES, "estimate": theta_hat})
    if ci_hess is not None:
        lo, hi = ci_hess
        param_df["hess_lo"] = lo
        param_df["hess_hi"] = hi
    param_path = out_dir / "mechanistic_params_with_CI.csv"
    param_df.to_csv(param_path, index=False)
    print(f"✓ Saved parameters: {param_path}")

    growth_out = growth_results["growth_df"][[
        "date", "growth_rate", "foi_local", "import_seed", "foi_total",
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
    print("DONE — POLICY-GRADE HYBRID MODEL COMPLETE WITH GROWTH RATE ANALYSIS")
    print("AND REVISED SCENARIO CONTROL ANALYSIS FROM NOVEMBER 2025")
    print("=" * 70)
    print(f"Output folder:\n  {out_dir}")


if __name__ == "__main__":
    main()