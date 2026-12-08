# -*- coding: utf-8 -*-
"""
Mechanism-guided machine learning for an open urban dengue system (ECOMOD-26-1863, revision R1)
==============================================================================================
Dissanayake S., Rajakaruna M., Sriprathapan K., Rajakaruna R.S., de Silva W.A.P.P., Rajakaruna H.

ONE SCRIPT FROM DATA TO PAPER.  Running it performs, in order:

  1. main analysis      data, gravity mobility, entomology reconstruction, SEIRS-SEI model with
                        human demography (positivity-preserving integrator), multi-start MAP fit,
                        Laplace covariance, residual and pure learners, time-series CV,
                        validation / test / prospective forecasts, rolling-origin horizons,
                        split-conformal intervals, growth diagnostics, interventions
  2. revision analyses  A convergence  B positivity  C multi-start  D profile likelihoods
                        E local-transmission sensitivity  F mobility  G entomology propagation
                        H ablation  I intervention robustness  J figures  K submitted vs revised
  3. post-processing    local reproduction number, likelihood-ratio test for local transmission,
                        growth accounting, observed-growth regressions, per-bite probability
                        sensitivity, test-calibrated prospective intervals, naive benchmarks
  4. paper outputs      LaTeX tables + results.tex macros (every number in the paper),
                        publication figures, and (if pdflatex is available) main.pdf + supp.pdf

USAGE
    python dengue_cmc_R1_pipeline.py --data data_dengu_2015_2025_FINAL_Imputed.csv \
        --data-original data_dengu_2015_2025_FINAL_Original.csv --out outputs --paper paper

    --learner auto|xgboost|sklearn   gradient-boosting backend (default auto: XGBoost if installed).
                                     The numbers in the submitted R1 PDF were produced with
                                     --learner sklearn; use it to reproduce them exactly.
    --starts N                       optimizer starts (default 20, as in the paper)
    --skip-analysis                  reuse existing outputs in --out; rebuild tables/figures/PDF only
    --no-latex                       do not run pdflatex

    The --paper folder must contain main.tex, supp.tex and refs.bib (supplied with the manuscript);
    tables/, figures/, supp_figures/ and results.tex are (re)written by this script.

REQUIREMENTS
    Python >= 3.10; numpy, pandas, scipy, scikit-learn, matplotlib; optional xgboost (3.x),
    a C compiler (gcc/clang/MinGW) or numba for speed.  Full run: ~20 min with the C kernel. 
"""
from __future__ import annotations

import ctypes
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
# Do not force Agg: Spyder uses the selected inline/Qt backend for its Plots pane.
import matplotlib.dates as mdates
import matplotlib.lines
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import expit, logit as _logit
from scipy.stats import nbinom, qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    xgb = None
    HAVE_XGB = False


class _SklearnXGBRegressor:
    """scikit-learn stand-in with the XGBoost interface used below (no L1/L2/gamma penalties):
    column subsampling -> max_features, min_child_weight -> min_samples_leaf."""

    def __init__(self, n_estimators=500, max_depth=4, learning_rate=0.02, subsample=0.75, colsample_bytree=0.7,
                 reg_lambda=5.0, reg_alpha=1.0, min_child_weight=8, gamma=0.1, objective="reg:squarederror",
                 random_state=42, n_jobs=2):
        from sklearn.ensemble import GradientBoostingRegressor
        self._m = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                            learning_rate=learning_rate, subsample=subsample,
                                            max_features=colsample_bytree, min_samples_leaf=int(min_child_weight),
                                            random_state=random_state)

    def fit(self, X, y):
        self._m.fit(X, y)
        self.feature_names_in_ = self._m.feature_names_in_
        self.feature_importances_ = self._m.feature_importances_
        return self

    def predict(self, X):
        return self._m.predict(X)

    def get_booster(self):
        m = self

        class _B:
            def get_score(self, importance_type="gain"):
                return {n: float(v) for n, v in zip(m.feature_names_in_, m.feature_importances_) if v > 0}
        return _B()


def use_sklearn_learner():
    """Switch the gradient-boosting backend to the scikit-learn stand-in."""
    global xgb, HAVE_XGB
    import types
    xgb = types.SimpleNamespace(XGBRegressor=_SklearnXGBRegressor, __version__="sklearn-GBM stand-in")
    HAVE_XGB = True

HERE = Path(__file__).resolve().parent
# Make companion manuscript_figures_extension importable when run via runpy in Spyder.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


# ============================================================================
# CONFIGURATION
# ============================================================================
CONFIG: Dict = {
    # ---- EDIT THESE THREE PATHS FOR YOUR MACHINE ---------------------------------
    "DATA_PATH": r"E:\Dengue_25Jan2025\data_dengu_2015_2025_FINAL_Imputed.csv",
    "DATA_PATH_ORIGINAL": r"E:\Dengue_25Jan2025\data_dengu_2015_2025_FINAL_Imputed.csv",
    "OUT_DIR": r"E:\Dengue_25Jan2025\outputs_R2",
    # -------------------------------------------------------------------------------
    # e.g. "DATA_PATH": r"D:/Dengue_Github_Repository/data_dengu_2015_2025_FINAL_Imputed.csv",
    # -------------------------------------------------------------------------------

    # what to run
    "RUN_MAIN_ANALYSIS": True,          # fitting, predictions, intervals, growth, interventions
    "RUN_REVISION_ANALYSES": True,      # reviewer analyses A-K (needs the main analysis outputs)

    # chronological partitions (unchanged)
    "TRAIN_END": "2019-08-01",
    "VAL_END": "2023-12-01",
    "FORECAST_ORIGIN": "2025-10-01",

    # R1: numerical integration (sub-steps per month; chosen by convergence test)
    "N_SUB": 120,

    # R1: human demography (removes the population-rescaling step)
    "LIFE_EXPECTANCY_YEARS": 77.0,

    # vertical transmission probability (now applied to offspring of infectious females)
    "VT_PROB": 0.01,

    # mobility (single gravity construction used for both channels)
    "COMMUTER_POOL": 1.5e6,
    "VIS_HOURS_IN_CMC": 4.0,
    "MOSQ_ACTIVE_HOURS": 12.0,
    "TAU_INF_DAYS": 7.0,
    "GRAVITY_BETA": 1.5,
    "AREA_DIST_KM": {1: 10.0, 2: 25.0, 3: 70.0},
    "IMPORT_RATE_CAP": 0.5,

    # mosquito recruitment bounds (per month)
    "LAMBDA_MIN": 100.0,
    "LAMBDA_MAX": 1.0e12,               # R1-ident: ceiling removed (it capped recruitment when K = m0*N)

    # R1-ident: identifiability settings
    "K_MODE": "m0",                     # carrying capacity K(t) = m0 * N_h(t) * (1 + 2 env(t)); m0 = mosquitoes per resident
    "SPINUP_YEARS": 4,                  # initial state from 4 years of Jan-Dec 2015 forcing (replaces S0 = 0.99 N)
    "B_MH_FIXED": 0.5,                  # per-bite transmission probabilities fixed: only m0*b_mh*b_hm is identifiable
    "B_HM_FIXED": 0.5,

    # optimisation
    "N_STARTS": 20,
    "MAXITER": 4000,
    "START_SEED": 123,

    # MAP priors: centre on natural scale, SD on the optimisation (log/logit) scale
    "PRIOR_LOGN": {
        "sigma_h": {"mu": 4.461, "sd": 0.5},
        "gamma_h": {"mu": 0.918, "sd": 0.4},
        "omega_h": {"mu": 0.0249, "sd": 0.5},
        "k": {"mu": 4.763, "sd": 0.6},
        "m0": {"mu": 3.0, "sd": 10.0},     # R1-ident: effectively flat; m0 now scales carrying capacity
        "eta": {"mu": 100.0, "sd": 10.0},  # R1-ident: effectively flat (a sd-1 prior at 1.0 held eta ~100x below the MLE)
        "psi": {"mu": 0.03, "sd": 10.0},   # R1-ident: effectively flat; psi > 1 (more cases than infections) is not biological
    },
    "PRIOR_LOGITN": {
        "b_mh": {"mu": 0.00556, "sd": 1.0},
        "b_hm": {"mu": 0.170, "sd": 0.8},
    },

    # machine learning (unchanged settings)
    "LAG_MAX": 6,
    "ROLL_WINDOWS": [],
    "ML_SEED": 42,

    # forecasting
    "FORECAST_MONTHS": 12,
    "INTERVENTION_START": "2025-11-01",
}

OBSERVED_NOV2025_JUL2026 = {
    "2025-11-01": 321, "2025-12-01": 468, "2026-01-01": 591, "2026-02-01": 371,
    "2026-03-01": 313, "2026-04-01": 234, "2026-05-01": 268, "2026-06-01": 620,
    "2026-07-01": 937,
}

# R1: rho and alpha entered the mean only through their product and were
# structurally non-identifiable; they are replaced by psi = rho*alpha.
PARAM_NAMES = ["b_mh", "b_hm", "eta", "sigma_h", "gamma_h", "m0", "k", "omega_h", "psi"]
PARAM_TRANSFORM = {"b_mh": "logit", "b_hm": "logit", "eta": "log", "sigma_h": "log",
                   "gamma_h": "log", "m0": "log", "k": "log", "omega_h": "log", "psi": "log"}
BOUNDS_Z = {
    "b_mh": (-10.0, 0.0),
    "b_hm": (-6.0, 3.0),
    "eta": (-5.0, 9.0),        # R1-ident: the likelihood optimum (~200) exceeded the previous bound e^4 = 54.6
    "sigma_h": (-1.0, 4.0),
    "gamma_h": (-3.0, 3.0),
    "m0": (-5.0, 6.0),
    "k": (-1.0, 4.0),
    "omega_h": (-6.0, 0.0),
    "psi": (-5.0, 5.0),
}
PARAM_LABELS = {
    "b_mh": "b_mh (mosquito-to-human)", "b_hm": "b_hm (human-to-mosquito)",
    "eta": "eta (importation coupling)", "sigma_h": "sigma_h (month^-1)",
    "gamma_h": "gamma_h (month^-1)", "m0": "m0 (initial mosquito ratio)",
    "k": "k (NB dispersion)", "omega_h": "omega_h (month^-1)",
    "psi": "psi (observation scale)",
}

# Biologically constrained human rates (R1 sensitivity / alternative model)
BIO_SIGMA_H = 30.0 / 5.9   # intrinsic incubation 5.9 d (Chan & Johansson 2012)
BIO_GAMMA_H = 30.0 / 5.0   # viraemic/infectious period ~5 d (Nguyet et al. 2013)


# ============================================================================
# UTILITIES
# ============================================================================
def logit(p):
    return _logit(np.clip(p, 1e-12, 1 - 1e-12))


def to_z(name: str, x: float) -> float:
    return float(logit(x) if PARAM_TRANSFORM[name] == "logit" else np.log(x))


def from_z(name: str, z: float) -> float:
    return float(expit(z) if PARAM_TRANSFORM[name] == "logit" else np.exp(z))


def theta_to_dict(theta: Sequence[float]) -> Dict[str, float]:
    return {n: float(v) for n, v in zip(PARAM_NAMES, theta)}


def safe_mape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.mean(np.abs(y - p) / np.maximum(np.abs(y), 1.0)) * 100.0)


def metrics_dict(y, p) -> Optional[Dict]:
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 2:
        return None
    return {"R2": float(r2_score(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "MAPE_%": safe_mape(y, p), "n": int(len(y))}

# ============================================================================
# DATA
# ============================================================================
def load_data(path: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(path or CONFIG["DATA_PATH"], na_values=["Nan", "NaN", "nan"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if c not in ("Year", "Month"):
            df[c] = df[c].astype(float)
    df["date"] = pd.to_datetime(df["Year"].astype(int).astype(str) + "-"
                                + df["Month"].astype(int).astype(str) + "-01")
    return df.sort_values("date").reset_index(drop=True)


def gravity_shares(df: pd.DataFrame, beta: Optional[float] = None,
                   dists: Optional[Dict[int, float]] = None) -> np.ndarray:
    """Gravity allocation w_i = P_i d_i^-beta / sum_j P_j d_j^-beta (equation 3)."""
    beta = CONFIG["GRAVITY_BETA"] if beta is None else beta
    dists = CONFIG["AREA_DIST_KM"] if dists is None else dists
    raw = []
    for i in (1, 2, 3):
        P = float(np.nanmedian(df[f"Pop_Area_{i}"].to_numpy(float)))
        raw.append(P / dists[i] ** beta)
    raw = np.array(raw)
    return raw / raw.sum()


def add_mobility_columns(df: pd.DataFrame, beta=None, dists=None,
                         commuter_pool=None) -> Tuple[pd.DataFrame, np.ndarray]:
    """R1: one gravity construction for both mobility channels.

    import_pressure(t) = sum_i w_i Y_i(t)/N_i(t)   (connectivity-weighted incidence)
    The submitted version used a second, unrelated distance vector (10, 20, 50 km)
    with exp(-d/200 km) attenuation; that construction has been removed.
    """
    d = df.copy()
    w = gravity_shares(d, beta, dists)
    imp = np.zeros(len(d))
    for i in (1, 2, 3):
        inc = (d[f"Dengue_Area_{i}"] / d[f"Pop_Area_{i}"].replace(0, np.nan)).fillna(0.0)
        d[f"area{i}_inc_raw"] = inc
        imp += w[i - 1] * inc.to_numpy(float)
    d["import_pressure"] = imp
    d["import_pressure_lag1"] = d["import_pressure"].shift(1).fillna(d["import_pressure"].iloc[0])
    pool = CONFIG["COMMUTER_POOL"] if commuter_pool is None else commuter_pool
    for i in (1, 2, 3):
        d.attrs[f"commuters_{i}"] = float(pool * w[i - 1])
    d.attrs["gravity_shares"] = w.tolist()
    d.attrs["commuter_pool"] = float(pool)
    return d, w


def smooth_population(pop: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Linear interpolation between annual values anchored at mid-year (July).

    Annual census/projection values are step functions in the data; anchoring
    them at July and interpolating gives a smooth N(t) whose derivative defines
    births + net migration (no artificial January jumps)."""
    pop = np.asarray(pop, float)
    n = len(pop)
    idx = np.arange(n)
    # one anchor per run of identical consecutive values (normally one per year)
    anchors_x, anchors_y = [], []
    start = 0
    for t in range(1, n + 1):
        if t == n or pop[t] != pop[start]:
            seg = np.arange(start, t)
            # mid-year anchor = July of that block if present, else block centre
            jul = seg[months[seg] == 7]
            anchors_x.append(float(jul[0]) if len(jul) else float(seg.mean()))
            anchors_y.append(pop[start])
            start = t
    if len(anchors_x) == 1:
        return pop.copy()
    return np.interp(idx, anchors_x, anchors_y)


# ============================================================================
# MOSQUITO ECOLOGY (vectorised; functional forms unchanged from submission)
# ============================================================================
def mosquito_ecology(T, Rain, Pr_pct, Cn_pct, adult_ctrl=None, K0=50000.0):
    T = np.where(np.isfinite(T), T, 28.0)
    Rain = np.where(np.isfinite(Rain), np.maximum(Rain, 0.0), 100.0)
    Pr = np.clip(np.where(np.isfinite(Pr_pct), Pr_pct, 7.4) / 100.0, 0.0, 1.0)
    Cn = np.clip(np.where(np.isfinite(Cn_pct), Cn_pct, 6.6) / 100.0, 0.0, 1.0)

    a = 30.0 * np.clip(0.22 * np.exp(0.05 * (T - 28.0)), 0.05, 0.75)       # bites month^-1
    mu = 30.0 * np.clip(0.09 * np.exp(-0.03 * (T - 28.0)), 0.03, 0.22)     # month^-1
    eip = np.clip(12.0 * np.exp(-0.04 * (T - 28.0)), 7.0, 20.0)            # days
    sigma_m = 30.0 / eip

    env_suit = Pr + Cn + Pr * Cn
    temp_suit = np.clip(np.exp(-0.5 * ((T - 28.0) / 5.0) ** 2), 0.3, 1.0)
    rain_eff = np.clip(Rain / 300.0, 0.0, 1.5)
    env_pot = env_suit * temp_suit * rain_eff
    K = K0 * (1.0 + 2.0 * env_pot)
    r = 100.0 * env_pot

    if adult_ctrl is not None:
        c = np.clip(np.asarray(adult_ctrl, float), 0.0, 0.95)
        mu = mu * (1.0 + 2.0 * c)
        a = a * (1.0 - 0.5 * c)
    return a, mu, sigma_m, r, K, env_pot


# ============================================================================
# SIMULATION CORE
#   1st choice: the C kernel below, compiled automatically if gcc/MinGW is found
#   2nd choice: the same kernel in Python, JIT-compiled with numba if installed
#   3rd choice: the same kernel in plain Python (identical results, ~100x slower)
# ============================================================================
SIM_CORE_C = r"""/*
 * sim_core.c -- revised SEIRS-SEI integrator for the CMC dengue model (R1).
 *
 * Continuous-time human SEIRS (with births/deaths) and mosquito SEI model,
 * monthly piecewise-constant environmental forcing, integrated with n_sub
 * sub-steps per month using a linearly implicit (Patankar-type) sequential
 * Euler scheme.  Every update has the form x_new = (x + h*inflow)/(1 + h*outflow_rate)
 * with non-negative inflows and outflow rates, so non-negativity of all
 * compartments is preserved for any step size (no truncation, no rescaling).
 *
 * A pure-Python implementation with identical arithmetic lives in
 * dengue_model_core.py (simulate_core_py) and is used when this library
 * cannot be compiled.
 *
 * Build:  gcc -O3 -shared -fPIC -o sim_core.so sim_core.c   (Linux/macOS)
 *         gcc -O3 -shared -o sim_core.dll sim_core.c        (Windows/MinGW)
 */
#include <math.h>

static double recruitment(double M, double r, double K, double lam_min, double lam_max)
{
    double dens = 1.0 - M / K;
    if (dens < 0.0) dens = 0.0;
    if (M < 100.0) dens *= (M / 100.0);          /* weak Allee factor (original model) */
    double lam = r * M * dens;
    if (lam < lam_min) lam = lam_min;
    if (lam > lam_max) lam = lam_max;
    return lam;
}

/*
 * n         number of months
 * n_sub     sub-steps per month
 * monthly inputs (length n): a, mu_m, sigma_m, r_m, K_m, Nh, dNh, imp_rate, I_vis,
 *                            iso, prot, vax_pulse
 * par: [0]=b_mh [1]=b_hm [2]=sigma_h [3]=gamma_h [4]=omega_h [5]=mu_h [6]=vt
 *      [7]=H_vis (visitor host-equivalents present) [8]=lam_min [9]=lam_max
 * init: S,E,I,R,Sm,Em,Im
 * outputs (length n): inf_loc, inf_imp, lam_h_avg, lam_imp_avg, lam_m_avg,
 *                     states (n*7, end of month), min_state (scalar)
 */
void simulate(int n, int n_sub,
              const double *a, const double *mu_m, const double *sigma_m,
              const double *r_m, const double *K_m,
              const double *Nh, const double *dNh,
              const double *imp_rate, const double *I_vis,
              const double *iso, const double *prot, const double *vax_pulse,
              const double *par, const double *init,
              double *inf_loc, double *inf_imp,
              double *lam_h_avg, double *lam_imp_avg, double *lam_m_avg,
              double *states, double *min_state)
{
    double b_mh = par[0], b_hm = par[1], sig_h = par[2], gam_h = par[3];
    double om_h = par[4], mu_h = par[5], vt = par[6], H_vis = par[7];
    double lam_min = par[8], lam_max = par[9];

    double S = init[0], E = init[1], I = init[2], R = init[3];
    double Sm = init[4], Em = init[5], Im = init[6];
    double h = 1.0 / (double)n_sub;
    double mn = 1e300;

    for (int t = 0; t < n; t++) {
        /* vaccination pulse at the start of the month: S -> R */
        if (vax_pulse[t] > 0.0) {
            double v = vax_pulse[t] * S;
            S -= v; R += v;
        }
        double cl = 0.0, ci = 0.0, slh = 0.0, sli = 0.0, slm = 0.0;
        double at = a[t], mut = mu_m[t], sgm = sigma_m[t], rt = r_m[t], Kt = K_m[t];
        double li = imp_rate[t];
        double pr = prot[t], is = iso[t], Iv = I_vis[t];
        for (int k = 0; k < n_sub; k++) {
            double tau = ((double)k + 0.5) * h;                 /* mid-step time within month */
            double N_obs = Nh[t] + dNh[t] * tau;                 /* linear population path */
            double H = N_obs + H_vis;
            double B = mu_h * N_obs + dNh[t];                    /* births + net migration */
            if (B < 0.0) B = 0.0;

            double lh = at * b_mh * (1.0 - pr) * Im / H;
            double lm = at * b_hm * ((1.0 - is) * (1.0 - pr) * I + Iv) / H;

            /* humans */
            double S1 = (S + h * (B + om_h * R)) / (1.0 + h * (lh + li + mu_h));
            double nl = h * lh * S1, ni = h * li * S1;
            double E1 = (E + nl + ni) / (1.0 + h * (sig_h + mu_h));
            double I1 = (I + h * sig_h * E1) / (1.0 + h * (gam_h + mu_h));
            double R1 = (R + h * gam_h * I1) / (1.0 + h * (om_h + mu_h));

            /* mosquitoes */
            double M = Sm + Em + Im;
            double Lam = recruitment(M, rt, Kt, lam_min, lam_max);
            double fvt = (M > 0.0) ? vt * Im / M : 0.0;
            double Sm1 = (Sm + h * Lam * (1.0 - fvt)) / (1.0 + h * (lm + mut));
            double Em1 = (Em + h * lm * Sm1 + h * Lam * fvt) / (1.0 + h * (sgm + mut));
            double Im1 = (Im + h * sgm * Em1) / (1.0 + h * mut);

            S = S1; E = E1; I = I1; R = R1; Sm = Sm1; Em = Em1; Im = Im1;
            cl += nl; ci += ni;
            slh += lh * h; sli += li * h; slm += lm * h;
            double vals[7] = {S, E, I, R, Sm, Em, Im};
            for (int j = 0; j < 7; j++) if (vals[j] < mn) mn = vals[j];
        }
        inf_loc[t] = cl; inf_imp[t] = ci;
        lam_h_avg[t] = slh; lam_imp_avg[t] = sli; lam_m_avg[t] = slm;
        states[7 * t + 0] = S; states[7 * t + 1] = E; states[7 * t + 2] = I;
        states[7 * t + 3] = R; states[7 * t + 4] = Sm; states[7 * t + 5] = Em;
        states[7 * t + 6] = Im;
    }
    *min_state = mn;
}
"""

_LIB = None


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    build = Path(CONFIG["OUT_DIR"]) / "_sim_core_build"
    ext = ".dll" if sys.platform.startswith("win") else ".so"
    src, lib_path = build / "sim_core.c", build / f"sim_core{ext}"
    try:
        build.mkdir(parents=True, exist_ok=True)
        if (not src.exists()) or src.read_text() != SIM_CORE_C:
            src.write_text(SIM_CORE_C)
            if lib_path.exists():
                lib_path.unlink()
        if not lib_path.exists():
            cmd = ["gcc", "-O3", "-shared", "-o", str(lib_path), str(src)]
            if ext == ".so":
                cmd.insert(3, "-fPIC")
            subprocess.run(cmd, check=True, capture_output=True)
        lib = ctypes.CDLL(str(lib_path))
        dp = ctypes.POINTER(ctypes.c_double)
        lib.simulate.argtypes = [ctypes.c_int, ctypes.c_int] + [dp] * 12 + [dp, dp] + [dp] * 5 + [dp, dp]
        lib.simulate.restype = None
        _LIB = lib
        print("[sim_core] using compiled C kernel")
    except Exception as exc:
        _LIB = False
        print(f"[sim_core] C kernel unavailable ({type(exc).__name__}); "
              f"using {'numba' if _NUMBA_KERNEL is not None else 'pure-Python'} kernel")
    return _LIB


def _ptr(x):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _sim_kernel(n, n_sub, a, mu_m, sigma_m, r_m, K_m, Nh, dNh, imp_rate, I_vis,
                iso, prot, vax, par, init, out, states):
    """Python twin of the C kernel (identical arithmetic); numba-compatible.
    out: (5, n) array -> inf_loc, inf_imp, lam_h, lam_imp, lam_m;  states: (n, 7)."""
    b_mh = par[0]; b_hm = par[1]; sig_h = par[2]; gam_h = par[3]; om_h = par[4]
    mu_h = par[5]; vt = par[6]; H_vis = par[7]; lam_min = par[8]; lam_max = par[9]
    S = init[0]; E = init[1]; I = init[2]; R = init[3]; Sm = init[4]; Em = init[5]; Im = init[6]
    h = 1.0 / n_sub
    mn = 1e300
    for t in range(n):
        if vax[t] > 0.0:
            v = vax[t] * S
            S -= v
            R += v
        cl = 0.0; ci = 0.0; slh = 0.0; sli = 0.0; slm = 0.0
        for k in range(n_sub):
            tau = (k + 0.5) * h
            N_obs = Nh[t] + dNh[t] * tau
            H = N_obs + H_vis
            B = mu_h * N_obs + dNh[t]
            if B < 0.0:
                B = 0.0
            lh = a[t] * b_mh * (1.0 - prot[t]) * Im / H
            lm = a[t] * b_hm * ((1.0 - iso[t]) * (1.0 - prot[t]) * I + I_vis[t]) / H
            li = imp_rate[t]
            S1 = (S + h * (B + om_h * R)) / (1.0 + h * (lh + li + mu_h))
            nl = h * lh * S1
            ni = h * li * S1
            E1 = (E + nl + ni) / (1.0 + h * (sig_h + mu_h))
            I1 = (I + h * sig_h * E1) / (1.0 + h * (gam_h + mu_h))
            R1 = (R + h * gam_h * I1) / (1.0 + h * (om_h + mu_h))
            M = Sm + Em + Im
            dens = 1.0 - M / K_m[t]
            if dens < 0.0:
                dens = 0.0
            if M < 100.0:
                dens *= M / 100.0
            Lam = r_m[t] * M * dens
            if Lam < lam_min:
                Lam = lam_min
            if Lam > lam_max:
                Lam = lam_max
            fvt = vt * Im / M if M > 0.0 else 0.0
            Sm1 = (Sm + h * Lam * (1.0 - fvt)) / (1.0 + h * (lm + mu_m[t]))
            Em1 = (Em + h * lm * Sm1 + h * Lam * fvt) / (1.0 + h * (sigma_m[t] + mu_m[t]))
            Im1 = (Im + h * sigma_m[t] * Em1) / (1.0 + h * mu_m[t])
            S = S1; E = E1; I = I1; R = R1; Sm = Sm1; Em = Em1; Im = Im1
            cl += nl; ci += ni; slh += lh * h; sli += li * h; slm += lm * h
            if S < mn: mn = S
            if E < mn: mn = E
            if I < mn: mn = I
            if R < mn: mn = R
            if Sm < mn: mn = Sm
            if Em < mn: mn = Em
            if Im < mn: mn = Im
        out[0, t] = cl; out[1, t] = ci; out[2, t] = slh; out[3, t] = sli; out[4, t] = slm
        states[t, 0] = S; states[t, 1] = E; states[t, 2] = I; states[t, 3] = R
        states[t, 4] = Sm; states[t, 5] = Em; states[t, 6] = Im
    return mn


try:
    import numba
    _NUMBA_KERNEL = numba.njit(cache=False)(_sim_kernel)
except Exception:
    _NUMBA_KERNEL = None


def simulate_core_py(n, n_sub, a, mu_m, sigma_m, r_m, K_m, Nh, dNh, imp_rate, I_vis,
                     iso, prot, vax, par, init):
    global _NUMBA_KERNEL
    out = np.zeros((5, n)); states = np.zeros((n, 7))
    args = (n, n_sub, a, mu_m, sigma_m, r_m, K_m, Nh, dNh, imp_rate, I_vis, iso, prot, vax,
            np.asarray(par, float), np.asarray(init, float), out, states)
    mn = None
    if _NUMBA_KERNEL is not None:
        try:
            mn = _NUMBA_KERNEL(*args)
        except Exception as exc:
            print(f"[sim_core] numba kernel failed ({type(exc).__name__}); using pure Python")
            _NUMBA_KERNEL = None
            out[:] = 0.0; states[:] = 0.0
    if mn is None:
        mn = _sim_kernel(*args)
    res = dict(zip(["inf_loc", "inf_imp", "lam_h", "lam_imp", "lam_m"], [out[i].copy() for i in range(5)]))
    return res, states, float(mn)


def build_inputs(df: pd.DataFrame, interventions: Optional[Dict] = None) -> Dict:
    """Assemble monthly forcing arrays for the simulator.

    interventions (all optional, arrays of length len(df) with values in [0,1]):
      larv   - proportional reduction of PI and CI (anti-larval control)
      adult  - adult-mosquito control intensity
      prot   - personal protection: proportional reduction of bites on residents
      iso    - removal of infectious residents from mosquito exposure
      src    - proportional reduction of source-region incidence (isolation/vaccination)
      vax    - one-off fraction of CMC susceptibles moved to the immune class
    """
    n = len(df)
    iv = {k: np.zeros(n) for k in ["larv", "adult", "prot", "iso", "src", "vax"]}
    if interventions:
        for k, v in interventions.items():
            iv[k] = np.asarray(v, float)

    PI = df["PrIndex"].to_numpy(float) * (1.0 - iv["larv"])
    CI = df["CnIndex"].to_numpy(float) * (1.0 - iv["larv"])
    a, mu, sm, r, K, env_pot = mosquito_ecology(df["Tem"].to_numpy(float), df["RainFall"].to_numpy(float),
                                       PI, CI, adult_ctrl=iv["adult"])
    months = df["Month"].to_numpy(int)
    Nh = smooth_population(df["Pop_CMC"].to_numpy(float), months)
    dNh = np.r_[np.diff(Nh), 0.0]

    w = np.asarray(df.attrs.get("gravity_shares", gravity_shares(df)), float)
    src = 1.0 - iv["src"]
    inc = np.column_stack([
        (df[f"Dengue_Area_{i}"] / df[f"Pop_Area_{i}"].replace(0, np.nan)).fillna(0.0).to_numpy(float)
        for i in (1, 2, 3)]) * src[:, None]
    imp_index = inc @ w

    phi = float(np.clip(CONFIG["VIS_HOURS_IN_CMC"] / CONFIG["MOSQ_ACTIVE_HOURS"], 0, 1))
    pool = float(df.attrs.get("commuter_pool", CONFIG["COMMUTER_POOL"]))
    comm = pool * w
    inc_lag = np.vstack([inc[:1], inc[:-1]])                    # Y_i(t-1)/N_i(t-1)
    # R1: the configured infectious window (tau_inf/30) is now applied
    I_vis = phi * (inc_lag @ comm) * (CONFIG["TAU_INF_DAYS"] / 30.0)
    H_vis = phi * pool                                          # R1: visitors present
    return dict(n=n, a=a, mu=mu, sigma_m=sm, r=r, K=K, env_pot=env_pot, Nh=Nh, dNh=dNh,
                imp_index=imp_index, I_vis=I_vis, H_vis=H_vis,
                iso=iv["iso"], prot=iv["prot"], vax=iv["vax"])


def initial_state(theta: Dict, N0: float) -> np.ndarray:
    M0 = max(theta["m0"] * N0, 1.0)
    return np.array([0.99 * N0, 0.005 * N0, 0.005 * N0, 0.0, 0.90 * M0, 0.05 * M0, 0.05 * M0])


def model_K(th: Dict, inputs: Dict) -> np.ndarray:
    """Carrying capacity used by the simulator (R1-ident: scaled by m0 when K_MODE = 'm0')."""
    if CONFIG.get("K_MODE", "fixed") == "m0":
        return th["m0"] * inputs["Nh"] * (1.0 + 2.0 * inputs["env_pot"])
    return inputs["K"]


def spinup_init(th: Dict, inputs: Dict, n_sub: Optional[int] = None) -> np.ndarray:
    """R1-ident: initial state = end of SPINUP_YEARS repetitions of the first 12 months of forcing,
    with population held at its first value and no interventions."""
    m = min(12, inputs["n"]); reps = int(CONFIG.get("SPINUP_YEARS", 0))
    if reps <= 0:
        return initial_state(th, inputs["Nh"][0])
    tile = lambda x: np.tile(np.asarray(x, float)[:m], reps)
    sp = {k: tile(inputs[k]) for k in ["a", "mu", "sigma_m", "r", "K", "env_pot", "imp_index", "I_vis"]}
    sp.update(n=m * reps, Nh=np.full(m * reps, float(inputs["Nh"][0])), dNh=np.zeros(m * reps),
              H_vis=inputs["H_vis"], iso=np.zeros(m * reps), prot=np.zeros(m * reps), vax=np.zeros(m * reps))
    s = simulate(th, sp, n_sub=n_sub, init=initial_state(th, inputs["Nh"][0]))
    return s["states"][-1].copy()


def simulate(theta, inputs: Dict, n_sub: Optional[int] = None, init=None,
             use_c: bool = True) -> Dict:
    th = theta_to_dict(theta) if not isinstance(theta, dict) else theta
    n = inputs["n"]
    n_sub = int(n_sub or CONFIG["N_SUB"])
    mu_h = 1.0 / (CONFIG["LIFE_EXPECTANCY_YEARS"] * 12.0)
    imp_rate = np.minimum(np.maximum(th["eta"] * inputs["imp_index"], 0.0), CONFIG["IMPORT_RATE_CAP"])
    par = np.array([th["b_mh"], th["b_hm"], th["sigma_h"], th["gamma_h"], th["omega_h"], mu_h,
                    CONFIG["VT_PROB"], inputs["H_vis"], CONFIG["LAMBDA_MIN"], CONFIG["LAMBDA_MAX"]], float)
    init = spinup_init(th, inputs, n_sub) if init is None else np.asarray(init, float)
    K_arr = model_K(th, inputs)
    arrs = [np.ascontiguousarray(inputs[k], dtype=float) for k in
            ["a", "mu", "sigma_m", "r"]] + [np.ascontiguousarray(K_arr, float)] + \
           [np.ascontiguousarray(inputs[k], dtype=float) for k in ["Nh", "dNh"]]
    imp_rate = np.ascontiguousarray(imp_rate, float)
    I_vis = np.ascontiguousarray(inputs["I_vis"], float)
    iso = np.ascontiguousarray(inputs["iso"], float)
    prot = np.ascontiguousarray(inputs["prot"], float)
    vax = np.ascontiguousarray(inputs["vax"], float)
    lib = _load_lib() if use_c else False
    if lib:
        outs = [np.zeros(n) for _ in range(5)]
        states = np.zeros(n * 7)
        mn = ctypes.c_double(0.0)
        lib.simulate(n, n_sub, *[_ptr(x) for x in arrs], _ptr(imp_rate), _ptr(I_vis),
                     _ptr(iso), _ptr(prot), _ptr(vax), _ptr(par), _ptr(init),
                     *[_ptr(o) for o in outs], _ptr(states), ctypes.byref(mn))
        res = dict(zip(["inf_loc", "inf_imp", "lam_h", "lam_imp", "lam_m"], outs))
        states = states.reshape(n, 7)
        mn = mn.value
    else:
        res, states, mn = simulate_core_py(n, n_sub, *arrs, imp_rate, I_vis, iso, prot, vax, par, init)
    res["states"] = states
    res["min_state"] = mn
    res["new_inf"] = res["inf_loc"] + res["inf_imp"]
    res["mu"] = np.maximum(th["psi"] * res["new_inf"], 1e-6)
    res["N_model"] = states[:, :4].sum(axis=1)
    res["N_target"] = inputs["Nh"] + inputs["dNh"]
    tot = res["new_inf"]
    res["frac_local"] = np.divide(res["inf_loc"], tot, out=np.full(n, np.nan), where=tot > 0)
    res["frac_import"] = 1.0 - res["frac_local"]
    return res


# ============================================================================
# PRIORS, LIKELIHOOD, OBJECTIVE
# ============================================================================
def prior_penalty(th: Dict, free: Sequence[str]) -> float:
    """R1: Gaussian penalties on the optimisation (log/logit) scale."""
    pen = 0.0
    for name in free:
        if name in CONFIG["PRIOR_LOGN"]:
            p = CONFIG["PRIOR_LOGN"][name]
            z = (np.log(th[name]) - np.log(p["mu"])) / p["sd"]
            pen += 0.5 * z * z
        elif name in CONFIG["PRIOR_LOGITN"]:
            p = CONFIG["PRIOR_LOGITN"][name]
            z = (logit(th[name]) - logit(p["mu"])) / p["sd"]
            pen += 0.5 * z * z
    return float(pen)


def nb_loglik(y, mu, k):
    p = k / (k + mu)
    return nbinom.logpmf(y, k, p)


class Objective:
    """MAP objective on the training partition with optional fixed parameters."""

    def __init__(self, df_fit: pd.DataFrame, fixed: Optional[Dict] = None,
                 n_sub: Optional[int] = None, use_prior: bool = True):
        self.df = df_fit.reset_index(drop=True)
        self.inputs = build_inputs(self.df)
        self.y = self.df["Dengue"].to_numpy(float)
        self.fixed = dict(fixed or {})
        self.free = [p for p in PARAM_NAMES if p not in self.fixed]
        self.n_sub = n_sub
        self.use_prior = use_prior
        self.n_eval = 0

    def theta(self, z) -> Dict:
        th = dict(self.fixed)
        for name, zi in zip(self.free, z):
            th[name] = from_z(name, zi)
        return th

    def components(self, th: Dict) -> Tuple[float, float, float]:
        sim = simulate(th, self.inputs, n_sub=self.n_sub)
        ll = nb_loglik(self.y, sim["mu"], th["k"])
        if not np.all(np.isfinite(ll)):
            return 1e12, 1e12, np.nan
        nll = float(-ll.sum())
        pen = prior_penalty(th, self.free) if self.use_prior else 0.0
        return nll + pen, nll, pen

    def __call__(self, z) -> float:
        self.n_eval += 1
        return self.components(self.theta(z))[0]

    def bounds(self):
        return [BOUNDS_Z[p] for p in self.free]

    def z_from_theta(self, th: Dict) -> np.ndarray:
        return np.array([to_z(p, th[p]) for p in self.free])


def prior_centre() -> Dict:
    c = {}
    for name in PARAM_NAMES:
        if name in CONFIG["PRIOR_LOGN"]:
            c[name] = CONFIG["PRIOR_LOGN"][name]["mu"]
        else:
            c[name] = CONFIG["PRIOR_LOGITN"][name]["mu"]
    return c


def run_lbfgsb(obj: Objective, z0, maxiter=None, ftol=1e-10, gtol=1e-6, trace=None):
    lo = np.array([b[0] for b in obj.bounds()]); hi = np.array([b[1] for b in obj.bounds()])
    z0 = np.clip(np.asarray(z0, float), lo + 1e-6, hi - 1e-6)
    if trace is not None:
        trace.append({"phase": "initial", "iter": 0, "objective": float(obj(z0))})
    def callback(xk):
        if trace is not None:
            trace.append({"phase": "optimize", "iter": len(trace), "objective": float(obj(xk))})
    res = minimize(obj, z0, method="L-BFGS-B", bounds=obj.bounds(), callback=callback if trace is not None else None,
                   options={"maxiter": int(maxiter or CONFIG["MAXITER"]), "ftol": ftol,
                            "gtol": gtol, "maxls": 50})
    # polishing restart from the solution (L-BFGS-B memory reset)
    if trace is not None:
        trace.append({"phase": "polish_start", "iter": len(trace), "objective": float(obj(res.x))})
    res2 = minimize(obj, res.x, method="L-BFGS-B", bounds=obj.bounds(), callback=callback if trace is not None else None,
                    options={"maxiter": int(maxiter or CONFIG["MAXITER"]), "ftol": 1e-13,
                             "gtol": 1e-8, "maxls": 100})
    return res2 if res2.fun <= res.fun else res


def projected_gradient_norm(obj: Objective, z, eps=1e-5) -> float:
    z = np.asarray(z, float)
    lo = np.array([b[0] for b in obj.bounds()]); hi = np.array([b[1] for b in obj.bounds()])
    g = np.zeros_like(z)
    f0 = obj(z)
    for i in range(len(z)):
        zp = z.copy(); zm = z.copy()
        zp[i] = min(z[i] + eps, hi[i]); zm[i] = max(z[i] - eps, lo[i])
        g[i] = (obj(zp) - obj(zm)) / max(zp[i] - zm[i], 1e-12)
    # projection: ignore gradient components pushing outward at an active bound
    at_lo = (z - lo) < 1e-6; at_hi = (hi - z) < 1e-6
    g[at_lo & (g > 0)] = 0.0
    g[at_hi & (g < 0)] = 0.0
    return float(np.max(np.abs(g)))


def multistart_fit(df_fit: pd.DataFrame, fixed: Optional[Dict] = None, n_starts: Optional[int] = None,
                   seed: Optional[int] = None, verbose: bool = True, z_extra: Sequence = ()) -> Dict:
    """R1: genuine multi-start MAP estimation.

    Start 1 is the prior centre; further starts are a scrambled Sobol design
    over the central 80% of the transformed bounds, plus any supplied starts."""
    obj = Objective(df_fit, fixed=fixed)
    n_starts = int(n_starts or CONFIG["N_STARTS"])
    pc = prior_centre()
    starts = [np.array([to_z(p, pc[p]) for p in obj.free])]
    starts += [np.asarray(z, float) for z in z_extra]
    if n_starts > len(starts):
        lo = np.array([b[0] for b in obj.bounds()]); hi = np.array([b[1] for b in obj.bounds()])
        sob = qmc.Sobol(d=len(obj.free), scramble=True, seed=seed or CONFIG["START_SEED"])
        u = sob.random(n_starts - len(starts))
        starts += list(lo + (0.1 + 0.8 * u) * (hi - lo))
    rows, best = [], None
    trace_records = []
    for s, z0 in enumerate(starts, 1):
        # Trace the first primary-MAP optimization only; all other optimizations are identical.
        curr_trace = [] if (fixed == BIO and s == 1 and verbose) else None
        res = run_lbfgsb(obj, z0, trace=curr_trace)
        if curr_trace is not None:
            trace_records.extend([{"start": s, **x} for x in curr_trace])
        th = obj.theta(res.x)
        tot, nll, pen = obj.components(th)
        rows.append({"start": s, "objective": tot, "nll": nll, "prior": pen,
                     "success": bool(res.success), "message": str(res.message),
                     "nit": int(res.nit), "nfev": int(res.nfev), **{f"z_{p}": v for p, v in zip(obj.free, res.x)},
                     **{p: th[p] for p in PARAM_NAMES}})
        if verbose:
            print(f"  start {s:02d}/{len(starts)}  J={tot:10.4f}  (nll={nll:9.3f}, prior={pen:6.3f})  "
                  f"success={res.success}")
        if best is None or tot < best[0]:
            best = (tot, res)
    table = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    res = best[1]
    th = obj.theta(res.x)
    out = {"theta": th, "z": res.x, "res": res, "objective": best[0], "starts": table,
           "obj": obj, "free": obj.free, "fixed": dict(obj.fixed)}
    out["components"] = obj.components(th)
    out["pg_norm"] = projected_gradient_norm(obj, res.x)
    out["trace"] = pd.DataFrame(trace_records)
    return out


def numerical_hessian(obj: Objective, z, eps=1e-3) -> np.ndarray:
    z = np.asarray(z, float); n = len(z)
    H = np.zeros((n, n)); f0 = obj(z)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                zp = z.copy(); zm = z.copy(); zp[i] += eps; zm[i] -= eps
                H[i, i] = (obj(zp) - 2 * f0 + obj(zm)) / eps ** 2
            else:
                zpp = z.copy(); zpm = z.copy(); zmp = z.copy(); zmm = z.copy()
                zpp[[i, j]] += eps; zmm[[i, j]] -= eps
                zpm[i] += eps; zpm[j] -= eps; zmp[i] -= eps; zmp[j] += eps
                H[i, j] = H[j, i] = (obj(zpp) - obj(zpm) - obj(zmp) + obj(zmm)) / (4 * eps ** 2)
    return H


# ============================================================================
# MECHANISTIC OUTPUT COLUMNS
# ============================================================================
def attach_mech(df: pd.DataFrame, theta: Dict, interventions=None) -> pd.DataFrame:
    d = df.copy()
    sim = simulate(theta, build_inputs(d, interventions))
    d["mech_mean_cases"] = sim["mu"]
    d["foi_local"] = sim["lam_h"]
    d["import_seed_rate"] = sim["lam_imp"]
    d["foi_total"] = sim["lam_h"] + sim["lam_imp"]
    d["inf_local"] = sim["inf_loc"]
    d["inf_import"] = sim["inf_imp"]
    d["vector_pressure_frac"] = sim["frac_local"]
    d["import_pressure_frac"] = sim["frac_import"]
    g = np.r_[0.0, np.diff(np.log1p(sim["mu"]))]
    d["growth_rate"] = g
    d["growth_rate_local_contrib"] = g * sim["frac_local"]
    d["growth_rate_import_contrib"] = g * sim["frac_import"]
    for j, nm in enumerate(["S", "E", "I", "R", "Sm", "Em", "Im"]):
        d[f"state_{nm}"] = sim["states"][:, j]
    return d


# ============================================================================
# MACHINE-LEARNING FEATURES (unchanged construction)
# ============================================================================
FEATURE_GROUPS = {
    "climate": ["RainFall", "RainDays", "Tem", "RelHumid", "temp_x_rain", "humid_x_rain"],
    "entomology": ["PrIndex", "CnIndex"],
    "mobility": ["import_pressure_lag1", "area1_inc", "area2_inc", "area3_inc"],
    "mechanistic": ["mech_mean_cases", "foi_local", "foi_total", "import_seed_rate",
                    "vector_pressure_frac", "import_pressure_frac", "growth_rate",
                    "growth_rate_local_contrib", "growth_rate_import_contrib", "mech_lag"],
    "lagged_residuals": ["resid_lag"],
    "lagged_cases": ["dengue_lag"],
    "season": ["month", "month_sin", "month_cos"],
}


def feature_group(col: str) -> str:
    import re
    if col.startswith("dengue_lag"):
        return "lagged_cases"
    if col.startswith("resid_lag"):
        return "lagged_residuals"
    if col.startswith("mech_lag"):
        return "mechanistic"
    base = re.sub(r"_lag\d+$", "", col)
    for g in ["climate", "entomology", "mobility", "mechanistic", "season"]:
        if base in FEATURE_GROUPS[g]:
            return g
    return "other"


def make_features(df_in: pd.DataFrame, dengue_for_lags=None, lag_max: int = 6,
                  mode: str = "hybrid") -> pd.DataFrame:
    df2 = df_in
    y_base = (df2["Dengue"].to_numpy(float) if dengue_for_lags is None
              else np.asarray(dengue_for_lags, float))
    X = pd.DataFrame(index=df2.index)
    for c in ["RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex"]:
        X[c] = df2[c].astype(float)
    X["import_pressure_lag1"] = df2["import_pressure_lag1"].astype(float)
    for i in (1, 2, 3):
        X[f"area{i}_inc"] = (df2[f"Dengue_Area_{i}"] / df2[f"Pop_Area_{i}"].where(df2[f"Pop_Area_{i}"] > 0)).fillna(0.0)
    if mode == "hybrid":
        for c in ["mech_mean_cases", "foi_local", "foi_total", "import_seed_rate",
                  "vector_pressure_frac", "import_pressure_frac", "growth_rate",
                  "growth_rate_local_contrib", "growth_rate_import_contrib"]:
            X[c] = df2[c].astype(float)
    X["month"] = df2["Month"].astype(int)
    X["month_sin"] = np.sin(2 * np.pi * X["month"] / 12.0)
    X["month_cos"] = np.cos(2 * np.pi * X["month"] / 12.0)
    yS = pd.Series(y_base, index=df2.index)
    mech = df2["mech_mean_cases"].astype(float) if "mech_mean_cases" in df2 else None
    for L in range(1, lag_max + 1):
        X[f"dengue_lag{L}"] = yS.shift(L)
        if mode == "hybrid" and mech is not None:
            X[f"mech_lag{L}"] = mech.shift(L)
            X[f"resid_lag{L}"] = (yS - mech).shift(L)
        for v in ["RainFall", "Tem", "RelHumid", "PrIndex", "CnIndex", "import_pressure_lag1"]:
            X[f"{v}_lag{L}"] = X[v].shift(L)
    X["temp_x_rain"] = X["Tem"] * X["RainFall"]
    X["humid_x_rain"] = X["RelHumid"] * X["RainFall"]
    return X


def fill_with_medians(X: pd.DataFrame, med: pd.Series) -> pd.DataFrame:
    X2 = X.copy()
    for c in X2.columns:
        X2[c] = X2[c].fillna(float(med.get(c, 0.0)))
    return X2


def xgb_model(params: Optional[Dict] = None):
    p = dict(n_estimators=500, max_depth=4, learning_rate=0.02, subsample=0.75,
             colsample_bytree=0.70, reg_lambda=5.0, reg_alpha=1.0, min_child_weight=8,
             gamma=0.10, objective="reg:squarederror", random_state=CONFIG["ML_SEED"], n_jobs=2)
    if params:
        p.update(params)
    return xgb.XGBRegressor(**p)


def rf_model():
    return RandomForestRegressor(n_estimators=500, max_depth=4, min_samples_split=10,
                                 min_samples_leaf=5, max_features=0.60, bootstrap=True,
                                 max_samples=0.80, random_state=CONFIG["ML_SEED"], n_jobs=2)


# ============================================================================
# CLIMATOLOGICAL (EX-ANTE) COVARIATES AND RECURSIVE PREDICTION
# ============================================================================
EXOG_COLS = ["RainFall", "RainDays", "Tem", "RelHumid", "PrIndex", "CnIndex",
             "Dengue_Area_1", "Dengue_Area_2", "Dengue_Area_3"]


def apply_climatology(df: pd.DataFrame, origin_idx: int, cols=EXOG_COLS) -> pd.DataFrame:
    """Replace covariates after the forecast origin by month-of-year means computed
    only from rows <= origin (no information from beyond the origin)."""
    d = df.copy()
    hist = d.iloc[:origin_idx + 1]
    clim = hist.groupby("Month")[list(cols)].mean()
    fut = d.index > origin_idx
    for c in cols:
        d[c] = d[c].astype(float)
        d.loc[fut, c] = d.loc[fut, "Month"].map(clim[c]).to_numpy(float)
    return d


def append_future_rows(df: pd.DataFrame, months: int) -> pd.DataFrame:
    d = df.copy()
    last = d.iloc[-1]
    rows = []
    for s in range(1, months + 1):
        dt = pd.Timestamp(last["date"]) + pd.DateOffset(months=s)
        r = last.copy()
        r["date"] = dt; r["Year"] = dt.year; r["Month"] = dt.month
        r["Dengue"] = np.nan
        rows.append(r)
    out = pd.concat([d, pd.DataFrame(rows)], ignore_index=True)
    out.attrs = dict(df.attrs)
    return out


def recompute_mobility(d: pd.DataFrame) -> pd.DataFrame:
    w = np.asarray(d.attrs.get("gravity_shares"), float)
    imp = np.zeros(len(d))
    for i in (1, 2, 3):
        imp += w[i - 1] * (d[f"Dengue_Area_{i}"] / d[f"Pop_Area_{i}"].replace(0, np.nan)).fillna(0.0).to_numpy(float)
    d["import_pressure"] = imp
    d["import_pressure_lag1"] = d["import_pressure"].shift(1).fillna(d["import_pressure"].iloc[0])
    return d


def prepare_path(df_obs: pd.DataFrame, origin_idx: int, theta: Dict, covariates: str = "observed",
                 extra_months: int = 0) -> pd.DataFrame:
    """Covariate path for a forecast from origin_idx: observed or climatological
    covariates after the origin; mechanistic outputs re-simulated on that path."""
    d = df_obs.copy()
    d.attrs = dict(df_obs.attrs)
    if extra_months > 0:
        d = append_future_rows(d, extra_months)
    if covariates == "climatology":
        d = apply_climatology(d, origin_idx)
    elif extra_months > 0:
        # rows beyond the data must use climatology regardless
        d = apply_climatology(d, len(df_obs) - 1)
    d = recompute_mobility(d)
    return attach_mech(d, theta)


def recursive_predict(d: pd.DataFrame, model, medians: pd.Series, mode: str, origin_idx: int,
                      feature_cols: Optional[Sequence[str]] = None, lag_max: int = 6) -> np.ndarray:
    """R1: single recursive multi-step routine for every evaluation.

    Case lags are observed up to and including origin_idx and are replaced by the
    model's own predictions afterwards.  Returns case-scale predictions for all rows
    (in-sample fitted values up to the origin)."""
    n = len(d)
    y_obs = d["Dengue"].to_numpy(float)
    y_lag = y_obs.copy()
    y_lag[origin_idx + 1:] = np.nan
    cols = list(feature_cols) if feature_cols is not None else list(getattr(model, "feature_names_in_", medians.index))
    mech = d["mech_mean_cases"].to_numpy(float)
    pred = np.full(n, np.nan)
    # in-sample rows (observed lags)
    X0 = fill_with_medians(make_features(d.iloc[:origin_idx + 1], y_lag[:origin_idx + 1], lag_max, mode)[cols], medians)
    out0 = model.predict(X0)
    if mode == "hybrid":
        pred[:origin_idx + 1] = np.maximum(np.expm1(np.log1p(np.maximum(mech[:origin_idx + 1], 1e-6)) + out0), 0)
    else:
        pred[:origin_idx + 1] = np.maximum(np.expm1(out0), 0)
    for t in range(origin_idx + 1, n):
        lo = max(0, t - lag_max)
        Xt = make_features(d.iloc[lo:t + 1], y_lag[lo:t + 1], lag_max, mode)[cols].iloc[[-1]]
        Xt = fill_with_medians(Xt, medians)
        o = float(model.predict(Xt)[0])
        if mode == "hybrid":
            pred[t] = max(np.expm1(np.log1p(max(mech[t], 1e-6)) + o), 0.0)
        else:
            pred[t] = max(np.expm1(o), 0.0)
        y_lag[t] = pred[t]
    return pred


def train_learners(d: pd.DataFrame, fit_mask: np.ndarray, feature_cols_h=None, feature_cols_p=None,
                   xgb_params=None, learner: str = "XGB"):
    """Fit hybrid-residual and pure-ML learners on rows in fit_mask (observed lags)."""
    Xh = make_features(d, None, CONFIG["LAG_MAX"], "hybrid")
    Xp = make_features(d, None, CONFIG["LAG_MAX"], "pure")
    if feature_cols_h is not None:
        Xh = Xh[list(feature_cols_h)]
    if feature_cols_p is not None:
        Xp = Xp[list(feature_cols_p)]
    y = d["Dengue"].to_numpy(float)
    mech = np.maximum(d["mech_mean_cases"].to_numpy(float), 1e-6)
    yr = np.log1p(y) - np.log1p(mech)
    yp = np.log1p(y)
    fm = np.asarray(fit_mask, bool)
    mh = Xh[fm].median(numeric_only=True); mp = Xp[fm].median(numeric_only=True)
    mk = (lambda: xgb_model(xgb_params)) if learner == "XGB" else rf_model
    hm = mk(); hm.fit(fill_with_medians(Xh[fm], mh), yr[fm])
    pm = mk(); pm.fit(fill_with_medians(Xp[fm], mp), yp[fm])
    return {"hyb": hm, "pure": pm, "med_h": mh, "med_p": mp,
            "cols_h": list(Xh.columns), "cols_p": list(Xp.columns)}


# ============================================================================
# ENTOMOLOGICAL RECONSTRUCTION (Section 2.2)
# ============================================================================
LO, HI = 0.1, 25.0


def _design_pi(df):
    m = df["Month"].to_numpy(float)
    X = {"const": np.ones(len(df)), "sin": np.sin(2 * np.pi * m / 12), "cos": np.cos(2 * np.pi * m / 12)}
    for l in (1, 2, 3):
        X[f"logRD_l{l}"] = np.log1p(df["RainDays"].shift(l))
        X[f"logRF_l{l}"] = np.log1p(df["RainFall"].shift(l))
    for l in (0, 1):
        X[f"T_l{l}"] = df["Tem"].shift(l)
        X[f"H_l{l}"] = df["RelHumid"].shift(l)
    return pd.DataFrame(X, index=df.index)


def _design_ci(df, log_pi):
    m = df["Month"].to_numpy(float)
    return pd.DataFrame({"const": np.ones(len(df)), "sin": np.sin(2 * np.pi * m / 12),
                         "cos": np.cos(2 * np.pi * m / 12), "logPI": log_pi,
                         "T_l2": df["Tem"].shift(2), "H_l2": df["RelHumid"].shift(2)}, index=df.index)


def fit_pi(df, fit_mask):
    X = _design_pi(df)
    y = np.log(df["PrIndex"])
    ok = fit_mask & X.notna().all(axis=1) & y.notna()
    Xo, yo = X[ok].to_numpy(), y[ok].to_numpy()
    beta = np.linalg.lstsq(Xo, yo, rcond=None)[0]
    phi = 0.0
    for _ in range(100):                                    # Cochrane-Orcutt
        e = yo - Xo @ beta
        phi_new = float(np.clip(np.sum(e[1:] * e[:-1]) / np.sum(e[:-1] ** 2), -0.95, 0.95))
        Xs, ys = Xo[1:] - phi_new * Xo[:-1], yo[1:] - phi_new * yo[:-1]
        beta = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        if abs(phi_new - phi) < 1e-10:
            break
        phi = phi_new
    Xs, ys = Xo[1:] - phi * Xo[:-1], yo[1:] - phi * yo[:-1]
    es = ys - Xs @ beta
    s2 = float(es @ es / (len(ys) - Xs.shape[1]))
    cov = s2 * np.linalg.pinv(Xs.T @ Xs)
    e = yo - Xo @ beta
    sd_marg = np.sqrt(s2 / (1 - phi ** 2))
    fitted = Xo @ beta
    return {"beta": beta, "cov": cov, "phi": phi, "s2_innov": s2, "sd_marg": sd_marg,
            "cols": list(X.columns), "resid": e, "ok_index": np.where(ok)[0], "fitted_log": fitted}


def fit_ci(df, fit_mask, log_pi):
    X = _design_ci(df, log_pi)
    y = df["CnIndex"]
    ok = fit_mask & X.notna().all(axis=1) & y.notna()
    Xo, yo = X[ok].to_numpy(), y[ok].to_numpy()
    beta = np.linalg.lstsq(Xo, np.log(yo), rcond=None)[0]
    for _ in range(100):                                    # IRLS, Gamma, log link
        eta = Xo @ beta; mu = np.exp(eta)
        z = eta + (yo - mu) / mu
        beta_new = np.linalg.lstsq(Xo, z, rcond=None)[0]     # weights are 1 for Gamma/log
        if np.max(np.abs(beta_new - beta)) < 1e-12:
            beta = beta_new; break
        beta = beta_new
    mu = np.exp(Xo @ beta)
    disp = float(np.sum(((yo - mu) / mu) ** 2) / (len(yo) - Xo.shape[1]))
    cov = disp * np.linalg.pinv(Xo.T @ Xo)
    return {"beta": beta, "cov": cov, "disp": disp, "cols": list(X.columns), "fitted": mu,
            "ok_index": np.where(ok)[0]}


def entomology_draw(df, fpi, fci, target_mask, n_draws=1000, seed=2024):
    """Predictive draws for rows in target_mask (PI first, then CI | PI)."""
    rng = np.random.default_rng(seed)
    Xp = _design_pi(df).ffill().bfill().to_numpy()
    idx = np.where(target_mask)[0]
    T = len(idx)
    PI = np.zeros((n_draws, T)); CI = np.zeros((n_draws, T))
    Bp = rng.multivariate_normal(fpi["beta"], fpi["cov"], size=n_draws)
    Bc = rng.multivariate_normal(fci["beta"], fci["cov"], size=n_draws)
    shape = 1.0 / fci["disp"]
    for j in range(n_draws):
        e = np.zeros(T)
        e[0] = rng.normal(0, fpi["sd_marg"])
        for k in range(1, T):
            e[k] = fpi["phi"] * e[k - 1] + rng.normal(0, np.sqrt(fpi["s2_innov"]))
        lp = Xp[idx] @ Bp[j] + e
        PI[j] = np.clip(np.exp(lp), LO, HI)
        m = df["Month"].to_numpy(float)[idx]
        Tl2 = df["Tem"].shift(2).bfill().to_numpy()[idx]; Hl2 = df["RelHumid"].shift(2).bfill().to_numpy()[idx]
        Xc = np.column_stack([np.ones(T), np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12),
                              np.log(PI[j]), Tl2, Hl2])
        mu = np.exp(Xc @ Bc[j])
        CI[j] = np.clip(rng.gamma(shape, mu / shape), LO, HI)
    return idx, PI, CI


def entomology_run(out_dir: Path, n_draws=1000):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CONFIG["DATA_PATH_ORIGINAL"], na_values=["Nan", "NaN"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = pd.to_datetime(df["Year"].astype(str) + "-" + df["Month"].astype(str) + "-01")
    sup = pd.read_csv(CONFIG["DATA_PATH"])
    obs = df["PrIndex"].notna().to_numpy()
    print(f"observed entomology months: {df.loc[obs, 'date'].min():%b %Y} - {df.loc[obs, 'date'].max():%b %Y} (n={obs.sum()})")

    fpi = fit_pi(df, obs)
    # CI model fitted on observed PI
    fci = fit_ci(df, obs, np.log(df["PrIndex"]))
    yo = np.log(df["PrIndex"].to_numpy()[fpi["ok_index"]])
    r2_pi = 1 - np.sum((np.exp(yo) - np.exp(fpi["fitted_log"])) ** 2) / np.sum((np.exp(yo) - np.exp(yo).mean()) ** 2)
    ci_o = df["CnIndex"].to_numpy()[fci["ok_index"]]
    r2_ci = 1 - np.sum((ci_o - fci["fitted"]) ** 2) / np.sum((ci_o - ci_o.mean()) ** 2)

    # temporal hold-out: fit to Dec 2024, predict Jan-Oct 2025
    fit_m = obs & (df["date"] <= "2024-12-01").to_numpy()
    hold = obs & (df["date"] > "2024-12-01").to_numpy()
    fpi_h = fit_pi(df, fit_m); fci_h = fit_ci(df, fit_m, np.log(df["PrIndex"]))
    _, PIh, CIh = entomology_draw(df, fpi_h, fci_h, hold, n_draws=n_draws, seed=7)
    yh_pi, yh_ci = df.loc[hold, "PrIndex"].to_numpy(), df.loc[hold, "CnIndex"].to_numpy()
    mh_pi, mh_ci = PIh.mean(0), CIh.mean(0)
    hold_tab = pd.DataFrame({
        "index": ["PI", "CI"],
        "holdout_months": [int(hold.sum())] * 2,
        "holdout_R2": [1 - np.sum((yh_pi - mh_pi) ** 2) / np.sum((yh_pi - yh_pi.mean()) ** 2),
                       1 - np.sum((yh_ci - mh_ci) ** 2) / np.sum((yh_ci - yh_ci.mean()) ** 2)],
        "holdout_RMSE": [np.sqrt(np.mean((yh_pi - mh_pi) ** 2)), np.sqrt(np.mean((yh_ci - mh_ci) ** 2))],
        "holdout_pearson_r": [stats.pearsonr(yh_pi, mh_pi)[0], stats.pearsonr(yh_ci, mh_ci)[0]],
        "coverage_95": [np.mean((yh_pi >= np.percentile(PIh, 2.5, 0)) & (yh_pi <= np.percentile(PIh, 97.5, 0))),
                        np.mean((yh_ci >= np.percentile(CIh, 2.5, 0)) & (yh_ci <= np.percentile(CIh, 97.5, 0)))],
        "climatology_RMSE": [np.sqrt(np.mean((yh_pi - df.loc[fit_m].groupby("Month")["PrIndex"].mean().reindex(df.loc[hold, "Month"]).to_numpy()) ** 2)),
                             np.sqrt(np.mean((yh_ci - df.loc[fit_m].groupby("Month")["CnIndex"].mean().reindex(df.loc[hold, "Month"]).to_numpy()) ** 2))],
    })
    hold_tab.to_csv(out_dir / "entomology_temporal_holdout.csv", index=False)

    miss = ~obs
    idx, PI, CI = entomology_draw(df, fpi, fci, miss, n_draws=n_draws)
    rec = df[["date", "Year", "Month"]].copy()
    rec["PI_observed"] = df["PrIndex"]; rec["CI_observed"] = df["CnIndex"]
    for nm, A in [("PI", PI), ("CI", CI)]:
        for stat, f in [("mean", lambda a: a.mean(0)), ("sd", lambda a: a.std(0)),
                        ("p2.5", lambda a: np.percentile(a, 2.5, 0)), ("p97.5", lambda a: np.percentile(a, 97.5, 0))]:
            col = np.full(len(df), np.nan); col[idx] = f(A); rec[f"{nm}_recon_{stat}"] = col
    rec["PI_supplied"] = sup["PrIndex"]; rec["CI_supplied"] = sup["CnIndex"]
    rec.to_csv(out_dir / "entomology_reconstruction_summary.csv", index=False)
    np.savez_compressed(out_dir / "entomology_reconstruction_draws.npz", idx=idx, PI=PI, CI=CI)

    coef = pd.DataFrame({"model": ["PI (log-linear, AR(1) errors)"] * len(fpi["cols"]) + ["CI | PI (Gamma GLM, log link)"] * len(fci["cols"]),
                         "term": fpi["cols"] + fci["cols"],
                         "estimate": np.r_[fpi["beta"], fci["beta"]],
                         "se": np.r_[np.sqrt(np.diag(fpi["cov"])), np.sqrt(np.diag(fci["cov"]))]})
    coef.to_csv(out_dir / "entomology_reconstruction_coefficients.csv", index=False)
    rm = ~obs
    diag = {"PI_R2_in_sample": r2_pi, "CI_R2_in_sample": r2_ci, "phi_PI": fpi["phi"], "CI_dispersion": fci["disp"],
            "KS_p_PI_obs_vs_recon": stats.ks_2samp(df.loc[obs, "PrIndex"], PI.mean(0)).pvalue,
            "KS_p_CI_obs_vs_recon": stats.ks_2samp(df.loc[obs, "CnIndex"], CI.mean(0)).pvalue,
            "corr_with_supplied_PI": stats.pearsonr(PI.mean(0), sup.loc[rm, "PrIndex"])[0],
            "corr_with_supplied_CI": stats.pearsonr(CI.mean(0), sup.loc[rm, "CnIndex"])[0],
            "mean_abs_diff_supplied_PI": float(np.mean(np.abs(PI.mean(0) - sup.loc[rm, "PrIndex"]))),
            "mean_abs_diff_supplied_CI": float(np.mean(np.abs(CI.mean(0) - sup.loc[rm, "CnIndex"]))),
            "draws_at_bound_PI_%": float(100 * np.mean((PI <= LO) | (PI >= HI))),
            "draws_at_bound_CI_%": float(100 * np.mean((CI <= LO) | (CI >= HI)))}
    pd.Series(diag).to_csv(out_dir / "entomology_reconstruction_diagnostics.csv", header=["value"])
    print(pd.Series(diag).round(4).to_string())
    print(hold_tab.round(3).to_string(index=False))
    return {"df": df, "rec": rec, "idx": idx, "PI": PI, "CI": CI, "diag": diag, "holdout": hold_tab}




# ============================================================================
# MAIN ANALYSIS
# ============================================================================
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8.5,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
    "pdf.fonttype": 42,
})
COL = {"Observed": "#212121", "Mechanistic": "#2E7D32", "Hybrid": "#1565C0",
       "Pure ML": "#EF6C00", "Prospective": "#C62828"}

# reduced feature sets (R1, reviewer 4 comment 8): pre-specified, not data-selected
REDUCED_H = ["mech_mean_cases", "foi_local", "import_seed_rate", "Tem", "RainFall", "RelHumid",
             "PrIndex", "CnIndex", "import_pressure_lag1", "area1_inc", "area2_inc", "area3_inc",
             "month_sin", "month_cos", "resid_lag1", "resid_lag2", "dengue_lag1",
             "Tem_lag1", "RainFall_lag1", "RainFall_lag2"]
REDUCED_P = ["Tem", "RainFall", "RelHumid", "PrIndex", "CnIndex", "import_pressure_lag1",
             "area1_inc", "area2_inc", "area3_inc", "month_sin", "month_cos", "dengue_lag1",
             "dengue_lag2", "Tem_lag1", "RainFall_lag1", "RainFall_lag2"]
XGB_GRID = [dict(max_depth=d, min_child_weight=m, n_estimators=n)
            for d in (2, 3, 4) for m in (4, 8) for n in (300, 500)]


# ============================================================================
# helpers
# ============================================================================
def month_axis(ax, interval=6, fmt="%b\n%Y", rotate=0):
    """R1 (reviewer 3, 4f): monthly tick labels on every time-series figure."""
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    for lab in ax.get_xticklabels():
        lab.set_rotation(rotate)


SPYDER_SHOW_PLOTS = True

def _spyder_show(fig):
    """Send the already-saved Matplotlib figure to Spyder's Plots pane.

    Spyder: Preferences > IPython console > Graphics > Inline.
    No effect on numerical analyses or figure exports.
    """
    if not SPYDER_SHOW_PLOTS:
        return
    try:
        plt.figure(fig.number)
        plt.show()
    except Exception as exc:
        print(f"[Spyder plots] display failed: {exc}")


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    _spyder_show(fig)
    plt.close(fig)


def partitions(df):
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    va = ((df["date"] > CONFIG["TRAIN_END"]) & (df["date"] <= CONFIG["VAL_END"])).to_numpy()
    te = (df["date"] > CONFIG["VAL_END"]).to_numpy()
    return tr, va, te


def observed_prospective() -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(list(OBSERVED_NOV2025_JUL2026)),
                         "observed": list(OBSERVED_NOV2025_JUL2026.values())})


def load_prepared(beta=None, dists=None, pool=None, data_path=None):
    df = load_data(data_path)
    df, w = add_mobility_columns(df, beta=beta, dists=dists, commuter_pool=pool)
    return df


def fit_mechanistic(df, variant="biological", n_starts=None, verbose=True, z_extra=()):
    tr, _, _ = partitions(df)
    train = df[tr].copy(); train.attrs = dict(df.attrs)
    fixed = ({"sigma_h": BIO_SIGMA_H, "gamma_h": BIO_GAMMA_H,
              "b_mh": CONFIG["B_MH_FIXED"], "b_hm": CONFIG["B_HM_FIXED"]} if variant == "biological"
             else {"b_mh": CONFIG["B_MH_FIXED"], "b_hm": CONFIG["B_HM_FIXED"]})
    return multistart_fit(train, fixed=fixed, n_starts=n_starts, verbose=verbose, z_extra=z_extra)


# ============================================================================
# learner selection and time-series cross-validation
# ============================================================================
def ts_cv_score(d, cols_h, cols_p, xgb_params, fold_starts=(48, 60, 72, 84, 96), fold_len=12):
    """Expanding-window CV over training+validation months (log-scale RMSE, one-step)."""
    y = d["Dengue"].to_numpy(float)
    mech = np.maximum(d["mech_mean_cases"].to_numpy(float), 1e-6)
    Xh = make_features(d, None, CONFIG["LAG_MAX"], "hybrid")[cols_h]
    Xp = make_features(d, None, CONFIG["LAG_MAX"], "pure")[cols_p]
    eh, ep = [], []
    for s in fold_starts:
        fit = np.arange(len(d)) < s
        ev = (np.arange(len(d)) >= s) & (np.arange(len(d)) < s + fold_len)
        mh = Xh[fit].median(); mp = Xp[fit].median()
        hm = xgb_model(xgb_params).fit(fill_with_medians(Xh[fit], mh), (np.log1p(y) - np.log1p(mech))[fit])
        pm = xgb_model(xgb_params).fit(fill_with_medians(Xp[fit], mp), np.log1p(y)[fit])
        ph = np.log1p(mech[ev]) + hm.predict(fill_with_medians(Xh[ev], mh))
        pp = pm.predict(fill_with_medians(Xp[ev], mp))
        eh.append(np.sqrt(np.mean((np.log1p(y[ev]) - ph) ** 2)))
        ep.append(np.sqrt(np.mean((np.log1p(y[ev]) - pp) ** 2)))
    return float(np.mean(eh)), float(np.mean(ep)), eh, ep


def learner_selection(d, out: Path):
    """(a) submitted protocol: RF vs XGB on validation log RMSE;
       (b) R1: expanding-window CV over XGB settings x {full, reduced} feature sets."""
    tr, va, _ = partitions(d)
    Xh = make_features(d, None, CONFIG["LAG_MAX"], "hybrid")
    Xp = make_features(d, None, CONFIG["LAG_MAX"], "pure")
    y = d["Dengue"].to_numpy(float)
    mech = np.maximum(d["mech_mean_cases"].to_numpy(float), 1e-6)
    yr, yp = np.log1p(y) - np.log1p(mech), np.log1p(y)
    rows = []
    for target, X, yy in [("hybrid residual", Xh, yr), ("pure ML", Xp, yp)]:
        med = X[tr].median()
        for name, mk in [("RF", rf_model), ("XGB", xgb_model)]:
            m = mk(); m.fit(fill_with_medians(X[tr], med), yy[tr])
            p = m.predict(fill_with_medians(X[va], med))
            rows.append({"target": target, "learner": name,
                         "val_log_R2": r2_score(yy[va], p),
                         "val_log_RMSE": float(np.sqrt(np.mean((yy[va] - p) ** 2)))})
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "table_learner_selection_validation.csv", index=False)

    trva = tr | va
    dcv = d[trva].reset_index(drop=True)
    cv_rows = []
    for fs, ch, cp in [("full", list(Xh.columns), list(Xp.columns)), ("reduced", REDUCED_H, REDUCED_P)]:
        for g in XGB_GRID:
            sh, sp, eh, ep = ts_cv_score(dcv, ch, cp, g)
            cv_rows.append({"feature_set": fs, "n_features_hybrid": len(ch), "n_features_pure": len(cp),
                            **g, "cv_logRMSE_hybrid": sh, "cv_logRMSE_pure": sp})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(out / "table_timeseries_cv.csv", index=False)
    return sel, cv


# ============================================================================
# hybrid pipeline (used by the main analysis, ablations and sensitivity runs)
# ============================================================================
def hybrid_pipeline(df, theta, cols_h=None, cols_p=None, xgb_params=None, learner="XGB",
                    do_exante_test=True, n_future=None):
    """Return predictions/metrics for validation, test and prospective horizons."""
    n_future = n_future or CONFIG["FORECAST_MONTHS"]
    d = attach_mech(df, theta)
    tr, va, te = partitions(d)
    i_tr, i_va = int(np.where(tr)[0].max()), int(np.where(va)[0].max())
    i_last = len(d) - 1
    res = {"d": d}

    # validation: train-only learners, recursive from Aug 2020, observed covariates
    L_tr = train_learners(d, tr, cols_h, cols_p, xgb_params, learner)
    pv_h = recursive_predict(d, L_tr["hyb"], L_tr["med_h"], "hybrid", i_tr, L_tr["cols_h"])
    pv_p = recursive_predict(d, L_tr["pure"], L_tr["med_p"], "pure", i_tr, L_tr["cols_p"])

    # test: train+validation learners, origin Dec 2023
    L = train_learners(d, tr | va, cols_h, cols_p, xgb_params, learner)
    pt_h = recursive_predict(d, L["hyb"], L["med_h"], "hybrid", i_va, L["cols_h"])
    pt_p = recursive_predict(d, L["pure"], L["med_p"], "pure", i_va, L["cols_p"])
    res.update(L=L, L_tr=L_tr)
    pred = pd.DataFrame({"date": d["date"], "observed": d["Dengue"],
                         "mech": d["mech_mean_cases"],
                         "hyb_val": pv_h, "pure_val": pv_p, "hyb_test": pt_h, "pure_test": pt_p})
    if do_exante_test:
        dx = prepare_path(df, i_va, theta, "climatology")
        pred["mech_test_exante"] = dx["mech_mean_cases"].to_numpy()
        pred["hyb_test_exante"] = recursive_predict(dx, L["hyb"], L["med_h"], "hybrid", i_va, L["cols_h"])
        pred["pure_test_exante"] = recursive_predict(dx, L["pure"], L["med_p"], "pure", i_va, L["cols_p"])

    # prospective: origin Oct 2025, 12 months of climatological covariates
    dfut = prepare_path(df, i_last, theta, "climatology", extra_months=n_future)
    fut = pd.DataFrame({"date": dfut["date"], "mech": dfut["mech_mean_cases"],
                        "hyb": recursive_predict(dfut, L["hyb"], L["med_h"], "hybrid", i_last, L["cols_h"]),
                        "pure": recursive_predict(dfut, L["pure"], L["med_p"], "pure", i_last, L["cols_p"])})
    fut = fut.iloc[i_last + 1:].reset_index(drop=True)
    obs = observed_prospective()
    fut = fut.merge(obs, on="date", how="left")
    res.update(pred=pred, future=fut, dfut=dfut)

    # metrics
    rows = []
    y = d["Dengue"].to_numpy(float)
    def add(period, model, yy, pp):
        m = metrics_dict(yy, pp)
        if m:
            rows.append({"period": period, "model": model, **m})
    add("Training (fitted, descriptive)", "Mechanistic", y[tr], d["mech_mean_cases"][tr])
    add("Training (fitted, descriptive)", "Hybrid", y[tr], pv_h[tr])
    add("Training (fitted, descriptive)", "Pure ML", y[tr], pv_p[tr])
    add(f"Validation (origin {pd.Timestamp(CONFIG['TRAIN_END']).strftime('%b %Y')})", "Mechanistic", y[va], d["mech_mean_cases"][va])
    add(f"Validation (origin {pd.Timestamp(CONFIG['TRAIN_END']).strftime('%b %Y')})", "Hybrid", y[va], pv_h[va])
    add(f"Validation (origin {pd.Timestamp(CONFIG['TRAIN_END']).strftime('%b %Y')})", "Pure ML", y[va], pv_p[va])
    add("Test (origin Dec 2023, observed covariates)", "Mechanistic", y[te], d["mech_mean_cases"][te])
    add("Test (origin Dec 2023, observed covariates)", "Hybrid", y[te], pt_h[te])
    add("Test (origin Dec 2023, observed covariates)", "Pure ML", y[te], pt_p[te])
    if do_exante_test:
        add("Test (origin Dec 2023, climatological covariates)", "Mechanistic", y[te], pred["mech_test_exante"][te])
        add("Test (origin Dec 2023, climatological covariates)", "Hybrid", y[te], pred["hyb_test_exante"][te])
        add("Test (origin Dec 2023, climatological covariates)", "Pure ML", y[te], pred["pure_test_exante"][te])
    fo = fut.dropna(subset=["observed"])
    for nm, c in [("Mechanistic", "mech"), ("Hybrid", "hyb"), ("Pure ML", "pure")]:
        add("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", nm, fo["observed"], fo[c])
    yc = np.r_[y[te], fo["observed"].to_numpy(float)]
    for nm, c1, c2 in [("Mechanistic", d["mech_mean_cases"][te], "mech"),
                       ("Hybrid", pt_h[te], "hyb"), ("Pure ML", pt_p[te], "pure")]:
        add("Test + prospective (n = 31)", nm, yc, np.r_[np.asarray(c1, float), fo[c2].to_numpy(float)])
    res["metrics"] = pd.DataFrame(rows)
    return res


# ============================================================================
# rolling-origin horizons and calibrated intervals
# ============================================================================
def rolling_origin(df, theta, L, origins, H=12, covariates="climatology"):
    """Forecasts from each origin for horizons 1..H (fixed learners L)."""
    rows = []
    y = df["Dengue"].to_numpy(float)
    for o in origins:
        dpath = prepare_path(df, o, theta, covariates) if covariates == "climatology" else attach_mech(df, theta)
        ph = recursive_predict(dpath.iloc[:min(o + H, len(df) - 1) + 1], L["hyb"], L["med_h"], "hybrid", o, L["cols_h"])
        pp = recursive_predict(dpath.iloc[:min(o + H, len(df) - 1) + 1], L["pure"], L["med_p"], "pure", o, L["cols_p"])
        for h in range(1, H + 1):
            t = o + h
            if t >= len(df):
                break
            rows.append({"origin": df["date"].iloc[o], "target": df["date"].iloc[t], "h": h,
                         "observed": y[t], "Mechanistic": dpath["mech_mean_cases"].iloc[t],
                         "Hybrid": ph[t], "Pure ML": pp[t], "covariates": covariates})
    return pd.DataFrame(rows)


def horizon_metrics(ro: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cov, h), g in ro.groupby(["covariates", "h"]):
        for m in ["Mechanistic", "Hybrid", "Pure ML"]:
            mm = metrics_dict(g["observed"], g[m])
            lr = np.sqrt(np.mean((np.log1p(g["observed"]) - np.log1p(g[m])) ** 2))
            rows.append({"covariates": cov, "h": h, "model": m, "n": len(g), "R2": mm["R2"],
                         "RMSE": mm["RMSE"], "MAE": mm["MAE"], "MAPE_%": mm["MAPE_%"], "log_RMSE": lr})
    return pd.DataFrame(rows)


HBANDS = [(1, 3), (4, 6), (7, 12)]


def conformal_quantiles(ro_cal: pd.DataFrame, levels=(0.5, 0.8, 0.9)) -> pd.DataFrame:
    """Split-conformal log-scale error quantiles by horizon band."""
    rows = []
    for m in ["Mechanistic", "Hybrid", "Pure ML"]:
        for lo, hi in HBANDS:
            g = ro_cal[(ro_cal["h"] >= lo) & (ro_cal["h"] <= hi)]
            e = np.log1p(g["observed"]) - np.log1p(g[m])
            n = len(e)
            for lev in levels:
                a = 1 - lev
                ql = np.quantile(e, max(a / 2 * (n + 1) / n - 1 / n, 0), method="lower") if n > 5 else np.nan
                qh = np.quantile(e, min((1 - a / 2) * (n + 1) / n, 1), method="higher") if n > 5 else np.nan
                rows.append({"model": m, "h_lo": lo, "h_hi": hi, "level": lev, "q_lo": ql, "q_hi": qh, "n_cal": n})
    return pd.DataFrame(rows)


def add_intervals(fc: pd.DataFrame, q: pd.DataFrame, model: str, hcol="h", level=0.9):
    lo = np.full(len(fc), np.nan); hi = np.full(len(fc), np.nan)
    for i, h in enumerate(fc[hcol].to_numpy()):
        r = q[(q["model"] == model) & (q["level"] == level) & (q["h_lo"] <= h) & (q["h_hi"] >= h)]
        if len(r):
            base = np.log1p(fc[model].iloc[i])
            lo[i] = max(np.expm1(base + r["q_lo"].iloc[0]), 0)
            hi[i] = np.expm1(base + r["q_hi"].iloc[0])
    return lo, hi


def coverage_table(ro_eval: pd.DataFrame, q: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for m in ["Mechanistic", "Hybrid", "Pure ML"]:
        for lev in sorted(q["level"].unique()):
            lo, hi = add_intervals(ro_eval, q, m, level=lev)
            inside = (ro_eval["observed"] >= lo) & (ro_eval["observed"] <= hi)
            for (a, b) in HBANDS + [(1, 12)]:
                sel = (ro_eval["h"] >= a) & (ro_eval["h"] <= b)
                if sel.sum():
                    rows.append({"evaluation": label, "model": m, "nominal": lev, "h_band": f"{a}-{b}",
                                 "n": int(sel.sum()), "empirical_coverage": float(inside[sel].mean()),
                                 "mean_width": float(np.nanmean((hi - lo)[sel]))})
    return pd.DataFrame(rows)


# ============================================================================
# growth / composition diagnostics (R1: time-series-robust inference)
# ============================================================================
def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    return beta, e


def newey_west_se(X, e, L=None):
    n, p = X.shape
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if L is None else L
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / (n - p)
    return np.sqrt(np.diag(V)), L


def ljung_box(e, lags=(6, 12)):
    e = e - e.mean(); n = len(e)
    acf = np.array([np.sum(e[k:] * e[:-k]) / np.sum(e * e) for k in range(1, max(lags) + 1)])
    out = {}
    for L in lags:
        Q = n * (n + 2) * np.sum(acf[:L] ** 2 / (n - np.arange(1, L + 1)))
        out[L] = (float(Q), float(stats.chi2.sf(Q, L)))
    return out, acf


def cochrane_orcutt(X, y, iters=50):
    beta, e = ols(X, y)
    rho = 0.0
    for _ in range(iters):
        rho_new = float(np.sum(e[1:] * e[:-1]) / np.sum(e[:-1] ** 2))
        Xs = X[1:] - rho_new * X[:-1]; ys = y[1:] - rho_new * y[:-1]
        beta, _ = ols(Xs, ys)
        e = y - X @ beta
        if abs(rho_new - rho) < 1e-8:
            break
        rho = rho_new
    Xs = X[1:] - rho * X[:-1]; ys = y[1:] - rho * y[:-1]
    b, es = ols(Xs, ys)
    n, p = Xs.shape
    s2 = es @ es / (n - p)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xs.T @ Xs)))
    return b, se, rho


def growth_analysis(d: pd.DataFrame, out: Path) -> dict:
    g = pd.DataFrame({"date": d["date"],
                      "log_growth": np.r_[np.nan, np.diff(np.log1p(d["mech_mean_cases"].to_numpy()))],
                      "lam_local": d["foi_local"], "lam_import": d["import_seed_rate"],
                      "import_frac": d["import_pressure_frac"], "inf_local": d["inf_local"],
                      "inf_import": d["inf_import"], "mech": d["mech_mean_cases"],
                      "observed": d["Dengue"]}).dropna().reset_index(drop=True)
    # R1: 12-month burn-in so that the arbitrary initial conditions (Jan 2015) do not enter
    g = g[g["date"] >= pd.Timestamp("2016-01-01")].reset_index(drop=True)
    g.to_csv(out / "growth_composition_timeseries.csv", index=False)
    y = g["log_growth"].to_numpy()
    rows = []
    specs = {"local only": ["lam_local"], "import only": ["lam_import"],
             "import fraction": ["import_frac"], "joint": ["lam_local", "lam_import"]}
    for nm, cols in specs.items():
        Z = g[cols].to_numpy()
        Zs = (Z - Z.mean(0)) / Z.std(0)              # standardised (comparable) effects
        X = np.column_stack([np.ones(len(g)), Zs])
        b, e = ols(X, y)
        n, p = X.shape
        s2 = e @ e / (n - p)
        se_cl = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        se_nw, L = newey_west_se(X, e)
        b_co, se_co, rho = cochrane_orcutt(X, y)
        lb, _ = ljung_box(e)
        dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
        r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
        for j, term in enumerate(["intercept"] + cols):
            rows.append({"model": nm, "term": term, "std_coef": b[j],
                         "p_classical": 2 * stats.t.sf(abs(b[j] / se_cl[j]), n - p),
                         "se_newey_west": se_nw[j], "p_newey_west": 2 * stats.norm.sf(abs(b[j] / se_nw[j])),
                         "coef_AR1_FGLS": b_co[j], "p_AR1_FGLS": 2 * stats.t.sf(abs(b_co[j] / se_co[j]), n - 1 - p),
                         "AR1_rho": rho, "R2": r2, "durbin_watson": dw,
                         "ljung_box_Q6_p": lb[6][1], "ljung_box_Q12_p": lb[12][1], "NW_lag": L, "n": n})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "table_growth_regressions_robust.csv", index=False)

    # composition restricted to months with appreciable modelled incidence (reviewer 3, 4d)
    hi = g["mech"] >= g["mech"].median()
    comp = pd.DataFrame({
        "subset": ["all months", "months with modelled cases >= median", "months with modelled cases < median"],
        "n": [len(g), int(hi.sum()), int((~hi).sum())],
        "mean_local_fraction": [1 - g["import_frac"].mean(), 1 - g.loc[hi, "import_frac"].mean(), 1 - g.loc[~hi, "import_frac"].mean()],
        "infection_weighted_local_fraction": [g["inf_local"].sum() / (g["inf_local"] + g["inf_import"]).sum(),
                                              g.loc[hi, "inf_local"].sum() / (g.loc[hi, "inf_local"] + g.loc[hi, "inf_import"]).sum(),
                                              g.loc[~hi, "inf_local"].sum() / (g.loc[~hi, "inf_local"] + g.loc[~hi, "inf_import"]).sum()],
    })
    comp.to_csv(out / "table_exposure_composition.csv", index=False)

    # cross-correlation of growth with lagged pressures (descriptive)
    cc = []
    for col in ["lam_local", "lam_import"]:
        for lag in range(0, 4):
            x = g[col].shift(lag)
            ok = x.notna()
            cc.append({"pressure": col, "lag": lag, "spearman": stats.spearmanr(x[ok], g["log_growth"][ok])[0]})
    pd.DataFrame(cc).to_csv(out / "table_growth_crosscorrelation.csv", index=False)

    # figure: temporal dynamics of growth, local and importation pressure (reviewer 3, 4d)
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axs[0].plot(g["date"], g["observed"], color=COL["Observed"], lw=1.4, label="Observed CMC cases")
    axs[0].plot(g["date"], g["mech"], color=COL["Mechanistic"], lw=1.4, label="Process model (mean)")
    axs[0].set_ylabel("Cases / month"); axs[0].legend(loc="upper left", ncol=2)
    axs[1].bar(g["date"], g["log_growth"], width=25, color=np.where(g["log_growth"] > 0, "#C62828", "#1565C0"))
    axs[1].axhline(0, color="0.4", lw=0.8); axs[1].set_ylabel("Monthly log growth")
    axs[2].plot(g["date"], g["lam_import"], color="#6A1B9A", lw=1.4)
    axs[2].set_ylabel(r"$\lambda_{imp}$ (month$^{-1}$)")
    axs[3].plot(g["date"], g["lam_local"], color="#00897B", lw=1.4)
    axs[3].set_yscale("log")
    axs[3].set_ylabel(r"$\lambda_h$ (month$^{-1}$, log)")
    for ax in axs:
        for dt in [CONFIG["TRAIN_END"], CONFIG["VAL_END"]]:
            ax.axvline(pd.Timestamp(dt), color="0.6", ls="--", lw=0.8)
    month_axis(axs[-1], 6)
    axs[0].set_title("Process-model log growth, importation pressure and local vector pressure")
    save(fig, out / "fig4c_growth_and_pressures_timeseries")

    # figure: absolute and fractional composition
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axs[0].stackplot(g["date"], g["inf_import"], g["inf_local"], colors=["#B39DDB", "#80CBC4"],
                     labels=["Regionally coupled (imported) exposure", "Local mosquito-borne exposure"])
    axs[0].set_yscale("symlog", linthresh=10); axs[0].set_ylabel("Modelled new infections")
    axs[0].legend(loc="upper left")
    axs[1].stackplot(g["date"], g["import_frac"], 1 - g["import_frac"], colors=["#B39DDB", "#80CBC4"])
    axs[1].set_ylim(0, 1); axs[1].set_ylabel("Fraction of new exposure")
    low = g["mech"] < g["mech"].quantile(0.25)
    for dt in g.loc[low, "date"]:
        axs[1].axvspan(dt - pd.Timedelta(days=14), dt + pd.Timedelta(days=14), color="0.85", lw=0, zorder=0)
    axs[1].text(0.01, 0.04, "grey: months in lowest quartile of modelled incidence", transform=axs[1].transAxes, fontsize=8)
    month_axis(axs[-1], 6)
    save(fig, out / "fig4b_exposure_composition")
    return {"table": tab, "composition": comp, "g": g}


# ============================================================================
# interventions (R1: explicit process mappings, mechanistic vaccination)
# ============================================================================
INTERVENTIONS = {
    "Anti-larval control (CMC)": "larv",
    "Adult mosquito control (CMC)": "adult",
    "Personal protection (CMC)": "prot",
    "Isolation / source control (CMC + source regions)": "iso_src",
    "Susceptibility reduction / vaccination (CMC + source regions)": "vax_src",
}


def intervention_arrays(n, t0, family, c, ramp_months=0):
    t = np.arange(n)
    on = (t >= t0).astype(float)
    if ramp_months > 0:
        on = np.clip((t - t0 + 1) / ramp_months, 0, 1) * (t >= t0)
    lev = c * on
    iv = {}
    if family == "larv":
        iv["larv"] = lev
    elif family == "adult":
        iv["adult"] = lev
    elif family == "prot":
        iv["prot"] = lev
    elif family == "iso_src":
        iv["iso"] = lev; iv["src"] = lev
    elif family == "vax_src":
        if ramp_months > 0:
            # vaccinate an equal share of the target each month during the ramp
            pulse = np.zeros(n)
            k = np.arange(t0, min(t0 + ramp_months, n))
            # fraction of remaining susceptibles per month so cumulative coverage reaches c
            per = 1 - (1 - c) ** (1 / ramp_months)
            pulse[k] = per
            iv["vax"] = pulse
        else:
            pulse = np.zeros(n); pulse[t0] = c
            iv["vax"] = pulse
        iv["src"] = lev
    return iv


def run_interventions(dfut, theta, levels=(0.4, 0.8), ramp_months=0, start=None):
    start = pd.Timestamp(start or CONFIG["INTERVENTION_START"])
    t0 = int(np.where(dfut["date"] >= start)[0][0])
    n = len(dfut)
    base = simulate(theta, build_inputs(dfut))["mu"]
    post = np.arange(n) >= t0
    rows, traj = [], {"date": dfut["date"].to_numpy(), "baseline": base}
    for label, fam in INTERVENTIONS.items():
        for c in levels:
            mu = simulate(theta, build_inputs(dfut, intervention_arrays(n, t0, fam, c, ramp_months)))["mu"]
            red = 100 * (1 - mu[post].sum() / base[post].sum())
            rows.append({"intervention": label, "level": c, "ramp_months": ramp_months,
                         "baseline_cases": base[post].sum(), "scenario_cases": mu[post].sum(),
                         "reduction_%": red})
            traj[f"{label} | {int(100 * c)}%"] = mu
    return pd.DataFrame(rows), pd.DataFrame(traj)


# ============================================================================
# figures for the main text
# ============================================================================
def fig_predictions(res, out: Path):
    p, fut = res["pred"], res["future"]
    tr, va, te = partitions(res["d"])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(p["date"], p["observed"], color=COL["Observed"], lw=1.6, label="Observed")
    ax.plot(p["date"], p["mech"], color=COL["Mechanistic"], lw=1.3, ls="--", label="Mechanistic")
    hyb = np.where(tr, p["hyb_val"], np.where(va, p["hyb_val"], p["hyb_test"]))
    pur = np.where(tr, p["pure_val"], np.where(va, p["pure_val"], p["pure_test"]))
    ax.plot(p["date"], hyb, color=COL["Hybrid"], lw=1.5, label="Hybrid")
    ax.plot(p["date"], pur, color=COL["Pure ML"], lw=1.3, label="Pure ML")
    ax.plot(fut["date"], fut["mech"], color=COL["Mechanistic"], lw=1.3, ls="--")
    ax.plot(fut["date"], fut["hyb"], color=COL["Hybrid"], lw=1.5)
    ax.plot(fut["date"], fut["pure"], color=COL["Pure ML"], lw=1.3)
    fo = fut.dropna(subset=["observed"])
    ax.plot(fo["date"], fo["observed"], "o-", color=COL["Prospective"], ms=4, lw=1.3,
            label="Observed, prospective (Nov 2025-Jul 2026)")
    for dt, lab in [(CONFIG["TRAIN_END"], "train | validation"), (CONFIG["VAL_END"], "validation | test"),
                    (CONFIG["FORECAST_ORIGIN"], "forecast origin")]:
        ax.axvline(pd.Timestamp(dt), color="0.5", ls=":", lw=1)
        ax.text(pd.Timestamp(dt), ax.get_ylim()[1] * 0.97, " " + lab, fontsize=7.5, va="top", color="0.35")
    ax.set_ylabel("Monthly dengue cases (CMC)")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8)
    month_axis(ax, 6)
    save(fig, out / "fig2a_predictions_timeseries")

    # held-out scatter
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    y = np.r_[p["observed"][te], fo["observed"]]
    for ax, (nm, c1, c2) in zip(axs, [("Mechanistic", p["mech"][te], fo["mech"]),
                                      ("Hybrid", p["hyb_test"][te], fo["hyb"]),
                                      ("Pure ML", p["pure_test"][te], fo["pure"])]):
        ax.scatter(p["observed"][te], c1, color=COL[nm], s=28, label="Test (Jan 2024-Oct 2025)")
        ax.scatter(fo["observed"], c2, facecolor="white", edgecolor=COL[nm], s=34, label="Prospective")
        mx = max(y.max(), 1200)
        ax.plot([0, mx], [0, mx], color="0.5", ls="--", lw=0.9)
        mm = metrics_dict(y, np.r_[np.asarray(c1, float), np.asarray(c2, float)])
        ax.set_title(f"{nm}\npredictive R² = {mm['R2']:.3f}, RMSE = {mm['RMSE']:.0f}", fontsize=10)
        ax.set_xlabel("Observed cases")
    axs[0].set_ylabel("Predicted cases"); axs[0].legend(loc="upper left")
    save(fig, out / "fig2b_heldout_scatter")


def fig_prospective(res, q, out: Path):
    fut = res["future"].copy()
    fut["h"] = np.arange(1, len(fut) + 1)
    fut = fut.rename(columns={"mech": "Mechanistic", "hyb": "Hybrid", "pure": "Pure ML"})
    d = res["d"]
    hist = d[d["date"] >= "2024-01-01"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, m in zip(axs, ["Mechanistic", "Hybrid", "Pure ML"]):
        lo, hi = add_intervals(fut, q, m, level=0.9)
        lo5, hi5 = add_intervals(fut, q, m, level=0.5)
        ax.fill_between(fut["date"], lo, hi, color=COL[m], alpha=0.15, lw=0, label="90% calibrated interval")
        ax.fill_between(fut["date"], lo5, hi5, color=COL[m], alpha=0.25, lw=0, label="50% calibrated interval")
        ax.plot(fut["date"], fut[m], color=COL[m], lw=1.8, label=f"{m} forecast")
        ax.plot(hist["date"], hist["Dengue"], color=COL["Observed"], lw=1.2, label="Observed (to Oct 2025)")
        fo = fut.dropna(subset=["observed"])
        ax.plot(fo["date"], fo["observed"], "o", color=COL["Prospective"], ms=5, label="Observed, prospective")
        ax.axvline(pd.Timestamp(CONFIG["FORECAST_ORIGIN"]), color="0.5", ls=":")
        mm = metrics_dict(fo["observed"], fo[m])
        ax.set_title(f"{m}: R² = {mm['R2']:.2f}, RMSE = {mm['RMSE']:.0f}", fontsize=10)
        month_axis(ax, 6)
    axs[0].set_ylabel("Monthly dengue cases"); axs[0].legend(loc="upper left", fontsize=7.5)
    save(fig, out / "fig3_prospective_forecasts_with_calibrated_intervals")


def fig_horizons(hm, out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, cov, ttl in [(axs[0], "observed", "Observed covariates after origin (conditional)"),
                         (axs[1], "climatology", "Climatological covariates after origin (ex ante)")]:
        for m in ["Mechanistic", "Hybrid", "Pure ML"]:
            g = hm[(hm["covariates"] == cov) & (hm["model"] == m)]
            ax.plot(g["h"], g["RMSE"], "o-", color=COL[m], label=m)
        ax.set_title(ttl, fontsize=10); ax.set_xlabel("Forecast horizon (months)")
        ax.set_xticks(range(1, 13))
    axs[0].set_ylabel("RMSE (cases), rolling origins in the test period"); axs[0].legend()
    save(fig, out / "fig_R1_forecast_horizons")


def fig_interventions(traj, summ, obs, out: Path):
    t = traj[traj["date"] >= pd.Timestamp(CONFIG["INTERVENTION_START"])]
    fams = list(INTERVENTIONS)
    cols = ["#2E7D32", "#EF6C00", "#1565C0", "#C62828", "#7E57C2"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(t["date"], t["baseline"], color="k", lw=2.2, label="No intervention (mechanistic)")
    for f, c in zip(fams, cols):
        ax.plot(t["date"], t[f"{f} | 40%"], color=c, ls="--", lw=1.4)
        ax.plot(t["date"], t[f"{f} | 80%"], color=c, ls="-", lw=1.6, label=f)
    ax.plot(obs["date"], obs["observed"], "o", color="#212121", mfc="white", label="Observed (Nov 2025-Jul 2026)")
    ax.set_ylabel("Monthly cases"); ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.text(0.99, 0.97, "dashed: 40%   solid: 80%", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    month_axis(ax, 1, "%b\n%Y")
    save(fig, out / "fig5a_intervention_trajectories_prospective")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(fams)); w = 0.36
    for k, (lev, c) in enumerate([(0.4, "#90CAF9"), (0.8, "#1565C0")]):
        v = [summ[(summ["intervention"] == f) & (summ["level"] == lev)]["reduction_%"].iloc[0] for f in fams]
        b = ax.bar(x + (k - 0.5) * w, v, w, color=c, label=f"{int(lev * 100)}% intensity")
        for bi, vi in zip(b, v):
            ax.text(bi.get_x() + bi.get_width() / 2, vi + 0.5, f"{vi:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f.replace(" (", "\n(") for f in fams], fontsize=8)
    ax.set_ylabel("Cumulative reduction, Nov 2025-Oct 2026 (%)"); ax.legend()
    save(fig, out / "fig5b_intervention_reductions")


# ============================================================================
# MAIN
# ============================================================================
def main_analysis(out_dir=None, n_starts=None):
    t_start = time.time()
    out = Path(out_dir or CONFIG["OUT_DIR"]); out.mkdir(parents=True, exist_ok=True)
    print("=" * 72 + "\nREVISED HYBRID DENGUE MODEL (R1)\n" + "=" * 72)
    df = load_prepared()
    tr, va, te = partitions(df)
    print(f"months: train {tr.sum()}, validation {va.sum()}, test {te.sum()}")
    print("gravity shares:", np.round(df.attrs["gravity_shares"], 4),
          "commuters/day:", [round(df.attrs[f'commuters_{i}']) for i in (1, 2, 3)])

    # ---------------- mechanistic fits ----------------
    print("\n[1] multi-start MAP fit, primary (biologically constrained) model")
    fit = fit_mechanistic(df, "biological", n_starts=n_starts)
    theta = fit["theta"]
    print("    theta:", {k: round(v, 5) for k, v in theta.items()})
    print(f"    objective {fit['objective']:.4f} (NB nll {fit['components'][1]:.4f}, prior {fit['components'][2]:.4f}); "
          f"projected gradient {fit['pg_norm']:.2e}")
    fit["starts"].to_csv(out / "table_multistart_primary.csv", index=False)
    if len(fit["trace"]):
        fit["trace"].to_csv(out / "optimization_MAP_trace.csv", index=False)

    print("\n[1b] effective-rate variant (sigma_h, gamma_h estimated, as in the submission)")
    fit_eff = fit_mechanistic(df, "effective", n_starts=n_starts, verbose=False)
    fit_eff["starts"].to_csv(out / "table_multistart_effective.csv", index=False)
    print("    theta:", {k: round(v, 5) for k, v in fit_eff["theta"].items()},
          f"objective {fit_eff['objective']:.4f} (nll {fit_eff['components'][1]:.4f})")

    # Laplace (Hessian) intervals on the optimisation scale
    obj = fit["obj"]
    H = numerical_hessian(obj, fit["z"])
    try:
        cov = np.linalg.inv(H); se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H); se = np.sqrt(np.clip(np.diag(cov), 0, None))
    prow = []
    for j, p in enumerate(obj.free):
        z = fit["z"][j]
        prow.append({"parameter": p, "estimate": theta[p], "status": "estimated",
                     "laplace_lo95": from_z(p, z - 1.96 * se[j]), "laplace_hi95": from_z(p, z + 1.96 * se[j]),
                     "bound_lo": from_z(p, BOUNDS_Z[p][0]), "bound_hi": from_z(p, BOUNDS_Z[p][1])})
    for p, v in obj.fixed.items():
        prow.append({"parameter": p, "estimate": v, "status": "fixed (literature)"})
    ptab = pd.DataFrame(prow)
    ptab.to_csv(out / "table_parameters_primary.csv", index=False)
    np.save(out / "laplace_cov_primary.npy", cov)
    json.dump({"z": list(map(float, fit["z"])), "free": obj.free}, open(out / "laplace_mean_primary.json", "w"))

    d = attach_mech(df, theta)
    sim = simulate(theta, build_inputs(df))
    num = {"min_state": sim["min_state"],
           "max_rel_population_error": float(np.max(np.abs(sim["N_model"] - sim["N_target"]) / sim["N_target"])),
           "import_cap_binding_months": int(np.sum(theta["eta"] * build_inputs(df)["imp_index"] >= CONFIG["IMPORT_RATE_CAP"]))}
    json.dump(num, open(out / "numerical_checks_primary.json", "w"), indent=2)
    print("    numerical checks:", num)

    # ---------------- learners ----------------
    print("\n[2] learner selection and time-series cross-validation")
    sel, cv = learner_selection(d, out)
    print(sel.to_string(index=False))
    best_full = cv[cv["feature_set"] == "full"].sort_values("cv_logRMSE_hybrid").iloc[0]
    best = cv.sort_values("cv_logRMSE_hybrid").iloc[0]
    print("    best CV (hybrid):", best.to_dict())
    print("    submitted setting (full, depth4, mcw8, 500):",
          cv[(cv.feature_set == "full") & (cv.max_depth == 4) & (cv.min_child_weight == 8) & (cv.n_estimators == 500)].iloc[0][["cv_logRMSE_hybrid", "cv_logRMSE_pure"]].to_dict())

    # primary learner configuration = submitted configuration (full features, depth 4, ...)
    print("\n[3] hybrid pipeline (primary configuration as submitted)")
    res = hybrid_pipeline(df, theta)
    res["metrics"].to_csv(out / "table_predictive_performance.csv", index=False)
    print(res["metrics"].round(3).to_string(index=False))
    res["pred"].to_csv(out / "predictions_history.csv", index=False)
    res["future"].to_csv(out / "predictions_prospective.csv", index=False)

    # CV-selected alternative (pre-specified selection rule) for reporting
    res_cv = hybrid_pipeline(df, theta,
                             cols_h=None if best["feature_set"] == "full" else REDUCED_H,
                             cols_p=None if best["feature_set"] == "full" else REDUCED_P,
                             xgb_params=dict(max_depth=int(best.max_depth), min_child_weight=int(best.min_child_weight),
                                             n_estimators=int(best.n_estimators)), do_exante_test=True)
    res_cv["metrics"].assign(configuration=f"CV-selected: {best['feature_set']}, depth {int(best.max_depth)}, "
                                           f"mcw {int(best.min_child_weight)}, {int(best.n_estimators)} trees") \
        .to_csv(out / "table_predictive_performance_cv_selected.csv", index=False)
    res_red = hybrid_pipeline(df, theta, cols_h=REDUCED_H, cols_p=REDUCED_P)
    res_red["metrics"].to_csv(out / "table_predictive_performance_reduced_features.csv", index=False)

    # effective-rate variant through the same pipeline
    res_eff = hybrid_pipeline(df, fit_eff["theta"])
    res_eff["metrics"].to_csv(out / "table_predictive_performance_effective_variant.csv", index=False)

    # feature importance (gain) of the primary learners
    for key, nm in [("hyb", "hybrid"), ("pure", "pure")]:
        b = res["L"][key].get_booster().get_score(importance_type="gain")
        imp = pd.Series(b).sort_values(ascending=False)
        imp.to_csv(out / f"feature_importance_gain_{nm}.csv", header=["gain"])
        grp = imp.groupby([feature_group(c) for c in imp.index]).sum().sort_values(ascending=False)
        grp.to_csv(out / f"feature_importance_by_group_{nm}.csv", header=["gain"])
        fig, ax = plt.subplots(figsize=(7, 6))
        top = imp.head(20)[::-1]
        ax.barh(top.index, top.values, color=COL["Hybrid" if key == "hyb" else "Pure ML"])
        ax.set_xlabel("XGBoost gain"); ax.set_title(f"{'Hybrid residual learner' if key == 'hyb' else 'Pure ML'}: top 20 features")
        save(fig, out / f"figC6_feature_importance_{nm}")

    # ---------------- horizons, intervals ----------------
    print("\n[4] rolling-origin horizons and calibrated intervals")
    i_tr, i_va = int(np.where(tr)[0].max()), int(np.where(va)[0].max())
    test_origins = list(range(i_va, len(df) - 1))
    ro = pd.concat([rolling_origin(df, theta, res["L"], test_origins, 12, "climatology"),
                    rolling_origin(df, theta, res["L"], test_origins, 12, "observed")])
    ro.to_csv(out / "rolling_origin_test_forecasts.csv", index=False)
    hm = horizon_metrics(ro)
    hm.to_csv(out / "table_forecast_horizons.csv", index=False)
    fig_horizons(hm, out)
    cal_origins = list(range(i_tr, i_va))       # validation period, train-only learners
    ro_cal = rolling_origin(df, theta, res["L_tr"], cal_origins, 12, "climatology")
    ro_cal.to_csv(out / "rolling_origin_validation_calibration.csv", index=False)
    q = conformal_quantiles(ro_cal)
    q.to_csv(out / "table_conformal_quantiles.csv", index=False)
    fut = res["future"].rename(columns={"mech": "Mechanistic", "hyb": "Hybrid", "pure": "Pure ML"}).copy()
    fut["h"] = np.arange(1, len(fut) + 1)
    fo = fut.dropna(subset=["observed"]).copy()
    cov_tab = pd.concat([coverage_table(ro[ro["covariates"] == "climatology"], q, "test, rolling origins (ex ante)"),
                         coverage_table(fo, q, "prospective Nov 2025-Jul 2026")])
    # submitted Gaussian band (sd 0.25 on the log scale) for comparison
    z90 = stats.norm.ppf(0.95) * 0.25
    for lab, frame in [("test, rolling origins (ex ante)", ro[ro["covariates"] == "climatology"]), ("prospective Nov 2025-Jul 2026", fo)]:
        b = np.log1p(frame["Hybrid"])
        inside = (np.log1p(frame["observed"]) >= b - z90) & (np.log1p(frame["observed"]) <= b + z90)
        cov_tab = pd.concat([cov_tab, pd.DataFrame([{"evaluation": lab, "model": "Hybrid (submitted N(0,0.25) band)",
                                                      "nominal": 0.9, "h_band": "1-12", "n": len(frame),
                                                      "empirical_coverage": float(inside.mean()), "mean_width": np.nan}])])
    cov_tab.to_csv(out / "table_interval_coverage.csv", index=False)
    for m in ["Mechanistic", "Hybrid", "Pure ML"]:
        for lev in (0.5, 0.9):
            lo, hi = add_intervals(fut, q, m, level=lev)
            res["future"][f"{m}_lo{int(lev * 100)}"] = lo
            res["future"][f"{m}_hi{int(lev * 100)}"] = hi
    res["future"].to_csv(out / "predictions_prospective.csv", index=False)
    fig_predictions(res, out)
    fig_prospective(res, q, out)

    # ---------------- growth ----------------
    print("\n[5] growth / composition diagnostics")
    gr = growth_analysis(res["d"], out)
    print(gr["table"][gr["table"]["model"] == "joint"][["term", "std_coef", "p_classical", "p_newey_west", "p_AR1_FGLS"]].round(4).to_string(index=False))
    print(gr["composition"].round(4).to_string(index=False))

    # ---------------- interventions ----------------
    print("\n[6] interventions")
    summ, traj = run_interventions(res["dfut"], theta)
    summ.to_csv(out / "table_interventions.csv", index=False)
    traj.to_csv(out / "intervention_trajectories.csv", index=False)
    fig_interventions(traj, summ, observed_prospective(), out)
    print(summ[["intervention", "level", "reduction_%"]].round(2).to_string(index=False))
    summ_r, _ = run_interventions(res["dfut"], theta, levels=(0.1, 0.2, 0.4, 0.6, 0.8), ramp_months=6)
    summ_g, _ = run_interventions(res["dfut"], theta, levels=(0.1, 0.2, 0.4, 0.6, 0.8), ramp_months=0)
    pd.concat([summ_g, summ_r]).to_csv(out / "table_interventions_intensity_grid_and_rampup.csv", index=False)
    summ_eff, _ = run_interventions(prepare_path(df, len(df) - 1, fit_eff["theta"], "climatology", 12), fit_eff["theta"])
    summ_eff.to_csv(out / "table_interventions_effective_variant.csv", index=False)

    # ---------------- run metadata ----------------
    meta = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgb.__version__ if HAVE_XGB else None, "matplotlib": matplotlib.__version__,
            "compiled_core": bool(_load_lib()), "config": {k: v for k, v in CONFIG.items() if k not in ("DATA_PATH", "DATA_PATH_ORIGINAL", "OUT_DIR")},
            "runtime_s": round(time.time() - t_start, 1)}
    json.dump(meta, open(out / "run_metadata.json", "w"), indent=2, default=str)
    import pickle
    pickle.dump({"theta": theta, "theta_eff": fit_eff["theta"], "fit_obj": fit["objective"],
                 "fit_eff_obj": fit_eff["objective"]}, open(out / "fitted_parameters.pkl", "wb"))
    print(f"\nDone in {time.time() - t_start:.0f} s.  Outputs: {out}")
    return {"df": df, "fit": fit, "fit_eff": fit_eff, "res": res, "res_eff": res_eff, "q": q,
            "growth": gr, "interventions": summ}




# ============================================================================
# REVIEWER-REQUESTED ANALYSES (A-K)
# ============================================================================
OUT = Path(CONFIG["OUT_DIR"]) / "revision"
BIO = {"sigma_h": BIO_SIGMA_H, "gamma_h": BIO_GAMMA_H,
       "b_mh": CONFIG["B_MH_FIXED"], "b_hm": CONFIG["B_HM_FIXED"]}
SUBMITTED_THETA = dict(b_mh=0.004989, b_hm=0.202211, eta=0.278461, rho=0.802383, sigma_h=3.421921,
                       gamma_h=0.801844, m0=0.156910, k=7.117083, omega_h=0.018468, alpha=4.437569)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_primary():
    p = pickle.load(open(Path(CONFIG["OUT_DIR"]) / "fitted_parameters.pkl", "rb"))
    return p["theta"], p["theta_eff"]


def local_share(d):
    return float(d["inf_local"].sum() / (d["inf_local"] + d["inf_import"]).sum())


# ============================================================================
# A. numerical convergence
# ============================================================================
def lsoda_reference(th, inp):
    mu_h = 1 / (CONFIG["LIFE_EXPECTANCY_YEARS"] * 12)
    n = inp["n"]
    y = np.r_[spinup_init(th, inp), 0.0, 0.0]
    K_ref = model_K(th, inp)
    imp = np.minimum(th["eta"] * inp["imp_index"], CONFIG["IMPORT_RATE_CAP"])
    out = []
    for t in range(n):
        def f(tau, x):
            S, E, I, R, Sm, Em, Im, _, _ = x
            N = inp["Nh"][t] + inp["dNh"][t] * tau
            H = N + inp["H_vis"]
            B = max(mu_h * N + inp["dNh"][t], 0)
            lh = inp["a"][t] * th["b_mh"] * Im / H
            lm = inp["a"][t] * th["b_hm"] * (I + inp["I_vis"][t]) / H
            Mt = Sm + Em + Im
            dens = max(1 - Mt / K_ref[t], 0) * (Mt / 100 if Mt < 100 else 1)
            Lam = min(max(inp["r"][t] * Mt * dens, CONFIG["LAMBDA_MIN"]), CONFIG["LAMBDA_MAX"])
            fv = CONFIG["VT_PROB"] * Im / Mt
            return [B + th["omega_h"] * R - (lh + imp[t] + mu_h) * S,
                    (lh + imp[t]) * S - (th["sigma_h"] + mu_h) * E,
                    th["sigma_h"] * E - (th["gamma_h"] + mu_h) * I,
                    th["gamma_h"] * I - (th["omega_h"] + mu_h) * R,
                    Lam * (1 - fv) - (lm + inp["mu"][t]) * Sm,
                    lm * Sm + Lam * fv - (inp["sigma_m"][t] + inp["mu"][t]) * Em,
                    inp["sigma_m"][t] * Em - inp["mu"][t] * Im, lh * S, imp[t] * S]
        y[7:] = 0
        s = solve_ivp(f, (0, 1), y, method="LSODA", rtol=1e-10, atol=1e-8)
        y = s.y[:, -1].copy()
        out.append(y[7] + y[8])
    return th["psi"] * np.array(out)


def original_ecology(T, Rain, Pr_pct, Cn_pct, Sm):
    """mosquito_ecology() of the submitted script (verbatim logic)."""
    Pr, Cn = np.clip(Pr_pct / 100, 0, 1), np.clip(Cn_pct / 100, 0, 1)
    a = 30 * np.clip(0.22 * np.exp(0.05 * (T - 28)), 0.05, 0.75)
    mu = 30 * np.clip(0.09 * np.exp(-0.03 * (T - 28)), 0.03, 0.22)
    sm = 30 / np.clip(12 * np.exp(-0.04 * (T - 28)), 7, 20)
    env = (Pr + Cn + Pr * Cn) * np.clip(np.exp(-0.5 * ((T - 28) / 5) ** 2), 0.3, 1) * np.clip(Rain / 300, 0, 1.5)
    K = 50000 * (1 + 2 * env)
    if Sm > 0:
        dens = max(1 - Sm / K, 0) * (Sm / 100 if Sm < 100 else 1)
        lam = 100 * env * Sm * dens
    else:
        lam = (6000 + 150 * Rain) * np.exp(0.7 * (Pr - 0.5) + 1.4 * (Cn - 0.5))
    return a, mu, sm, float(np.clip(lam, 100, 5e5))


def original_model(df, th, nsub):
    """Submitted model equations (monthly forcing) with nsub explicit-Euler sub-steps,
    truncation at zero and population rescaling, exactly as in the submission for nsub=1."""
    w = gravity_shares(df)
    comm = 1.5e6 * w
    imp_idx = sum(np.exp(-d / 200) * (df[f"Dengue_Area_{i}"] / df[f"Pop_Area_{i}"]).to_numpy()
                  for i, d in zip((1, 2, 3), (10, 20, 50)))
    N0 = df["Pop_CMC"].iloc[0]
    S, E, I, R = 0.99 * N0, 0.005 * N0, 0.005 * N0, 0.0
    M0 = th["m0"] * N0
    Sm, Em, Im = 0.9 * M0, 0.05 * M0, 0.05 * M0
    h = 1 / nsub
    out, floc, trunc = [], [], 0
    for t in range(len(df)):
        Nh = df["Pop_CMC"].iloc[t]
        tl = max(t - 1, 0)
        Iv = sum(df[f"Dengue_Area_{i}"].iloc[tl] / df[f"Pop_Area_{i}"].iloc[tl] * comm[i - 1] for i in (1, 2, 3)) * 4 / 12
        ne_tot = nl_tot = 0.0
        for _ in range(nsub):
            a, mum, sm, Lam = original_ecology(df["Tem"].iloc[t], df["RainFall"].iloc[t], df["PrIndex"].iloc[t],
                                               df["CnIndex"].iloc[t], Sm)
            ll = a * th["b_mh"] * Im / (Nh + 1.5e6)
            lm = a * th["b_hm"] * (I + Iv) / (Nh + 1.5e6)
            ir = min(max(th["eta"] * imp_idx[t], 0), 0.5)
            ne = (ll + ir) * S * h; nl_tot += ll * S * h; ne_tot += ne
            new = [S - ne + th["omega_h"] * R * h, E + ne - th["sigma_h"] * E * h,
                   I + th["sigma_h"] * E * h - th["gamma_h"] * I * h, R + th["gamma_h"] * I * h - th["omega_h"] * R * h]
            trunc += sum(x < 0 for x in new)
            S, E, I, R = [max(x, 0) for x in new]
            tot = S + E + I + R
            S, E, I, R = [x * Nh / tot for x in (S, E, I, R)]
            newm = [Sm + (0.99 * Lam - lm * Sm - mum * Sm) * h, Em + (lm * Sm + 0.01 * Lam - sm * Em - mum * Em) * h,
                    Im + (sm * Em - mum * Im) * h]
            trunc += sum(x < 0 for x in newm)
            Sm, Em, Im = [max(x, 0) for x in newm]
        out.append(max(th["rho"] * ne_tot * th["alpha"], 1e-6)); floc.append(nl_tot / max(ne_tot, 1e-12))
    return np.array(out), np.array(floc), trunc


def A_convergence(df, theta):
    log("A. numerical convergence")
    inp = build_inputs(df)
    ref = lsoda_reference(theta, inp)
    rows = []
    for ns in [1, 2, 5, 10, 15, 30, 60, 120, 240, 480]:
        s = simulate(theta, inp, n_sub=ns)
        e = np.abs(s["mu"] - ref) / ref
        rows.append({"n_sub_per_month": ns, "step_days": 30 / ns, "max_rel_error": e.max(),
                     "mean_rel_error": e.mean(), "max_rel_error_after_2015": e[12:].max(),
                     "min_state": s["min_state"]})
    conv = pd.DataFrame(rows)
    conv.to_csv(OUT / "A_convergence_revised_model.csv", index=False)

    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    y = df["Dengue"].to_numpy()
    rows2, trajs = [], {}
    for ns in [1, 2, 4, 8, 30, 120]:
        mu, fl, trunc = original_model(df, SUBMITTED_THETA, ns)
        k = SUBMITTED_THETA["k"]
        nll = -nbinom.logpmf(y[tr], k, k / (k + mu[tr])).sum()
        trajs[ns] = mu
        rows2.append({"n_sub_per_month": ns, "train_NB_nll": nll, "mean_local_fraction": fl.mean(),
                      "max_local_fraction": fl.max(), "truncation_events": trunc})
    orig = pd.DataFrame(rows2)
    ref_o = trajs[120]
    orig["mean_abs_rel_dev_vs_120"] = [np.mean(np.abs(trajs[n] - ref_o) / ref_o) for n in orig["n_sub_per_month"]]
    orig["max_abs_rel_dev_vs_120"] = [np.max(np.abs(trajs[n] - ref_o) / ref_o) for n in orig["n_sub_per_month"]]
    orig.to_csv(OUT / "A_convergence_submitted_model.csv", index=False)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].loglog(conv["step_days"], conv["max_rel_error"], "o-", label="max over months")
    axs[0].loglog(conv["step_days"], conv["mean_rel_error"], "s-", label="mean over months")
    axs[0].axvline(30 / CONFIG["N_SUB"], color="0.5", ls=":", label=f"chosen step ({30 / CONFIG['N_SUB']:.2f} d)")
    axs[0].set_xlabel("Integration step (days)"); axs[0].set_ylabel("Relative error vs LSODA")
    axs[0].set_title("Revised model: convergence"); axs[0].legend()
    sim1 = simulate(theta, inp, n_sub=1)["mu"]
    axs[1].plot(df["date"], ref, color="k", lw=2, label="LSODA (rtol 1e-10)")
    axs[1].plot(df["date"], simulate(theta, inp)["mu"], color="#1565C0", ls="--", lw=1.4, label=f"revised scheme, {CONFIG['N_SUB']} steps/month")
    axs[1].plot(df["date"], sim1, color="#EF6C00", lw=1, label="revised scheme, 1 step/month")
    axs[1].set_ylabel("Expected monthly cases"); axs[1].legend(fontsize=7.5); axs[1].set_title("Revised model trajectories")
    month_axis(axs[1], 12, "%Y")
    axs[2].plot(df["date"], trajs[1], color="#C62828", lw=1.2, label="submitted model, monthly Euler (as published)")
    axs[2].plot(df["date"], trajs[120], color="k", lw=1.2, ls="--", label="same equations, 120 sub-steps/month")
    axs[2].set_title("Submitted model: step-size dependence"); axs[2].legend(fontsize=7.5)
    month_axis(axs[2], 12, "%Y")
    save(fig, OUT / "figA_numerical_convergence")
    return conv, orig


# ============================================================================
# B. positivity / boundedness
# ============================================================================
def B_positivity(df, theta, cov, zhat, free):
    log("B. positivity and boundedness")
    rng = np.random.default_rng(11)
    dfut = prepare_path(df, len(df) - 1, theta, "climatology", 12)
    n = len(dfut); t0 = int(np.where(dfut["date"] >= CONFIG["INTERVENTION_START"])[0][0])
    mins, perr = [], []
    for j in range(200):
        z = rng.multivariate_normal(zhat, cov)
        th = dict(BIO); th.update({p: from_z(p, zi) for p, zi in zip(free, z)})
        for fam in list(INTERVENTIONS.values()) + [None]:
            iv = intervention_arrays(n, t0, fam, 0.8) if fam else None
            s = simulate(th, build_inputs(dfut, iv))
            mins.append(s["min_state"]); perr.append(np.max(np.abs(s["N_model"] - s["N_target"]) / s["N_target"]))
    res = {"n_simulations": len(mins), "min_compartment_value": float(np.min(mins)),
           "any_negative": bool(np.min(mins) < 0), "max_rel_population_error": float(np.max(perr)),
           "note": "Laplace draws of the primary parameters x 6 scenarios (no intervention + 5 at 80%)"}
    json.dump(res, open(OUT / "B_positivity_boundedness.json", "w"), indent=2)
    return res


# ============================================================================
# C. multi-start diagnostics
# ============================================================================
def C_multistart():
    log("C. multi-start diagnostics")
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, nm in zip(axs, ["primary", "effective"]):
        t = pd.read_csv(Path(CONFIG["OUT_DIR"]) / f"table_multistart_{nm}.csv")
        best = t["objective"].min()
        d = t["objective"] - best
        rows.append({"model": nm, "n_starts": len(t), "best_objective": best,
                     "n_within_0.01": int((d < 0.01).sum()), "n_within_1": int((d < 1).sum()),
                     "n_success_flag": int(t["success"].sum()), "worst_objective": t["objective"].max(),
                     **{f"range_{p}": f"{t.loc[d < 0.01, p].min():.4g}-{t.loc[d < 0.01, p].max():.4g}"
                        for p in PARAM_NAMES}})
        ax.plot(np.arange(1, len(t) + 1), d.sort_values().to_numpy() + 1e-6, "o-", ms=4)
        ax.set_yscale("log"); ax.set_xlabel("Start (sorted)"); ax.set_ylabel("Objective minus best (+1e-6)")
        ax.set_title(f"{nm} model: {len(t)} starts")
    save(fig, OUT / "figC_multistart")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "C_multistart_summary.csv", index=False)
    return tab


# ============================================================================
# D. profile likelihood
# ============================================================================
def profile(df, base_fixed, theta_hat, pname, grid, use_prior=True, extra=None):
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    train = df[tr].copy(); train.attrs = dict(df.attrs)
    rows = []
    prev = None
    for v in grid:
        fixed = dict(base_fixed); fixed[pname] = v
        obj = Objective(train, fixed=fixed, use_prior=use_prior)
        cands = [obj.z_from_theta(theta_hat)]
        if prev is not None:
            cands.append(prev)
        best = None
        for z0 in cands:
            r = run_lbfgsb(obj, z0, maxiter=2000)
            if best is None or r.fun < best.fun:
                best = r
        prev = best.x
        th = obj.theta(best.x)
        J = best.fun + (prior_penalty(th, [pname]) if use_prior else 0.0)
        d = attach_mech(df, th)
        rows.append({"parameter": pname, "value": v, "objective": J, "use_prior": use_prior,
                     "local_share": local_share(d), **{f"fit_{p}": th[p] for p in PARAM_NAMES}})
    return pd.DataFrame(rows)


def profile_ci(prof, J_min, thr=1.92):
    p = prof.sort_values("value")
    dJ = p["objective"].to_numpy() - J_min
    v = p["value"].to_numpy()
    i0 = int(np.argmin(dJ))
    lo = hi = None
    for i in range(i0, 0, -1):
        if dJ[i - 1] > thr:
            lo = np.exp(np.interp(thr, [dJ[i], dJ[i - 1]], [np.log(v[i]), np.log(v[i - 1])])); break
    for i in range(i0, len(v) - 1):
        if dJ[i + 1] > thr:
            hi = np.exp(np.interp(thr, [dJ[i], dJ[i + 1]], [np.log(v[i]), np.log(v[i + 1])])); break
    return lo, hi


def D_profiles(df, theta, theta_eff):
    log("D. profile likelihoods")
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    train = df[tr].copy(); train.attrs = dict(df.attrs)
    # reference optima (MAP and likelihood-only)
    J_map = Objective(train, fixed=BIO)(Objective(train, fixed=BIO).z_from_theta(theta))
    fit_ml = multistart_fit(train, fixed=BIO, n_starts=8, verbose=False,
                              z_extra=[Objective(train, fixed=BIO).z_from_theta(theta)])
    obj_ml = Objective(train, fixed=BIO, use_prior=False)
    r = run_lbfgsb(obj_ml, obj_ml.z_from_theta(theta)); J_ml = r.fun; th_ml = obj_ml.theta(r.x)
    for z0 in fit_ml["starts"][[f"z_{p}" for p in obj_ml.free]].to_numpy():
        rr = run_lbfgsb(obj_ml, z0)
        if rr.fun < J_ml:
            J_ml, th_ml = rr.fun, obj_ml.theta(rr.x)
    free = [p for p in PARAM_NAMES if p not in BIO]
    allp = []
    summary = []
    for p in free:
        lo_b, hi_b = BOUNDS_Z[p]
        z = to_z(p, theta[p])
        zg = np.unique(np.clip(np.r_[np.linspace(z - 3.0, z + 3.0, 13)], lo_b + 1e-3, hi_b - 1e-3))
        grid = [from_z(p, zz) for zz in zg]
        pm = profile(df, BIO, theta, p, grid, True); pm["J_ref"] = J_map
        pl = profile(df, BIO, th_ml, p, grid, False); pl["J_ref"] = J_ml
        allp += [pm, pl]
        for lab, pr, Jr in [("MAP (with priors)", pm, J_map), ("likelihood only", pl, J_ml)]:
            lo, hi = profile_ci(pr, min(Jr, pr["objective"].min()))
            summary.append({"parameter": p, "objective": lab, "estimate": theta[p] if "MAP" in lab else th_ml[p],
                            "profile_lo95": lo, "profile_hi95": hi,
                            "classification": "identifiable" if (lo is not None and hi is not None) else
                            ("practically non-identifiable (one-sided)" if (lo is not None or hi is not None) else
                             "practically non-identifiable (flat)"),
                            "max_dJ_on_grid": float(pr["objective"].max() - Jr),
                            "local_share_range_within_CI": f"{pr.loc[pr['objective'] - Jr <= 1.92, 'local_share'].min():.4f}-"
                                                           f"{pr.loc[pr['objective'] - Jr <= 1.92, 'local_share'].max():.4f}"})
        log(f"   profile {p} done")
    # infectious period and incubation in the effective-rate model (R2, R4.14)
    for p in ["gamma_h", "sigma_h"]:
        fixed = {}
        grid = list(np.geomspace(0.3, 12.0, 15)) if p == "gamma_h" else list(np.geomspace(0.6, 20.0, 12))
        pe = profile(df, fixed, theta_eff, p, grid, True)
        J_eff = Objective(train)(Objective(train).z_from_theta(theta_eff))
        pe["J_ref"] = J_eff; pe["model"] = "effective"
        allp.append(pe)
        pe2 = profile(df, fixed, theta_eff, p, grid, False)
        o2 = Objective(train, use_prior=False); r2 = run_lbfgsb(o2, o2.z_from_theta(theta_eff))
        pe2["J_ref"] = min(r2.fun, pe2["objective"].min()); pe2["model"] = "effective"
        allp.append(pe2)
        lo, hi = profile_ci(pe2, pe2["J_ref"].iloc[0])
        summary.append({"parameter": p + " (effective model)", "objective": "likelihood only",
                        "estimate": np.nan, "profile_lo95": lo, "profile_hi95": hi,
                        "classification": "identifiable" if (lo and hi) else "practically non-identifiable",
                        "max_dJ_on_grid": float(pe2["objective"].max() - pe2["J_ref"].iloc[0]),
                        "local_share_range_within_CI": ""})
        log(f"   profile {p} (effective model) done")
    P = pd.concat(allp, ignore_index=True)
    P.to_csv(OUT / "D_profiles_all.csv", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "D_profile_summary.csv", index=False)

    # figure
    names = free + ["gamma_h", "sigma_h"]
    fig, axs = plt.subplots(3, 3, figsize=(13, 10.5))
    for ax, p in zip(axs.flat, names):
        sub = P[P["parameter"] == p]
        eff = sub.get("model", pd.Series(index=sub.index, dtype=object)).fillna("primary") if "model" in sub else pd.Series("primary", index=sub.index)
        for up, ls, lab in [(True, "-", "with priors (MAP)"), (False, "--", "likelihood only")]:
            s = sub[(sub["use_prior"] == up)].sort_values("value")
            if len(s):
                ax.plot(s["value"], s["objective"] - s["J_ref"].iloc[0], ls, marker="o", ms=3, label=lab)
        ax.axhline(1.92, color="#C62828", lw=0.9, ls=":")
        ax.set_xscale("log"); ax.set_ylim(-0.5, 12)
        ttl = PARAM_LABELS.get(p, p) + (" [effective model]" if p in ("gamma_h", "sigma_h") else "")
        ax.set_title(ttl, fontsize=9.5); ax.set_ylabel(r"$\Delta$ objective")
        if p == "gamma_h":
            ax.axvline(BIO_GAMMA_H, color="0.4", ls="--", lw=0.8); ax.text(BIO_GAMMA_H, 10, " 5-day\n viraemia", fontsize=7)
            ax.axvline(30 / 37.4, color="0.6", ls=":", lw=0.8); ax.text(30 / 37.4, 10, " submitted\n 37.4 d", fontsize=7)
    axs.flat[0].legend(fontsize=7.5)
    save(fig, OUT / "figD_profile_likelihoods")
    return S, P


# ============================================================================
# E. local-transmission strength
# ============================================================================
def E_local_strength(df, theta, prof_summary):
    log("E. sensitivity to local-transmission strength")
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    train = df[tr].copy(); train.attrs = dict(df.attrs)
    variants = [("primary (MAP)", None, theta)]
    row = prof_summary[(prof_summary.parameter == "b_mh") & (prof_summary.objective == "MAP (with priors)")]
    if len(row) and pd.notna(row["profile_hi95"].iloc[0]):
        bmh_hi = float(row["profile_hi95"].iloc[0])
        f = multistart_fit(train, fixed={**BIO, "b_mh": bmh_hi}, n_starts=4, verbose=False)
        variants.append((f"b_mh at upper 95% profile bound ({bmh_hi:.3g})", None, f["theta"]))
    # literature-centred transmission priors with an estimated mosquito density scale
    saved = (json.dumps(CONFIG["PRIOR_LOGITN"]), json.dumps(CONFIG["PRIOR_LOGN"]), CONFIG.get("K_MODE", "fixed"), CONFIG["LAMBDA_MAX"])
    CONFIG["PRIOR_LOGITN"].update({"b_mh": {"mu": 0.3, "sd": 1.0}, "b_hm": {"mu": 0.3, "sd": 1.0}})
    CONFIG["PRIOR_LOGN"].update({"m0": {"mu": 2.0, "sd": 1.5}})
    CONFIG["K_MODE"] = "m0"; CONFIG["LAMBDA_MAX"] = 1e12
    f = multistart_fit(train, fixed=BIO, n_starts=16, verbose=False)
    lit_theta = f["theta"]
    rows = []
    for lab, _, th in variants:
        rows.append(_variant_row(df, lab, th))
    rows.append(_variant_row(df, "literature priors b~0.3, K = m0*N (m0 estimated)", lit_theta, k_mode="m0", lam_max=1e12))
    CONFIG["PRIOR_LOGITN"] = json.loads(saved[0]); CONFIG["PRIOR_LOGN"] = json.loads(saved[1])
    CONFIG["K_MODE"] = saved[2]; CONFIG["LAMBDA_MAX"] = saved[3]
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "E_local_transmission_sensitivity.csv", index=False)
    return tab


def _variant_row(df, label, th, k_mode=None, lam_max=None, extra=None):
    # R1-ident: default to the current model settings (previously hard-coded "fixed"/5e5)
    k_mode = CONFIG.get("K_MODE", "fixed") if k_mode is None else k_mode
    lam_max = CONFIG["LAMBDA_MAX"] if lam_max is None else lam_max
    old = (CONFIG.get("K_MODE", "fixed"), CONFIG["LAMBDA_MAX"])
    CONFIG["K_MODE"], CONFIG["LAMBDA_MAX"] = k_mode, lam_max
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
    train = df[tr].copy(); train.attrs = dict(df.attrs)
    J, nll, pen = Objective(train, fixed={p: th[p] for p in PARAM_NAMES}).components(th)
    res = hybrid_pipeline(df, th, do_exante_test=False)
    d = res["d"]
    mt = res["metrics"].set_index(["period", "model"])["R2"]
    summ, _ = run_interventions(res["dfut"], th)
    red = {f"red_{INTERVENTIONS[r.intervention]}_{int(r.level * 100)}": r["reduction_%"] for _, r in summ.iterrows()}
    CONFIG["K_MODE"], CONFIG["LAMBDA_MAX"] = old
    out = {"variant": label, "train_nll": nll, **{p: th[p] for p in PARAM_NAMES},
           "local_share": local_share(d), "max_monthly_local_fraction": float(np.nanmax(d["vector_pressure_frac"])),
           "R2_test_mech": mt[("Test (origin Dec 2023, observed covariates)", "Mechanistic")],
           "R2_test_hybrid": mt[("Test (origin Dec 2023, observed covariates)", "Hybrid")],
           "R2_test_pure": mt[("Test (origin Dec 2023, observed covariates)", "Pure ML")],
           "R2_prosp_mech": mt[("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", "Mechanistic")],
           "R2_prosp_hybrid": mt[("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", "Hybrid")],
           "R2_combined_hybrid": mt[("Test + prospective (n = 31)", "Hybrid")],
           "R2_combined_pure": mt[("Test + prospective (n = 31)", "Pure ML")],
           "R2_combined_mech": mt[("Test + prospective (n = 31)", "Mechanistic")], **red}
    if extra:
        out.update(extra)
    return out


# ============================================================================
# F. mobility sensitivity
# ============================================================================
def F_mobility(theta):
    log("F. mobility sensitivity")
    base = dict(beta=1.5, dists={1: 10.0, 2: 25.0, 3: 70.0}, pool=1.5e6, tau=7.0, hours=4.0)
    configs = [("baseline", {}),
               ("gravity exponent 1.0", {"beta": 1.0}), ("gravity exponent 2.0", {"beta": 2.0}),
               ("distances 5/20/50 km", {"dists": {1: 5.0, 2: 20.0, 3: 50.0}}),
               ("distances 15/40/150 km", {"dists": {1: 15.0, 2: 40.0, 3: 150.0}}),
               ("commuter pool 0.75 M/day", {"pool": 0.75e6}), ("commuter pool 3.0 M/day", {"pool": 3.0e6}),
               ("visitor infectious window 4 d", {"tau": 4.0}), ("visitor infectious window 10 d", {"tau": 10.0}),
               ("visitor presence 2 h of 12", {"hours": 2.0}), ("visitor presence 8 h of 12", {"hours": 8.0})]
    rows = []
    for lab, ch in configs:
        c = dict(base); c.update(ch)
        old = (CONFIG["TAU_INF_DAYS"], CONFIG["VIS_HOURS_IN_CMC"], CONFIG["COMMUTER_POOL"])
        CONFIG["TAU_INF_DAYS"], CONFIG["VIS_HOURS_IN_CMC"], CONFIG["COMMUTER_POOL"] = c["tau"], c["hours"], c["pool"]
        df = load_prepared(beta=c["beta"], dists=c["dists"], pool=c["pool"])
        tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
        train = df[tr].copy(); train.attrs = dict(df.attrs)
        o = Objective(train, fixed=BIO)
        fit = multistart_fit(train, fixed=BIO, n_starts=6, verbose=False, z_extra=[o.z_from_theta(theta)])
        r = _variant_row(df, lab, fit["theta"], extra={"gravity_shares": np.round(df.attrs["gravity_shares"], 3).tolist(),
                                                       "MAP_objective": fit["objective"]})
        rows.append(r)
        CONFIG["TAU_INF_DAYS"], CONFIG["VIS_HOURS_IN_CMC"], CONFIG["COMMUTER_POOL"] = old
        log(f"   {lab}: eta={fit['theta']['eta']:.3f}, J={fit['objective']:.2f}, hybrid test R2={r['R2_test_hybrid']:.3f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "F_mobility_sensitivity.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    y = np.arange(len(tab))
    axs[0].barh(y, tab["MAP_objective"] - tab["MAP_objective"].iloc[0], color="0.5")
    axs[0].set_xlabel("MAP objective minus baseline"); axs[0].set_yticks(y); axs[0].set_yticklabels(tab["variant"])
    for m, c in [("mech", "Mechanistic"), ("hybrid", "Hybrid"), ("pure", "Pure ML")]:
        axs[1].plot(tab[f"R2_combined_{m}"], y, "o", color=COL[c], label=c)
    axs[1].set_xlabel("Predictive R² (test + prospective, n = 31)"); axs[1].legend(fontsize=8)
    axs[2].plot(tab["red_iso_src_80"], y, "s", color="#C62828", label="isolation/source control 80%")
    axs[2].plot(tab["red_vax_src_80"], y, "D", color="#7E57C2", label="vaccination 80%")
    axs[2].plot(tab["red_adult_80"], y, "^", color="#EF6C00", label="adult control 80%")
    axs[2].set_xlabel("Cumulative reduction (%)"); axs[2].legend(fontsize=8)
    axs[0].invert_yaxis()
    save(fig, OUT / "figF_mobility_sensitivity")
    return tab


# ============================================================================
# G. entomological reconstruction uncertainty
# ============================================================================
def G_entomology(theta, n_prop=30):
    log("G. entomological reconstruction and uncertainty propagation")
    rec = entomology_run(OUT / "entomology")
    base = load_prepared()
    idx, PI, CI = rec["idx"], rec["PI"], rec["CI"]
    rng = np.random.default_rng(99)
    draws = rng.choice(PI.shape[0], n_prop, replace=False)
    variants = [("supplied imputed series (primary)", None, None)]
    variants += [(f"reconstruction draw {j}", PI[j], CI[j]) for j in draws]
    obs = base["date"] >= "2022-07-01"
    clim = base[obs].groupby("Month")[["PrIndex", "CnIndex"]].mean()
    variants += [("reconstruction mean (this script)", PI.mean(0), CI.mean(0)),
                 ("observed-period monthly climatology", clim.loc[base.loc[idx, "Month"], "PrIndex"].to_numpy(),
                  clim.loc[base.loc[idx, "Month"], "CnIndex"].to_numpy()),
                 ("constant indices (no entomological signal)", None, None)]
    rows = []
    for lab, pi, ci in variants:
        df = base.copy(); df.attrs = dict(base.attrs)
        if pi is not None:
            df.loc[idx, "PrIndex"] = pi; df.loc[idx, "CnIndex"] = ci
        if lab.startswith("constant"):
            df["PrIndex"] = float(base.loc[obs, "PrIndex"].mean()); df["CnIndex"] = float(base.loc[obs, "CnIndex"].mean())
        tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy()
        train = df[tr].copy(); train.attrs = dict(df.attrs)
        o = Objective(train, fixed=BIO)
        fit = multistart_fit(train, fixed=BIO, n_starts=3, verbose=False, z_extra=[o.z_from_theta(theta)])
        rows.append(_variant_row(df, lab, fit["theta"], extra={"MAP_objective": fit["objective"]}))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "G_entomology_propagation.csv", index=False)
    dr = tab[tab["variant"].str.startswith("reconstruction draw")]
    summ = dr.describe(percentiles=[0.025, 0.5, 0.975]).T
    summ.to_csv(OUT / "G_entomology_propagation_summary.csv")

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, cols, ttl in [(axs[0], ["R2_test_mech", "R2_test_hybrid", "R2_test_pure"], "Test period"),
                          (axs[1], ["R2_combined_mech", "R2_combined_hybrid", "R2_combined_pure"], "Test + prospective")]:
        ax.boxplot([dr[c] for c in cols], tick_labels=["Mechanistic", "Hybrid", "Pure ML"])
        for k, c in enumerate(cols, 1):
            ax.plot(k, tab[c].iloc[0], "r*", ms=11)
        ax.set_title(f"{ttl}: {len(dr)} reconstruction draws (red = primary)", fontsize=9.5); ax.set_ylabel("Predictive R²")
    axs[2].boxplot([dr["eta"], dr["psi"]], tick_labels=["eta", "psi"])
    axs[2].plot([1, 2], [tab["eta"].iloc[0], tab["psi"].iloc[0]], "r*", ms=11)
    axs[2].set_title("Parameter estimates across draws", fontsize=9.5)
    save(fig, OUT / "figG_entomology_uncertainty_propagation")
    return tab, rec


# ============================================================================
# H. ablation
# ============================================================================
def H_ablation(theta):
    log("H. ablation of hybrid feature groups")
    df = load_prepared()
    d = attach_mech(df, theta)
    full_h = list(make_features(d, None, CONFIG["LAG_MAX"], "hybrid").columns)
    full_p = list(make_features(d, None, CONFIG["LAG_MAX"], "pure").columns)
    groups = ["mechanistic", "climate", "entomology", "mobility", "lagged_residuals", "lagged_cases", "season"]
    tr, va, _ = partitions(d)
    dcv = d[tr | va].reset_index(drop=True)
    rows = []
    cases = [("full hybrid (primary)", full_h)] + [(f"without {g.replace('_', ' ')}", [c for c in full_h if feature_group(c) != g]) for g in groups]
    cases += [("mechanistic outputs + lagged residuals only", [c for c in full_h if feature_group(c) in ("mechanistic", "lagged_residuals")])]
    for lab, cols in cases:
        res = hybrid_pipeline(df, theta, cols_h=cols, do_exante_test=True)
        mt = res["metrics"].set_index(["period", "model"])
        cvh, _, _, _ = ts_cv_score(dcv, cols, full_p, None)
        rows.append({"variant": lab, "n_features": len(cols), "cv_logRMSE": cvh,
                     **{f"{k}_{per}": mt.loc[(per_full, "Hybrid"), k] for per, per_full in
                        [("test", "Test (origin Dec 2023, observed covariates)"),
                         ("test_exante", "Test (origin Dec 2023, climatological covariates)"),
                         ("prosp", "Prospective (origin Oct 2025, Nov 2025-Jul 2026)"),
                         ("combined", "Test + prospective (n = 31)")] for k in ("R2", "RMSE")}})
        log(f"   {lab}: test R2={rows[-1]['R2_test']:.3f}, prosp R2={rows[-1]['R2_prosp']:.3f}")
    # pure ML without regional incidence/mobility (dependence of the comparator on regional data)
    cols_p = [c for c in full_p if feature_group(c) != "mobility"]
    res = hybrid_pipeline(df, theta, cols_p=cols_p, do_exante_test=True)
    mt = res["metrics"].set_index(["period", "model"])
    rows.append({"variant": "PURE ML without mobility / regional incidence", "n_features": len(cols_p),
                 "cv_logRMSE": ts_cv_score(dcv, full_h, cols_p, None)[1],
                 **{f"{k}_{per}": mt.loc[(per_full, "Pure ML"), k] for per, per_full in
                    [("test", "Test (origin Dec 2023, observed covariates)"),
                     ("test_exante", "Test (origin Dec 2023, climatological covariates)"),
                     ("prosp", "Prospective (origin Oct 2025, Nov 2025-Jul 2026)"),
                     ("combined", "Test + prospective (n = 31)")] for k in ("R2", "RMSE")}})
    rows.append({"variant": "PURE ML (all features)", "n_features": len(full_p),
                 "cv_logRMSE": ts_cv_score(dcv, full_h, full_p, None)[1],
                 **{f"{k}_{per}": res_full_pure(df, theta, per_full, k) for per, per_full in
                    [("test", "Test (origin Dec 2023, observed covariates)"),
                     ("test_exante", "Test (origin Dec 2023, climatological covariates)"),
                     ("prosp", "Prospective (origin Oct 2025, Nov 2025-Jul 2026)"),
                     ("combined", "Test + prospective (n = 31)")] for k in ("R2", "RMSE")}})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "H_ablation.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(tab))
    for k, (c, mk, lab) in enumerate([("R2_test", "o", "test, observed covariates"), ("R2_test_exante", "s", "test, climatological covariates"),
                                      ("R2_prosp", "^", "prospective"), ("R2_combined", "D", "test + prospective")]):
        ax.plot(tab[c], y + (k - 1.5) * 0.15, mk, label=lab)
    ax.set_yticks(y); ax.set_yticklabels(tab["variant"], fontsize=8.5); ax.invert_yaxis()
    ax.axvline(0, color="0.6", lw=0.8); ax.set_xlabel("Predictive R²"); ax.legend(fontsize=8, loc="lower left")
    save(fig, OUT / "figH_ablation")
    return tab


_PURE_CACHE = {}


def res_full_pure(df, theta, per, k):
    if "res" not in _PURE_CACHE:
        _PURE_CACHE["res"] = hybrid_pipeline(df, theta, do_exante_test=True)["metrics"].set_index(["period", "model"])
    return _PURE_CACHE["res"].loc[(per, "Pure ML"), k]


# ============================================================================
# I. intervention robustness
# ============================================================================
def I_interventions(df, theta, cov, zhat, free, E_tab, F_tab, n_draws=300):
    log("I. intervention robustness")
    dfut = prepare_path(df, len(df) - 1, theta, "climatology", 12)
    rng = np.random.default_rng(5)
    rows = []
    for j in range(n_draws):
        z = rng.multivariate_normal(zhat, cov)
        th = dict(BIO); th.update({p: from_z(p, zi) for p, zi in zip(free, z)})
        s, _ = run_interventions(dfut, th)
        s["draw"] = j
        rows.append(s)
    L = pd.concat(rows)
    L["rank"] = L.groupby(["draw", "level"])["reduction_%"].rank(ascending=False)
    summ = L.groupby(["intervention", "level"])["reduction_%"].describe(percentiles=[0.025, 0.5, 0.975])
    rank = L.groupby(["intervention", "level"])["rank"].agg(lambda r: (r == 1).mean()).rename("P(rank 1)")
    rank2 = L.groupby(["intervention", "level"])["rank"].agg(lambda r: (r <= 2).mean()).rename("P(rank <= 2)")
    out = summ.join(rank).join(rank2)
    out.to_csv(OUT / "I_intervention_parameter_uncertainty.csv")
    # rank stability across structural variants (E, F)
    keys = [c for c in E_tab.columns if c.startswith("red_")]
    V = pd.concat([E_tab.assign(source="local-transmission variants"), F_tab.assign(source="mobility variants")])
    V[["source", "variant"] + keys].to_csv(OUT / "I_intervention_structural_variants.csv", index=False)
    stable = []
    for _, r in V.iterrows():
        for lev in (40, 80):
            vals = {k.split("_")[1] + ("_src" if "src" in k else ""): r[k] for k in keys if k.endswith(f"_{lev}")}
            order = sorted(vals, key=lambda k: -vals[k])
            stable.append({"source": r["source"], "variant": r["variant"], "level": lev, "ranking": " > ".join(order)})
    pd.DataFrame(stable).to_csv(OUT / "I_intervention_rankings_by_variant.csv", index=False)
    return out


# ============================================================================
# J. descriptive figures
# ============================================================================
def J_figures(df, rec):
    log("J. descriptive figures")
    tr_end, va_end = pd.Timestamp(CONFIG["TRAIN_END"]), pd.Timestamp(CONFIG["VAL_END"])
    fig, axs = plt.subplots(5, 1, figsize=(11.5, 13), sharex=True)
    axs[0].plot(df["date"], df["Dengue"], color="k", lw=1.4, label="CMC (Dengue Data Hub / NDCU)")
    po = observed_prospective()
    axs[0].plot(po["date"], po["observed"], "o-", color="#C62828", ms=3, lw=1, label="CMC, prospective months")
    axs[0].set_ylabel("Cases / month"); axs[0].legend(loc="upper left")
    for i, c in zip((1, 2, 3), ("#1565C0", "#2E7D32", "#6A1B9A")):
        axs[1].plot(df["date"], 1e5 * df[f"Dengue_Area_{i}"] / df[f"Pop_Area_{i}"], color=c, lw=1.2,
                    label=["Area 1: Colombo District excl. CMC", "Area 2: adjacent districts", "Area 3: rest of Sri Lanka"][i - 1])
    axs[1].plot(df["date"], 1e5 * df["Dengue"] / df["Pop_CMC"], color="k", lw=1, ls="--", label="CMC")
    axs[1].set_ylabel("Incidence per 100,000"); axs[1].legend(loc="upper left", fontsize=7.5)
    ax = axs[2]; ax.bar(df["date"], df["RainFall"], width=25, color="#90CAF9", label="Rainfall (mm)")
    ax.set_ylabel("Rainfall (mm)"); ax2 = ax.twinx(); ax2.plot(df["date"], df["Tem"], color="#C62828", lw=1.2, label="Temperature")
    ax2.set_ylabel("Mean temp. (°C)"); ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    ax = axs[3]; ax.plot(df["date"], df["RelHumid"], color="#00897B", lw=1.2, label="Relative humidity (%)")
    ax.set_ylabel("RH (%)"); ax3 = ax.twinx(); ax3.plot(df["date"], df["RainDays"], color="#5D4037", lw=1, label="Rain days")
    ax3.set_ylabel("Rain days"); ax.legend(loc="upper left"); ax3.legend(loc="upper right")
    ax = axs[4]
    r = rec["rec"]
    for nm, c in [("PI", "#1565C0"), ("CI", "#EF6C00")]:
        ax.plot(r["date"], r[f"{nm}_observed"], color=c, lw=1.6, label=f"{nm} observed")
        ax.plot(r["date"], r[f"{nm}_supplied"].where(r[f"{nm}_observed"].isna()), color=c, lw=1.0, ls="--", label=f"{nm} reconstructed (analysis input)")
        ax.fill_between(r["date"], r[f"{nm}_recon_p2.5"], r[f"{nm}_recon_p97.5"], color=c, alpha=0.15, lw=0)
    ax.set_ylabel("Index (%)"); ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    for a in axs:
        a.axvspan(df["date"].min(), tr_end, color="#E3F2FD", alpha=0.5, lw=0, zorder=0)
        a.axvspan(tr_end, va_end, color="#FFF8E1", alpha=0.6, lw=0, zorder=0)
        a.axvspan(va_end, df["date"].max(), color="#FCE4EC", alpha=0.5, lw=0, zorder=0)
    axs[0].text(0.01, 1.02, "shading: training (blue), validation (yellow), independent test (pink)", transform=axs[0].transAxes, fontsize=8)
    month_axis(axs[-1], 6)
    save(fig, OUT / "figR1_input_data_overview")

    # reconstruction figure (reviewer 3, 4a)
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, nm, c in [(axs[0], "PI", "#1565C0"), (axs[1], "CI", "#EF6C00")]:
        ax.fill_between(r["date"], r[f"{nm}_recon_p2.5"], r[f"{nm}_recon_p97.5"], color=c, alpha=0.18, lw=0, label="95% predictive band (1000 draws)")
        ax.plot(r["date"], r[f"{nm}_recon_mean"], color=c, lw=1.0, label="reconstruction mean (re-implementation)")
        ax.plot(r["date"], r[f"{nm}_supplied"].where(r[f"{nm}_observed"].isna()), color="k", lw=1.0, ls="--", label="supplied series used in the analysis")
        ax.plot(r["date"], r[f"{nm}_observed"], "o-", color=c, ms=3, lw=1.3, label="observed")
        ax.set_ylabel(f"{'Premise' if nm == 'PI' else 'Container'} index (%)"); ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    month_axis(axs[-1], 6)
    save(fig, OUT / "figR1_entomology_reconstruction")

    # mobility / exposure schematic (reviewer 2, reviewer 3 3c)
    w = df.attrs["gravity_shares"]
    fig, ax = plt.subplots(figsize=(10, 6.5)); ax.axis("off")
    ax.add_patch(plt.Circle((0.5, 0.5), 0.13, color="#E3F2FD", ec="#1565C0", lw=2))
    ax.text(0.5, 0.56, "CMC", ha="center", fontsize=13, weight="bold")
    ax.text(0.5, 0.47, "residents $S_h,E_h,I_h,R_h$\nmosquitoes $S_m,E_m,I_m$", ha="center", fontsize=8.5)
    pos = {1: (0.13, 0.8), 2: (0.87, 0.8), 3: (0.5, 0.08)}
    names = {1: "Area 1\nColombo District\n(excl. CMC), 10 km", 2: "Area 2\nadjacent districts\n25 km", 3: "Area 3\nrest of Sri Lanka\n70 km"}
    for i, (x, y) in pos.items():
        ax.add_patch(plt.Rectangle((x - 0.11, y - 0.07), 0.22, 0.14, color="#F3E5F5", ec="#6A1B9A", lw=1.5))
        ax.text(x, y, names[i], ha="center", va="center", fontsize=8.5)
        ax.annotate("", xy=(0.5 + 0.13 * (x - 0.5) / np.hypot(x - 0.5, y - 0.5), 0.5 + 0.13 * (y - 0.5) / np.hypot(x - 0.5, y - 0.5)),
                    xytext=(x, y - 0.07 if y > 0.5 else y + 0.07), arrowprops=dict(arrowstyle="->", color="#6A1B9A", lw=1 + 6 * w[i - 1]))
        ax.text((x + 0.5) / 2 + (0.06 if i != 2 else -0.13), (y + 0.5) / 2 + (0.05 if i != 3 else -0.02),
                f"w={w[i - 1]:.2f}\n{1.5e6 * w[i - 1] / 1e3:.0f}k/day", fontsize=8, color="#6A1B9A")
    ax.text(0.02, 0.36, "Channel 1 — direct human exposure\n"
                        r"$\lambda_{imp}(t)=\eta\,\sum_i w_i\,Y_i(t)/N_i(t)$" "\nresidents infected via contact with\nthe regional epidemic (incl. travel)",
            fontsize=8.5, color="#4A148C", bbox=dict(fc="white", ec="#6A1B9A"))
    ax.text(0.70, 0.36, "Channel 2 — infection of CMC mosquitoes\n"
                        r"$I_h^{vis}(t)=\phi\,\frac{\tau_{inf}}{30}\sum_i N_{comm,i}\,\frac{Y_i(t-1)}{N_i(t-1)}$" "\n"
                        r"enters $\lambda_m=a\,b_{hm}\,[(1-\iota)I_h+I_h^{vis}]/(N_h+\phi N_{comm})$",
            fontsize=8.5, color="#004D40", bbox=dict(fc="white", ec="#00897B"))
    ax.text(0.5, 0.405, r"local loop: $\lambda_h=a\,b_{mh}\,I_m/(N_h+\phi N_{comm})$", ha="center", fontsize=7.5, color="#00695C")
    ax.text(0.5, 0.97, "Gravity weights $w_i = P_i d_i^{-\\beta}/\\sum_j P_j d_j^{-\\beta}$ ($\\beta$ = 1.5) used for both channels",
            ha="center", fontsize=9.5)
    save(fig, OUT / "figR1_mobility_exposure_schematic")


# ============================================================================
# comparison with the submitted analysis
# ============================================================================
def K_comparison(theta):
    log("K. submitted vs revised summary")
    p = Path(CONFIG["OUT_DIR"])
    met = pd.read_csv(p / "table_predictive_performance.csv").set_index(["period", "model"])
    iv = pd.read_csv(p / "table_interventions.csv")
    rows = [
        ("Integration", "explicit Euler, 1 step/month; truncation + rescaling", f"positivity-preserving, {CONFIG['N_SUB']} steps/month; no truncation/rescaling"),
        ("Human demography", "none (population rescaled each month)", "births + net migration and natural mortality (life expectancy 77 y)"),
        ("Vertical transmission", "1% of all recruits enter E_m", "1% of offspring of infectious females"),
        ("Observation scale", "rho and alpha (confounded)", f"psi = rho*alpha = {theta['psi']:.3f}"),
        ("Infectious period", "37.4 d (estimated, prior-driven)", "5 d (fixed; profile likelihood flat)"),
        ("Incubation period", "8.8 d (estimated)", "5.9 d (fixed)"),
        ("Mobility distances", "10/25/70 km (gravity) + 10/20/50 km, 200 km decay (pressure)", "10/25/70 km for both channels"),
    ]
    for per, lab in [("Test (origin Dec 2023, observed covariates)", "Test R2 mech / hybrid / pure"),
                     ("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", "Prospective R2 mech / hybrid / pure"),
                     ("Test + prospective (n = 31)", "Combined R2 mech / hybrid / pure")]:
        sub = {"Test R2 mech / hybrid / pure": "0.082 / 0.625 / 0.271",
               "Prospective R2 mech / hybrid / pure": "0.095 / 0.257 / 0.397",
               "Combined R2 mech / hybrid / pure": "0.177 / 0.518 / 0.391"}[lab]
        rows.append((lab, sub, " / ".join(f"{met.loc[(per, m), 'R2']:.3f}" for m in ["Mechanistic", "Hybrid", "Pure ML"])))
    sub_iv = {"larv": "3.0 / 4.0", "adult": "3.5 / 6.2", "prot": "4.0 / 7.9", "iso_src": "35.9 / 71.9", "vax_src": "61.6 / 94.4"}
    for lab, fam in INTERVENTIONS.items():
        v = iv[iv["intervention"] == lab].sort_values("level")["reduction_%"].to_numpy()
        rows.append((f"Reduction 40% / 80%: {lab}", sub_iv[fam], f"{v[0]:.1f} / {v[1]:.1f}"))
    tab = pd.DataFrame(rows, columns=["item", "submitted", "revised (R1)"])
    tab.to_csv(OUT / "K_submitted_vs_revised.csv", index=False)
    return tab


def revision_main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    theta, theta_eff = load_primary()
    df = load_prepared()
    cov = np.load(Path(CONFIG["OUT_DIR"]) / "laplace_cov_primary.npy")
    lm = json.load(open(Path(CONFIG["OUT_DIR"]) / "laplace_mean_primary.json"))
    zhat, free = np.array(lm["z"]), lm["free"]
    A_convergence(df, theta)
    B_positivity(df, theta, cov, zhat, free)
    C_multistart()
    S, P = D_profiles(df, theta, theta_eff)
    E = E_local_strength(df, theta, S)
    F = F_mobility(theta)
    G, rec = G_entomology(theta)
    H = H_ablation(theta)
    I_interventions(df, theta, cov, zhat, free, E, F)
    J_figures(df, rec)
    K_comparison(theta)
    log(f"all revision analyses finished in {time.time() - t0:.0f} s")






# ============================================================================
# POST-PROCESSING (local reproduction number, LR test, growth accounting, ...)
# ============================================================================
def run_postprocessing():
    """R_loc(t) with Laplace uncertainty, likelihood-ratio test for local transmission,
    growth accounting (main-text Eq. 17) and observed-growth regressions -> OUT_DIR/postproc."""
    import numpy as np, pandas as pd
    from scipy.optimize import minimize
    from scipy.stats import chi2, norm
    O = Path(CONFIG["OUT_DIR"]); P = O / "postproc"; P.mkdir(exist_ok=True)
    theta, _ = load_primary(); df = load_prepared(); inp = build_inputs(df)
    mu_h = 1 / (CONFIG["LIFE_EXPECTANCY_YEARS"] * 12)
    res = {}

    def rloc_series(th, sim):
        st = sim["states"]; S = st[:, 0]; Mm = st[:, 4:7].sum(1)
        H = inp["Nh"] + inp["H_vis"]
        hm = inp["a"] * th["b_hm"] * Mm / H / (th["gamma_h"] + mu_h)
        mh = inp["sigma_m"] / (inp["sigma_m"] + inp["mu"]) * inp["a"] * th["b_mh"] * S / H / inp["mu"]
        return np.sqrt(hm * mh)

    sim = simulate(theta, inp); R = rloc_series(theta, sim)
    cov = np.load(O / "laplace_cov_primary.npy"); lm = json.load(open(O / "laplace_mean_primary.json"))
    rng = np.random.default_rng(17); med = []; mx = []; share = []
    for z in rng.multivariate_normal(np.array(lm["z"]), cov, 300):
        th = dict(theta); th.update({p: from_z(p, zi) for p, zi in zip(lm["free"], z)})
        s = simulate(th, inp); r = rloc_series(th, s); med.append(np.median(r[12:])); mx.append(r[12:].max())
        share.append(s["inf_loc"][12:].sum() / s["new_inf"][12:].sum())
    res["Rloc_median"] = float(np.median(R[12:])); res["Rloc_max"] = float(R[12:].max()); res["Rloc_min"] = float(R[12:].min())
    res["Rloc_months_ge1"] = int((R[12:] >= 1).sum())
    res["Rloc_median_CI"] = [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]
    res["Rloc_max_CI"] = [float(np.percentile(mx, 2.5)), float(np.percentile(mx, 97.5))]
    res["local_share"] = float(sim["inf_loc"][12:].sum() / sim["new_inf"][12:].sum())
    res["local_share_CI"] = [float(np.percentile(share, 2.5)), float(np.percentile(share, 97.5))]
    res["local_frac_monthly_max"] = float(np.nanmax(sim["frac_local"][12:])); res["local_frac_monthly_min"] = float(np.nanmin(sim["frac_local"][12:]))
    pd.DataFrame({"date": df["date"], "R_loc": R, "frac_local": sim["frac_local"], "lam_h": sim["lam_h"], "lam_imp": sim["lam_imp"],
                  "S": sim["states"][:, 0], "M": sim["states"][:, 4:7].sum(1), "mu": sim["mu"], "observed": df["Dengue"]}).to_csv(P / "rloc_timeseries.csv", index=False)

    # likelihood-ratio test: local transmission switched off (m0 -> 1e-4) vs free, likelihood only
    for win, lab in ((68, "train68"), (130, "all130")):
        d = df.iloc[:win].copy(); d.attrs = dict(df.attrs)
        fixed = {"sigma_h": BIO_SIGMA_H, "gamma_h": BIO_GAMMA_H, "b_mh": 0.5, "b_hm": 0.5}
        def best(fx, z0s):
            o = Objective(d, fixed=fx, use_prior=False); b = None
            for z0 in z0s:
                r = run_lbfgsb(o, z0 if len(z0) == len(o.free) else o.z_from_theta({**theta, **fx}))
                r2 = minimize(o, r.x, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-6, fatol=1e-9))
                v = min(r.fun, r2.fun)
                if b is None or v < b: b = v
            return b
        o_full = Objective(d, fixed=fixed, use_prior=False)
        z_starts = [o_full.z_from_theta(theta)] + [o_full.z_from_theta({**theta, "eta": e, "psi": p, "omega_h": w}) for e, p, w in ((120, 0.02, 0.2), (40, 0.05, 0.05), (200, 0.015, 0.3))]
        f_full = best(fixed, z_starts)
        fx0 = dict(fixed); fx0["m0"] = 1e-4
        o0 = Objective(d, fixed=fx0, use_prior=False)
        z0s = [o0.z_from_theta({**theta, **fx0})] + [o0.z_from_theta({**theta, **fx0, "eta": e, "psi": p, "omega_h": w}) for e, p, w in ((120, 0.02, 0.2), (40, 0.05, 0.05), (200, 0.015, 0.3))]
        f0 = best(fx0, z0s)
        lr = 2 * (f0 - f_full); pval = 0.5 * chi2.sf(max(lr, 0), 1)
        res[f"LR_{lab}"] = dict(nll_full=f_full, nll_no_local=f0, LR=lr, p_boundary=pval)

    # growth accounting on the mechanistic trajectory (2016 onward)
    E = sim["new_inf"]; S = sim["states"][:, 0]; lh = sim["lam_h"]; li = sim["lam_imp"]
    t = np.arange(13, len(df))
    g = np.log(E[t]) - np.log(E[t - 1])
    q = lh / (lh + li)
    qb = 0.5 * (q[t] + q[t - 1])
    C_S = np.log(S[t - 1]) - np.log(S[t - 2])
    C_loc = qb * (np.log(lh[t]) - np.log(lh[t - 1]))
    C_imp = (1 - qb) * (np.log(li[t]) - np.log(li[t - 1]))
    resid = g - C_S - C_loc - C_imp
    vg = np.var(g)
    res["growth_accounting"] = {k: float(np.cov(v, g)[0, 1] / vg) for k, v in
                                (("susceptible_depletion", C_S), ("local_pressure", C_loc), ("importation_pressure", C_imp), ("residual", resid))}
    res["growth_accounting_n"] = int(len(t))
    pd.DataFrame({"date": df["date"].iloc[t].to_numpy(), "g": g, "C_S": C_S, "C_loc": C_loc, "C_imp": C_imp, "resid": resid}).to_csv(P / "growth_accounting.csv", index=False)

    # observed growth vs standardized pressures (2016 onward), Newey-West
    y = df["Dengue"].to_numpy(float)
    go = np.log1p(y[t]) - np.log1p(y[t - 1])
    rows = []
    for lag in (0, 1):
        Z = np.column_stack([lh[t - lag], li[t - lag]]); Z = (Z - Z.mean(0)) / Z.std(0)
        X = np.column_stack([np.ones(len(t)), Z]); b, e = ols(X, go); se, L = newey_west_se(X, e)
        r2 = 1 - (e @ e) / np.sum((go - go.mean()) ** 2)
        for j, term in enumerate(["intercept", "local", "import"]):
            rows.append(dict(lag=lag, term=term, std_coef=b[j], se_NW=se[j], p_NW=2 * norm.sf(abs(b[j] / se[j])), R2=r2, NW_lag=L, n=len(t)))
    pd.DataFrame(rows).to_csv(P / "observed_growth_regressions.csv", index=False)
    res["observed_growth"] = rows
    json.dump(res, open(P / "postproc.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "observed_growth"}, indent=1, default=float))
    print(pd.DataFrame(rows).round(4).to_string(index=False))



def run_b_sensitivity():
    """Refit with the per-bite transmission probabilities fixed at 0.3, 0.5 and 0.75."""
    import numpy as np, pandas as pd
    theta, _ = load_primary(); df = load_prepared(); inp = build_inputs(df)
    tr = (df["date"] <= CONFIG["TRAIN_END"]).to_numpy(); train = df[tr].copy(); train.attrs = dict(df.attrs)
    mu_h = 1 / (CONFIG["LIFE_EXPECTANCY_YEARS"] * 12)
    def rloc(th, sim):
        st = sim["states"]; S = st[:, 0]; Mm = st[:, 4:7].sum(1); H = inp["Nh"] + inp["H_vis"]
        return np.sqrt(inp["a"] * th["b_hm"] * Mm / H / (th["gamma_h"] + mu_h) *
                       inp["sigma_m"] / (inp["sigma_m"] + inp["mu"]) * inp["a"] * th["b_mh"] * S / H / inp["mu"])
    rows = []
    for b in (0.3, 0.5, 0.75):
        t0 = time.time()
        fixed = {**BIO, "b_mh": b, "b_hm": b}
        zx = [np.array([to_z(p, theta[p]) for p in PARAM_NAMES if p not in fixed])]
        f = multistart_fit(train, fixed=fixed, n_starts=6, verbose=False, z_extra=zx)
        th = f["theta"]; sim = simulate(th, inp); R = rloc(th, sim)[12:]
        y = df["Dengue"].to_numpy(float); mu = sim["mu"]
        te = (df["date"] > CONFIG["VAL_END"]).to_numpy()
        r2 = 1 - ((y[te] - mu[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
        rows.append(dict(b=b, objective=f["objective"], nll=f["components"][1], eta=th["eta"], m0=th["m0"], k=th["k"],
                         omega_h=th["omega_h"], psi=th["psi"], b2m0=b * b * th["m0"],
                         local_share=sim["inf_loc"][12:].sum() / sim["new_inf"][12:].sum(),
                         Rloc_median=float(np.median(R)), Rloc_max=float(R.max()), R2_test_mech=r2))
        print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(Path(CONFIG["OUT_DIR"]) / "postproc" / "b_sensitivity.csv", index=False)



def run_recalibrated_intervals():
    """Prospective split-conformal intervals calibrated on test-period rolling-origin errors."""
    OUT = str(Path(CONFIG["OUT_DIR"])) + os.sep
    ro = pd.read_csv(OUT + "rolling_origin_test_forecasts.csv")
    print(ro.columns.tolist(), ro.covariates.unique(), ro.h.min(), ro.h.max(), len(ro))
    F = pd.read_csv(OUT + "predictions_prospective.csv", parse_dates=["date"])
    F["h"] = np.arange(1, len(F) + 1)
    BANDS = [(1, 3), (4, 6), (7, 12)]
    rows, out = [], F[["date", "observed"]].copy()
    for m, c in (("Mechanistic", "mech"), ("Hybrid", "hyb"), ("Pure ML", "pure")):
        for lev in (0.5, 0.9):
            lo = np.full(len(F), np.nan); hi = lo.copy()
            for a, b in BANDS:
                g = ro[(ro.covariates == "climatology") & ro.h.between(a, b)]
                e = np.log1p(g.observed) - np.log1p(g[m]); n = len(e); al = 1 - lev
                ql = np.quantile(e, max(al / 2 * (n + 1) / n - 1 / n, 0), method="lower")
                qh = np.quantile(e, min((1 - al / 2) * (n + 1) / n, 1), method="higher")
                rows.append(dict(model=m, level=lev, h_lo=a, h_hi=b, q_lo=ql, q_hi=qh, n_cal=n))
                k = F.h.between(a, b)
                lo[k] = np.maximum(np.expm1(np.log1p(F.loc[k, c]) + ql), 0); hi[k] = np.expm1(np.log1p(F.loc[k, c]) + qh)
            out[f"{m}_lo{int(lev*100)}"], out[f"{m}_hi{int(lev*100)}"] = lo, hi
            o = F.observed.notna()
            cov = ((F.observed[o] >= lo[o]) & (F.observed[o] <= hi[o])).mean()
            w = np.median(hi[o] - lo[o])
            rows.append(dict(model=m, level=lev, h_lo=1, h_hi=9, q_lo=np.nan, q_hi=np.nan, n_cal=int(o.sum()),
                             prosp_coverage=cov, median_width=w))
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT + "postproc/conformal_recalibrated_test.csv", index=False)
    out.to_csv(OUT + "postproc/prospective_intervals_recalibrated.csv", index=False)
    pd.set_option("display.width", 200); print(Q.round(3).to_string())



def run_naive_baselines():
    """Persistence and calendar-month climatology benchmarks on the held-out months."""
    OUT = str(Path(CONFIG["OUT_DIR"])) + os.sep
    H = pd.read_csv(OUT + "predictions_history.csv", parse_dates=["date"])
    F = pd.read_csv(OUT + "predictions_prospective.csv", parse_dates=["date"]).dropna(subset=["observed"])
    def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    def rmse(y, p): return float(np.sqrt(((y - p) ** 2).mean()))
    rows = []
    for lab, origin, tgt in (("test", "2023-12-01", H[H.date > "2023-12-01"][["date", "observed"]]),
                             ("prospective", "2025-10-01", F[["date", "observed"]])):
        hist = H[H.date <= origin]
        pers = np.full(len(tgt), hist.observed.iloc[-1])
        clim = tgt.date.dt.month.map(hist.groupby(hist.date.dt.month)["observed"].mean()).to_numpy()
        h3 = hist[hist.date > pd.Timestamp(origin) - pd.DateOffset(years=3)]
        clim3 = tgt.date.dt.month.map(h3.groupby(h3.date.dt.month)["observed"].mean()).to_numpy()
        for nm, p in (("persistence", pers), ("climatology (all years)", clim), ("climatology (last 3 years)", clim3)):
            rows.append(dict(period=lab, baseline=nm, R2=r2(tgt.observed.to_numpy(), p), RMSE=rmse(tgt.observed.to_numpy(), p)))
    B = pd.DataFrame(rows); B.to_csv(OUT + "postproc/naive_baselines.csv", index=False); print(B.round(3))



# ============================================================================
# PAPER TABLES AND NUMERICAL MACROS (results.tex): every number in the paper
# ============================================================================
def write_paper_tables(paper_dir):
    OUT = str(Path(CONFIG["OUT_DIR"])) + os.sep
    REV = OUT + "revision" + os.sep
    PP = OUT + "postproc" + os.sep
    T = os.path.join(paper_dir, "tables") + os.sep
    os.makedirs(T, exist_ok=True)


    def f(x, d=2):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "--"
        s = f"{x:.{d}f}"
        return s.replace("-", "$-$") if s.startswith("-") else s


    def pct(x, d=1):
        return f(100 * x, d)


    def write(name, s):
        open(T + name, "w").write(s)


    macros = {}


    def M(name, val):
        assert name.isalpha(), name
        macros[name] = val


    # ------------------------------------------------------------------ parameters
    P = pd.read_csv(OUT + "table_parameters_primary.csv").set_index("parameter")
    D = pd.read_csv(REV + "D_profile_summary.csv")
    Dm = D[D.objective == "MAP (with priors)"].set_index("parameter")
    Dl = D[D.objective == "likelihood only"].set_index("parameter")
    sym = {"eta": r"$\eta$", "m0": r"$m_0$", "k": r"$k$", "omega_h": r"$\omega_h$ (month$^{-1}$)", "psi": r"$\psi$"}
    desc = {"eta": "importation coupling", "m0": "mosquitoes per resident (scale of $K$)", "k": "negative-binomial size",
            "omega_h": "waning of immunity", "psi": r"infections $\to$ reported cases"}
    dig = {"eta": 1, "m0": 2, "k": 2, "omega_h": 3, "psi": 4}
    rows = []
    for p in ["eta", "m0", "psi", "omega_h", "k"]:
        d = dig[p]
        rows.append(f"{sym[p]} & {desc[p]} & {f(P.loc[p,'estimate'], d)} & {f(P.loc[p,'laplace_lo95'], d)}--{f(P.loc[p,'laplace_hi95'], d)}"
                    f" & {f(Dm.loc[p,'profile_lo95'], d)}--{f(Dm.loc[p,'profile_hi95'], d)}"
                    f" & {f(Dl.loc[p,'estimate'], d)} & {f(Dl.loc[p,'profile_lo95'], d)}--{f(Dl.loc[p,'profile_hi95'], d)} \\\\")
    write("tab_params_est.tex", "\n".join(rows) + "\n")
    for p, n in (("eta", "Eta"), ("m0", "Mzero"), ("k", "Kdisp"), ("omega_h", "Omega"), ("psi", "Psi")):
        d = dig[p]
        M(f"est{n}", f(P.loc[p, "estimate"], d))
        M(f"lap{n}", f"{f(P.loc[p,'laplace_lo95'], d)}--{f(P.loc[p,'laplace_hi95'], d)}")
        M(f"prof{n}", f"{f(Dm.loc[p,'profile_lo95'], d)}--{f(Dm.loc[p,'profile_hi95'], d)}")
        M(f"lik{n}", f(Dl.loc[p, "estimate"], d))
        M(f"likprof{n}", f"{f(Dl.loc[p,'profile_lo95'], d)}--{f(Dl.loc[p,'profile_hi95'], d)}")
    M("waneMonths", f(1 / P.loc["omega_h", "estimate"], 0))
    M("reportPct", f(100 * P.loc["psi", "estimate"], 1))

    C = pd.read_csv(REV + "C_multistart_summary.csv").set_index("model")
    M("objBest", f(C.loc["primary", "best_objective"], 2))
    M("objEff", f(C.loc["effective", "best_objective"], 2))
    M("nWithinPrimary", str(int(C.loc["primary", "n_within_0.01"])))
    M("nWithinEff", str(int(C.loc["effective", "n_within_0.01"])))
    rows = []
    for m in ["primary", "effective"]:
        r = C.loc[m]
        rows.append(f"{m} & {int(r.n_starts)} & {f(r.best_objective, 3)} & {int(r['n_within_0.01'])} & {int(r.n_within_1)} & {f(r.worst_objective, 2)}"
                    f" & {r.range_eta} & {r.range_m0} & {r.range_gamma_h} & {r.range_sigma_h} \\\\")
    write("tabS_multistart.tex", "\n".join(rows) + "\n")

    rows = []
    for _, r in D.iterrows():
        p = r.parameter
        nm = {"eta": r"$\eta$", "m0": "$m_0$", "k": "$k$", "omega_h": r"$\omega_h$", "psi": r"$\psi$",
              "gamma_h (effective model)": r"$\gamma_h$ (effective)", "sigma_h (effective model)": r"$\sigma_h$ (effective)"}[p]
        d = 4 if p in ("psi", "omega_h") else 3
        ls = r.local_share_range_within_CI if isinstance(r.local_share_range_within_CI, str) else "--"
        rows.append(f"{nm} & {r.objective} & {f(r.estimate, d)} & {f(r.profile_lo95, d)} & {f(r.profile_hi95, d)} & {f(r.max_dJ_on_grid, 1)} & {r.classification} & {ls.replace('-', '--')} \\\\")
    write("tabS_profiles.tex", "\n".join(rows) + "\n")

    # ------------------------------------------------------------------ numerics
    A = pd.read_csv(REV + "A_convergence_revised_model.csv")
    write("tabS_conv_revised.tex", "\n".join(
        f"{int(r.n_sub_per_month)} & {f(r.step_days, 3)} & {f(r.max_rel_error, 4)} & {f(r.mean_rel_error, 4)} & {f(r.min_state, 2)} \\\\" for _, r in A.iterrows()) + "\n")
    A120 = A[A.n_sub_per_month == 120].iloc[0]; A1 = A[A.n_sub_per_month == 1].iloc[0]
    M("convMaxOneTwenty", f(A120.max_rel_error, 4)); M("convMaxOne", f(A1.max_rel_error, 2))
    As = pd.read_csv(REV + "A_convergence_submitted_model.csv")
    write("tabS_conv_submitted.tex", "\n".join(
        f"{int(r.n_sub_per_month)} & {f(r.train_NB_nll, 2)} & {f(r.mean_local_fraction, 3)} & {f(r.max_local_fraction, 3)} & {int(r.truncation_events)} & {f(r.mean_abs_rel_dev_vs_120, 4)} & {f(r.max_abs_rel_dev_vs_120, 3)} \\\\"
        for _, r in As.iterrows()) + "\n")
    s1 = As[As.n_sub_per_month == 1].iloc[0]; s120 = As[As.n_sub_per_month == 120].iloc[0]
    M("subTrunc", str(int(s1.truncation_events))); M("subMaxDev", f(s1.max_abs_rel_dev_vs_120, 2))
    M("subLocOne", f(s1.mean_local_fraction, 3)); M("subLocOneTwenty", f(s120.mean_local_fraction, 3))
    B = json.load(open(REV + "B_positivity_boundedness.json"))
    M("posN", f"{B['n_simulations']:,}".replace(",", "{,}")); M("posMin", f"{B['min_compartment_value']:.1e}".replace("e-0", r"\times10^{-") + "}")
    M("posPopErr", f(B["max_rel_population_error"], 4))
    nc = json.load(open(OUT + "numerical_checks_primary.json"))
    M("fitMinState", f(nc["min_state"], 2)); M("fitPopErr", f"{nc['max_rel_population_error']:.1e}".replace("e-0", r"\times10^{-") + "}")

    # ------------------------------------------------------------------ predictive performance
    PERF = pd.read_csv(OUT + "table_predictive_performance.csv")
    lab = {"Training (fitted, descriptive)": "Training, in-sample fit (68)",
           f"Validation (origin {pd.Timestamp(CONFIG['TRAIN_END']).strftime('%b %Y')})": "Validation, Sep 2020--Dec 2023 (40)",
           "Test (origin Dec 2023, observed covariates)": "Test, observed covariates (22)",
           "Test (origin Dec 2023, climatological covariates)": "Test, climatological covariates (22)",
           "Prospective (origin Oct 2025, Nov 2025-Jul 2026)": "Prospective, Nov 2025--Jul 2026 (9)",
           "Test + prospective (n = 31)": "Test + prospective (31)"}


    def perf_rows(df):
        rows = []
        for per, l in lab.items():
            g = df[df.period == per].set_index("model")
            if not len(g):
                continue
            best = None if per.startswith("Training") else g.R2.idxmax()
            cells = []
            for m in ["Mechanistic", "Hybrid", "Pure ML"]:
                r2 = f(g.loc[m, "R2"], 3)
                cells.append(("\\textbf{" + r2 + "}") if m == best else r2)
                cells.append(f(g.loc[m, "RMSE"], 1))
            rows.append(f"{l} & " + " & ".join(cells) + " \\\\" + ("\\midrule" if per.startswith("Training") else ""))
        return "\n".join(rows) + "\n"


    write("tab_perf.tex", perf_rows(PERF))
    for per, k in (("Test (origin Dec 2023, observed covariates)", "Test"), ("Test (origin Dec 2023, climatological covariates)", "Exante"),
                   ("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", "Prosp"), ("Test + prospective (n = 31)", "Comb"),
                   (f"Validation (origin {pd.Timestamp(CONFIG['TRAIN_END']).strftime('%b %Y')})", "Val"), ("Training (fitted, descriptive)", "Train")):
        g = PERF[PERF.period == per].set_index("model")
        for m, mm in (("Mechanistic", "Mech"), ("Hybrid", "Hyb"), ("Pure ML", "Pure")):
            M(f"rsq{k}{mm}", f(g.loc[m, "R2"], 3)); M(f"rmse{k}{mm}", f(g.loc[m, "RMSE"], 1))
            M(f"mape{k}{mm}", f(g.loc[m, "MAPE_%"], 1))
    for fn, key in (("table_predictive_performance_cv_selected.csv", "CVsel"), ("table_predictive_performance_reduced_features.csv", "Red"),
                    ("table_predictive_performance_effective_variant.csv", "Eff")):
        write(f"tabS_perf_{key}.tex", perf_rows(pd.read_csv(OUT + fn)))
        g = pd.read_csv(OUT + fn)
        for per, k in (("Test (origin Dec 2023, observed covariates)", "Test"), ("Prospective (origin Oct 2025, Nov 2025-Jul 2026)", "Prosp"),
                       ("Test + prospective (n = 31)", "Comb")):
            gg = g[g.period == per].set_index("model")
            for m, mm in (("Hybrid", "Hyb"), ("Pure ML", "Pure"), ("Mechanistic", "Mech")):
                M(f"rsq{key}{k}{mm}", f(gg.loc[m, "R2"], 3))

    LS = pd.read_csv(OUT + "table_learner_selection_validation.csv")
    write("tabS_learner.tex", "\n".join(f"{r.target} & {r.learner.replace('XGB','gradient boosting')} & {f(r.val_log_R2, 3)} & {f(r.val_log_RMSE, 3)} \\\\" for _, r in LS.iterrows()) + "\n")
    CV = pd.read_csv(OUT + "table_timeseries_cv.csv").sort_values("cv_logRMSE_hybrid")
    write("tabS_cv.tex", "\n".join(f"{r.feature_set} & {int(r.n_features_hybrid)}/{int(r.n_features_pure)} & {int(r.max_depth)} & {int(r.min_child_weight)} & {int(r.n_estimators)} & {f(r.cv_logRMSE_hybrid, 3)} & {f(r.cv_logRMSE_pure, 3)} \\\\" for _, r in CV.iterrows()) + "\n")
    M("cvBestHyb", f(CV.cv_logRMSE_hybrid.min(), 3)); M("cvBestPure", f(CV.cv_logRMSE_pure.min(), 3))
    M("cvNbetter", str(int((CV.cv_logRMSE_hybrid < CV.cv_logRMSE_pure).sum()))); M("cvN", str(len(CV)))
    full = CV[CV.feature_set == "full"]; M("cvBestFull", f(full.cv_logRMSE_hybrid.min(), 3))

    H = pd.read_csv(REV + "H_ablation.csv")
    write("tabS_ablation.tex", "\n".join(
        f"{r.variant.replace('PURE ML', 'pure ML')} & {int(r.n_features)} & {f(r.cv_logRMSE, 3)} & {f(r.R2_test, 3)} & {f(r.R2_test_exante, 3)} & {f(r.R2_prosp, 3)} & {f(r.R2_combined, 3)} \\\\"
        for _, r in H.iterrows()) + "\n")
    Hi = H.set_index("variant")
    for v, k in (("without mechanistic", "NoMech"), ("without entomology", "NoEnto"), ("without mobility", "NoMob"),
                 ("without lagged residuals", "NoRes"), ("without climate", "NoClim"), ("without lagged cases", "NoCases")):
        M(f"abl{k}Test", f(Hi.loc[v, "R2_test"], 3)); M(f"abl{k}Comb", f(Hi.loc[v, "R2_combined"], 3)); M(f"abl{k}Prosp", f(Hi.loc[v, "R2_prosp"], 3))

    gh = pd.read_csv(OUT + "feature_importance_by_group_hybrid.csv", index_col=0)["gain"]
    for g, k in (("lagged_residuals", "Res"), ("climate", "Clim"), ("entomology", "Ento"), ("mechanistic", "Mech"), ("mobility", "Mob"), ("lagged_cases", "Cases")):
        M(f"imp{k}", f(gh.get(g, 0), 2))

    # ------------------------------------------------------------------ horizons and intervals
    HZ = pd.read_csv(OUT + "table_forecast_horizons.csv")
    rows = []
    for h in range(1, 13):
        cells = []
        for cov in ("observed", "climatology"):
            for m in ("Mechanistic", "Hybrid", "Pure ML"):
                r = HZ[(HZ.covariates == cov) & (HZ.model == m) & (HZ.h == h)].iloc[0]
                cells.append(f"{f(r.R2, 2)} ({f(r.RMSE, 0)})")
        n = int(HZ[(HZ.h == h)].n.iloc[0])
        rows.append(f"{h} & {n} & " + " & ".join(cells) + " \\\\")
    write("tabS_horizons.tex", "\n".join(rows) + "\n")
    for cov, c in (("observed", "Obs"), ("climatology", "Clim")):
        for h, hn in ((1, "One"), (2, "Two"), (3, "Three"), (6, "Six"), (12, "Twelve")):
            for m, mm in (("Hybrid", "Hyb"), ("Pure ML", "Pure"), ("Mechanistic", "Mech")):
                r = HZ[(HZ.covariates == cov) & (HZ.model == m) & (HZ.h == h)].iloc[0]
                M(f"hz{c}{hn}{mm}", f(r.R2, 2)); M(f"hzrmse{c}{hn}{mm}", f(r.RMSE, 0))
    nbest = 0
    for cov in ("climatology",):
        for h in range(1, 13):
            g = HZ[(HZ.covariates == cov) & (HZ.h == h)].set_index("model")
            nbest += int(g.RMSE.idxmin() == "Hybrid")
    M("hzClimHybBest", str(nbest))

    CQ = pd.read_csv(OUT + "table_conformal_quantiles.csv")
    RQ = pd.read_csv(PP + "conformal_recalibrated_test.csv")
    rows = []
    for m in ("Mechanistic", "Hybrid", "Pure ML"):
        for (a, b) in ((1, 3), (4, 6), (7, 12)):
            r9 = CQ[(CQ.model == m) & (CQ.h_lo == a) & (CQ.level == 0.9)].iloc[0]
            q9 = RQ[(RQ.model == m) & (RQ.h_lo == a) & (RQ.h_hi == b) & (RQ.level == 0.9)].iloc[0]
            rows.append(f"{m} & {a}--{b} & {int(r9.n_cal)} & {f(r9.q_lo, 3)} & {f(r9.q_hi, 3)} & {int(q9.n_cal)} & {f(q9.q_lo, 3)} & {f(q9.q_hi, 3)} \\\\")
    write("tabS_conformal_q.tex", "\n".join(rows) + "\n")

    COV = pd.read_csv(OUT + "table_interval_coverage.csv")
    rows = []
    for m in ("Mechanistic", "Hybrid", "Pure ML"):
        cells = []
        for lev in (0.5, 0.9):
            for band in ("1-3", "4-6", "7-12", "1-12"):
                r = COV[(COV.evaluation == "test, rolling origins (ex ante)") & (COV.model == m) & (COV.nominal == lev) & (COV.h_band == band)].iloc[0]
                cells.append(f(r.empirical_coverage, 2))
        pr = COV[(COV.evaluation.str.startswith("prospective")) & (COV.model == m) & (COV.nominal == 0.9) & (COV.h_band == "1-12")].iloc[0]
        rr = RQ[(RQ.model == m) & (RQ.level == 0.9) & (RQ.h_lo == 1) & (RQ.h_hi == 9)].iloc[0]
        rr5 = RQ[(RQ.model == m) & (RQ.level == 0.5) & (RQ.h_lo == 1) & (RQ.h_hi == 9)].iloc[0]
        rows.append(f"{m} & " + " & ".join(cells) + f" & {f(pr.empirical_coverage, 2)} & {f(rr5.prosp_coverage, 2)} & {f(rr.prosp_coverage, 2)} \\\\")
    write("tabS_coverage.tex", "\n".join(rows) + "\n")
    for m, mm in (("Mechanistic", "Mech"), ("Hybrid", "Hyb"), ("Pure ML", "Pure")):
        r = COV[(COV.evaluation == "test, rolling origins (ex ante)") & (COV.model == m) & (COV.nominal == 0.9) & (COV.h_band == "1-12")].iloc[0]
        M(f"covTest{mm}", f(r.empirical_coverage, 2))
        for band, bn in (("1-3", "A"), ("4-6", "B"), ("7-12", "C")):
            r = COV[(COV.evaluation == "test, rolling origins (ex ante)") & (COV.model == m) & (COV.nominal == 0.9) & (COV.h_band == band)].iloc[0]
            M(f"covTest{mm}{bn}", f(r.empirical_coverage, 2))
        pr = COV[(COV.evaluation.str.startswith("prospective")) & (COV.model == m) & (COV.nominal == 0.9) & (COV.h_band == "1-12")].iloc[0]
        M(f"covProsp{mm}", f(pr.empirical_coverage, 2))
        rr = RQ[(RQ.model == m) & (RQ.level == 0.9) & (RQ.h_lo == 1) & (RQ.h_hi == 9)].iloc[0]
        M(f"covRecal{mm}", f(rr.prosp_coverage, 2))
        rr5 = RQ[(RQ.model == m) & (RQ.level == 0.5) & (RQ.h_lo == 1) & (RQ.h_hi == 9)].iloc[0]
        M(f"covRecalFifty{mm}", f(rr5.prosp_coverage, 2))
    sub = COV[COV.model.str.contains("submitted")]
    M("covSubTest", f(sub[sub.evaluation.str.startswith("test")].empirical_coverage.iloc[0], 2))
    M("covSubProsp", f(sub[sub.evaluation.str.startswith("prosp")].empirical_coverage.iloc[0], 2))

    # ------------------------------------------------------------------ composition, R_loc, growth
    pp = json.load(open(PP + "postproc.json"))
    M("rlocMed", f(pp["Rloc_median"], 2)); M("rlocMedCI", f"{f(pp['Rloc_median_CI'][0], 2)}--{f(pp['Rloc_median_CI'][1], 2)}")
    M("rlocMax", f(pp["Rloc_max"], 2)); M("rlocMaxCI", f"{f(pp['Rloc_max_CI'][0], 2)}--{f(pp['Rloc_max_CI'][1], 2)}")
    M("rlocMin", f(pp["Rloc_min"], 3)); M("rlocNge", str(pp["Rloc_months_ge1"]))
    M("locShare", f(pp["local_share"], 2)); M("locSharePct", f(100 * pp["local_share"], 0))
    M("locShareCI", f"{f(pp['local_share_CI'][0], 2)}--{f(pp['local_share_CI'][1], 2)}")
    M("locFracMax", f(pp["local_frac_monthly_max"], 2)); M("locFracMin", f(pp["local_frac_monthly_min"], 3))
    for k, n in (("LR_train68", "Train"), ("LR_all130", "All")):
        M(f"lr{n}", f(pp[k]["LR"], 2)); M(f"lrp{n}", f(pp[k]["p_boundary"], 4))
        M(f"nllFull{n}", f(pp[k]["nll_full"], 2)); M(f"nllNoLoc{n}", f(pp[k]["nll_no_local"], 2))
    ga = pp["growth_accounting"]
    M("gaImp", f(100 * ga["importation_pressure"], 0)); M("gaLoc", f(100 * ga["local_pressure"], 0))
    M("gaS", f(100 * ga["susceptible_depletion"], 1)); M("gaRes", f(100 * ga["residual"], 1)); M("gaN", str(pp["growth_accounting_n"]))
    EC = pd.read_csv(OUT + "table_exposure_composition.csv")
    M("locFracHigh", f(EC.mean_local_fraction.iloc[1], 3)); M("locFracLow", f(EC.mean_local_fraction.iloc[2], 3))

    GR = pd.read_csv(OUT + "table_growth_regressions_robust.csv")
    rows = []
    for _, r in GR.iterrows():
        if r.term == "intercept":
            continue
        rows.append(f"{r.model} & {r.term.replace('_', ' ')} & {f(r.std_coef, 3)} & {f(r.p_classical, 3)} & {f(r.p_newey_west, 3)} & {f(r.coef_AR1_FGLS, 3)} & {f(r.p_AR1_FGLS, 3)} & {f(r.R2, 3)} & {f(r.durbin_watson, 2)} & {f(r.ljung_box_Q12_p, 4)} \\\\")
    write("tabS_growth.tex", "\n".join(rows) + "\n")
    J = GR[GR.model == GR.model.unique()[-1]]
    for _, r in GR.iterrows():
        key = {"local only": "LocOnly", "import only": "ImpOnly"}.get(r.model)
        if key and r.term != "intercept":
            M(f"gr{key}Beta", f(r.std_coef, 3)); M(f"gr{key}P", f(r.p_newey_west, 3)); M(f"gr{key}Rsq", f(r.R2, 3))
            M(f"gr{key}Pfgls", f(r.p_AR1_FGLS, 4))
    print("growth models:", GR.model.unique())
    og = pd.DataFrame(pp["observed_growth"])
    rows = [f"{int(r.lag)} & {r.term} & {f(r.std_coef, 3)} & {f(r.se_NW, 3)} & {f(r.p_NW, 4)} & {f(r.R2, 3)} \\\\" for _, r in og[og.term != "intercept"].iterrows()]
    write("tabS_obsgrowth.tex", "\n".join(rows) + "\n")
    for _, r in og[og.term != "intercept"].iterrows():
        k = ("Loc" if r.term == "local" else "Imp") + ("Zero" if r.lag == 0 else "One")
        M(f"og{k}", f(r.std_coef, 3)); M(f"og{k}P", f(r.p_NW, 3))

    # ------------------------------------------------------------------ sensitivity
    F = pd.read_csv(REV + "F_mobility_sensitivity.csv")
    write("tabS_mobility.tex", "\n".join(
        f"{r.variant} & {f(r.eta, 1)} & {f(r.m0, 2)} & {f(r.local_share, 3)} & {f(r.R2_combined_mech, 3)} & {f(r.R2_combined_hybrid, 3)} & {f(r.R2_combined_pure, 3)} & {f(r.red_adult_80, 1)} & {f(r.red_iso_src_80, 1)} & {f(r.red_vax_src_80, 1)} \\\\"
        for _, r in F.iterrows()) + "\n")
    M("mobLocLo", f(F.local_share.min(), 3)); M("mobLocHi", f(F.local_share.max(), 3))
    M("mobHybLo", f(F.R2_combined_hybrid.min(), 2)); M("mobHybHi", f(F.R2_combined_hybrid.max(), 2))
    M("mobPureLo", f(F.R2_combined_pure.min(), 2)); M("mobPureHi", f(F.R2_combined_pure.max(), 2))
    M("mobEtaLo", f(F.eta.min(), 1)); M("mobEtaHi", f(F.eta.max(), 1))

    E = pd.read_csv(REV + "E_local_transmission_sensitivity.csv")
    M("litLocShare", f(E.local_share.iloc[1], 3)); M("litCombHyb", f(E.R2_combined_hybrid.iloc[1], 3))

    G = pd.read_csv(REV + "G_entomology_propagation.csv")
    dr = G[G.variant.str.startswith("reconstruction draw")]
    M("entoN", str(len(dr)))
    M("entoTestMed", f(dr.R2_test_hybrid.median(), 2)); M("entoTestLo", f(dr.R2_test_hybrid.min(), 2)); M("entoTestHi", f(dr.R2_test_hybrid.max(), 2))
    M("entoBetterTest", str(int((dr.R2_test_hybrid > dr.R2_test_pure).sum())))
    M("entoBetterComb", str(int((dr.R2_combined_hybrid > dr.R2_combined_pure).sum())))
    M("entoLocLo", f(dr.local_share.min(), 2)); M("entoLocHi", f(dr.local_share.max(), 2))
    M("entoEtaLo", f(dr.eta.min(), 1)); M("entoEtaHi", f(dr.eta.max(), 1))
    other = G[~G.variant.str.startswith("reconstruction draw")]
    print(other[["variant", "R2_test_hybrid", "R2_combined_hybrid", "R2_combined_pure", "local_share"]])
    rows = []
    for _, r in other.iterrows():
        rows.append(f"{r.variant} & {f(r.eta, 1)} & {f(r.local_share, 3)} & {f(r.R2_test_hybrid, 3)} & {f(r.R2_test_pure, 3)} & {f(r.R2_combined_hybrid, 3)} & {f(r.R2_combined_pure, 3)} \\\\")
    q = lambda c: f"{f(dr[c].quantile(0.5), 3)} [{f(dr[c].min(), 2)}, {f(dr[c].max(), 2)}]"
    rows.append(f"{len(dr)} reconstruction draws, median [range] & {q('eta')} & {q('local_share')} & {q('R2_test_hybrid')} & {q('R2_test_pure')} & {q('R2_combined_hybrid')} & {q('R2_combined_pure')} \\\\")
    write("tabS_ento.tex", "\n".join(rows) + "\n")
    HO = pd.read_csv(REV + "entomology/entomology_temporal_holdout.csv").set_index("index")
    DG = pd.read_csv(REV + "entomology/entomology_reconstruction_diagnostics.csv", index_col=0)["value"]
    M("entoPIinR", f(DG["PI_R2_in_sample"], 2)); M("entoCIinR", f(DG["CI_R2_in_sample"], 2))
    M("entoPIhoR", f(HO.loc["PI", "holdout_R2"], 2)); M("entoCIhoR", f(HO.loc["CI", "holdout_R2"], 2))
    M("entoPIcov", f(HO.loc["PI", "coverage_95"], 1)); M("entoCIcov", f(HO.loc["CI", "coverage_95"], 1))
    M("entoPIrmse", f(HO.loc["PI", "holdout_RMSE"], 2)); M("entoPIclim", f(HO.loc["PI", "climatology_RMSE"], 2))
    M("entoCIrmse", f(HO.loc["CI", "holdout_RMSE"], 2)); M("entoCIclim", f(HO.loc["CI", "climatology_RMSE"], 2))

    # ------------------------------------------------------------------ interventions
    IV = pd.read_csv(OUT + "table_interventions_intensity_grid_and_rampup.csv")
    IU = pd.read_csv(REV + "I_intervention_parameter_uncertainty.csv")
    order = ["Anti-larval control (CMC)", "Adult mosquito control (CMC)", "Personal protection (CMC)",
             "Isolation / source control (CMC + source regions)", "Susceptibility reduction / vaccination (CMC + source regions)"]
    nice = {order[0]: "Anti-larval control", order[1]: "Adult mosquito control", order[2]: "Personal protection",
            order[3]: "Isolation / source control$^{\\dagger}$", order[4]: "Susceptibility reduction$^{\\dagger}$"}
    target = {order[0]: r"$r(t)\,(1-u)$", order[1]: r"$\mu_m(1+2u)$", order[2]: r"$\lambda_h,\lambda_m\times(1-u)$",
              order[3]: r"$I_h$ and $Y_i\times(1-u)$", order[4]: r"$\lambda_h,\lambda_{\mathrm{imp}},Y_i\times(1-u)$"}
    rows = []
    for k in order:
        g = IV[IV.intervention == k]
        r40 = g[(g.level == 0.4) & (g.ramp_months == 0)]["reduction_%"].iloc[0]
        r80 = g[(g.level == 0.8) & (g.ramp_months == 0)]["reduction_%"].iloc[0]
        r80r = g[(g.level == 0.8) & (g.ramp_months == 6)]["reduction_%"].iloc[0]
        u = IU[(IU.intervention == k) & (IU.level == 0.8)].iloc[0]
        rows.append(f"{nice[k]} & {f(r40, 1)} & {f(r80, 1)} & {f(u['2.5%'], 1)}--{f(u['97.5%'], 1)} & {f(u['P(rank 1)'], 2)} & {f(r80r, 1)} \\\\")
        key = {order[0]: "Larv", order[1]: "Adult", order[2]: "Prot", order[3]: "Iso", order[4]: "Vax"}[k]
        M(f"red{key}Forty", f(r40, 1)); M(f"red{key}Eighty", f(r80, 1)); M(f"red{key}Ramp", f(r80r, 1))
        M(f"red{key}Lo", f(u["2.5%"], 1)); M(f"red{key}Hi", f(u["97.5%"], 1))
        M(f"rankOne{key}", f(u["P(rank 1)"], 2))
        M(f"rankTwo{key}", f(u["P(rank <= 2)"], 2))
    write("tab_interventions.tex", "\n".join(rows) + "\n")
    M("ivBaseline", f"{IV.baseline_cases.iloc[0]:,.0f}".replace(",", "{,}"))
    u4 = IU[(IU.intervention == order[4]) & (IU.level == 0.4)].iloc[0]
    M("rankOneVaxForty", f(u4["P(rank 1)"], 2))
    SV = pd.read_csv(REV + "I_intervention_structural_variants.csv")
    M("nStructVariants", str(len(SV) - 1))
    write("tabS_iv_struct.tex", "\n".join(
        f"{r.variant.replace('literature priors b~0.3, K = m0*N (m0 estimated)', 'informative prior on $m_0$')} & {f(r.red_larv_80, 1)} & {f(r.red_adult_80, 1)} & {f(r.red_prot_80, 1)} & {f(r.red_iso_src_80, 1)} & {f(r.red_vax_src_80, 1)} \\\\"
        for _, r in SV.iloc[[0, 1] + list(range(3, len(SV)))].iterrows()) + "\n")
    rows = []
    for k in order:
        for lev in (0.4, 0.8):
            u = IU[(IU.intervention == k) & (IU.level == lev)].iloc[0]
            rows.append(f"{nice[k]} & {int(lev*100)} & {f(u['mean'], 1)} & {f(u['50%'], 1)} & {f(u['2.5%'], 1)}--{f(u['97.5%'], 1)} & {f(u['P(rank 1)'], 3)} & {f(u['P(rank <= 2)'], 3)} \\\\")
    write("tabS_iv_unc.tex", "\n".join(rows) + "\n")
    rows = []
    for k in order:
        for ramp in (0, 6):
            g = IV[(IV.intervention == k) & (IV.ramp_months == ramp)].sort_values("level")
            rows.append(f"{nice[k]} & {ramp} & " + " & ".join(f(x, 1) for x in g["reduction_%"]) + " \\\\")
    write("tabS_iv_grid.tex", "\n".join(rows) + "\n")
    print("grid levels", sorted(IV.level.unique()))

    K = pd.read_csv(REV + "K_submitted_vs_revised.csv")


    def texify(x):
        x = str(x).replace("%", "\\%").replace("&", "\\&")
        for a, b in (("E_m", "$E_m$"), ("psi = rho*alpha", "$\\psi=\\rho\\alpha$"), ("rho and alpha", "$\\rho$ and $\\alpha$"),
                     ("K = m0*N", "$K=m_0N$"), ("R2", "$R^2$"), ("+ ", "+ ")):
            x = x.replace(a, b)
        return x.replace("_", "\\_") if "$" not in x else x

    write("tabS_submitted_vs_revised.tex", "\n".join(
        f"{texify(r['item'].replace('Reduction 40% / 80%: ', 'Reduction 40/80%: '))} & {texify(r['submitted'])} & {texify(r['revised (R1)'])} \\\\"
        for _, r in K.iterrows()) + "\n")


    # ------------------------------------------------------------------ fixed per-bite probabilities
    BS = pd.read_csv(PP + "b_sensitivity.csv")
    write("tabS_bsens.tex", "\n".join(
        f"{f(r.b, 2)} & {f(r.objective, 3)} & {f(r.m0, 3)} & {f(r.b2m0, 3)} & {f(r.eta, 1)} & {f(r.psi, 4)} & {f(r.omega_h, 4)} & {f(r.local_share, 3)} & {f(r.Rloc_median, 3)} & {f(r.R2_test_mech, 3)} \\\\"
        for _, r in BS.iterrows()) + "\n")
    M("bsMzeroLo", f(BS.m0.min(), 2)); M("bsMzeroHi", f(BS.m0.max(), 2))
    M("bsProdLo", f(BS.b2m0.min(), 3)); M("bsProdHi", f(BS.b2m0.max(), 3))
    M("bsObjRange", f(BS.objective.max() - BS.objective.min(), 3))
    M("rlocMedSq", f(pp["Rloc_median"] ** 2, 2)); M("rlocMaxSq", f(pp["Rloc_max"] ** 2, 2))

    NB = pd.read_csv(PP + "naive_baselines.csv")
    for _, r in NB.iterrows():
        k = ("Test" if r.period == "test" else "Prosp") + {"persistence": "Pers", "climatology (all years)": "Clim", "climatology (last 3 years)": "ClimThree"}[r.baseline]
        M(f"nb{k}", f(r.R2, 2)); M(f"nbrmse{k}", f(r.RMSE, 0))

    # ------------------------------------------------------------------ macros
    with open(os.path.join(paper_dir, "results.tex"), "w") as fh:
        fh.write("% Auto-generated by scripts/make_tables.py from the pipeline outputs. Do not edit by hand.\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(len(macros), "macros")



# ============================================================================
# PUBLICATION FIGURES (main text Figs. 1-6, supplementary Figs. S1-S12)
# ============================================================================
def make_paper_figures(fig_dir, sfig_dir):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    OUT = str(Path(CONFIG["OUT_DIR"])) + os.sep
    REV = OUT + "revision" + os.sep
    PP = OUT + "postproc" + os.sep
    FIG = str(fig_dir) + os.sep
    SFIG = str(sfig_dir) + os.sep
    os.makedirs(FIG, exist_ok=True); os.makedirs(SFIG, exist_ok=True)
    INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    BLUE, ORANGE, AQUA, YELLOW, PINK, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
    MC = {"Observed": INK, "Mechanistic": BLUE, "Hybrid": ORANGE, "Pure ML": AQUA}
    MLS = {"Mechanistic": "--", "Hybrid": "-", "Pure ML": ":"}
    _rc = ({
        "font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 9.5,
        "axes.titlesize": 10, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "axes.labelsize": 9.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False, "legend.fontsize": 8.3, "lines.linewidth": 1.5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    TR_END, VA_END, ORIGIN = pd.Timestamp("2020-08-01"), pd.Timestamp("2023-12-01"), pd.Timestamp("2025-10-01")


    def _pf_save(fig, name, supp=False):
        p = (SFIG if supp else FIG) + name
        fig.savefig(p + ".pdf"); fig.savefig(p + ".png", dpi=170); _spyder_show(fig); plt.close(fig)


    def _pf_month_axis(ax, interval=12, fmt="%Y"):
        ax.xaxis.set_major_locator(mdates.YearLocator(2) if interval == 12 else mdates.MonthLocator(interval=interval))
        ax.xaxis.set_minor_locator(mdates.YearLocator(1) if interval == 12 else mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        ax.grid(axis="x", visible=False)


    def shade_partitions(ax, end=None):
        ax.axvline(TR_END + pd.Timedelta(days=15), color=AXIS, lw=0.9, zorder=0)
        ax.axvline(VA_END + pd.Timedelta(days=15), color=AXIS, lw=0.9, zorder=0)
        ax.axvline(ORIGIN + pd.Timedelta(days=15), color=AXIS, lw=0.9, ls="--", zorder=0)


    def label_partitions(ax, y):
        for x, t in ((pd.Timestamp("2017-11-01"), "training"), (pd.Timestamp("2022-04-15"), "validation"),
                     (pd.Timestamp("2024-11-15"), "test"), (pd.Timestamp("2026-03-15"), "prosp.")):
            ax.text(x, y, t, ha="center", va="top", fontsize=8, color=MUTED, style="italic")


    df = pd.read_csv(CONFIG["DATA_PATH"], na_values=["Nan", "NaN", "nan"])
    df["date"] = pd.to_datetime(df.Year.astype(str) + "-" + df.Month.astype(str) + "-01")
    PROSP = observed_prospective()


    # ======================================================================== Fig 1 schematic
    def box(ax, x, y, w, h, txt, fc="white", ec=AXIS, fs=8.6, bold=False, color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", linespacing=1.25)


    def arr(ax, a, b, col=INK2, lw=1.2, ls="-", rad=0.0, ms=10):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


    def fig1():
        fig = plt.figure(figsize=(7.2, 6.9))
        ax = fig.add_axes([0, 0.34, 1, 0.66]); ax.set_xlim(0, 10); ax.set_ylim(0, 6.6); ax.axis("off")
        ax.text(0.05, 6.5, "(a) Open-system transmission model", fontsize=10.5, fontfamily="cmb10", va="top")
        # source regions
        ax.add_patch(FancyBboxPatch((0.1, 0.35), 2.35, 5.6, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#f4f3ef", ec=AXIS))
        ax.text(1.275, 5.72, "Source regions", ha="center", fontsize=8.6, fontfamily="cmb10")
        box(ax, 0.3, 4.25, 1.95, 1.05, "Incidence\n$Y_i(t)/N_i(t)$")
        box(ax, 0.3, 2.55, 1.95, 1.2, "Gravity weights\n$w_i \\propto P_i\\,d_i^{\\,-\\beta}$\n\n$N_{\\mathrm{comm},i}=N_{\\mathrm{comm}}\\,w_i$", fs=8.2)
        box(ax, 0.3, 0.75, 1.95, 1.25, "Infectious visitors\n$I_h^{\\mathrm{vis}}(t)$", fs=8.4)
        arr(ax, (1.275, 4.25), (1.275, 3.75)); arr(ax, (1.275, 2.55), (1.275, 2.0))
        # CMC
        ax.add_patch(FancyBboxPatch((2.85, 0.35), 7.05, 5.6, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#fbfbf9", ec=AXIS))
        ax.text(3.0, 5.72, "Colombo Municipal Council (CMC)", ha="left", fontsize=8.6, fontfamily="cmb10")
        xs = [3.25, 4.85, 6.45, 8.05]
        for x, t in zip(xs, ["$S_h$", "$E_h$", "$I_h$", "$R_h$"]):
            box(ax, x, 4.2, 1.15, 0.75, t, fs=10)
        arr(ax, (4.4, 4.575), (4.85, 4.575)); arr(ax, (6.0, 4.575), (6.45, 4.575)); arr(ax, (7.6, 4.575), (8.05, 4.575))
        ax.text(5.42, 5.12, "$\\sigma_h$", fontsize=8.5, ha="center"); ax.text(7.02, 5.12, "$\\gamma_h$", fontsize=8.5, ha="center")
        arr(ax, (8.6, 4.95), (3.85, 4.95), col=MUTED, rad=0.32, lw=1.0)
        ax.text(6.2, 5.48, "waning $\\omega_h$", fontsize=8, ha="center", color=MUTED)
        ax.text(2.97, 3.98, "births $B(t)$\ndeaths $\\mu_h$", fontsize=7.4, ha="left", va="top", color=MUTED)
        mx = [4.05, 5.65, 7.25]
        for x, t in zip(mx, ["$S_m$", "$E_m$", "$I_m$"]):
            box(ax, x, 1.0, 1.15, 0.75, t, fs=10, fc="#f6f6f3")
        arr(ax, (5.2, 1.375), (5.65, 1.375)); arr(ax, (6.8, 1.375), (7.25, 1.375))
        ax.text(5.42, 1.85, "$\\sigma_m(T)$", fontsize=8.2, ha="center")
        ax.text(6.25, 0.55, "recruitment $\\Lambda(t)$, carrying capacity $K(t)=m_0N_h(t)[1+2\\,e(t)]$", fontsize=7.6,
                ha="center", color=MUTED)
        # local loop
        arr(ax, (7.85, 1.75), (4.0, 4.2), col=ORANGE, lw=1.9, rad=-0.12)
        ax.text(5.05, 2.95, "$\\lambda_h=a\\,b_{mh}I_m/H$", fontsize=8.6, color=INK, ha="center",
                bbox=dict(fc="white", ec="none", pad=0.6))
        arr(ax, (7.0, 4.2), (4.6, 1.75), col=ORANGE, lw=1.3, ls="--", rad=-0.08)
        ax.text(8.55, 2.95, "$\\lambda_m=a\\,b_{hm}$\n$\\times(I_h+I_h^{\\mathrm{vis}})/H$", fontsize=8.2, ha="center")
        # channels
        arr(ax, (2.25, 4.775), (3.25, 4.775), col=BLUE, lw=2.2)
        ax.text(2.75, 5.02, "1", fontsize=8.5, color="white", ha="center", va="center", fontfamily="cmb10", bbox=dict(boxstyle="circle,pad=0.18", fc=BLUE, ec="none"))
        arr(ax, (2.25, 1.375), (4.05, 1.375), col=AQUA, lw=2.2)
        ax.text(3.1, 1.62, "2", fontsize=8.5, color="white", ha="center", va="center", fontfamily="cmb10", bbox=dict(boxstyle="circle,pad=0.18", fc=AQUA, ec="none"))
        ax.text(0.15, 0.08, "(1) direct exposure of residents, $\\lambda_{\\mathrm{imp}}=\\min\\{\\eta\\,\\Sigma_i\\, w_iY_i/N_i,\\;0.5\\}$;   "
                "(2) visitors infect CMC mosquitoes;   orange: local loop;   $H=N_h+\\phi N_{\\mathrm{comm}}$.",
                fontsize=7.6, color=INK2)
        # workflow
        ax2 = fig.add_axes([0, 0.02, 1, 0.31]); ax2.set_xlim(0, 10); ax2.set_ylim(0.6, 3.3); ax2.axis("off")
        ax2.text(0.05, 3.25, "(b) Analytical workflow", fontsize=10.5, fontfamily="cmb10", va="top")
        steps = [("Data\n2015–2025\ncases, climate,\nregional incidence,\nPI/CI", 0.1),
                 ("Entomology\nreconstruction\n(2015–2022)\n1,000 draws", 2.05),
                 ("Mechanistic\nMAP fit\n68 training months\nmulti-start,\nprofiles", 4.0),
                 ("Residual learner\n$\\log(1+Y)-\\log(1+\\hat\\mu)$\nrecursive,\nno look-ahead", 5.95),
                 ("Evaluation\ntest, prospective,\nrolling origins,\nconformal\nintervals", 7.9)]
        for t, x in steps:
            box(ax2, x, 1.15, 1.75, 1.6, t, fs=7.9)
        for x in (1.85, 3.8, 5.75, 7.7):
            arr(ax2, (x, 1.95), (x + 0.2, 1.95))
        ax2.text(5.0, 0.8, "Mechanistic outputs also give exposure composition, local reproduction number and intervention scenarios",
                 ha="center", fontsize=7.8, color=INK2)
        _pf_save(fig, "fig1_model_workflow")


    # ======================================================================== Fig 2 inputs
    def fig2():
        rec = pd.read_csv(REV + "entomology/entomology_reconstruction_summary.csv", parse_dates=["date"])
        fig, axs = plt.subplots(4, 2, figsize=(7.2, 8.0), sharex=True)
        d = df.date
        ax = axs[0, 0]
        ax.plot(d, df.Dengue, color=INK, lw=1.2); ax.plot(PROSP.date, PROSP.observed, color=INK, lw=1.2, ls=(0, (2, 1)))
        ax.set_title("(a) CMC dengue cases"); ax.set_ylabel("cases / month")
        ax = axs[0, 1]
        for i, (lab, c, ls) in enumerate((("Area 1", BLUE, "-"), ("Area 2", ORANGE, "--"), ("Area 3", AQUA, ":")), 1):
            ax.plot(d, 1e5 * df[f"Dengue_Area_{i}"] / df[f"Pop_Area_{i}"], color=c, ls=ls, lw=1.2, label=lab)
        ax.plot(d, 1e5 * df.Dengue / df.Pop_CMC, color=INK, lw=1.0, label="CMC")
        ax.set_title("(b) Incidence, CMC and source regions"); ax.set_ylabel("per 100,000 / month"); ax.legend(ncol=2, fontsize=7.5, loc="upper right")
        axs[1, 0].plot(d, df.Tem, color=INK, lw=1.1); axs[1, 0].set_title("(c) Mean temperature"); axs[1, 0].set_ylabel("$^{\\circ}$C")
        axs[1, 1].bar(d, df.RainFall, width=22, color=BLUE); axs[1, 1].set_title("(d) Rainfall"); axs[1, 1].set_ylabel("mm / month")
        axs[2, 0].plot(d, df.RelHumid, color=INK, lw=1.1); axs[2, 0].set_title("(e) Relative humidity"); axs[2, 0].set_ylabel("%")
        axs[2, 1].bar(d, df.RainDays, width=22, color=BLUE); axs[2, 1].set_title("(f) Rain days"); axs[2, 1].set_ylabel("days / month")
        for j, (nm, ttl) in enumerate((("PI", "(g) Premise index"), ("CI", "(h) Container index"))):
            ax = axs[3, j]
            miss = rec[f"{nm}_observed"].isna()
            ax.fill_between(rec.date[miss], rec[f"{nm}_recon_p2.5"][miss], rec[f"{nm}_recon_p97.5"][miss], color=MUTED, alpha=0.25, lw=0,
                            label="95% predictive band")
            ax.plot(rec.date[miss], rec[f"{nm}_supplied"][miss], color=INK2, lw=1.0, label="reconstruction (analysis input)")
            ax.plot(rec.date, rec[f"{nm}_observed"], color=ORANGE, lw=1.3, label="observed")
            ax.set_title(ttl); ax.set_ylabel("%"); ax.set_ylim(0, 25)
            if j == 0:
                ax.legend(fontsize=7.2, loc="upper left")
        for ax in axs.flat:
            _pf_month_axis(ax)
            ax.axvspan(pd.Timestamp("2015-01-01"), TR_END, color="#eef4fc", lw=0, zorder=0)
        fig.align_ylabels(axs[:, 0]); fig.align_ylabels(axs[:, 1])
        fig.tight_layout(h_pad=0.6)
        _pf_save(fig, "fig2_input_data")


    # ======================================================================== Fig 3 identifiability
    def fig3():
        P = pd.read_csv(REV + "D_profiles_all.csv")
        conv = pd.read_csv(REV + "A_convergence_revised_model.csv")
        names = [("eta", "$\\eta$ (importation coupling)"), ("m0", "$m_0$ (mosquitoes per resident)"),
                 ("psi", "$\\psi$ (reporting scale)"), ("omega_h", "$\\omega_h$ (waning, month$^{-1}$)"),
                 ("k", "$k$ (NB dispersion)"), ("gamma_h", "$\\gamma_h$, effective model"), ("sigma_h", "$\\sigma_h$, effective model")]
        fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.2))
        for ax, (p, ttl) in zip(axs.flat, names):
            sub = P[P.parameter == p]
            if p in ("gamma_h", "sigma_h"):
                sub = sub[sub.model == "effective"]
            else:
                sub = sub[sub.model.isna()]
            for up, col, ls, lab in ((True, BLUE, "-", "MAP (with priors)"), (False, ORANGE, "--", "likelihood only")):
                s = sub[sub.use_prior == up].sort_values("value")
                if len(s):
                    ref = min(s.J_ref.iloc[0], s.objective.min())
                    ax.plot(s.value, np.minimum(s.objective - ref, 12), color=col, ls=ls, marker="o", ms=2.3, lw=1.2, label=lab)
            ax.axhline(1.92, color=MUTED, lw=0.8, ls=":")
            ax.set_xscale("log"); ax.set_ylim(-0.3, 12.3); ax.set_yticks([0, 4, 8, 12]); ax.set_title(ttl, fontsize=8.6)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if p == "gamma_h":
                ax.axvline(6.0, color=INK2, lw=0.8, ls="--"); ax.text(6.6, 4.0, "5 d", fontsize=7.5, color=INK2)
                ax.axvline(30 / 37.4, color=INK2, lw=0.8, ls="--"); ax.text(0.84, 9.5, "37 d", fontsize=7.5, color=INK2)
        for ax in axs[:, 0]:
            ax.set_ylabel("$\\Delta$ objective")
        h, l = axs[0, 0].get_legend_handles_labels()
        h.append(matplotlib.lines.Line2D([], [], color=MUTED, lw=0.8, ls=":")); l.append("95% threshold ($\\chi^2_{1,0.95}/2=1.92$)")
        fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04), fontsize=8)
        ax = axs[1, 3]
        ax.loglog(conv.step_days, conv.max_rel_error, color=VIOLET, marker="o", ms=3, label="max")
        ax.loglog(conv.step_days, conv.mean_rel_error, color=VIOLET, ls="--", marker="s", ms=3, label="mean")
        ax.axvline(0.25, color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel("step (days)"); ax.set_title("Error vs LSODA", fontsize=8.6); ax.legend(fontsize=7)
        fig.tight_layout(w_pad=0.6, h_pad=0.8)
        _pf_save(fig, "fig3_identifiability")


    # ======================================================================== Fig 4 predictions
    def fig4():
        H = pd.read_csv(OUT + "predictions_history.csv", parse_dates=["date"])
        F = pd.read_csv(OUT + "predictions_prospective.csv", parse_dates=["date"])
        hz = pd.read_csv(OUT + "table_forecast_horizons.csv")
        te = H.date > VA_END
        hyb = np.where(te, H.hyb_test, H.hyb_val); pur = np.where(te, H.pure_test, H.pure_val)
        fig = plt.figure(figsize=(7.4, 7.0))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.55, wspace=0.28)
        ax = fig.add_subplot(gs[0, :])
        ax.plot(H.date, H.observed, color=INK, lw=1.5, label="observed", zorder=5)
        ax.plot(PROSP.date, PROSP.observed, color=INK, lw=1.5, zorder=5); ax.scatter(PROSP.date, PROSP.observed, color=INK, s=8, zorder=6)
        ax.plot(H.date, H.mech, color=BLUE, ls="--", lw=1.1, label="mechanistic")
        ax.plot(H.date, hyb, color=ORANGE, lw=1.3, label="hybrid")
        ax.plot(H.date, pur, color=AQUA, ls=":", lw=1.4, label="pure ML")
        for c, k, ls in (("mech", BLUE, "--"), ("hyb", ORANGE, "-"), ("pure", AQUA, ":")):
            ax.plot(F.date, F[c], color=k, ls=ls, lw=1.3)
        shade_partitions(ax); ax.set_ylim(0, 3600); label_partitions(ax, 3550)
        ax.set_ylabel("cases / month"); ax.set_title("(a) Observed and predicted monthly cases", pad=14)
        ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 0.98), fontsize=8); _pf_month_axis(ax)
        ax = fig.add_subplot(gs[1, :])
        hist = H[H.date >= "2024-01-01"]
        Rc = pd.read_csv(PP + "prospective_intervals_recalibrated.csv", parse_dates=["date"])
        ax.fill_between(Rc.date, Rc["Hybrid_lo90"], Rc["Hybrid_hi90"], color=ORANGE, alpha=0.13, lw=0, label="hybrid 90% interval")
        ax.fill_between(Rc.date, Rc["Hybrid_lo50"], Rc["Hybrid_hi50"], color=ORANGE, alpha=0.28, lw=0, label="hybrid 50% interval")
        ax.plot(hist.date, hist.observed, color=INK, lw=1.3)
        ax.plot(PROSP.date, PROSP.observed, color=INK, lw=1.3, marker="o", ms=3, label="observed")
        ax.plot(hist.date, hist.hyb_test, color=ORANGE, lw=1.1, alpha=0.6)
        for c, k, ls, lab in (("mech", BLUE, "--", "mechanistic"), ("hyb", ORANGE, "-", "hybrid"), ("pure", AQUA, ":", "pure ML")):
            ax.plot(F.date, F[c], color=k, ls=ls, lw=1.4, label=lab)
        ax.axvline(ORIGIN + pd.Timedelta(days=15), color=AXIS, ls="--", lw=0.9)
        ax.set_ylabel("cases / month"); ax.set_title("(b) Test period and forecast from the October 2025 origin")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.grid(axis="x", visible=False); ax.set_ylim(0, 1700); ax.legend(ncol=3, fontsize=7.5, loc="upper left")
        for j, (cov, ttl) in enumerate((("observed", "(c) Observed covariates after origin"),
                                        ("climatology", "(d) Climatological covariates (ex ante)"))):
            ax = fig.add_subplot(gs[2, j])
            for m in ("Mechanistic", "Hybrid", "Pure ML"):
                g = hz[(hz.covariates == cov) & (hz.model == m)].sort_values("h")
                ax.plot(g.h, g.RMSE, color=MC[m], ls=MLS[m], marker="o", ms=3, label=m)
            ax.set_xlabel("forecast horizon (months)"); ax.set_xticks(range(1, 13, 2)); ax.set_ylim(0, 400)
            ax.set_title(ttl)
            if j == 0:
                ax.set_ylabel("RMSE (cases)"); ax.legend(fontsize=7.5)
        _pf_save(fig, "fig4_predictions")


    # ======================================================================== Fig 5 exposure, R_loc, growth
    def fig5():
        R = pd.read_csv(PP + "rloc_timeseries.csv", parse_dates=["date"])
        pp = json.load(open(PP + "postproc.json"))
        psi = pd.read_csv(OUT + "table_parameters_primary.csv").set_index("parameter").loc["psi", "estimate"]
        R = R[R.date >= "2016-01-01"]
        new = R.mu / psi; loc = R.frac_local * new; imp = new - loc
        fig = plt.figure(figsize=(7.4, 6.2))
        gs = fig.add_gridspec(3, 3, hspace=0.6, wspace=0.45, height_ratios=[1, 1, 1])
        ax = fig.add_subplot(gs[0, :2])
        ax.plot(R.date, imp, color=BLUE, lw=1.3, label="imported (regionally coupled)")
        ax.plot(R.date, loc, color=ORANGE, lw=1.3, label="local (mosquito-borne)")
        ax.set_yscale("log"); ax.set_ylabel("new infections / month"); ax.set_title("(a) Modelled new infections by source")
        ax.set_ylim(8, 3e5); ax.legend(fontsize=7.6, loc="lower center", ncol=2); _pf_month_axis(ax)
        ax = fig.add_subplot(gs[1, :2])
        ax.plot(R.date, R.frac_local, color=ORANGE, lw=1.3)
        ax.axhline(pp["local_share"], color=MUTED, ls="--", lw=0.9)
        ax.text(pd.Timestamp("2016-03-01"), pp["local_share"] + 0.03, f"period share {pp['local_share']:.2f}", fontsize=7.6, color=INK2)
        ax.set_ylim(0, 0.6); ax.set_ylabel("fraction"); ax.set_title("(b) Local fraction of new exposure, $q_{\\mathrm{loc}}(t)$"); _pf_month_axis(ax)
        ax = fig.add_subplot(gs[2, :2])
        ax.plot(R.date, R.R_loc, color=VIOLET, lw=1.3)
        ax.axhline(1, color=INK2, lw=0.9, ls="--"); ax.text(pd.Timestamp("2016-03-01"), 1.03, "threshold $\\mathcal{R}_{\\mathrm{loc}}=1$", fontsize=7.6, color=INK2)
        ax.set_ylim(0, 1.2); ax.set_ylabel("$\\mathcal{R}_{\\mathrm{loc}}(t)$"); ax.set_title("(c) Local (city-only) reproduction number"); _pf_month_axis(ax)
        ax = fig.add_subplot(gs[:, 2])
        ga = pp["growth_accounting"]
        keys = [("importation_pressure", "importation\npressure", BLUE), ("local_pressure", "local\npressure", ORANGE),
                ("susceptible_depletion", "susceptible\ndepletion", MUTED), ("residual", "residual", AXIS)]
        vals = [100 * ga[k] for k, _, _ in keys]
        ax.barh(range(4), vals, color=[c for _, _, c in keys], height=0.32); ax.set_ylim(3.6, -0.6)
        for i, v in enumerate(vals):
            ax.text(max(v, 0) + 2, i, f"{v:.0f}%", va="center", fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l, _ in keys], fontsize=8)
        ax.set_xlim(-5, 110); ax.set_xlabel("share of variance of\nmonthly log growth (%)"); ax.grid(axis="y", visible=False)
        ax.set_title("(d) Growth accounting")
        _pf_save(fig, "fig5_exposure_amplification")


    # ======================================================================== Fig 6 interventions
    SHORT = {"Anti-larval control (CMC)": "anti-larval (CMC)", "Adult mosquito control (CMC)": "adult control (CMC)",
             "Personal protection (CMC)": "personal protection (CMC)",
             "Isolation / source control (CMC + source regions)": "isolation/source control (regional)",
             "Susceptibility reduction / vaccination (CMC + source regions)": "susceptibility reduction (regional)"}
    ICOL = {"Anti-larval control (CMC)": AQUA, "Adult mosquito control (CMC)": YELLOW, "Personal protection (CMC)": PINK,
            "Isolation / source control (CMC + source regions)": BLUE, "Susceptibility reduction / vaccination (CMC + source regions)": VIOLET}
    ILS = {"Anti-larval control (CMC)": ":", "Adult mosquito control (CMC)": "-.", "Personal protection (CMC)": (0, (5, 1, 1, 1)),
           "Isolation / source control (CMC + source regions)": "--", "Susceptibility reduction / vaccination (CMC + source regions)": "-"}


    def fig6():
        T = pd.read_csv(OUT + "intervention_trajectories.csv", parse_dates=["date"])
        T = T[T.date >= "2025-11-01"]
        G = pd.read_csv(OUT + "table_interventions_intensity_grid_and_rampup.csv")
        U = pd.read_csv(REV + "I_intervention_parameter_uncertainty.csv")
        fig = plt.figure(figsize=(7.4, 6.4))
        gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.32)
        ax = fig.add_subplot(gs[0, :])
        ax.plot(T.date, T.baseline, color=INK, lw=1.8, label="no intervention")
        for k in SHORT:
            ax.plot(T.date, T[f"{k} | 80%"], color=ICOL[k], ls=ILS[k], lw=1.5, label=SHORT[k])
        ax.plot(PROSP.date, PROSP.observed, "o", color=INK, mfc="white", ms=4, label="observed")
        ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%y"))
        ax.grid(axis="x", visible=False); ax.set_ylabel("mechanistic cases / month"); ax.set_ylim(0, None)
        ax.set_title("(a) November 2025–October 2026, 80% intensity"); ax.legend(fontsize=7.3, ncol=2, loc="upper left")
        ax = fig.add_subplot(gs[1, 0])
        for k in SHORT:
            for ramp, mk, alpha in ((0, "o", 1.0), (6, "s", 0.55)):
                g = G[(G.intervention == k) & (G.ramp_months == ramp)].sort_values("level")
                ax.plot(100 * g.level, g["reduction_%"], color=ICOL[k], ls=ILS[k] if ramp == 0 else ":", marker=mk, ms=2.8, alpha=alpha)
        ax.set_xlabel("intensity (%)"); ax.set_ylabel("cumulative reduction (%)"); ax.set_ylim(0, 100)
        ax.set_title("(b) Dose–response (open: 6-month ramp)", fontsize=9.3)
        ax = fig.add_subplot(gs[1, 1])
        for j, k in enumerate(SHORT):
            for lev, dx, mk in ((0.4, -0.13, "o"), (0.8, 0.13, "s")):
                r = U[(U.intervention == k) & (U.level == lev)].iloc[0]
                ax.errorbar(r["50%"], j + dx, xerr=[[r["50%"] - r["2.5%"]], [r["97.5%"] - r["50%"]]], fmt=mk, color=ICOL[k],
                            ms=4, capsize=2, lw=1.1, mfc="white" if lev == 0.4 else ICOL[k])
        ax.set_yticks(range(5)); ax.set_yticklabels([SHORT[k].replace(" (", "\n(") for k in SHORT], fontsize=7.4)
        ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("cumulative reduction (%)"); ax.grid(axis="y", visible=False)
        ax.set_title("(c) 300 parameter draws (open: 40%)", fontsize=9.3)
        _pf_save(fig, "fig6_interventions")


    # ======================================================================== supplementary figures
    def figS_premise():
        cats = ["Construction sites", "Schools", "Government institutions", "Religious places", "Private institutions",
                "Open/bare land", "Commercial sites", "Houses"]
        pos = [82.3, 77.8, 71.9, 63.4, 45.7, 33.7, 19.6, 5.4]; n = [62, 167, 306, 112, 46, 178, 260, 26144]
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        ax.barh(range(8), pos, color=BLUE, height=0.62)
        for i, (p, k) in enumerate(zip(pos, n)):
            ax.text(p + 1.2, i, f"{p:.1f}%  (n = {k:,})", va="center", fontsize=8)
        ax.set_yticks(range(8)); ax.set_yticklabels(cats); ax.invert_yaxis(); ax.set_xlim(0, 105)
        ax.set_xlabel("inspected premises positive for Aedes larvae or pupae (%)"); ax.grid(axis="y", visible=False)
        _pf_save(fig, "figS1_premise_positivity", True)


    def figS_entomology():
        rec = pd.read_csv(REV + "entomology/entomology_reconstruction_summary.csv", parse_dates=["date"])
        ho = pd.read_csv(REV + "entomology/entomology_temporal_holdout.csv")
        fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True)
        for ax, nm, ttl in ((axs[0], "PI", "(a) Premise index"), (axs[1], "CI", "(b) Container index")):
            ax.fill_between(rec.date, rec[f"{nm}_recon_p2.5"], rec[f"{nm}_recon_p97.5"], color=MUTED, alpha=0.22, lw=0, label="95% band (1,000 draws)")
            ax.plot(rec.date, rec[f"{nm}_recon_mean"], color=INK2, lw=1.0, label="reconstruction mean")
            ax.plot(rec.date, rec[f"{nm}_observed"], color=ORANGE, lw=1.3, marker="o", ms=2, label="observed")
            r = ho[ho["index"] == nm].iloc[0]
            ax.set_title(f"{ttl}; hold-out January to October 2025: $R^2={r.holdout_R2:.2f}$, 95% coverage {r.coverage_95*100:.0f}%")
            ax.set_ylabel("%"); _pf_month_axis(ax)
        axs[0].legend(fontsize=7.5, ncol=3, loc="upper left")
        fig.tight_layout()
        _pf_save(fig, "figS2_entomology_reconstruction", True)


    def figS_convergence():
        A = pd.read_csv(REV + "A_convergence_submitted_model.csv")
        A1 = A[A.n_sub_per_month < 120]
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
        ax = axs[0]
        ax.loglog(A1.n_sub_per_month, A1.max_abs_rel_dev_vs_120, color=VIOLET, marker="o", ms=3, label="max")
        ax.loglog(A1.n_sub_per_month, A1.mean_abs_rel_dev_vs_120, color=VIOLET, ls="--", marker="s", ms=3, label="mean")
        ax.set_xlabel("explicit-Euler sub-steps per month"); ax.set_ylabel("relative deviation vs 120 steps")
        ax.set_title("(a) Submitted model: step dependence"); ax.legend(fontsize=7.5)
        ax = axs[1]
        ax.bar(range(len(A)), A.truncation_events, color=MUTED)
        ax.set_xticks(range(len(A))); ax.set_xticklabels(A.n_sub_per_month); ax.set_xlabel("sub-steps per month")
        ax.set_ylabel("negative-state truncations"); ax.set_title("(b) Truncation events"); ax.grid(axis="x", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS3_convergence_submitted", True)


    def figS_multistart():
        fig, ax = plt.subplots(figsize=(5.0, 2.8))
        for nm, c, lab in (("primary", ORANGE, "primary model"), ("effective", BLUE, "effective-rate variant")):
            t = pd.read_csv(OUT + f"table_multistart_{nm}.csv")
            d = np.sort((t.objective - t.objective.min()).to_numpy()) + 1e-6
            ax.semilogy(np.arange(1, len(d) + 1), d, color=c, marker="o", ms=3, label=lab)
        ax.set_xlabel("start (sorted by objective)"); ax.set_ylabel("objective minus best $(+10^{-6})$"); ax.set_xticks([1, 5, 10, 15, 20]); ax.legend(fontsize=7.5)
        fig.tight_layout(); _pf_save(fig, "figS4_multistart", True)


    def figS_ablation():
        H = pd.read_csv(REV + "H_ablation.csv")
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        y = np.arange(len(H))
        for k, (c, mk, lab, col) in enumerate((("R2_test", "o", "test, observed covariates", ORANGE),
                                               ("R2_test_exante", "s", "test, climatological covariates", BLUE),
                                               ("R2_prosp", "^", "prospective", AQUA), ("R2_combined", "D", "test + prospective", VIOLET))):
            ax.plot(H[c].clip(lower=-2.2), y + (k - 1.5) * 0.17, mk, color=col, ms=4, label=lab)
        ax.set_yticks(y); ax.set_yticklabels([v.replace("PURE ML", "pure ML") for v in H.variant], fontsize=7.6); ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel("predictive R$^2$ (values below $-2.2$ shown at $-2.2$)")
        ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2); ax.grid(axis="y", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS5_ablation", True)


    def figS_cv():
        cv = pd.read_csv(OUT + "table_timeseries_cv.csv")
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        for fs, mk in (("full", "o"), ("reduced", "s")):
            g = cv[cv.feature_set == fs]
            ax.scatter(g.cv_logRMSE_pure, g.cv_logRMSE_hybrid, marker=mk, s=22, color=ORANGE if fs == "full" else VIOLET,
                       label=f"{fs} feature set")
        lo, hi = 0.4, 0.8
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("pure ML, CV log-RMSE"); ax.set_ylabel("hybrid, CV log-RMSE"); ax.legend(fontsize=7.5)
        ax.set_title("24 learner settings; points below the line favour the hybrid", fontsize=9)
        fig.tight_layout(); _pf_save(fig, "figS6_timeseries_cv", True)


    def figS_mobility():
        Fm = pd.read_csv(REV + "F_mobility_sensitivity.csv")
        fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.4), sharey=True)
        y = np.arange(len(Fm))
        axs[0].plot(Fm.eta, y, "o", color=BLUE, ms=4); axs[0].set_xlabel("$\\hat\\eta$"); axs[0].set_xlim(0, 110)
        axs[0].set_yticks(y); axs[0].set_yticklabels(Fm.variant, fontsize=7.4); axs[0].invert_yaxis()
        for c, col, lab in (("R2_combined_hybrid", ORANGE, "hybrid"), ("R2_combined_pure", AQUA, "pure ML")):
            axs[1].plot(Fm[c], y, "o", color=col, ms=4, label=lab)
        axs[1].set_xlabel("$R^2$, test + prospective"); axs[1].legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        for c, col, lab in (("red_vax_src_80", VIOLET, "susceptibility red. 80%"), ("red_iso_src_80", BLUE, "source control 80%"),
                            ("red_adult_80", YELLOW, "adult control 80%")):
            axs[2].plot(Fm[c], y, "o", color=col, ms=4, label=lab)
        axs[2].set_xlabel("reduction (%)"); axs[2].set_xlim(0, 100); axs[2].legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1)
        for ax in axs:
            ax.grid(axis="y", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS7_mobility_sensitivity", True)


    def figS_entoprop():
        G = pd.read_csv(REV + "G_entomology_propagation.csv")
        dr = G[G.variant.str.startswith("reconstruction draw")]
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
        for ax, cols, ttl in ((axs[0], ["R2_test_mech", "R2_test_hybrid", "R2_test_pure"], "(a) Test period"),
                              (axs[1], ["R2_combined_mech", "R2_combined_hybrid", "R2_combined_pure"], "(b) Test + prospective")):
            for j, (c, m) in enumerate(zip(cols, ["Mechanistic", "Hybrid", "Pure ML"])):
                v = dr[c].to_numpy()
                ax.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-0.12, 0.12, len(v)), v, s=9, color=MC[m], alpha=0.75)
                ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color=INK, lw=1.4)
                ax.plot(j + 0.33, G[c].iloc[0], marker="*", color=INK, ms=7)
            ax.set_xticks(range(3)); ax.set_xticklabels(["mechanistic", "hybrid", "pure ML"]); ax.axhline(0, color=MUTED, lw=0.8)
            ax.set_ylabel("predictive R$^2$"); ax.set_title(ttl); ax.grid(axis="x", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS8_entomology_propagation", True)


    def figS_coverage():
        C = pd.read_csv(OUT + "table_interval_coverage.csv")
        C = C[(C.evaluation == "test, rolling origins (ex ante)") & (C.h_band != "1-12") & C.model.isin(["Mechanistic", "Hybrid", "Pure ML"])]
        fig, ax = plt.subplots(figsize=(6.0, 2.9))
        bands = ["1-3", "4-6", "7-12"]
        for j, m in enumerate(["Mechanistic", "Hybrid", "Pure ML"]):
            for lev, mk in ((0.5, "o"), (0.9, "s")):
                g = C[(C.model == m) & (C.nominal == lev)].set_index("h_band").reindex(bands)
                ax.plot(np.arange(3) + (j - 1) * 0.18, g.empirical_coverage, mk, color=MC[m], ms=5,
                        mfc="white" if lev == 0.5 else MC[m], label=f"{m}, {int(lev * 100)}%")
        ax.axhline(0.9, color=MUTED, ls="--", lw=0.8); ax.axhline(0.5, color=MUTED, ls=":", lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["1–3", "4–6", "7–12"]); ax.set_xlabel("horizon band (months)")
        ax.set_ylabel("empirical coverage"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6.8, ncol=3, loc="lower left")
        ax.grid(axis="x", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS9_interval_coverage", True)


    def figS_importance():
        gh = pd.read_csv(OUT + "feature_importance_by_group_hybrid.csv", index_col=0)["gain"]
        gp = pd.read_csv(OUT + "feature_importance_by_group_pure.csv", index_col=0)["gain"]
        groups = [g for g in ["lagged_residuals", "climate", "entomology", "mechanistic", "mobility", "lagged_cases", "season"]]
        fig, ax = plt.subplots(figsize=(6.0, 2.8))
        y = np.arange(len(groups))
        ax.barh(y - 0.18, [gh.get(g, 0) for g in groups], height=0.34, color=ORANGE, label="hybrid residual learner")
        ax.barh(y + 0.18, [gp.get(g, 0) for g in groups], height=0.34, color=AQUA, label="pure ML")
        ax.set_yticks(y); ax.set_yticklabels([g.replace("_", " ") for g in groups]); ax.invert_yaxis()
        ax.set_xlabel("share of impurity-based importance"); ax.legend(fontsize=7.5); ax.grid(axis="y", visible=False)
        fig.tight_layout(); _pf_save(fig, "figS10_feature_importance", True)


    def figS_scatter():
        H = pd.read_csv(OUT + "predictions_history.csv", parse_dates=["date"])
        F = pd.read_csv(OUT + "predictions_prospective.csv", parse_dates=["date"]).dropna(subset=["observed"])
        te = H[H.date > VA_END]
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
        for ax, (m, c1, c2) in zip(axs, (("Mechanistic", "mech", "mech"), ("Hybrid", "hyb_test", "hyb"), ("Pure ML", "pure_test", "pure"))):
            ax.scatter(te.observed, te[c1], s=14, color=MC[m], label="test")
            ax.scatter(F.observed, F[c2], s=16, facecolor="white", edgecolor=MC[m], label="prospective")
            ax.plot([0, 1300], [0, 1300], color=MUTED, ls="--", lw=0.8)
            ax.set_title(m); ax.set_xlabel("observed")
        axs[0].set_ylabel("predicted"); axs[0].legend(fontsize=7.3)
        fig.tight_layout(); _pf_save(fig, "figS11_heldout_scatter", True)


    def figS_growth():
        A = pd.read_csv(PP + "growth_accounting.csv", parse_dates=["date"])
        fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True)
        axs[0].plot(A.date, A.g, color=INK, lw=1.1); axs[0].axhline(0, color=MUTED, lw=0.7)
        axs[0].set_ylabel("$\\Delta\\log E^{\\mathrm{new}}$"); axs[0].set_title("(a) Monthly log growth of modelled new infections")
        axs[1].plot(A.date, A.C_imp, color=BLUE, lw=1.1, label="importation pressure")
        axs[1].plot(A.date, A.C_loc, color=ORANGE, lw=1.1, label="local pressure")
        axs[1].plot(A.date, A.C_S, color=MUTED, lw=1.0, label="susceptible depletion")
        axs[1].axhline(0, color=MUTED, lw=0.7); axs[1].set_ylabel("contribution"); axs[1].legend(fontsize=7.5, ncol=3, loc="upper left")
        axs[1].set_title("(b) Contributions to modelled growth")
        for ax in axs:
            _pf_month_axis(ax)
        fig.tight_layout(); _pf_save(fig, "figS12_growth_accounting", True)



    with plt.rc_context():
        matplotlib.style.use("default")          # start from matplotlib defaults, not the analysis style
        plt.rcParams.update(_rc)
        for f in (fig1, fig2, fig3, fig4, fig5, fig6, figS_premise, figS_entomology, figS_convergence,
                  figS_multistart, figS_ablation, figS_cv, figS_mobility, figS_entoprop, figS_coverage,
                  figS_importance, figS_scatter, figS_growth):
            f()
            log(f"   figure {f.__name__} written")




# ==========================================================================
# ADDITIVE REPORTING ONLY: all analyses, parameters and predictions unchanged.
# MAP objective = NB negative log likelihood + prior penalty; the optimizer
# operates on transformed coordinates. Profile uncertainty is approximate.
# ==========================================================================
def add_manuscript_diagnostics(paper_dir):
    import shutil, hashlib, re
    paper_dir = Path(paper_dir)
    out = Path(CONFIG["OUT_DIR"])
    rev = out / "revision"
    sf = paper_dir / "supp_figures"
    sf.mkdir(exist_ok=True, parents=True)
    tabdir = paper_dir / "tables"
    tabdir.mkdir(exist_ok=True, parents=True)
    src = paper_dir.parent / "author_supplied_figures"
    require = [out / "table_parameters_primary.csv", rev / "D_profile_summary.csv",
               rev / "D_profiles_all.csv", out / "table_multistart_primary.csv"]
    missing_outputs = [str(f) for f in require if not f.is_file()]
    if missing_outputs:
        raise FileNotFoundError("Run the full analysis before creating supplementary parameter figures. Missing: " + str(missing_outputs))

    P = pd.read_csv(require[0]); D = pd.read_csv(require[1]); G = pd.read_csv(require[2]); M = pd.read_csv(require[3])
    names = ["eta", "m0", "psi", "omega_h", "k"]
    symbols = {"eta":r"$\eta$", "m0":r"$m_0$", "psi":r"$\psi$", "omega_h":r"$\omega_h$", "k":r"$k$"}
    fmt = lambda x: "--" if pd.isna(x) else "%.4g" % float(x)
    pairs = lambda a,b: ("%s--%s"%(fmt(a), fmt(b))).replace("--",r"--")
    rows=[]; checks=[]
    for name in names:
        rr = P.loc[P.parameter.eq(name)]
        if len(rr)!=1: raise ValueError("Expected exactly one estimate for " + name)
        r=rr.iloc[0]
        mp=D.loc[(D.parameter==name)&(D.objective=="MAP (with priors)")]
        lp=D.loc[(D.parameter==name)&(D.objective=="likelihood only")]
        if len(mp)!=1 or len(lp)!=1: raise ValueError("Missing profile summary for " + name)
        mp=mp.iloc[0]; lp=lp.iloc[0]
        flag=[]
        if r.laplace_lo95 < r.bound_lo or r.laplace_hi95 > r.bound_hi:
            flag.append("Laplace exceeds bound")
        if any(pd.isna(z) for z in [mp.profile_lo95,mp.profile_hi95,lp.profile_lo95,lp.profile_hi95]):
            flag.append("Profile endpoint unresolved")
        checks.append(dict(parameter=name, estimate=r.estimate, lower_bound=r.bound_lo, upper_bound=r.bound_hi,
                           laplace_lo=r.laplace_lo95, laplace_hi=r.laplace_hi95,
                           map_lo=mp.profile_lo95,map_hi=mp.profile_hi95,
                           ml_lo=lp.profile_lo95,ml_hi=lp.profile_hi95,
                           warning="; ".join(flag) or "No interval flags"))
        rows.append(" & ".join([symbols[name],fmt(r.estimate), pairs(r.bound_lo,r.bound_hi),
                                pairs(r.laplace_lo95,r.laplace_hi95), pairs(mp.profile_lo95,mp.profile_hi95),
                                pairs(lp.profile_lo95,lp.profile_hi95)])+r" \\")
    pd.DataFrame(checks).to_csv(out / "parameter_interval_bounds_audit.csv",index=False)
    (tabdir / "tabS_bounds_all_intervals.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")

    # Show cost function minimization from actual iterations (if available),
    # plus the final objective from every independent initialization.
    fig, axes=plt.subplots(1,2,figsize=(12.0,4.3))
    tracepath=out / "optimization_MAP_trace.csv"
    if tracepath.is_file():
        T=pd.read_csv(tracepath)
        axes[0].plot(np.arange(len(T)),T.objective,linewidth=1.4,marker='.',markersize=2)
        axes[0].axhline(M.objective.min(),linestyle='--',color='0.5',label='Best of all starts')
        axes[0].set_xlabel("Optimizer iteration (first start; includes polishing)")
        axes[0].set_ylabel("MAP objective J")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(.5,.5,"Trace not available from old run;\nrerun to capture optimization steps",ha='center',va='center',transform=axes[0].transAxes)
        axes[0].set_xticks([]);axes[0].set_yticks([])
    axes[0].set_title("Penalized cost minimization")
    axes[1].scatter(M["start"], M["objective"],s=28)
    axes[1].axhline(M.objective.min(),linestyle='--',color='0.5')
    axes[1].set_xlabel("Independent initialization")
    axes[1].set_ylabel("Final MAP objective J")
    axes[1].set_title("Multi-start convergence")
    fig.suptitle(r"$J=-\log L_{\rm NB}+\frac{1}{2}\sum_j[(z_j-\mu_j)/s_j]^2$",fontsize=11)
    fig.tight_layout(); fig.savefig(sf / "figS_extra_MAP_cost.png",dpi=180,bbox_inches='tight');_spyder_show(fig);plt.close(fig)

    # Dedicated MAP profile and likelihood-only profile plots, with 95% threshold;
    # no confidence limits are manufactured when the profile lacks crossings.
    for with_prior,filename,label in [(True,"figS_extra_MAP_profiles.png","MAP (with priors)"),
                                       (False,"figS_extra_likelihood_profiles.png","Likelihood only (no priors)")]:
        fig, axs=plt.subplots(2,3,figsize=(12,7.8))
        for ax,name in zip(axs.flat,names):
            d=G.loc[(G.parameter==name)&(G.use_prior==with_prior)].sort_values('value')
            if len(d):
                delta=d.objective.to_numpy()-d.J_ref.iloc[0]
                ax.plot(d.value,delta,'o-',ms=3)
                ax.axhline(1.920729,ls='--',color='0.5',label=r'95% $\Delta J$ = 1.92')
                chosen=D.loc[(D.parameter==name)&(D.objective==label)]
                if len(chosen):
                    selected=chosen.iloc[0]
                    ax.axvline(selected.estimate,linestyle=':',color='0.4')
                    for edge in [selected.profile_lo95,selected.profile_hi95]:
                        if pd.notna(edge):ax.axvline(edge,color='0.7',ls='-.',lw=1)
                ax.set_xscale('log')
            ax.set_title(symbols[name]);ax.set_xlabel('Parameter value')
            ax.set_ylabel(r'$\Delta J$')
        axs.flat[-1].axis('off')
        fig.suptitle(label+' parameter profiles',fontsize=13)
        fig.tight_layout();fig.savefig(sf/filename,dpi=180,bbox_inches='tight');_spyder_show(fig);plt.close(fig)

    # Additional uploaded figures are retained as supplied and explicitly marked
    # as author-provided (not reproduced from the currently fitted data here).
    supplied = [
        ("fig_R1_forecast_horizons.png", "Rolling-origin forecast-horizon comparison under conditional and ex-ante covariates"),
        ("fig2a_predictions_timeseries.png", "Historical observations and three model predictions"),
        ("fig2b_heldout_scatter.png", "Held-out and prospective scatter predictions"),
        ("fig3_prospective_forecasts_with_calibrated_intervals.png", "Prospective forecasts with reported empirical intervals"),
        ("fig4b_exposure_composition.png", "Modeled imported and local exposure contributions"),
        ("fig4c_growth_and_pressures_timeseries.png", "Modeled epidemic growth and infection pressures"),
        ("fig5a_intervention_trajectories_prospective.png", "Illustrative intervention trajectories"),
        ("fig5b_intervention_reductions.png", "Modeled intervention reduction comparisons"),
        ("figC6_feature_importance_hybrid.png", "Relative feature importances in the hybrid learner"),
        ("figC6_feature_importance_pure.png", "Relative feature importances in pure machine learning")]
    extras=[]
    for fn,caption in supplied:
        f=src / fn
        if f.is_file():
            dest=sf / ("figS_extra_"+fn)
            shutil.copyfile(f,dest)
            extras.append((dest.name,caption,hashlib.sha256(f.read_bytes()).hexdigest()))

    tex=[r"\clearpage",r"\section{Additional numerical optimization and parameter uncertainty diagnostics}",
         r"\label{sec:additional-optimization}",
         r"The objective is the negative-binomial negative log-likelihood plus the log-scale prior penalty. The optimization trace is for the first of the independent MAP starts; its final cost need not be the global minimum. The second panel compares the terminal objective across all starts. Profile likelihoods reoptimize the other free parameters at each fixed value; the approximate 95\% threshold uses $\Delta J=\chi^2_{1,0.95}/2\approx1.92$. A flat or boundary-limited profile must not be interpreted as evidence of practical identifiability.",
         r"\begin{figure}[p]\centering\includegraphics[width=0.98\textwidth]{supp_figures/figS_extra_MAP_cost.png}",
         r"\caption{Penalized objective minimization and multi-start convergence for the primary biologically constrained model.}\end{figure}",
         r"\begin{figure}[p]\centering\includegraphics[width=0.98\textwidth]{supp_figures/figS_extra_MAP_profiles.png}",
         r"\caption{Approximate MAP profile likelihoods with prior penalties. Dotted vertical lines indicate estimates; other vertical lines indicate identified profile endpoints when available.}\end{figure}",
         r"\begin{figure}[p]\centering\includegraphics[width=0.98\textwidth]{supp_figures/figS_extra_likelihood_profiles.png}",
         r"\caption{Unpenalized profile likelihoods, showing identifiability from the data rather than the priors.}\end{figure}",
         r"\clearpage",r"\begin{table}[p]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
         r"\caption{Primary parameter MAP estimates, numerical search bounds, and approximate 95\% Laplace, MAP-profile and likelihood-only-profile intervals. Dashes denote unresolved interval endpoints. Laplace limits are not clipped to the optimization bounds.}",
         r"\begin{tabular}{llllll}\toprule Parameter & MAP estimate & Search bounds & Laplace 95\% & MAP profile 95\% & Likelihood-only profile 95\% \\ \midrule",
         r"\tabinput{tables/tabS_bounds_all_intervals.tex}",r"\bottomrule\end{tabular}\end{table}",
         r"\clearpage",r"\section{Additional author-supplied figures}",
         r"\label{sec:additional-supplied-figures}",
         r"These supplemental figure files were supplied separately. Their values and labels must be reconciled with the final run, especially the changed training period; they are included without modifying their numerical content."]
    for i,(fn,caption,_) in enumerate(extras,1):
        tex += [r"\begin{figure}[p]\centering\includegraphics[width=0.96\textwidth]{supp_figures/"+fn+"}",
                r"\caption{Author-supplied diagnostic: "+caption+r".}\end{figure}"]
    (paper_dir/"additional_supp.tex").write_text("\n".join(tex)+"\n",encoding='utf-8')
    supplement=paper_dir / "supp.tex"
    x=supplement.read_text(encoding='utf-8')
    marker=r"\input{additional_supp.tex}"
    if marker not in x:
        target=r"\bibliographystyle"
        pos=x.rfind(target)
        if pos<0: raise RuntimeError("Cannot find supplementary bibliography")
        x=x[:pos]+'\n'+marker+'\n'+x[pos:]
        supplement.write_text(x,encoding='utf-8')
    (paper_dir/'added_figure_manifest.json').write_text(json.dumps({"figures":extras,"training_end":CONFIG['TRAIN_END'],
        "warning":"The author-supplied figures should be numerically reconciled with regenerated tables"},indent=2),encoding='utf-8')
    print('[supplement] Included optimization trace, two profile figures, intervals and',len(extras),'author-supplied figures')

# ============================================================================
# LaTeX BUILD
# ============================================================================
def build_latex(paper_dir):
    """pdflatex/bibtex for main.tex and supp.tex (cross-referenced through xr)."""
    import shutil
    if not shutil.which("pdflatex") or not shutil.which("bibtex"):
        log("pdflatex or bibtex not found: skipping PDF build (tables, figures and results.tex are written)")
        return
    run = lambda *a: subprocess.run(list(a), cwd=paper_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in ("supp", "main"):
        run("pdflatex", "-interaction=nonstopmode", f + ".tex")
    for f in ("main", "supp"):
        run("bibtex", f)
    for _ in range(2):
        for f in ("supp", "main"):
            run("pdflatex", "-interaction=nonstopmode", f + ".tex")
    log(f"PDFs written: {Path(paper_dir) / 'main.pdf'}, {Path(paper_dir) / 'supp.pdf'}")


# ============================================================================
# SPYDER SAVED-FIGURE GALLERY: NO MODEL RE-FITTING
# ============================================================================
def show_saved_figures(out_dir: Path, paper_dir: Path):
    """Display all *existing* PNG files in Spyder Plots (no re-analysis).

    This is useful after a previous run, including the numerics, profiles,
    growth/importation graphs, intervention plots, and archived figures.
    Its images are not recomputed; their provenance remains their output path.
    """
    roots = [Path(out_dir), Path(paper_dir)]
    seen = set()
    images = []
    for root in roots:
        if not root.exists():
            print(f"[Spyder plots] folder not found: {root}")
            continue
        for p in sorted(root.rglob("*.png")):
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                images.append(p)
    print(f"[Spyder plots] {len(images)} saved PNG figure(s) found")
    if not SPYDER_SHOW_PLOTS:
        return
    for i, path in enumerate(images, 1):
        try:
            img = plt.imread(path)
            h, w = img.shape[:2]
            fig, ax = plt.subplots(figsize=(min(14, 8 * w / max(h, 1)), 8))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"[{i}/{len(images)}] {path.name}", fontsize=10)
            fig.tight_layout()
            _spyder_show(fig)
            plt.close(fig)
            print(f"[Spyder plots] {i}/{len(images)}: {path.name}")
        except Exception as exc:
            print(f"[Spyder plots] could not open {path}: {exc}")


# ============================================================================
# RUN
# ============================================================================
def main(argv=None):
    import argparse
    global OUT
    ap = argparse.ArgumentParser(description="CMC dengue hybrid model (ECOMOD-26-1863 R1): data -> paper")
    ap.add_argument("--data", default=str(HERE / "data_dengu_2015_2025_FINAL_Imputed.csv"))
    ap.add_argument("--data-original", default=str(HERE / "data_dengu_2015_2025_FINAL_Original.csv"))
    ap.add_argument("--out", default=str(HERE / "outputs_R1"))
    ap.add_argument("--paper", default=str(HERE / "paper"))
    ap.add_argument("--learner", choices=["auto", "xgboost", "sklearn"], default="auto")
    ap.add_argument("--starts", type=int, default=CONFIG["N_STARTS"])
    ap.add_argument("--skip-analysis", action="store_true")
    ap.add_argument("--no-latex", action="store_true")
    ap.add_argument("--plots-only", action="store_true", help="Display saved PNG figures in Spyder without fitting")
    ap.add_argument("--manuscript-figures-only", action="store_true", help="Regenerate manuscript figures using current saved model CSVs, without refitting")
    ap.add_argument("--no-show-plots", action="store_true", help="Save figures only; do not display in Spyder")
    ap.add_argument("--show-all-saved", action="store_true", help="After analysis display saved PNGs from output and paper folders")
    a = ap.parse_args(argv)

    global SPYDER_SHOW_PLOTS
    SPYDER_SHOW_PLOTS = not a.no_show_plots
    if a.plots_only:
        show_saved_figures(Path(a.out), Path(a.paper))
        return
    if a.manuscript_figures_only:
        CONFIG.update(DATA_PATH=a.data, DATA_PATH_ORIGINAL=a.data_original, OUT_DIR=a.out)
        from manuscript_figures_extension import generate_manuscript_figures
        generate_manuscript_figures(globals(), out=a.out, show=SPYDER_SHOW_PLOTS)
        return
    CONFIG.update(DATA_PATH=a.data, DATA_PATH_ORIGINAL=a.data_original, OUT_DIR=a.out, N_STARTS=a.starts)
    OUT = Path(CONFIG["OUT_DIR"]) / "revision"
    if a.learner == "sklearn" or (a.learner == "auto" and not HAVE_XGB):
        use_sklearn_learner()
        log("learner: scikit-learn GradientBoostingRegressor stand-in")
    elif not HAVE_XGB:
        raise SystemExit("xgboost requested but not installed:  pip install xgboost")
    else:
        log(f"learner: XGBoost {xgb.__version__}")

    t_all = time.time()
    if not a.skip_analysis:
        main_analysis()
        revision_main()
        (Path(CONFIG["OUT_DIR"]) / "postproc").mkdir(parents=True, exist_ok=True)
        log("post-processing: R_loc, LR test, growth accounting");  run_postprocessing()
        log("post-processing: per-bite probability sensitivity");   run_b_sensitivity()
        log("post-processing: test-calibrated prospective intervals"); run_recalibrated_intervals()
        log("post-processing: naive benchmarks");                     run_naive_baselines()
    paper = Path(a.paper)
    if (paper / "main.tex").exists() or not a.no_latex:
        paper.mkdir(parents=True, exist_ok=True)
        log("writing LaTeX tables and results.tex");  write_paper_tables(str(paper))
        log("writing publication figures");          make_paper_figures(paper / "figures", paper / "supp_figures")
        log("writing supplementary optimization and parameter reports"); add_manuscript_diagnostics(paper)
        try:
            from figure_collection_extension import complete_figure_collection
        except ImportError:
            log("optional figure_collection_extension.py not installed; skipping archived-figure collection")
        else:
            log("writing archived-figure collection and submission audit")
            complete_figure_collection(paper)
        if not a.no_latex and (paper / "main.tex").exists():
            build_latex(str(paper))
    log("generating manuscript-matched figures from current run")
    from manuscript_figures_extension import generate_manuscript_figures
    generate_manuscript_figures(globals(), out=a.out, show=SPYDER_SHOW_PLOTS)
    if a.show_all_saved:
        show_saved_figures(Path(a.out), Path(a.paper))
    log(f"finished in {(time.time() - t_all) / 60:.1f} min; analysis outputs in {CONFIG['OUT_DIR']}")


if __name__ == "__main__":
    main()
