# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 13:05:34 2026

@author: mevanr
"""

# -*- coding: utf-8 -*-
"""
SCIENTIFIC IMPUTATION OF PrIndex AND CnIndex USING POWER-LAW RELATIONSHIPS
======================================================================

This script imputes missing PrIndex and CnIndex values (2015-2022) using:
1. Power-law relationship: Pr ∝ (RainDays)^α  (R² = 0.226)
2. Power-law relationship: Cn ∝ (Pr)^β         (R² = 0.023)
3. Seasonal patterns from observed data (2022-2025)
4. Temporal trends and autocorrelated noise
5. Multiple imputation with uncertainty quantification

Outputs saved to './imputation_results/' subfolder:
- Complete imputed dataset (CSV)
- Statistical summary tables (CSV, LaTeX)
- Publication-quality figures (PNG, PDF, SVG)
- Imputation diagnostics and validation

Author: Generated for dengue modeling
Date: 2026-02-12
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    'data_path': r'D:/Dengue_25Jan2025/data_dengu_2015_2025_FINAL_Original.csv',
    'output_dir': './imputation_results',
    'n_simulations': 1000,  # Number of imputations for uncertainty
    'random_seed': 42,
    'fig_dpi': 300,
    'fig_format': ['png', 'pdf', 'svg'],  # Publication formats
    'alpha_ci': 0.05,  # 95% confidence intervals
    # Power-law parameters (will be estimated from data)
    'use_estimated_params': True,
}

# Create output directory
os.makedirs(CONFIG['output_dir'], exist_ok=True)
os.makedirs(os.path.join(CONFIG['output_dir'], 'figures'), exist_ok=True)
os.makedirs(os.path.join(CONFIG['output_dir'], 'tables'), exist_ok=True)

# Set random seed
np.random.seed(CONFIG['random_seed'])

# Publication style
plt.style.use('default')
sns.set_palette('husl')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': CONFIG['fig_dpi'],
    'savefig.dpi': CONFIG['fig_dpi'],
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})


# ============================================================
# DATA LOADING AND PREPROCESSING
# ============================================================

def load_and_preprocess_data(filepath):
    """Load data and perform initial preprocessing."""
    
    df = pd.read_csv(filepath)
    
    # Convert to numeric
    num_cols = ['Year', 'Month', 'Dengue', 'RainFall', 'RainDays', 'Tem', 
                'RelHumid', 'PrIndex', 'CnIndex']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Create date column
    df['date'] = pd.to_datetime(df['Year'].astype(str) + '-' + 
                                df['Month'].astype(str) + '-01')
    df = df.sort_values('date').reset_index(drop=True)
    
    # Mark known vs missing
    df['PrIndex_known'] = df['PrIndex'].notna()
    df['CnIndex_known'] = df['CnIndex'].notna()
    df['both_known'] = df['PrIndex'].notna() & df['CnIndex'].notna()
    
    print(f"\n{'='*80}")
    print("DATA LOADING SUMMARY")
    print(f"{'='*80}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Total months: {len(df)}")
    print(f"\nMissing values:")
    print(f"  PrIndex: {df['PrIndex'].isna().sum()} months ({df['PrIndex'].isna().mean()*100:.1f}%)")
    print(f"  CnIndex: {df['CnIndex'].isna().sum()} months ({df['CnIndex'].isna().mean()*100:.1f}%)")
    print(f"  Both known: {df['both_known'].sum()} months (2022-{df[df['both_known']]['Year'].max()})")
    
    return df


# ============================================================
# POWER-LAW FITTING WITH BOOTSTRAP UNCERTAINTY
# ============================================================

def fit_power_law_bootstrap(x, y, n_bootstrap=1000):
    """
    Fit power law: y = a * x^b
    Returns parameters with bootstrap confidence intervals.
    """
    # Convert to numpy arrays and remove zeros/negatives
    x = np.array(x)
    y = np.array(y)
    
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) < 5:
        print(f"Warning: Insufficient data points ({len(x_clean)}) for power law fit")
        return {
            'a': 1.0, 'a_ci': [0.5, 2.0],
            'b': 0.5, 'b_ci': [0.1, 1.0],
            'r2': 0.0,
            'residual_mean': 0.0,
            'residual_std': 0.5,
            'acf_lag1': 0.0,
            'n_samples': len(x_clean),
            'bootstrap_a': [1.0] * n_bootstrap,
            'bootstrap_b': [0.5] * n_bootstrap,
        }
    
    # Log transform
    log_x = np.log(x_clean)
    log_y = np.log(y_clean)
    
    # Fit using Huber regression (robust to outliers)
    model = HuberRegressor(epsilon=1.35, max_iter=1000)
    model.fit(log_x.reshape(-1, 1), log_y)
    
    a = np.exp(model.intercept_)
    b = model.coef_[0]
    
    # Calculate R²
    y_pred_log = model.predict(log_x.reshape(-1, 1))
    r2 = r2_score(log_y, y_pred_log)
    
    # Bootstrap for confidence intervals
    bootstrap_a = []
    bootstrap_b = []
    
    n_samples = len(x_clean)
    for _ in range(n_bootstrap):
        try:
            idx = np.random.choice(n_samples, n_samples, replace=True)
            x_boot = log_x[idx]
            y_boot = log_y[idx]
            
            boot_model = HuberRegressor(epsilon=1.35, max_iter=1000)
            boot_model.fit(x_boot.reshape(-1, 1), y_boot)
            
            bootstrap_a.append(np.exp(boot_model.intercept_))
            bootstrap_b.append(boot_model.coef_[0])
        except:
            bootstrap_a.append(a)
            bootstrap_b.append(b)
    
    ci_a = np.percentile(bootstrap_a, [2.5, 97.5])
    ci_b = np.percentile(bootstrap_b, [2.5, 97.5])
    
    # Residuals for noise generation
    residuals = log_y - y_pred_log
    residual_mean = np.mean(residuals)
    residual_std = np.std(residuals)
    
    # Test for autocorrelation
    try:
        from statsmodels.tsa.stattools import acf
        if len(residuals) > 5:
            acf_lag1 = acf(residuals, nlags=1, fft=False)[1]
        else:
            acf_lag1 = 0
    except:
        acf_lag1 = 0
    
    return {
        'a': a, 'a_ci': ci_a,
        'b': b, 'b_ci': ci_b,
        'r2': r2,
        'residual_mean': residual_mean,
        'residual_std': residual_std,
        'acf_lag1': acf_lag1,
        'n_samples': n_samples,
        'bootstrap_a': bootstrap_a,
        'bootstrap_b': bootstrap_b,
    }


def power_law_func(x, a, b):
    """Power law function."""
    return a * np.power(x, b)


# ============================================================
# SEASONAL PATTERN EXTRACTION (FIXED)
# ============================================================

def extract_seasonal_patterns(df_known):
    """Extract smooth seasonal patterns from known data."""
    
    # Monthly means
    monthly_pr = df_known.groupby('Month')['PrIndex'].mean()
    monthly_cn = df_known.groupby('Month')['CnIndex'].mean()
    
    # Global means
    global_pr = df_known['PrIndex'].mean()
    global_cn = df_known['CnIndex'].mean()
    
    # Multiplicative factors
    pr_ratio = monthly_pr / global_pr
    cn_ratio = monthly_cn / global_cn
    
    # Fill NaN with 1.0 (no seasonal effect)
    pr_ratio = pr_ratio.fillna(1.0)
    cn_ratio = cn_ratio.fillna(1.0)
    
    # Smooth with Gaussian filter
    pr_smooth = gaussian_filter1d(pr_ratio.values, sigma=1, mode='wrap')
    cn_smooth = gaussian_filter1d(cn_ratio.values, sigma=1, mode='wrap')
    
    # Create series for all months
    pr_factor = pd.Series(pr_smooth, index=pr_ratio.index)
    cn_factor = pd.Series(cn_smooth, index=cn_ratio.index)
    
    # Bootstrap uncertainty for seasonal factors
    n_bootstrap = 1000
    bootstrap_pr = []
    bootstrap_cn = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        df_boot = resample(df_known, replace=True, n_samples=len(df_known))
        
        # Calculate monthly means
        boot_pr_monthly = df_boot.groupby('Month')['PrIndex'].mean()
        boot_cn_monthly = df_boot.groupby('Month')['CnIndex'].mean()
        
        # Global means
        boot_pr_global = df_boot['PrIndex'].mean()
        boot_cn_global = df_boot['CnIndex'].mean()
        
        # Ratios
        boot_pr_ratio = boot_pr_monthly / boot_pr_global
        boot_cn_ratio = boot_cn_monthly / boot_cn_global
        
        # Fill NaN
        boot_pr_ratio = boot_pr_ratio.fillna(1.0)
        boot_cn_ratio = boot_cn_ratio.fillna(1.0)
        
        # Reindex to ensure all months 1-12 are present
        boot_pr_ratio = boot_pr_ratio.reindex(range(1, 13), fill_value=1.0)
        boot_cn_ratio = boot_cn_ratio.reindex(range(1, 13), fill_value=1.0)
        
        # Smooth
        boot_pr_smooth = gaussian_filter1d(boot_pr_ratio.values, sigma=1, mode='wrap')
        boot_cn_smooth = gaussian_filter1d(boot_cn_ratio.values, sigma=1, mode='wrap')
        
        bootstrap_pr.append(boot_pr_smooth)
        bootstrap_cn.append(boot_cn_smooth)
    
    bootstrap_pr = np.array(bootstrap_pr)
    bootstrap_cn = np.array(bootstrap_cn)
    
    # Calculate confidence intervals
    pr_ci_lower = np.percentile(bootstrap_pr, 2.5, axis=0)
    pr_ci_upper = np.percentile(bootstrap_pr, 97.5, axis=0)
    cn_ci_lower = np.percentile(bootstrap_cn, 2.5, axis=0)
    cn_ci_upper = np.percentile(bootstrap_cn, 97.5, axis=0)
    
    return {
        'pr_factor': pr_factor,
        'cn_factor': cn_factor,
        'pr_ci_lower': pd.Series(pr_ci_lower, index=range(1, 13)),
        'pr_ci_upper': pd.Series(pr_ci_upper, index=range(1, 13)),
        'cn_ci_lower': pd.Series(cn_ci_lower, index=range(1, 13)),
        'cn_ci_upper': pd.Series(cn_ci_upper, index=range(1, 13)),
    }



# ============================================================
# TREND ANALYSIS
# ============================================================

def analyze_trends(df_known):
    """Analyze temporal trends in PrIndex and CnIndex."""
    
    df_trend = df_known.sort_values('date').copy()
    df_trend['time_idx'] = np.arange(len(df_trend))
    
    # Log-transform for multiplicative trends
    log_pr = np.log(df_trend['PrIndex'].values)
    log_cn = np.log(df_trend['CnIndex'].values)
    time_idx = df_trend['time_idx'].values.reshape(-1, 1)
    
    # Linear regression in log space
    model_pr = LinearRegression()
    model_pr.fit(time_idx, log_pr)
    trend_pr = model_pr.coef_[0]
    
    model_cn = LinearRegression()
    model_cn.fit(time_idx, log_cn)
    trend_cn = model_cn.coef_[0]
    
    # Standard errors
    pr_residuals = log_pr - model_pr.predict(time_idx)
    cn_residuals = log_cn - model_cn.predict(time_idx)
    
    trend_pr_se = np.std(pr_residuals) / np.sqrt(len(df_trend))
    trend_cn_se = np.std(cn_residuals) / np.sqrt(len(df_trend))
    
    # Test significance
    if trend_pr_se > 0:
        t_pr = trend_pr / trend_pr_se
        p_pr = 2 * (1 - stats.t.cdf(abs(t_pr), max(len(df_trend)-2, 1)))
    else:
        p_pr = 1.0
    
    if trend_cn_se > 0:
        t_cn = trend_cn / trend_cn_se
        p_cn = 2 * (1 - stats.t.cdf(abs(t_cn), max(len(df_trend)-2, 1)))
    else:
        p_cn = 1.0
    
    return {
        'pr_trend': trend_pr,
        'pr_trend_se': trend_pr_se,
        'pr_trend_p': p_pr,
        'pr_trend_percent': (np.exp(trend_pr) - 1) * 100,
        'cn_trend': trend_cn,
        'cn_trend_se': trend_cn_se,
        'cn_trend_p': p_cn,
        'cn_trend_percent': (np.exp(trend_cn) - 1) * 100,
    }


# ============================================================
# MULTIPLE IMPUTATION WITH POWER LAW + NOISE
# ============================================================

def impute_with_uncertainty(df, pr_params, cn_params, seasonal, trends, 
                           n_simulations=1000):
    """
    Perform multiple imputation with full uncertainty propagation.
    """
    
    df_imp = df.copy()
    mask_missing = df_imp['PrIndex'].isna()
    df_missing = df_imp[mask_missing].copy()
    
    print(f"\n{'='*80}")
    print("MULTIPLE IMPUTATION")
    print(f"{'='*80}")
    print(f"Imputing {len(df_missing)} months ({df_missing.date.min()} to {df_missing.date.max()})")
    print(f"Number of simulations: {n_simulations}")
    
    # Storage for all imputations
    all_pr_imp = np.zeros((n_simulations, len(df_missing)))
    all_cn_imp = np.zeros((n_simulations, len(df_missing)))
    
    # Handle zero RainDays
    df_missing.loc[df_missing['RainDays'] <= 0, 'RainDays'] = 0.5
    
    # Pre-calculate log RainDays
    log_rain_days = np.log(df_missing['RainDays'].values)
    
    # Years before known period for trend adjustment
    years_before = df[df['both_known']]['Year'].min() - df_missing['Year'].values
    
    for sim in range(n_simulations):
        
        # ----- Pr imputation -----
        # Sample power-law parameters from bootstrap distribution
        if CONFIG['use_estimated_params']:
            a_pr = np.random.choice(pr_params['bootstrap_a'])
            b_pr = np.random.choice(pr_params['bootstrap_b'])
        else:
            a_pr = pr_params['a']
            b_pr = pr_params['b']
        
        # Power law prediction
        log_pr_pred = np.log(a_pr) + b_pr * log_rain_days
        
        # Generate autocorrelated noise
        noise_pr = np.random.normal(pr_params['residual_mean'], 
                                   pr_params['residual_std'], 
                                   len(df_missing))
        # AR(1) process
        phi_pr = max(0, min(0.5, pr_params['acf_lag1']))  # Bound between 0-0.5
        for i in range(1, len(noise_pr)):
            noise_pr[i] = phi_pr * noise_pr[i-1] + np.sqrt(1 - phi_pr**2) * noise_pr[i]
        
        log_pr_imp = log_pr_pred + noise_pr
        pr_imp = np.exp(log_pr_imp)
        
        # Apply seasonal adjustment
        pr_imp *= df_missing['Month'].map(seasonal['pr_factor']).values
        
        # Apply trend adjustment (multiplicative backcast)
        trend_factor = np.exp(trends['pr_trend'] * years_before * 12)
        pr_imp *= trend_factor
        
        # Bound to realistic values
        pr_imp = np.clip(pr_imp, 1, 50)
        all_pr_imp[sim] = pr_imp
        
        # ----- Cn imputation -----
        # Sample power-law parameters
        if CONFIG['use_estimated_params']:
            c_cn = np.random.choice(cn_params['bootstrap_a'])
            d_cn = np.random.choice(cn_params['bootstrap_b'])
        else:
            c_cn = cn_params['a']
            d_cn = cn_params['b']
        
        # Power law prediction using imputed Pr
        log_cn_pred = np.log(c_cn) + d_cn * np.log(pr_imp)
        
        # Generate autocorrelated noise
        noise_cn = np.random.normal(cn_params['residual_mean'],
                                   cn_params['residual_std'],
                                   len(df_missing))
        phi_cn = max(0, min(0.5, cn_params['acf_lag1']))
        for i in range(1, len(noise_cn)):
            noise_cn[i] = phi_cn * noise_cn[i-1] + np.sqrt(1 - phi_cn**2) * noise_cn[i]
        
        log_cn_imp = log_cn_pred + noise_cn
        cn_imp = np.exp(log_cn_imp)
        
        # Apply seasonal adjustment
        cn_imp *= df_missing['Month'].map(seasonal['cn_factor']).values
        
        # Apply trend adjustment
        cn_imp *= np.exp(trends['cn_trend'] * years_before * 12)
        
        # Bound to realistic values
        cn_imp = np.clip(cn_imp, 1, 50)
        all_cn_imp[sim] = cn_imp
    
    # Calculate summary statistics
    df_missing['PrIndex_imputed'] = np.median(all_pr_imp, axis=0)
    df_missing['PrIndex_mean'] = np.mean(all_pr_imp, axis=0)
    df_missing['PrIndex_std'] = np.std(all_pr_imp, axis=0)
    df_missing['PrIndex_ci_lower'] = np.percentile(all_pr_imp, 2.5, axis=0)
    df_missing['PrIndex_ci_upper'] = np.percentile(all_pr_imp, 97.5, axis=0)
    
    df_missing['CnIndex_imputed'] = np.median(all_cn_imp, axis=0)
    df_missing['CnIndex_mean'] = np.mean(all_cn_imp, axis=0)
    df_missing['CnIndex_std'] = np.std(all_cn_imp, axis=0)
    df_missing['CnIndex_ci_lower'] = np.percentile(all_cn_imp, 2.5, axis=0)
    df_missing['CnIndex_ci_upper'] = np.percentile(all_cn_imp, 97.5, axis=0)
    
    # Coefficient of variation (uncertainty measure)
    df_missing['PrIndex_cv'] = df_missing['PrIndex_std'] / df_missing['PrIndex_mean']
    df_missing['CnIndex_cv'] = df_missing['CnIndex_std'] / df_missing['CnIndex_mean']
    
    # Update original dataframe
    df_imp.loc[df_missing.index, 'PrIndex'] = df_missing['PrIndex_imputed'].round(1)
    df_imp.loc[df_missing.index, 'CnIndex'] = df_missing['CnIndex_imputed'].round(1)
    
    # Add uncertainty columns
    for col in ['PrIndex_std', 'PrIndex_ci_lower', 'PrIndex_ci_upper',
                'CnIndex_std', 'CnIndex_ci_lower', 'CnIndex_ci_upper',
                'PrIndex_cv', 'CnIndex_cv']:
        df_imp[col] = np.nan
        df_imp.loc[df_missing.index, col] = df_missing[col].values
    
    df_imp['imputed'] = False
    df_imp.loc[df_missing.index, 'imputed'] = True
    
    return df_imp, all_pr_imp, all_cn_imp


# ============================================================
# STATISTICAL VALIDATION
# ============================================================

def validate_imputation(df_imp, df_orig, pr_params, cn_params):
    """Validate imputation results with statistical tests."""
    
    validation = {}
    
    # 1. Compare distributions (Kolmogorov-Smirnov test)
    known_pr = df_orig[df_orig['PrIndex_known']]['PrIndex'].dropna()
    imputed_pr = df_imp[df_imp['imputed']]['PrIndex']
    
    ks_pr = stats.ks_2samp(known_pr, imputed_pr)
    validation['ks_pr_stat'] = ks_pr.statistic
    validation['ks_pr_p'] = ks_pr.pvalue
    
    known_cn = df_orig[df_orig['CnIndex_known']]['CnIndex'].dropna()
    imputed_cn = df_imp[df_imp['imputed']]['CnIndex']
    
    ks_cn = stats.ks_2samp(known_cn, imputed_cn)
    validation['ks_cn_stat'] = ks_cn.statistic
    validation['ks_cn_p'] = ks_cn.pvalue
    
    # 2. Compare means (t-test)
    t_pr = stats.ttest_ind(known_pr, imputed_pr)
    validation['t_pr_stat'] = t_pr.statistic
    validation['t_pr_p'] = t_pr.pvalue
    
    t_cn = stats.ttest_ind(known_cn, imputed_cn)
    validation['t_cn_stat'] = t_cn.statistic
    validation['t_cn_p'] = t_cn.pvalue
    
    # 3. Compare variances (F-test)
    f_pr = np.var(known_pr) / np.var(imputed_pr)
    validation['f_pr'] = f_pr
    validation['f_pr_p'] = 2 * (1 - stats.f.cdf(abs(f_pr), len(known_pr)-1, len(imputed_pr)-1))
    
    f_cn = np.var(known_cn) / np.var(imputed_cn)
    validation['f_cn'] = f_cn
    validation['f_cn_p'] = 2 * (1 - stats.f.cdf(abs(f_cn), len(known_cn)-1, len(imputed_cn)-1))
    
    # 4. Preservation of power-law relationships
    # Pr vs RainDays
    mask_valid = (df_imp['RainDays'] > 0) & (df_imp['PrIndex'] > 0)
    log_rain = np.log(df_imp.loc[mask_valid, 'RainDays'])
    log_pr = np.log(df_imp.loc[mask_valid, 'PrIndex'])
    
    model_check = HuberRegressor()
    model_check.fit(log_rain.values.reshape(-1, 1), log_pr.values)
    validation['pr_slope_after'] = model_check.coef_[0]
    validation['pr_r2_after'] = r2_score(log_pr, model_check.predict(log_rain.values.reshape(-1, 1)))
    
    # Cn vs Pr
    mask_valid = (df_imp['PrIndex'] > 0) & (df_imp['CnIndex'] > 0)
    log_pr_cn = np.log(df_imp.loc[mask_valid, 'PrIndex'])
    log_cn = np.log(df_imp.loc[mask_valid, 'CnIndex'])
    
    model_check = HuberRegressor()
    model_check.fit(log_pr_cn.values.reshape(-1, 1), log_cn.values)
    validation['cn_slope_after'] = model_check.coef_[0]
    validation['cn_r2_after'] = r2_score(log_cn, model_check.predict(log_pr_cn.values.reshape(-1, 1)))
    
    return validation


# ============================================================
# PUBLICATION-QUALITY FIGURES
# ============================================================

def create_publication_figures(df_imp, df_orig, pr_params, cn_params, 
                               seasonal, trends, all_pr_imp, all_cn_imp):
    """Create publication-quality figures for all analyses."""
    
    fig_dir = os.path.join(CONFIG['output_dir'], 'figures')
    
    # Figure 1: Power-law relationships with confidence bands
    fig1, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Pr vs RainDays
    ax = axes[0, 0]
    mask_known = df_orig['PrIndex_known']
    x_plot = np.logspace(0, 1.5, 100)
    
    # Plot known data
    ax.scatter(df_orig.loc[mask_known, 'RainDays'], 
               df_orig.loc[mask_known, 'PrIndex'],
               alpha=0.6, s=30, c='#2E86AB', edgecolors='white', linewidth=0.5,
               label=f'Observed (n={mask_known.sum()})')
    
    # Plot power law with CI
    y_fit = power_law_func(x_plot, pr_params['a'], pr_params['b'])
    ax.plot(x_plot, y_fit, 'r-', linewidth=2, label=f'Power law: Pr = {pr_params["a"]:.2f} × RD^{pr_params["b"]:.2f}')
    
    # Bootstrap CI
    y_ci_low = np.percentile([power_law_func(x_plot, a, b) 
                             for a, b in zip(pr_params['bootstrap_a'][:100], 
                                            pr_params['bootstrap_b'][:100])], 2.5, axis=0)
    y_ci_high = np.percentile([power_law_func(x_plot, a, b) 
                              for a, b in zip(pr_params['bootstrap_a'][:100], 
                                             pr_params['bootstrap_b'][:100])], 97.5, axis=0)
    ax.fill_between(x_plot, y_ci_low, y_ci_high, alpha=0.2, color='red')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('RainDays', fontsize=12)
    ax.set_ylabel('PrIndex', fontsize=12)
    ax.set_title('a) PrIndex ∼ RainDays: Power Law Relationship', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add R² annotation
    ax.text(0.05, 0.95, f'R² = {pr_params["r2"]:.3f}\nn = {pr_params["n_samples"]}',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Cn vs Pr
    ax = axes[0, 1]
    mask_known = df_orig['CnIndex_known']
    x_plot = np.logspace(0.5, 1.8, 100)
    
    ax.scatter(df_orig.loc[mask_known, 'PrIndex'], 
               df_orig.loc[mask_known, 'CnIndex'],
               alpha=0.6, s=30, c='#A23B72', edgecolors='white', linewidth=0.5,
               label=f'Observed (n={mask_known.sum()})')
    
    y_fit = power_law_func(x_plot, cn_params['a'], cn_params['b'])
    ax.plot(x_plot, y_fit, 'r-', linewidth=2, 
            label=f'Power law: Cn = {cn_params["a"]:.2f} × Pr^{cn_params["b"]:.2f}')
    
    y_ci_low = np.percentile([power_law_func(x_plot, a, b) 
                             for a, b in zip(cn_params['bootstrap_a'][:100], 
                                            cn_params['bootstrap_b'][:100])], 2.5, axis=0)
    y_ci_high = np.percentile([power_law_func(x_plot, a, b) 
                              for a, b in zip(cn_params['bootstrap_a'][:100], 
                                             cn_params['bootstrap_b'][:100])], 97.5, axis=0)
    ax.fill_between(x_plot, y_ci_low, y_ci_high, alpha=0.2, color='red')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('PrIndex', fontsize=12)
    ax.set_ylabel('CnIndex', fontsize=12)
    ax.set_title('b) CnIndex ∼ PrIndex: Power Law Relationship', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    ax.text(0.05, 0.95, f'R² = {cn_params["r2"]:.3f}\nn = {cn_params["n_samples"]}',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Seasonal patterns
    ax = axes[1, 0]
    months = range(1, 13)
    
    ax.errorbar(months, seasonal['pr_factor'].values, 
                yerr=[seasonal['pr_factor'].values - seasonal['pr_ci_lower'].values,
                      seasonal['pr_ci_upper'].values - seasonal['pr_factor'].values],
                fmt='o-', capsize=5, capthick=2, elinewidth=2, markersize=8,
                color='#2E86AB', ecolor='gray', label='PrIndex')
    ax.errorbar(months, seasonal['cn_factor'].values,
                yerr=[seasonal['cn_factor'].values - seasonal['cn_ci_lower'].values,
                      seasonal['cn_ci_upper'].values - seasonal['cn_factor'].values],
                fmt='s-', capsize=5, capthick=2, elinewidth=2, markersize=8,
                color='#A23B72', ecolor='gray', label='CnIndex')
    
    ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Seasonal Factor (Multiplicative)', fontsize=12)
    ax.set_title('c) Seasonal Patterns (2022-2025)', fontsize=14, fontweight='bold')
    ax.set_xticks(months)
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Trend analysis
    ax = axes[1, 1]
    df_trend = df_orig[df_orig['both_known']].copy()
    df_trend = df_trend.sort_values('date')
    df_trend['time_idx'] = np.arange(len(df_trend))
    
    # Normalize to percentage change from baseline
    pr_baseline = df_trend['PrIndex'].iloc[0]
    cn_baseline = df_trend['CnIndex'].iloc[0]
    
    ax.plot(df_trend['date'], df_trend['PrIndex'] / pr_baseline * 100, 
            'o-', color='#2E86AB', markersize=6, linewidth=2, label='PrIndex')
    ax.plot(df_trend['date'], df_trend['CnIndex'] / cn_baseline * 100,
            's-', color='#A23B72', markersize=6, linewidth=2, label='CnIndex')
    
    # Trend lines
    time_numeric = np.arange(len(df_trend))
    pr_trend_line = 100 * np.exp(trends['pr_trend'] * time_numeric)
    cn_trend_line = 100 * np.exp(trends['cn_trend'] * time_numeric)
    
    ax.plot(df_trend['date'], pr_trend_line, '--', color='#2E86AB', alpha=0.7, 
            label=f'Pr trend: {trends["pr_trend_percent"]:.2f}%/month')
    ax.plot(df_trend['date'], cn_trend_line, '--', color='#A23B72', alpha=0.7,
            label=f'Cn trend: {trends["cn_trend_percent"]:.2f}%/month')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Index Value (% of baseline)', fontsize=12)
    ax.set_title('d) Temporal Trends (2022-2025)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    for fmt in CONFIG['fig_format']:
        fig1.savefig(os.path.join(fig_dir, f'figure1_power_law_analysis.{fmt}'), 
                    dpi=CONFIG['fig_dpi'], bbox_inches='tight')
    plt.close(fig1)
    
    # Figure 2: Time series with uncertainty
    fig2, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # PrIndex time series
    ax = axes[0]
    mask_known = df_orig['PrIndex_known']
    mask_imp = df_imp['imputed']
    
    # Plot imputed with uncertainty
    ax.fill_between(df_imp.loc[mask_imp, 'date'],
                    df_imp.loc[mask_imp, 'PrIndex_ci_lower'],
                    df_imp.loc[mask_imp, 'PrIndex_ci_upper'],
                    alpha=0.3, color='#2E86AB', label='95% CI (imputed)')
    
    ax.plot(df_imp.loc[mask_imp, 'date'], df_imp.loc[mask_imp, 'PrIndex'],
            'o-', color='#2E86AB', markersize=4, linewidth=1.5, alpha=0.7,
            label='Imputed (median)')
    
    ax.plot(df_orig.loc[mask_known, 'date'], df_orig.loc[mask_known, 'PrIndex'],
            's-', color='#D44D5C', markersize=6, linewidth=2, 
            label='Observed')
    
    ax.axvline(x=pd.to_datetime('2022-07-01'), color='black', 
               linestyle='--', linewidth=1.5, alpha=0.7, label='Monitoring start')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('PrIndex', fontsize=12)
    ax.set_title('a) PrIndex: Observed (2022-2025) and Imputed (2015-2022) with 95% CI', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add uncertainty annotation
    mean_cv = df_imp.loc[mask_imp, 'PrIndex_cv'].mean()
    ax.text(0.02, 0.98, f'Mean CV: {mean_cv:.3f}\nImputed: {mask_imp.sum()} months',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # CnIndex time series
    ax = axes[1]
    
    ax.fill_between(df_imp.loc[mask_imp, 'date'],
                    df_imp.loc[mask_imp, 'CnIndex_ci_lower'],
                    df_imp.loc[mask_imp, 'CnIndex_ci_upper'],
                    alpha=0.3, color='#A23B72', label='95% CI (imputed)')
    
    ax.plot(df_imp.loc[mask_imp, 'date'], df_imp.loc[mask_imp, 'CnIndex'],
            'o-', color='#A23B72', markersize=4, linewidth=1.5, alpha=0.7,
            label='Imputed (median)')
    
    ax.plot(df_orig.loc[mask_known, 'date'], df_orig.loc[mask_known, 'CnIndex'],
            's-', color='#D44D5C', markersize=6, linewidth=2,
            label='Observed')
    
    ax.axvline(x=pd.to_datetime('2022-07-01'), color='black',
               linestyle='--', linewidth=1.5, alpha=0.7, label='Monitoring start')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('CnIndex', fontsize=12)
    ax.set_title('b) CnIndex: Observed (2022-2025) and Imputed (2015-2022) with 95% CI',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    mean_cv = df_imp.loc[mask_imp, 'CnIndex_cv'].mean()
    ax.text(0.02, 0.98, f'Mean CV: {mean_cv:.3f}\nImputed: {mask_imp.sum()} months',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    for fmt in CONFIG['fig_format']:
        fig2.savefig(os.path.join(fig_dir, f'figure2_timeseries_imputation.{fmt}'),
                    dpi=CONFIG['fig_dpi'], bbox_inches='tight')
    plt.close(fig2)
    
    # Figure 3: Distribution comparison
    fig3, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # PrIndex histogram
    ax = axes[0, 0]
    ax.hist(df_orig.loc[mask_known, 'PrIndex'].dropna(), bins=15, alpha=0.7,
            color='#D44D5C', edgecolor='black', linewidth=1.2,
            label=f'Observed (n={mask_known.sum()})', density=True)
    ax.hist(df_imp.loc[mask_imp, 'PrIndex'], bins=15, alpha=0.5,
            color='#2E86AB', edgecolor='black', linewidth=1.2,
            label=f'Imputed (n={mask_imp.sum()})', density=True)
    ax.set_xlabel('PrIndex', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('a) PrIndex: Distribution Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Q-Q plot for PrIndex
    ax = axes[0, 1]
    from scipy import stats
    stats.probplot(df_imp.loc[mask_imp, 'PrIndex'], dist="norm", plot=ax)
    ax.set_title('b) PrIndex: Q-Q Plot (Imputed)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # CnIndex histogram
    ax = axes[1, 0]
    ax.hist(df_orig.loc[mask_known, 'CnIndex'].dropna(), bins=15, alpha=0.7,
            color='#D44D5C', edgecolor='black', linewidth=1.2,
            label=f'Observed (n={mask_known.sum()})', density=True)
    ax.hist(df_imp.loc[mask_imp, 'CnIndex'], bins=15, alpha=0.5,
            color='#A23B72', edgecolor='black', linewidth=1.2,
            label=f'Imputed (n={mask_imp.sum()})', density=True)
    ax.set_xlabel('CnIndex', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('c) CnIndex: Distribution Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Q-Q plot for CnIndex
    ax = axes[1, 1]
    stats.probplot(df_imp.loc[mask_imp, 'CnIndex'], dist="norm", plot=ax)
    ax.set_title('d) CnIndex: Q-Q Plot (Imputed)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    for fmt in CONFIG['fig_format']:
        fig3.savefig(os.path.join(fig_dir, f'figure3_distributions.{fmt}'),
                    dpi=CONFIG['fig_dpi'], bbox_inches='tight')
    plt.close(fig3)
    
    # Figure 4: Uncertainty heatmap
    fig4, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # PrIndex uncertainty by year-month
    ax = axes[0]
    df_heat = df_imp[mask_imp].copy()
    df_heat['year_month'] = df_heat['date'].dt.strftime('%Y-%m')
    
    pivot_pr = df_heat.pivot_table(values='PrIndex_cv', index='Year', columns='Month')
    
    im = ax.imshow(pivot_pr.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=0.3)
    ax.set_xticks(range(12))
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_yticks(range(len(pivot_pr.index)))
    ax.set_yticklabels(pivot_pr.index)
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Year', fontsize=12)
    ax.set_title('a) PrIndex: Uncertainty (CV) by Year-Month', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Coefficient of Variation')
    
    # CnIndex uncertainty by year-month
    ax = axes[1]
    pivot_cn = df_heat.pivot_table(values='CnIndex_cv', index='Year', columns='Month')
    
    im = ax.imshow(pivot_cn.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=0.3)
    ax.set_xticks(range(12))
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.set_yticks(range(len(pivot_cn.index)))
    ax.set_yticklabels(pivot_cn.index)
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Year', fontsize=12)
    ax.set_title('b) CnIndex: Uncertainty (CV) by Year-Month', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Coefficient of Variation')
    
    plt.tight_layout()
    
    for fmt in CONFIG['fig_format']:
        fig4.savefig(os.path.join(fig_dir, f'figure4_uncertainty_heatmap.{fmt}'),
                    dpi=CONFIG['fig_dpi'], bbox_inches='tight')
    plt.close(fig4)
    
    return fig1, fig2, fig3, fig4


# ============================================================
# STATISTICAL TABLES
# ============================================================

def save_statistical_tables(df_imp, df_orig, pr_params, cn_params, 
                           seasonal, trends, validation):
    """Save publication-quality statistical tables."""
    
    table_dir = os.path.join(CONFIG['output_dir'], 'tables')
    
    # Table 1: Power law parameters
    table1 = pd.DataFrame({
        'Parameter': ['a (scale)', 'b (exponent)', 'R²', 'n', 'Residual SD', 'AR(1) φ'],
        'PrIndex': [
            f"{pr_params['a']:.3f} [{pr_params['a_ci'][0]:.3f}, {pr_params['a_ci'][1]:.3f}]",
            f"{pr_params['b']:.3f} [{pr_params['b_ci'][0]:.3f}, {pr_params['b_ci'][1]:.3f}]",
            f"{pr_params['r2']:.3f}",
            f"{pr_params['n_samples']}",
            f"{pr_params['residual_std']:.3f}",
            f"{pr_params['acf_lag1']:.3f}"
        ],
        'CnIndex': [
            f"{cn_params['a']:.3f} [{cn_params['a_ci'][0]:.3f}, {cn_params['a_ci'][1]:.3f}]",
            f"{cn_params['b']:.3f} [{cn_params['b_ci'][0]:.3f}, {cn_params['b_ci'][1]:.3f}]",
            f"{cn_params['r2']:.3f}",
            f"{cn_params['n_samples']}",
            f"{cn_params['residual_std']:.3f}",
            f"{cn_params['acf_lag1']:.3f}"
        ]
    })
    
    table1.to_csv(os.path.join(table_dir, 'table1_power_law_params.csv'), index=False)
    table1.to_latex(os.path.join(table_dir, 'table1_power_law_params.tex'), 
                    index=False, caption='Power Law Parameters with 95% CI')
    
    # Table 2: Seasonal factors
    table2 = pd.DataFrame({
        'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        'PrIndex_Factor': [f"{seasonal['pr_factor'][m]:.3f}" for m in range(1, 13)],
        'PrIndex_CI': [f"[{seasonal['pr_ci_lower'][m]:.3f}, {seasonal['pr_ci_upper'][m]:.3f}]" 
                      for m in range(1, 13)],
        'CnIndex_Factor': [f"{seasonal['cn_factor'][m]:.3f}" for m in range(1, 13)],
        'CnIndex_CI': [f"[{seasonal['cn_ci_lower'][m]:.3f}, {seasonal['cn_ci_upper'][m]:.3f}]" 
                      for m in range(1, 13)]
    })
    
    table2.to_csv(os.path.join(table_dir, 'table2_seasonal_factors.csv'), index=False)
    table2.to_latex(os.path.join(table_dir, 'table2_seasonal_factors.tex'),
                   index=False, caption='Seasonal Adjustment Factors (Multiplicative)')
    
    # Table 3: Trend analysis
    table3 = pd.DataFrame({
        'Index': ['PrIndex', 'CnIndex'],
        'Monthly Trend (log)': [f"{trends['pr_trend']:.4f} ± {trends['pr_trend_se']:.4f}" ,
                               f"{trends['cn_trend']:.4f} ± {trends['cn_trend_se']:.4f}"],
        'Monthly Change (%)': [f"{trends['pr_trend_percent']:.2f}%",
                              f"{trends['cn_trend_percent']:.2f}%"],
        'p-value': [f"{trends['pr_trend_p']:.4f}", f"{trends['cn_trend_p']:.4f}"],
        'Significant': ['Yes' if trends['pr_trend_p'] < 0.05 else 'No',
                       'Yes' if trends['cn_trend_p'] < 0.05 else 'No']
    })
    
    table3.to_csv(os.path.join(table_dir, 'table3_trend_analysis.csv'), index=False)
    table3.to_latex(os.path.join(table_dir, 'table3_trend_analysis.tex'),
                   index=False, caption='Temporal Trend Analysis (2022-2025)')
    
    # Table 4: Imputation summary
    mask_imp = df_imp['imputed']
    
    table4 = pd.DataFrame({
        'Statistic': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', 'Q1', 'Q3', 'Mean CV'],
        'PrIndex_Imputed': [
            f"{df_imp.loc[mask_imp, 'PrIndex'].mean():.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].median():.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].std():.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].min():.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].max():.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].quantile(0.25):.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex'].quantile(0.75):.2f}",
            f"{df_imp.loc[mask_imp, 'PrIndex_cv'].mean():.3f}"
        ],
        'CnIndex_Imputed': [
            f"{df_imp.loc[mask_imp, 'CnIndex'].mean():.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].median():.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].std():.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].min():.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].max():.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].quantile(0.25):.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex'].quantile(0.75):.2f}",
            f"{df_imp.loc[mask_imp, 'CnIndex_cv'].mean():.3f}"
        ],
        'PrIndex_Observed': [
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].mean():.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].median():.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].std():.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].min():.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].max():.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].quantile(0.25):.2f}",
            f"{df_orig.loc[df_orig['PrIndex_known'], 'PrIndex'].quantile(0.75):.2f}",
            'N/A'
        ],
        'CnIndex_Observed': [
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].mean():.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].median():.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].std():.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].min():.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].max():.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].quantile(0.25):.2f}",
            f"{df_orig.loc[df_orig['CnIndex_known'], 'CnIndex'].quantile(0.75):.2f}",
            'N/A'
        ]
    })
    
    table4.to_csv(os.path.join(table_dir, 'table4_imputation_summary.csv'), index=False)
    table4.to_latex(os.path.join(table_dir, 'table4_imputation_summary.tex'),
                   index=False, caption='Summary Statistics: Imputed vs Observed')
    
    # Table 5: Validation tests
    table5 = pd.DataFrame({
        'Test': ['Kolmogorov-Smirnov', 't-test (means)', 'F-test (variances)',
                'Power Law Slope', 'R²'],
        'PrIndex_Statistic': [
            f"{validation['ks_pr_stat']:.4f}",
            f"{validation['t_pr_stat']:.4f}",
            f"{validation['f_pr']:.4f}",
            f"{validation['pr_slope_after']:.4f}",
            f"{validation['pr_r2_after']:.4f}"
        ],
        'PrIndex_p-value': [
            f"{validation['ks_pr_p']:.4f}",
            f"{validation['t_pr_p']:.4f}",
            f"{validation['f_pr_p']:.4f}",
            'N/A',
            'N/A'
        ],
        'CnIndex_Statistic': [
            f"{validation['ks_cn_stat']:.4f}",
            f"{validation['t_cn_stat']:.4f}",
            f"{validation['f_cn']:.4f}",
            f"{validation['cn_slope_after']:.4f}",
            f"{validation['cn_r2_after']:.4f}"
        ],
        'CnIndex_p-value': [
            f"{validation['ks_cn_p']:.4f}",
            f"{validation['t_cn_p']:.4f}",
            f"{validation['f_cn_p']:.4f}",
            'N/A',
            'N/A'
        ]
    })
    
    table5.to_csv(os.path.join(table_dir, 'table5_validation_tests.csv'), index=False)
    table5.to_latex(os.path.join(table_dir, 'table5_validation_tests.tex'),
                   index=False, caption='Statistical Validation of Imputation')
    
    return table1, table2, table3, table4, table5


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main execution function."""
    
    print("\n" + "="*80)
    print("PrIndex AND CnIndex SCIENTIFIC IMPUTATION")
    print("Power-Law Relationships with Uncertainty Quantification")
    print("="*80)
    
    # Load data
    df = load_and_preprocess_data(CONFIG['data_path'])
    df_orig = df.copy()
    
    # Known data for model fitting
    df_known = df[df['both_known']].copy()
    
    # 1. Fit power laws
    print(f"\n{'='*80}")
    print("FITTING POWER-LAW RELATIONSHIPS")
    print(f"{'='*80}")
    
    pr_params = fit_power_law_bootstrap(df_known['RainDays'], df_known['PrIndex'], 
                                       n_bootstrap=1000)
    cn_params = fit_power_law_bootstrap(df_known['PrIndex'], df_known['CnIndex'],
                                       n_bootstrap=1000)
    
    # 2. Extract seasonal patterns
    seasonal = extract_seasonal_patterns(df_known)
    
    # 3. Analyze trends
    trends = analyze_trends(df_known)
    
    # 4. Multiple imputation
    df_imp, all_pr_imp, all_cn_imp = impute_with_uncertainty(
        df, pr_params, cn_params, seasonal, trends,
        n_simulations=CONFIG['n_simulations']
    )
    
    # 5. Validation
    validation = validate_imputation(df_imp, df_orig, pr_params, cn_params)
    
    # 6. Save complete dataset
    output_csv = os.path.join(CONFIG['output_dir'], 'pr_cn_imputed_complete.csv')
    df_imp.to_csv(output_csv, index=False)
    print(f"\n✓ Saved complete dataset: {output_csv}")
    
    # 7. Create publication figures
    print(f"\n{'='*80}")
    print("GENERATING PUBLICATION-QUALITY FIGURES")
    print(f"{'='*80}")
    
    create_publication_figures(df_imp, df_orig, pr_params, cn_params,
                              seasonal, trends, all_pr_imp, all_cn_imp)
    
    # 8. Save statistical tables
    print("\nGENERATING STATISTICAL TABLES")
    save_statistical_tables(df_imp, df_orig, pr_params, cn_params,
                           seasonal, trends, validation)
    
    # 9. Generate summary report
    print(f"\n{'='*80}")
    print("IMPUTATION SUMMARY REPORT")
    print(f"{'='*80}")
    print(f"\nPower Law Relationships:")
    print(f"  Pr = {pr_params['a']:.3f} × RainDays^{pr_params['b']:.3f}  (R² = {pr_params['r2']:.3f})")
    print(f"  95% CI: a [{pr_params['a_ci'][0]:.3f}, {pr_params['a_ci'][1]:.3f}], "
          f"b [{pr_params['b_ci'][0]:.3f}, {pr_params['b_ci'][1]:.3f}]")
    print(f"  Cn = {cn_params['a']:.3f} × Pr^{cn_params['b']:.3f}  (R² = {cn_params['r2']:.3f})")
    print(f"  95% CI: a [{cn_params['a_ci'][0]:.3f}, {cn_params['a_ci'][1]:.3f}], "
          f"b [{cn_params['b_ci'][0]:.3f}, {cn_params['b_ci'][1]:.3f}]")
    
    print(f"\nSeasonal Factors Range:")
    print(f"  PrIndex: {seasonal['pr_factor'].min():.3f} - {seasonal['pr_factor'].max():.3f}")
    print(f"  CnIndex: {seasonal['cn_factor'].min():.3f} - {seasonal['cn_factor'].max():.3f}")
    
    print(f"\nTemporal Trends (per month):")
    print(f"  PrIndex: {trends['pr_trend_percent']:.2f}%  (p = {trends['pr_trend_p']:.4f})")
    print(f"  CnIndex: {trends['cn_trend_percent']:.2f}%  (p = {trends['cn_trend_p']:.4f})")
    
    mask_imp = df_imp['imputed']
    print(f"\nImputation Uncertainty:")
    print(f"  PrIndex - Mean CV: {df_imp.loc[mask_imp, 'PrIndex_cv'].mean():.3f}")
    print(f"  CnIndex - Mean CV: {df_imp.loc[mask_imp, 'CnIndex_cv'].mean():.3f}")
    
    print(f"\nValidation Tests:")
    print(f"  PrIndex KS test: D={validation['ks_pr_stat']:.4f}, p={validation['ks_pr_p']:.4f}")
    print(f"  CnIndex KS test: D={validation['ks_cn_stat']:.4f}, p={validation['ks_cn_p']:.4f}")
    
    print(f"\n{'='*80}")
    print("✓ IMPUTATION COMPLETE")
    print(f"✓ All outputs saved to: {CONFIG['output_dir']}")
    print(f"{'='*80}")
    
    return df_imp, validation


if __name__ == "__main__":
    df_imputed, validation = main()