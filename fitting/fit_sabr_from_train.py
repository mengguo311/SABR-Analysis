#!/usr/bin/env python3
"""
Fit a two-asset SABR-style generator from historical daily data.

This version implements Decoupled Calibration with the following advanced features:
  - Asset 2 (Yield) dynamics: Hull-White (Vasicek) mean-reverting drift:
      dY2(t) = kappa_y2 * (theta_y2 - Y2(t)) * dt + alpha2 * (Y2(t) + shift_b)^beta2 * dW_S2(t)
  - Dynamic correlation feedback (Regime Switching):
      rho_12(t) = rho_panic + (rho_normal - rho_panic) / (1 + exp(vol_sensitivity * (alpha1(t) - alpha_threshold)))
    which dynamically shifts the stock-bond correlation to negative during stock vol panics.
  - Linear/CEV exponents (beta1/beta2) and shift parameter (shift_b) for negative rates support.

Data assumptions:
  - col1 (sp500): S&P500 daily log-returns
  - col2 (DGS10): US 10Y Treasury yield daily differences (absolute, ~0.01 scale)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.stats import kurtosis, skew

# Insert current directory to sys.path to import SABR
sys.path.insert(0, str(Path(__file__).resolve().parent))
from SABR import SabrParams, reconstruct_historical_y2, simulate_sabr_with_shocks, simulate_sabr

TRADING_DAYS = 252
# Keep local EPS if needed, but it's also imported/defined in SABR
EPS = 1e-12


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def estimate_vasicek_params(y2_levels: np.ndarray, dt: float) -> tuple[float, float]:
    """
    Estimate Vasicek/Hull-White mean reversion speed (kappa) and center (theta)
    using OLS on historical yield levels.
    dy_t = kappa * (theta - y_t) * dt + e_t
    => y_{t+1} - y_t = (kappa * theta * dt) - (kappa * dt) * y_t + e_t
    Let regression be dy_t = beta0 + beta1 * y_t
    Then kappa = -beta1 / dt
         theta = -beta0 / beta1
    """
    dy = np.diff(y2_levels)
    y_lag = y2_levels[:-1]
    
    # OLS regression of dy on y_lag
    # dy = beta0 + beta1 * y_lag
    A = np.vstack([np.ones_like(y_lag), y_lag]).T
    beta0, beta1 = np.linalg.lstsq(A, dy, rcond=None)[0]
    
    kappa = -beta1 / dt
    theta = -beta0 / beta1 if abs(beta1) > EPS else np.mean(y2_levels)
    
    # Clip parameters to reasonable economic bounds
    kappa = float(np.clip(kappa, 0.01, 2.0))
    theta = float(np.clip(theta, 1.0, 10.0))  # between 1% and 10%
    return kappa, theta


def read_returns(path: Path, col1: str, col2: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    missing = [col for col in [col1, col2] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns {missing}; got {list(df.columns)}")

    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[[col1, col2]].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def winsorize_frame(df: pd.DataFrame, tail: float) -> pd.DataFrame:
    if tail <= 0.0:
        return df.copy()
    lower = df.quantile(tail)
    upper = df.quantile(1.0 - tail)
    return df.clip(lower=lower, upper=upper, axis="columns")


def autocorr_abs(values: np.ndarray, lag: int) -> float:
    if len(values) <= lag + 2:
        return 0.0
    a = np.abs(values)
    return corr(a[:-lag], a[lag:])


def corr(x: np.ndarray, y: np.ndarray) -> float:
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    x = x[:n]
    y = y[:n]
    sx = np.std(x, ddof=1)
    sy = np.std(y, ddof=1)
    if sx < EPS or sy < EPS:
        return 0.0
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return np.array([], dtype=float)
    s = pd.Series(values)
    return s.rolling(window).std().dropna().to_numpy()


def rolling_corr(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    if min(len(x), len(y)) < window:
        return np.array([], dtype=float)
    sx = pd.Series(x)
    sy = pd.Series(y)
    return sx.rolling(window).corr(sy).dropna().to_numpy()


def feature_set(x: np.ndarray, y: np.ndarray, y2_level: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y2_level = np.asarray(y2_level, dtype=float)
    
    vol20_x = rolling_std(x, 20)
    vol20_y = rolling_std(y, 20)
    vol60_x = rolling_std(x, 60)
    vol60_y = rolling_std(y, 60)
    rcorr60 = rolling_corr(x, y, 60)

    # --- Cross-asset dynamic features ---
    lead_lag_21 = corr(y[:-1], x[1:]) if len(x) > 2 else 0.0
    lead_lag_12 = corr(x[:-1], y[1:]) if len(x) > 2 else 0.0
    q10 = np.quantile(x, 0.10) if len(x) > 20 else -np.inf
    mask_stress = x <= q10
    tail_corr = corr(x[mask_stress], y[mask_stress]) if mask_stress.sum() > 5 else 0.0
    n_vol = min(len(vol20_x), len(vol20_y))
    vol_cross_corr = corr(vol20_x[:n_vol], vol20_y[:n_vol]) if n_vol > 5 else 0.0

    return {
        "mean1": float(np.mean(x)),
        "mean2": float(np.mean(y)),
        "std1": float(np.std(x, ddof=1)),
        "std2": float(np.std(y, ddof=1)),
        "skew1": float(skew(x, bias=False)),
        "skew2": float(skew(y, bias=False)),
        "kurt1": float(kurtosis(x, fisher=True, bias=False)),
        "kurt2": float(kurtosis(y, fisher=True, bias=False)),
        "q01_1": float(np.quantile(x, 0.01)),
        "q01_2": float(np.quantile(y, 0.01)),
        "q05_1": float(np.quantile(x, 0.05)),
        "q05_2": float(np.quantile(y, 0.05)),
        "q95_1": float(np.quantile(x, 0.95)),
        "q95_2": float(np.quantile(y, 0.95)),
        "q99_1": float(np.quantile(x, 0.99)),
        "q99_2": float(np.quantile(y, 0.99)),
        "corr12": corr(x, y),
        "abs_acf1_1": autocorr_abs(x, 1),
        "abs_acf1_5": autocorr_abs(x, 5),
        "abs_acf1_20": autocorr_abs(x, 20),
        "abs_acf2_1": autocorr_abs(y, 1),
        "abs_acf2_5": autocorr_abs(y, 5),
        "abs_acf2_20": autocorr_abs(y, 20),
        "vol20_mean1": float(np.mean(vol20_x)) if len(vol20_x) else 0.0,
        "vol20_mean2": float(np.mean(vol20_y)) if len(vol20_y) else 0.0,
        "vol20_std1": float(np.std(vol20_x, ddof=1)) if len(vol20_x) > 1 else 0.0,
        "vol20_std2": float(np.std(vol20_y, ddof=1)) if len(vol20_y) > 1 else 0.0,
        "vol60_mean1": float(np.mean(vol60_x)) if len(vol60_x) else 0.0,
        "vol60_mean2": float(np.mean(vol60_y)) if len(vol60_y) else 0.0,
        "vol60_std1": float(np.std(vol60_x, ddof=1)) if len(vol60_x) > 1 else 0.0,
        "vol60_std2": float(np.std(vol60_y, ddof=1)) if len(vol60_y) > 1 else 0.0,
        "rolling_corr60_mean": float(np.mean(rcorr60)) if len(rcorr60) else 0.0,
        "rolling_corr60_std": float(np.std(rcorr60, ddof=1)) if len(rcorr60) > 1 else 0.0,
        "rolling_corr60_min": float(np.min(rcorr60)) if len(rcorr60) else 0.0,
        "leverage1": corr(x[:-1], np.abs(x[1:])) if len(x) > 2 else 0.0,
        "leverage2": corr(y[:-1], np.abs(y[1:])) if len(y) > 2 else 0.0,
        "lead_lag_21": lead_lag_21,
        "lead_lag_12": lead_lag_12,
        "tail_corr": tail_corr,
        "vol_cross_corr": vol_cross_corr,
        
        # --- Yield level features ---
        "y2_mean": float(np.mean(y2_level)),
        "y2_std": float(np.std(y2_level, ddof=1)) if len(y2_level) > 1 else 0.0,
        "y2_min": float(np.min(y2_level)),
        "y2_max": float(np.max(y2_level)),
    }


def feature_scales(target: dict[str, float]) -> dict[str, float]:
    s1 = max(abs(target["std1"]), EPS)
    s2 = max(abs(target["std2"]), EPS)
    scales: dict[str, float] = {}
    for key in target:
        if key.endswith("_1") or key.endswith("1"):
            scales[key] = s1
        elif key.endswith("_2") or key.endswith("2"):
            scales[key] = s2
        else:
            scales[key] = 1.0

    for key in target:
        if "corr" in key or "acf" in key or "leverage" in key:
            scales[key] = 0.25
        elif "skew" in key:
            scales[key] = max(abs(target.get(key, 0.0)), 0.3)
        elif "kurt" in key:
            scales[key] = max(abs(target.get(key, 0.0)), 1.0)
            
    # Yield level scales
    s_y2 = max(abs(target.get("y2_std", 1.0)), EPS)
    scales["y2_mean"] = s_y2
    scales["y2_std"] = s_y2
    scales["y2_min"] = s_y2
    scales["y2_max"] = s_y2
    scales["rolling_corr60_min"] = 0.25
    return scales


def objective_from_features(
    simulated: dict[str, float],
    target: dict[str, float],
    scales: dict[str, float],
) -> float:
    weights = {
        # --- Cross-asset correlation (Stock-Bond economic relations) ---
        "corr12": 5.0,
        "rolling_corr60_mean": 4.0,
        "rolling_corr60_std": 2.0,
        "rolling_corr60_min": 4.0,
        "lead_lag_21": 3.0,
        "lead_lag_12": 3.0,
        "tail_corr": 2.5,
        "vol_cross_corr": 4.0,
        # --- Growth trend ---
        "mean1": 1.0,
        "mean2": 1.5,
        # --- Volatility levels ---
        "std1": 8.0,
        "std2": 5.0,
        # --- Skewness & Leverage ---
        "skew1": 8.0,
        "skew2": 3.0,
        "leverage1": 10.0,
        "leverage2": 1.5,
        # --- Rolling Volatility ---
        "vol20_mean1": 6.0,
        "vol20_mean2": 3.0,
        "vol60_mean1": 2.0,
        "vol60_mean2": 2.0,
        "vol20_std1": 2.0,
        "vol20_std2": 2.0,
        "vol60_std1": 1.5,
        "vol60_std2": 1.5,
        # --- Kurtosis ---
        "kurt1": 0.8,
        "kurt2": 0.8,
        # --- Autocorrelation ---
        "abs_acf1_1": 1.5,
        "abs_acf1_5": 1.0,
        "abs_acf1_20": 0.5,
        "abs_acf2_1": 1.5,
        "abs_acf2_5": 1.0,
        "abs_acf2_20": 0.5,
        # --- Quantiles ---
        "q01_1": 2.0, "q01_2": 1.0,
        "q05_1": 0.8, "q05_2": 0.8,
        "q95_1": 0.8, "q95_2": 0.8,
        "q99_1": 2.0, "q99_2": 1.0,
        
        # --- Yield level stability (high weight to enforce Vasicek mean-reversion) ---
        "y2_mean": 15.0,
        "y2_std": 4.0,
        "y2_min": 15.0,
        "y2_max": 15.0,
    }
    loss = 0.0
    for key, target_value in target.items():
        simulated_value = simulated.get(key, 0.0)
        if not np.isfinite(simulated_value):
            return 1e12
        err = (simulated_value - target_value) / max(scales.get(key, 1.0), EPS)
        loss += weights.get(key, 1.0) * err * err
        
    # Skewness direction penalty for Stock
    sim_skew1 = simulated.get("skew1", 0.0)
    if sim_skew1 > 0:
        loss += 10.0 * sim_skew1 * sim_skew1
        
    # Leverage direction penalty for Stock
    sim_lev1 = simulated.get("leverage1", 0.0)
    if sim_lev1 > 0:
        loss += 8.0 * sim_lev1 * sim_lev1
        
    return float(loss / len(target))


def vector_to_params(
    theta: np.ndarray, 
    mu1: float, 
    mu2: float, 
    kappa_y2: float, 
    theta_y2: float,
    shift_b: float,
    vol_sensitivity: float,
    beta1: float,
    beta2: float
) -> SabrParams:
    """Map 11-dim vector to SabrParams. beta1 and beta2 fixed.
    alpha_threshold and vol_sensitivity are set to dummy values (0.0)
    since the macro correlation switch is now time-based, not vol-triggered."""
    return SabrParams(
        mu1=mu1,
        mu2=mu2,
        alpha1_0=float(theta[0]),
        alpha2_0=float(theta[1]),
        nu1=float(theta[2]),
        nu2=float(theta[3]),
        rho1=float(theta[4]),
        rho2=float(theta[5]),
        rho_12=float(theta[6]),  # mapped to rho_normal
        beta1=beta1,
        beta2=beta2,
        kappa1=float(theta[9]),
        kappa2=float(theta[10]),
        kappa_y2=kappa_y2,
        theta_y2=theta_y2,
        shift_b=shift_b,
        rho_normal=float(theta[6]),
        rho_panic=float(theta[7]),
        alpha_threshold=0.0,     # dummy: macro switch is time-based
        vol_sensitivity=0.0,     # dummy: macro switch is time-based
    )


def params_to_vector(params: SabrParams) -> np.ndarray:
    return np.array([
        params.alpha1_0,
        params.alpha2_0,
        params.nu1,
        params.nu2,
        params.rho1,
        params.rho2,
        params.rho_normal,
        params.rho_panic,
        params.alpha_threshold,
        params.kappa1,
        params.kappa2,
    ], dtype=float)


# simulate_sabr_with_shocks and simulate_sabr are imported from SABR


def average_simulated_features(params: SabrParams, shocks: np.ndarray, y2_0: float) -> dict[str, float]:
    ret1, ret2, _, Y2 = simulate_sabr_with_shocks(params, shocks, y2_0)
    features = [feature_set(ret1[i], ret2[i], Y2[i]) for i in range(ret1.shape[0])]
    return {key: float(np.mean([f[key] for f in features])) for key in features[0]}


def initial_params(
    target: dict[str, float], 
    mu2_override: float | None = None,
    kappa_y2: float = 0.15,
    theta_y2: float = 3.5,
    shift_b: float = 8.0,
    vol_sensitivity: float = 15.0,
    beta1: float = 1.0,
    beta2: float = 1.0
) -> SabrParams:
    alpha1 = max(target["std1"] * np.sqrt(TRADING_DAYS), 1e-6)
    alpha2 = max(target["std2"] * np.sqrt(TRADING_DAYS), 1e-6)
    mu2 = mu2_override if mu2_override is not None else target["mean2"]
    return SabrParams(
        mu1=target["mean1"],
        mu2=mu2,
        alpha1_0=float(alpha1),
        alpha2_0=float(alpha2),
        nu1=0.35,
        nu2=0.35,
        rho1=clamp(target["leverage1"] * 2.0, -0.8, -0.10),
        rho2=clamp(target["leverage2"] * 2.0, -0.8, 0.4),
        rho_12=clamp(target["corr12"], -0.8, 0.8),
        beta1=beta1,
        beta2=beta2,
        kappa1=1.0,
        kappa2=1.0,
        kappa_y2=kappa_y2,
        theta_y2=theta_y2,
        shift_b=shift_b,
        rho_normal=clamp(target["corr12"], -0.8, 0.8),
        rho_panic=-0.45,
        alpha_threshold=0.20,
        vol_sensitivity=vol_sensitivity,
    )


def fit_params_scipy(
    target: dict[str, float],
    fit_steps: int,
    simulations: int,
    seed: int,
    maxiter: int,
    popsize: int,
    polish: bool,
    y2_0: float,
    kappa_y2: float,
    theta_y2: float,
    shift_b: float,
    vol_sensitivity: float,
    beta1: float,
    beta2: float,
    mu2_override: float | None = None,
) -> tuple[SabrParams, dict[str, float], float, dict[str, object]]:
    scales = feature_scales(target)
    start = initial_params(
        target, 
        mu2_override=mu2_override, 
        kappa_y2=kappa_y2, 
        theta_y2=theta_y2, 
        shift_b=shift_b, 
        vol_sensitivity=vol_sensitivity,
        beta1=beta1,
        beta2=beta2
    )
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(simulations, fit_steps, 4))

    alpha1_start = start.alpha1_0
    alpha2_start = start.alpha2_0
    
    # 11-dimensional optimization space bounds
    bounds = [
        (max(alpha1_start * 0.60, 1e-6), max(alpha1_start * 3.0, 1e-5)),  # alpha1_0
        (max(alpha2_start * 0.10, 1e-6), max(alpha2_start * 8.0, 1e-5)),  # alpha2_0
        (0.02, 2.5),       # nu1
        (0.02, 2.5),       # nu2
        (-0.90, -0.10),    # rho1
        (-0.999, 0.999),   # rho2
        (0.0, 0.85),       # rho_normal (forced positive correlation)
        (-0.85, -0.10),    # rho_panic  (forced negative correlation)
        (0.10, 0.40),      # alpha_threshold (dummy, not used in macro switch)
        (0.0, 5.0),        # kappa1
        (0.0, 5.0),        # kappa2
    ]

    def loss(theta: np.ndarray) -> float:
        params = vector_to_params(
            theta, 
            start.mu1, 
            start.mu2, 
            start.kappa_y2, 
            start.theta_y2, 
            start.shift_b, 
            start.vol_sensitivity,
            start.beta1,
            start.beta2
        )
        features = average_simulated_features(params, shocks, y2_0)
        return objective_from_features(features, target, scales)

    de_result = differential_evolution(
        loss,
        bounds=bounds,
        maxiter=maxiter,
        popsize=popsize,
        seed=seed,
        updating="immediate",
        workers=1,
        polish=False,
        tol=0.01,
        atol=0.0,
    )

    final_result = de_result
    if polish:
        local_result = minimize(
            loss,
            de_result.x,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-8},
        )
        if local_result.fun <= de_result.fun:
            final_result = local_result

    params = vector_to_params(
        final_result.x, 
        start.mu1, 
        start.mu2, 
        start.kappa_y2, 
        start.theta_y2, 
        start.shift_b, 
        start.vol_sensitivity,
        start.beta1,
        start.beta2
    )
    fitted_features = average_simulated_features(params, shocks, y2_0)
    final_loss = objective_from_features(fitted_features, target, scales)
    optimizer_info = {
        "method": "scipy.differential_evolution+L-BFGS-B" if polish else "scipy.differential_evolution",
        "differential_evolution_success": bool(de_result.success),
        "differential_evolution_message": str(de_result.message),
        "differential_evolution_fun": float(de_result.fun),
        "final_fun": float(final_loss),
        "maxiter": maxiter,
        "popsize": popsize,
    }
    return params, fitted_features, final_loss, optimizer_info


def write_generated_csv(path: Path, x: np.ndarray, y: np.ndarray, col1: str, col2: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"day": np.arange(1, len(x) + 1), col1: x, col2: y})
    df.to_csv(path, index=False)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def summarize_features(features: dict[str, float]) -> dict[str, float]:
    keys = [
        "mean1",
        "mean2",
        "std1",
        "std2",
        "skew1",
        "skew2",
        "kurt1",
        "kurt2",
        "corr12",
        "rolling_corr60_mean",
        "rolling_corr60_std",
        "rolling_corr60_min",
        "vol20_mean1",
        "vol20_mean2",
        "vol20_std1",
        "vol20_std2",
        "leverage1",
        "leverage2",
        "lead_lag_21",
        "lead_lag_12",
        "tail_corr",
        "vol_cross_corr",
        "y2_mean",
        "y2_std",
        "y2_min",
        "y2_max"
    ]
    return {key: features[key] for key in keys if key in features}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a two-asset SABR-style simulator directly to historical data with decoupled calibration.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- I/O ---
    io_group = parser.add_argument_group("I/O paths")
    io_group.add_argument("--input", default="/home/u00134/data/train_sp500_us10y.csv",
                          help="Input CSV (default: %(default)s)")
    io_group.add_argument("--output", default="/home/u00134/src/SABR_fitted_5y_returns.csv",
                          help="Output CSV (default: %(default)s)")
    io_group.add_argument("--params-output", default="/home/u00134/src/SABR_fitted_params.json",
                          help="Output JSON diagnostics (default: %(default)s)")
    io_group.add_argument("--col1", default="sp500",
                          help="Column name for asset1 (default: %(default)s)")
    io_group.add_argument("--col2", default="DGS10",
                          help="Column name for asset2 (default: %(default)s)")

    # --- Data preprocessing ---
    data_group = parser.add_argument_group("Data preprocessing")
    data_group.add_argument("--lookback-years", type=float, default=None,
                            help="Legacy option. Overrides both medium and short lookbacks.")
    data_group.add_argument("--lookback-long", type=float, default=60.0,
                            help="Lookback in years for long-term parameters (mu, kappa_y2, theta_y2) (default: 60.0)")
    data_group.add_argument("--lookback-medium", type=float, default=15.0,
                            help="Lookback in years for correlation regimes, vol-of-vol, leverage, etc. (default: 15.0)")
    data_group.add_argument("--lookback-short", type=float, default=2.0,
                            help="Lookback in years for simulation start volatilities (alpha_0) (default: 2.0)")
    data_group.add_argument("--no-lookback", action="store_true",
                            help="Use all available data without truncation")
    data_group.add_argument("--winsor-tail", type=float, default=0.005,
                            help="Winsorization tail fraction (default: %(default)s)")
    data_group.add_argument("--generate-years", type=float, default=5.0,
                            help="Length of generated output in years (default: %(default)s)")
    data_group.add_argument("--fit-years", type=float, default=10.0,
                            help="Simulation length during fitting in years (default: 10.0)")

    # --- Model control ---
    model_group = parser.add_argument_group("Model control")
    model_group.add_argument("--use-sample-drift-asset2", action="store_true",
                             help="Use sample mean for mu2 instead of 0")
    model_group.add_argument("--drift-mode", default="full-history",
                             choices=["sample", "full-history", "custom"],
                             help="How to determine mu1: 'sample' uses training window mean, "
                                  "'full-history' uses full CSV mean (default), "
                                  "'custom' uses --mu1-override value")
    model_group.add_argument("--mu1-override", type=float, default=None,
                             help="Custom mu1 value (only used when --drift-mode custom)")
    
    # Advanced Yield Parameters
    model_group.add_argument("--y2-0", type=float, default=4.0,
                             help="Initial yield level for Asset2 in %% (default: 4.0)")
    model_group.add_argument("--shift-b", type=float, default=8.0,
                             help="Yield shift displacement in % (default: 8.0)")
    model_group.add_argument("--vol-sensitivity", type=float, default=15.0,
                             help="Correlation switching slope parameter (default: 15.0)")
    model_group.add_argument("--beta1", type=float, default=1.0,
                             help="Stock CEV exponent (default: 1.0, lognormal)")
    model_group.add_argument("--beta2", type=float, default=1.0,
                             help="Yield CEV exponent (default: 1.0, lognormal Shifted)")
    model_group.add_argument("--kappa-y2", type=float, default=None,
                             help="Manual override for yield mean reversion speed (default: OLS estimated)")
    model_group.add_argument("--theta-y2", type=float, default=None,
                             help="Manual override for yield mean reversion center in %% (default: OLS estimated)")

    # --- Optimizer ---
    opt_group = parser.add_argument_group("Optimizer settings")
    opt_group.add_argument("--maxiter", type=int, default=80,
                           help="DE max iterations (default: 80)")
    opt_group.add_argument("--popsize", type=int, default=15,
                           help="DE population size multiplier (default: 15)")
    opt_group.add_argument("--simulations", type=int, default=48,
                           help="Monte Carlo paths per objective evaluation (default: 48)")
    opt_group.add_argument("--seed", type=int, default=2026,
                           help="Random seed (default: 2026)")
    opt_group.add_argument("--no-polish", action="store_true",
                           help="Skip L-BFGS-B local refinement after DE")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    params_path = Path(args.params_output)

    df_full = read_returns(input_path, args.col1, args.col2)
    if df_full.empty:
        raise ValueError(f"No usable rows found in {input_path}")

    # Legacy lookback years handling
    lookback_long = args.lookback_long
    lookback_medium = args.lookback_medium
    lookback_short = args.lookback_short
    if args.lookback_years is not None:
        print(f"Legacy option --lookback-years={args.lookback_years} specified; overriding medium and short lookbacks.")
        lookback_medium = args.lookback_years
        lookback_short = args.lookback_years

    # 1. Long Window
    df_long = df_full.copy()
    if not args.no_lookback and lookback_long > 0:
        lbl_days = int(round(lookback_long * TRADING_DAYS))
        if len(df_long) > lbl_days:
            df_long = df_long.iloc[-lbl_days:]
            print(f"Decoupled (Long): using last {lookback_long} years ({lbl_days} days)")
        else:
            print(f"Decoupled (Long): using full data ({len(df_long)} days)")
    else:
        print(f"Decoupled (Long): using full data ({len(df_long)} days)")

    # 2. Medium Window
    df_medium = df_full.copy()
    if not args.no_lookback and lookback_medium > 0:
        lbm_days = int(round(lookback_medium * TRADING_DAYS))
        if len(df_medium) > lbm_days:
            df_medium = df_medium.iloc[-lbm_days:]
            print(f"Decoupled (Medium): using last {lookback_medium} years ({lbm_days} days)")
        else:
            print(f"Decoupled (Medium): using full data ({len(df_medium)} days)")
    else:
        print(f"Decoupled (Medium): using full data ({len(df_medium)} days)")

    # 3. Short Window
    df_short = df_full.copy()
    if not args.no_lookback and lookback_short > 0:
        lbs_days = int(round(lookback_short * TRADING_DAYS))
        if len(df_short) > lbs_days:
            df_short = df_short.iloc[-lbs_days:]
            print(f"Decoupled (Short): using last {lookback_short} years ({lbs_days} days)")
        else:
            print(f"Decoupled (Short): using full data ({len(df_short)} days)")
    else:
        print(f"Decoupled (Short): using full data ({len(df_short)} days)")

    df_clean_long = winsorize_frame(df_long, args.winsor_tail)
    df_clean_medium = winsorize_frame(df_medium, args.winsor_tail)
    df_clean_short = winsorize_frame(df_short, args.winsor_tail)

    x_long = df_clean_long[args.col1].to_numpy(dtype=float)
    y_long = df_clean_long[args.col2].to_numpy(dtype=float)
    x_medium = df_clean_medium[args.col1].to_numpy(dtype=float)
    y_medium = df_clean_medium[args.col2].to_numpy(dtype=float)
    x_short = df_clean_short[args.col1].to_numpy(dtype=float)
    y_short = df_clean_short[args.col2].to_numpy(dtype=float)

    # Reconstruct yield levels for all windows backwards from args.y2_0
    Y2_long = reconstruct_historical_y2(y_long, args.y2_0)
    Y2_medium = reconstruct_historical_y2(y_medium, args.y2_0)
    Y2_short = reconstruct_historical_y2(y_short, args.y2_0)

    # Estimate Vasicek/Hull-White model parameters
    dt = 1.0 / TRADING_DAYS
    kappa_y2_est, theta_y2_est = estimate_vasicek_params(Y2_long, dt)
    
    kappa_y2 = args.kappa_y2 if args.kappa_y2 is not None else kappa_y2_est
    theta_y2 = args.theta_y2 if args.theta_y2 is not None else theta_y2_est
    
    print(f"Vasicek Parameter Calibration (Long Window):")
    print(f"  kappa_y2 (mean-reversion speed): {kappa_y2:.6f} (estimated: {kappa_y2_est:.6f})")
    print(f"  theta_y2 (mean-reversion center): {theta_y2:.4f}% (estimated: {theta_y2_est:.4f}%)")

    # Compute target features for all segments
    target_long = feature_set(x_long, y_long, Y2_long)
    target_medium = feature_set(x_medium, y_medium, Y2_medium)
    target_short = feature_set(x_short, y_short, Y2_short)

    # Combine target features (decoupled mapping)
    long_keys = {"mean1", "mean2", "y2_mean", "y2_std", "y2_min", "y2_max"}
    short_keys = {"std1", "std2", "vol20_mean1", "vol20_mean2", "vol60_mean1", "vol60_mean2"}
    target = {}
    for key in target_medium:
        if key in long_keys:
            target[key] = target_long[key]
        elif key in short_keys:
            target[key] = target_short[key]
        else:
            target[key] = target_medium[key]

    generate_steps = int(round(args.generate_years * TRADING_DAYS))
    if args.fit_years is not None:
        fit_steps = int(round(args.fit_years * TRADING_DAYS))
        print(f"Fit simulation length: {fit_steps} days ({args.fit_years} years)")
    else:
        fit_steps = generate_steps
        print(f"Fit simulation length: {fit_steps} days")

    # Stock drift determination
    if args.drift_mode == "full-history":
        mu1_value = target_long["mean1"]
        print(f"Drift mode: full-history -> mu1 = {mu1_value:.8f} (annualized: {mu1_value * 252:+.2%})")
        target["mean1"] = mu1_value
    elif args.drift_mode == "custom":
        if args.mu1_override is None:
            raise ValueError("--mu1-override is required when --drift-mode custom")
        mu1_value = args.mu1_override
        print(f"Drift mode: custom -> mu1 = {mu1_value:.8f} (annualized: {mu1_value * 252:+.2%})")
        target["mean1"] = mu1_value
    else:
        mu1_value = target["mean1"]
        print(f"Drift mode: sample -> mu1 = {mu1_value:.8f} (annualized: {mu1_value * 252:+.2%})")

    # Yield drift override
    mu2_override = None if args.use_sample_drift_asset2 else 0.0
    if mu2_override is not None:
        print(f"Model: mu2 forced to 0.0 (default; use --use-sample-drift-asset2 to override)")
    else:
        print(f"Model: mu2 = sample mean = {target['mean2']:.8f}")

    params, fitted_features, loss, optimizer_info = fit_params_scipy(
        target=target,
        fit_steps=fit_steps,
        simulations=args.simulations,
        seed=args.seed,
        mu2_override=mu2_override,
        maxiter=args.maxiter,
        popsize=args.popsize,
        polish=not args.no_polish,
        y2_0=args.y2_0,
        kappa_y2=kappa_y2,
        theta_y2=theta_y2,
        shift_b=args.shift_b,
        vol_sensitivity=args.vol_sensitivity,
        beta1=args.beta1,
        beta2=args.beta2,
    )

    generated_ret1, generated_ret2, generated_S1, generated_Y2 = simulate_sabr(
        params, generate_steps, args.seed + 900_000, args.y2_0
    )
    generated_features = feature_set(generated_ret1, generated_ret2, generated_Y2)
    write_generated_csv(output_path, generated_ret1, generated_ret2, args.col1, args.col2)

    payload = {
        "input": str(input_path),
        "output": str(output_path),
        "used_rows": int(len(df_clean_medium)),
        "date_range": [str(df_clean_medium.index[0].date()), str(df_clean_medium.index[-1].date())],
        "target_mode": "direct_full_sample",
        "fit_days": int(fit_steps),
        "window_days": int(generate_steps),
        "winsor_tail": args.winsor_tail,
        "optimizer": optimizer_info,
        "loss": float(loss),
        "params": asdict(params),
        "target_features": summarize_features(target),
        "fitted_average_features": summarize_features(fitted_features),
        "generated_features": summarize_features(generated_features),
        "simulations_per_objective": args.simulations,
        "decoupled_calibration": {
            "long_lookback_years": float(lookback_long),
            "long_rows": int(len(df_clean_long)),
            "long_date_range": [str(df_clean_long.index[0].date()), str(df_clean_long.index[-1].date())],
            "medium_lookback_years": float(lookback_medium),
            "medium_rows": int(len(df_clean_medium)),
            "medium_date_range": [str(df_clean_medium.index[0].date()), str(df_clean_medium.index[-1].date())],
            "short_lookback_years": float(lookback_short),
            "short_rows": int(len(df_clean_short)),
            "short_date_range": [str(df_clean_short.index[0].date()), str(df_clean_short.index[-1].date())]
        }
    }
    write_json(params_path, payload)

    print("Decoupled Calibration datasets:")
    print(f"  Long (drift/mu): {len(df_clean_long)} rows, {df_clean_long.index[0].date()} to {df_clean_long.index[-1].date()}")
    print(f"  Medium (cross/skew): {len(df_clean_medium)} rows, {df_clean_medium.index[0].date()} to {df_clean_medium.index[-1].date()}")
    print(f"  Short (vol level): {len(df_clean_short)} rows, {df_clean_short.index[0].date()} to {df_clean_short.index[-1].date()}")
    print(f"Best loss: {loss:.6f}")
    print("Fitted parameters:")
    for key, value in asdict(params).items():
        print(f"  {key}: {value:.8g}")
    print(f"Wrote generated returns to {output_path}")
    print(f"Wrote diagnostics to {params_path}")


if __name__ == "__main__":
    main()
