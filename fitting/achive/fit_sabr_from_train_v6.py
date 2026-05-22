#!/usr/bin/env python3
"""
Fit a two-asset SABR-style generator from historical daily data.

This version uses scipy and fits directly to the selected original sample. It no
longer builds rolling 5-year target windows; the whole cleaned input sample is
used as the calibration target, while the generated output length remains 5
trading years by default.

Data assumptions:
  - col1 (sp500): S&P500 daily log-returns
  - col2 (DGS10): US 10Y Treasury yield daily differences (absolute, ~0.01 scale)

Model features (v2):
  - beta1/beta2 optimizable (CEV exponent) for natural skewness
  - kappa1/kappa2 volatility mean-reversion (OU-type in log-alpha)
  - Rebalanced feature weights prioritising std, skew, leverage
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.stats import kurtosis, skew


TRADING_DAYS = 252
EPS = 1e-12


@dataclass
class SabrParams:
    mu1: float
    mu2: float
    alpha1_0: float
    alpha2_0: float
    nu1: float
    nu2: float
    rho1: float
    rho2: float
    rho_12: float
    beta1: float = 1.0
    beta2: float = 1.0
    kappa1: float = 0.0   # vol mean-reversion speed for asset 1 (0 = random walk)
    kappa2: float = 0.0   # vol mean-reversion speed for asset 2
    # v5 yield-level CEV dynamics — commented out in v6, reverting to constant-vol
    # yield_cev: float = 0.0    # CEV exponent (0=constant vol, 0.33=empirical, 0.5=CIR)
    # yield_floor: float = 0.0  # reflecting lower bound for yield level
    # Y2_0: float = 4.0         # initial yield level (%)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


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


def feature_set(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vol20_x = rolling_std(x, 20)
    vol20_y = rolling_std(y, 20)
    vol60_x = rolling_std(x, 60)
    vol60_y = rolling_std(y, 60)
    rcorr60 = rolling_corr(x, y, 60)

    # --- Cross-asset dynamic features ---
    # Lead-lag: does asset2 (rates) predict asset1 (stocks) next day?
    lead_lag_21 = corr(y[:-1], x[1:]) if len(x) > 2 else 0.0
    # Lead-lag: does asset1 predict asset2?
    lead_lag_12 = corr(x[:-1], y[1:]) if len(x) > 2 else 0.0
    # Tail correlation: correlation during asset1 stress (bottom 10%)
    q10 = np.quantile(x, 0.10) if len(x) > 20 else -np.inf
    mask_stress = x <= q10
    tail_corr = corr(x[mask_stress], y[mask_stress]) if mask_stress.sum() > 5 else 0.0
    # Vol cross-correlation: do volatility regimes co-move?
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
        "leverage1": corr(x[:-1], np.abs(x[1:])) if len(x) > 2 else 0.0,
        "leverage2": corr(y[:-1], np.abs(y[1:])) if len(y) > 2 else 0.0,
        # Cross-asset dynamics (stock-bond economic relationship)
        "lead_lag_21": lead_lag_21,     # rate change → next-day stock return
        "lead_lag_12": lead_lag_12,     # stock return → next-day rate change
        "tail_corr": tail_corr,         # correlation during stock stress
        "vol_cross_corr": vol_cross_corr,  # volatility regime co-movement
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
    return scales


def objective_from_features(
    simulated: dict[str, float],
    target: dict[str, float],
    scales: dict[str, float],
) -> float:
    weights = {
        # --- 最重要：跨資産相関（株債の経済関係） ---
        "corr12": 6.0,
        "rolling_corr60_mean": 4.0,
        "rolling_corr60_std": 2.0,
        "lead_lag_21": 3.0,          # 金利変動→翌日株式リターン
        "lead_lag_12": 3.0,          # 株式→翌日金利
        "tail_corr": 2.5,            # ストレス時の相関
        "vol_cross_corr": 4.0,       # ボラティリティ連動（v4: 2.5→4.0）
        # --- 高重要：成長トレンド（株式リスクプレミアム） ---
        "mean1": 2.0,
        "mean2": 1.5,
        # --- 最重要：波動率水準（v6: 権重引き上げ） ---
        "std1": 8.0,                # v6: 5.0→8.0  address 33% vol underestimation
        "std2": 5.0,
        # --- 最重要：偏度・杠杆（v6: 権重大幅引き上げ） ---
        "skew1": 7.0,               # v6: 5.0→7.0  force negative skewness
        "skew2": 3.0,
        "leverage1": 10.0,          # v6: 6.0→10.0  critical; all 6 decades confirm negative
        "leverage2": 1.5,
        # --- 高重要：滾動波動率（v6: 権重引き上げ） ---
        "vol20_mean1": 5.0,         # v6: 3.0→5.0  rolling vol mean also severely underfit
        "vol20_mean2": 3.0,
        "vol60_mean1": 2.0,
        "vol60_mean2": 2.0,
        "vol20_std1": 2.0,
        "vol20_std2": 2.0,
        "vol60_std1": 1.5,
        "vol60_std2": 1.5,
        # --- 低重要：峰度（避免過擬合） ---
        "kurt1": 0.8,
        "kurt2": 0.8,
        # --- v4: 自相関（波動率クラスタリング指標、明示的制御） ---
        "abs_acf1_1": 1.5,
        "abs_acf1_5": 1.0,
        "abs_acf1_20": 0.5,
        "abs_acf2_1": 1.5,
        "abs_acf2_5": 1.0,
        "abs_acf2_20": 0.5,
        # --- v4: 分位数（テール形状） ---
        "q01_1": 1.0, "q01_2": 1.0,
        "q05_1": 0.8, "q05_2": 0.8,
        "q95_1": 0.8, "q95_2": 0.8,
        "q99_1": 1.0, "q99_2": 1.0,
    }
    loss = 0.0
    for key, target_value in target.items():
        simulated_value = simulated.get(key, 0.0)
        if not np.isfinite(simulated_value):
            return 1e12
        err = (simulated_value - target_value) / max(scales.get(key, 1.0), EPS)
        loss += weights.get(key, 1.0) * err * err
    # v6: skew direction soft penalty — penalize positive stock skewness
    sim_skew1 = simulated.get("skew1", 0.0)
    if sim_skew1 > 0:
        loss += 5.0 * sim_skew1 * sim_skew1
    return float(loss / len(target))


def vector_to_params(theta: np.ndarray, mu1: float, mu2: float) -> SabrParams:
    """Map 9-dim vector to SabrParams. beta1 fixed at 1.0 (lognormal SABR)."""
    return SabrParams(
        mu1=mu1,
        mu2=mu2,
        alpha1_0=float(theta[0]),
        alpha2_0=float(theta[1]),
        nu1=float(theta[2]),
        nu2=float(theta[3]),
        rho1=float(theta[4]),
        rho2=float(theta[5]),
        rho_12=float(theta[6]),
        beta1=1.0,   # fixed: lognormal SABR for stocks
        beta2=1.0,   # legacy field
        kappa1=float(theta[7]),
        kappa2=float(theta[8]),
    )


def params_to_vector(params: SabrParams) -> np.ndarray:
    return np.array([
        params.alpha1_0,
        params.alpha2_0,
        params.nu1,
        params.nu2,
        params.rho1,
        params.rho2,
        params.rho_12,
        params.kappa1,
        params.kappa2,
    ], dtype=float)


def simulate_sabr_with_shocks(params: SabrParams, shocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    simulations, steps, _ = shocks.shape
    dt = 1.0 / TRADING_DAYS
    sqrt_dt = np.sqrt(dt)

    alpha1_0 = max(params.alpha1_0, EPS)
    alpha2_0 = max(params.alpha2_0, EPS)
    log_alpha1 = np.full(simulations, np.log(alpha1_0), dtype=float)
    log_alpha2 = np.full(simulations, np.log(alpha2_0), dtype=float)
    log_theta1 = np.log(alpha1_0)  # mean-reversion target = initial level
    log_theta2 = np.log(alpha2_0)
    ret1 = np.empty((simulations, steps), dtype=float)
    ret2 = np.empty((simulations, steps), dtype=float)

    rho1 = np.clip(params.rho1, -0.999, 0.999)
    rho2 = np.clip(params.rho2, -0.999, 0.999)
    rho_12 = np.clip(params.rho_12, -0.999, 0.999)
    nu1 = params.nu1
    nu2 = params.nu2
    kappa1 = params.kappa1
    kappa2 = params.kappa2
    beta1 = params.beta1
    beta2 = params.beta2

    z1 = shocks[:, :, 0]
    z2 = shocks[:, :, 1]
    z3 = shocks[:, :, 2]
    z4 = shocks[:, :, 3]

    dws1 = z1
    dwa1 = rho1 * z1 + np.sqrt(1.0 - rho1 * rho1) * z2
    dws2 = rho_12 * z1 + np.sqrt(1.0 - rho_12 * rho_12) * z3
    dwa2 = rho2 * dws2 + np.sqrt(1.0 - rho2 * rho2) * z4

    # S1 price level tracking (only needed when beta1 != 1.0)
    need_price1 = (beta1 < 0.999)
    S1 = np.full(simulations, 100.0, dtype=float) if need_price1 else None
    # v5 yield CEV disabled in v6 — constant vol for Asset2
    # use_yield_cev = (params.yield_cev > 0.001)
    # Y2 = np.full(simulations, params.Y2_0, dtype=float)
    # yield_floor_val = params.yield_floor
    # yield_cev_exp = params.yield_cev

    for t in range(steps):
        alpha1 = np.exp(log_alpha1)
        alpha2 = np.exp(log_alpha2)

        # --- Asset 1 return ---
        if need_price1:
            # CEV: dS = mu*S*dt + alpha * S^beta * dW
            s_beta = np.power(np.maximum(np.abs(S1), EPS), beta1)
            dS = params.mu1 * S1 * dt + alpha1 * s_beta * sqrt_dt * dws1[:, t]
            S1_new = np.maximum(S1 + dS, EPS)
            ret1[:, t] = np.log(S1_new / S1)
            S1 = S1_new
        else:
            # Lognormal SABR (beta=1): r = mu + alpha * sqrt(dt) * dW
            ret1[:, t] = params.mu1 + alpha1 * sqrt_dt * dws1[:, t]

        # --- Asset 2 return (v6: constant vol, yield CEV disabled) ---
        ret2[:, t] = params.mu2 + alpha2 * sqrt_dt * dws2[:, t]

        # --- Volatility update with OU mean-reversion in log-space ---
        log_alpha1 += kappa1 * (log_theta1 - log_alpha1) * dt \
                      - 0.5 * nu1 * nu1 * dt + nu1 * sqrt_dt * dwa1[:, t]
        log_alpha2 += kappa2 * (log_theta2 - log_alpha2) * dt \
                      - 0.5 * nu2 * nu2 * dt + nu2 * sqrt_dt * dwa2[:, t]

    return ret1, ret2


def simulate_sabr(params: SabrParams, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(1, steps, 4))
    ret1, ret2 = simulate_sabr_with_shocks(params, shocks)
    return ret1[0], ret2[0]


def average_simulated_features(params: SabrParams, shocks: np.ndarray) -> dict[str, float]:
    ret1, ret2 = simulate_sabr_with_shocks(params, shocks)
    features = [feature_set(ret1[i], ret2[i]) for i in range(ret1.shape[0])]
    return {key: float(np.mean([f[key] for f in features])) for key in features[0]}


def initial_params(target: dict[str, float], mu2_override: float | None = None) -> SabrParams:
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
        rho1=clamp(target["leverage1"] * 2.0, -0.8, -0.10),  # v6: init within negative range
        rho2=clamp(target["leverage2"] * 2.0, -0.8, 0.4),
        rho_12=clamp(target["corr12"], -0.8, 0.8),
        beta1=1.0,    # fixed: lognormal SABR for stocks
        beta2=1.0,    # legacy
        kappa1=1.0,   # moderate mean-reversion
        kappa2=1.0,
    )


def fit_params_scipy(
    target: dict[str, float],
    fit_steps: int,
    simulations: int,
    seed: int,
    maxiter: int,
    popsize: int,
    polish: bool,
    mu2_override: float | None = None,
) -> tuple[SabrParams, dict[str, float], float, dict[str, object]]:
    scales = feature_scales(target)
    start = initial_params(target, mu2_override=mu2_override)
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(simulations, fit_steps, 4))

    alpha1_start = start.alpha1_0
    alpha2_start = start.alpha2_0
    bounds = [
        (max(alpha1_start * 0.50, 1e-6), max(alpha1_start * 4.0, 1e-5)),  # alpha1_0 — v6: raised lower bound (0.20→0.50)
        (max(alpha2_start * 0.10, 1e-6), max(alpha2_start * 8.0, 1e-5)),  # alpha2_0
        (0.02, 2.5),       # nu1
        (0.02, 2.5),       # nu2
        (-0.90, -0.10),    # rho1  — v6: force negative leverage (all 6 decades confirm)
        (-0.999, 0.999),   # rho2
        (-0.90, 0.90),     # rho_12
        (0.0, 5.0),        # kappa1 (vol mean-reversion speed)
        (0.0, 5.0),        # kappa2
    ]  # 9 dims (v6: yield_cev removed)

    def loss(theta: np.ndarray) -> float:
        params = vector_to_params(theta, start.mu1, start.mu2)
        features = average_simulated_features(params, shocks)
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

    params = vector_to_params(final_result.x, start.mu1, start.mu2)
    fitted_features = average_simulated_features(params, shocks)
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
    ]
    return {key: features[key] for key in keys if key in features}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a two-asset SABR-style simulator directly to historical data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Default (10-year lookback, mu2=0)
  python fit_sabr_from_train.py

  # Full history, with sample drift for bond yields
  python fit_sabr_from_train.py --no-lookback --use-sample-drift-asset2

  # Custom optimizer budget
  python fit_sabr_from_train.py --simulations 64 --maxiter 80 --popsize 15
""",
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
    data_group.add_argument("--lookback-years", type=float, default=10.0,
                            help="Use only the last N years of data (default: %(default)s)")
    data_group.add_argument("--no-lookback", action="store_true",
                            help="Use all available data without truncation")
    data_group.add_argument("--winsor-tail", type=float, default=0.005,
                            help="Winsorization tail fraction (default: %(default)s)")
    data_group.add_argument("--generate-years", type=float, default=5.0,
                            help="Length of generated output in years (default: %(default)s)")
    data_group.add_argument("--fit-years", type=float, default=10.0,
                            help="Simulation length during fitting in years "
                                 "(default: %(default)s — v6: match 10Y eval horizon)")

    # --- Model control ---
    model_group = parser.add_argument_group("Model control")
    model_group.add_argument("--use-sample-drift-asset2", action="store_true",
                             help="Use sample mean for mu2 instead of 0 "
                                  "(default: mu2=0, since bond yields are mean-reverting)")
    # v5 yield CEV CLI args — commented out in v6
    # model_group.add_argument("--Y2-0", type=float, default=4.0, dest="Y2_0",
    #                          help="Initial yield level for Asset2 in %% (default: %(default)s)")
    # model_group.add_argument("--yield-floor", type=float, default=0.0,
    #                          help="Yield floor for Asset2 with reflecting boundary (default: %(default)s)")

    # --- Optimizer ---
    opt_group = parser.add_argument_group("Optimizer settings")
    opt_group.add_argument("--maxiter", type=int, default=50,
                           help="DE max iterations (default: %(default)s)")
    opt_group.add_argument("--popsize", type=int, default=10,
                           help="DE population size multiplier (default: %(default)s)")
    opt_group.add_argument("--simulations", type=int, default=32,
                           help="Monte Carlo paths per objective evaluation (default: %(default)s)")
    opt_group.add_argument("--seed", type=int, default=2026,
                           help="Random seed (default: %(default)s)")
    opt_group.add_argument("--no-polish", action="store_true",
                           help="Skip L-BFGS-B local refinement after DE")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    params_path = Path(args.params_output)

    df = read_returns(input_path, args.col1, args.col2)
    if df.empty:
        raise ValueError(f"No usable rows found in {input_path}")

    lookback = int(round(args.lookback_years * TRADING_DAYS))
    if not args.no_lookback and lookback > 0 and len(df) > lookback:
        df = df.iloc[-lookback:]
        print(f"Lookback: using last {args.lookback_years} years ({lookback} days)")
    else:
        print(f"Lookback: disabled, using all {len(df)} rows")

    df_clean = winsorize_frame(df, args.winsor_tail)
    x = df_clean[args.col1].to_numpy(dtype=float)
    y = df_clean[args.col2].to_numpy(dtype=float)
    target = feature_set(x, y)
    generate_steps = int(round(args.generate_years * TRADING_DAYS))
    # v4: fit simulation length defaults to generate length for consistency
    if args.fit_years is not None:
        fit_steps = int(round(args.fit_years * TRADING_DAYS))
        print(f"Fit simulation length: {fit_steps} days ({args.fit_years} years, --fit-years)")
    else:
        fit_steps = generate_steps
        print(f"Fit simulation length: {fit_steps} days (= generate length for consistency)")

    # v4: mu2=0 by default (yield changes are mean-reverting, no long-term drift)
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
    )

    generated_x, generated_y = simulate_sabr(params, generate_steps, args.seed + 900_000)
    generated_features = feature_set(generated_x, generated_y)
    write_generated_csv(output_path, generated_x, generated_y, args.col1, args.col2)

    payload = {
        "input": str(input_path),
        "output": str(output_path),
        "used_rows": int(len(df_clean)),
        "date_range": [str(df_clean.index[0].date()), str(df_clean.index[-1].date())],
        "target_mode": "direct_full_sample",
        "fit_days": int(fit_steps),
        "window_days": int(generate_steps),
        "rolling_window_count": 0,
        "stride_days": None,
        "winsor_tail": args.winsor_tail,
        "optimizer": optimizer_info,
        "loss": float(loss),
        "params": asdict(params),
        "target_features": summarize_features(target),
        "fitted_average_features": summarize_features(fitted_features),
        "generated_features": summarize_features(generated_features),
        "simulations_per_objective": args.simulations,
    }
    write_json(params_path, payload)

    print(f"Used {len(df_clean)} rows from {df_clean.index[0].date()} to {df_clean.index[-1].date()}")
    print("Target mode: direct_full_sample (no 5-year rolling target windows)")
    print(f"Fit simulation length: {fit_steps} days")
    print(f"Generated output length: {generate_steps} days")
    print(f"Best loss: {loss:.6f}")
    print("Fitted parameters:")
    for key, value in asdict(params).items():
        print(f"  {key}: {value:.8g}")
    print(f"Wrote generated returns to {output_path}")
    print(f"Wrote diagnostics to {params_path}")


if __name__ == "__main__":
    main()
