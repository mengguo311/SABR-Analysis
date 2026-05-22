#!/usr/bin/env python3
"""
03 Volatility Memory Analysis for Short-Term SABR Parameters.

Analyzes how quickly volatility information decays using ACF/PACF,
AR(1) half-life estimation, and AIC/BIC window optimization.
Recommends the optimal data window for alpha1_0, alpha2_0 calibration.
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.ar_model import AutoReg

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = Path("/home/u00134/data/train_sp500_us10y.csv")
OUT_DIR = SCRIPT_DIR / "outputs"

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.labelsize': 10, 'axes.titlesize': 11,
    'figure.facecolor': 'white', 'axes.edgecolor': '#CBD5E1',
})


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df[["sp500", "DGS10"]].apply(pd.to_numeric, errors="coerce").dropna()
    return df


def compute_realized_vol(returns: np.ndarray, window: int = 20) -> np.ndarray:
    s = pd.Series(returns)
    return s.rolling(window).std().dropna().to_numpy()


def acf_critical_lag(returns: np.ndarray, max_lag: int = 1260, alpha: float = 0.05):
    """Compute ACF of |returns| and find the lag where it drops below confidence band."""
    abs_r = np.abs(returns)
    acf_vals, confint = acf(abs_r, nlags=max_lag, alpha=alpha, fft=True)

    # Confidence interval width (upper - mean)
    ci_width = confint[1:, 1] - acf_vals[1:]

    # Find first lag where ACF drops below upper CI bound (insignificant)
    critical_lag = max_lag
    consecutive_insignificant = 0
    for lag in range(1, len(acf_vals)):
        if abs(acf_vals[lag]) < ci_width[lag - 1]:
            consecutive_insignificant += 1
            if consecutive_insignificant >= 5:  # 5 consecutive insignificant lags
                critical_lag = lag - 4
                break
        else:
            consecutive_insignificant = 0

    return acf_vals, confint, critical_lag


def ar1_half_life(returns: np.ndarray, rv_window: int = 20) -> tuple:
    """Estimate AR(1) coefficient on rolling realized volatility and compute half-life."""
    rv = compute_realized_vol(returns, window=rv_window)
    if len(rv) < 50:
        return float('inf'), 0.0
    try:
        model = AutoReg(rv, lags=1).fit()
        phi = model.params[1]  # AR(1) coefficient
        if 0 < phi < 1:
            half_life = -np.log(2) / np.log(phi)
            return float(half_life), float(phi)
        else:
            return float('inf'), float(phi)
    except Exception:
        return float('inf'), 0.0


def aic_window_optimization(returns: np.ndarray, dates: np.ndarray,
                            windows_years: list = [1, 2, 3, 5, 10],
                            forecast_days: int = 21):
    """Test different lookback windows for out-of-sample RV prediction."""
    results = []
    n = len(returns)

    # Use the last 3 years as test period, everything before as train candidates
    test_start = max(n - 3 * 252, 252 * 10)

    for w_years in windows_years:
        w_days = int(w_years * 252)
        if w_days + forecast_days > test_start:
            continue

        mse_list = []
        # Walk-forward: predict next-month RV using past w_days RV
        for t in range(test_start, n - forecast_days, forecast_days):
            # Training window: [t - w_days, t)
            if t - w_days < 0:
                continue
            train_chunk = returns[t - w_days:t]
            # Predicted RV = std of training window
            pred_rv = np.std(train_chunk, ddof=1)
            # Actual RV in forecast window
            actual_chunk = returns[t:t + forecast_days]
            actual_rv = np.std(actual_chunk, ddof=1)
            mse_list.append((pred_rv - actual_rv) ** 2)

        if len(mse_list) > 0:
            mse = np.mean(mse_list)
            n_params = 1  # just std
            n_obs = len(mse_list)
            aic = n_obs * np.log(mse + 1e-20) + 2 * n_params
            bic = n_obs * np.log(mse + 1e-20) + n_params * np.log(n_obs)
            results.append({
                "window_years": w_years,
                "window_days": w_days,
                "mse": float(mse),
                "aic": float(aic),
                "bic": float(bic),
                "n_forecasts": n_obs,
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Volatility memory analysis for short-term parameters.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Input CSV path")
    parser.add_argument("--output-dir", default=str(OUT_DIR), help="Output directory")
    parser.add_argument("--max-acf-lag", type=int, default=1260, help="Max ACF lag in days (default: 1260 = 5Y)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("03 VOLATILITY MEMORY ANALYSIS")
    print("=" * 70)

    df = load_data(Path(args.data))
    dates = df.index.to_numpy()
    sp500 = df["sp500"].to_numpy()
    dgs10 = df["DGS10"].to_numpy()
    print(f"Loaded {len(df)} rows: {df.index[0].date()} to {df.index[-1].date()}")

    # 1. ACF / PACF analysis
    print("\nComputing ACF/PACF for |SP500| and |DGS10|...")
    max_lag = min(args.max_acf_lag, len(sp500) // 4)

    acf_sp, ci_sp, critical_lag_sp = acf_critical_lag(sp500, max_lag=max_lag)
    acf_dgs, ci_dgs, critical_lag_dgs = acf_critical_lag(dgs10, max_lag=max_lag)
    print(f"  SP500 |return| ACF critical lag: {critical_lag_sp} days ({critical_lag_sp/252:.1f} years)")
    print(f"  DGS10 |return| ACF critical lag: {critical_lag_dgs} days ({critical_lag_dgs/252:.1f} years)")

    # PACF (shorter range for stability)
    pacf_max = min(252, len(sp500) // 4)
    pacf_sp = pacf(np.abs(sp500), nlags=pacf_max, method="ywm")
    pacf_dgs = pacf(np.abs(dgs10), nlags=pacf_max, method="ywm")

    # 2. AR(1) half-life
    print("\nEstimating AR(1) half-life of volatility...")
    hl_sp, phi_sp = ar1_half_life(sp500)
    hl_dgs, phi_dgs = ar1_half_life(dgs10)
    print(f"  SP500: phi={phi_sp:.4f}, half-life={hl_sp:.1f} days ({hl_sp/252:.2f} years)")
    print(f"  DGS10: phi={phi_dgs:.4f}, half-life={hl_dgs:.1f} days ({hl_dgs/252:.2f} years)")

    # 3. AIC/BIC window optimization
    print("\nRunning AIC/BIC window optimization...")
    windows = [0.5, 1, 2, 3, 5, 10]
    aic_sp = aic_window_optimization(sp500, dates, windows_years=windows)
    aic_dgs = aic_window_optimization(dgs10, dates, windows_years=windows)

    if not aic_sp.empty:
        best_sp = aic_sp.loc[aic_sp["bic"].idxmin()]
        print(f"  SP500 best window: {best_sp['window_years']}Y (BIC={best_sp['bic']:.2f})")
    else:
        best_sp = {"window_years": 1, "bic": 0}

    if not aic_dgs.empty:
        best_dgs = aic_dgs.loc[aic_dgs["bic"].idxmin()]
        print(f"  DGS10 best window: {best_dgs['window_years']}Y (BIC={best_dgs['bic']:.2f})")
    else:
        best_dgs = {"window_years": 1, "bic": 0}

    # 4. Recommendation
    recommended_window_sp = float(best_sp["window_years"]) if not aic_sp.empty else 1.0
    recommended_window_dgs = float(best_dgs["window_years"]) if not aic_dgs.empty else 1.0
    recommended_window = max(recommended_window_sp, recommended_window_dgs)

    recommendation = {
        "parameter_group": "short_term (alpha1_0, alpha2_0)",
        "method": "ACF Decay + AR(1) Half-Life + AIC/BIC Window Optimization",
        "sp500_acf_critical_lag_days": int(critical_lag_sp),
        "sp500_acf_critical_lag_years": round(critical_lag_sp / 252, 2),
        "dgs10_acf_critical_lag_days": int(critical_lag_dgs),
        "dgs10_acf_critical_lag_years": round(critical_lag_dgs / 252, 2),
        "sp500_ar1_phi": round(phi_sp, 4),
        "sp500_ar1_half_life_days": round(hl_sp, 1),
        "dgs10_ar1_phi": round(phi_dgs, 4),
        "dgs10_ar1_half_life_days": round(hl_dgs, 1),
        "sp500_best_window_years": recommended_window_sp,
        "dgs10_best_window_years": recommended_window_dgs,
        "aic_details_sp500": aic_sp.to_dict("records") if not aic_sp.empty else [],
        "aic_details_dgs10": aic_dgs.to_dict("records") if not aic_dgs.empty else [],
        "recommended_window_years": recommended_window,
        "conclusion": (
            f"SP500 volatility half-life: {hl_sp:.0f} days ({hl_sp/252:.1f}Y). "
            f"DGS10 volatility half-life: {hl_dgs:.0f} days ({hl_dgs/252:.1f}Y). "
            f"ACF becomes insignificant at {critical_lag_sp} days (SP500) / {critical_lag_dgs} days (DGS10). "
            f"BIC-optimal window: {recommended_window_sp}Y (SP500), {recommended_window_dgs}Y (DGS10). "
            f"Recommend {recommended_window}Y for alpha1_0/alpha2_0 calibration."
        ),
    }

    # 5. Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Volatility Memory Analysis for Short-Term Parameters",
                 fontsize=14, fontweight="bold", color="#0F172A", y=0.97)

    # Panel (a): ACF of |returns|
    ax = axes[0, 0]
    lags = np.arange(len(acf_sp))
    ax.bar(lags, acf_sp, width=1.0, color="#2563EB", alpha=0.5, label="SP500 |return|")
    # Confidence interval
    ci_upper = 1.96 / np.sqrt(len(sp500))
    ax.axhline(ci_upper, color="#E11D48", linewidth=1.0, linestyle="--", label=f"95% CI (±{ci_upper:.3f})")
    ax.axhline(-ci_upper, color="#E11D48", linewidth=1.0, linestyle="--")
    ax.axhline(0, color="#94A3B8", linewidth=0.8)
    # Mark critical lag
    ax.axvline(critical_lag_sp, color="#10B981", linewidth=2.0, linestyle="--",
               label=f"Critical lag: {critical_lag_sp}d ({critical_lag_sp/252:.1f}Y)")
    ax.set_title("(a) ACF of |SP500 Return| — Volatility Memory Decay", fontweight="semibold")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(0, max_lag)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel (b): PACF
    ax = axes[0, 1]
    pacf_lags = np.arange(len(pacf_sp))
    ax.bar(pacf_lags[:100], pacf_sp[:100], width=1.0, color="#2563EB", alpha=0.6, label="SP500 |return|")
    ax.bar(pacf_lags[:100] + 0.3, pacf_dgs[:100], width=1.0, color="#EA580C", alpha=0.6, label="DGS10 |return|")
    ax.axhline(ci_upper, color="#E11D48", linewidth=1.0, linestyle="--")
    ax.axhline(-ci_upper, color="#E11D48", linewidth=1.0, linestyle="--")
    ax.axhline(0, color="#94A3B8", linewidth=0.8)
    ax.set_title("(b) PACF of |Returns| (First 100 Lags)", fontweight="semibold")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Partial Autocorrelation")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel (c): AIC/BIC vs window length
    ax = axes[1, 0]
    if not aic_sp.empty:
        ax.plot(aic_sp["window_years"], aic_sp["bic"], "o-", color="#2563EB", linewidth=2.0,
                markersize=8, label="SP500 BIC")
    if not aic_dgs.empty:
        ax.plot(aic_dgs["window_years"], aic_dgs["bic"], "s-", color="#EA580C", linewidth=2.0,
                markersize=8, label="DGS10 BIC")
    # Mark optimal
    if not aic_sp.empty:
        ax.axvline(recommended_window_sp, color="#2563EB", linewidth=1.5, linestyle=":",
                   alpha=0.8, label=f"SP500 optimal: {recommended_window_sp}Y")
    if not aic_dgs.empty:
        ax.axvline(recommended_window_dgs, color="#EA580C", linewidth=1.5, linestyle=":",
                   alpha=0.8, label=f"DGS10 optimal: {recommended_window_dgs}Y")
    ax.set_title("(c) BIC vs. Lookback Window Length", fontweight="semibold")
    ax.set_xlabel("Window Length (years)")
    ax.set_ylabel("BIC Score (lower = better)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (d): AR(1) half-life illustration
    ax = axes[1, 1]
    # Show exponential decay curve
    t_decay = np.arange(0, max(hl_sp * 3, hl_dgs * 3, 500))
    decay_sp = phi_sp ** t_decay
    decay_dgs = phi_dgs ** t_decay
    ax.plot(t_decay, decay_sp, color="#2563EB", linewidth=2.0, label=f"SP500: phi={phi_sp:.4f}, t1/2={hl_sp:.0f}d")
    ax.plot(t_decay, decay_dgs, color="#EA580C", linewidth=2.0, label=f"DGS10: phi={phi_dgs:.4f}, t1/2={hl_dgs:.0f}d")
    ax.axhline(0.5, color="#94A3B8", linewidth=1.2, linestyle=":", label="Half-life level (0.5)")
    ax.axvline(hl_sp, color="#2563EB", linewidth=1.2, linestyle="--", alpha=0.6)
    ax.axvline(hl_dgs, color="#EA580C", linewidth=1.2, linestyle="--", alpha=0.6)
    ax.set_title("(d) AR(1) Volatility Memory Decay & Half-Life", fontweight="semibold")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation Decay")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig_path = out_dir / "volatility_memory.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}")

    # Save JSON
    json_path = out_dir / "volatility_memory.json"
    with open(json_path, "w") as f:
        json.dump(recommendation, f, indent=2, ensure_ascii=False)
    print(f"Saved recommendation: {json_path}")
    print(f"\nConclusion: {recommendation['conclusion']}")


if __name__ == "__main__":
    main()
