#!/usr/bin/env python3
"""
02 Correlation Regime Detection for Cross-Asset SABR Parameters.

Detects correlation regime switches in the stock-bond relationship using
DCC-GARCH time-varying correlation and 2-state Markov Regime Switching.
Recommends the appropriate data window for rho_12, rho1, kappa, nu parameters.
"""

import json
import warnings
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = Path("/home/u00134/data/train_sp500_us10y.csv")
OUT_DIR = SCRIPT_DIR / "outputs"

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.labelsize': 10, 'axes.titlesize': 11,
    'figure.facecolor': 'white', 'axes.edgecolor': '#CBD5E1',
})

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df[["sp500", "DGS10"]].apply(pd.to_numeric, errors="coerce").dropna()
    return df


def compute_rolling_correlation(sp500: np.ndarray, dgs10: np.ndarray, window: int = 60) -> np.ndarray:
    s1 = pd.Series(sp500)
    s2 = pd.Series(dgs10)
    return s1.rolling(window).corr(s2).to_numpy()


def fit_dcc_garch(sp500: np.ndarray, dgs10: np.ndarray):
    """Fit univariate GARCH(1,1) to each series, then compute DCC proxy correlation."""
    # Fit GARCH(1,1) to each series to get standardized residuals
    print("  Fitting GARCH(1,1) to SP500...")
    sp_scaled = sp500 * 100  # scale for numerical stability
    dgs_scaled = dgs10 * 100

    garch_sp = arch_model(sp_scaled, vol="Garch", p=1, q=1, mean="Constant", rescale=False)
    res_sp = garch_sp.fit(disp="off", show_warning=False)

    print("  Fitting GARCH(1,1) to DGS10...")
    garch_dgs = arch_model(dgs_scaled, vol="Garch", p=1, q=1, mean="Constant", rescale=False)
    res_dgs = garch_dgs.fit(disp="off", show_warning=False)

    # Standardized residuals (may be ndarray or Series depending on arch version)
    std_resid_sp = np.asarray(res_sp.std_resid)
    std_resid_dgs = np.asarray(res_dgs.std_resid)

    # DCC proxy: EWMA correlation of standardized residuals
    print("  Computing DCC proxy (EWMA of standardized residuals)...")
    decay = 0.94  # RiskMetrics decay factor
    n = len(std_resid_sp)
    q12 = np.zeros(n)
    q11 = np.zeros(n)
    q22 = np.zeros(n)
    rho_t = np.zeros(n)

    # Initialize
    q12[0] = std_resid_sp[0] * std_resid_dgs[0]
    q11[0] = std_resid_sp[0] ** 2
    q22[0] = std_resid_dgs[0] ** 2

    for t in range(1, n):
        e1 = std_resid_sp[t]
        e2 = std_resid_dgs[t]
        q12[t] = decay * q12[t-1] + (1 - decay) * e1 * e2
        q11[t] = decay * q11[t-1] + (1 - decay) * e1 * e1
        q22[t] = decay * q22[t-1] + (1 - decay) * e2 * e2
        denom = np.sqrt(max(q11[t], 1e-12) * max(q22[t], 1e-12))
        rho_t[t] = np.clip(q12[t] / denom, -0.999, 0.999)

    return rho_t


def fit_markov_switching(rolling_corr: np.ndarray, dates: np.ndarray, n_regimes: int = 2):
    """Fit 2-state Markov Regime Switching model on rolling correlation."""
    # Clean NaN
    valid_mask = ~np.isnan(rolling_corr)
    rc_clean = rolling_corr[valid_mask]
    dates_clean = dates[valid_mask]

    # Downsample to weekly to speed up fitting (take every 5th observation)
    step = 5
    rc_weekly = rc_clean[::step]
    rc_series = pd.Series(rc_weekly, dtype=float)

    print(f"  Fitting {n_regimes}-state Markov Regression on {len(rc_weekly)} weekly observations...")

    try:
        model = MarkovRegression(rc_series, k_regimes=n_regimes, trend="c", switching_variance=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = model.fit(maxiter=200, disp=False)

        # Get smoothed probabilities
        smoothed_probs = res.smoothed_marginal_probabilities
        # Convert to numpy array: shape (n_obs, n_regimes)
        if isinstance(smoothed_probs, pd.DataFrame):
            probs_weekly = smoothed_probs.to_numpy()
        else:
            # May be a list of Series or dict
            probs_weekly = np.column_stack([np.asarray(smoothed_probs[i]) for i in range(n_regimes)])

        # Regime means: extract from params
        regime_means = []
        params = res.params
        for i in range(n_regimes):
            key = f"const[{i}]"
            if key in params.index:
                regime_means.append(float(params[key]))
            else:
                # Try numeric index (first n_regimes params are usually const)
                regime_means.append(float(params.iloc[i]))

        print(f"  Regime means: {[f'{m:+.4f}' for m in regime_means]}")

        # Map back to daily using linear interpolation
        daily_probs = np.zeros((len(rc_clean), n_regimes))
        for r in range(n_regimes):
            weekly_idx = np.arange(0, len(rc_clean), step)[:probs_weekly.shape[0]]
            daily_idx = np.arange(len(rc_clean))
            daily_probs[:, r] = np.interp(daily_idx, weekly_idx, probs_weekly[:, r])

        return dates_clean, daily_probs, regime_means, res

    except Exception as e:
        print(f"  Warning: Markov Switching failed: {e}")
        import traceback
        traceback.print_exc()
        return dates_clean, None, None, None


def main():
    parser = argparse.ArgumentParser(description="Correlation regime detection for cross-asset parameters.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Input CSV path")
    parser.add_argument("--output-dir", default=str(OUT_DIR), help="Output directory")
    parser.add_argument("--n-regimes", type=int, default=2, help="Number of Markov regimes (default: 2)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("02 CORRELATION REGIME DETECTION")
    print("=" * 70)

    df = load_data(Path(args.data))
    dates = df.index.to_numpy()
    sp500 = df["sp500"].to_numpy()
    dgs10 = df["DGS10"].to_numpy()
    print(f"Loaded {len(df)} rows: {df.index[0].date()} to {df.index[-1].date()}")

    # 1. Rolling 60D correlation
    print("\nComputing 60D rolling correlation...")
    roll_corr = compute_rolling_correlation(sp500, dgs10, window=60)

    # Also compute 252D rolling for smoother regime identification
    roll_corr_252 = compute_rolling_correlation(sp500, dgs10, window=252)

    # 2. DCC-GARCH proxy
    print("\nFitting DCC-GARCH proxy...")
    dcc_corr = fit_dcc_garch(sp500, dgs10)

    # 3. Markov Regime Switching
    print("\nFitting Markov Regime Switching...")
    ms_dates, ms_probs, regime_means, ms_result = fit_markov_switching(
        roll_corr_252, dates, n_regimes=args.n_regimes
    )

    # 4. Identify current regime and recommend window
    if ms_probs is not None and regime_means is not None:
        # Identify which regime is "current" (last observation)
        current_probs = ms_probs[-1, :]
        current_regime = int(np.argmax(current_probs))
        current_regime_mean = regime_means[current_regime]

        # Find the start of the most recent continuous stretch in current regime
        regime_assignment = np.argmax(ms_probs, axis=1)
        # Walk backwards from end to find where regime changes
        continuous_start_idx = len(regime_assignment) - 1
        for i in range(len(regime_assignment) - 2, -1, -1):
            if regime_assignment[i] != current_regime:
                continuous_start_idx = i + 1
                break
        else:
            continuous_start_idx = 0

        regime_start_date = str(ms_dates[continuous_start_idx])[:10]
        regime_years = (len(regime_assignment) - continuous_start_idx) / 252.0

        # Also find ALL days in this regime (non-continuous)
        all_regime_days = int(np.sum(regime_assignment == current_regime))
    else:
        current_regime = -1
        current_regime_mean = 0.0
        regime_start_date = str(df.index[0].date())
        regime_years = (df.index[-1] - df.index[0]).days / 365.25
        all_regime_days = len(df)
        regime_means = [0.0]

    # Overall recommendation
    recommendation = {
        "parameter_group": "cross_asset (rho_12, rho1, kappa1/2, nu1/2)",
        "method": "DCC-GARCH + 2-State Markov Regime Switching",
        "n_regimes": args.n_regimes,
        "regime_means": [round(m, 4) for m in regime_means] if regime_means else [],
        "current_regime_index": current_regime,
        "current_regime_correlation_mean": round(current_regime_mean, 4),
        "current_regime_continuous_start": regime_start_date,
        "current_regime_continuous_years": round(regime_years, 1),
        "current_regime_total_days_in_history": all_regime_days,
        "recommended_window_start": regime_start_date,
        "recommended_window_years": round(regime_years, 1),
        "conclusion": (
            f"Current market is in Regime {current_regime} "
            f"(mean correlation: {current_regime_mean:+.3f}). "
            f"This regime has been continuous since {regime_start_date} "
            f"({regime_years:.1f} years). "
            f"Recommend using data from {regime_start_date} onward for cross-asset parameters."
        ),
    }

    # 5. Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Correlation Regime Detection for Cross-Asset Parameters",
                 fontsize=14, fontweight="bold", color="#0F172A", y=0.97)

    # Panel (a): 60D Rolling correlation
    ax = axes[0, 0]
    valid_60 = ~np.isnan(roll_corr)
    ax.plot(dates[valid_60], roll_corr[valid_60], color="#2563EB", linewidth=0.6, alpha=0.6, label="60D Rolling")
    valid_252 = ~np.isnan(roll_corr_252)
    ax.plot(dates[valid_252], roll_corr_252[valid_252], color="#0F172A", linewidth=1.5, alpha=0.9, label="252D Rolling")
    ax.axhline(0, color="#94A3B8", linewidth=1.0, linestyle=":")
    ax.set_title("(a) Stock-Bond Rolling Correlation (60D & 252D)", fontweight="semibold")
    ax.set_ylabel("Correlation Coefficient")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (b): DCC-GARCH time-varying correlation
    ax = axes[0, 1]
    ax.plot(dates, dcc_corr, color="#7C3AED", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="#94A3B8", linewidth=1.0, linestyle=":")
    ax.set_title("(b) DCC-GARCH Proxy: Time-Varying Conditional Correlation", fontweight="semibold")
    ax.set_ylabel("Conditional Correlation")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (c): Markov regime probabilities
    ax = axes[1, 0]
    if ms_probs is not None:
        colors = ["#2563EB", "#E11D48", "#10B981"]
        for r in range(args.n_regimes):
            label = f"Regime {r} (mean={regime_means[r]:+.3f})"
            ax.fill_between(ms_dates, ms_probs[:, r], alpha=0.3, color=colors[r % len(colors)], label=label)
            ax.plot(ms_dates, ms_probs[:, r], color=colors[r % len(colors)], linewidth=0.8, alpha=0.8)
        ax.set_title("(c) Markov Regime Posterior Probabilities", fontweight="semibold")
        ax.set_ylabel("P(Regime)")
        ax.legend(loc="upper left", fontsize=8)
    else:
        ax.set_title("(c) Markov Regime — Fitting Failed", fontweight="semibold")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (d): Regime-annotated correlation with recommendation
    ax = axes[1, 1]
    if ms_probs is not None:
        regime_assignment = np.argmax(ms_probs, axis=1)
        for r in range(args.n_regimes):
            mask = regime_assignment == r
            ax.scatter(ms_dates[mask], roll_corr_252[valid_252][mask[:np.sum(valid_252)]] if np.sum(valid_252) >= len(mask) else [],
                       s=2, alpha=0.5, color=colors[r % len(colors)], label=f"Regime {r}")
    # Mark recommended window
    rec_date = pd.Timestamp(regime_start_date)
    ax.axvline(rec_date, color="#E11D48", linewidth=2.0, linestyle="--", label=f"Rec. start: {regime_start_date}")
    ax.axhline(0, color="#94A3B8", linewidth=1.0, linestyle=":")
    # Plot 252D rolling
    ax.plot(dates[valid_252], roll_corr_252[valid_252], color="#0F172A", linewidth=1.2, alpha=0.7, label="252D Rolling", zorder=5)
    ax.set_title("(d) Regime Annotation & Recommended Window", fontweight="semibold")
    ax.set_ylabel("252D Rolling Correlation")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig_path = out_dir / "correlation_regimes.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}")

    # Save JSON
    json_path = out_dir / "correlation_regimes.json"
    with open(json_path, "w") as f:
        json.dump(recommendation, f, indent=2, ensure_ascii=False)
    print(f"Saved recommendation: {json_path}")
    print(f"\nConclusion: {recommendation['conclusion']}")


if __name__ == "__main__":
    main()
