#!/usr/bin/env python3
"""
01 Structural Break Detection for Long-Cycle SABR Parameters.

Detects structural breaks in S&P 500 drift (mu1) and US 10Y yield volatility
dynamics using Bai-Perron (ruptures), CUSUM, and rolling parameter scans.
Recommends the appropriate long-term data window for mu1, yield_floor, yield_cev.
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ruptures as rpt
from statsmodels.stats.diagnostic import recursive_olsresiduals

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


def rolling_annualized_return(returns: np.ndarray, window: int = 252) -> np.ndarray:
    """Compute rolling annualized return (cumulative product over window)."""
    s = pd.Series(returns)
    rolling_cum = s.rolling(window).apply(lambda x: np.prod(1.0 + x) - 1.0, raw=True)
    return rolling_cum.to_numpy()


def rolling_annualized_vol(returns: np.ndarray, window: int = 252) -> np.ndarray:
    s = pd.Series(returns)
    return (s.rolling(window).std() * np.sqrt(252)).to_numpy()


def detect_breakpoints_pelt(signal: np.ndarray, model: str = "rbf", min_size: int = 252) -> list:
    """Detect breakpoints using PELT with BIC penalty."""
    clean = signal[~np.isnan(signal)]
    if len(clean) < min_size * 2:
        return []
    algo = rpt.Pelt(model=model, min_size=min_size).fit(clean)
    # Use stronger penalty to get fewer, more meaningful structural breaks
    # pen = C * dim * log(n), with C large enough to avoid over-segmentation
    pen = np.log(len(clean)) * np.var(clean) * 20.0
    bkps = algo.predict(pen=pen)
    # Remove the last breakpoint (always == len)
    return [b for b in bkps if b < len(clean)]


def cusum_test(returns: np.ndarray, window_start: int = 252):
    """Run OLS-based CUSUM test on returns series."""
    import statsmodels.api as sm
    y = returns[window_start:]
    X = sm.add_constant(np.arange(len(y)))
    model = sm.OLS(y, X)
    try:
        rec_resid, rec_cusum = recursive_olsresiduals(model.fit())[:2]
        return rec_cusum
    except Exception:
        return np.array([])


def rolling_parameter_scan(returns: np.ndarray, dates: np.ndarray,
                           window_years: int = 5, step_years: int = 1):
    """Scan mu and vol parameters using rolling windows."""
    w = window_years * 252
    step = step_years * 252
    results = []
    for start in range(0, len(returns) - w, step):
        end = start + w
        chunk = returns[start:end]
        mu_ann = np.mean(chunk) * 252
        vol_ann = np.std(chunk, ddof=1) * np.sqrt(252)
        mid_date = dates[start + w // 2] if start + w // 2 < len(dates) else dates[-1]
        results.append({
            "date": str(mid_date)[:10],
            "mu_ann": float(mu_ann),
            "vol_ann": float(vol_ann),
        })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Structural break detection for long-cycle SABR parameters.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Input CSV path")
    parser.add_argument("--output-dir", default=str(OUT_DIR), help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("01 STRUCTURAL BREAK DETECTION")
    print("=" * 70)

    df = load_data(Path(args.data))
    dates = df.index.to_numpy()
    sp500 = df["sp500"].to_numpy()
    dgs10 = df["DGS10"].to_numpy()

    print(f"Loaded {len(df)} rows: {df.index[0].date()} to {df.index[-1].date()}")

    # 1. Rolling annualized metrics
    roll_ret = rolling_annualized_return(sp500, 252)
    roll_vol_sp = rolling_annualized_vol(sp500, 252)
    roll_vol_dgs = rolling_annualized_vol(dgs10, 252)

    # 2. Bai-Perron breakpoint detection
    print("\nRunning Bai-Perron (PELT) breakpoint detection...")

    # For SP500 rolling return
    valid_ret = roll_ret[~np.isnan(roll_ret)]
    bkps_ret = detect_breakpoints_pelt(valid_ret, min_size=504)
    # Map back to dates (offset by 252 for the rolling window)
    offset = np.where(~np.isnan(roll_ret))[0][0]
    bkp_dates_ret = [dates[offset + b] for b in bkps_ret if offset + b < len(dates)]
    print(f"  SP500 Return breakpoints: {[str(d)[:10] for d in bkp_dates_ret]}")

    # For SP500 rolling vol
    valid_vol = roll_vol_sp[~np.isnan(roll_vol_sp)]
    bkps_vol = detect_breakpoints_pelt(valid_vol, min_size=504)
    bkp_dates_vol = [dates[offset + b] for b in bkps_vol if offset + b < len(dates)]
    print(f"  SP500 Vol breakpoints: {[str(d)[:10] for d in bkp_dates_vol]}")

    # For DGS10 rolling vol
    valid_vol_dgs = roll_vol_dgs[~np.isnan(roll_vol_dgs)]
    bkps_vol_dgs = detect_breakpoints_pelt(valid_vol_dgs, min_size=504)
    bkp_dates_vol_dgs = [dates[offset + b] for b in bkps_vol_dgs if offset + b < len(dates)]
    print(f"  DGS10 Vol breakpoints: {[str(d)[:10] for d in bkp_dates_vol_dgs]}")

    # 3. CUSUM test
    print("\nRunning CUSUM test on SP500 returns...")
    cusum_vals = cusum_test(sp500)

    # 4. Rolling parameter scan
    print("\nRunning 5Y rolling parameter scan...")
    scan_sp = rolling_parameter_scan(sp500, dates, window_years=5, step_years=1)
    scan_dgs = rolling_parameter_scan(dgs10, dates, window_years=5, step_years=1)

    # 5. Determine recommendation
    # Logic: find the most recent structural break in SP500 return,
    # use everything from that break onward as the recommended window.
    if bkp_dates_ret:
        last_break_ret = pd.Timestamp(bkp_dates_ret[-1])
        recommended_start = str(last_break_ret.date())
        years_from_break = (df.index[-1] - last_break_ret).days / 365.25
    else:
        recommended_start = str(df.index[0].date())
        years_from_break = (df.index[-1] - df.index[0]).days / 365.25

    # Full sample stats for comparison
    mu1_full = float(np.mean(sp500) * 252)
    mu1_post_break = float(np.mean(sp500[dates >= np.datetime64(recommended_start)]) * 252) if bkp_dates_ret else mu1_full

    recommendation = {
        "parameter_group": "long_cycle (mu1, yield_floor, yield_cev)",
        "method": "Bai-Perron (PELT) + CUSUM + Rolling Scan",
        "sp500_return_breakpoints": [str(d)[:10] for d in bkp_dates_ret],
        "sp500_vol_breakpoints": [str(d)[:10] for d in bkp_dates_vol],
        "dgs10_vol_breakpoints": [str(d)[:10] for d in bkp_dates_vol_dgs],
        "recommended_window_start": recommended_start,
        "recommended_window_years": round(years_from_break, 1),
        "mu1_full_history_annualized": round(mu1_full, 4),
        "mu1_post_break_annualized": round(mu1_post_break, 4),
        "conclusion": (
            f"Last significant structural break in SP500 drift detected around {recommended_start}. "
            f"For mu1: recommend full-history mean ({mu1_full:.2%} annualized). "
            f"For yield_floor/yield_cev: use full 60-year sample to capture extreme rate cycles."
        ),
    }

    # 6. Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Structural Break Detection for Long-Cycle Parameters",
                 fontsize=14, fontweight="bold", color="#0F172A", y=0.97)

    # Panel (a): Rolling annualized return + breakpoints
    ax = axes[0, 0]
    valid_idx = ~np.isnan(roll_ret)
    ax.plot(dates[valid_idx], roll_ret[valid_idx] * 100, color="#2563EB", linewidth=0.8, alpha=0.9)
    for bd in bkp_dates_ret:
        ax.axvline(bd, color="#E11D48", linewidth=1.5, linestyle="--", alpha=0.8)
    ax.axhline(mu1_full * 100, color="#94A3B8", linewidth=1.2, linestyle=":", label=f"Full-history mean: {mu1_full:.1%}")
    ax.set_title("(a) SP500 Rolling 1Y Return + Break Points", fontweight="semibold")
    ax.set_ylabel("Annualized Return (%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (b): Rolling annualized vol + breakpoints
    ax = axes[0, 1]
    ax.plot(dates[valid_idx], roll_vol_sp[valid_idx] * 100, color="#0D9488", linewidth=0.8, alpha=0.9, label="SP500 Vol")
    ax.plot(dates[valid_idx], roll_vol_dgs[valid_idx], color="#EA580C", linewidth=0.8, alpha=0.9, label="DGS10 Vol")
    for bd in bkp_dates_vol:
        ax.axvline(bd, color="#E11D48", linewidth=1.2, linestyle="--", alpha=0.6)
    for bd in bkp_dates_vol_dgs:
        ax.axvline(bd, color="#F59E0B", linewidth=1.2, linestyle=":", alpha=0.6)
    ax.set_title("(b) Rolling 1Y Volatility + Break Points", fontweight="semibold")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (c): CUSUM
    ax = axes[1, 0]
    if len(cusum_vals) > 0:
        t_cusum = np.arange(len(cusum_vals))
        ax.plot(t_cusum, cusum_vals, color="#7C3AED", linewidth=1.0)
        n = len(cusum_vals)
        # 5% significance bands: ±0.948
        ax.axhline(0.948, color="#E11D48", linestyle="--", linewidth=1.0, label="5% bounds")
        ax.axhline(-0.948, color="#E11D48", linestyle="--", linewidth=1.0)
        ax.axhline(0, color="#94A3B8", linewidth=0.8)
        # Check if CUSUM exceeds bounds
        exceeded = np.any(np.abs(cusum_vals) > 0.948)
        status = "EXCEEDED (structural instability)" if exceeded else "Within bounds (stable)"
        ax.set_title(f"(c) CUSUM Test on SP500 Returns — {status}", fontweight="semibold")
    else:
        ax.set_title("(c) CUSUM Test — Insufficient data", fontweight="semibold")
    ax.set_xlabel("Recursive Observation Index")
    ax.set_ylabel("CUSUM Statistic")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (d): Rolling parameter scan trajectory
    ax = axes[1, 1]
    scan_dates = pd.to_datetime(scan_sp["date"])
    ax.plot(scan_dates, scan_sp["mu_ann"] * 100, color="#2563EB", linewidth=1.5, label="5Y Rolling mu1 (ann.)")
    ax2 = ax.twinx()
    ax2.plot(scan_dates, scan_sp["vol_ann"] * 100, color="#E11D48", linewidth=1.5, alpha=0.7, label="5Y Rolling vol (ann.)")
    ax.axhline(mu1_full * 100, color="#94A3B8", linewidth=1.2, linestyle=":", label=f"Full mean: {mu1_full:.1%}")
    ax.set_title("(d) 5Y Rolling mu1 & Vol Trajectory", fontweight="semibold")
    ax.set_ylabel("Annualized Return (%)", color="#2563EB")
    ax2.set_ylabel("Annualized Vol (%)", color="#E11D48")
    ax.set_xlabel("Mid-Window Date")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig_path = out_dir / "structural_breaks.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {fig_path}")

    # Save JSON
    json_path = out_dir / "structural_breaks.json"
    with open(json_path, "w") as f:
        json.dump(recommendation, f, indent=2, ensure_ascii=False)
    print(f"Saved recommendation: {json_path}")
    print(f"\nConclusion: {recommendation['conclusion']}")


if __name__ == "__main__":
    main()
