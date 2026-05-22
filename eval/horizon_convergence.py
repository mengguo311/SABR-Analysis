#!/usr/bin/env python3
"""
SABR Horizon Convergence Analysis
==================================
用相同的随机数种子生成不同总长度的 SABR 模拟路径 (例如 5Y, 10Y, 15Y, 20Y, 30Y),
然后截取每条路径的「最近 N 年」窗口, 绘制在同一张图中进行对比。

核心洞察:
  因为使用了相同的随机种子, 较长模拟的「前 5 年」与短模拟的「全部 5 年」共享
  完全相同的随机冲击 Z1~Z4。但较长模拟的波动率状态 (alpha1, alpha2) 已经经历了
  更长的均值回复与 vol-of-vol 演化, 因此「最近 5 年」窗口下的路径特征会有所不同。
  这揭示了 SABR 模型在不同模拟起始条件下的路径稳定性与遍历性。

Usage:
  python eval/horizon_convergence.py
  python eval/horizon_convergence.py --horizons 5 10 15 20 30 --window 5
  python eval/horizon_convergence.py --params SABR_fitted_params_v7.json --seed 42
  python eval/horizon_convergence.py --window 3 --output outputs/figures/horizon_3y.png
"""

import sys
import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless rendering — no GUI needed
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Add project root / fitting to sys.path so we can import SABR.py
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "fitting"))

from SABR import load_fitted_config, generate_sabr_2assets, DEFAULT_PARAMS

# ---------------------------------------------------------------------------
# Plotting aesthetics
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.8,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "figure.facecolor": "white",
})

# Distinct color palette for up to 7 horizon lines
HORIZON_COLORS = [
    "#E11D48",  # Rose
    "#EA580C",  # Orange
    "#CA8A04",  # Amber
    "#16A34A",  # Green
    "#2563EB",  # Blue
    "#7C3AED",  # Violet
    "#0F172A",  # Slate/Black
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="SABR Horizon Convergence: compare the last N years of "
                    "simulations with varying total lengths.")
    parser.add_argument(
        "--params",
        default=str(PROJECT_ROOT / "SABR_fitted_params_v8.json"),
        help="Path to fitted params JSON (default: SABR_fitted_params_v8.json)")
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=[5, 10, 15, 20, 30],
        help="List of total simulation lengths in years (default: 5 10 15 20 30)")
    parser.add_argument(
        "--window", type=int, default=5,
        help="Number of trailing years to crop and compare (default: 5)")
    parser.add_argument(
        "--seed", type=int, default=2026,
        help="Random seed (default: 2026)")
    parser.add_argument(
        "--days-per-year", type=int, default=252,
        help="Trading days per year (default: 252)")
    parser.add_argument(
        "--s1-0", type=float, default=500.0,
        help="Initial stock level for level reconstruction (default: 500.0)")
    parser.add_argument(
        "--y2-0", type=float, default=2.0,
        help="Initial bond yield level (default: 2.0)")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "figures" / "horizon_convergence.png"),
        help="Output figure path")
    parser.add_argument(
        "--hist-file", default="~/data/train_sp500_us10y.csv",
        help="Path to historical data CSV for comparison overlay (optional)")
    return parser.parse_args()


def run_simulation(params, total_years, seed, days_per_year, tmp_dir):
    """Run a single SABR simulation and return the daily returns array."""
    steps = int(round(total_years * days_per_year))
    tmp_csv = tmp_dir / f"_tmp_horizon_{total_years}y.csv"

    df = generate_sabr_2assets(
        params=params,
        days_per_year=days_per_year,
        steps=steps,
        seed=seed,
        output=str(tmp_csv),
        show_plot=False,
    )

    # Clean up temporary file
    if tmp_csv.exists():
        tmp_csv.unlink()

    return df["Asset_1_Return"].to_numpy(), df["Asset_2_Return"].to_numpy()


def returns_to_levels(ret1, ret2, s1_0, y2_0):
    """Convert daily returns/diffs to cumulative price/yield levels."""
    s1 = np.zeros(len(ret1) + 1)
    s1[0] = s1_0
    for t in range(len(ret1)):
        s1[t + 1] = s1[t] * np.exp(ret1[t])

    y2 = np.zeros(len(ret2) + 1)
    y2[0] = y2_0
    for t in range(len(ret2)):
        y2[t + 1] = y2[t] + ret2[t]

    return s1, y2


def main():
    args = parse_args()

    # Load parameters
    params_path = Path(args.params)
    if params_path.exists():
        params, _, config = load_fitted_config(str(params_path))
        print(f"Loaded params from: {params_path}")
        print(f"  Date range: {config.get('date_range', 'N/A')}")
        print(f"  Loss: {config.get('loss', 'N/A')}")
    else:
        params = DEFAULT_PARAMS.copy()
        print(f"Warning: {params_path} not found, using DEFAULT_PARAMS.")

    window_days = args.window * args.days_per_year
    horizons = sorted(args.horizons)

    # Validate: all horizons must be >= window
    for h in horizons:
        if h < args.window:
            print(f"Error: horizon {h}Y is shorter than window {args.window}Y. "
                  f"Skipping.")
            horizons.remove(h)

    if not horizons:
        print("Error: No valid horizons remaining after filtering.")
        return

    # Create temp directory for intermediate CSVs
    tmp_dir = PROJECT_ROOT / "data" / "generated" / "_tmp_horizon"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Run simulations
    sim_results = {}
    for h in horizons:
        print(f"\nSimulating {h}Y (seed={args.seed})...")
        ret1, ret2 = run_simulation(
            params, h, args.seed, args.days_per_year, tmp_dir)
        total_steps = len(ret1)
        crop_start = max(total_steps - window_days, 0)

        # Crop the last `window_days` of returns
        cropped_ret1 = ret1[crop_start:]
        cropped_ret2 = ret2[crop_start:]

        # Build levels from the cropped returns (start from common initial values)
        s1_levels, y2_levels = returns_to_levels(
            cropped_ret1, cropped_ret2, args.s1_0, args.y2_0)

        sim_results[h] = {
            "ret1": cropped_ret1,
            "ret2": cropped_ret2,
            "S1": s1_levels,
            "Y2": y2_levels,
        }
        print(f"  Total steps: {total_steps}, Cropped window: "
              f"[{crop_start}:{total_steps}] = {len(cropped_ret1)} days")

    # Clean up temp directory
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    # ------------------------------------------------------------------
    # Load historical data for comparison (optional)
    # ------------------------------------------------------------------
    hist_data = None
    hist_file_path = Path(os.path.expanduser(args.hist_file))
    if hist_file_path.exists():
        try:
            print(f"\nLoading historical data from: {hist_file_path}")
            df_hist = pd.read_csv(hist_file_path)
            col1, col2 = None, None
            for c1, c2 in [("sp500", "DGS10"), ("SP500", "DGS10"),
                           ("Asset_1_Return", "Asset_2_Return")]:
                if c1 in df_hist.columns and c2 in df_hist.columns:
                    col1, col2 = c1, c2
                    break
            if col1 and col2:
                df_hist = df_hist[[col1, col2]].dropna()
                h_ret1 = df_hist[col1].to_numpy()[-window_days:]
                h_ret2 = df_hist[col2].to_numpy()[-window_days:]
                h_s1, h_y2 = returns_to_levels(h_ret1, h_ret2, args.s1_0, args.y2_0)
                hist_data = {"ret1": h_ret1, "ret2": h_ret2, "S1": h_s1, "Y2": h_y2}
                print(f"  Historical window: last {len(h_ret1)} days "
                      f"({len(h_ret1)/args.days_per_year:.1f}Y)")
        except Exception as e:
            print(f"Warning: Failed to load historical data: {e}")
    else:
        print(f"Warning: Historical file {hist_file_path} not found.")

    # ------------------------------------------------------------------
    # Create the 2x2 Dashboard
    # ------------------------------------------------------------------
    print(f"\nGenerating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex="col")
    fig.suptitle(
        f"SABR Horizon Convergence — Last {args.window}Y Window "
        f"(Seed: {args.seed})",
        fontsize=14, fontweight="bold", color="#1E293B", y=0.97)

    ax_r1 = axes[0, 0]  # Stock returns
    ax_r2 = axes[0, 1]  # Bond yield diffs
    ax_l1 = axes[1, 0]  # Stock levels
    ax_l2 = axes[1, 1]  # Bond yield levels

    # Plot historical as background
    if hist_data is not None:
        h_days = np.arange(len(hist_data["ret1"]))
        h_pts = np.arange(len(hist_data["S1"]))
        hist_kw = dict(color="#94A3B8", linewidth=0.7, alpha=0.45,
                       label="Historical (Real)", zorder=1)
        ax_r1.plot(h_days, hist_data["ret1"] * 100.0, **hist_kw)
        ax_r2.plot(h_days, hist_data["ret2"], **hist_kw)
        hist_kw_l = dict(color="#94A3B8", linewidth=2.0, alpha=0.6,
                         label="Historical (Real)", zorder=1)
        ax_l1.plot(h_pts, hist_data["S1"], **hist_kw_l)
        ax_l2.plot(h_pts, hist_data["Y2"], **hist_kw_l)

    # Plot simulated horizons
    for i, h in enumerate(horizons):
        data = sim_results[h]
        color = HORIZON_COLORS[i % len(HORIZON_COLORS)]
        label = f"{h}Y total → last {args.window}Y"
        steps = len(data["ret1"])
        t_steps = np.arange(steps)
        t_points = np.arange(steps + 1)

        # Returns
        ax_r1.plot(t_steps, data["ret1"] * 100.0, color=color,
                   linewidth=0.5, alpha=0.75, label=label, zorder=2 + i)
        ax_r2.plot(t_steps, data["ret2"], color=color,
                   linewidth=0.5, alpha=0.75, label=label, zorder=2 + i)

        # Levels
        ax_l1.plot(t_points, data["S1"], color=color,
                   linewidth=1.5, alpha=0.85, label=label, zorder=2 + i)
        ax_l2.plot(t_points, data["Y2"], color=color,
                   linewidth=1.5, alpha=0.85, label=label, zorder=2 + i)

    # Format axes
    ax_r1.set_title("Asset 1 (Stock) Daily Return", fontweight="semibold",
                     color="#0F172A")
    ax_r1.set_ylabel("Daily Return (%)")
    ax_r1.grid(True, linestyle="--", alpha=0.5)
    ax_r1.legend(loc="upper left", fontsize=8, framealpha=0.9)

    ax_r2.set_title("Asset 2 (Bond Yield) Daily Diff", fontweight="semibold",
                     color="#0F172A")
    ax_r2.set_ylabel("Yield Change (%)")
    ax_r2.grid(True, linestyle="--", alpha=0.5)
    ax_r2.legend(loc="upper left", fontsize=8, framealpha=0.9)

    ax_l1.set_title("Asset 1 (Stock) Price Level", fontweight="semibold",
                     color="#0F172A")
    ax_l1.set_xlabel("Trading Day (within window)")
    ax_l1.set_ylabel("Price Level")
    ax_l1.grid(True, linestyle="--", alpha=0.5)
    ax_l1.legend(loc="upper left", fontsize=8, framealpha=0.9)

    ax_l2.set_title("Asset 2 (Bond Yield) Yield Level", fontweight="semibold",
                     color="#0F172A")
    ax_l2.set_xlabel("Trading Day (within window)")
    ax_l2.set_ylabel("Yield Level (%)")
    ax_l2.grid(True, linestyle="--", alpha=0.5)
    ax_l2.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax_l2.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # Add annotation box with key statistics
    stats_text_lines = []
    for h in horizons:
        d = sim_results[h]
        ann_vol = np.std(d["ret1"]) * np.sqrt(args.days_per_year) * 100.0
        ann_ret = np.mean(d["ret1"]) * args.days_per_year * 100.0
        final_s1 = d["S1"][-1]
        corr = np.corrcoef(d["ret1"], d["ret2"])[0, 1]
        stats_text_lines.append(
            f"{h:2d}Y: AnnVol={ann_vol:5.1f}%  AnnRet={ann_ret:+5.1f}%  "
            f"S1_end={final_s1:7.1f}  Corr12={corr:+.3f}")

    stats_text = "Window Statistics (last {}Y):\n".format(args.window)
    stats_text += "\n".join(stats_text_lines)
    fig.text(0.02, 0.01, stats_text, fontsize=7.5, fontfamily="monospace",
             color="#475569", verticalalignment="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC",
                       edgecolor="#CBD5E1", alpha=0.9))

    plt.tight_layout(rect=[0, 0.08, 1, 0.95])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure: {output_path.resolve()}")

    # Print summary table to stdout
    print(f"\n{'='*72}")
    print(f"  Horizon Convergence Summary — Window: last {args.window}Y, "
          f"Seed: {args.seed}")
    print(f"{'='*72}")
    print(f"  {'Horizon':>8s} {'AnnVol%':>8s} {'AnnRet%':>8s} "
          f"{'S1_end':>10s} {'Y2_end':>8s} {'Corr12':>8s}")
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")
    for h in horizons:
        d = sim_results[h]
        ann_vol = np.std(d["ret1"]) * np.sqrt(args.days_per_year) * 100.0
        ann_ret = np.mean(d["ret1"]) * args.days_per_year * 100.0
        final_s1 = d["S1"][-1]
        final_y2 = d["Y2"][-1]
        corr = np.corrcoef(d["ret1"], d["ret2"])[0, 1]
        print(f"  {h:>5d}Y   {ann_vol:>7.2f}  {ann_ret:>+7.2f}  "
              f"{final_s1:>10.2f} {final_y2:>+7.3f}  {corr:>+7.4f}")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
