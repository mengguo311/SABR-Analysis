#!/usr/bin/env python3
"""
SABR Multi-Version Path Comparison Script.
Simulates v1-v5 (and v6) using identical underlying random shocks
and plots their returns (diffs) and levels in a premium 2x2 dashboard.
"""

import json
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Resolve path to include fitting folder to import SABR
sys.path.insert(0, str(Path(__file__).resolve().parent / "fitting"))
from SABR import dict_to_params, simulate_sabr_with_shocks

# Fonts and style settings for high-quality visual aesthetics
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'grid.color': '#E2E8F0',
    'grid.linewidth': 0.8,
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 1.0,
    'figure.facecolor': 'white',
})

# Version color palette mapping
VERSION_COLORS = {
    "v1": "#9333EA",  # Purple
    "v2": "#2563EB",  # Blue
    "v3": "#0D9488",  # Teal
    "v4": "#EA580C",  # Orange
    "v5": "#E11D48",  # Rose Red
    "v6": "#10B981",  # Emerald Green
    "v7": "#2563EB",  # Blue
    "v8": "#E11D48",  # Rose Red
}


def main():
    parser = argparse.ArgumentParser(description="Compare SABR path simulation across versions.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for path generation (default: 2026)")
    parser.add_argument("--years", type=float, default=5.0, help="Number of simulation years (default: 5.0)")
    parser.add_argument("--days-per-year", type=int, default=252, help="Trading days per year (default: 252)")
    parser.add_argument("--s1-0", type=float, default=500.0, help="Initial S&P 500 level (default: 500.0)")
    parser.add_argument("--y2-0", type=float, default=2.0, help="Initial 10Y Yield level (default: 2.0)")
    parser.add_argument("--fig-output", default="outputs/figures/SABR_version_comparison.png", help="Path to save figure")
    parser.add_argument("--shocks-file", default=None, help="Path to external shocks file (.csv, .npy, or .txt) with shape (steps, 4)")
    parser.add_argument("--hist-file", default="/home/u00134/data/train_sp500_us10y.csv", help="Path to historical comparison CSV")
    args = parser.parse_args()

    # Determine shocks source
    shocks_path = None
    if args.shocks_file:
        shocks_path = Path(args.shocks_file)
        if not shocks_path.exists():
            raise FileNotFoundError(f"Shocks file not found: {shocks_path}")
        print(f"Loading shocks from: {shocks_path}")
        if shocks_path.suffix == ".npy":
            shocks = np.load(shocks_path)
        elif shocks_path.suffix == ".csv":
            df_shocks = pd.read_csv(shocks_path)
            if len(df_shocks.columns) >= 4:
                shocks = df_shocks.iloc[:, :4].to_numpy()
            else:
                raise ValueError(f"CSV file must have at least 4 columns of shocks, got {len(df_shocks.columns)}")
        else:
            shocks = np.loadtxt(shocks_path)
        
        if shocks.ndim != 2 or shocks.shape[1] < 4:
            raise ValueError(f"Shocks must be a 2D array of shape (steps, 4+), got {shocks.shape}")
        
        steps = shocks.shape[0]
        args.years = steps / args.days_per_year
        dt = 1.0 / args.days_per_year
        sqrt_dt = np.sqrt(dt)
        Z1 = shocks[:, 0]
        Z2 = shocks[:, 1]
        Z3 = shocks[:, 2]
        Z4 = shocks[:, 3]
        print(f"Loaded {steps} steps of shocks from file.")
    else:
        steps = int(round(args.years * args.days_per_year))
        dt = 1.0 / args.days_per_year
        sqrt_dt = np.sqrt(dt)
        # Pre-generate random shocks once
        np.random.seed(args.seed)
        Z1 = np.random.normal(0, 1, steps)
        Z2 = np.random.normal(0, 1, steps)
        Z3 = np.random.normal(0, 1, steps)
        Z4 = np.random.normal(0, 1, steps)

    # Load historical data for comparison
    hist_data = None
    if args.hist_file:
        hist_path = Path(args.hist_file)
        if hist_path.exists():
            try:
                print(f"Loading historical data for comparison from: {hist_path}")
                df_raw = pd.read_csv(hist_path)
                first_col = df_raw.columns[0]
                if str(first_col).lower() in {"date", "day", "index", "", "unnamed: 0"}:
                    df_raw = df_raw.set_index(first_col)
                
                col1, col2 = None, None
                for c1_cand, c2_cand in [("sp500", "DGS10"), ("SP500", "DGS10"), ("Asset_1_Return", "Asset_2_Return"), ("asset_1", "asset_2")]:
                    if c1_cand in df_raw.columns and c2_cand in df_raw.columns:
                        col1, col2 = c1_cand, c2_cand
                        break
                if col1 is None:
                    numeric_cols = list(df_raw.select_dtypes(include=[np.number]).columns)
                    col1, col2 = numeric_cols[0], numeric_cols[1]
                
                df_hist = df_raw[[col1, col2]].copy()
                df_hist[col1] = pd.to_numeric(df_hist[col1], errors="coerce")
                df_hist[col2] = pd.to_numeric(df_hist[col2], errors="coerce")
                df_hist = df_hist.dropna()
                
                if len(df_hist) >= steps:
                    df_hist_sub = df_hist.iloc[-steps:]
                else:
                    print(f"Warning: historical data has only {len(df_hist)} rows, less than {steps} steps. Using all rows.")
                    df_hist_sub = df_hist
                
                h_ret1 = df_hist_sub[col1].to_numpy()
                h_ret2 = df_hist_sub[col2].to_numpy()
                
                h_S1 = np.zeros(len(h_ret1) + 1)
                h_S1[0] = args.s1_0
                for t in range(len(h_ret1)):
                    h_S1[t+1] = h_S1[t] * (1.0 + h_ret1[t])
                    
                h_Y2 = np.zeros(len(h_ret2) + 1)
                h_Y2[0] = args.y2_0
                for t in range(len(h_ret2)):
                    h_Y2[t+1] = h_Y2[t] + h_ret2[t]
                    
                hist_data = {
                    "ret1": h_ret1,
                    "ret2": h_ret2,
                    "S1": h_S1,
                    "Y2": h_Y2
                }
                print(f"Prepared {len(h_ret1)} steps of historical data starting at ({args.s1_0}, {args.y2_0}).")
            except Exception as e:
                print(f"Warning: Failed to process historical data: {e}")
        else:
            print(f"Warning: Historical file {hist_path} not found.")

    versions = [ "v3", "v4", "v5", "v6", "v7", "v8"]
    paths_data = {}

    src_dir = Path(__file__).resolve().parent

    # Prepare standard shocks array of shape (1, steps, 4)
    sim_shocks = np.stack([Z1, Z2, Z3, Z4], axis=-1)  # shape (steps, 4)
    sim_shocks = np.expand_dims(sim_shocks, axis=0)  # shape (1, steps, 4)

    for v in versions:
        param_path = src_dir / f"SABR_fitted_params_{v}.json"
        if not param_path.exists():
            print(f"Skipping {v}: {param_path.name} not found.")
            continue
        
        print(f"Simulating {v} with seed {args.seed}...")
        try:
            with open(param_path, 'r') as f:
                config = json.load(f)
            params_dict = config.get("params", {})
        except Exception as e:
            print(f"Error loading {param_path}: {e}")
            continue

        params_obj = dict_to_params(params_dict)
        
        ret1_arr, ret2_arr, S1_arr, Y2_arr = simulate_sabr_with_shocks(
            params_obj, sim_shocks, y2_0=args.y2_0, s1_0=args.s1_0
        )
        ret1, ret2 = ret1_arr[0], ret2_arr[0]
        S1, Y2 = S1_arr[0], Y2_arr[0]
        
        paths_data[v] = {
            "ret1": ret1,
            "ret2": ret2,
            "S1": S1,
            "Y2": Y2
        }

    if not paths_data:
        print("Error: No version parameter files found.")
        return

    # Create visual plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex='col')
    title_suffix = f"Shocks Source: File ({shocks_path.name})" if shocks_path else f"Shocks Seed: {args.seed}"
    fig.suptitle(f"SABR Model Multi-Version Path Comparison\n{title_suffix} | Duration: {args.years:.2f} Years ({steps} steps)", 
                 fontsize=15, fontweight='bold', color='#1E293B', y=0.97)

    t_range_steps = np.arange(steps)
    t_range_points = np.arange(steps + 1)

    # 1. Diffs comparison (Asset 1 Return)
    ax_d1 = axes[0, 0]
    # 2. Diffs comparison (Asset 2 Diff)
    ax_d2 = axes[0, 1]
    # 3. Levels comparison (Asset 1 Level)
    ax_l1 = axes[1, 0]
    # 4. Levels comparison (Asset 2 Level)
    ax_l2 = axes[1, 1]

    # Plot historical comparison data first so it sits behind version paths nicely
    if hist_data is not None:
        h_len = len(hist_data["ret1"])
        h_t_steps = np.arange(h_len)
        h_t_points = np.arange(h_len + 1)
        
        # Plot levels (solid thicker dark navy line)
        ax_l1.plot(h_t_points, hist_data["S1"], color="#0F172A", linewidth=2.5, alpha=0.95, label="Historical (Real)", zorder=10)
        ax_l2.plot(h_t_points, hist_data["Y2"], color="#0F172A", linewidth=2.5, alpha=0.95, label="Historical (Real)", zorder=10)
        
        # Plot returns/diffs (semi-transparent solid dark navy line)
        ax_d1.plot(h_t_steps, hist_data["ret1"] * 100.0, color="#0F172A", linewidth=0.8, alpha=0.8, label="Historical (Real)", zorder=10)
        ax_d2.plot(h_t_steps, hist_data["ret2"], color="#0F172A", linewidth=0.8, alpha=0.8, label="Historical (Real)", zorder=10)

    for v, data in paths_data.items():
        color = VERSION_COLORS.get(v, "#475569")
        label = f"Version {v}"
        
        # Levels plots
        ax_l1.plot(t_range_points, data["S1"], color=color, linewidth=1.5, alpha=0.85, label=label)
        ax_l2.plot(t_range_points, data["Y2"], color=color, linewidth=1.5, alpha=0.85, label=label)
        
        # Diffs plots (using thinner lines to prevent overlap blur)
        ax_d1.plot(t_range_steps, data["ret1"] * 100.0, color=color, linewidth=0.6, alpha=0.45, label=label)
        ax_d2.plot(t_range_steps, data["ret2"], color=color, linewidth=0.6, alpha=0.45, label=label)

    # Format Subplot 1 (Stock Return Diff)
    ax_d1.set_title("Asset 1 (Stock) Daily Return", fontweight='semibold', color='#0F172A')
    ax_d1.set_ylabel("Daily Return (%)")
    ax_d1.grid(True, linestyle='--', alpha=0.6)
    
    # Format Subplot 2 (Yield Change Diff)
    ax_d2.set_title("Asset 2 (Bond Yield) Daily Yield Diff", fontweight='semibold', color='#0F172A')
    ax_d2.set_ylabel("Yield Change (%)")
    ax_d2.grid(True, linestyle='--', alpha=0.6)

    # Format Subplot 3 (Stock Price Level)
    ax_l1.set_title("Asset 1 (Stock) Price Level", fontweight='semibold', color='#0F172A')
    ax_l1.set_xlabel("Trading Day")
    ax_l1.set_ylabel("Price Level")
    ax_l1.grid(True, linestyle='--', alpha=0.6)
    ax_l1.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')

    # Format Subplot 4 (Bond Yield Level)
    ax_l2.set_title("Asset 2 (Bond Yield) Yield Level", fontweight='semibold', color='#0F172A')
    ax_l2.set_xlabel("Trading Day")
    ax_l2.set_ylabel("Yield Level (%)")
    ax_l2.grid(True, linestyle='--', alpha=0.6)
    ax_l2.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')

    # Add a horizontal line at 0 for yield level to visualize floor
    ax_l2.axhline(0.0, color='#94A3B8', linestyle=':', linewidth=1.2, label="Zero Floor")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    
    # Output file saving
    out_fig_path = Path(args.fig_output)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Successfully generated comparison plot: {out_fig_path.resolve()}")


if __name__ == "__main__":
    main()
