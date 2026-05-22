#!/usr/bin/env python3
"""
SABR Parameter Sensitivity and Uncertainty Bands Analysis
==========================================================
本脚本的主要作用：
1. 对传入的多个参数 JSON 文件，利用多组不同的随机数种子进行蒙特卡洛模拟。
2. 对不同随机数种子生成的模拟范围，利用色块（Uncertainty Bands，如 10%-90% 和 25%-75% 分位数区间）进行可视化。
3. 加载原始历史数据（如 S&P 500 和 US 10Y Yield）作为参考基准，重叠在同一图表中。
4. 允许传入时间长度（years）、随机数种子数、初始水平值等参数。
5. 在同一张 2x2 仪表盘图表中，对比展示不同参数配置下的价格/收益率水平区间，以及滚动波动率和滚动相关性的演化区间。

Usage:
  python eval/sabr_parameter_sensitivity.py --params SABR_fitted_params_v7.json SABR_fitted_params_v8.json --years 5 --num-seeds 30
"""

import json
import argparse
import sys
from pathlib import Path

# Insert fitting directory to sys.path to import SABR
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fitting"))
from SABR import SabrParams, simulate_sabr_with_shocks, dict_to_params

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless rendering
import matplotlib.pyplot as plt

# # 解决绘图时中日文字体显示问题
# plt.rcParams['font.sans-serif'] = ['SimHei', 'Hiragino Sans GB', 'Yu Gothic', 'sans-serif']
# plt.rcParams['axes.unicode_minus'] = False

# High-quality premium plot styling
plt.rcParams.update({
    # 'font.family': 'sans-serif',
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

# Color palettes for different parameter configurations (up to 5 configs)
CONFIG_PALETTES = [
    {
        "name": "v8",
        "primary": "#E11D48",    # Rose Red
        "band_outer": "#FDA4AF", # Light Rose
        "band_inner": "#FECDD3", # Lighter Rose
    },
    {
        "name": "v7",
        "primary": "#2563EB",    # Blue
        "band_outer": "#93C5FD", # Light Blue
        "band_inner": "#BFDBFE", # Lighter Blue
    },
    {
        "name": "v6",
        "primary": "#0D9488",    # Teal
        "band_outer": "#99F6E4", # Light Teal
        "band_inner": "#CCFBF1", # Lighter Teal
    },
    {
        "name": "v5",
        "primary": "#EA580C",    # Orange
        "band_outer": "#FDBA74", # Light Orange
        "band_inner": "#FFEDD5", # Lighter Orange
    },
    {
        "name": "v4",
        "primary": "#7C3AED",    # Purple
        "band_outer": "#C4B5FD", # Light Purple
        "band_inner": "#DDD6FE", # Lighter Purple
    }
]

# Historical data reference color
HIST_COLOR = "#0F172A"  # Dark Slate / Navy Black


def load_params(path: Path) -> SabrParams:
    """Loads parameter dictionary from json config and returns SabrParams."""
    try:
        with open(path, 'r') as f:
            config = json.load(f)
        return dict_to_params(config.get("params", {}))
    except Exception as e:
        print(f"Error loading parameters from {path}: {e}")
        return dict_to_params({})


def run_simulations_for_config(
    params: SabrParams, 
    steps: int, 
    dt: float, 
    sqrt_dt: float,
    seeds: list, 
    s1_0: float, 
    y2_0: float,
    rolling_window: int
) -> dict:
    """Runs multiple simulations under different seeds and calculates statistics."""
    num_seeds = len(seeds)
    
    # Construct vectorized shocks array of shape (num_seeds, steps, 4)
    # matching exact legacy shock generation for seed reproducibility
    shocks = np.empty((num_seeds, steps, 4))
    for i, seed in enumerate(seeds):
        np.random.seed(seed)
        shocks[i, :, 0] = np.random.normal(0, 1, steps)
        shocks[i, :, 1] = np.random.normal(0, 1, steps)
        shocks[i, :, 2] = np.random.normal(0, 1, steps)
        shocks[i, :, 3] = np.random.normal(0, 1, steps)

    # Run the unified vectorized simulation engine
    all_ret1, all_ret2, all_S1, all_Y2 = simulate_sabr_with_shocks(params, shocks, y2_0, s1_0)

    # Pre-allocate rolling metrics
    all_roll_vol1 = np.zeros((num_seeds, steps))
    all_roll_corr = np.zeros((num_seeds, steps))
    
    # Calculate rolling window metrics for each seed path
    for i in range(num_seeds):
        s_ret1 = pd.Series(all_ret1[i])
        s_ret2 = pd.Series(all_ret2[i])
        
        # Annualized rolling volatility of Asset 1
        roll_vol1 = s_ret1.rolling(window=rolling_window).std() * np.sqrt(252)
        all_roll_vol1[i, :] = roll_vol1.to_numpy()
        
        # Rolling correlation between Asset 1 and Asset 2
        roll_corr = s_ret1.rolling(window=rolling_window).corr(s_ret2)
        all_roll_corr[i, :] = roll_corr.to_numpy()
        
    # Compute quantiles across seeds
    # 10th, 25th, 50th (median), 75th, 90th percentiles
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    
    stats = {
        "S1": {q: np.nanpercentile(all_S1, q * 100, axis=0) for q in quantiles},
        "Y2": {q: np.nanpercentile(all_Y2, q * 100, axis=0) for q in quantiles},
        "roll_vol1": {q: np.nanpercentile(all_roll_vol1, q * 100, axis=0) for q in quantiles},
        "roll_corr": {q: np.nanpercentile(all_roll_corr, q * 100, axis=0) for q in quantiles},
    }
    
    return stats


def load_historical_data(path: Path, steps: int, s1_0: float, y2_0: float,
                          rolling_window: int) -> dict:
    """Loads, cleans, and computes rolling metrics for the historical reference data."""
    if not path.exists():
        print(f"Warning: Historical data file {path} not found.")
        return None
        
    try:
        df_raw = pd.read_csv(path)
        first_col = df_raw.columns[0]
        if str(first_col).lower() in {"date", "day", "index", "", "unnamed: 0"}:
            df_raw = df_raw.set_index(first_col)
            
        col1, col2 = None, None
        for c1_cand, c2_cand in [("sp500", "DGS10"), ("SP500", "DGS10"),
                               ("Asset_1_Return", "Asset_2_Return"), ("asset_1", "asset_2")]:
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
        
        # Take trailing steps
        if len(df_hist) >= steps:
            df_hist_sub = df_hist.iloc[-steps:]
        else:
            print(f"Warning: Historical data has only {len(df_hist)} rows, less than requested simulation steps ({steps}).")
            df_hist_sub = df_hist
            
        h_ret1 = df_hist_sub[col1].to_numpy()
        h_ret2 = df_hist_sub[col2].to_numpy()
        
        # Level reconstruction
        h_S1 = np.zeros(len(h_ret1) + 1)
        h_S1[0] = s1_0
        for t in range(len(h_ret1)):
            h_S1[t+1] = h_S1[t] * (1.0 + h_ret1[t])
            
        h_Y2 = np.zeros(len(h_ret2) + 1)
        h_Y2[0] = y2_0
        for t in range(len(h_ret2)):
            h_Y2[t+1] = h_Y2[t] + h_ret2[t]
            
        # Rolling metrics
        s_h_ret1 = pd.Series(h_ret1)
        s_h_ret2 = pd.Series(h_ret2)
        h_roll_vol1 = s_h_ret1.rolling(window=rolling_window).std() * np.sqrt(252)
        h_roll_corr = s_h_ret1.rolling(window=rolling_window).corr(s_h_ret2)
        
        return {
            "steps": len(h_ret1),
            "ret1": h_ret1,
            "ret2": h_ret2,
            "S1": h_S1,
            "Y2": h_Y2,
            "roll_vol1": h_roll_vol1.to_numpy(),
            "roll_corr": h_roll_corr.to_numpy()
        }
    except Exception as e:
        print(f"Warning: Failed to load historical data: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo Sensitivity & Band Plotting for SABR Params.")
    parser.add_argument("--params", nargs="+", default=["SABR_fitted_params_v7.json", "SABR_fitted_params_v8.json"],
                        help="List of parameter JSON files to compare and plot.")
    parser.add_argument("--years", type=float, default=5.0, help="Simulation duration in years.")
    parser.add_argument("--days-per-year", type=int, default=252, help="Trading days per year.")
    parser.add_argument("--num-seeds", type=int, default=30, help="Number of random seeds for bands.")
    parser.add_argument("--seeds", default=None, help="Comma-separated list of explicit seeds (e.g. 2026,2027). Overrides --num-seeds.")
    parser.add_argument("--s1-0", type=float, default=500.0, help="Initial Stock price level S1_0.")
    parser.add_argument("--y2-0", type=float, default=2.0, help="Initial Bond yield level Y2_0.")
    parser.add_argument("--rolling-window", type=int, default=126, help="Window size for rolling volatility & correlation metrics.")
    parser.add_argument("--hist-file", default="/home/u00134/data/train_sp500_us10y.csv", help="Historical data CSV path.")
    parser.add_argument("--output", default="outputs/figures/sabr_parameter_sensitivity.png", help="Output path for figure.")
    parser.add_argument("--no-hist", action="store_true", help="Do not plot historical data reference line.")
    args = parser.parse_args()
    
    # 1. Resolve Seeds
    if args.seeds:
        try:
            seeds = [int(s.strip()) for s in args.seeds.split(",")]
            print(f"Using {len(seeds)} explicit seeds: {seeds}")
        except ValueError:
            print("Error: Invalid seeds list format. Use comma-separated integers.", file=sys.stderr)
            sys.exit(1)
    else:
        seeds = [2026 + i for i in range(args.num_seeds)]
        print(f"Using {len(seeds)} generated seeds starting from 2026.")
        
    steps = int(round(args.years * args.days_per_year))
    dt = 1.0 / args.days_per_year
    sqrt_dt = np.sqrt(dt)
    
    # 2. Load Historical Data
    hist_data = None
    if not args.no_hist:
        print(f"Loading historical reference data from {args.hist_file}...")
        hist_data = load_historical_data(
            Path(args.hist_file), steps, args.s1_0, args.y2_0, args.rolling_window
        )
        if hist_data:
            print(f"Successfully prepared {hist_data['steps']} trading days of historical data.")
            
    # 3. Simulate Paths for Each Parameters Config File
    config_results = []
    
    for idx, p_path_str in enumerate(args.params):
        p_path = Path(p_path_str)
        # Try local or absolute path
        if not p_path.exists():
            # Try to resolve relative to project root
            resolved_path = Path(__file__).resolve().parent.parent / p_path.name
            if resolved_path.exists():
                p_path = resolved_path
            else:
                print(f"Skipping {p_path_str}: File not found.")
                continue
                
        print(f"Running simulations for parameter config: {p_path.name}...")
        params = load_params(p_path)
        
        # Simulate and calculate metrics across seeds
        stats = run_simulations_for_config(
            params, steps, dt, sqrt_dt, seeds, args.s1_0, args.y2_0, args.rolling_window
        )
        
        palette = CONFIG_PALETTES[idx % len(CONFIG_PALETTES)]
        config_results.append({
            "label": p_path.stem.replace("SABR_fitted_params_", ""),
            "stats": stats,
            "color": palette["primary"],
            "band_outer": palette["band_outer"],
            "band_inner": palette["band_inner"]
        })
        
    if not config_results:
        print("Error: No valid parameter files could be loaded. Exiting.", file=sys.stderr)
        sys.exit(1)
        
    # 4. Generate Dashboard Visualization
    print("Generating uncertainty bands comparison dashboard...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex='col')
    fig.suptitle(
        f"SABR Monte Carlo Parameter Sensitivity Analysis\n"
        f"Simulation Length: {args.years:.1f} Years ({steps} steps) | Seeds Run: {len(seeds)}",
        fontsize=15, fontweight='bold', color='#1E293B', y=0.97
    )
    
    ax_s1 = axes[0, 0]  # S&P 500 Level
    ax_y2 = axes[0, 1]  # 10Y Yield Level
    ax_vol = axes[1, 0] # Rolling Volatility
    ax_corr = axes[1, 1] # Rolling Correlation
    
    t_points = np.arange(steps + 1)
    t_steps = np.arange(steps)
    
    # A. Draw simulated confidence bands for each config
    for cfg in config_results:
        label = cfg["label"]
        stats = cfg["stats"]
        color = cfg["color"]
        c_outer = cfg["band_outer"]
        c_inner = cfg["band_inner"]
        
        # S1 Price Level
        ax_s1.fill_between(t_points, stats["S1"][0.10], stats["S1"][0.90],
                           color=c_outer, alpha=0.25, zorder=2)
        ax_s1.fill_between(t_points, stats["S1"][0.25], stats["S1"][0.75],
                           color=c_inner, alpha=0.35, zorder=3)
        ax_s1.plot(t_points, stats["S1"][0.50], color=color, linewidth=1.8,
                   label=f"{label} (Median)", zorder=4)
                   
        # Y2 Yield Level
        ax_y2.fill_between(t_points, stats["Y2"][0.10], stats["Y2"][0.90],
                           color=c_outer, alpha=0.25, zorder=2)
        ax_y2.fill_between(t_points, stats["Y2"][0.25], stats["Y2"][0.75],
                           color=c_inner, alpha=0.35, zorder=3)
        ax_y2.plot(t_points, stats["Y2"][0.50], color=color, linewidth=1.8,
                   label=f"{label} (Median)", zorder=4)
                   
        # Rolling Volatility
        ax_vol.fill_between(t_steps, stats["roll_vol1"][0.10] * 100.0, stats["roll_vol1"][0.90] * 100.0,
                            color=c_outer, alpha=0.25, zorder=2)
        ax_vol.fill_between(t_steps, stats["roll_vol1"][0.25] * 100.0, stats["roll_vol1"][0.75] * 100.0,
                            color=c_inner, alpha=0.35, zorder=3)
        ax_vol.plot(t_steps, stats["roll_vol1"][0.50] * 100.0, color=color, linewidth=1.8,
                    label=f"{label} (Median)", zorder=4)
                    
        # Rolling Correlation
        ax_corr.fill_between(t_steps, stats["roll_corr"][0.10], stats["roll_corr"][0.90],
                             color=c_outer, alpha=0.20, zorder=2)
        ax_corr.fill_between(t_steps, stats["roll_corr"][0.25], stats["roll_corr"][0.75],
                             color=c_inner, alpha=0.30, zorder=3)
        ax_corr.plot(t_steps, stats["roll_corr"][0.50], color=color, linewidth=1.8,
                     label=f"{label} (Median)", zorder=4)
                     
    # B. Overlay historical/original reference line (with high contrast)
    if hist_data:
        h_t_points = np.arange(hist_data["steps"] + 1)
        h_t_steps = np.arange(hist_data["steps"])
        
        ax_s1.plot(h_t_points, hist_data["S1"], color=HIST_COLOR, linewidth=2.5,
                   linestyle="-", label="Historical (Real)", zorder=10)
        ax_y2.plot(h_t_points, hist_data["Y2"], color=HIST_COLOR, linewidth=2.5,
                   linestyle="-", label="Historical (Real)", zorder=10)
        ax_vol.plot(h_t_steps, hist_data["roll_vol1"] * 100.0, color=HIST_COLOR, linewidth=2.5,
                    linestyle="-", label="Historical (Real)", zorder=10)
        ax_corr.plot(h_t_steps, hist_data["roll_corr"], color=HIST_COLOR, linewidth=2.5,
                     linestyle="-", label="Historical (Real)", zorder=10)
                     
    # C. Formatting axes and grids
    # Subplot 1: Stock Price Level
    ax_s1.set_title("Asset 1 (Stock) Price Level Path Bands", fontweight='semibold', color='#0F172A')
    ax_s1.set_ylabel("Price Level")
    ax_s1.grid(True, linestyle='--', alpha=0.6)
    ax_s1.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')
    
    # Subplot 2: Bond Yield Level
    ax_y2.set_title("Asset 2 (Bond Yield) Yield Level Path Bands", fontweight='semibold', color='#0F172A')
    ax_y2.set_ylabel("Yield Level (%)")
    ax_y2.axhline(0.0, color='#94A3B8', linestyle=':', linewidth=1.2)
    ax_y2.grid(True, linestyle='--', alpha=0.6)
    ax_y2.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')
    
    # Subplot 3: Rolling Volatility
    ax_vol.set_title(f"Asset 1 Rolling {args.rolling_window}D Annualized Volatility Bands", fontweight='semibold', color='#0F172A')
    ax_vol.set_xlabel("Trading Day")
    ax_vol.set_ylabel("Annualized Volatility (%)")
    ax_vol.grid(True, linestyle='--', alpha=0.6)
    ax_vol.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')
    
    # Subplot 4: Rolling Correlation
    ax_corr.set_title(f"Rolling {args.rolling_window}D Asset 1/2 Correlation Bands", fontweight='semibold', color='#0F172A')
    ax_corr.set_xlabel("Trading Day")
    ax_corr.set_ylabel("Correlation Coefficient")
    ax_corr.set_ylim(-1.05, 1.05)
    ax_corr.axhline(0.0, color='#94A3B8', linestyle=':', linewidth=1.2)
    ax_corr.grid(True, linestyle='--', alpha=0.6)
    ax_corr.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor='#E2E8F0')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    
    # D. Save Output Figure
    out_fig_path = Path(args.output)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Successfully generated uncertainty bands dashboard: {out_fig_path.resolve()}")


if __name__ == "__main__":
    main()
