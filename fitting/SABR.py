import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 解决绘图时中日文字体显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Hiragino Sans GB', 'Yu Gothic']
plt.rcParams['axes.unicode_minus'] = False


SCRIPT_DIR = Path(__file__).resolve().parent

TRADING_DAYS = 252
EPS = 1e-12

DEFAULT_PARAMS = {
    "mu1": 0.0,
    "mu2": 0.0,
    "alpha1_0": 0.20,
    "alpha2_0": 0.25,
    "beta1": 1.0,
    "beta2": 1.0,
    "nu1": 0.40,
    "nu2": 0.50,
    "rho1": -0.60,
    "rho2": -0.50,
    "rho_12": 0.50,
    "kappa1": 0.0,   # vol mean-reversion speed (0 = random walk, for backward compat)
    "kappa2": 0.0,
}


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
    rho_12: float          # Nominal correlation (mapped to rho_normal for backward compatibility)
    beta1: float = 1.0     # Asset 1 CEV exponent (1.0 = lognormal)
    beta2: float = 1.0     # Asset 2 CEV exponent (1.0 = lognormal Shifted)
    kappa1: float = 0.0    # Vol mean-reversion speed for asset 1
    kappa2: float = 0.0    # Vol mean-reversion speed for asset 2
    
    # --- Advanced dynamics parameters ---
    kappa_y2: float = 0.0           # Yield mean reversion speed (default 0.0 for legacy fallback)
    theta_y2: float = 3.5           # Yield mean reversion center (%)
    shift_b: float = 8.0            # Yield shift displacement (%)
    rho_normal: float = 0.38        # Correlation in normal times
    rho_panic: float = -0.45        # Correlation in panic times
    alpha_threshold: float = 0.20   # Stock vol threshold for switching
    vol_sensitivity: float = 0.0    # Switch sensitivity / slope parameter (default 0.0 for legacy fallback)
    macro_switch_ratio: float = 0.5 # Time ratio parameter for macro switch


def dict_to_params(d: dict) -> SabrParams:
    """Safely convert a dict to a SabrParams dataclass, ensuring backward compatibility defaults."""
    full_dict = DEFAULT_PARAMS.copy()
    full_dict.update(d)
    
    # Detect legacy configs (which do not have advanced parameters like kappa_y2).
    # Legacy configs were calibrated assuming constant volatility for Asset 2,
    # which is mathematically equivalent to beta2 = 0.0. In legacy parameter JSONs,
    # beta2 was saved as 1.0 (default).
    if "kappa_y2" not in d:
        full_dict["beta2"] = 0.0

    # If legacy param file has rho_12 but no rho_normal, keep them in sync
    if "rho_normal" not in d and "rho_12" in d:
        full_dict["rho_normal"] = full_dict["rho_12"]
        
    import dataclasses
    valid_keys = {f.name for f in dataclasses.fields(SabrParams)}
    filtered = {k: v for k, v in full_dict.items() if k in valid_keys}
    return SabrParams(**filtered)


def reconstruct_historical_y2(diffs: np.ndarray, y2_end: float) -> np.ndarray:
    """
    Reconstruct historical yield levels by going backward from the end value.
    diffs is the array of daily differences.
    y2_end is the yield level at the end of the period.
    Returns an array of levels of length len(diffs) + 1.
    """
    n = len(diffs)
    y2 = np.zeros(n + 1)
    y2[n] = y2_end
    for i in range(n - 1, -1, -1):
        y2[i] = y2[i+1] - diffs[i]
    return y2


def simulate_sabr_with_shocks(
    params: SabrParams, 
    shocks: np.ndarray, 
    y2_0: float,
    s1_0: float = 100.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    simulations, steps, _ = shocks.shape
    dt = 1.0 / TRADING_DAYS
    sqrt_dt = np.sqrt(dt)

    alpha1_0 = max(params.alpha1_0, EPS)
    alpha2_0 = max(params.alpha2_0, EPS)
    log_alpha1 = np.full(simulations, np.log(alpha1_0), dtype=float)
    log_alpha2 = np.full(simulations, np.log(alpha2_0), dtype=float)
    log_theta1 = np.log(alpha1_0)
    log_theta2 = np.log(alpha2_0)
    
    ret1 = np.empty((simulations, steps), dtype=float)
    ret2 = np.empty((simulations, steps), dtype=float)
    
    # Track levels
    S1 = np.empty((simulations, steps + 1), dtype=float)
    S1[:, 0] = s1_0
    
    Y2 = np.empty((simulations, steps + 1), dtype=float)
    Y2[:, 0] = y2_0

    rho1 = np.clip(params.rho1, -0.999, 0.999)
    rho2 = np.clip(params.rho2, -0.999, 0.999)
    
    rho_12 = np.clip(params.rho_12, -0.999, 0.999)
    rho_normal = np.clip(params.rho_normal, -0.999, 0.999)
    rho_panic = np.clip(params.rho_panic, -0.999, 0.999)
    alpha_threshold = params.alpha_threshold
    vol_sensitivity = params.vol_sensitivity
    
    kappa_y2 = params.kappa_y2
    theta_y2 = params.theta_y2
    shift_b = params.shift_b
    beta2 = params.beta2
    
    nu1 = params.nu1
    nu2 = params.nu2
    kappa1 = params.kappa1
    kappa2 = params.kappa2
    beta1 = params.beta1

    z1 = shocks[:, :, 0]
    z2 = shocks[:, :, 1]
    z3 = shocks[:, :, 2]
    z4 = shocks[:, :, 3]

    for t in range(steps):
        alpha1 = np.exp(log_alpha1)
        alpha2 = np.exp(log_alpha2)

        # A. Dynamic stock-bond correlation coefficient
        macro_switch_step = int(steps * params.macro_switch_ratio)
        if t < macro_switch_step:
            rho_12_t = np.full_like(alpha1, rho_panic)
        else:
            rho_12_t = np.full_like(alpha1, rho_normal)
        rho_12_t = np.clip(rho_12_t, -0.999, 0.999)

        # B. Construct correlated shocks for this step
        dws1 = z1[:, t]
        dwa1 = rho1 * z1[:, t] + np.sqrt(1.0 - rho1 * rho1) * z2[:, t]
        dws2 = rho_12_t * z1[:, t] + np.sqrt(1.0 - rho_12_t * rho_12_t) * z3[:, t]
        dwa2 = rho2 * dws2 + np.sqrt(1.0 - rho2 * rho2) * z4[:, t]

        # C. Simulate Asset 1 (Stock)
        if beta1 < 0.999:
            s_beta = np.power(np.maximum(np.abs(S1[:, t]), EPS), beta1)
            dS1 = params.mu1 * S1[:, t] * dt + alpha1 * s_beta * sqrt_dt * dws1
            S1[:, t + 1] = np.maximum(S1[:, t] + dS1, EPS)
            ret1[:, t] = np.log(S1[:, t + 1] / S1[:, t])
        else:
            ret1[:, t] = params.mu1 + alpha1 * sqrt_dt * dws1
            S1[:, t + 1] = S1[:, t] * np.exp(ret1[:, t])

        # D. Simulate Asset 2 (Bond Yield)
        y2_val = Y2[:, t]
        if beta2 < EPS:
            vol_scale = np.ones_like(y2_val)
        else:
            vol_scale = np.power(np.maximum(y2_val + shift_b, EPS), beta2)
        if kappa_y2 > 0.0:
            dY2 = kappa_y2 * (theta_y2 - y2_val) * dt + alpha2 * vol_scale * sqrt_dt * dws2
        else:
            dY2 = params.mu2 + alpha2 * vol_scale * sqrt_dt * dws2
        Y2[:, t + 1] = y2_val + dY2
        ret2[:, t] = Y2[:, t + 1] - y2_val

        # E. Update volatilities (OU in log-space)
        log_alpha1 += kappa1 * (log_theta1 - log_alpha1) * dt \
                      - 0.5 * nu1 * nu1 * dt + nu1 * sqrt_dt * dwa1
        log_alpha2 += kappa2 * (log_theta2 - log_alpha2) * dt \
                      - 0.5 * nu2 * nu2 * dt + nu2 * sqrt_dt * dwa2

    return ret1, ret2, S1, Y2


def simulate_sabr(
    params: SabrParams, 
    steps: int, 
    seed: int, 
    y2_0: float, 
    s1_0: float = 100.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(size=(1, steps, 4))
    ret1, ret2, S1, Y2 = simulate_sabr_with_shocks(params, shocks, y2_0, s1_0)
    return ret1[0], ret2[0], S1[0], Y2[0]


def load_fitted_config(params_path):
    """Load parameters produced by fit_sabr_from_train.py."""
    with Path(params_path).open() as f:
        config = json.load(f)

    params = DEFAULT_PARAMS.copy()
    loaded = config.get("params", {})
    params.update(loaded)
    window_days = int(config.get("window_days", 5 * 252))
    return params, window_days, config


def generate_sabr_2assets(
    params=None,
    years=5,
    days_per_year=252,
    steps=None,
    seed=2026,
    output="/home/u00134/src/data/generated/SABR_2assets_returns.csv",
    show_plot=True,
):
    # 1. Parameter resolution
    param_dict = {**DEFAULT_PARAMS, **(params or {})}
    params_obj = dict_to_params(param_dict)
    
    if steps is None:
        steps = int(round(years * days_per_year))
    
    # 2. Legacy shock generation for seed-level reproducibility
    np.random.seed(seed)
    shocks = np.empty((1, steps, 4))
    shocks[0, :, 0] = np.random.normal(0, 1, steps)
    shocks[0, :, 1] = np.random.normal(0, 1, steps)
    shocks[0, :, 2] = np.random.normal(0, 1, steps)
    shocks[0, :, 3] = np.random.normal(0, 1, steps)
    
    y2_0 = float(param_dict.get("Y2_0", 4.0))
    
    # 3. Simulate path
    ret1_arr, ret2_arr, S1_arr, Y2_arr = simulate_sabr_with_shocks(params_obj, shocks, y2_0)
    ret1, ret2 = ret1_arr[0], ret2_arr[0]
    
    # 4. Save to CSV
    df_returns = pd.DataFrame({
        "Asset_1_Return": ret1,
        "Asset_2_Return": ret2,
    })
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True) if output_path.parent != Path("") else None
    df_returns.to_csv(output_path, index=False)
    print(f"数据已生成并保存至 {output_path}，总长度: {len(df_returns)} 日")
    print(f"收益率相关系数: {df_returns.corr().iloc[0, 1]:.4f}")

    # 5. Visualization
    if show_plot:
        fig, axes = plt.subplots(2, 3, figsize=(18, 9))
        cum_ret1 = np.r_[0.0, np.nancumsum(ret1)]
        cum_ret2 = np.r_[0.0, np.nancumsum(ret2)]

        axes[0, 0].plot(cum_ret1, color="tab:blue", linewidth=1)
        axes[0, 0].set_title("资产1 累计リターン", fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(ret1, color="tab:blue", linewidth=0.5)
        axes[0, 1].set_title("资产1 リターン推移", fontsize=14)
        axes[0, 1].grid(True, alpha=0.3)

        axes[0, 2].hist(ret1[~np.isnan(ret1)], bins=50, color="tab:blue", alpha=0.7, edgecolor="black", linewidth=0.5)
        axes[0, 2].set_title("资产1 リターン分布", fontsize=14)
        axes[0, 2].grid(True, alpha=0.3)

        axes[1, 0].plot(cum_ret2, color="tab:orange", linewidth=1)
        axes[1, 0].set_title("资产2 累计リターン", fontsize=14)
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(ret2, color="tab:orange", linewidth=0.5)
        axes[1, 1].set_title("资产2 リターン推移", fontsize=14)
        axes[1, 1].grid(True, alpha=0.3)

        axes[1, 2].hist(ret2[~np.isnan(ret2)], bins=50, color="tab:orange", alpha=0.7, edgecolor="black", linewidth=0.5)
        axes[1, 2].set_title("资产2 リターン分布", fontsize=14)
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return df_returns


def parse_args():
    parser = argparse.ArgumentParser(description="Generate and plot two-asset SABR-style data.")
    parser.add_argument("--params", default=None, help="JSON produced by fit_sabr_from_train.py")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--years", type=float, default=None, help="Override generated length in years")
    parser.add_argument("--days-per-year", type=int, default=252)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    params = DEFAULT_PARAMS.copy()
    steps = int(round((args.years if args.years is not None else 5.0) * args.days_per_year))
    output = args.output or str(SCRIPT_DIR / "SABR_2assets_returns.csv")

    if args.params:
        params, fitted_steps, config = load_fitted_config(args.params)
        steps = int(round(args.years * args.days_per_year)) if args.years is not None else fitted_steps
        print(f"已加载拟合参数: {args.params}")
        print(f"拟合数据区间: {config.get('date_range', ['N/A', 'N/A'])}")
        print(f"拟合 loss: {config.get('loss', 'N/A')}")

    generate_sabr_2assets(
        params=params,
        days_per_year=args.days_per_year,
        steps=steps,
        seed=args.seed,
        output=output,
        show_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
