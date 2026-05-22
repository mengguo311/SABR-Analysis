# Decoupled Calibration Summary Report

| Parameter Group | Recommended Window | Method | Conclusion |
| :--- | :---: | :--- | :--- |
| long_cycle (mu1, yield_floor, yield_cev) | **2.3Y** | Bai-Perron (PELT) + CUSUM + Rolling Scan | Last significant structural break in SP500 drift detected around 2023-05-30. For mu1: recommend full-history mean (7.93% annualized). For yield_floor/yield_cev: use full 60-year sample to capture extreme rate cycles. |
| cross_asset (rho_12, rho1, kappa1/2, nu1/2) | **0.5Y** | DCC-GARCH + 2-State Markov Regime Switching | Current market is in Regime 1 (mean correlation: +0.332). This regime has been continuous since 2025-03-25 (0.5 years). Recommend using data from 2025-03-25 onward for cross-asset parameters. |
| short_term (alpha1_0, alpha2_0) | **10.0Y** | ACF Decay + AR(1) Half-Life + AIC/BIC Window Optimization | SP500 volatility half-life: 76 days (0.3Y). DGS10 volatility half-life: 80 days (0.3Y). ACF becomes insignificant at 221 days (SP500) / 487 days (DGS10). BIC-optimal window: 10.0Y (SP500), 0.5Y (DGS10). Recommend 10.0Y for alpha1_0/alpha2_0 calibration. |

---

## Detailed Recommendations

### long_cycle (mu1, yield_floor, yield_cev)
- Window: **2023-05-30** to present (2.3 years)
- Last significant structural break in SP500 drift detected around 2023-05-30. For mu1: recommend full-history mean (7.93% annualized). For yield_floor/yield_cev: use full 60-year sample to capture extreme rate cycles.

### cross_asset (rho_12, rho1, kappa1/2, nu1/2)
- Window: **2025-03-25** to present (0.5 years)
- Current market is in Regime 1 (mean correlation: +0.332). This regime has been continuous since 2025-03-25 (0.5 years). Recommend using data from 2025-03-25 onward for cross-asset parameters.

### short_term (alpha1_0, alpha2_0)
- Window: **?** to present (10.0 years)
- SP500 volatility half-life: 76 days (0.3Y). DGS10 volatility half-life: 80 days (0.3Y). ACF becomes insignificant at 221 days (SP500) / 487 days (DGS10). BIC-optimal window: 10.0Y (SP500), 0.5Y (DGS10). Recommend 10.0Y for alpha1_0/alpha2_0 calibration.
