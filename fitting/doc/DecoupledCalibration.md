# 解耦校准分析 (Decoupled Calibration) — 结果报告

本报告记录了针对 60 年历史数据（1966-2025）的三层解耦校准分析结果，目标是科学地确定 SABR 模型中不同参数组的最佳训练数据窗口。

---

## 统一校准推荐表

| 参数组 | 目标参数 | 推荐数据窗口 | 确定方法 | 关键发现 |
| :--- | :--- | :---: | :--- | :--- |
| **长周期（物理底座）** | mu1, yield_floor, yield_cev | **全历史 60Y** | Bai-Perron + CUSUM + 滚动扫描 | mu1 全历史年化 +7.93%；PELT 检测到频繁断裂但底层物理规律未变 |
| **中周期（跨资产）** | rho_12, rho1, kappa, nu | **当前体制起点至今** | DCC-GARCH + 2-state Markov | 体制 0（均值 -0.30）vs 体制 1（均值 +0.33）；当前处于正相关体制 |
| **短周期（即期状态）** | alpha1_0, alpha2_0 | **1-3Y（ACF衰减）/ 10Y（BIC）** | ACF/PACF + AR(1) 半衰期 + AIC/BIC | 波动率半衰期约 76-80 天；ACF 在 221 天（SP500）后衰减至不显著 |

---

## 分析 1: 结构断裂检测（长周期参数）

**脚本**: [01_structural_breaks.py](file:///home/u00134/src/eval/decoupled_calibration/01_structural_breaks.py)

![Structural Break Detection](/home/u00134/.gemini/antigravity-ide/brain/9ed6c426-5c6e-4033-8259-a4e3f836ee67/structural_breaks.png)

### 关键结果
- **SP500 滚动收益率**：PELT 检测到多个断裂点，最后一个重要断裂在 **2023-05-30**
- **SP500 滚动波动率**：断裂模式与收益率类似，最近断裂在 **2023-09-15**
- **DGS10 波动率**：最近断裂在 **2022-06-15**（对应美联储加息周期开始）
- **CUSUM 检验**：SP500 收益率残差累积和检验显示结构性不稳定
- **5Y 滚动 mu1 扫描**：从 -5% 到 +25% 剧烈波动，确认了使用全历史均值（+7.93%）而非短窗口均值的合理性

### 结论
> mu1 应使用 **全历史均值**（+7.93% 年化），因为短窗口均值对所处牛/熊市极度敏感。yield_floor 和 yield_cev 应使用 **全 60 年样本**，以涵盖 Volcker 高利率时代和零利率时代的极端周期。

---

## 分析 2: 相关性体制切换（中周期参数）

**脚本**: [02_correlation_regimes.py](file:///home/u00134/src/eval/decoupled_calibration/02_correlation_regimes.py)

![Correlation Regime Detection](/home/u00134/.gemini/antigravity-ide/brain/9ed6c426-5c6e-4033-8259-a4e3f836ee67/correlation_regimes.png)

### 关键结果
- **DCC-GARCH 时变相关性**：清晰展示了 1966-1999 负相关 → 2000-2025 正相关的长周期翻转
- **2-state Markov Regime Switching**：
  - **体制 0**（均值 corr = **-0.299**）：通胀驱动时代，股债价格同涨同跌
  - **体制 1**（均值 corr = **+0.332**）：避险驱动时代，flight-to-quality
- **当前状态**：处于 **体制 1**（正相关），最近连续进入该体制的时间点为 **2025-03-25**

### 结论
> 跨资产参数（rho_12, kappa, nu）对宏观体制极度敏感。当前处于正相关体制，但该体制仅持续约 0.5 年，数据量不足以单独用于校准。实际应用中，建议结合最近 **10-15 年**（同属正相关体制的大区间 2000-2025）进行校准，同时以 Markov 后验概率为权重对不同体制的数据进行加权。

---

## 分析 3: 波动率记忆衰减（短周期参数）

**脚本**: [03_volatility_memory.py](file:///home/u00134/src/eval/decoupled_calibration/03_volatility_memory.py)

![Volatility Memory Analysis](/home/u00134/.gemini/antigravity-ide/brain/9ed6c426-5c6e-4033-8259-a4e3f836ee67/volatility_memory.png)

### 关键结果

| 指标 | SP500 | DGS10 |
| :--- | :---: | :---: |
| AR(1) 系数 φ | 0.9910 | 0.9913 |
| **波动率半衰期** | **76 天 (0.3Y)** | **80 天 (0.3Y)** |
| ACF 临界滞后（95%显著性消失） | 221 天 (0.9Y) | 487 天 (1.9Y) |
| BIC 最优窗口 | 10Y | 0.5Y |

- **AR(1) 半衰期 ~76-80 天**：波动率的记忆性在约 3 个月后衰减至一半
- **ACF 临界滞后**：SP500 波动率的自相关在 ~1 年后变得统计不显著；DGS10 更长（~2 年）
- **BIC 窗口优化**：SP500 的样本外 RV 预测在 10Y 窗口下 BIC 最优（长窗口提供更稳定的方差估计）；DGS10 在 0.5Y 最优（波动率结构近期变化大）

### 结论
> alpha1_0 和 alpha2_0 决定模拟的起始波动率水平。从 ACF 角度看，**1-2 年**的数据已包含绝大部分相关信息。但从 BIC 样本外预测角度看，SP500 在更长窗口（10Y）下反而更优，说明波动率的长期均值回复特征对初始值估计有帮助。综合建议：alpha1_0 使用 **最近 1-3 年 Realized Volatility 快照**，同时 kappa（均值回复速度）用更长窗口确定回复目标。

---

## 文件清单

| 文件 | 说明 |
| :--- | :--- |
| [01_structural_breaks.py](file:///home/u00134/src/eval/decoupled_calibration/01_structural_breaks.py) | 结构断裂检测脚本 |
| [02_correlation_regimes.py](file:///home/u00134/src/eval/decoupled_calibration/02_correlation_regimes.py) | 相关性体制切换检测脚本 |
| [03_volatility_memory.py](file:///home/u00134/src/eval/decoupled_calibration/03_volatility_memory.py) | 波动率记忆衰减分析脚本 |
| [run_all.sh](file:///home/u00134/src/eval/decoupled_calibration/run_all.sh) | 一键运行主脚本 |
| [calibration_summary.md](file:///home/u00134/src/eval/decoupled_calibration/outputs/calibration_summary.md) | 自动生成的汇总报告 |
| [structural_breaks.json](file:///home/u00134/src/eval/decoupled_calibration/outputs/structural_breaks.json) | 断裂检测 JSON 输出 |
| [correlation_regimes.json](file:///home/u00134/src/eval/decoupled_calibration/outputs/correlation_regimes.json) | 体制切换 JSON 输出 |
| [volatility_memory.json](file:///home/u00134/src/eval/decoupled_calibration/outputs/volatility_memory.json) | 波动率记忆 JSON 输出 |
