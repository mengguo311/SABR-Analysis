# SABR 参数解耦校准 (Decoupled Calibration) 策划与配置说明

为了解决双资产 (S&P 500 与 US 10Y 国债收益率) 模拟中**长周期均值回复与趋势性漂移**、**时变股债相关性切换 (Regime Switching)** 以及**即期短期波动率敏感性**三者之间的矛盾，本校准器采用了**解耦校准 (Decoupled Calibration)** 方法，并在 11 维连续优化参数空间 (总计 14 维以上物理模型空间) 进行全局及局部优化。

> [!NOTE]
> **代码重构更新**：SABR 的核心模拟逻辑已完全收拢并统一至 [SABR.py](file:///home/u00134/src/fitting/SABR.py) 中。该文件作为整个模型物理的唯一真理源 (Single Source of Truth)，模型校准脚本 [fit_sabr_from_train.py](file:///home/u00134/src/fitting/fit_sabr_from_train.py) 与评估/敏感性分析脚本现均直接从该文件导入核心公式与物理类，完美避免了公式不一致的风险。

---

## 1. 核心数学模型结构

本改进版 SABR 模拟引擎集成了三项核心物理改进：

### 1.1 国债收益率均值回复与移位支持 (Hull-White + Shifted SABR)
为了解决长周期漂移发散问题并支持负利率/零利率边界，Asset 2 (国债收益率 $Y_2(t)$) 采用 **Hull-White 漂移项 + 移位 SABR 波动率** 模型：
$$dY_2(t) = \kappa_{y2} \left( \theta_{y2} - Y_2(t) \right) dt + \alpha_2(t) (Y_2(t) + b)^{\beta_2} dW_{S2}(t)$$
* **$\kappa_{y2}$**：均值回复速度 (通过 60 年全历史 OLS 估计)。
* **$\theta_{y2}$**：长期均衡利率水平 (通过 60 年全历史无条件均值确定)。
* **$b$ (shift_b)**：利率位移项，取 $2.0\%$ 时允许利率向下探至 $-2.0\%$。
* **$\beta_2$**：CEV 幂次 (默认 `1.0` 对应移位对数正规结构)。

### 1.2 时变股债相关性切换 (Dynamic Correlation Feedback)
为了打破常数相关性固化，相关系数 $\rho_{12}(t)$ 挂钩股票瞬时波动率 $\alpha_1(t)$ 的平滑 S 型条件反馈函数：
$$\rho_{12}(t) = \rho_{panic} + \frac{\rho_{normal} - \rho_{panic}}{1 + \exp\left( \gamma \cdot (\alpha_1(t) - \alpha_{threshold}) \right)}$$
* **$\rho_{normal}$**：低波动常规时期的正相关系数 (通常在 $+0.3$ 至 $+0.5$ 之间)。
* **$\rho_{panic}$**：高波动恐慌时期的避险负相关系数 (通常在 $-0.4$ 至 $-0.7$ 之间)。
* **$\alpha_{threshold}$**：恐慌临界波动率阈值 (通常在 $15\%$ 至 $25\%$ 之间)。
* **$\gamma$ (vol_sensitivity)**：相关性转换陡峭度 (默认为 `15.0`)。

---

## 2. 校准分段与参数对照表

| 参数分类 | 核心参数 | 对应物理含义 | 推荐拟合数据窗口 | 拟合目标特征 (Target Features) | 统计学检验与物理逻辑 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **长期底座**<br>*(趋势与水平)* | `mu1` | 股票 (Asset 1) 长期无条件漂移率 | **全历史 (60年)** | `mean1` (收益率均值) | 全样本平滑牛熊周期，准确锁定长期漂移底座。 |
| | `mu2` | 利率 (Asset 2) 长期漂移率 | **全历史 (60年)** | `mean2` | 利率属于均值回复资产，无条件长期漂移 `mu2` 默认锁定为 `0.0`。 |
| | `kappa_y2` | 利率均值回复速度 | **全历史 (60年)** | `y2_mean`, `y2_std` | 控制利率向中枢回复的拉力强度，防止长周期序列发散。采用 OLS 自动估计。 |
| | `theta_y2` | 长期均衡利率中枢 (%) | **全历史 (60年)** | `y2_mean` | 历史无条件均衡利率水平。采用 OLS 自动估计。 |
| **中期动态**<br>*(相关性与联动)* | `rho_normal` | 常规低波下的股债相关性 | **中周期 (15年)** | `corr12`, `rolling_corr60_mean` | 刻画常规宏观环境下股债的正相关性。 |
| | `rho_panic` | 极端高波恐慌下的股债相关性 | **中周期 (15年)** | `rolling_corr60_min`, `tail_corr` | 刻画恐慌抛售（Flight to Safety）时股债相关性转负。 |
| | `alpha_threshold`| 恐慌相关性切换的波动率阈值 | **中周期 (15年)** | `rolling_corr60_std` | 判定市场切换为 Risk-off 状态的波动率分界点。 |
| | `vol_sensitivity`| 相关性切换的敏感度 (固定) | **中周期 (15年)** | - | 控制转换平滑度，默认为 `15.0`。 |
| | `rho_12` | 兼容名义股债相关性 (同 normal) | **中周期 (15年)** | - | 供旧脚本读取，值等价于 `rho_normal`。 |
| | `rho1`, `rho2` | 股票与利率的瞬时杠杆系数 | **中周期 (15年)** | `leverage1`, `leverage2` | 股票市场跌市伴随高波动（负杠杆）的长效结构。 |
| | `nu1`, `nu2` | 股票与利率的 Vol-of-Vol | **中周期 (15年)** | `skew*`, `kurt*`, `q01*`, `q99*` | 波动率的二次方差，控制厚尾和极值分布。 |
| | `kappa1`, `kappa2`| 股票与利率波动率均值回复速度 | **中周期 (15年)** | `vol20_std*`, `abs_acf*` | 控制波动率聚集 (Volatility Clustering) 特征。 |
| | `shift_b` | 利率位移项 (%) | **中周期 (15年)** | `y2_min` | 允许利率跌至 $-b$ 负值区间，默认为 `2.0`。 |
| | `beta1`, `beta2` | 资产 CEV 幂次系数 | **中周期 (15年)** | `std*` | 控制波动率随水平变化的弹性，默认均锁定为对数正规 `1.0`。 |
| **短期状态**<br>*(起点水位)* | `alpha1_0` | 股票模拟起点瞬时波动率 | **短期记忆期 (2年)** | `std1`, `vol20_mean1` | 瞬时风险水平起点，防止被超长周期历史均值稀释。 |
| | `alpha2_0` | 利率模拟起点瞬时波动率 | **短期记忆期 (2年)** | `std2`, `vol20_mean2` | 利率最新货币政策环境下的起点波动率。 |

---

## 3. 命令行参数配置与运行

### 3.1 参数配置说明
* `--lookback-long` (默认 `60.0` 年)：长周期漂移与均值回复估计窗口。
* `--lookback-medium` (默认 `15.0` 年)：中阶参数与时变相关性校准窗口。
* `--lookback-short` (默认 `2.0` 年)：即期瞬时波动率起点校准窗口。
* `--y2-0` (默认 `4.0` %)：当前最新的利率起点（用于历史利率水平逆向复原及前向模拟起点）。
* `--shift-b` (默认 `2.0` %)：Shifted SABR 位移参数。
* `--vol-sensitivity` (默认 `15.0`)：相关性切换平滑参数。

---
## 4. 后台运行指令 (Nohup Execution)

为了确保所依赖的 `numpy`、`pandas`、`scipy` 等科学计算包能够正确加载，推荐在 `sabr` 的 Conda 环境下通过 `conda run` 运行校准器。请在终端中执行以下指令，将改进版校准器送入后台运行，并将输出重定向至日志文件：

```bash
nohup conda run --no-capture-output -n sabr python3 /home/u00134/src/fitting/fit_sabr_from_train.py \
    --input /home/u00134/data/train_sp500_us10y.csv \
    --output /home/u00134/src/SABR_fitted_5y_returns.csv \
    --params-output /home/u00134/src/SABR_fitted_params.json \
    --lookback-long 60.0 \
    --lookback-medium 15.0 \
    --lookback-short 2.0 \
    --y2-0 4.0 \
    --shift-b 2.0 \
    --vol-sensitivity 15.0 \
    --simulations 48 \
    --maxiter 80 \
    --popsize 15 \
    > /home/u00134/src/fitting/fit_sabr.log 2>&1 &
```

可以通过以下指令实时查看校准收敛情况：
```bash
tail -f /home/u00134/src/fitting/fit_sabr.log
```
