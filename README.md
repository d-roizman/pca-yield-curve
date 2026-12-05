# Principal Component Analysis of the US Sovereign Yield Curve

Empirical spectral decomposition of US Treasury yield curve dynamics (`2010–2025`), rolling stability diagnostics, and out-of-sample multi-factor PCA hedging backtest.

---

## 1. Mathematical Framework

### 1.1 Term Structure Data and Stationarity Transformation

Let $\mathcal{T} = \{\tau_1, \dots, \tau_d\} \subset (0, +\infty)$ be a fixed grid of $d = 10$ constant maturities (in years),
$$\mathcal{T} = \{0.25,\, 0.5,\, 1,\, 2,\, 3,\, 5,\, 7,\, 10,\, 20,\, 30\},$$
and let $\{t_0, t_1, \dots, t_n\}$ denote discrete daily trading dates. Denote by $y_{t_i}(\tau_j)$ the zero-coupon sovereign yield of maturity $\tau_j$ at date $t_i$ (in percentage points). Under continuous compounding, the corresponding zero-coupon bond price with face value $F > 0$ is
$$P_{t_i}(\tau_j) = F \exp\!\bigl(-\tau_j \cdot 10^{-2} y_{t_i}(\tau_j)\bigr).$$

Because yield levels exhibit near-unit-root non-stationarity, analysis is performed on the $n \times d$ matrix of daily yield variations $\Delta Y$ expressed in basis points ($1\% = 100\text{ bps}$):
$$(\Delta Y)_{i,j} = 100\bigl(y_{t_i}(\tau_j) - y_{t_{i-1}}(\tau_j)\bigr), \qquad i \in \{1, \dots, n\},\; j \in \{1, \dots, d\}.$$
Define the column-centered matrix $X \in \mathbb{R}^{n \times d}$ by
$$X_{i,j} = (\Delta Y)_{i,j} - \bar{\mu}_j, \qquad \bar{\mu}_j = \frac{1}{n}\sum_{i=1}^{n} (\Delta Y)_{i,j}.$$
Variables are not standardized by column variance: all tenors share the same physical unit (bps), and preserving heterogeneous tenor volatilities ensures the extracted factors reflect actual rate-risk contributions.

Stationarity of both levels and first differences is verified per tenor via the Augmented Dickey–Fuller (ADF) test. For a scalar series $(u_t)$, the ADF regression of lag order $p$ (selected by AIC) is
$$\Delta u_t = \alpha + \gamma u_{t-1} + \sum_{l=1}^{p} \delta_l \Delta u_{t-l} + \varepsilon_t,$$
testing the unit-root null hypothesis $H_0 : \gamma = 0$ against the stationarity alternative $H_1 : \gamma < 0$.

---

### 1.2 Spectral Decomposition and Optimal Low-Rank Approximation

The empirical covariance matrix of daily yield changes is
$$\hat{\Sigma} = \frac{1}{n - 1} X^\top X \in \mathbb{R}^{d \times d}.$$
Since $\hat{\Sigma}$ is real, symmetric, and positive semi-definite, the spectral theorem guarantees the existence of an orthogonal matrix $V = [v_1, \dots, v_d] \in O(d)$ and ordered eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0$ such that
$$\hat{\Sigma} = V \Lambda V^\top, \qquad \Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_d).$$
Each unit eigenvector $v_m \in \mathbb{R}^d$ defines the $m$-th curve deformation mode (factor loadings across $\mathcal{T}$), and $\lambda_m$ is the empirical variance along $v_m$.

Projecting $X$ onto the eigenbasis yields the matrix of principal component scores $Z = [z_1, \dots, z_d] \in \mathbb{R}^{n \times d}$:
$$Z = X V, \qquad \frac{1}{n - 1} Z^\top Z = \Lambda.$$
Hence the factor time series $z_1, \dots, z_d$ are empirically uncorrelated with sample variances $\lambda_1, \dots, \lambda_d$. The cumulative proportion of total variance explained by the first $k \le d$ components is
$$\rho_k = \frac{\sum_{m=1}^{k} \lambda_m}{\sum_{m=1}^{d} \lambda_m}.$$

**Theorem (Eckart–Young–Mirsky).** *Let $X \in \mathbb{R}^{n \times d}$ admit the singular value decomposition $X = \sum_{m=1}^{r} s_m u_m v_m^\top$ with $s_1 \ge \dots \ge s_r > 0$ and $r = \operatorname{rank}(X)$. For every $k \in \{1, \dots, r\}$, the truncated sum $\hat{X}_k = \sum_{m=1}^{k} s_m u_m v_m^\top$ solves*
$$\min_{\substack{M \in \mathbb{R}^{n \times d} \\ \operatorname{rank}(M) \le k}} \Vert{}X - M\Vert{}_F = \left(\sum_{m=k+1}^{r} s_m^2\right)^{1/2},$$
*where $\Vert{}A\Vert{}_F = \sqrt{\operatorname{tr}(A^\top A)}$ denotes the Frobenius norm.*

Since $\lambda_m = \frac{s_m^2}{n - 1}$ and $z_m = X v_m = s_m u_m$, the rank-$k$ PCA reconstruction $\hat{X}_k = Z_k V_k^\top$ (with $Z_k = [z_1, \dots, z_k]$ and $V_k = [v_1, \dots, v_k]$) is the optimal rank-$k$ linear approximation of yield curve dynamics in Frobenius norm, with exact global relative error
$$\frac{\Vert{}X - \hat{X}_k\Vert{}_F}{\Vert{}X\Vert{}_F} = \sqrt{1 - \rho_k}.$$
For each maturity $\tau_j$, reconstruction quality is quantified by the residual vector $e_j = (X - \hat{X}_k)_{:,j}$ via its RMSE and tenor-specific coefficient of determination $R_j^2(k) = 1 - \frac{\widehat{\operatorname{Var}}(e_j)}{\widehat{\operatorname{Var}}(X_{:,j})}$.

---

### 1.3 Economic Modes and Rolling Structural Stability

Inspecting the mappings $\tau_j \mapsto (v_m)_j$ recovers the three canonical Litterman–Scheinkman deformation modes (up to global sign):
- **$v_1$ (Level):** uniform sign across maturities, representing near-parallel shifts of the curve;
- **$v_2$ (Slope):** monotonic sign transition between short and long tenors, representing curve steepening/flattening;
- **$v_3$ (Curvature):** opposite sign at intermediate maturities relative to short and long wings, representing butterfly twists.

Because eigenvectors are defined up to $\pm 1$, canonical signs are fixed for interpretability, and temporal stability is evaluated on rolling windows of length $W = 252$ trading days (step $= 5$ days) via sign-invariant cosine similarity against the full-sample modes $v_m^{\mathrm{ref}}$:
$$c_m(t) = \bigl\vert{}\langle v_m^{(t)},\, v_m^{\mathrm{ref}} \rangle\bigr\vert{} \in [0, 1], \qquad m \in \{1, 2, 3\}.$$

---

### 1.4 Out-of-Sample Factor-Based Hedging

Consider a fixed-income portfolio holding $q \in \mathbb{R}^d$ units of zero-coupon bonds across $\mathcal{T}$, with time-$t$ value $\Pi_t(y) = \sum_{j=1}^{d} q_j P_t(\tau_j)$ and key-rate sensitivity vector $g_t = \nabla_y \Pi_t(y) \in \mathbb{R}^d$:
$$(g_t)_j = q_j \frac{\partial P_t(\tau_j)}{\partial y_j} = -q_j \tau_j P_t(\tau_j).$$
Given $k$ hedging bonds at tenor indices $\mathcal{H} = \{j_1, \dots, j_k\} \subset \{1, \dots, d\}$ with key-rate sensitivity matrix $G_t \in \mathbb{R}^{d \times k}$ (whose $l$-th column has single non-zero entry $\partial_{y_{j_l}} P_t(\tau_{j_l})$ at row $j_l$), a hedge portfolio with weights $w_t \in \mathbb{R}^k$ generates first-order PnL
$$\Delta \Pi_t^{\mathrm{hedged}} \approx (g_t + G_t w_t)^\top \Delta y_{t+1}.$$

- **Classical Duration (DV01) Hedge ($k = 1$):** Assumes parallel curve shifts $\Delta y \propto \mathbf{1}_d$, solving
  $$\mathbf{1}_d^\top (g_t + G_t w_t) = 0 \iff w_t = -\frac{\mathbf{1}_d^\top g_t}{\mathbf{1}_d^\top G_t}.$$
- **Dynamic $k$-Factor PCA Hedge ($k \in \{1, 2, 3\}$):** At date $t$, the eigenvector matrix $V_{k,t} \in \mathbb{R}^{d \times k}$ is estimated strictly on the trailing window $[t - W, t - 1]$ (eliminating look-ahead bias). Decomposing $\Delta y_{t+1} - \bar{\mu}_t = V_{k,t} \tilde{z}_{t+1} + \varepsilon_{t+1}$, first-order exposure to the first $k$ orthogonal modes vanishes if and only if
  $$V_{k,t}^\top (g_t + G_t w_t) = 0 \iff w_t = -(V_{k,t}^\top G_t)^{-1} V_{k,t}^\top g_t,$$
  provided $A_t := V_{k,t}^\top G_t \in \mathbb{R}^{k \times k}$ is invertible.

**Remark on Conditioning.** The hedged residual error depends on $(g_t + G_t w_t)^\top \varepsilon_{t+1}$ and second-order convexity terms. If hedge tenors are poorly spaced relative to rotating modes $v_m^{(t)}$, the smallest singular value $\sigma_{\min}(A_t)$ approaches zero, inflating $\Vert{}w_t\Vert{}_2 = \Vert{}A_t^{-1} V_{k,t}^\top g_t\Vert{}_2$ and amplifying unmodeled front-end or idiosyncratic residuals $\varepsilon_{t+1}$. Choosing liquid tenors spanning the short, belly, and long segments (`1Y/2Y`, `5Y`, `30Y`) preserves well-conditioned $A_t$ across rate regimes.

---

## 2. Repository Structure

```text
pca-yield-curve/
├── data/                # FRED yields, PCA outputs, residuals, hedging PnL
├── figures/             # Generated diagnostic and backtest plots
├── src/
│   ├── step1_data.py        # FRED acquisition, differencing (bps), ADF tests
│   ├── step2_pca.py         # Covariance eigendecomposition, loadings, scores
│   ├── step3_validation.py  # Rank-k reconstruction metrics & 252d rolling stability
│   └── step4_hedging.py     # Out-of-sample rolling PCA factor hedging backtest
├── requirements.txt
└── README.md
```

---

## 3. Setup and Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/step1_data.py
python src/step2_pca.py
python src/step3_validation.py
python src/step4_hedging.py
```

---

## 4. Empirical Results (`2010-01-04` to `2025-12-31`, $n = 4000$, $d = 10$)

### 4.1 Stationarity, Reconstruction, and Rolling Stability

- **ADF Stationarity:** Unit root not rejected on yield levels ($p \in [0.5049, 0.8499]$); rejected on daily changes across all tenors ($p < 10^{-4}$). Daily yield volatility spans $2.55\text{ bps}$ (`3M`) to $5.55\text{ bps}$ (`7Y`).
- **Optimal Low-Rank Fit:** Global relative Frobenius errors $\|X - \hat{X}_k\|_F / \|X\|_F$ are `0.4463` ($k=1$, $\rho_1 = 80.08\%$), `0.2877` ($k=2$, $\rho_2 = 91.72\%$), and `0.2071` ($k=3$, $\rho_3 = 95.71\%$). For $k=3$, per-tenor $R_j^2 \in [0.9436, 0.9857]$ across `2Y–30Y` and $[0.7508, 0.8477]$ across `3M–1Y` (reflecting policy-rate anchoring at the front end).
- **Rolling 252-Day Stability:** Mean cumulative 3-factor explained variance is `95.97%` (5th percentile `92.34%`). Mean cosine similarity against full-sample modes is `0.9755` (`PC1`), `0.8815` (`PC2`), and `0.7754` (`PC3`), confirming high structural stability of the Level mode and regime-dependent rotation of higher-order modes.

### 4.2 Out-of-Sample Hedging Backtest (`2011-01-05` to `2025-12-31`, 3,748 days)

Target portfolio: long 1 unit each of `3Y`, `7Y`, and `20Y` zero-coupon bonds ($F = 100$), rebalanced daily using exact mark-to-market price changes $\Delta P_t(\tau_j)$ and strictly past 252-day PCA estimates.

| Strategy | Hedge Tenors | Mean PnL ($) | Std PnL ($) | RMSE ($) | Variance Reduction (%) | P99 \|PnL\| ($) | Max \|PnL\| ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unhedged` | — | -0.0049 | 0.9883 | 0.9882 | 0.00 | 2.9198 | 7.3404 |
| `dv01_5y` | `5Y` | 0.0060 | 0.3929 | 0.3929 | 84.19 | 1.1995 | 2.9914 |
| `pca_k1` | `5Y` | 0.0086 | 0.3894 | 0.3894 | 84.48 | 1.2768 | 2.9435 |
| `pca_k2` | `2Y, 30Y` | 0.0030 | 0.2366 | 0.2366 | 94.27 | 0.6910 | 2.1783 |
| `pca_k3` | `1Y, 5Y, 30Y` | -0.0037 | 0.1434 | 0.1434 | 97.89 | 0.4264 | 1.5227 |

---

## 5. Key Figures

![Loadings](figures/pca_loadings.png)
![Rolling Stability](figures/rolling_loading_stability.png)
![Hedging Performance](figures/hedging_performance.png)