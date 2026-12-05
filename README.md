# Principal Component Analysis of the US Sovereign Yield Curve

Empirical spectral decomposition of US Treasury yield curve dynamics (`2010–2025`), rolling stability diagnostics, and out-of-sample multi-factor PCA hedging backtest.

## Repository Structure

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

## Setup and Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/step1_data.py
python src/step2_pca.py
python src/step3_validation.py
python src/step4_hedging.py
```

## Empirical Summary (`2010-01-04` to `2025-12-31`, $n = 4000$, $d = 10$)

- **Stationarity (ADF):** Unit root not rejected on yield levels ($p \in [0.50, 0.85]$); rejected on daily changes across all tenors ($p < 10^{-4}$).
- **Dimensionality Reduction:** Rank-3 PCA achieves a global relative Frobenius reconstruction error of `0.2071` ($95.71\%$ of total variance explained), with per-tenor $R^2 \in [0.94, 0.99]$ across `2Y–30Y`.
- **Rolling 252-Day Stability:** Mean cumulative 3-factor explained variance of `95.97%`; mean eigenvector cosine similarity vs. full-sample modes of `0.9755` (PC1), `0.8815` (PC2), and `0.7754` (PC3).

### Out-of-Sample Hedging Backtest (`2011-01-05` to `2025-12-31`, 3,748 days)

Target portfolio: long 1 unit each of `3Y`, `7Y`, and `20Y` zero-coupon bonds (face $= 100$), dynamically rebalanced using a strictly past 252-day rolling PCA window.

| Strategy | Hedge Tenors | Mean PnL ($) | Std PnL ($) | Variance Reduction (%) | P99 \|PnL\| ($) | Max \|PnL\| ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `unhedged` | — | -0.0049 | 0.9883 | 0.00 | 2.9198 | 7.3404 |
| `dv01_5y` | `5Y` | 0.0060 | 0.3929 | 84.19 | 1.1995 | 2.9914 |
| `pca_k1` | `5Y` | 0.0086 | 0.3894 | 84.48 | 1.2768 | 2.9435 |
| `pca_k2` | `2Y, 30Y` | 0.0030 | 0.2366 | 94.27 | 0.6910 | 2.1783 |
| `pca_k3` | `1Y, 5Y, 30Y` | -0.0037 | 0.1434 | 97.89 | 0.4264 | 1.5227 |

## Key Figures

![Loadings](figures/pca_loadings.png)
![Rolling Stability](figures/rolling_loading_stability.png)
![Hedging Performance](figures/hedging_performance.png)