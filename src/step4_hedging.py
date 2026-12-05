# Step 4: Out-of-Sample PCA Factor Hedging Backtest

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 252  # rolling estimation window (no look-ahead bias)
FACE = 100.0

# Target portfolio: 1 unit each of 3Y, 7Y, 20Y zero-coupon bonds
PORTFOLIO_WEIGHTS = {3.0: 1.0, 7.0: 1.0, 20.0: 1.0}

# Hedging instruments per strategy
# ps : Using the 1Y bond in pca_k2 makes V_2ˆT G ill-conditioned during zero-rate regimes.


HEDGE_TENORS = {
    "dv01_5y": [5.0],
    "pca_k1": [5.0],
    "pca_k2": [2.0, 30.0],
    "pca_k3": [1.0, 5.0, 30.0],
}


def backtest_hedges(
    yields_df: pd.DataFrame,
    diff_bps_df: pd.DataFrame,
    window: int = WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    maturities = yields_df.columns.astype(float).to_numpy()
    idx_map = {tau: j for j, tau in enumerate(maturities)}
    d = len(maturities)

    Y = yields_df.to_numpy(dtype=float) / 100.0  # shape (n+1, d), decimal
    dY = diff_bps_df.to_numpy(dtype=float)       # shape (n, d), bps
    dates = diff_bps_df.index
    n = len(dY)

    # Zero-coupon bond prices and exact daily price changes
    P = FACE * np.exp(-Y * maturities[None, :])  # shape (n+1, d)
    dP = np.diff(P, axis=0)                      # shape (n, d)
    dP_dy = -maturities[None, :] * P[:-1, :]     # sensitivity at t-1, shape (n, d)

    # Target portfolio vector q in R^d
    q = np.zeros(d)
    for tau, units in PORTFOLIO_WEIGHTS.items():
        q[idx_map[tau]] = units

    hedge_idx = {name: [idx_map[t] for t in tenors] for name, tenors in HEDGE_TENORS.items()}

    pnl_records = {k: np.empty(n - window) for k in ["unhedged", "dv01_5y", "pca_k1", "pca_k2", "pca_k3"]}
    weights_k3 = np.empty((n - window, 3))

    for step_idx, i in enumerate(range(window, n)):
        # Strictly past window [i - window, i - 1]
        Xw = dY[i - window : i]
        Xw = Xw - Xw.mean(axis=0, keepdims=True)
        cov = (Xw.T @ Xw) / (window - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        V = eigvecs[:, np.argsort(eigvals)[::-1]]

        # Key-rate sensitivities at t-1
        g = q * dP_dy[i]  # shape (d,)
        target_pnl = float(q @ dP[i])
        pnl_records["unhedged"][step_idx] = target_pnl

        # Classical parallel duration (DV01) hedge using 5Y
        h_idx = hedge_idx["dv01_5y"]
        G = np.zeros((d, 1))
        G[h_idx[0], 0] = dP_dy[i, h_idx[0]]
        w_dv01 = -g.sum() / G[:, 0].sum()
        pnl_records["dv01_5y"][step_idx] = target_pnl + w_dv01 * dP[i, h_idx[0]]

        # PCA k-factor hedges (k = 1, 2, 3)
        for k, name in ((1, "pca_k1"), (2, "pca_k2"), (3, "pca_k3")):
            h_idx = hedge_idx[name]
            Vk = V[:, :k]
            G = np.zeros((d, k))
            for col, j in enumerate(h_idx):
                G[j, col] = dP_dy[i, j]
            w = -np.linalg.solve(Vk.T @ G, Vk.T @ g)
            pnl_records[name][step_idx] = target_pnl + float(w @ dP[i, h_idx])
            if k == 3:
                weights_k3[step_idx] = w

    oos_dates = dates[window:]
    pnl_df = pd.DataFrame(pnl_records, index=oos_dates)
    weights_k3_df = pd.DataFrame(
        weights_k3,
        index=oos_dates,
        columns=[f"w_{t:g}Y" for t in HEDGE_TENORS["pca_k3"]],
    )
    return pnl_df, weights_k3_df


def summarize_hedges(pnl_df: pd.DataFrame) -> pd.DataFrame:
    var_unhedged = pnl_df["unhedged"].var(ddof=1)
    rows = []
    for col in pnl_df.columns:
        s = pnl_df[col]
        rows.append({
            "strategy": col,
            "mean_pnl": s.mean(),
            "std_pnl": s.std(ddof=1),
            "rmse_pnl": float(np.sqrt(np.mean(s**2))),
            "var_reduction_%": 100.0 * (1.0 - s.var(ddof=1) / var_unhedged),
            "p99_abs_pnl": float(s.abs().quantile(0.99)),
            "max_abs_pnl": float(s.abs().max()),
        })
    return pd.DataFrame(rows).set_index("strategy")


def plot_pnl_series(pnl_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, alpha in [("unhedged", 0.35), ("dv01_5y", 0.65), ("pca_k2", 0.8), ("pca_k3", 0.9)]:
        ax.plot(pnl_df.index, pnl_df[col], linewidth=0.7, alpha=alpha, label=col)
    ax.axhline(0.0, color="black", linewidth=0.7, linestyle="--")
    ax.set_ylabel("Daily PnL ($)")
    ax.set_title("Out-of-Sample Daily Hedging PnL (Portfolio: 3Y + 7Y + 20Y ZCB)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hedging_daily_pnl.png", dpi=150)
    plt.close(fig)


def plot_variance_reduction(summary_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    strategies = summary_df.index.tolist()

    axes[0].bar(strategies, summary_df["std_pnl"], alpha=0.8)
    axes[0].set_ylabel("Daily PnL Std ($)")
    axes[0].set_title("Daily PnL Volatility")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)

    hedged = summary_df.drop(index="unhedged")
    axes[1].bar(hedged.index, hedged["var_reduction_%"], color="tab:green", alpha=0.8)
    axes[1].set_ylabel("Variance Reduction (%)")
    axes[1].set_title("Variance Reduction vs. Unhedged")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "hedging_performance.png", dpi=150)
    plt.close(fig)


def plot_k3_weights(weights_k3_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for col in weights_k3_df.columns:
        ax.plot(weights_k3_df.index, weights_k3_df[col], linewidth=0.9, label=col)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
    ax.set_ylabel("Hedge Units (Face = 100)")
    tenors_lbl = ", ".join(f"{t:g}Y" for t in HEDGE_TENORS["pca_k3"])
    ax.set_title(f"Rolling 3-Factor PCA Hedge Weights ({tenors_lbl})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hedging_weights_k3.png", dpi=150)
    plt.close(fig)


def main() -> None:
    yields_df = pd.read_csv(DATA_DIR / "yields_levels.csv", index_col=0, parse_dates=True)
    diff_bps_df = pd.read_csv(DATA_DIR / "yields_diff_bps.csv", index_col=0, parse_dates=True)

    pnl_df, weights_k3_df = backtest_hedges(yields_df, diff_bps_df)
    summary_df = summarize_hedges(pnl_df)

    pnl_df.to_csv(DATA_DIR / "hedging_pnl.csv")
    weights_k3_df.to_csv(DATA_DIR / "hedging_weights_k3.csv")
    summary_df.to_csv(DATA_DIR / "hedging_summary.csv")

    plot_pnl_series(pnl_df)
    plot_variance_reduction(summary_df)
    plot_k3_weights(weights_k3_df)

    print(f"Out-of-sample days: {len(pnl_df)} ({pnl_df.index.min().date()} to {pnl_df.index.max().date()})\n")
    print(summary_df.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()