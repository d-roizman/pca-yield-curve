# Step 3: Reconstruction Error and Rolling Stability Analysis

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 252  # 1 trading year
STEP = 5      # weekly rolling step


def evaluate_reconstruction(
    x_df: pd.DataFrame,
    loadings_df: pd.DataFrame,
    scores_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, float]]:
    X = x_df.to_numpy(dtype=float)
    V = loadings_df.to_numpy(dtype=float)
    Z = scores_df.to_numpy(dtype=float)
    maturities = x_df.columns.astype(float).to_numpy()

    var_x = np.var(X, axis=0, ddof=1)
    frob_x = np.linalg.norm(X, ord="fro")

    metrics = {}
    frob_rel_err = {}
    residuals_k3 = None

    for k in (1, 2, 3):
        X_hat = Z[:, :k] @ V[:, :k].T
        E = X - X_hat
        rmse = np.sqrt(np.mean(E**2, axis=0))
        r2 = 1.0 - np.var(E, axis=0, ddof=1) / var_x
        metrics[f"rmse_k{k}_bps"] = rmse
        metrics[f"r2_k{k}"] = r2
        frob_rel_err[k] = float(np.linalg.norm(E, ord="fro") / frob_x)
        if k == 3:
            residuals_k3 = pd.DataFrame(E, index=x_df.index, columns=x_df.columns)

    metrics_df = pd.DataFrame(metrics, index=maturities)
    metrics_df.index.name = "maturity_yr"
    return metrics_df, residuals_k3, frob_rel_err


def run_rolling_pca(
    x_df: pd.DataFrame,
    ref_loadings: np.ndarray,
    window: int = WINDOW,
    step: int = STEP,
) -> pd.DataFrame:
    X = x_df.to_numpy(dtype=float)
    dates = x_df.index
    n = len(X)
    V_ref = ref_loadings[:, :3]

    rows = []
    for end in range(window, n + 1, step):
        Xw = X[end - window : end]
        Xw = Xw - Xw.mean(axis=0, keepdims=True)
        cov = (Xw.T @ Xw) / (window - 1)

        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        evr = eigvals / eigvals.sum()
        cos_sim = np.abs(np.sum(eigvecs[:, :3] * V_ref, axis=0))

        rows.append({
            "date": dates[end - 1],
            "evr_PC1": evr[0],
            "evr_PC2": evr[1],
            "evr_PC3": evr[2],
            "cum_evr_3": evr[:3].sum(),
            "cos_PC1": cos_sim[0],
            "cos_PC2": cos_sim[1],
            "cos_PC3": cos_sim[2],
        })

    return pd.DataFrame(rows).set_index("date")


def plot_reconstruction_rmse(metrics_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tau = metrics_df.index.to_numpy()
    for k in (1, 2, 3):
        ax.plot(tau, metrics_df[f"rmse_k{k}_bps"], marker="o", label=f"k = {k}")

    ax.set_xlabel("Maturity (Years)")
    ax.set_ylabel("Reconstruction RMSE (bps)")
    ax.set_title("Per-Maturity Reconstruction RMSE")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reconstruction_rmse.png", dpi=150)
    plt.close(fig)


def plot_rolling_variance(rolling_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rolling_df.index, 100 * rolling_df["evr_PC1"], label="PC1 (%)")
    ax.plot(rolling_df.index, 100 * rolling_df["evr_PC2"], label="PC2 (%)")
    ax.plot(rolling_df.index, 100 * rolling_df["evr_PC3"], label="PC3 (%)")
    ax.plot(
        rolling_df.index,
        100 * rolling_df["cum_evr_3"],
        color="black",
        linestyle="--",
        label="Cumulative PC1-PC3 (%)",
    )
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title(f"Rolling {WINDOW}-Day Explained Variance Ratio")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rolling_explained_variance.png", dpi=150)
    plt.close(fig)


def plot_rolling_stability(rolling_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m in (1, 2, 3):
        ax.plot(rolling_df.index, rolling_df[f"cos_PC{m}"], label=f"|cos(v_{m}(t), v_{m}_ref)|")

    ax.set_ylabel("Cosine Similarity")
    ax.set_title(f"Rolling {WINDOW}-Day Eigenvector Stability vs. Full-Sample Modes")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rolling_loading_stability.png", dpi=150)
    plt.close(fig)


def main() -> None:
    x_df = pd.read_csv(DATA_DIR / "X_centered_bps.csv", index_col=0, parse_dates=True)
    loadings_df = pd.read_csv(DATA_DIR / "pca_loadings.csv", index_col=0)
    scores_df = pd.read_csv(DATA_DIR / "pca_scores.csv", index_col=0, parse_dates=True)

    metrics_df, residuals_k3, frob_rel_err = evaluate_reconstruction(x_df, loadings_df, scores_df)
    rolling_df = run_rolling_pca(x_df, loadings_df.to_numpy(dtype=float))

    metrics_df.to_csv(DATA_DIR / "reconstruction_metrics.csv")
    residuals_k3.to_csv(DATA_DIR / "residuals_k3_bps.csv")
    rolling_df.to_csv(DATA_DIR / "rolling_stability.csv")

    plot_reconstruction_rmse(metrics_df)
    plot_rolling_variance(rolling_df)
    plot_rolling_stability(rolling_df)

    print("Global relative Frobenius error ||X - X_hat_k||_F / ||X||_F:")
    for k, err in frob_rel_err.items():
        print(f"  k={k}: {err:.4f}")

    print("\nPer-maturity reconstruction metrics:")
    print(metrics_df.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\nRolling stability summary (mean / min / 5th pct):")
    cols = ["cum_evr_3", "cos_PC1", "cos_PC2", "cos_PC3"]
    summary = pd.DataFrame({
        "mean": rolling_df[cols].mean(),
        "min": rolling_df[cols].min(),
        "p05": rolling_df[cols].quantile(0.05),
    })
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()