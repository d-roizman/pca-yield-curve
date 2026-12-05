# Step 2: PCA Computation, Loadings, and Plots

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_pca(x_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    X = x_df.to_numpy(dtype=float)
    maturities = x_df.columns.astype(float).to_numpy()
    n, d = X.shape

    cov = (X.T @ X) / (n - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)

    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Canonical sign alignment: Level (+), Slope (long > short), Curvature (belly +)
    if eigvecs[:, 0].sum() < 0:
        eigvecs[:, 0] *= -1
    if eigvecs[-1, 1] - eigvecs[0, 1] < 0:
        eigvecs[:, 1] *= -1
    if eigvecs[3:6, 2].mean() < 0:
        eigvecs[:, 2] *= -1

    scores = X @ eigvecs
    evr = eigvals / eigvals.sum()
    cum_evr = np.cumsum(evr)

    pc_names = [f"PC{i}" for i in range(1, d + 1)]
    eig_df = pd.DataFrame(
        {"eigenvalue": eigvals, "explained_var_ratio": evr, "cumulative_var_ratio": cum_evr},
        index=pc_names,
    )
    loadings_df = pd.DataFrame(eigvecs, index=maturities, columns=pc_names)
    loadings_df.index.name = "maturity_yr"
    scores_df = pd.DataFrame(scores, index=x_df.index, columns=pc_names)

    corr_z = np.corrcoef(scores, rowvar=False)
    checks = {
        "ortho_err": float(np.linalg.norm(eigvecs.T @ eigvecs - np.eye(d), ord="fro")),
        "max_offdiag_score_corr": float(np.max(np.abs(corr_z - np.eye(d)))),
        "var_match_err": float(np.max(np.abs(np.var(scores, axis=0, ddof=1) - eigvals))),
    }
    return eig_df, loadings_df, scores_df, checks


def plot_scree(eig_df: pd.DataFrame) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(1, len(eig_df) + 1)

    ax1.bar(x, 100 * eig_df["explained_var_ratio"], alpha=0.75, label="Individual (%)")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.set_xticks(x)

    ax2 = ax1.twinx()
    ax2.plot(x, 100 * eig_df["cumulative_var_ratio"], color="black", marker="o", label="Cumulative (%)")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.set_ylim(0, 105)

    ax1.set_title("PCA Scree Plot (US Sovereign Yield Changes)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scree_plot.png", dpi=150)
    plt.close(fig)


def plot_loadings(loadings_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tau = loadings_df.index.to_numpy()
    labels = ["PC1 (Level)", "PC2 (Slope)", "PC3 (Curvature)"]
    for col, lbl in zip(["PC1", "PC2", "PC3"], labels):
        ax.plot(tau, loadings_df[col], marker="o", label=lbl)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Maturity (Years)")
    ax.set_ylabel("Factor Loading")
    ax.set_title("First Three Principal Component Loadings")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_loadings.png", dpi=150)
    plt.close(fig)


def plot_scores(scores_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    titles = ["PC1 Score (Level)", "PC2 Score (Slope)", "PC3 Score (Curvature)"]
    for ax, col, title in zip(axes, ["PC1", "PC2", "PC3"], titles):
        ax.plot(scores_df.index, scores_df[col], linewidth=0.7)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
        ax.set_ylabel("bps")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_scores.png", dpi=150)
    plt.close(fig)


def main() -> None:
    x_df = pd.read_csv(DATA_DIR / "X_centered_bps.csv", index_col=0, parse_dates=True)
    eig_df, loadings_df, scores_df, checks = run_pca(x_df)

    eig_df.to_csv(DATA_DIR / "pca_eigenvalues.csv")
    loadings_df.to_csv(DATA_DIR / "pca_loadings.csv")
    scores_df.to_csv(DATA_DIR / "pca_scores.csv")

    plot_scree(eig_df)
    plot_loadings(loadings_df)
    plot_scores(scores_df)

    print("Numerical checks:")
    for k, v in checks.items():
        print(f"  {k}: {v:.2e}")

    print("\nExplained variance:")
    print(eig_df.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\nLoadings (PC1-PC3):")
    print(loadings_df[["PC1", "PC2", "PC3"]].to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()