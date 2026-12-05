from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

FRED_SERIES = {
    0.25: "DGS3MO",
    0.50: "DGS6MO",
    1.00: "DGS1",
    2.00: "DGS2",
    3.00: "DGS3",
    5.00: "DGS5",
    7.00: "DGS7",
    10.00: "DGS10",
    20.00: "DGS20",
    30.00: "DGS30",
}

START_DATE = "2010-01-01"
END_DATE = "2025-12-31"
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_fred_yields(series_map: dict[float, str], start: str, end: str) -> pd.DataFrame:
    frames = []
    for maturity, code in series_map.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
        df.columns = [maturity]
        df[maturity] = pd.to_numeric(df[maturity], errors="coerce")
        frames.append(df)

    yields = pd.concat(frames, axis=1).sort_index()
    yields = yields.loc[start:end].dropna(how="any")
    yields.index.name = "date"
    return yields


def build_centered_changes(yields: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    delta_y = 100.0 * yields.diff().dropna()
    mean_vec = delta_y.mean(axis=0)
    x_centered = delta_y - mean_vec
    return delta_y, x_centered, mean_vec


def stationarity_diagnostics(yields: pd.DataFrame, delta_y: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tau in yields.columns:
        adf_lvl = adfuller(yields[tau].values, autolag="AIC")
        adf_dif = adfuller(delta_y[tau].values, autolag="AIC")
        rows.append({
            "maturity_yr": tau,
            "mean_level_%": yields[tau].mean(),
            "std_diff_bps": delta_y[tau].std(ddof=1),
            "adf_pval_level": adf_lvl[1],
            "adf_pval_diff": adf_dif[1],
        })
    return pd.DataFrame(rows).set_index("maturity_yr")


def main() -> None:
    yields = fetch_fred_yields(FRED_SERIES, START_DATE, END_DATE)
    delta_y, x_centered, mean_vec = build_centered_changes(yields)

    yields.to_csv(DATA_DIR / "yields_levels.csv")
    delta_y.to_csv(DATA_DIR / "yields_diff_bps.csv")
    x_centered.to_csv(DATA_DIR / "X_centered_bps.csv")

    print(f"Y shape (n+1, d): {yields.shape}")
    print(f"X shape (n, d):   {x_centered.shape}")
    print(f"Date range:       {yields.index.min().date()} to {yields.index.max().date()}")
    print(f"Missing values:   {x_centered.isna().sum().sum()}")
    print(f"Max |mean(X_j)|:  {np.abs(x_centered.mean(axis=0)).max():.2e}\n")

    diag = stationarity_diagnostics(yields, delta_y)
    print(diag.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()