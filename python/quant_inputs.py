"""Build inputs for the strategy sweep (inputs/bt/) and the portfolio optimizer (inputs/po/) from the real
30-asset daily price history. Out-of-sample split for both: 2023-01-01."""
import json, pathlib, numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf

ROOT = pathlib.Path(__file__).resolve().parents[1]
px = pd.read_csv(ROOT / "data/multi_asset_prices.csv", index_col=0, parse_dates=True)
lr = np.log(px).diff().dropna()
dates, assets = lr.index, list(lr.columns)
D, A = lr.shape
split = int(np.searchsorted(dates, pd.Timestamp("2023-01-01")))

# ---- backtest inputs ----
B = ROOT / "inputs/bt"; B.mkdir(parents=True, exist_ok=True)
simple = np.expm1(lr.values).astype(np.float32)
prefix = np.vstack([np.zeros((1, A)), np.cumsum(lr.values, 0)]).astype(np.float32)
t0 = 250 + 21 + 1                     # longest lookback + skip, so every combo starts on the same day
simple.tofile(B / "returns.bin"); prefix.tofile(B / "prefix.bin")
NC = 12000
(B / "meta.txt").write_text(f"{D} {A} {t0} {split} {NC}\n")
json.dump(dict(assets=assets, first=str(dates[0].date()), last=str(dates[-1].date()), t0_date=str(dates[t0].date()),
               split_date=str(dates[split].date()), days=D, combos=NC, cost_bps=5), open(B / "info.json", "w"), indent=2)

# ---- portfolio inputs: month-start rebalances, trailing 252-day Ledoit-Wolf covariance and mean ----
P = ROOT / "inputs/po"; P.mkdir(parents=True, exist_ok=True)
month_start = [i for i in range(252, D) if dates[i].month != dates[i - 1].month]
lams = np.concatenate([[0.0], np.logspace(-3, 0, 31)])     # 0 = minimum variance, then rising return appetite
covs, mus, lam_l, lips, meta_rows = [], [], [], [], []
for i in month_start:
    win = lr.values[i - 252:i]                                 # data strictly before the rebalance day
    S = LedoitWolf().fit(win).covariance_ * 252                # annualized
    mu = win.mean(0) * 252
    lip = 2 * np.linalg.eigvalsh(S).max()
    for lam in lams:
        covs.append(S); mus.append(mu); lam_l.append(lam); lips.append(lip); meta_rows.append((i, lam))
NP = len(meta_rows)
np.array(covs, dtype=np.float64).tofile(P / "cov.bin"); np.array(mus, dtype=np.float64).tofile(P / "mu.bin")
np.array(lam_l, dtype=np.float64).tofile(P / "lam.bin"); np.array(lips, dtype=np.float64).tofile(P / "lip.bin")
(P / "meta.txt").write_text(f"{NP} {A} 3000\n")
pd.DataFrame(meta_rows, columns=["day_idx", "lam"]).assign(date=[str(dates[i].date()) for i, _ in meta_rows]).to_csv(P / "problems.csv", index=False)
print(f"backtest: D={D} A={A} t0={t0} ({dates[t0].date()}) split={split} ({dates[split].date()}); portfolio: {len(month_start)} rebalances x {len(lams)} lambdas = {NP} problems")
