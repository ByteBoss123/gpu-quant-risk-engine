"""Analyze the strategy sweep and portfolio optimizer outputs.
  python quant_analyze.py <bt_a.csv> <bt_b.csv> <w_a.bin> <w_b.bin> [cvxpy_sample]
a/b are two engines (e.g. CPU and GPU) that must agree. Writes results/quant_results.json."""
import sys, json, time, pathlib, numpy as np, pandas as pd, cvxpy as cp
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
bt_a, bt_b, w_a, w_b = sys.argv[1:5]; nsamp = int(sys.argv[5]) if len(sys.argv) > 5 else 200
res = {}

# ---------- strategy sweep ----------
a, b = pd.read_csv(bt_a), pd.read_csv(bt_b)
res["backtest_engine_agreement"] = {c: float((a[c] - b[c]).abs().max()) for c in ["is_sharpe", "oos_sharpe", "oos_maxdd"]}
d = a
best = d.loc[d.is_sharpe.idxmax()]
rho = spearmanr(d.is_sharpe, d.oos_sharpe).correlation
top = d.is_sharpe >= d.is_sharpe.quantile(0.9)
res["backtest"] = dict(
    combos=len(d), info=json.load(open(ROOT / "inputs/bt/info.json")),
    is_best=dict(params={k: int(best[k]) for k in ["L", "skip", "H", "k", "dir"]}, is_sharpe=float(best.is_sharpe),
                 oos_sharpe=float(best.oos_sharpe), oos_ann_ret=float(best.oos_ann_ret), oos_maxdd=float(best.oos_maxdd)),
    oos_sharpe_rank_of_is_best_pct=float((d.oos_sharpe < best.oos_sharpe).mean() * 100),
    spearman_is_vs_oos=float(rho),
    share_positive_oos=float((d.oos_sharpe > 0).mean()),
    median_oos_sharpe=float(d.oos_sharpe.median()),
    median_oos_sharpe_top_decile_is=float(d[top].oos_sharpe.median()),
    median_oos_sharpe_other=float(d[~top].oos_sharpe.median()),
    by_family={("momentum" if k == 1 else "reversal"): dict(median_is=float(g.is_sharpe.median()), median_oos=float(g.oos_sharpe.median()))
               for k, g in d.groupby("dir")})

# ---------- portfolio optimizer ----------
P = ROOT / "inputs/po"
NP, n, _ = map(int, (P / "meta.txt").read_text().split())
S = np.fromfile(P / "cov.bin").reshape(NP, n, n); mu = np.fromfile(P / "mu.bin").reshape(NP, n)
lam = np.fromfile(P / "lam.bin"); prob = pd.read_csv(P / "problems.csv")
Wa = np.fromfile(w_a).reshape(NP, n); Wb = np.fromfile(w_b).reshape(NP, n)
res["portfolio_engine_agreement_max_abs_weight_diff"] = float(np.abs(Wa - Wb).max())
feas = dict(max_sum_err=float(np.abs(Wa.sum(1) - 1).max()), min_w=float(Wa.min()), max_w=float(Wa.max()))
rng = np.random.default_rng(0); idx = rng.choice(NP, min(nsamp, NP), replace=False)
gaps, wd, t0 = [], [], time.perf_counter()
for p in idx:
    w = cp.Variable(n)
    pr = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S[p])) - lam[p] * mu[p] @ w), [cp.sum(w) == 1, w >= 0, w <= 0.2])
    pr.solve(solver=cp.CLARABEL)
    ref = pr.value; mine = Wa[p] @ S[p] @ Wa[p] - lam[p] * mu[p] @ Wa[p]
    gaps.append(mine - ref); wd.append(np.abs(w.value - Wa[p]).max())
cvx_ms = (time.perf_counter() - t0) / len(idx) * 1e3
res["portfolio_validation_vs_cvxpy_clarabel"] = dict(sampled=len(idx), max_abs_objective_gap=float(np.max(np.abs(gaps))),
    median_abs_objective_gap=float(np.median(np.abs(gaps))), median_portfolio_variance=float(np.median(np.einsum('pi,pij,pj->p', Wa[idx], S[idx], Wa[idx]))), max_abs_weight_diff=float(np.max(wd)), cvxpy_ms_per_problem=cvx_ms, feasibility=feas)

# out-of-sample backtest: weights set from trailing data at each month start, held to the next rebalance
px = pd.read_csv(ROOT / "data/multi_asset_prices.csv", index_col=0, parse_dates=True)
R = np.expm1(np.log(px).diff().dropna().values); dates = np.log(px).diff().dropna().index
days = sorted(prob.day_idx.unique()); split = int(np.searchsorted(dates, pd.Timestamp("2023-01-01")))
def run(get_w):
    rets, d_idx, turn, prev = [], [], [], np.zeros(n)
    for j, dstart in enumerate(days):
        w = get_w(dstart); turn.append(np.abs(w - prev).sum()); prev = w
        dend = days[j + 1] if j + 1 < len(days) else len(R)
        rets.extend(R[dstart:dend] @ w); d_idx.extend(range(dstart, dend))
    r = pd.Series(rets, index=d_idx)
    def st(x): return dict(ann_ret=float(x.mean() * 252), ann_vol=float(x.std() * np.sqrt(252)),
                           sharpe=float(x.mean() / x.std() * np.sqrt(252)),
                           maxdd=float((1 - (1 + x).cumprod() / (1 + x).cumprod().cummax()).max()))
    return dict(full=st(r), oos_2023_on=st(r[r.index >= split]), avg_turnover=float(np.mean(turn[1:])))
lookup = {(int(r.day_idx), float(r.lam)): i for i, r in prob.iterrows()}
mid = sorted(prob.lam.unique())[16]
res["portfolio_backtest"] = dict(
    rebalances=len(days), period=f"{dates[days[0]].date()} to {dates[-1].date()}",
    equal_weight=run(lambda dday: np.full(n, 1 / n)),
    min_variance=run(lambda dday: Wa[lookup[(dday, 0.0)]]),
    mean_variance_mid_lambda=dict(lam=float(mid), **run(lambda dday: Wa[lookup[(dday, mid)]])))
out = ROOT / "results/quant_results.json"; json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
