"""CPU (NumPy, multithreaded BLAS) baseline for the full-revaluation VaR, plus an exact replay check
of the GPU revaluation kernel on the scenarios it dumped.
  python cpu_var.py bench <scenarios>
  python cpu_var.py replay <prefix>_check.csv
"""
import sys, json, time, pathlib, numpy as np, pandas as pd
from scipy.special import ndtr

ROOT = pathlib.Path(__file__).resolve().parents[1]; V = ROOT / "inputs/var_inputs"
mu, cov = np.loadtxt(V / "mu.txt"), np.loadtxt(V / "cov.txt")
dol = np.loadtxt(V / "stock_dollars.txt"); S0, r, q = np.loadtxt(V / "params.txt")
book = pd.read_csv(V / "option_book.csv"); H = 1 / 365

def bs(S, K, T, sig, call):
    sT = sig * np.sqrt(T); d1 = (np.log(S / K) + (r - q + .5 * sig ** 2) * T) / sT; d2 = d1 - sT
    c = S * np.exp(-q * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    p = K * np.exp(-r * T) * ndtr(-d2) - S * np.exp(-q * T) * ndtr(-d1)
    return np.where(call, c, p)

K, T1, sig, call, qty = (book.K.values, book["T"].values - H, book.sigma.values,
                         book.is_call.values.astype(bool), book.qty.values.astype(float))
V0 = bs(S0, K, T1, sig, call)

def pnl_from_returns(X):                       # X: (scenarios, assets) correlated returns WITHOUT mu
    R = X + mu
    p = (np.expm1(R) * dol).sum(1)
    S1 = S0 * np.exp(R[:, :1])                  # (s,1) broadcast against the book
    return p + ((bs(S1, K, T1, sig, call) - V0) * qty).sum(1)

def bench(N, chunk=20000):
    t0 = time.perf_counter()
    L = np.linalg.cholesky(cov); rng = np.random.default_rng(777); out = np.empty(N)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        out[a:b] = pnl_from_returns(rng.standard_normal((b - a, len(mu))) @ L.T)
    s = np.sort(out); k99, k975 = int(.01 * N), int(.025 * N)
    sec = time.perf_counter() - t0
    res = dict(engine="numpy_cpu", scenarios=N, var99_usd=-s[k99], es975_usd=-s[:k975].mean(),
               seconds=sec, option_revals_per_s=N * len(book) / sec,
               sanity_stock_sleeve_only_parametric_var99_usd=float(2.3263 * np.sqrt(dol @ cov @ dol)))
    print(json.dumps(res)); return res

def replay(path):
    d = np.loadtxt(path, delimiter=","); X, gpu = d[:, :-1], d[:, -1]
    cpu = pnl_from_returns(X)
    gross = np.abs(dol).sum() + np.abs(qty * V0).sum()
    res = dict(scenarios=len(d), max_abs_diff_usd=float(np.abs(cpu - gpu).max()),
               max_abs_diff_pct_of_gross_exposure=float(np.abs(cpu - gpu).max() / gross * 100),
               p99_abs_diff_usd=float(np.percentile(np.abs(cpu - gpu), 99)))
    print(json.dumps(res)); return res

if __name__ == "__main__":
    bench(int(sys.argv[2])) if sys.argv[1] == "bench" else replay(sys.argv[2])
