"""Turn the real SPY snapshot into engine inputs.
options.csv      : every listed contract that passed the liquidity filters (S,K,T,r,q,sigma,is_call)
var_inputs/      : 30-asset daily log-return mean/covariance + a portfolio (stock sleeve + SPY option book)
Also reports how closely Black-Scholes with Yahoo's implied vols reproduces quoted mids (data sanity)."""
import json, pathlib, numpy as np, pandas as pd
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parents[1]
D, OUT = ROOT / "data", ROOT / "inputs"; OUT.mkdir(exist_ok=True)
mp = json.load(open(D / "market_params.json"))
S, r, q = mp["spot"], mp["r"], mp["q"]
ch = pd.read_csv(D / "spy_option_chain.csv")

def bs(S, K, T, r, q, s, call):
    d1 = (np.log(S / K) + (r - q + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    c = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    p = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return np.where(call, c, p)

from scipy.optimize import brentq

call = (ch.kind == "call").values
# Yahoo's impliedVolatility field is computed from last trade and is often stale; check it, then
# solve our own implied vol from the bid/ask mid so model inputs are consistent with quotes.
yahoo_model = bs(S, ch.strike.values, ch["T"].values, r, q, ch.iv.values, call)
yahoo_inside = (yahoo_model >= ch.bid.values) & (yahoo_model <= ch.ask.values)

def solve_iv(row, c):
    f = lambda s: bs(S, row.strike, row.T, r, q, s, c) - row.mid
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-10) if f(1e-4) < 0 < f(5.0) else np.nan
    except ValueError:
        return np.nan

ch["iv_mid"] = [solve_iv(rw, c) for rw, c in zip(ch.itertuples(), call)]
n_before = len(ch)
keep = ch.iv_mid.notna() & (ch.iv_mid > 0.02)
ch, call = ch[keep].reset_index(drop=True), call[keep.values]
ch["iv"] = ch.iv_mid
sanity = dict(contracts_after_liquidity_filter=n_before, contracts_with_solved_iv=len(ch),
              yahoo_iv_reprices_inside_bid_ask_pct=float(yahoo_inside.mean() * 100),
              iv_solved_from="bid/ask mid, Brent root-finding, Black-Scholes-Merton with dividend yield")

opts = pd.DataFrame(dict(S=S, K=ch.strike, T=ch["T"], r=r, q=q, sigma=ch.iv, is_call=call.astype(int)))
opts.to_csv(OUT / "options.csv", index=False)

# ---- VaR inputs: 30 real assets, last 2 years of daily log returns ----
px = pd.read_csv(D / "multi_asset_prices.csv", index_col=0, parse_dates=True)
cols = ["SPY"] + [c for c in px.columns if c != "SPY"]           # SPY first: the option book's underlying
lr = np.log(px[cols]).diff().dropna().iloc[-504:]
mu, cov = lr.mean().values, lr.cov().values
V = OUT / "var_inputs"; V.mkdir(exist_ok=True)
np.savetxt(V / "mu.txt", mu); np.savetxt(V / "cov.txt", cov); np.savetxt(V / "params.txt", [S, r, q])
spot = px[cols].iloc[-1].values
stock_dollars = np.full(len(cols), 1_000_000.0)                  # hypothetical: $1M in each of 30 assets
np.savetxt(V / "stock_dollars.txt", stock_dollars)
# Hypothetical option overlay on real SPY contracts (T > 30 days, most open interest):
# long puts below spot, short calls above spot (a collar), 1 contract each (x100 shares).
liq = ch[(ch["T"] > 30 / 365)].sort_values("open_interest", ascending=False)
puts = liq[(liq.kind == "put") & (liq.strike < S)].head(256)
calls = liq[(liq.kind == "call") & (liq.strike > S)].head(256)
book = pd.concat([puts.assign(qty=100), calls.assign(qty=-100)])
pd.DataFrame(dict(K=book.strike, T=book["T"], sigma=book.iv, is_call=(book.kind == "call").astype(int),
                  qty=book.qty)).to_csv(V / "option_book.csv", index=False)
json.dump(dict(S=S, r=r, q=q, assets=cols, n_options=len(book), asof=mp["asof"],
               window_days=len(lr), data_sanity=sanity), open(V / "meta.json", "w"), indent=2)
print(json.dumps(sanity), len(opts), "options;", len(book), "book positions")
