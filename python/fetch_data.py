"""Snapshot real market data from Yahoo Finance (via yfinance) into data/.
Run once; the CSVs are committed so every benchmark is reproducible."""
import yfinance as yf, pandas as pd, datetime as dt, json, pathlib
OUT = pathlib.Path(__file__).resolve().parents[1] / "data"; OUT.mkdir(exist_ok=True)

spy = yf.Ticker("SPY")
hist = spy.history(period="1y", auto_adjust=False)
spot = float(hist["Close"].iloc[-1]); asof = hist.index[-1].date().isoformat()
irx = yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1] / 100.0   # 13-week T-bill, annualized
divs = spy.dividends; divs = divs[divs.index >= divs.index[-1] - pd.Timedelta(days=365)]
q = float(divs.sum() / spot)

rows = []
for exp in spy.options:
    T = (dt.date.fromisoformat(exp) - dt.date.fromisoformat(asof)).days / 365.0
    if T < 14/365 or T > 1.0: continue
    ch = spy.option_chain(exp)
    for kind, df in (("call", ch.calls), ("put", ch.puts)):
        df = df[(df.bid > 0) & (df.ask > 0) & (df.impliedVolatility > 0.01) & (df.openInterest > 100)]
        df = df[(df.strike > 0.7*spot) & (df.strike < 1.3*spot)]
        for r in df.itertuples():
            rows.append(dict(expiry=exp, T=T, kind=kind, strike=r.strike, bid=r.bid, ask=r.ask,
                             mid=(r.bid+r.ask)/2, iv=r.impliedVolatility, open_interest=r.openInterest))
pd.DataFrame(rows).to_csv(OUT/"spy_option_chain.csv", index=False)
json.dump(dict(asof=asof, spot=spot, r=float(irx), q=q, source="Yahoo Finance via yfinance"),
          open(OUT/"market_params.json","w"), indent=2)

tickers = ["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","LQD","HYG","GLD","SLV","USO","XLE","XLF","XLK",
           "XLV","XLY","XLP","XLI","XLU","AAPL","MSFT","NVDA","AMZN","GOOGL","META","JPM","XOM","JNJ","PG"]
px = yf.download(tickers, period="10y", auto_adjust=True, progress=False)["Close"].dropna()
px.to_csv(OUT/"multi_asset_prices.csv")
print(asof, spot, irx, q, len(rows), px.shape)
