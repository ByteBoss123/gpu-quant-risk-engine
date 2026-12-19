"""Independent correctness checks against QuantLib.

QuantLib needs calendar fixing dates, so the cross-check set uses real chain strikes and solved implied vols
with maturities set to exact multiples of 64 days (64 equally spaced daily fixings). Two subcommands:
  make     -> inputs/validation_options.csv + results/quantlib_reference.csv
  compare  <engine_results.csv> -> prints z-scores of engine vs QuantLib
"""
import sys, json, pathlib, numpy as np, pandas as pd
import QuantLib as ql

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEPS = 64

def ql_prices(S, K, T_days, r, q, sig, is_call, asof=ql.Date(18, 12, 2026)):
    ql.Settings.instance().evaluationDate = asof
    dc = ql.Actual365Fixed()
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(asof, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(asof, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(asof, ql.NullCalendar(), sig, dc)))
    step = T_days // STEPS
    fixings = [asof + step * (j + 1) for j in range(STEPS)]
    expiry = fixings[-1]
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, K)
    ex = ql.EuropeanExercise(expiry)
    geo = ql.DiscreteAveragingAsianOption(ql.Average.Geometric, 1.0, 0, fixings, payoff, ex)
    geo.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(proc))
    ari = ql.DiscreteAveragingAsianOption(ql.Average.Arithmetic, 0.0, 0, fixings, payoff, ex)
    eng = ql.MCDiscreteArithmeticAPEngine(proc, "pseudorandom", requiredSamples=400_000,
                                          controlVariate=True, seed=42)
    ari.setPricingEngine(eng)
    a, a_se = ari.NPV(), ari.errorEstimate()
    eu = ql.VanillaOption(payoff, ex); eu.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    return dict(ql_euro=eu.NPV(), ql_geo=geo.NPV(), ql_asian=a, ql_asian_se=a_se)

def make(n=24):
    mp = json.load(open(ROOT / "data/market_params.json"))
    o = pd.read_csv(ROOT / "inputs/options.csv")
    rng = np.random.default_rng(7)
    pick = o.iloc[rng.choice(len(o), n, replace=False)].reset_index(drop=True)
    pick["T_days"] = np.clip(np.round(pick["T"] * 365 / STEPS).astype(int), 1, 5) * STEPS
    pick["T"] = pick["T_days"] / 365.0
    pick[["S", "K", "T", "r", "q", "sigma", "is_call"]].to_csv(ROOT / "inputs/validation_options.csv", index=False)
    ref = [ql_prices(r.S, r.K, int(r.T_days), r.r, r.q, r.sigma, bool(r.is_call)) for r in pick.itertuples()]
    out = pd.concat([pick, pd.DataFrame(ref)], axis=1)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results/quantlib_reference.csv", index=False)
    print(f"wrote {n} validation options + QuantLib reference")

def compare(engine_csv):
    ref = pd.read_csv(ROOT / "results/quantlib_reference.csv")
    e = pd.read_csv(engine_csv)
    big = ref.ql_geo > 0.05   # relative error is meaningless on sub-5-cent prices printed to 6 decimals
    geo_rel = (np.abs(e.geo_exact - ref.ql_geo) / ref.ql_geo)[big]
    bs_rel = (np.abs(e.bs_exact - ref.ql_euro) / ref.ql_euro)[ref.ql_euro > 0.05]
    z_asian = (e.asian_cv - ref.ql_asian) / np.sqrt(e.asian_cv_se ** 2 + ref.ql_asian_se ** 2)
    z_euro = (e.euro - ref.ql_euro) / e.euro_se
    res = dict(engine=str(engine_csv), n=len(e),
               closed_form_geo_asian_max_abs_err_usd=float(np.abs(e.geo_exact - ref.ql_geo).max()),
               closed_form_geo_asian_max_rel_err_vs_ql_over_5c=float(geo_rel.max()),
               closed_form_bs_max_rel_err_vs_ql=float(bs_rel.max()),
               mc_arith_asian_vs_ql_mc_max_abs_z=float(np.abs(z_asian).max()),
               mc_arith_asian_vs_ql_mc_mean_abs_z=float(np.abs(z_asian).mean()),
               mc_euro_vs_analytic_max_abs_z=float(np.abs(z_euro).max()),
               cv_variance_reduction_median=float(np.median((e.asian_se / e.asian_cv_se) ** 2)))
    print(json.dumps(res, indent=2))
    return res

if __name__ == "__main__":
    make() if sys.argv[1] == "make" else compare(sys.argv[2])
