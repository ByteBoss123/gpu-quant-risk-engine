"""GPU-accelerated ML for volatility forecasting on 30 real assets (10y daily data).
Target: log realized volatility over the next 5 trading days (sqrt of summed squared log returns).
  1. Pooled HAR regression (OLS)                         - classic econometric baseline
  2. XGBoost on HAR + return features: CPU hist vs GPU (device="cuda") training/inference timing
  3. 1D-CNN over the last 64 days of returns (PyTorch), exported to ONNX and compiled with TensorRT
     at FP32 / FP16 / INT8 (entropy calibration); latency + throughput + accuracy drift per precision
Train: < 2023-01-01, validation: 2023, test: >= 2024-01-01 (non-overlapping 5-day target windows at the edges dropped).
Writes results/ml_results.json. GPU sections are skipped (and marked) when no GPU is present.
"""
import json, time, pathlib, os, numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
H, WIN = 5, 64
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
px = pd.read_csv(ROOT / "data/multi_asset_prices.csv", index_col=0, parse_dates=True)
lr = np.log(px).diff().dropna()
dates, assets = lr.index, list(lr.columns)
R = lr.values.astype(np.float64)                                  # (days, assets)
sq = R ** 2
csum = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(sq, 0)])
def past_rv(k, t):  return np.sqrt(np.maximum(csum[t + 1] - csum[t + 1 - k], 1e-12))     # includes day t
def fut_rv(t):      return np.sqrt(np.maximum(csum[t + 1 + H] - csum[t + 1], 1e-12))       # days t+1..t+H

spy = assets.index("SPY")
rows, seqs = [], []
for t in range(WIN, len(dates) - H):
    rv1, rv5, rv22 = np.sqrt(sq[t]) + 1e-6, past_rv(5, t), past_rv(22, t) / np.sqrt(22 / 5)
    y = np.log(fut_rv(t))
    for a in range(len(assets)):
        rows.append((t, a, np.log(rv1[a]), np.log(rv5[a]), np.log(rv22[a]),
                     R[t, a], R[t - 1, a], R[t - 4:t + 1, a].sum(), np.log(rv5[spy]), np.log(rv22[spy]), y[a]))
cols = ["t", "asset", "lrv1", "lrv5", "lrv22", "r0", "r1", "r5sum", "spy_lrv5", "spy_lrv22", "y"]
df = pd.DataFrame(rows, columns=cols)
df["date"] = dates[df.t.values]
tr, va, te = df.date < "2023-01-01", (df.date >= "2023-01-01") & (df.date < "2024-01-01"), df.date >= "2024-01-01"
# drop rows whose 5-day target window crosses a split boundary (no leakage into the next split)
for cut in ["2023-01-01", "2024-01-01"]:
    tcut = np.searchsorted(dates, pd.Timestamp(cut))
    df = df[~((df.t < tcut) & (df.t + H >= tcut))]
tr, va, te = df.date < "2023-01-01", (df.date >= "2023-01-01") & (df.date < "2024-01-01"), df.date >= "2024-01-01"
F = ["asset", "lrv1", "lrv5", "lrv22", "r0", "r1", "r5sum", "spy_lrv5", "spy_lrv22"]
r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
res = dict(data=dict(assets=len(assets), first=str(dates[0].date()), last=str(dates[-1].date()),
                     train_rows=int(tr.sum()), val_rows=int(va.sum()), test_rows=int(te.sum())))

# ------------------------------------------------------------------ 1. HAR baseline
Xh = np.c_[np.ones(len(df)), df[["lrv1", "lrv5", "lrv22"]].values]
beta = np.linalg.lstsq(Xh[tr.values], df.y.values[tr.values], rcond=None)[0]
res["har_ols_test_r2"] = r2(df.y.values[te.values], Xh[te.values] @ beta)

# ------------------------------------------------------------------ 2. XGBoost CPU vs GPU
import xgboost as xgb
def has_gpu():
    try:
        import torch; return torch.cuda.is_available()
    except Exception:
        return False
GPU = has_gpu()
params = dict(n_estimators=3000, max_depth=6, early_stopping_rounds=100, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=50, tree_method="hist", max_bin=256, random_state=0)
xres = {}
for dev in (["cpu", "cuda"] if GPU else ["cpu"]):
    m = xgb.XGBRegressor(**params, device=dev, n_jobs=os.cpu_count())
    t0 = time.perf_counter(); m.fit(df.loc[tr, F], df.y[tr], eval_set=[(df.loc[va, F], df.y[va])], verbose=False)
    fit_s = time.perf_counter() - t0
    Xte = df.loc[te, F]
    m.predict(Xte)                                               # warm-up
    t0 = time.perf_counter(); p = m.predict(Xte); pred_s = time.perf_counter() - t0
    # fixed-size timing workload (no early stopping): 1000 rounds, depth 8, so CPU and GPU do identical work
    tm = xgb.XGBRegressor(**{**params, "n_estimators": 1000, "max_depth": 8, "early_stopping_rounds": None},
                          device=dev, n_jobs=os.cpu_count())
    t0 = time.perf_counter(); tm.fit(df.loc[tr, F], df.y[tr]); fixed_s = time.perf_counter() - t0
    xres[dev] = dict(best_iteration=int(m.best_iteration), fit_seconds_early_stopped=fit_s,
                     fit_seconds_fixed_1000x_depth8=fixed_s, predict_seconds=pred_s,
                     test_r2=r2(df.y.values[te.values], p))
if "cuda" in xres:
    xres["fixed_fit_speedup_gpu_vs_cpu"] = xres["cpu"]["fit_seconds_fixed_1000x_depth8"] / xres["cuda"]["fit_seconds_fixed_1000x_depth8"]
xres["cpu_threads"] = os.cpu_count()
res["xgboost"] = xres

# ------------------------------------------------------------------ 3. 1D-CNN + ONNX + TensorRT
import torch, torch.nn as nn
dev = "cuda" if GPU else "cpu"
# sequence input: last WIN days of [r, |r|, r_spy] for the asset, standardized by train statistics
T_idx, A_idx = df.t.values, df.asset.values
def seq_batch(ix):
    t, a = T_idx[ix], A_idx[ix]
    offs = np.arange(-WIN + 1, 1)
    rr = R[t[:, None] + offs, a[:, None]]
    rs = R[t[:, None] + offs, spy]
    return np.stack([rr, np.abs(rr), rs], 1).astype(np.float32)   # (n, 3, WIN)
scale = np.float32(1.0 / R[: np.searchsorted(dates, pd.Timestamp("2023-01-01"))].std())
ymu, ysd = df.y[tr].mean(), df.y[tr].std()
ix_tr, ix_va, ix_te = [np.flatnonzero(m.values) for m in (tr, va, te)]

class VolCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(3, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
                              nn.MaxPool1d(2), nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
                              nn.Flatten(), nn.Linear(1024, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(s, x): return s.net(x).squeeze(-1)

torch.manual_seed(0)
model = VolCNN().to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
yv = ((df.y.values - ymu) / ysd).astype(np.float32)
def predict(m, ix, bs=8192):
    m.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(ix), bs):
            out.append(m(torch.from_numpy(seq_batch(ix[a:a + bs]) * scale).to(dev)).float().cpu().numpy())
    return np.concatenate(out) * ysd + ymu
EPOCHS = int(os.environ.get("EPOCHS", 8 if GPU else 1)); best, best_state = -1e9, None
t0 = time.perf_counter()
for ep in range(EPOCHS):
    model.train(); perm = rng.permutation(ix_tr)
    for a in range(0, len(perm), 1024):
        b = perm[a:a + 1024]
        x = torch.from_numpy(seq_batch(b) * scale).to(dev); y = torch.from_numpy(yv[b]).to(dev)
        loss = nn.functional.mse_loss(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
    v = r2(df.y.values[ix_va], predict(model, ix_va))
    if v > best: best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
model.load_state_dict(best_state)
p_fp32 = predict(model, ix_te)
res["cnn"] = dict(epochs=EPOCHS, train_seconds=time.perf_counter() - t0, device=dev,
                  val_r2_best=best, test_r2_pytorch_fp32=r2(df.y.values[ix_te], p_fp32))

onnx_path = OUT / "vol_cnn.onnx"
torch.onnx.export(model.cpu(), torch.zeros(1, 3, WIN), str(onnx_path), input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
model.to(dev)
res["cnn"]["onnx"] = str(onnx_path.name)

def bench_torch(fn, x, iters=50):
    for _ in range(5): fn(x)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn(x)
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / iters

if GPU:
    inf = {}
    Xb1 = torch.from_numpy(seq_batch(ix_te[:1]) * scale).cuda()
    Xbn = torch.from_numpy(seq_batch(ix_te[:4096]) * scale).cuda()
    model.eval()
    with torch.no_grad():
        f32 = lambda x: model(x)
        inf["pytorch_fp32"] = dict(latency_b1_ms=bench_torch(f32, Xb1) * 1e3, throughput_b4096_per_s=4096 / bench_torch(f32, Xbn))
        def f16(x):
            with torch.autocast("cuda", dtype=torch.float16): return model(x)
        inf["pytorch_amp_fp16"] = dict(latency_b1_ms=bench_torch(f16, Xb1) * 1e3, throughput_b4096_per_s=4096 / bench_torch(f16, Xbn))
    try:
        import tensorrt as trt
        res["tensorrt_version"] = trt.__version__
        LOG = trt.Logger(trt.Logger.WARNING)

        class Calib(getattr(trt, 'IInt8EntropyCalibrator2', object)):
            def __init__(s, ix, bs=512):
                super().__init__(); s.ix, s.bs, s.i = ix, bs, 0; s.buf = torch.empty((bs, 3, WIN), device="cuda")
            def get_batch_size(s): return s.bs
            def get_batch(s, names):
                if s.i + s.bs > len(s.ix): return None
                s.buf.copy_(torch.from_numpy(seq_batch(s.ix[s.i:s.i + s.bs]) * scale)); s.i += s.bs
                return [int(s.buf.data_ptr())]
            def read_calibration_cache(s): return None
            def write_calibration_cache(s, c): pass

        def build(prec):
            b = trt.Builder(LOG); net = b.create_network(0); parser = trt.OnnxParser(net, LOG)
            assert parser.parse(open(onnx_path, "rb").read()), parser.get_error(0)
            cfg = b.create_builder_config(); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            prof = b.create_optimization_profile(); prof.set_shape("x", (1, 3, WIN), (4096, 3, WIN), (8192, 3, WIN))
            cfg.add_optimization_profile(prof)
            if prec in ("fp16", "int8"): cfg.set_flag(trt.BuilderFlag.FP16)
            if prec == "int8":
                cfg.set_flag(trt.BuilderFlag.INT8)
                cfg.int8_calibrator = Calib(rng.permutation(ix_tr)[: 512 * 40]); cfg.set_calibration_profile(prof)
            t0 = time.perf_counter(); ser = b.build_serialized_network(net, cfg); bt = time.perf_counter() - t0
            if ser is None: raise RuntimeError(f"{prec} engine build failed")
            eng = trt.Runtime(LOG).deserialize_cuda_engine(ser)
            return eng, eng.create_execution_context(), bt

        def trt_run(ctx, x):
            out = torch.empty(x.shape[0], device="cuda")
            ctx.set_input_shape("x", tuple(x.shape)); ctx.set_tensor_address("x", x.data_ptr())
            ctx.set_tensor_address("y", out.data_ptr())
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream); return out

        for prec in ["fp32", "fp16", "int8"]:
            try:
                eng, ctx, bt = build(prec)
                p = []
                for a in range(0, len(ix_te), 8192):
                    x = torch.from_numpy(seq_batch(ix_te[a:a + 8192]) * scale).cuda().contiguous()
                    p.append(trt_run(ctx, x).cpu().numpy())
                torch.cuda.synchronize()
                p = np.concatenate(p) * ysd + ymu
                inf[f"tensorrt_{prec}"] = dict(build_seconds=bt, latency_b1_ms=bench_torch(lambda x: trt_run(ctx, x), Xb1) * 1e3,
                                               throughput_b4096_per_s=4096 / bench_torch(lambda x: trt_run(ctx, x), Xbn),
                                               test_r2=r2(df.y.values[ix_te], p),
                                               max_abs_pred_diff_vs_fp32=float(np.abs(p - p_fp32).max()))
            except Exception as e:
                inf[f"tensorrt_{prec}"] = dict(error=f"{type(e).__name__}: {e}"[:300])
    except ImportError as e:
        inf["tensorrt"] = dict(error=f"not installed: {e}")
    res["inference"] = inf
else:
    res["inference"] = "skipped: no GPU"

json.dump(res, open(OUT / "ml_results.json", "w"), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
