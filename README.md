# GPU Quant Risk Engine (CUDA C++)

CUDA C++ acceleration of three quant-finance workloads on real market data. Each one has a CPU baseline, an
optimization ladder and correctness checks against independent references. All numbers below were measured on
Kaggle (2x NVIDIA Tesla T4, CUDA 13.0, 4-vCPU Xeon @ 2.0 GHz); raw values are in `results/t4_results_summary.json`.

**Data** (snapshot 2026-12-18, Yahoo Finance via yfinance, committed in `data/`): SPY option chain (2,617 liquid
contracts, implied vols solved from bid/ask mids because Yahoo's quoted IVs repriced only 4.3% of contracts inside
the spread), 13-week T-bill rate, trailing dividend yield, and 10 years of daily prices for 30 ETFs and stocks.
Portfolio weights and option positions in the VaR section are hypothetical; every price, vol and return is real.

## 1. Monte Carlo option pricing: optimization ladder

European plus 64-fixing arithmetic and geometric Asian options, 2^18 paths each, on 256 real SPY contracts.
Every version computes the same estimators, including a geometric-Asian control variate.

| Version | Change | Kernel ms | Path-steps/s | vs v0 | Note |
|---|---|---:|---:|---:|---|
| v0 | pre-generated normals, path-major, per-thread `atomicAdd` | 636.6 | 6.7e9 | 1.0x | 27 GB/s |
| v1 | coalesced (step-major) loads | 635.3 | 6.8e9 | 1.0x | atomics still serialize |
| v2 | warp-shuffle + shared-memory block reduction | 66.1 | 6.5e10 | 9.6x | **260 GB/s, 81% of T4 320 GB/s spec** |
| v3 | normals generated in-register (cuRAND Philox), no 64 MB buffer | 56.0 | 7.7e10 | 11.4x | |
| v4 | antithetic variates + `__expf` intrinsics | 31.1 | 1.4e11 | **20.5x** | |
| CPU | C++ `std::thread` x4, float64, xoshiro256** | 44,931 | 9.6e7 | | |

What the ladder shows: coalescing alone did nothing because 7 contended double-precision atomics per thread were
the bottleneck. Once the block reduction removed them, the kernel became bandwidth-bound on the 64 MB normals
buffer (81% of peak), and generating normals in-register removed that buffer entirely.

**Full chain (all 2,617 contracts, 43.9 billion path-steps):** v4 runs in 314.6 ms on one T4 and 158.3 ms on two
(1.99x scaling, options split across devices on separate host threads).

The 1,400x figure against the C++ engine above is not like for like (float64 CPU vs float32 GPU). The plain-C engine
below is the fair CPU comparison.

### CPU architecture ladder: plain C11, scalar vs AVX2 SIMD vs OpenMP (`src/cpu_simd.c`)
Same estimators in float32, written for the CPU: paths in structure-of-arrays blocks of 1,024 (three 4 KB arrays that stay
in L1), a stateless counter-based hash RNG (nested lowbias32 + Box-Muller) so every SIMD lane draws its own numbers with
integer vector ops, and glibc libmvec 8-wide AVX2 `expf`/`logf`/`sinf`/`cosf` (`-fopt-info-vec` confirms 32-byte vectorization).

| Build (256 contracts, 2^18 paths, 64 fixings) | Time | Path-steps/s | vs scalar |
|---|---:|---:|---:|
| scalar, 1 core (`-fno-tree-vectorize`) | 104.8 s | 4.1e7 | 1.0x |
| AVX2 SIMD, 1 core | 16.2 s | 2.6e8 | 6.5x |
| AVX2 SIMD + OpenMP, 4 vCPUs | 6.0 s | 7.2e8 | 17.5x |
| GPU v4, same session | 35.6 ms | 1.2e11 | **169x vs the 4-core SIMD build** |

The C engine passes the same QuantLib check (max |z| 1.13). A first version keyed its RNG as `path*A ^ step*B`, which
let different (path, step) pairs collide and duplicated draws across paths; QuantLib caught it (max |z| 10.8) and the
nested hash fixed it.

### Correctness
- **QuantLib cross-check** (24 chain contracts, 64 daily fixings, 2^20 paths): the discrete geometric-Asian closed
  form matches QuantLib's analytic engine to within $6.2e-7. Arithmetic-Asian control-variate prices agree with
  QuantLib's own MC engine for every kernel version (max |z| 0.71 for v4, 1.63 for v0).
- **GPU vs CPU engine** on the 169 ladder contracts priced above $0.05: max |z| 2.0, mean |z| 0.76, 99.4% within
  2 standard errors, median relative difference 1.6e-5. Sub-5-cent deep-OTM contracts are excluded because their
  standard errors round to about 0 and the z-score is undefined.
- The control variate cuts estimator variance by a median 1,190x on the ladder contracts.

## 2. Full-revaluation VaR / Expected Shortfall

1,048,576 one-day scenarios for 30 real assets ($1M each) plus a 512-position SPY collar (long puts below spot,
short calls above), so 537 million Black-Scholes repricings per run. Pipeline: cuSOLVER Cholesky of the
covariance of 2 years of daily log returns, cuRAND normals, cuBLAS TRMM, a custom revaluation kernel, then a
Thrust sort for VaR(99%) and ES(97.5%).

| Revaluation kernel | Reval ms | End-to-end ms |
|---|---:|---:|
| r0: option book in global memory | 28.7 | 33.5 |
| r1: book in `__constant__` memory | 37.5 | 43.4 |
| r2: constant memory + host-precomputed invariants + intrinsics | **25.3** | **31.4** |
| NumPy float64 CPU, same scenario count | | 71,263 |

- r1 was *slower* than r0. Reading a 24-byte struct from constant memory costs several serialized constant-cache
  transactions, while r0's global reads were already broadcast through L1. Precomputing invariants (r2) is what helped.
- GPU VaR99 $397,922 vs CPU $398,782 (independent RNG streams, a 0.2% gap consistent with MC noise).
- Exact replay: the GPU P&L for 5,000 dumped scenarios matches a float64 NumPy recomputation within $1.72.
- Simulated covariance matches the input (Frobenius relative error 0.0067 on 200k scenarios).
- Sanity check: the collar cuts VaR from $575K (stock sleeve alone, parametric) to $398K.

## 3. GPU ML for volatility forecasting

Target: log realized volatility over the next 5 days for 30 assets (train before 2023, validate on 2023, test 2024 onward).

| Model | Test R^2 |
|---|---:|
| HAR regression (baseline) | 0.563 |
| XGBoost (early-stopped) | 0.569-0.571 |
| 1D-CNN on 64-day return windows (PyTorch) | **0.596** |

- XGBoost on CUDA fit a fixed 1,000-tree, depth-8 workload in 2.18 s vs 2.91 s on 4 CPU threads (1.34x). The
  dataset is small (43k training rows), so the GPU has little to work with.
- The CNN was exported to ONNX and compiled with TensorRT 11.5 (FP32): **713,881 predictions/s at batch 4,096 vs
  304,269 in PyTorch FP32 eager (2.35x)**, batch-1 latency 0.26 ms vs 0.41 ms, max prediction difference 1.1e-6.
- Not done: FP16 and INT8 TensorRT engines. TensorRT 11 removed the FP16/INT8 builder flags (strongly typed
  networks), so these need an FP16 ONNX export or explicit Q/DQ quantization.

## Profiling
Nsight Systems timeline captured for v4 (`results/nsys_v4.nsys-rep`). Nsight Compute could not run on Kaggle
(`ERR_NVGPUCTRPERM`, no GPU performance-counter access), so the bandwidth figures above are computed from counted
bytes and measured kernel time, not from hardware counters.

## Run
```bash
python python/fetch_data.py        # optional: re-snapshot data (results then change)
python python/prepare_inputs.py    # solve implied vols, build engine inputs
make ARCH=sm_75                    # T4; sm_80 A100, sm_90 H100
./bin/mc_asian inputs/options.csv 4 262144 64 -1 5 results/full.csv 2
./bin/var_engine inputs/var_inputs 1048576 2 5 results/var
python python/validate_quantlib.py compare results/full.csv   # after `make` on the validation set
```
Or upload the repo as a Kaggle dataset and run `notebooks/kaggle_t4_run.ipynb` (GPU T4 x2, Internet on).

Related: [gpu-strategy-backtester](https://github.com/ByteBoss123/gpu-strategy-backtester) (CUDA parameter sweep of systematic strategies) and [gpu-portfolio-optimizer](https://github.com/ByteBoss123/gpu-portfolio-optimizer) (batched mean-variance optimization).
