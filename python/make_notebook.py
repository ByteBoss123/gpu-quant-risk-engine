"""Generate notebooks/kaggle_t4_run.ipynb: the one-click Kaggle run (GPU T4 x2, Internet on)."""
import nbformat as nbf, pathlib
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# GPU Quant Risk Engine — Kaggle T4 run
**Settings:** Accelerator = *GPU T4 x2*, Internet = *On*. Attach the uploaded `gpu-quant-risk-engine` dataset, then **Run All**.
Everything ends up in `/kaggle/working/results.zip` — download that file.""")
code("""import glob, os, shutil, subprocess, json, pathlib
os.environ['PATH'] += ':/usr/local/cuda/bin:/opt/nvidia/nsight-systems/bin:/opt/nvidia/nsight-compute'
src = [p for p in glob.glob('/kaggle/input/**/src/mc_asian.cu', recursive=True)]
assert src, 'Attach the gpu-quant-risk-engine dataset to this notebook'
REPO = pathlib.Path(src[0]).parents[1]
W = pathlib.Path('/kaggle/working/gpu-quant-risk-engine')
if W.exists(): shutil.rmtree(W)
shutil.copytree(REPO, W); os.chdir(W); (W/'results').mkdir(exist_ok=True)
def sh(cmd, check=True, timeout=1500):
    print('$', cmd, flush=True)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print('TIMEOUT after', timeout, 's', flush=True)
        if check: raise
        return ''
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
    if check and r.returncode: raise RuntimeError(cmd)
    return r.stdout
sh('nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,driver_version --format=csv')
sh('nvcc --version | tail -2; nproc; lscpu | grep "Model name"')""")
code("""sh('pip install -q QuantLib onnx tensorrt-cu12 2>&1 | tail -2', check=False)
sh('python -c "import xgboost, torch; print(xgboost.__version__, torch.__version__, torch.version.cuda)"')""")
md("## 1. Build (nvcc, sm_75) and print register/shared-memory usage per kernel")
code("""sh('make clean all ARCH=sm_75 NVFLAGS="-O3 -std=c++17 -arch=sm_75 -lineinfo -Xptxas -v" 2>&1 | grep -E "Compiling entry|registers|error" || true', check=False)
sh('make all ARCH=sm_75'); sh('ls -la bin')""")
md("## 2. Correctness: every kernel version vs QuantLib (closed forms + QuantLib's own MC)")
code("""val = {}
for v in range(5):
    sh(f'./bin/mc_asian inputs/validation_options.csv {v} 1048576 64 -1 1 results/val_v{v}.csv')
    val[f'v{v}'] = json.loads(sh(f'python python/validate_quantlib.py compare results/val_v{v}.csv'))
sh('./bin/cpu_asian inputs/validation_options.csv 400000 64 -1 0 results/val_cpu.csv')
val['cpu'] = json.loads(sh('python python/validate_quantlib.py compare results/val_cpu.csv'))
json.dump(val, open('results/validation.json','w'), indent=2)""")
md("## 3. Optimization ladder on 256 real SPY contracts (2^18 paths x 64 fixings each) + multithreaded C++ CPU baseline")
code("""N_OPT, PATHS, STEPS, REPS = 256, 262144, 64, 5
bench = {}
for v in range(5):
    bench[f'v{v}'] = json.loads(sh(f'./bin/mc_asian inputs/options.csv {v} {PATHS} {STEPS} {N_OPT} {REPS} results/ladder_v{v}.csv').strip().splitlines()[-1])
bench['cpu'] = json.loads(sh(f'./bin/cpu_asian inputs/options.csv {PATHS} {STEPS} {N_OPT} 0 results/ladder_cpu.csv').strip().splitlines()[-1])
for k in bench: print(k, bench[k])""")
md("## 4. Full chain (all listed contracts) on 1 vs 2 T4s")
code("""full = {}
# sanity: second GPU on its own
sh(f'CUDA_VISIBLE_DEVICES=1 timeout -s KILL 120 ./bin/mc_asian inputs/options.csv 4 {PATHS} {STEPS} 64 2 /tmp/g1.csv 1', check=False, timeout=150)
for v in (3, 4):
    for g in (1, 2):
        out = sh(f'timeout -s KILL 180 ./bin/mc_asian inputs/options.csv {v} {PATHS} {STEPS} -1 {REPS} results/full_v{v}_{g}gpu.csv {g}', check=False, timeout=200)
        full[f'v{v}_{g}gpu'] = json.loads(out.strip().splitlines()[-1]) if out.strip() else {'error': 'timed out or no output'}
for k in full: print(k, full[k])""")
md("## 5. Analysis: speedups, achieved bandwidth (pre-generated-normals kernels), estimator agreement GPU vs CPU")
code("""import pandas as pd, numpy as np
T4_BW_GBs, T4_FP32_TFLOPS = 320.0, 8.1   # NVIDIA T4 published spec values
cpu_rate = bench['cpu']['path_steps_per_s']
rows = []
for v in range(5):
    b = bench[f'v{v}']; ms = b['median_kernel_ms']
    zbytes = N_OPT * PATHS * STEPS * 4 if v <= 2 else 0          # each option re-reads the normals buffer
    rows.append(dict(version=f'v{v}', kernel_ms=ms, path_steps_per_s=b['path_steps_per_s'],
                     speedup_vs_cpu=b['path_steps_per_s']/cpu_rate,
                     speedup_vs_v0=bench['v0']['median_kernel_ms']/ms,
                     achieved_GBs=zbytes/(ms*1e-3)/1e9 if zbytes else None,
                     pct_of_T4_bw=100*zbytes/(ms*1e-3)/1e9/T4_BW_GBs if zbytes else None))
ladder = pd.DataFrame(rows); print(ladder.to_string()); print('CPU', bench['cpu'])
# GPU (v4) vs CPU estimates on identical contracts: differences in units of combined standard error
g = pd.read_csv('results/ladder_v4.csv'); c = pd.read_csv('results/ladder_cpu.csv')
z = (g.asian_cv - c.asian_cv) / np.sqrt(g.asian_cv_se**2 + c.asian_cv_se**2)
ze = (g.euro - g.bs_exact) / g.euro_se
agree = dict(asian_cv_gpu_vs_cpu_max_abs_z=float(z.abs().max()), asian_cv_gpu_vs_cpu_mean_abs_z=float(z.abs().mean()),
             euro_gpu_vs_black_scholes_mean_abs_z=float(ze.abs().mean()),
             cv_variance_reduction_median=float(np.median((g.asian_se/g.asian_cv_se)**2)))
print(agree)
json.dump(dict(config=dict(options=N_OPT, paths=PATHS, steps=STEPS, reps=REPS), ladder=bench, full_chain=full,
               table=ladder.to_dict('records'), agreement=agree), open('results/mc_benchmarks.json','w'), indent=2, default=float)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7,3.5))
labels = ['CPU (C++ threads)'] + [f'v{v}' for v in range(5)]
vals = [cpu_rate] + [bench[f'v{v}']['path_steps_per_s'] for v in range(5)]
ax.barh(labels, vals, color=['#888'] + ['#76b900']*5); ax.set_xscale('log'); ax.set_xlabel('path-steps / second (log)')
ax.set_title('Asian MC on 256 real SPY contracts, Tesla T4'); plt.tight_layout(); plt.savefig('results/ladder.png', dpi=150)""")
md("## 6. Portfolio VaR / ES: cuSOLVER + cuRAND + cuBLAS + revaluation kernels, vs NumPy CPU")
code("""var = {}
N_SCEN = 1048576
for rv in range(3):
    sh(f'./bin/var_engine inputs/var_inputs {N_SCEN} {rv} 5 results/var_r{rv}')
    var[f'r{rv}'] = json.load(open(f'results/var_r{rv}.json'))
    var[f'r{rv}']['replay_vs_float64_cpu'] = json.loads(sh(f'python python/cpu_var.py replay results/var_r{rv}_check.csv').strip().splitlines()[-1])
var['cpu_numpy'] = json.loads(sh(f'python python/cpu_var.py bench {N_SCEN}').strip().splitlines()[-1])
for k in var: print(k, var[k])
json.dump(var, open('results/var_benchmarks.json','w'), indent=2)""")
md("## 7. GPU XGBoost + 1D-CNN volatility model with TensorRT FP32/FP16/INT8")
code("""os.environ['EPOCHS'] = '8'
sh('timeout -s KILL 1500 python python/ml_bench.py 2>&1 | tail -80', check=False, timeout=1600)""")
md("## 8. Profiling: Nsight Systems timeline + Nsight Compute (if the cloud VM allows GPU counters)")
code("""have = sh('which nsys ncu || ls /usr/local/cuda/bin | grep -E "nsys|ncu" || true', check=False)
sh('timeout -s KILL 300 nsys profile -o results/nsys_v4 --force-overwrite true --stats=true ./bin/mc_asian inputs/options.csv 4 262144 64 64 2 /tmp/x.csv > results/nsys_v4_stats.txt 2>&1; tail -40 results/nsys_v4_stats.txt', check=False)
for v, k in ((2, 'k_pregen_reduce'), (4, 'k_philox_antithetic')):
    sh(f'timeout -s KILL 300 ncu --kernel-name {k} --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy '
       f'./bin/mc_asian inputs/options.csv {v} 262144 64 16 1 /tmp/x.csv > results/ncu_v{v}.txt 2>&1; tail -60 results/ncu_v{v}.txt', check=False)""")
code("""sh('cd /kaggle/working && rm -f results.zip && cd gpu-quant-risk-engine && zip -qr /kaggle/working/results.zip results && ls -la /kaggle/working/results.zip')""")
nb["cells"] = C
out = pathlib.Path(__file__).resolve().parents[1] / "notebooks/kaggle_t4_run.ipynb"
nbf.write(nb, out); print("wrote", out)
