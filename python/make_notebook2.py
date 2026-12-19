"""notebooks/kaggle_t4_run2.ipynb: C SIMD CPU ladder + GPU strategy sweep + GPU portfolio optimizer (GPU T4 x2, Internet on)."""
import nbformat as nbf, pathlib
nb = nbf.v4.new_notebook(); C = []
code = lambda s: C.append(nbf.v4.new_code_cell(s))
C.append(nbf.v4.new_markdown_cell("# Run 2: C/SIMD CPU baseline, GPU strategy backtest, GPU portfolio optimization\nGPU T4 x2, Internet on, Run All."))
code("""import os, subprocess, json, pathlib
os.environ['PATH'] += ':/usr/local/cuda/bin'
W = pathlib.Path('/kaggle/working/gpu-quant-risk-engine')
if not W.exists(): subprocess.run(f'git clone --depth 1 https://github.com/ByteBoss123/gpu-quant-risk-engine {W}', shell=True, check=True)
os.chdir(W)
def sh(cmd, check=True, timeout=1500):
    print('$', cmd, flush=True)
    try: r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print('TIMEOUT'); return ''
    print(r.stdout[-5000:], r.stderr[-2000:], flush=True)
    if check and r.returncode: raise RuntimeError(cmd)
    return r.stdout
sh('pip install -q QuantLib cvxpy 2>&1 | tail -1', check=False)
sh('lscpu | grep -E "Model name|Flags" | cut -c1-200; nproc; nvidia-smi --query-gpu=name --format=csv')
sh('make all ARCH=sm_75 2>&1 | tail -3')""")
code("""R = {}
J = lambda out: json.loads(out.strip().splitlines()[-1])
args = 'inputs/options.csv 262144 64 256'
R['c_scalar_1t'] = J(sh(f'./bin/cpu_c_scalar {args} results/c_scalar.csv'))
R['c_simd_1t'] = J(sh(f'OMP_NUM_THREADS=1 ./bin/cpu_c_simd {args} results/c_simd1.csv'))
R['c_simd_4t'] = J(sh(f'OMP_NUM_THREADS=4 ./bin/cpu_c_simd {args} results/c_simd4.csv'))
R['gpu_v4'] = J(sh(f'./bin/mc_asian {args} 5 results/v4_run2.csv'))
for k in ['c_scalar_1t','c_simd_1t','c_simd_4t']: R[k]['speedup_vs_scalar'] = R[k]['path_steps_per_s']/R['c_scalar_1t']['path_steps_per_s']
R['gpu_v4_vs_c_simd_4t'] = R['gpu_v4']['path_steps_per_s']/R['c_simd_4t']['path_steps_per_s']
sh('OMP_NUM_THREADS=4 ./bin/cpu_c_simd inputs/validation_options.csv 1048576 64 -1 results/c_val.csv')
R['c_simd_vs_quantlib'] = json.loads(sh('python python/validate_quantlib.py compare results/c_val.csv'))
print(json.dumps({k: R[k] for k in R}, indent=1))""")
code("""sh('python python/quant_inputs.py')
R['bt_cpu'] = J(sh('OMP_NUM_THREADS=4 ./bin/quant_cpu backtest inputs/bt results/bt_cpu.csv'))
R['bt_gpu'] = J(sh('./bin/quant_gpu backtest inputs/bt results/bt_gpu.csv 5'))
R['po_cpu'] = J(sh('OMP_NUM_THREADS=4 ./bin/quant_cpu portfolio inputs/po results/w_cpu.bin 3000', timeout=900))
R['po_gpu'] = J(sh('./bin/quant_gpu portfolio inputs/po results/w_gpu.bin 3000 5'))
R['bt_speedup'] = R['bt_cpu']['seconds']*1e3/R['bt_gpu']['median_ms']
R['po_speedup'] = R['po_cpu']['seconds']*1e3/R['po_gpu']['median_ms']
sh('python python/quant_analyze.py results/bt_cpu.csv results/bt_gpu.csv results/w_cpu.bin results/w_gpu.bin 300')
json.dump(R, open('results/run2_benchmarks.json','w'), indent=1)
q = json.load(open('results/quant_results.json'))
print('SUMMARY', json.dumps(dict(R={k:R[k] for k in ['bt_cpu','bt_gpu','po_cpu','po_gpu','bt_speedup','po_speedup']},
      agree=[q['backtest_engine_agreement'], q['portfolio_engine_agreement_max_abs_weight_diff']],
      cvx=q['portfolio_validation_vs_cvxpy_clarabel'], best=q['backtest']['is_best'], rho=q['backtest']['spearman_is_vs_oos'])))""")
code("sh('cd /kaggle/working && rm -f results2.zip && cd gpu-quant-risk-engine && zip -qr /kaggle/working/results2.zip results && ls -la /kaggle/working/results2.zip')")
nb["cells"] = C
nbf.write(nb, pathlib.Path(__file__).resolve().parents[1] / "notebooks/kaggle_t4_run2.ipynb"); print("ok")
