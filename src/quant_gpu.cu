// CUDA drivers for the strategy sweep (one thread per parameter combination) and the batched portfolio optimizer
// (one warp per optimization problem, one lane per asset, warp-shuffle reductions for the bisection sums).
// Usage: quant_gpu backtest <bt_dir> <out.csv> <reps>
//        quant_gpu portfolio <po_dir> <out_weights.bin> <iters> <reps>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "bt_core.h"

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)

template <class T> static std::vector<T> load(const std::string& p, size_t n) {
    std::vector<T> v(n); FILE* f = fopen(p.c_str(), "rb");
    if (!f || fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "bad read %s\n", p.c_str()); exit(1); }
    fclose(f); return v;
}
static std::vector<int> meta(const std::string& p, int n) {
    std::vector<int> m(n); FILE* f = fopen(p.c_str(), "r");
    for (int i = 0; i < n; ++i) if (fscanf(f, "%d", &m[i]) != 1) { fprintf(stderr, "bad meta\n"); exit(1); }
    fclose(f); return m;
}

__global__ void k_backtest(const float* __restrict__ R, const float* __restrict__ P, int D, int A, int t0, int split,
                           int NC, BtStats* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NC) return;
    Combo c; combo_from_index(i, c);
    out[i] = run_backtest(c, R, P, D, A, t0, split, 5.f);
}

__device__ __forceinline__ double warp_sum(double x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}

// One warp per problem: lane i owns asset i. Covariance row i is cached in registers (n <= 32).
__global__ void k_portfolio(const double* __restrict__ S, const double* __restrict__ mu, const double* __restrict__ lam,
                            const double* __restrict__ lip, int NP, int n, double cap, int iters, double* W) {
    int p = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (p >= NP) return;
    const double* Sp = S + (size_t)p * n * n;
    double row[MAXA];
    for (int j = 0; j < n; ++j) row[j] = lane < n ? Sp[lane * n + j] : 0.0;
    double m = lane < n ? mu[(size_t)p * n + lane] : 0.0, L = lip[p], lm = lam[p];
    bool act = lane < n;
    double x = act ? 1.0 / n : 0.0, y = x, t = 1.0;
    for (int it = 0; it < iters; ++it) {
        double s = 0;
        for (int j = 0; j < n; ++j) s += row[j] * __shfl_sync(0xffffffff, y, j);
        double v = y - (2.0 * s - lm * m) / L;
        // capped-simplex projection: bisection on tau, warp-wide sums via shuffle
        double lo = -1.0, hi = 1.0;
        double vmax = act ? v : -1e300, vmin = act ? v - cap : 1e300;
        for (int o = 16; o > 0; o >>= 1) {
            vmax = fmax(vmax, __shfl_xor_sync(0xffffffff, vmax, o));
            vmin = fmin(vmin, __shfl_xor_sync(0xffffffff, vmin, o));
        }
        lo = fmin(lo, vmin); hi = fmax(hi, vmax);
        for (int b = 0; b < 100; ++b) {
            double tau = 0.5 * (lo + hi);
            double sum = warp_sum(act ? fmin(fmax(v - tau, 0.0), cap) : 0.0);
            if (sum > 1.0) lo = tau; else hi = tau;
        }
        double xn = act ? fmin(fmax(v - 0.5 * (lo + hi), 0.0), cap) : 0.0;
        double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        y = xn + (t - 1.0) / tn * (xn - x); x = xn; t = tn;
    }
    if (act) W[(size_t)p * n + lane] = x;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: quant_gpu backtest|portfolio ...\n"); return 1; }
    std::string mode = argv[1], dir = argv[2];
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> times;
    if (mode == "backtest") {
        int reps = atoi(argv[4]);
        auto m = meta(dir + "/meta.txt", 5);
        int D = m[0], A = m[1], t0 = m[2], split = m[3], NC = m[4];
        auto R = load<float>(dir + "/returns.bin", (size_t)D * A);
        auto P = load<float>(dir + "/prefix.bin", (size_t)(D + 1) * A);
        float *dR, *dP; BtStats* dO;
        CK(cudaMalloc(&dR, R.size() * 4)); CK(cudaMalloc(&dP, P.size() * 4)); CK(cudaMalloc(&dO, NC * sizeof(BtStats)));
        CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dP, P.data(), P.size() * 4, cudaMemcpyHostToDevice));
        for (int r = -1; r < reps; ++r) {
            CK(cudaEventRecord(a));
            k_backtest<<<(NC + 127) / 128, 128>>>(dR, dP, D, A, t0, split, NC, dO);
            CK(cudaGetLastError()); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (r >= 0) times.push_back(ms);
        }
        std::vector<BtStats> out(NC);
        CK(cudaMemcpy(out.data(), dO, NC * sizeof(BtStats), cudaMemcpyDeviceToHost));
        FILE* f = fopen(argv[3], "w");
        fprintf(f, "idx,L,skip,H,k,dir,is_sharpe,oos_sharpe,oos_ann_ret,oos_maxdd,avg_turnover\n");
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c);
            fprintf(f, "%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, c.L, c.skip, c.H, c.k, c.dir, out[i].is_sharpe,
                    out[i].oos_sharpe, out[i].oos_ann_ret, out[i].oos_maxdd, out[i].avg_turnover); }
        fclose(f);
        std::sort(times.begin(), times.end());
        printf("{\"engine\":\"gpu\",\"mode\":\"backtest\",\"combos\":%d,\"days\":%d,\"assets\":%d,\"median_ms\":%.4f}\n",
               NC, D, A, times[times.size() / 2]);
    } else {
        int iters = atoi(argv[4]), reps = argc > 5 ? atoi(argv[5]) : 5;
        auto m = meta(dir + "/meta.txt", 3);
        int NP = m[0], n = m[1];
        auto S = load<double>(dir + "/cov.bin", (size_t)NP * n * n);
        auto mu = load<double>(dir + "/mu.bin", (size_t)NP * n);
        auto lam = load<double>(dir + "/lam.bin", NP);
        auto lip = load<double>(dir + "/lip.bin", NP);
        double *dS, *dM, *dL, *dI, *dW;
        CK(cudaMalloc(&dS, S.size() * 8)); CK(cudaMalloc(&dM, mu.size() * 8)); CK(cudaMalloc(&dL, NP * 8));
        CK(cudaMalloc(&dI, NP * 8)); CK(cudaMalloc(&dW, (size_t)NP * n * 8));
        CK(cudaMemcpy(dS, S.data(), S.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dM, mu.data(), mu.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dL, lam.data(), NP * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dI, lip.data(), NP * 8, cudaMemcpyHostToDevice));
        const int WPB = 4;  // warps (problems) per block
        for (int r = -1; r < reps; ++r) {
            CK(cudaEventRecord(a));
            k_portfolio<<<(NP + WPB - 1) / WPB, 32 * WPB>>>(dS, dM, dL, dI, NP, n, 0.2, iters, dW);
            CK(cudaGetLastError()); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (r >= 0) times.push_back(ms);
        }
        std::vector<double> W((size_t)NP * n);
        CK(cudaMemcpy(W.data(), dW, W.size() * 8, cudaMemcpyDeviceToHost));
        FILE* f = fopen(argv[3], "wb"); fwrite(W.data(), 8, W.size(), f); fclose(f);
        std::sort(times.begin(), times.end());
        printf("{\"engine\":\"gpu\",\"mode\":\"portfolio\",\"problems\":%d,\"assets\":%d,\"iters\":%d,\"median_ms\":%.4f}\n",
               NP, n, iters, times[times.size() / 2]);
    }
    return 0;
}
