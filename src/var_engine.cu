// GPU full-revaluation Monte Carlo VaR / Expected Shortfall for a multi-asset portfolio with an option book.
//   1. cuSOLVER Cholesky of the 30x30 covariance of real daily log returns
//   2. cuRAND Philox standard normals Z (n_assets x N, column-major: one column per scenario)
//   3. cuBLAS SGEMM  X = L * Z  -> correlated 1-day log returns
//   4. Revaluation kernel: stock sleeve P&L + Black-Scholes repricing of every SPY option position
//   5. Thrust sort of P&L -> VaR(99%) and ES(97.5%)
// Revaluation kernel ladder:
//   r0  option book read from global memory (array of structs)
//   r1  option book in __constant__ memory (every thread reads the same position at the same time -> broadcast)
//   r2  r1 + per-position invariants precomputed on host (log K, sqrt T', discount factors) + fast intrinsics
// Usage: var_engine <var_inputs_dir> <scenarios> <reval_version 0-2> <reps> <out_prefix>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <curand.h>
#include <cusolverDn.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <algorithm>
#include "common.h"

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)
#define CB(x) do { if ((x) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %s:%d\n", __FILE__, __LINE__); exit(1);} } while (0)
#define CS(x) do { if ((x) != CUSOLVER_STATUS_SUCCESS) { fprintf(stderr, "cuSOLVER err %s:%d\n", __FILE__, __LINE__); exit(1);} } while (0)
#define CR(x) do { if ((x) != CURAND_STATUS_SUCCESS) { fprintf(stderr, "cuRAND err %s:%d\n", __FILE__, __LINE__); exit(1);} } while (0)

constexpr int MAX_ASSETS = 64, MAX_BOOK = 1024;
constexpr float HORIZON_T = 1.0f / 365.0f;  // option time decay over the 1-day horizon (calendar days)

struct Position { float K, T, sigma, qty, v0; int is_call; };
// r2: invariants computed once on the host
struct PosFast { float lnK, sqT1, sigsqT1, halfvar, dq, dr_K, qty, v0; int is_call; };

__constant__ float c_mu[MAX_ASSETS], c_dollars[MAX_ASSETS];
__constant__ Position c_book[MAX_BOOK];
__constant__ PosFast c_fast[MAX_BOOK];

__device__ __forceinline__ float ncdf(float x) { return 0.5f * erfcf(-x * 0.70710678f); }

__device__ __forceinline__ float bs_dev(float S, float K, float T, float r, float q, float sig, int call) {
    float sT = sig * sqrtf(T);
    float d1 = (logf(S / K) + (r - q + 0.5f * sig * sig) * T) / sT, d2 = d1 - sT;
    float dq = expf(-q * T), dr = expf(-r * T);
    return call ? S * dq * ncdf(d1) - K * dr * ncdf(d2) : K * dr * ncdf(-d2) - S * dq * ncdf(-d1);
}

__device__ __forceinline__ float stock_pnl(const float* X, int s, int n, float& r0) {
    float pnl = 0.f;
    for (int i = 0; i < n; ++i) {
        float x = X[(size_t)s * n + i] + c_mu[i];
        if (i == 0) r0 = x;
        pnl += c_dollars[i] * (expf(x) - 1.f);
    }
    return pnl;
}

__global__ void k_reval_global(const float* X, int N, int n, const Position* book, int m,
                               float S0, float r, float q, float* pnl) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;
    float r0; float p = stock_pnl(X, s, n, r0);
    float S1 = S0 * expf(r0);
    for (int j = 0; j < m; ++j) {
        Position o = book[j];
        p += o.qty * (bs_dev(S1, o.K, o.T - HORIZON_T, r, q, o.sigma, o.is_call) - o.v0);
    }
    pnl[s] = p;
}

__global__ void k_reval_const(const float* X, int N, int n, int m, float S0, float r, float q, float* pnl) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;
    float r0; float p = stock_pnl(X, s, n, r0);
    float S1 = S0 * expf(r0);
    for (int j = 0; j < m; ++j) {
        const Position& o = c_book[j];
        p += o.qty * (bs_dev(S1, o.K, o.T - HORIZON_T, r, q, o.sigma, o.is_call) - o.v0);
    }
    pnl[s] = p;
}

__global__ void k_reval_fast(const float* X, int N, int n, int m, float S0, float* pnl) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;
    float r0; float p = stock_pnl(X, s, n, r0);
    float S1 = S0 * __expf(r0), lnS1 = __logf(S1);
    for (int j = 0; j < m; ++j) {
        const PosFast& o = c_fast[j];
        float d1 = (lnS1 - o.lnK + o.halfvar) / o.sqT1, d2 = d1 - o.sqT1;
        float v = o.is_call ? S1 * o.dq * ncdf(d1) - o.dr_K * ncdf(d2) : o.dr_K * ncdf(-d2) - S1 * o.dq * ncdf(-d1);
        p += o.qty * (v - o.v0);
    }
    pnl[s] = p;
}

static std::vector<double> read_vec(const std::string& p) {
    std::ifstream f(p); std::vector<double> v; double x;
    while (f >> x) v.push_back(x);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s var_inputs_dir scenarios reval_version reps out_prefix\n", argv[0]); return 1; }
    std::string dir = argv[1], outp = argv[5];
    int N = atoi(argv[2]), ver = atoi(argv[3]), reps = atoi(argv[4]);
    auto mu = read_vec(dir + "/mu.txt"), cov = read_vec(dir + "/cov.txt"), dol = read_vec(dir + "/stock_dollars.txt");
    auto prm = read_vec(dir + "/params.txt");
    float S0 = prm[0], r = prm[1], q = prm[2];
    int n = (int)mu.size();
    if (n > MAX_ASSETS || (int)cov.size() != n * n) { fprintf(stderr, "bad asset inputs\n"); return 1; }

    std::vector<Position> book;
    {
        std::ifstream f(dir + "/option_book.csv"); std::string line; std::getline(f, line);
        while (std::getline(f, line)) {
            Position o; char c; std::stringstream ss(line);
            ss >> o.K >> c >> o.T >> c >> o.sigma >> c >> o.is_call >> c >> o.qty;
            // V0 is priced at T - horizon too, so P&L isolates the 1-day market move (time decay excluded).
            o.v0 = (float)bs_price(S0, o.K, o.T - HORIZON_T, r, q, o.sigma, o.is_call);
            book.push_back(o);
        }
    }
    int m = (int)book.size();
    if (m > MAX_BOOK) { fprintf(stderr, "book too large\n"); return 1; }
    std::vector<PosFast> fast(m);
    for (int j = 0; j < m; ++j) {
        const Position& o = book[j]; double T1 = o.T - HORIZON_T;
        fast[j] = {(float)log(o.K), (float)(o.sigma * sqrt(T1)), (float)(o.sigma * o.sigma * T1),
                   (float)((r - q + 0.5 * o.sigma * o.sigma) * T1), (float)exp(-q * T1), (float)(o.K * exp(-r * T1)),
                   o.qty, o.v0, o.is_call};
    }
    std::vector<float> muf(mu.begin(), mu.end()), dolf(dol.begin(), dol.end());
    CK(cudaMemcpyToSymbol(c_mu, muf.data(), n * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_dollars, dolf.data(), n * sizeof(float)));
    CK(cudaMemcpyToSymbol(c_book, book.data(), m * sizeof(Position)));
    CK(cudaMemcpyToSymbol(c_fast, fast.data(), m * sizeof(PosFast)));

    cublasHandle_t cb; CB(cublasCreate(&cb));
    cusolverDnHandle_t cs; CS(cusolverDnCreate(&cs));
    curandGenerator_t gen; CR(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10));
    CR(curandSetPseudoRandomGeneratorSeed(gen, 777ULL));

    float *d_L, *d_Z, *d_X, *d_pnl; Position* d_book; int* d_info;
    std::vector<float> covf(cov.begin(), cov.end());
    CK(cudaMalloc(&d_L, n * n * sizeof(float)));
    CK(cudaMalloc(&d_Z, (size_t)n * N * sizeof(float)));
    CK(cudaMalloc(&d_X, (size_t)n * N * sizeof(float)));
    CK(cudaMalloc(&d_pnl, (size_t)N * sizeof(float)));
    CK(cudaMalloc(&d_book, m * sizeof(Position)));
    CK(cudaMalloc(&d_info, sizeof(int)));
    CK(cudaMemcpy(d_book, book.data(), m * sizeof(Position), cudaMemcpyHostToDevice));

    cudaEvent_t e[6]; for (auto& x : e) CK(cudaEventCreate(&x));
    std::vector<float> t_chol, t_rng, t_gemm, t_reval, t_sort, t_total;
    float var99 = 0, es975 = 0, mean_pnl = 0;
    const float one = 1.f;
    for (int rep = -1; rep < reps; ++rep) {
        CK(cudaMemcpy(d_L, covf.data(), n * n * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaEventRecord(e[0]));
        int lwork; CS(cusolverDnSpotrf_bufferSize(cs, CUBLAS_FILL_MODE_LOWER, n, d_L, n, &lwork));
        float* d_work; CK(cudaMalloc(&d_work, lwork * sizeof(float)));
        CS(cusolverDnSpotrf(cs, CUBLAS_FILL_MODE_LOWER, n, d_L, n, d_work, lwork, d_info));
        CK(cudaEventRecord(e[1]));
        CR(curandGenerateNormal(gen, d_Z, (size_t)n * N, 0.f, 1.f));
        CK(cudaEventRecord(e[2]));
        // X = L * Z with L lower-triangular: STRMM (out-of-place) ignores the untouched upper triangle.
        CB(cublasStrmm(cb, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                       n, N, &one, d_L, n, d_Z, n, d_X, n));
        CK(cudaEventRecord(e[3]));
        int blk = 256, grd = (N + blk - 1) / blk;
        if (ver == 0) k_reval_global<<<grd, blk>>>(d_X, N, n, d_book, m, S0, r, q, d_pnl);
        else if (ver == 1) k_reval_const<<<grd, blk>>>(d_X, N, n, m, S0, r, q, d_pnl);
        else k_reval_fast<<<grd, blk>>>(d_X, N, n, m, S0, d_pnl);
        CK(cudaGetLastError());
        CK(cudaEventRecord(e[4]));
        thrust::device_ptr<float> p(d_pnl);
        thrust::sort(p, p + N);
        int k99 = (int)(0.01 * N), k975 = (int)(0.025 * N);
        float v; CK(cudaMemcpy(&v, d_pnl + k99, sizeof(float), cudaMemcpyDeviceToHost));
        float tail = thrust::reduce(p, p + k975, 0.f);
        mean_pnl = thrust::reduce(p, p + N, 0.0f) / N;
        CK(cudaEventRecord(e[5])); CK(cudaEventSynchronize(e[5]));
        var99 = -v; es975 = -tail / k975;
        cudaFree(d_work);
        if (rep >= 0) {
            float t; auto el = [&](int a, int b) { CK(cudaEventElapsedTime(&t, e[a], e[b])); return t; };
            t_chol.push_back(el(0, 1)); t_rng.push_back(el(1, 2)); t_gemm.push_back(el(2, 3));
            t_reval.push_back(el(3, 4)); t_sort.push_back(el(4, 5)); t_total.push_back(el(0, 5));
        }
    }
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };

    // ---- validation dumps (last rep's draws) ----
    int sample = std::min(N, 200000);
    std::vector<float> X((size_t)n * sample);
    CK(cudaMemcpy(X.data(), d_X, X.size() * sizeof(float), cudaMemcpyDeviceToHost));
    // sample covariance of simulated returns vs input covariance
    double max_rel_diag = 0, num = 0, den = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int k = 0; k < sample; ++k) s += (double)X[(size_t)k * n + i] * X[(size_t)k * n + j];
            s /= sample;
            num += (s - cov[i * n + j]) * (s - cov[i * n + j]); den += cov[i * n + j] * cov[i * n + j];
            if (i == j) max_rel_diag = std::max(max_rel_diag, fabs(s / cov[i * n + i] - 1));
        }
    // Re-run the revaluation on the first 5000 scenarios unsorted and dump (returns, P&L) for an exact
    // double-precision CPU replay in Python.
    int chk = std::min(N, 5000);
    if (ver == 0) k_reval_global<<<(chk + 255) / 256, 256>>>(d_X, chk, n, d_book, m, S0, r, q, d_pnl);
    else if (ver == 1) k_reval_const<<<(chk + 255) / 256, 256>>>(d_X, chk, n, m, S0, r, q, d_pnl);
    else k_reval_fast<<<(chk + 255) / 256, 256>>>(d_X, chk, n, m, S0, d_pnl);
    std::vector<float> pc(chk);
    CK(cudaMemcpy(pc.data(), d_pnl, chk * sizeof(float), cudaMemcpyDeviceToHost));
    FILE* f = fopen((outp + "_check.csv").c_str(), "w");
    for (int s = 0; s < chk; ++s) {
        for (int i = 0; i < n; ++i) fprintf(f, "%.9g,", X[(size_t)s * n + i]);
        fprintf(f, "%.9g\n", pc[s]);
    }
    fclose(f);

    double evals = (double)N * m;
    FILE* j = fopen((outp + ".json").c_str(), "w");
    fprintf(j, "{\"reval_version\":%d,\"scenarios\":%d,\"assets\":%d,\"book_positions\":%d,"
               "\"var99_usd\":%.2f,\"es975_usd\":%.2f,\"mean_pnl_usd\":%.2f,"
               "\"ms\":{\"cholesky\":%.4f,\"rng\":%.4f,\"trmm\":%.4f,\"reval\":%.4f,\"sort_tail\":%.4f,\"total\":%.4f},"
               "\"option_revals_per_s\":%.6e,\"cov_check\":{\"sample\":%d,\"frobenius_rel_err\":%.5f,"
               "\"max_diag_rel_err\":%.5f}}\n",
            ver, N, n, m, var99, es975, mean_pnl, med(t_chol), med(t_rng), med(t_gemm), med(t_reval), med(t_sort),
            med(t_total), evals / (med(t_reval) * 1e-3), sample, sqrt(num / den), max_rel_diag);
    fclose(j);
    printf("VaR99 %.0f  ES97.5 %.0f  reval %.3f ms  total %.3f ms\n", var99, es975, med(t_reval), med(t_total));
    return 0;
}
