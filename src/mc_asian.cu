// GPU Monte Carlo pricer for European + discretely monitored Asian options on a real SPY chain.
// Five kernel versions form an optimization ladder; every version computes the SAME estimators
// (European, arithmetic Asian, geometric Asian + control-variate moments), so timings compare like for like.
//
//   v0  pre-generated normals, path-major layout (uncoalesced), one double atomicAdd per thread per moment
//   v1  pre-generated normals, step-major layout (coalesced loads), same per-thread atomics
//   v2  v1 + warp-shuffle/shared-memory block reduction (one atomic per block per moment)
//   v3  v2 but normals generated in-register with cuRAND Philox4x32-10 (no 64 MB normals buffer)
//   v4  v3 + antithetic variates (half the RNG work per path) + fast-math intrinsics (__expf)
//
// Usage: mc_asian <options.csv> <version 0-4> <paths> <steps> <n_options|-1> <reps> <out.csv> [n_gpus]
#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include "common.h"

#define CK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); exit(1);} } while (0)
#define CR(x) do { curandStatus_t err_ = (x); if (err_ != CURAND_STATUS_SUCCESS) { \
    fprintf(stderr, "cuRAND %d at %s:%d\n", (int)err_, __FILE__, __LINE__); exit(1);} } while (0)

constexpr int BLOCK = 256;
constexpr unsigned long long SEED = 20261219ULL;

struct PathConsts { float lnS, drift, vol, K; int call; };

__device__ __forceinline__ PathConsts make_consts(const OptionSpec& o, int steps) {
    PathConsts c;
    float dt = o.T / steps;
    c.lnS = logf(o.S);
    c.drift = (o.r - o.q - 0.5f * o.sigma * o.sigma) * dt;
    c.vol = o.sigma * sqrtf(dt);
    c.K = o.K; c.call = o.is_call;
    return c;
}

__device__ __forceinline__ float payoff(float x, float K, int call) {
    return call ? fmaxf(x - K, 0.f) : fmaxf(K - x, 0.f);
}

// Per-path statistics -> the 7 moment values (float), see NACC in common.h.
__device__ __forceinline__ void path_moments(float sT, float sumS, float sumLn, int steps,
                                             const PathConsts& c, float m[NACC], bool fast) {
    float A = sumS / steps;
    float G = fast ? __expf(sumLn / steps) : expf(sumLn / steps);
    float pE = payoff(sT, c.K, c.call), pA = payoff(A, c.K, c.call), pG = payoff(G, c.K, c.call);
    m[0] = pE; m[1] = pE * pE; m[2] = pA; m[3] = pG; m[4] = pA * pA; m[5] = pG * pG; m[6] = pA * pG;
}

// Block-wide sum of NACC doubles: warp shuffle, then first warp reduces the per-warp partials.
__device__ __forceinline__ void block_reduce_atomic(double v[NACC], double* out) {
    __shared__ double sh[NACC][BLOCK / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NACC; ++k)
        for (int off = 16; off > 0; off >>= 1) v[k] += __shfl_down_sync(0xffffffff, v[k], off);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < NACC; ++k) sh[k][warp] = v[k];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < NACC; ++k) {
            double x = lane < BLOCK / 32 ? sh[k][lane] : 0.0;
            for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffff, x, off);
            if (lane == 0) atomicAdd(&out[k], x);
        }
    }
}

// v0 / v1: one path per thread, per-thread atomics. STEP_MAJOR selects the normals layout.
template <bool STEP_MAJOR>
__global__ void k_pregen_atomic(const OptionSpec* opts, const float* Z, int paths, int steps, double* acc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int oi = blockIdx.y;
    if (p >= paths) return;
    PathConsts c = make_consts(opts[oi], steps);
    float x = c.lnS, sumS = 0.f, sumLn = 0.f;
    for (int j = 0; j < steps; ++j) {
        float z = STEP_MAJOR ? Z[(size_t)j * paths + p] : Z[(size_t)p * steps + j];
        x += c.drift + c.vol * z;
        sumS += expf(x); sumLn += x;
    }
    float m[NACC];
    path_moments(expf(x), sumS, sumLn, steps, c, m, false);
#pragma unroll
    for (int k = 0; k < NACC; ++k) atomicAdd(&acc[oi * NACC + k], (double)m[k]);
}

// v2: coalesced normals + block reduction.
__global__ void k_pregen_reduce(const OptionSpec* opts, const float* Z, int paths, int steps, double* acc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int oi = blockIdx.y;
    PathConsts c = make_consts(opts[oi], steps);
    double v[NACC] = {0};
    if (p < paths) {
        float x = c.lnS, sumS = 0.f, sumLn = 0.f;
        for (int j = 0; j < steps; ++j) {
            x += c.drift + c.vol * Z[(size_t)j * paths + p];
            sumS += expf(x); sumLn += x;
        }
        float m[NACC];
        path_moments(expf(x), sumS, sumLn, steps, c, m, false);
#pragma unroll
        for (int k = 0; k < NACC; ++k) v[k] = m[k];
    }
    block_reduce_atomic(v, &acc[oi * NACC]);
}

// v3: fused Philox RNG. Path id is the Philox subsequence, so every option sees the same
// random numbers (common random numbers across the chain).
__global__ void k_philox(const OptionSpec* opts, int paths, int steps, double* acc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int oi = blockIdx.y;
    PathConsts c = make_consts(opts[oi], steps);
    double v[NACC] = {0};
    if (p < paths) {
        curandStatePhilox4_32_10_t st;
        curand_init(SEED, p, 0, &st);
        float x = c.lnS, sumS = 0.f, sumLn = 0.f;
        for (int j = 0; j < steps; j += 4) {
            float4 z = curand_normal4(&st);
            x += c.drift + c.vol * z.x; sumS += expf(x); sumLn += x;
            x += c.drift + c.vol * z.y; sumS += expf(x); sumLn += x;
            x += c.drift + c.vol * z.z; sumS += expf(x); sumLn += x;
            x += c.drift + c.vol * z.w; sumS += expf(x); sumLn += x;
        }
        float m[NACC];
        path_moments(expf(x), sumS, sumLn, steps, c, m, false);
#pragma unroll
        for (int k = 0; k < NACC; ++k) v[k] = m[k];
    }
    block_reduce_atomic(v, &acc[oi * NACC]);
}

// v4: antithetic pairs (z, -z) share one Philox draw; each thread emits the pair-average as one sample.
// paths counts simulated paths, so a launch uses paths/2 threads.
__global__ void k_philox_antithetic(const OptionSpec* opts, int pairs, int steps, double* acc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int oi = blockIdx.y;
    PathConsts c = make_consts(opts[oi], steps);
    double v[NACC] = {0};
    if (p < pairs) {
        curandStatePhilox4_32_10_t st;
        curand_init(SEED, p, 0, &st);
        float xa = c.lnS, xb = c.lnS, sa = 0.f, sb = 0.f, la = 0.f, lb = 0.f;
        for (int j = 0; j < steps; j += 4) {
            float4 z = curand_normal4(&st);
            float zz[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float dz = c.vol * zz[u];
                xa += c.drift + dz; xb += c.drift - dz;
                sa += __expf(xa); sb += __expf(xb); la += xa; lb += xb;
            }
        }
        float ma[NACC], mb[NACC];
        path_moments(__expf(xa), sa, la, steps, c, ma, true);
        path_moments(__expf(xb), sb, lb, steps, c, mb, true);
        // Sample = average of the antithetic pair. Second moments must be of the pair-average.
        float e = 0.5f * (ma[0] + mb[0]), a = 0.5f * (ma[2] + mb[2]), g = 0.5f * (ma[3] + mb[3]);
        v[0] = e; v[1] = (double)e * e; v[2] = a; v[3] = g;
        v[4] = (double)a * a; v[5] = (double)g * g; v[6] = (double)a * g;
    }
    block_reduce_atomic(v, &acc[oi * NACC]);
}

// Run one version on one device for options [o0, o1). Returns per-rep kernel times in ms.
struct RunOut { std::vector<float> ms; float gen_ms = 0.f; double samples = 0; };

RunOut run_on_device(int dev, int version, const std::vector<OptionSpec>& all, int o0, int o1,
                     int paths, int steps, int reps, std::vector<double>& acc_host) {
    CK(cudaSetDevice(dev));
    int n = o1 - o0;
    RunOut out;
    if (n <= 0) return out;
    OptionSpec* d_opts; double* d_acc; float* d_Z = nullptr;
    CK(cudaMalloc(&d_opts, n * sizeof(OptionSpec)));
    CK(cudaMemcpy(d_opts, all.data() + o0, n * sizeof(OptionSpec), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_acc, (size_t)n * NACC * sizeof(double)));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

    if (version <= 2) {  // pre-generate normals once (same numbers reused by every option)
        CK(cudaMalloc(&d_Z, (size_t)paths * steps * sizeof(float)));
        curandGenerator_t g;
        CR(curandCreateGenerator(&g, CURAND_RNG_PSEUDO_PHILOX4_32_10));
        CR(curandSetPseudoRandomGeneratorSeed(g, SEED));
        CK(cudaEventRecord(a));
        CR(curandGenerateNormal(g, d_Z, (size_t)paths * steps, 0.f, 1.f));
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&out.gen_ms, a, b));
        CR(curandDestroyGenerator(g));
    }
    int threads_needed = version == 4 ? paths / 2 : paths;
    dim3 grid((threads_needed + BLOCK - 1) / BLOCK, 1, 1);
    out.samples = threads_needed;

    // grid.y is capped at 65535, so launch option chunks.
    auto launch = [&]() {
        for (int c0 = 0; c0 < n; c0 += 65535) {
            int cn = std::min(65535, n - c0);
            grid.y = cn;
            const OptionSpec* op = d_opts + c0; double* ac = d_acc + (size_t)c0 * NACC;
            switch (version) {
                case 0: k_pregen_atomic<false><<<grid, BLOCK>>>(op, d_Z, paths, steps, ac); break;
                case 1: k_pregen_atomic<true><<<grid, BLOCK>>>(op, d_Z, paths, steps, ac); break;
                case 2: k_pregen_reduce<<<grid, BLOCK>>>(op, d_Z, paths, steps, ac); break;
                case 3: k_philox<<<grid, BLOCK>>>(op, paths, steps, ac); break;
                case 4: k_philox_antithetic<<<grid, BLOCK>>>(op, paths / 2, steps, ac); break;
            }
        }
        CK(cudaGetLastError());
    };
    for (int r = -1; r < reps; ++r) {  // r = -1 is an untimed warm-up
        CK(cudaMemset(d_acc, 0, (size_t)n * NACC * sizeof(double)));
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (r >= 0) out.ms.push_back(ms);
    }
    CK(cudaMemcpy(acc_host.data() + (size_t)o0 * NACC, d_acc, (size_t)n * NACC * sizeof(double),
                  cudaMemcpyDeviceToHost));
    cudaFree(d_opts); cudaFree(d_acc); if (d_Z) cudaFree(d_Z);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s options.csv version paths steps n_options reps out.csv [n_gpus]\n", argv[0]);
        return 1;
    }
    std::string in = argv[1], outp = argv[7];
    int version = atoi(argv[2]), paths = atoi(argv[3]), steps = atoi(argv[4]);
    int nopt = atoi(argv[5]), reps = atoi(argv[6]);
    int ngpu = argc > 8 ? atoi(argv[8]) : 1;
    if (steps % 4 != 0 || paths % (2 * BLOCK) != 0) { fprintf(stderr, "steps%%4 and paths%%512 must be 0\n"); return 1; }
    int avail; CK(cudaGetDeviceCount(&avail));
    ngpu = std::max(1, std::min(ngpu, avail));
    if (ngpu > 1 && version < 3) { fprintf(stderr, "multi-GPU only for v3/v4\n"); return 1; }

    auto opts = load_options(in, nopt);
    int n = (int)opts.size();
    std::vector<double> acc((size_t)n * NACC, 0.0);

    // Split options evenly across GPUs; each device runs on its own host thread.
    std::vector<RunOut> outs(ngpu);
    std::vector<std::thread> th;
    auto wall0 = std::chrono::high_resolution_clock::now();
    for (int d = 0; d < ngpu; ++d) {
        int o0 = (int)((long long)n * d / ngpu), o1 = (int)((long long)n * (d + 1) / ngpu);
        th.emplace_back([&, d, o0, o1]() {
            outs[d] = run_on_device(d, version, opts, o0, o1, paths, steps, reps, acc);
        });
    }
    for (auto& t : th) t.join();
    double wall_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - wall0).count();

    // Per rep, the multi-GPU time is the slowest device's time.
    std::vector<float> rep_ms(reps, 0.f);
    for (auto& o : outs) for (int r = 0; r < (int)o.ms.size(); ++r) rep_ms[r] = std::max(rep_ms[r], o.ms[r]);
    std::sort(rep_ms.begin(), rep_ms.end());
    float med = rep_ms[reps / 2];
    double path_steps = (double)n * paths * steps;

    FILE* f = fopen(outp.c_str(), "w");
    fprintf(f, "idx,S,K,T,sigma,is_call,euro,euro_se,bs_exact,asian,asian_se,asian_cv,asian_cv_se,geo_mc,geo_exact\n");
    double samples = outs[0].samples;
    for (int i = 0; i < n; ++i) {
        McResult r = finalize(opts[i], &acc[(size_t)i * NACC], samples, steps);
        fprintf(f, "%d,%.4f,%.2f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, opts[i].S,
                opts[i].K, opts[i].T, opts[i].sigma, opts[i].is_call, r.euro, r.euro_se, r.bs_exact, r.asian,
                r.asian_se, r.asian_cv, r.asian_cv_se, r.geo_mc, r.geo_exact);
    }
    fclose(f);
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    // One JSON line for the notebook to parse.
    printf("{\"version\":%d,\"gpus\":%d,\"device\":\"%s\",\"options\":%d,\"paths\":%d,\"steps\":%d,"
           "\"median_kernel_ms\":%.4f,\"min_kernel_ms\":%.4f,\"rng_pregen_ms\":%.4f,"
           "\"path_steps_per_s\":%.6e,\"wall_s\":%.3f}\n",
           version, ngpu, pr.name, n, paths, steps, med, rep_ms[0], outs[0].gen_ms, path_steps / (med * 1e-3), wall_s);
    return 0;
}
