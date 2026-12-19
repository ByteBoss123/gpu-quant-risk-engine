// Multithreaded C++ CPU baseline: same estimators and accumulators as the GPU kernels (common.h),
// double precision, xoshiro256** + Marsaglia polar normals, one std::thread per hardware core.
// Usage: cpu_asian <options.csv> <paths> <steps> <n_options|-1> <threads|0=all> <out.csv>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>
#include "common.h"

struct Xoshiro256 {
    uint64_t s[4];
    static uint64_t splitmix(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    explicit Xoshiro256(uint64_t seed) { for (auto& v : s) v = splitmix(seed); }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline double uniform() { return (next() >> 11) * 0x1.0p-53; }
    bool has_spare = false; double spare = 0;
    inline double normal() {  // Marsaglia polar method
        if (has_spare) { has_spare = false; return spare; }
        double u, v, s2;
        do { u = 2 * uniform() - 1; v = 2 * uniform() - 1; s2 = u * u + v * v; } while (s2 >= 1 || s2 == 0);
        double m = std::sqrt(-2.0 * std::log(s2) / s2);
        spare = v * m; has_spare = true;
        return u * m;
    }
};

static void price_option(const OptionSpec& o, int paths, int steps, uint64_t seed, double* acc) {
    Xoshiro256 rng(seed);
    double dt = o.T / steps, drift = (o.r - o.q - 0.5 * o.sigma * o.sigma) * dt, vol = o.sigma * std::sqrt(dt);
    double lnS = std::log((double)o.S), K = o.K;
    auto pay = [&](double x) { return o.is_call ? std::max(x - K, 0.0) : std::max(K - x, 0.0); };
    for (int k = 0; k < NACC; ++k) acc[k] = 0;
    for (int p = 0; p < paths; ++p) {
        double x = lnS, sumS = 0, sumLn = 0;
        for (int j = 0; j < steps; ++j) { x += drift + vol * rng.normal(); sumS += std::exp(x); sumLn += x; }
        double pE = pay(std::exp(x)), pA = pay(sumS / steps), pG = pay(std::exp(sumLn / steps));
        acc[0] += pE; acc[1] += pE * pE; acc[2] += pA; acc[3] += pG;
        acc[4] += pA * pA; acc[5] += pG * pG; acc[6] += pA * pG;
    }
}

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s options.csv paths steps n_options threads out.csv\n", argv[0]); return 1; }
    int paths = atoi(argv[2]), steps = atoi(argv[3]), nopt = atoi(argv[4]), nth = atoi(argv[5]);
    if (nth <= 0) nth = (int)std::thread::hardware_concurrency();
    auto opts = load_options(argv[1], nopt);
    int n = (int)opts.size();
    std::vector<double> acc((size_t)n * NACC);
    auto t0 = std::chrono::high_resolution_clock::now();
    // Parallelize over (option, path-chunk) work items so a small option count still fills every core.
    const int chunks = std::max(1, nth);
    std::vector<double> part((size_t)n * chunks * NACC, 0.0);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; ++t)
        th.emplace_back([&, t]() {
            for (int w = t; w < n * chunks; w += nth) {
                int i = w / chunks, c = w % chunks;
                int p0 = (int)((long long)paths * c / chunks), p1 = (int)((long long)paths * (c + 1) / chunks);
                price_option(opts[i], p1 - p0, steps, 1000003ULL * w + 17, &part[(size_t)w * NACC]);
            }
        });
    for (auto& x : th) x.join();
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < chunks; ++c)
            for (int k = 0; k < NACC; ++k) acc[(size_t)i * NACC + k] += part[((size_t)i * chunks + c) * NACC + k];
    double s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    FILE* f = fopen(argv[6], "w");
    fprintf(f, "idx,S,K,T,sigma,is_call,euro,euro_se,bs_exact,asian,asian_se,asian_cv,asian_cv_se,geo_mc,geo_exact\n");
    for (int i = 0; i < n; ++i) {
        McResult r = finalize(opts[i], &acc[(size_t)i * NACC], paths, steps);
        fprintf(f, "%d,%.4f,%.2f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, opts[i].S,
                opts[i].K, opts[i].T, opts[i].sigma, opts[i].is_call, r.euro, r.euro_se, r.bs_exact, r.asian,
                r.asian_se, r.asian_cv, r.asian_cv_se, r.geo_mc, r.geo_exact);
    }
    fclose(f);
    printf("{\"engine\":\"cpu\",\"threads\":%d,\"options\":%d,\"paths\":%d,\"steps\":%d,\"seconds\":%.4f,"
           "\"path_steps_per_s\":%.6e}\n", nth, n, paths, steps, s, (double)n * paths * steps / s);
    return 0;
}
