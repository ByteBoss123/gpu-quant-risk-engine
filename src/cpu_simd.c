/* Plain C11 CPU Monte Carlo engine: the same European + discrete Asian estimators as the CUDA kernels,
 * written for a CPU-architecture optimization ladder (float32, so it is a like-for-like baseline for the GPU):
 *   build "scalar":  -O3 -fno-tree-vectorize            (one lane, one core)
 *   build "simd":    -O3 -march=native -ffast-math -fopenmp
 *                    paths in structure-of-arrays blocks so the inner loop vectorizes (AVX2, 8 floats/lane,
 *                    glibc libmvec for logf/expf/sinf/cosf); OMP_NUM_THREADS picks 1 core or all cores
 * Random numbers: stateless counter-based nested hash lowbias32(step + lowbias32(path)) + Box-Muller, so every lane computes its own draws
 * with integer SIMD and no shared RNG state.
 * Usage: cpu_simd <options.csv> <paths> <steps> <n_options|-1> <out.csv>                              */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define BLK 1024 /* paths per structure-of-arrays block: 3 x 4 KB float arrays stay in L1 */
#define NACC 7

typedef struct { float S, K, T, r, q, sigma; int is_call; } Opt;

static inline uint32_t lowbias32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}
static double ncdf(double x) { return 0.5 * erfc(-x * 0.70710678118654752440); }
static double bs(const Opt* o) {
    double S = o->S, K = o->K, T = o->T, r = o->r, q = o->q, s = o->sigma, sT = s * sqrt(T);
    double d1 = (log(S / K) + (r - q + 0.5 * s * s) * T) / sT, d2 = d1 - sT;
    return o->is_call ? S * exp(-q * T) * ncdf(d1) - K * exp(-r * T) * ncdf(d2)
                      : K * exp(-r * T) * ncdf(-d2) - S * exp(-q * T) * ncdf(-d1);
}
static double geo_undisc(const Opt* o, int n) {
    double s = o->sigma, T = o->T;
    double mu = log(o->S) + (o->r - o->q - 0.5 * s * s) * T * (n + 1.0) / (2.0 * n);
    double v2 = s * s * T * (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * (double)n), v = sqrt(v2);
    double d2 = (mu - log(o->K)) / v, d1 = d2 + v, f = exp(mu + 0.5 * v2);
    return o->is_call ? f * ncdf(d1) - o->K * ncdf(d2) : o->K * ncdf(-d2) - f * ncdf(-d1);
}

static void price_block(const Opt* o, int steps, uint32_t p0, int nb, double acc[NACC]) {
    float x[BLK], sS[BLK], sL[BLK];
    const float dt = o->T / steps, drift = (o->r - o->q - 0.5f * o->sigma * o->sigma) * dt;
    const float vol = o->sigma * sqrtf(dt), lnS = logf(o->S), K = o->K;
    for (int i = 0; i < nb; ++i) { x[i] = lnS; sS[i] = 0.f; sL[i] = 0.f; }
    for (int j = 0; j < steps; j += 2) {
#pragma omp simd
        for (int i = 0; i < nb; ++i) {
            uint32_t h = lowbias32((uint32_t)j + lowbias32(p0 + (uint32_t)i + 0x2545F491U)); /* nested: no (path,step) aliasing */
            uint32_t g = lowbias32(h ^ 0x68E31DA4U);
            float u1 = (float)(h >> 8) * 5.9604645e-08f + 2.9802322e-08f; /* (0,1) */
            float u2 = (float)(g >> 8) * 5.9604645e-08f;
            float rr = sqrtf(-2.f * logf(u1)), th = 6.2831853f * u2;
            float xi = x[i] + drift + vol * rr * cosf(th);
            float s1 = expf(xi);
            float xj = xi + drift + vol * rr * sinf(th);
            float s2 = expf(xj);
            x[i] = xj; sS[i] += s1 + s2; sL[i] += xi + xj;
        }
    }
    double a[NACC] = {0};
    for (int i = 0; i < nb; ++i) {
        float A = sS[i] / steps, G = expf(sL[i] / steps), E = expf(x[i]);
        float pE = o->is_call ? fmaxf(E - K, 0.f) : fmaxf(K - E, 0.f);
        float pA = o->is_call ? fmaxf(A - K, 0.f) : fmaxf(K - A, 0.f);
        float pG = o->is_call ? fmaxf(G - K, 0.f) : fmaxf(K - G, 0.f);
        a[0] += pE; a[1] += (double)pE * pE; a[2] += pA; a[3] += pG;
        a[4] += (double)pA * pA; a[5] += (double)pG * pG; a[6] += (double)pA * pG;
    }
    for (int k = 0; k < NACC; ++k) acc[k] += a[k];
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s options.csv paths steps n_options out.csv\n", argv[0]); return 1; }
    int paths = atoi(argv[2]), steps = atoi(argv[3]), nmax = atoi(argv[4]);
    if (steps % 2) { fprintf(stderr, "steps must be even\n"); return 1; }
    FILE* f = fopen(argv[1], "r"); char line[512];
    if (!f || !fgets(line, sizeof line, f)) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    int cap = 4096, n = 0; Opt* o = malloc(cap * sizeof(Opt));
    while (fgets(line, sizeof line, f) && (nmax < 0 || n < nmax)) {
        if (n == cap) o = realloc(o, (cap *= 2) * sizeof(Opt));
        if (sscanf(line, "%f,%f,%f,%f,%f,%f,%d", &o[n].S, &o[n].K, &o[n].T, &o[n].r, &o[n].q, &o[n].sigma, &o[n].is_call) == 7) n++;
    }
    fclose(f);
    int nblk = (paths + BLK - 1) / BLK;
    double* acc = calloc((size_t)n * nblk * NACC, sizeof(double));
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    double t0 = omp_get_wtime();
#else
    struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
#endif
#pragma omp parallel for schedule(dynamic, 4)
    for (long w = 0; w < (long)n * nblk; ++w) {
        int i = (int)(w / nblk), b = (int)(w % nblk);
        int nb = (b == nblk - 1) ? paths - b * BLK : BLK;
        price_block(&o[i], steps, (uint32_t)(b * BLK), nb, &acc[(size_t)w * NACC]);
    }
#ifdef _OPENMP
    double sec = omp_get_wtime() - t0;
#else
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double sec = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
#endif
    FILE* g = fopen(argv[5], "w");
    fprintf(g, "idx,S,K,T,sigma,is_call,euro,euro_se,bs_exact,asian,asian_se,asian_cv,asian_cv_se,geo_mc,geo_exact\n");
    for (int i = 0; i < n; ++i) {
        double s[NACC] = {0};
        for (int b = 0; b < nblk; ++b) for (int k = 0; k < NACC; ++k) s[k] += acc[((size_t)i * nblk + b) * NACC + k];
        double N = paths, disc = exp(-(double)o[i].r * o[i].T);
        double mE = s[0] / N, vE = s[1] / N - mE * mE, mA = s[2] / N, mG = s[3] / N;
        double vA = s[4] / N - mA * mA, vG = s[5] / N - mG * mG, cAG = s[6] / N - mA * mG;
        double gu = geo_undisc(&o[i], steps), beta = vG > 1e-14 ? cAG / vG : 0.0;
        fprintf(g, "%d,%.4f,%.2f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, o[i].S, o[i].K, o[i].T,
                o[i].sigma, o[i].is_call, disc * mE, disc * sqrt(fmax(vE, 0) / N), bs(&o[i]), disc * mA,
                disc * sqrt(fmax(vA, 0) / N), disc * (mA - beta * (mG - gu)), disc * sqrt(fmax(vA - beta * cAG, 0) / N),
                disc * mG, disc * gu);
    }
    fclose(g);
    printf("{\"engine\":\"cpu_c\",\"threads\":%d,\"options\":%d,\"paths\":%d,\"steps\":%d,\"seconds\":%.4f,"
           "\"path_steps_per_s\":%.6e}\n", threads, n, paths, steps, sec, (double)n * paths * steps / sec);
    return 0;
}
