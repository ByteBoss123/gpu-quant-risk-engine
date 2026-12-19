// OpenMP CPU drivers for the strategy sweep and the portfolio optimizer (same math as quant_gpu.cu via bt_core.h).
// Usage: quant_cpu backtest <bt_dir> <out.csv>
//        quant_cpu portfolio <po_dir> <out_weights.bin> <iters>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "bt_core.h"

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

static void fista_cpu(const double* S, const double* mu, double lam, double lip, int n, double cap, int iters,
                      double* w) {
    double x[MAXA], y[MAXA], xn[MAXA], g[MAXA], v[MAXA], t = 1.0;
    for (int i = 0; i < n; ++i) x[i] = y[i] = 1.0 / n;
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < n; ++i) {
            double s = 0; for (int j = 0; j < n; ++j) s += S[i * n + j] * y[j];
            g[i] = 2.0 * s - lam * mu[i]; v[i] = y[i] - g[i] / lip;
        }
        project_capped_simplex(v, xn, n, cap);
        double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        for (int i = 0; i < n; ++i) { y[i] = xn[i] + (t - 1.0) / tn * (xn[i] - x[i]); x[i] = xn[i]; }
        t = tn;
    }
    for (int i = 0; i < n; ++i) w[i] = x[i];
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: quant_cpu backtest|portfolio ...\n"); return 1; }
    std::string mode = argv[1], dir = argv[2];
    if (mode == "backtest") {
        auto m = meta(dir + "/meta.txt", 5);  // D A t0 split ncombo
        int D = m[0], A = m[1], t0 = m[2], split = m[3], NC = m[4];
        auto R = load<float>(dir + "/returns.bin", (size_t)D * A);
        auto P = load<float>(dir + "/prefix.bin", (size_t)(D + 1) * A);
        std::vector<BtStats> out(NC);
        double t = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c); out[i] = run_backtest(c, R.data(), P.data(), D, A, t0, split, 5.f); }
        double sec = omp_get_wtime() - t;
        FILE* f = fopen(argv[3], "w");
        fprintf(f, "idx,L,skip,H,k,dir,is_sharpe,oos_sharpe,oos_ann_ret,oos_maxdd,avg_turnover\n");
        for (int i = 0; i < NC; ++i) { Combo c; combo_from_index(i, c);
            fprintf(f, "%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", i, c.L, c.skip, c.H, c.k, c.dir, out[i].is_sharpe,
                    out[i].oos_sharpe, out[i].oos_ann_ret, out[i].oos_maxdd, out[i].avg_turnover); }
        fclose(f);
        printf("{\"engine\":\"cpu_openmp\",\"mode\":\"backtest\",\"threads\":%d,\"combos\":%d,\"days\":%d,\"assets\":%d,\"seconds\":%.4f}\n",
               omp_get_max_threads(), NC, D, A, sec);
    } else {
        auto m = meta(dir + "/meta.txt", 3);  // NP n iters_default
        int NP = m[0], n = m[1], iters = argc > 4 ? atoi(argv[4]) : m[2];
        auto S = load<double>(dir + "/cov.bin", (size_t)NP * n * n);
        auto mu = load<double>(dir + "/mu.bin", (size_t)NP * n);
        auto lam = load<double>(dir + "/lam.bin", NP);
        auto lip = load<double>(dir + "/lip.bin", NP);
        std::vector<double> W((size_t)NP * n);
        double t = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (int p = 0; p < NP; ++p) fista_cpu(&S[(size_t)p * n * n], &mu[(size_t)p * n], lam[p], lip[p], n, 0.2, iters, &W[(size_t)p * n]);
        double sec = omp_get_wtime() - t;
        FILE* f = fopen(argv[3], "wb"); fwrite(W.data(), sizeof(double), W.size(), f); fclose(f);
        printf("{\"engine\":\"cpu_openmp\",\"mode\":\"portfolio\",\"threads\":%d,\"problems\":%d,\"assets\":%d,\"iters\":%d,\"seconds\":%.4f}\n",
               omp_get_max_threads(), NP, n, iters, sec);
    }
    return 0;
}
