// Shared host/device core for (1) the systematic-strategy parameter sweep and (2) the long-only mean-variance
// portfolio optimizer. The same functions run in the OpenMP CPU drivers and inside the CUDA kernels, so CPU and
// GPU results are directly comparable.
#pragma once
#include <math.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr int MAXA = 32;  // max assets (one warp lane per asset in the optimizer kernel)

// ---------------- (1) cross-sectional momentum / reversal backtest ----------------
// Strategy, decided after the close of day t using only returns up to t (no look-ahead):
//   score_a = sum of log returns over [t-skip-L+1, t-skip]
//   dir=+1 (momentum): long the k highest scores, short the k lowest; dir=-1 (reversal): the opposite
//   dollar-neutral, gross exposure 1 (each leg 0.5/k), rebalanced every H days, held at constant weights between
//   rebalances (weight drift ignored), cost_bps charged on one-way turnover at each rebalance.
// Returns stats on the in-sample [t0, split) and out-of-sample [split, D) daily return series.
struct Combo { int L, skip, H, k, dir; };
struct BtStats { float is_sharpe, oos_sharpe, oos_ann_ret, oos_maxdd, avg_turnover; };

HD inline void combo_from_index(int idx, Combo& c) {
    // grid: L = 5..250 step 5 (50) x skip {0,5,21} x H {1,5,10,21} x k 1..10 x dir {+1,-1} = 12,000 combos
    const int skips[3] = {0, 5, 21}, Hs[4] = {1, 5, 10, 21};
    c.dir = (idx % 2) ? -1 : 1; idx /= 2;
    c.k = idx % 10 + 1; idx /= 10;
    c.H = Hs[idx % 4]; idx /= 4;
    c.skip = skips[idx % 3]; idx /= 3;
    c.L = (idx % 50 + 1) * 5;
}

HD inline BtStats run_backtest(const Combo& c, const float* __restrict__ R, const float* __restrict__ P,
                               int D, int A, int t0, int split, float cost_bps) {
    float w[MAXA];
    for (int a = 0; a < A; ++a) w[a] = 0.f;
    double is_s = 0, is_ss = 0, oos_s = 0, oos_ss = 0, turn = 0; int is_n = 0, oos_n = 0, nreb = 0;
    double eq = 1.0, peak = 1.0, maxdd = 0.0;
    const float leg = 0.5f / c.k, cost = cost_bps * 1e-4f;
    for (int t = t0; t < D - 1; ++t) {
        float tc = 0.f;
        if ((t - t0) % c.H == 0) {
            float sc[MAXA];
            const float* hi = P + (size_t)(t - c.skip + 1) * A;
            const float* lo = P + (size_t)(t - c.skip - c.L + 1) * A;
            for (int a = 0; a < A; ++a) sc[a] = (hi[a] - lo[a]) * c.dir;
            float tv = 0.f;
            for (int a = 0; a < A; ++a) {
                int rank = 0;  // number of assets strictly ahead (ties broken by index)
                for (int b = 0; b < A; ++b) rank += (sc[b] > sc[a]) || (sc[b] == sc[a] && b < a);
                float nw = rank < c.k ? leg : (rank >= A - c.k ? -leg : 0.f);
                tv += fabsf(nw - w[a]); w[a] = nw;
            }
            tc = cost * tv; turn += tv; ++nreb;
        }
        const float* r = R + (size_t)(t + 1) * A;
        float pr = -tc;
        for (int a = 0; a < A; ++a) pr += w[a] * r[a];
        if (t + 1 < split) { is_s += pr; is_ss += (double)pr * pr; ++is_n; }
        else {
            oos_s += pr; oos_ss += (double)pr * pr; ++oos_n;
            eq *= 1.0 + pr; peak = eq > peak ? eq : peak;
            double dd = 1.0 - eq / peak; maxdd = dd > maxdd ? dd : maxdd;
        }
    }
    BtStats s;
    double im = is_s / is_n, iv = is_ss / is_n - im * im, om = oos_s / oos_n, ov = oos_ss / oos_n - om * om;
    s.is_sharpe = (float)(iv > 0 ? im / sqrt(iv) * sqrt(252.0) : 0.0);
    s.oos_sharpe = (float)(ov > 0 ? om / sqrt(ov) * sqrt(252.0) : 0.0);
    s.oos_ann_ret = (float)(om * 252.0);
    s.oos_maxdd = (float)maxdd;
    s.avg_turnover = (float)(nreb ? turn / nreb : 0.0);
    return s;
}

// ---------------- (2) long-only mean-variance portfolio optimization ----------------
// minimize  w' S w - lam * mu' w   subject to  sum(w) = 1,  0 <= w_i <= cap
// solved by FISTA (accelerated projected gradient) with step 1/Lip, Lip = 2 * largest eigenvalue of S.
// Projection onto the capped simplex: find tau with sum clip(v_i - tau, 0, cap) = 1 by bisection.
HD inline void project_capped_simplex(const double* v, double* out, int n, double cap) {
    double lo = -1.0, hi = 1.0;
    for (int i = 0; i < n; ++i) { lo = fmin(lo, v[i] - cap); hi = fmax(hi, v[i]); }
    for (int it = 0; it < 100; ++it) {
        double tau = 0.5 * (lo + hi), s = 0;
        for (int i = 0; i < n; ++i) s += fmin(fmax(v[i] - tau, 0.0), cap);
        if (s > 1.0) lo = tau; else hi = tau;
    }
    double tau = 0.5 * (lo + hi);
    for (int i = 0; i < n; ++i) out[i] = fmin(fmax(v[i] - tau, 0.0), cap);
}
