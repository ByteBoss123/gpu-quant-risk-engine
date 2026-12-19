// Shared host/device math: Black-Scholes, discrete geometric Asian closed form, option I/O.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

struct OptionSpec {
    float S, K, T, r, q, sigma;
    int is_call;
};

// Number of per-option accumulators produced by every Monte Carlo engine (GPU and CPU):
// 0 sum(E)  1 sum(E^2)   E = European payoff on S_T
// 2 sum(A)  3 sum(G)     A = arithmetic-average Asian payoff, G = geometric-average Asian payoff
// 4 sum(A^2) 5 sum(G^2) 6 sum(A*G)
constexpr int NACC = 7;

HD inline double norm_cdf(double x) { return 0.5 * erfc(-x * 0.70710678118654752440); }

HD inline double bs_price(double S, double K, double T, double r, double q, double sig, int is_call) {
    double sT = sig * sqrt(T);
    double d1 = (log(S / K) + (r - q + 0.5 * sig * sig) * T) / sT;
    double d2 = d1 - sT;
    if (is_call) return S * exp(-q * T) * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2);
    return K * exp(-r * T) * norm_cdf(-d2) - S * exp(-q * T) * norm_cdf(-d1);
}

// Exact price of a discretely monitored geometric-average Asian option with n equally spaced
// fixings at t_j = j*T/n, j = 1..n (Kemna-Vorst style, discrete monitoring).
// Returns the UNDISCOUNTED expected payoff when undiscounted = true (used as control-variate mean).
HD inline double geo_asian_price(double S, double K, double T, double r, double q, double sig,
                                 int n, int is_call, bool undiscounted = false) {
    double mu = log(S) + (r - q - 0.5 * sig * sig) * T * (n + 1.0) / (2.0 * n);
    double v2 = sig * sig * T * (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * (double)n);
    double v = sqrt(v2);
    double d2 = (mu - log(K)) / v;
    double d1 = d2 + v;
    double fwd = exp(mu + 0.5 * v2);
    double und = is_call ? fwd * norm_cdf(d1) - K * norm_cdf(d2)
                         : K * norm_cdf(-d2) - fwd * norm_cdf(-d1);
    return undiscounted ? und : exp(-r * T) * und;
}

inline std::vector<OptionSpec> load_options(const std::string& path, int max_n = -1) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    std::string line;
    std::getline(f, line);  // header: S,K,T,r,q,sigma,is_call
    std::vector<OptionSpec> v;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        OptionSpec o; char c;
        ss >> o.S >> c >> o.K >> c >> o.T >> c >> o.r >> c >> o.q >> c >> o.sigma >> c >> o.is_call;
        v.push_back(o);
        if (max_n > 0 && (int)v.size() >= max_n) break;
    }
    return v;
}

struct McResult {
    double euro, euro_se, asian, asian_se, asian_cv, asian_cv_se, geo_mc, geo_exact, bs_exact;
};

// Turn raw accumulators into prices, standard errors and the control-variate estimate.
inline McResult finalize(const OptionSpec& o, const double* acc, double n, int steps) {
    McResult r;
    double disc = exp(-(double)o.r * o.T);
    double mE = acc[0] / n, vE = acc[1] / n - mE * mE;
    double mA = acc[2] / n, mG = acc[3] / n;
    double vA = acc[4] / n - mA * mA, vG = acc[5] / n - mG * mG, cAG = acc[6] / n - mA * mG;
    double gExactU = geo_asian_price(o.S, o.K, o.T, o.r, o.q, o.sigma, steps, o.is_call, true);
    double beta = vG > 1e-14 ? cAG / vG : 0.0;
    r.euro = disc * mE;
    r.euro_se = disc * sqrt(fmax(vE, 0.0) / n);
    r.asian = disc * mA;
    r.asian_se = disc * sqrt(fmax(vA, 0.0) / n);
    r.asian_cv = disc * (mA - beta * (mG - gExactU));
    r.asian_cv_se = disc * sqrt(fmax(vA - beta * cAG, 0.0) / n);
    r.geo_mc = disc * mG;
    r.geo_exact = disc * gExactU;
    r.bs_exact = bs_price(o.S, o.K, o.T, o.r, o.q, o.sigma, o.is_call);
    return r;
}
