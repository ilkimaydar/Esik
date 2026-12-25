// near.cpp: second program for paper RUL (the second program). Full scan, no tree. One thread per call.
// answer(): for every query the K nearest usable states, read as tapered mean and as tapered least-squares plane, for several K at once;
//           on demand the nearest state of every past machine (for the vote).
// kth():    distance to the k-th nearest usable state only (for the check).
// "Usable" = states of machines other than the query's own (qu = -1: all).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
using std::vector;
static const double INF = std::numeric_limits<double>::infinity();
struct P { double d; int i; };
static bool less_p(const P& a, const P& b) { return a.d < b.d || (a.d == b.d && a.i < b.i); }

// squared distances of one query to all states; S is stored by columns (D blocks of N numbers)
static void all_d2(const double* S, int64_t N, int D, const double* q, double* d2) {
  std::fill(d2, d2 + N, 0.0);
  for (int j = 0; j < D; ++j) {
    const double* c = S + (int64_t)j * N; const double qj = q[j];
    for (int64_t i = 0; i < N; ++i) { const double e = c[i] - qj; d2[i] += e * e; }
  }
}

// the m smallest usable distances in rising order; bound is a guess from the last query, the answer does not depend on it
static void smallest(const double* d2, int64_t N, int64_t a, int64_t b, int m, double& bound, vector<P>& v) {
  for (int pass = 0; pass < 2; ++pass) {
    const double lim = pass ? INF : bound; v.clear();
    for (int64_t i = 0; i < a; ++i) if (d2[i] <= lim) v.push_back({d2[i], (int)i});
    for (int64_t i = b; i < N; ++i) if (d2[i] <= lim) v.push_back({d2[i], (int)i});
    if ((int)v.size() >= m || pass) break;
  }
  if ((int)v.size() > m) { std::nth_element(v.begin(), v.begin() + (m - 1), v.end(), less_p); v.resize(m); }
  std::sort(v.begin(), v.end(), less_p);
  bound = v.empty() ? INF : v.back().d * 1.3;
}

// solves C x = c for a positive definite C (n x n, row major, destroyed); false if it is not positive definite
static bool chol(vector<double>& C, vector<double>& c, int n) {
  for (int j = 0; j < n; ++j) {
    double s = C[j * n + j]; for (int k = 0; k < j; ++k) s -= C[j * n + k] * C[j * n + k];
    if (!(s > 0)) return false;
    const double l = std::sqrt(s); C[j * n + j] = l;
    for (int i = j + 1; i < n; ++i) { double t = C[i * n + j]; for (int k = 0; k < j; ++k) t -= C[i * n + k] * C[j * n + k]; C[i * n + j] = t / l; }
  }
  for (int i = 0; i < n; ++i) { double t = c[i]; for (int k = 0; k < i; ++k) t -= C[i * n + k] * c[k]; c[i] = t / C[i * n + i]; }
  for (int i = n - 1; i >= 0; --i) { double t = c[i]; for (int k = i + 1; k < n; ++k) t -= C[k * n + i] * c[k]; c[i] = t / C[i * n + i]; }
  return true;
}

extern "C" {
// first[u], first[u+1]: the states of machine u in the library are contiguous
int answer(const double* S, int64_t N, int D, const double* y, const int64_t* first, int U, const double* Q, int64_t M, const int* qu,
           const int* Ks, int nK, double lam, double R, double* mean, double* msd, double* plane, double* psd, double* slope, double* h,
           double* du, double* yu, double* behind, const double* truth) {
  vector<double> d2(N), C(D * D), Cc, c(D), zb(D), Z; vector<P> v; double bound = INF; int last = -2;
  for (int64_t m = 0; m < M; ++m) {
    const double* q = Q + m * D; all_d2(S, N, D, q, d2.data());
    int64_t a = N, b = N; if (qu[m] >= 0) { a = first[qu[m]]; b = first[qu[m] + 1]; }
    if (qu[m] != last) { bound = INF; last = qu[m]; }
    const int64_t usable = N - (b - a);
    if (du) for (int u = 0; u < U; ++u) {
      double best = INF, lab = NAN;
      if (u != qu[m]) for (int64_t i = first[u]; i < first[u + 1]; ++i) if (d2[i] < best) { best = d2[i]; lab = y[i]; }
      du[m * U + u] = std::sqrt(best); yu[m * U + u] = lab;
    }
    if (!nK) continue;
    const int Kmax = (int)std::min<int64_t>(Ks[nK - 1], usable);
    smallest(d2.data(), N, a, b, Kmax, bound, v);
    Z.resize((size_t)Kmax * D);
    for (int i = 0; i < Kmax; ++i) for (int j = 0; j < D; ++j) Z[(size_t)i * D + j] = S[(int64_t)j * N + v[i].i] - q[j];
    for (int kk = 0; kk < nK; ++kk) {
      const int K = std::min(Ks[kk], Kmax); const double h2 = v[K - 1].d; const int64_t o = m * nK + kk;
      h[o] = std::sqrt(h2);
      double W = 0, yb = 0; std::fill(zb.begin(), zb.end(), 0.0); int wo = 0;
      if (h2 > 0) for (int i = 0; i < K; ++i) {
        const double w = 1.0 - v[i].d / h2; if (w <= 0) continue;
        W += w; yb += w * y[v[i].i]; for (int j = 0; j < D; ++j) zb[j] += w * Z[(size_t)i * D + j];
      }
      if (behind) { for (int i = 0; i < K; ++i) wo += y[v[i].i] > truth[m]; behind[o] = (double)wo / K; }
      if (!(W > 0)) {                                            // all members at one distance: plain mean of all of them, ties included
        double s = 0, ss = 0; int64_t n = 0;
        for (int64_t i = 0; i < N; ++i) if ((i < a || i >= b) && d2[i] <= h2) { s += y[i]; ss += y[i] * y[i]; ++n; }
        mean[o] = plane[o] = s / n; msd[o] = std::sqrt(std::max(0.0, ss / n - (s / n) * (s / n))); if (psd) psd[o] = msd[o];
        if (slope) for (int j = 0; j < D; ++j) slope[o * D + j] = 0; continue;
      }
      yb /= W; for (int j = 0; j < D; ++j) zb[j] /= W;
      std::fill(C.begin(), C.end(), 0.0); std::fill(c.begin(), c.end(), 0.0); double syy = 0;
      for (int i = 0; i < K; ++i) {
        const double w = 1.0 - v[i].d / h2; if (w <= 0) continue;
        const double* z = &Z[(size_t)i * D]; const double e = y[v[i].i] - yb; syy += w * e * e;
        for (int j = 0; j < D; ++j) { const double t = w * (z[j] - zb[j]); c[j] += t * e; for (int l = 0; l <= j; ++l) C[j * D + l] += t * (z[l] - zb[l]); }
      }
      mean[o] = yb; msd[o] = std::sqrt(syy / W);
      for (int j = 0; j < D; ++j) { C[j * D + j] += lam * W; for (int l = j + 1; l < D; ++l) C[j * D + l] = C[l * D + j]; }
      Cc = C; vector<double> x = c; for (int j = 0; j < D; ++j) for (int l = 0; l < j; ++l) Cc[j * D + l] = C[j * D + l];
      if (!chol(Cc, x, D)) return -1;
      double b0 = yb; for (int j = 0; j < D; ++j) b0 -= x[j] * zb[j];
      double rs = 0;
      if (psd) for (int i = 0; i < K; ++i) {
        const double w = 1.0 - v[i].d / h2; if (w <= 0) continue;
        double e = y[v[i].i] - b0; for (int j = 0; j < D; ++j) e -= x[j] * Z[(size_t)i * D + j]; rs += w * e * e;
      }
      plane[o] = std::min(R, std::max(0.0, b0)); if (psd) psd[o] = std::sqrt(rs / W);
      if (slope) for (int j = 0; j < D; ++j) slope[o * D + j] = x[j];
    }
  }
  return 0;
}

int kth(const double* S, int64_t N, int D, const int64_t* first, const double* Q, int64_t M, const int* qu, const int* ks, int nk, double* out) {
  vector<double> d2(N); vector<P> v; double bound = INF; int last = -2;
  for (int64_t m = 0; m < M; ++m) {
    all_d2(S, N, D, Q + m * D, d2.data());
    int64_t a = N, b = N; if (qu[m] >= 0) { a = first[qu[m]]; b = first[qu[m] + 1]; }
    if (qu[m] != last) { bound = INF; last = qu[m]; }
    smallest(d2.data(), N, a, b, ks[nk - 1], bound, v);
    for (int k = 0; k < nk; ++k) out[m * nk + k] = std::sqrt(v[ks[k] - 1].d);
  }
  return 0;
}
}
