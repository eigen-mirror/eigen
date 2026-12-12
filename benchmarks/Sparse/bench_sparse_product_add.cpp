// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Public-API benchmark: D += A * B, D += alpha * (A * B) and D += (A * B).pruned() on sparse matrices, against the same
// sum through a temporary product, T = A * B; D = C + T, which is how a sparse += of a product was evaluated before.
// Each timed operation starts from D = C, so each benchmark also times that copy; BM_copy times it alone.
#include <Eigen/SparseCore>
#include <benchmark/benchmark.h>
#include <algorithm>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using namespace Eigen;
using SpMat = SparseMatrix<double, ColMajor, int>;
using SpMatR = SparseMatrix<double, RowMajor, int>;
using Trip = Triplet<double, int>;

static SpMat fromTriplets(Index r, Index c, std::vector<Trip>& t) {
  SpMat m(r, c);
  m.setFromTriplets(t.begin(), t.end());
  return m;
}
static SpMat lap2d(int k) {
  std::vector<Trip> t;
  for (int a = 0; a < k; ++a)
    for (int b = 0; b < k; ++b) {
      int n = a * k + b;
      t.emplace_back(n, n, 4.0);
      if (a) t.emplace_back(n, n - k, -1.0);
      if (a + 1 < k) t.emplace_back(n, n + k, -1.0);
      if (b) t.emplace_back(n, n - 1, -1.0);
      if (b + 1 < k) t.emplace_back(n, n + 1, -1.0);
    }
  return fromTriplets(k * k, k * k, t);
}
static SpMat randmat(int rows, int cols, int perCol, unsigned seed) {
  std::mt19937 g(seed);
  std::uniform_int_distribution<int> d(0, rows - 1);
  std::uniform_real_distribution<double> v(-1.0, 1.0);
  std::vector<Trip> t;
  for (int j = 0; j < cols; ++j)
    for (int q = 0; q < perCol; ++q) t.emplace_back(d(g), j, v(g));
  return fromTriplets(rows, cols, t);
}
static SpMat banded(int n, int bw) {
  std::vector<Trip> t;
  for (int j = 0; j < n; ++j)
    for (int i = std::max(0, j - bw); i <= std::min(n - 1, j + bw); ++i) t.emplace_back(i, j, 1.0 + (i + j) % 3);
  return fromTriplets(n, n, t);
}
// Trilinear hexahedra on a k^3 node grid, 3 dof per node: 81 entries per interior column, in 9 clusters.
static SpMat fehex(int k) {
  std::vector<Trip> t;
  for (int a = 0; a + 1 < k; ++a)
    for (int b = 0; b + 1 < k; ++b)
      for (int e = 0; e + 1 < k; ++e) {
        int dof[24];
        int q = 0;
        for (int da = 0; da < 2; ++da)
          for (int db = 0; db < 2; ++db)
            for (int de = 0; de < 2; ++de)
              for (int f = 0; f < 3; ++f) dof[q++] = 3 * (((a + da) * k + b + db) * k + e + de) + f;
        for (int r : dof)
          for (int w : dof) t.emplace_back(r, w, 1.0);
      }
  return fromTriplets(3 * k * k * k, 3 * k * k * k, t);
}
static SpMat identity(int n, double value) {
  std::vector<Trip> t;
  for (int k = 0; k < n; ++k) t.emplace_back(k, k, value);
  return fromTriplets(n, n, t);
}

// D = C + A * B. The addend C has the pattern of an operand (a shifted operator, M + K^2), of the product itself (a
// product accumulated again into its own pattern), the diagonal (A^T A + lambda I), or a random one. Where C holds the
// pattern of the product, D takes the product into its own values. The last cases hold it with random entries more,
// and in all its vectors but the last, which D then gains after adding the others in place.
struct AddCase {
  std::string name;
  SpMat A, B, C;
};
static std::vector<AddCase>& addcases() {
  static std::vector<AddCase> c;
  if (c.empty()) {
    SpMat L = lap2d(500);
    c.push_back({"lap2d500^2+L", L, L, L});
    c.push_back({"lap2d500^2+L^2", L, L, SpMat(L * L)});
    SpMat H = fehex(16);
    c.push_back({"fehex16^2+H", H, H, H});
    SpMat Bd = banded(200000, 4);
    c.push_back({"band200k_9^2+B", Bd, Bd, Bd});
    SpMat R = randmat(200000, 200000, 8, 1);
    c.push_back({"rand200k_8^2+R", R, R, R});
    // Galerkin products of algebraic multigrid: R A and A P, added to an operand-shaped matrix.
    SpMat P = randmat(250000, 62500, 4, 6);
    SpMat Pt = P.transpose();
    c.push_back({"RtA_lap+Rt", Pt, L, Pt});
    c.push_back({"AP_lap+P", L, P, P});
    SpMat S = randmat(20000, 20000, 60, 7);
    c.push_back({"rand20k_60^2+S", S, S, S});
    // Normal equations with Tikhonov regularization, A^T A + lambda I.
    SpMat N = randmat(20000, 5000, 8, 8);
    c.push_back({"normal20000x5000_8+I", SpMat(N.transpose()), N, identity(5000, 0.1)});
    // Mid-size and small products, whose marker and tables stay in cache.
    SpMat M = randmat(1000, 1000, 6, 9);
    c.push_back({"rand1000_6^2+M", M, M, M});
    SpMat Ls = lap2d(100);
    c.push_back({"lap2d100^2+L", Ls, Ls, Ls});
    c.push_back(
        {"narrow400_2x7+rand2", randmat(400, 5000, 2, 10), randmat(5000, 20000, 7, 11), randmat(400, 20000, 2, 12)});
    c.push_back({"rand200k_8^2+R^2+N", R, R, SpMat(SpMat(R * R) + randmat(200000, 200000, 1, 13))});
    c.push_back({"fehex16^2+H^2", H, H, SpMat(H * H)});
    SpMat cut = L * L;
    Index last = cut.outerSize() - 1;
    cut.prune([last](Index, Index j, double) { return j != last; });
    c.push_back({"lap2d500^2+L^2-lastcol", L, L, cut});
  }
  return c;
}
static constexpr int kLastCase = 14;
static constexpr double kAlpha = 0.5;
// The pruned product drops the sums of magnitude at most kPruneTolerance.
static constexpr double kPruneTolerance = 0.01;

// D must equal C + alpha * (A * B), with the same pattern: every entry of C and of the product, cancelled sums kept.
template <typename M>
static void check(benchmark::State& s, const M& d, const AddCase& k, double alpha) {
  M t = k.A * k.B;
  M ref = M(k.C) + alpha * t;
  if (d.nonZeros() != ref.nonZeros() || !d.isApprox(ref)) s.SkipWithError("D differs from C + alpha * (A * B)");
}

// D = C; D += A * B, col*col->col and row*row->row.
template <typename M>
static void BM_add(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  M A = k.A, B = k.B, C = k.C, D;
  for (auto _ : s) {
    D = C;
    D += A * B;
    benchmark::DoNotOptimize(D.valuePtr());
  }
  check(s, D, k, 1.0);
  s.SetLabel(k.name);
}
// D = C; D += alpha * (A * B), col*col->col.
static void BM_add_scaled(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  SpMat D;
  for (auto _ : s) {
    D = k.C;
    D += kAlpha * (k.A * k.B);
    benchmark::DoNotOptimize(D.valuePtr());
  }
  check(s, D, k, kAlpha);
  s.SetLabel(k.name);
}
// T = A * B; D = C + T: the product, then the sum, each into a new matrix.
template <typename M>
static void BM_add_temporary(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  M A = k.A, B = k.B, C = k.C, T, D;
  for (auto _ : s) {
    T = A * B;
    D = C + T;
    benchmark::DoNotOptimize(D.valuePtr());
  }
  check(s, D, k, 1.0);
  s.SetLabel(k.name);
}
// D = C; D += (A * B).pruned(): the product is pruned, then C added.
template <typename M>
static void BM_add_pruned(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  M A = k.A, B = k.B, C = k.C, D;
  for (auto _ : s) {
    D = C;
    D += (A * B).pruned(1.0, kPruneTolerance);
    benchmark::DoNotOptimize(D.valuePtr());
  }
  M T = (A * B).pruned(1.0, kPruneTolerance);
  M ref = C + T;
  if (D.nonZeros() != ref.nonZeros() || !D.isApprox(ref)) s.SkipWithError("D differs from C + pruned product");
  s.SetLabel(k.name);
}
// T = (A * B).pruned(); D = C + T.
template <typename M>
static void BM_add_pruned_temporary(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  M A = k.A, B = k.B, C = k.C, T, D;
  for (auto _ : s) {
    T = (A * B).pruned(1.0, kPruneTolerance);
    D = C + T;
    benchmark::DoNotOptimize(D.valuePtr());
  }
  s.SetLabel(k.name);
}
// D = C alone, the copy that BM_add and BM_add_scaled include.
static void BM_copy(benchmark::State& s) {
  const AddCase& k = addcases()[s.range(0)];
  SpMat D;
  for (auto _ : s) {
    D = k.C;
    benchmark::DoNotOptimize(D.valuePtr());
  }
  s.SetLabel(k.name);
}
BENCHMARK_TEMPLATE(BM_add, SpMat)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add, SpMatR)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_add_scaled)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_temporary, SpMat)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_temporary, SpMatR)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_pruned, SpMat)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_pruned, SpMatR)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_pruned_temporary, SpMat)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_add_pruned_temporary, SpMatR)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_copy)->DenseRange(0, kLastCase)->Unit(benchmark::kMillisecond);
