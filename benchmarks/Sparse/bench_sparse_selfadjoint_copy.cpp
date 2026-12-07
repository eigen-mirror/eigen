// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// F = T.selfadjointView<Mode>(): the full matrix of the stored triangle T, as sparse self-adjoint products and
// SimplicialCholesky's fill-reducing orderings build it. Cases range from 2 to 81 entries per vector of T, banded and
// unstructured, for each pair of storage orders, and with a complex Hermitian scalar, whose mirrored entries are
// conjugated.
#include <benchmark/benchmark.h>
#include <Eigen/SparseCore>
#include <complex>
#include <random>
#include <string>
#include <vector>

using namespace Eigen;

using Triplets = std::vector<Triplet<double, int>>;

static SparseMatrix<double> fromTriplets(Index n, const Triplets& t) {
  SparseMatrix<double> m(n, n);
  m.setFromTriplets(t.begin(), t.end());
  return m;
}

// 5-point Laplacian on a k x k grid: 3 entries per vector of a triangle.
static SparseMatrix<double> laplacian2d(int k) {
  Triplets t;
  for (int y = 0; y < k; ++y)
    for (int x = 0; x < k; ++x) {
      int i = y * k + x;
      t.emplace_back(i, i, 4);
      if (x > 0) t.emplace_back(i, i - 1, -1);
      if (x + 1 < k) t.emplace_back(i, i + 1, -1);
      if (y > 0) t.emplace_back(i, i - k, -1);
      if (y + 1 < k) t.emplace_back(i, i + k, -1);
    }
  return fromTriplets(k * k, t);
}

// Trilinear hexahedra on a k^3 node grid, 3 dof per node: up to 81 entries per vector, in 9 clusters.
static SparseMatrix<double> hexahedra(int k) {
  Triplets t;
  for (int a = 0; a + 1 < k; ++a)
    for (int b = 0; b + 1 < k; ++b)
      for (int c = 0; c + 1 < k; ++c) {
        int dof[24], q = 0;
        for (int da = 0; da < 2; ++da)
          for (int db = 0; db < 2; ++db)
            for (int dc = 0; dc < 2; ++dc)
              for (int f = 0; f < 3; ++f) dof[q++] = 3 * (((a + da) * k + b + db) * k + c + dc) + f;
        for (int r : dof)
          for (int w : dof) t.emplace_back(r, w, 1.0 + (r + w) % 3);
      }
  return fromTriplets(3 * k * k * k, t);
}

// Half-bandwidth b: b + 1 entries per vector of a triangle.
static SparseMatrix<double> banded(int n, int b) {
  Triplets t;
  for (int j = 0; j < n; ++j)
    for (int i = std::max(0, j - b); i <= std::min(n - 1, j + b); ++i) t.emplace_back(i, j, 1.0 + (i * 7 + j * 3) % 5);
  return fromTriplets(n, t);
}

// A + A^T for A with perCol random entries per column, and a unit diagonal: unstructured.
static SparseMatrix<double> randomSymmetric(int n, int perCol) {
  std::mt19937 g(1);
  std::uniform_int_distribution<int> d(0, n - 1);
  std::uniform_real_distribution<double> v(-1.0, 1.0);
  Triplets t;
  for (int j = 0; j < n; ++j) {
    t.emplace_back(j, j, 1.0);
    for (int q = 0; q < perCol; ++q) t.emplace_back(d(g), j, v(g));
  }
  SparseMatrix<double> a = fromTriplets(n, t);
  return SparseMatrix<double>(SparseMatrix<double>(a.transpose()) + a);
}

struct SymmetricCase {
  std::string name;
  SparseMatrix<double> full;
};
static const std::vector<SymmetricCase>& cases() {
  static const std::vector<SymmetricCase> c = {
      {"lap2d500", laplacian2d(500)},       {"lap2d100", laplacian2d(100)}, {"band7_1M", banded(1 << 20, 7)},
      {"band31_256k", banded(1 << 18, 31)}, {"hex16", hexahedra(16)},       {"rand200k_8", randomSymmetric(200000, 4)}};
  return c;
}

// Off the diagonal, an imaginary part makes the conjugation of the mirrored entries observable.
static double withImaginaryPart(double x) { return x; }
static std::complex<double> withImaginaryPart(std::complex<double> x) { return {x.real(), 0.5 * x.real()}; }

template <typename Scalar, int SrcOrder, int DstOrder, int Mode>
static void BM_SelfAdjointToFull(benchmark::State& state) {
  const SymmetricCase& c = cases()[state.range(0)];
  SparseMatrix<Scalar, SrcOrder> triangle =
      SparseMatrix<double, SrcOrder>(c.full.triangularView<Mode>()).template cast<Scalar>();
  Index diagonalNonZeros = 0;
  for (Index j = 0; j < triangle.outerSize(); ++j)
    for (typename SparseMatrix<Scalar, SrcOrder>::InnerIterator it(triangle, j); it; ++it)
      if (it.row() != it.col())
        it.valueRef() = withImaginaryPart(it.value());
      else
        ++diagonalNonZeros;
  SparseMatrix<Scalar, DstOrder> result;
  for (auto _ : state) {
    result = triangle.template selfadjointView<Mode>();
    benchmark::DoNotOptimize(result.valuePtr());
    benchmark::ClobberMemory();
  }
  // Every entry of the triangle off the diagonal appears twice, once conjugated: their sum is 2 Re(sum) - trace.
  Scalar triangleSum = triangle.sum(), trace = triangle.diagonal().sum();
  double expected = 2 * numext::real(triangleSum) - numext::real(trace);
  if (result.nonZeros() != 2 * triangle.nonZeros() - diagonalNonZeros ||
      numext::abs(numext::real(result.sum()) - expected) > 1e-9 * (1 + numext::abs(expected)) ||
      numext::abs(numext::imag(result.sum())) > 1e-9 * (1 + numext::abs(expected)))
    state.SkipWithError("wrong full matrix");
  state.SetLabel(c.name);
  state.counters["nnz"] = double(result.nonZeros());
}

static constexpr int kLastCase = 5;
BENCHMARK(BM_SelfAdjointToFull<double, ColMajor, ColMajor, Lower>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SelfAdjointToFull<double, ColMajor, ColMajor, Upper>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SelfAdjointToFull<double, ColMajor, RowMajor, Lower>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SelfAdjointToFull<double, RowMajor, RowMajor, Lower>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SelfAdjointToFull<std::complex<double>, ColMajor, ColMajor, Lower>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SelfAdjointToFull<std::complex<double>, ColMajor, RowMajor, Lower>)
    ->DenseRange(0, kLastCase)
    ->Unit(benchmark::kMillisecond);
