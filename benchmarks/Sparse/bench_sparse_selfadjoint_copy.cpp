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
#include "sparse_bench_matrices.h"

using namespace Eigen;

using SpMat = SparseMatrix<double>;

// A + A^T for A with perCol random entries per column, and a unit diagonal: unstructured.
static SparseMatrix<double> randomSymmetric(int n, int perCol) {
  std::mt19937 g(1);
  std::uniform_int_distribution<int> d(0, n - 1);
  std::uniform_real_distribution<double> v(-1.0, 1.0);
  sparse_bench::Triplets<SpMat> t;
  for (int j = 0; j < n; ++j) {
    t.emplace_back(j, j, 1.0);
    for (int q = 0; q < perCol; ++q) t.emplace_back(d(g), j, v(g));
  }
  SparseMatrix<double> a = sparse_bench::fromTriplets<SpMat>(n, n, t);
  return SparseMatrix<double>(SparseMatrix<double>(a.transpose()) + a);
}

struct SymmetricCase {
  std::string name;
  SparseMatrix<double> full;
};
static const std::vector<SymmetricCase>& cases() {
  // Entries per vector of a triangle: 3 for the Laplacian, b + 1 for half-bandwidth b, up to 81 in 9 clusters for
  // the hexahedra.
  const auto bandValue = [](int i, int j) { return 1.0 + (i * 7 + j * 3) % 5; };
  const auto hexValue = [](int r, int w) { return 1.0 + (r + w) % 3; };
  static const std::vector<SymmetricCase> c = {{"lap2d500", sparse_bench::laplacian2d<SpMat>(500)},
                                               {"lap2d100", sparse_bench::laplacian2d<SpMat>(100)},
                                               {"band7_1M", sparse_bench::banded<SpMat>(1 << 20, 7, bandValue)},
                                               {"band31_256k", sparse_bench::banded<SpMat>(1 << 18, 31, bandValue)},
                                               {"hex16", sparse_bench::hexahedra<SpMat>(16, hexValue)},
                                               {"rand200k_8", randomSymmetric(200000, 4)}};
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
