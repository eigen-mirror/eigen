// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <Eigen/SparseQR>
#include "sparse_factorize_benchmark.h"

template <typename Scalar>
using QR = Eigen::SparseQR<Eigen::SparseMatrix<Scalar>, Eigen::NaturalOrdering<int>>;

// Columns that do not raise the rank are rejected. A rows x cols matrix with rows < cols rejects cols - rows of them,
// and a square one whose every fourth column repeats its predecessor rejects a quarter (#3399).
template <typename Scalar>
void sparseQRRejectedColumnsBenchmark(benchmark::State& state) {
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;
  const Eigen::Index rows = state.range(0), cols = state.range(1);
  std::srand(1);
  std::vector<Eigen::Triplet<Scalar>> entries;
  Eigen::Index rank = 0;
  for (Eigen::Index j = 0; j < cols; ++j) {
    if (rows == cols && j % 4 == 3) {
      // Column j - 1 added the last two entries.
      const Eigen::Triplet<Scalar> first = entries[entries.size() - 2], second = entries.back();
      entries.emplace_back(first.row(), j, first.value());
      entries.emplace_back(second.row(), j, second.value());
      continue;
    }
    // Strictly diagonally dominant by columns while rank < rows.
    entries.emplace_back(rank < rows ? rank++ : j % rows, j, Scalar(4));
    entries.emplace_back(std::rand() % rows, j, Eigen::internal::random<Scalar>());
  }
  SparseMatrix matrix(rows, cols);
  matrix.setFromTriplets(entries.begin(), entries.end());
  QR<Scalar> solver;
  solver.compute(matrix);
  if (solver.info() != Eigen::Success || solver.rank() != rank) {
    state.SkipWithError("factorization failed or found the wrong rank");
    return;
  }
  for (auto _ : state) {
    solver.factorize(matrix);
    benchmark::DoNotOptimize(solver.info());
    benchmark::ClobberMemory();
  }
}

BENCHMARK_TEMPLATE(sparseFactorizeBenchmark, QR<float>)->ArgsProduct({{128, 512}, {3, 17, 63}});
BENCHMARK_TEMPLATE(sparseFactorizeBenchmark, QR<double>)
    ->ArgsProduct({{128, 512}, {3, 17, 63}})
    ->Args({10000, 0})
    ->Args({40000, 0});
BENCHMARK_TEMPLATE(sparseFactorizeBenchmark, QR<std::complex<double>>)->ArgsProduct({{128, 512}, {3, 17, 63}});

BENCHMARK_TEMPLATE(sparseQRRejectedColumnsBenchmark, double)
    ->Args({1, 20000})
    ->Args({64, 20000})
    ->Args({1024, 20000})
    ->Args({10000, 10000})
    ->Unit(benchmark::kMillisecond);

using FileQR = Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>>;
BENCHMARK_TEMPLATE(sparseFactorizeFileBenchmark, FileQR, false)->Unit(benchmark::kMillisecond);
