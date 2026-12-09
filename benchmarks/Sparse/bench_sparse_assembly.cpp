// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/SparseCore>
#include <vector>

using namespace Eigen;

// Ten entries per column in a band, including the diagonal. The lower triangle expands to nearly twice its size.
enum class SparseAssembly { OrderChange, FromTriplets, SelfAdjointDiagonal };
template <SparseAssembly Operation>
static void BM_SparseAssembly(benchmark::State& state) {
  const int n = static_cast<int>(state.range(0));
  std::vector<Triplet<double>> triplets;
  triplets.reserve(10 * n);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < 10; ++k) triplets.emplace_back((j + k) % n, j, k + 1);
  SparseMatrix<double> input(n, n);
  input.setFromTriplets(triplets.begin(), triplets.end());
  SparseMatrix<double, Operation == SparseAssembly::OrderChange ? RowMajor : ColMajor> result(n, n);
  const VectorXd scale = VectorXd::Constant(n, 2.0);
  for (auto _ : state) {
    if (Operation == SparseAssembly::OrderChange)
      result = input;
    else if (Operation == SparseAssembly::FromTriplets)
      result.setFromTriplets(triplets.begin(), triplets.end());
    else
      result = input.selfadjointView<Lower>() * scale.asDiagonal();
    benchmark::DoNotOptimize(result.valuePtr());
    benchmark::ClobberMemory();
  }
  const Index expected = Operation == SparseAssembly::SelfAdjointDiagonal ? 19 * n - 90 : 10 * n;
  if (result.nonZeros() != expected) state.SkipWithError("wrong entry count");
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < 10; ++k) {
      const int i = (j + k) % n;
      if (Operation == SparseAssembly::SelfAdjointDiagonal && i < j) continue;
      const double value = Operation == SparseAssembly::SelfAdjointDiagonal ? 2 * (k + 1) : k + 1;
      if (result.coeff(i, j) != value ||
          (Operation == SparseAssembly::SelfAdjointDiagonal && result.coeff(j, i) != value))
        state.SkipWithError("wrong coefficient");
    }
  state.SetItemsProcessed(state.iterations() * input.nonZeros());
}

BENCHMARK(BM_SparseAssembly<SparseAssembly::OrderChange>)->Arg(2000)->Arg(20000)->Arg(200000);
BENCHMARK(BM_SparseAssembly<SparseAssembly::FromTriplets>)->Arg(2000)->Arg(20000)->Arg(200000);
BENCHMARK(BM_SparseAssembly<SparseAssembly::SelfAdjointDiagonal>)->Arg(2000)->Arg(20000)->Arg(200000);
