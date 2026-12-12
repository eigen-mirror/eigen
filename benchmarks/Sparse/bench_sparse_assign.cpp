// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/SparseCore>
#include <vector>

using namespace Eigen;

// Ten entries per column in a band, including the diagonal.
template <typename StorageIndex>
static SparseMatrix<double, ColMajor, StorageIndex> banded(int n) {
  std::vector<Triplet<double, StorageIndex>> triplets;
  triplets.reserve(std::size_t(10) * std::size_t(n));
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < 10; ++k) triplets.emplace_back(StorageIndex((j + k) % n), StorageIndex(j), double(k + 1));
  SparseMatrix<double, ColMajor, StorageIndex> m(n, n);
  m.setFromTriplets(triplets.begin(), triplets.end());
  return m;
}

// The same storage order: every entry of the expression is appended to a temporary.
static void BM_SparseAssignScaled(benchmark::State& state) {
  const SparseMatrix<double> a = banded<int>(int(state.range(0)));
  SparseMatrix<double> result;
  for (auto _ : state) {
    result = 2.0 * a;
    benchmark::DoNotOptimize(result.valuePtr());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * a.nonZeros());
}

// The same storage order and a narrower StorageIndex.
static void BM_SparseAssignNarrowIndex(benchmark::State& state) {
  const SparseMatrix<double, ColMajor, long long> a = banded<long long>(int(state.range(0)));
  SparseMatrix<double> result;
  for (auto _ : state) {
    result = a;
    benchmark::DoNotOptimize(result.valuePtr());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * a.nonZeros());
}

// The other storage order: the counting transpose.
static void BM_SparseAssignOrderChange(benchmark::State& state) {
  const SparseMatrix<double> a = banded<int>(int(state.range(0)));
  SparseMatrix<double, RowMajor> result;
  for (auto _ : state) {
    result = a;
    benchmark::DoNotOptimize(result.valuePtr());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * a.nonZeros());
}

BENCHMARK(BM_SparseAssignScaled)->Arg(2000)->Arg(20000)->Arg(200000);
BENCHMARK(BM_SparseAssignNarrowIndex)->Arg(2000)->Arg(20000)->Arg(200000);
BENCHMARK(BM_SparseAssignOrderChange)->Arg(2000)->Arg(20000)->Arg(200000);
