// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

template <int Cols>
static void BM_FixedRowwiseSum(benchmark::State& state) {
  Matrix<double, 3, Cols, ColMajor> points;
  Vector3d reference = Vector3d::Zero();
  // Integer inputs keep the reference exact for any reduction order.
  for (Index j = 0; j < Cols; ++j) {
    for (Index i = 0; i < 3; ++i) {
      points(i, j) = double((j + i) % 17);
      reference(i) += points(i, j);
    }
  }
  Vector3d sums = points.rowwise().sum();
  if (sums != reference) {
    state.SkipWithError("Incorrect row sums");
    return;
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(points.data());
    sums = points.rowwise().sum();
    benchmark::DoNotOptimize(sums.data());
    benchmark::ClobberMemory();
  }
}

BENCHMARK_TEMPLATE(BM_FixedRowwiseSum, 55);
BENCHMARK_TEMPLATE(BM_FixedRowwiseSum, 56);
BENCHMARK_TEMPLATE(BM_FixedRowwiseSum, 1024);
BENCHMARK_TEMPLATE(BM_FixedRowwiseSum, 4096);
