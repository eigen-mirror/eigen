// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <contrib/Eigen/TensorSymmetry>

static void BM_MoveSymmetryGroup(benchmark::State& state) {
  Eigen::DynamicSGroup group;
  group.addSymmetry(0, 1);
  group.addSymmetry(1, 2);
  for (auto _ : state) {
    Eigen::DynamicSGroup moved(std::move(group));
    benchmark::DoNotOptimize(moved);
    group = std::move(moved);
    benchmark::DoNotOptimize(group);
  }
  if (group.size() != 6) state.SkipWithError("Wrong permutation count after move");
}

BENCHMARK(BM_MoveSymmetryGroup);
