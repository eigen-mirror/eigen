// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Times BDCSVD against its switch size: below it the input, or a block of the bidiagonal, goes to JacobiSVD. A block
// of m columns divides into m / 2 and m - m / 2 - 1, so the time changes only where the switch size crosses a block
// size, and `depth` names the recursion tree instead:
//   -2  the default switch sizes
//   -1  JacobiSVD on the input, no bidiagonalization
//    d  bidiagonalization, then d levels of division and JacobiSVD on the 2^d leaves
// `aspect` a > 0 is an (a n) x n input, -a an n x (a n) input, and 0 the n x n bidiagonal entry point.
// At 64:1 the unitary of the long dimension dominates.

#include <benchmark/benchmark.h>
#include <Eigen/SVD>

#include <algorithm>
#include <complex>
#include <vector>

#ifndef SCALAR
#define SCALAR double
#endif

using Scalar = SCALAR;
using RealScalar = Eigen::NumTraits<Scalar>::Real;
using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
using RealVector = Eigen::Matrix<RealScalar, Eigen::Dynamic, 1>;
using Eigen::Index;

constexpr int kValuesOnly = 0;
constexpr int kThinUV = Eigen::ComputeThinU | Eigen::ComputeThinV;

// The switch size that makes BDCSVD use the tree `depth` on an input of smaller dimension n, or 0 when none does.
static int switchSizeForDepth(Index n, int depth) {
  if (depth < 0) return int(n) + 1;
  // Every block at depth - 1 must divide and every block at depth must not: largest(depth) < s <= smallest(depth - 1).
  Index largest = n, smallest = n;
  for (int level = 0; level < depth; ++level) {
    if (level == depth - 1 && largest / 2 + 1 > smallest) return 0;
    largest = largest / 2;
    smallest = smallest - smallest / 2 - 1;
  }
  const Index switchSize = largest + 1;
  return depth > 0 && switchSize >= 3 ? int(switchSize) : 0;
}

template <int Options>
static void BM_BDCSVDSwitchSize(benchmark::State& state) {
  const Index n = state.range(0);
  const Index aspect = state.range(1);
  const int depth = int(state.range(2));
  const bool bidiagonal = aspect == 0;
  const Index rows = aspect > 0 ? n * aspect : n;
  const Index cols = aspect < 0 ? -n * aspect : n;
  const bool defaultSwitchSizes = depth == -2;
  const int switchSize = defaultSwitchSizes ? 0 : switchSizeForDepth(n, depth);
  if (!defaultSwitchSizes && switchSize == 0) {
    state.SkipWithError("no switch size selects this depth");
    return;
  }

  constexpr int kBatchSize = 4;
  // Seeds the generator behind Random() whichever one is configured; std::srand() does not reach the PCG one.
  Eigen::setRandomSeed(12345);
  std::vector<Matrix> inputs;
  std::vector<RealVector> diagonals, superdiagonals;
  Eigen::BDCSVD<Matrix, Options> solver(rows, cols);
  if (!defaultSwitchSizes) solver.setSwitchSize(switchSize);
  const RealScalar tolerance = RealScalar(32 * (std::max)(rows, cols)) * Eigen::NumTraits<RealScalar>::epsilon();
  for (int sample = 0; sample < kBatchSize; ++sample) {
    if (bidiagonal) {
      diagonals.emplace_back(RealVector::Random(n));
      superdiagonals.emplace_back(RealVector::Random(n - 1));
      inputs.emplace_back(Matrix::Zero(n, n));
      inputs.back().diagonal() = diagonals.back().template cast<Scalar>();
      inputs.back().diagonal(1) = superdiagonals.back().template cast<Scalar>();
      solver.compute(diagonals.back(), superdiagonals.back());
    } else {
      inputs.emplace_back(Matrix::Random(rows, cols));
      solver.compute(inputs.back());
    }
    const Matrix& input = inputs.back();
    if (solver.info() != Eigen::Success) {
      state.SkipWithError("BDCSVD did not converge");
      return;
    }
    const Eigen::JacobiSVD<Matrix, kThinUV> reference(input);
    const RealScalar scale = reference.singularValues()(0);
    bool ok = (solver.singularValues() - reference.singularValues()).norm() <= tolerance * scale;
    if (Options != kValuesOnly) {
      const Matrix reconstruction =
          solver.matrixU() * solver.singularValues().asDiagonal() * solver.matrixV().adjoint();
      ok = ok && (reconstruction - input).norm() <= tolerance * scale;
      ok = ok && (solver.matrixU().adjoint() * solver.matrixU() - Matrix::Identity(n, n)).norm() <= tolerance;
      ok = ok && (solver.matrixV().adjoint() * solver.matrixV() - Matrix::Identity(n, n)).norm() <= tolerance;
    }
    if (!ok) {
      state.SkipWithError("BDCSVD disagrees with JacobiSVD");
      return;
    }
  }

  // Every timed batch visits the same matrix pool, independent of iteration-count calibration.
  while (state.KeepRunningBatch(kBatchSize)) {
    for (int sample = 0; sample < kBatchSize; ++sample) {
      benchmark::DoNotOptimize(inputs[sample].data());
      benchmark::ClobberMemory();
      if (bidiagonal)
        solver.compute(diagonals[sample], superdiagonals[sample]);
      else
        solver.compute(inputs[sample]);
      benchmark::DoNotOptimize(solver.singularValues().data());
      benchmark::ClobberMemory();
    }
  }
  if (!defaultSwitchSizes) state.counters["switch_size"] = switchSize;
  state.SetItemsProcessed(state.iterations());
}

// Each depth is registered for the sizes whose leaves keep at least two columns.
#define EIGEN_BENCH_SWITCH_SIZE(OPTIONS)                                                                              \
  BENCHMARK_TEMPLATE(BM_BDCSVDSwitchSize, OPTIONS)                                                                    \
      ->ArgsProduct(                                                                                                  \
          {{4, 5, 6, 7, 8, 10, 12, 14, 15, 16, 18, 20, 24, 28, 31, 32, 40, 48, 64, 96, 128, 192, 256}, {1, 0}, {-2}}) \
      ->ArgsProduct(                                                                                                  \
          {{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 40, 48, 64, 96, 128}, {1}, {-1}})       \
      ->ArgsProduct(                                                                                                  \
          {{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256},         \
           {1},                                                                                                       \
           {1}})                                                                                                      \
      ->ArgsProduct({{8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256}, {1}, {2}})               \
      ->ArgsProduct({{16, 18, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256}, {1}, {3}})                              \
      ->ArgsProduct({{32, 40, 48, 64, 96, 128, 192, 256}, {1}, {4}})                                                  \
      ->ArgsProduct({{64, 96, 128, 192, 256}, {1}, {5}})                                                              \
      ->ArgsProduct({{128, 192, 256}, {1}, {6}})                                                                      \
      ->ArgsProduct({{4, 8, 10, 12, 14, 16, 24, 32, 48, 64}, {2, 8, -8}, {-2, -1, 1}})                                \
      ->ArgsProduct({{8, 12, 16, 24, 32, 48, 64}, {2, 8, -8}, {2}})                                                   \
      ->ArgsProduct({{16, 24, 32, 48, 64}, {2, 8, -8}, {3}})                                                          \
      ->ArgsProduct({{32, 48, 64}, {2, 8, -8}, {4}})                                                                  \
      ->ArgsProduct({{4, 8}, {64, -64}, {-2, -1}})                                                                    \
      ->ArgsProduct({{3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64}, {0}, {-1}})                                 \
      ->ArgsProduct({{4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 128, 256}, {0}, {1}})                           \
      ->ArgsProduct({{8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 128, 256}, {0}, {2}})                                    \
      ->ArgsProduct({{16, 20, 24, 32, 48, 64, 128, 256}, {0}, {3}})                                                   \
      ->ArgsProduct({{32, 48, 64, 128, 256}, {0}, {4}})                                                               \
      ->ArgsProduct({{64, 128, 256}, {0}, {5}})                                                                       \
      ->ArgsProduct({{128, 256}, {0}, {6}})                                                                           \
      ->ArgNames({"n", "aspect", "depth"})

EIGEN_BENCH_SWITCH_SIZE(kValuesOnly);
EIGEN_BENCH_SWITCH_SIZE(kThinUV);
