// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <Eigen/Cholesky>

using namespace Eigen;

#ifndef SCALAR
#define SCALAR float
#endif

using Scalar = SCALAR;

static void BM_LDLT(benchmark::State& state) {
  int n = state.range(0);
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a = MatrixType::Random(n, n);
  MatrixType covMat = a * a.adjoint();
  // In place: each compute() copies covMat into the bound storage once and allocates no factorization storage.
  MatrixType storage = covMat;
  LDLT<Ref<MatrixType> > cholnosqrt(storage);
  int r = internal::random<int>(0, n - 1);
  int c = internal::random<int>(0, n - 1);
  Scalar acc = 0;
  for (auto _ : state) {
    cholnosqrt.compute(covMat);
    acc += cholnosqrt.matrixL().coeff(r, c);
    benchmark::DoNotOptimize(acc);
  }
  double cost = 0;
  for (int j = 0; j < n; ++j) {
    int rem = std::max(n - j - 1, 0);
    cost += 2 * (rem * j + rem + j);
  }
  state.counters["GFLOPS"] =
      benchmark::Counter(cost, benchmark::Counter::kIsIterationInvariantRate, benchmark::Counter::kIs1000);
}
// 96 and 97 bracket the unblocked/blocked crossover.
BENCHMARK(BM_LDLT)->RangeMultiplier(2)->Range(4, 1500)->Arg(96)->Arg(97);

static void BM_LLT(benchmark::State& state) {
  int n = state.range(0);
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using SquareMatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a = MatrixType::Random(n, n);
  SquareMatrixType covMat = a * a.adjoint();
  int r = internal::random<int>(0, n - 1);
  int c = internal::random<int>(0, n - 1);
  Scalar acc = 0;
  for (auto _ : state) {
    LLT<SquareMatrixType> chol(covMat);
    acc += chol.matrixL().coeff(r, c);
    benchmark::DoNotOptimize(acc);
  }
  double cost = 0;
  for (int j = 0; j < n; ++j) {
    int rem = std::max(n - j - 1, 0);
    cost += 2 * (rem * j + rem + j);
  }
  state.counters["GFLOPS"] =
      benchmark::Counter(cost, benchmark::Counter::kIsIterationInvariantRate, benchmark::Counter::kIs1000);
}
// 48 and 96 bracket the unblocked/blocked crossover.
BENCHMARK(BM_LLT)->RangeMultiplier(2)->Range(4, 1500)->Arg(48)->Arg(96);

// llt.solve(b) with one right-hand side, held in a Matrix of one column or in a Vector; 2n^2 flops.
template <typename RhsType>
static void BM_LLT_Solve(benchmark::State& state) {
  const Index n = state.range(0);
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a = MatrixType::Random(n, n);
  // Diagonally dominant, so positive definite, without the O(n^3) product a * a^T.
  MatrixType spd = a + a.adjoint();
  spd.diagonal().array() += Scalar(2 * n);
  const LLT<MatrixType> chol(spd);
  const RhsType b = RhsType::Random(n, 1);
  RhsType x(n, 1);
  for (auto _ : state) {
    x = chol.solve(b);
    benchmark::DoNotOptimize(x.data());
  }
  state.counters["GFLOPS"] = benchmark::Counter(
      2.0 * double(n) * double(n), benchmark::Counter::kIsIterationInvariantRate, benchmark::Counter::kIs1000);
}
BENCHMARK(BM_LLT_Solve<Matrix<Scalar, Dynamic, Dynamic>>)
    ->RangeMultiplier(4)
    ->Range(16, 4096)
    ->Name("BM_LLT_Solve_OneColumn");
BENCHMARK(BM_LLT_Solve<Matrix<Scalar, Dynamic, 1>>)->RangeMultiplier(4)->Range(16, 4096)->Name("BM_LLT_Solve_Vector");
