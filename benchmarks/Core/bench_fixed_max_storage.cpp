// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Copy and move construction, copy- and move-assignment, swap() and std::swap of plain objects with a fixed maximum
// size and dynamic dimensions. The argument is the number of elements in use, out of the capacity MaxSize; the two
// operands of a swap hold n and n - 1 elements, or both MaxSize when n == MaxSize.

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <utility>

template <typename Scalar, int MaxSize>
static void BM_FixedMaxSwap(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Eigen::Index n = state.range(0);
  Vector a = Vector::Constant(n, Scalar(1));
  Vector b = Vector::Constant(n == MaxSize ? n : n - 1, Scalar(2));
  for (auto _ : state) {
    a.swap(b);
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxRows, int MaxCols>
static void BM_FixedMaxMatrixSwap(benchmark::State& state) {
  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxRows, MaxCols>;
  Eigen::Index rows = state.range(0), cols = state.range(1);
  Matrix a = Matrix::Constant(rows, cols, Scalar(1)), b = Matrix::Constant(cols, rows, Scalar(2));
  for (auto _ : state) {
    a.swap(b);
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxSize>
static void BM_FixedMaxMove(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Vector a = Vector::Constant(state.range(0), Scalar(1));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    Vector b(std::move(a));
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxRows, int MaxCols>
static void BM_FixedMaxMatrixMove(benchmark::State& state) {
  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxRows, MaxCols>;
  Matrix a = Matrix::Constant(state.range(0), state.range(1), Scalar(1));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    Matrix b(std::move(a));
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxSize>
static void BM_FixedMaxMoveAssign(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Vector a = Vector::Constant(state.range(0), Scalar(1));
  Vector b = Vector::Constant(state.range(0) > 1 ? state.range(0) - 1 : 1, Scalar(2));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    b = std::move(a);
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxSize>
static void BM_FixedMaxCopy(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Vector a = Vector::Constant(state.range(0), Scalar(1));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    Vector b(a);
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxSize>
static void BM_FixedMaxCopyAssign(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Vector a = Vector::Constant(state.range(0), Scalar(1));
  Vector b = Vector::Constant(state.range(0) > 1 ? state.range(0) - 1 : 1, Scalar(2));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    b = a;
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxRows, int MaxCols>
static void BM_FixedMaxMatrixCopyAssign(benchmark::State& state) {
  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, MaxRows, MaxCols>;
  Matrix a = Matrix::Constant(state.range(0), state.range(1), Scalar(1));
  Matrix b = Matrix::Constant(1, 1, Scalar(2));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    b = a;
    benchmark::DoNotOptimize(b);
  }
}

template <typename Scalar, int MaxSize>
static void BM_FixedMaxStdSwap(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Eigen::ColMajor, MaxSize, 1>;
  Eigen::Index n = state.range(0);
  Vector a = Vector::Constant(n, Scalar(1));
  Vector b = Vector::Constant(n == MaxSize ? n : n - 1, Scalar(2));
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
    std::swap(a, b);
    benchmark::ClobberMemory();
  }
}

template <int MaxSize>
static void Fill(benchmark::internal::Benchmark* b) {
  int last = 0;
  for (int n : {2, MaxSize / 4, MaxSize / 2, MaxSize})
    if (n > last) b->Arg(last = n);
}

BENCHMARK(BM_FixedMaxSwap<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxSwap<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxSwap<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxSwap<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxSwap<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxSwap<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxSwap<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxSwap<double, 512>)->Apply(Fill<512>);
BENCHMARK(BM_FixedMaxMatrixSwap<double, 4, 4>)->Args({4, 4})->Args({3, 2})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixSwap<double, 6, 6>)->Args({6, 6})->Args({4, 3})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixSwap<float, 3, 3>)->Args({3, 3})->Args({2, 2});

BENCHMARK(BM_FixedMaxMove<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxMove<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxMove<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxMove<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxMove<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxMove<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxMove<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxMove<double, 512>)->Apply(Fill<512>);
BENCHMARK(BM_FixedMaxMatrixMove<double, 4, 4>)->Args({4, 4})->Args({3, 2})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixMove<double, 6, 6>)->Args({6, 6})->Args({4, 3})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixMove<float, 3, 3>)->Args({3, 3})->Args({2, 2});
BENCHMARK(BM_FixedMaxMoveAssign<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxMoveAssign<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxMoveAssign<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxMoveAssign<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxMoveAssign<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxMoveAssign<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxMoveAssign<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxCopy<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxCopy<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxCopy<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxCopy<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxCopy<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxCopy<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxCopy<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxStdSwap<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxStdSwap<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxStdSwap<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxStdSwap<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxStdSwap<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxStdSwap<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxStdSwap<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxCopyAssign<float, 4>)->Apply(Fill<4>);
BENCHMARK(BM_FixedMaxCopyAssign<float, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxCopyAssign<double, 8>)->Apply(Fill<8>);
BENCHMARK(BM_FixedMaxCopyAssign<double, 16>)->Apply(Fill<16>);
BENCHMARK(BM_FixedMaxCopyAssign<double, 32>)->Apply(Fill<32>);
BENCHMARK(BM_FixedMaxCopyAssign<double, 64>)->Apply(Fill<64>);
BENCHMARK(BM_FixedMaxCopyAssign<double, 128>)->Apply(Fill<128>);
BENCHMARK(BM_FixedMaxMatrixCopyAssign<double, 4, 4>)->Args({4, 4})->Args({3, 2})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixCopyAssign<double, 6, 6>)->Args({6, 6})->Args({4, 3})->Args({2, 1});
BENCHMARK(BM_FixedMaxMatrixCopyAssign<float, 3, 3>)->Args({3, 3})->Args({2, 2});
