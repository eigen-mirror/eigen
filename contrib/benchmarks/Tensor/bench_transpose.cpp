// Benchmarks for raw-buffer transposes through TensorShufflingOp: 2D and batched 3D
// transposes and NCHW <-> NHWC conversions across 1-, 2-, 4-, and 8-byte scalars.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS

#include <benchmark/benchmark.h>
#include <contrib/Eigen/Tensor>
#include <Eigen/ThreadPool>
#include <cstdint>

using namespace Eigen;

namespace {

template <typename T>
T MakeBenchValue(Index i) {
  return static_cast<T>((i * 131 + 7) % 251);
}

template <>
float MakeBenchValue<float>(Index i) {
  return static_cast<float>(i % 251) * 0.25f;
}

template <>
double MakeBenchValue<double>(Index i) {
  return static_cast<double>(i % 251) * 0.25;
}

// Outside the [0, 250] range produced by MakeBenchValue so unwritten outputs fail validation.
constexpr int kOutputSentinel = 255;

template <typename TensorType>
void FillTensor(TensorType& t) {
  using Scalar = typename TensorType::Scalar;
  const Index n = t.size();
  Scalar* data = t.data();
  for (Index i = 0; i < n; ++i) {
    data[i] = MakeBenchValue<Scalar>(i);
  }
}

void SetTransposeCounters(benchmark::State& state, Index total_elements, Index scalar_size) {
  const int64_t items = static_cast<int64_t>(state.iterations()) * total_elements;
  state.SetItemsProcessed(items);
  state.SetBytesProcessed(items * 2 * scalar_size);
}

template <typename T, int Layout>
bool Validate4D_NCHW_to_NHWC(const Tensor<T, 4, Layout>& A, const Tensor<T, 4, Layout>& B, benchmark::State& state) {
  const Index N = A.dimension(0);
  const Index C = A.dimension(1);
  const Index H = A.dimension(2);
  const Index W = A.dimension(3);
  for (Index n = 0; n < N; ++n) {
    for (Index c = 0; c < C; ++c) {
      for (Index h = 0; h < H; ++h) {
        for (Index w = 0; w < W; ++w) {
          if (B(n, h, w, c) != A(n, c, h, w)) {
            state.SkipWithError("validation failed");
            return false;
          }
        }
      }
    }
  }
  return true;
}

template <typename T, int Layout>
bool Validate4D_NHWC_to_NCHW(const Tensor<T, 4, Layout>& A, const Tensor<T, 4, Layout>& B, benchmark::State& state) {
  const Index N = A.dimension(0);
  const Index H = A.dimension(1);
  const Index W = A.dimension(2);
  const Index C = A.dimension(3);
  for (Index n = 0; n < N; ++n) {
    for (Index c = 0; c < C; ++c) {
      for (Index h = 0; h < H; ++h) {
        for (Index w = 0; w < W; ++w) {
          if (B(n, c, h, w) != A(n, h, w, c)) {
            state.SkipWithError("validation failed");
            return false;
          }
        }
      }
    }
  }
  return true;
}

template <typename T, int Layout>
bool Validate3D_021(const Tensor<T, 3, Layout>& A, const Tensor<T, 3, Layout>& B, benchmark::State& state) {
  const Index D0 = A.dimension(0);
  const Index D1 = A.dimension(1);
  const Index D2 = A.dimension(2);
  for (Index i = 0; i < D0; ++i) {
    for (Index j = 0; j < D2; ++j) {
      for (Index k = 0; k < D1; ++k) {
        if (B(i, j, k) != A(i, k, j)) {
          state.SkipWithError("validation failed");
          return false;
        }
      }
    }
  }
  return true;
}

template <typename T, int Layout>
bool Validate2D(const Tensor<T, 2, Layout>& A, const Tensor<T, 2, Layout>& B, benchmark::State& state) {
  const Index Rows = A.dimension(0);
  const Index Cols = A.dimension(1);
  for (Index r = 0; r < Rows; ++r) {
    for (Index c = 0; c < Cols; ++c) {
      if (B(c, r) != A(r, c)) {
        state.SkipWithError("validation failed");
        return false;
      }
    }
  }
  return true;
}

template <typename T, int Layout>
void BM_Transpose4D_NCHW_to_NHWC(benchmark::State& state) {
  const Index N = state.range(0);
  const Index C = state.range(1);
  const Index H = state.range(2);
  const Index W = H;

  Tensor<T, 4, Layout> A(N, C, H, W);
  Tensor<T, 4, Layout> B(N, H, W, C);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 4> perm{{0, 2, 3, 1}};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate4D_NCHW_to_NHWC(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
}

template <typename T, int Layout>
void BM_Transpose4D_NCHW_to_NHWC_ThreadPool(benchmark::State& state) {
  const Index N = state.range(0);
  const Index C = state.range(1);
  const Index H = state.range(2);
  const Index W = H;
  const int threads = static_cast<int>(state.range(3));

  Tensor<T, 4, Layout> A(N, C, H, W);
  Tensor<T, 4, Layout> B(N, H, W, C);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 4> perm{{0, 2, 3, 1}};

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate4D_NCHW_to_NHWC(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
  state.counters["threads"] = threads;
}

template <typename T, int Layout>
void BM_Transpose4D_NHWC_to_NCHW(benchmark::State& state) {
  const Index N = state.range(0);
  const Index C = state.range(1);
  const Index H = state.range(2);
  const Index W = H;

  Tensor<T, 4, Layout> A(N, H, W, C);
  Tensor<T, 4, Layout> B(N, C, H, W);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 4> perm{{0, 3, 1, 2}};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate4D_NHWC_to_NCHW(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
}

template <typename T, int Layout>
void BM_Transpose4D_NHWC_to_NCHW_ThreadPool(benchmark::State& state) {
  const Index N = state.range(0);
  const Index C = state.range(1);
  const Index H = state.range(2);
  const Index W = H;
  const int threads = static_cast<int>(state.range(3));

  Tensor<T, 4, Layout> A(N, H, W, C);
  Tensor<T, 4, Layout> B(N, C, H, W);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 4> perm{{0, 3, 1, 2}};

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate4D_NHWC_to_NCHW(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
  state.counters["threads"] = threads;
}

template <typename T, int Layout>
void BM_Transpose3D_021(benchmark::State& state) {
  const Index D0 = state.range(0);
  const Index D1 = state.range(1);
  const Index D2 = state.range(2);

  Tensor<T, 3, Layout> A(D0, D1, D2);
  Tensor<T, 3, Layout> B(D0, D2, D1);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 3> perm{{0, 2, 1}};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate3D_021(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
}

template <typename T, int Layout>
void BM_Transpose3D_021_ThreadPool(benchmark::State& state) {
  const Index D0 = state.range(0);
  const Index D1 = state.range(1);
  const Index D2 = state.range(2);
  const int threads = static_cast<int>(state.range(3));

  Tensor<T, 3, Layout> A(D0, D1, D2);
  Tensor<T, 3, Layout> B(D0, D2, D1);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 3> perm{{0, 2, 1}};

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate3D_021(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
  state.counters["threads"] = threads;
}

template <typename T, int Layout>
void BM_Transpose2D(benchmark::State& state) {
  const Index Rows = state.range(0);
  const Index Cols = state.range(1);

  Tensor<T, 2, Layout> A(Rows, Cols);
  Tensor<T, 2, Layout> B(Cols, Rows);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 2> perm{{1, 0}};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate2D(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
}

template <typename T, int Layout>
void BM_Transpose2D_ThreadPool(benchmark::State& state) {
  const Index Rows = state.range(0);
  const Index Cols = state.range(1);
  const int threads = static_cast<int>(state.range(2));

  Tensor<T, 2, Layout> A(Rows, Cols);
  Tensor<T, 2, Layout> B(Cols, Rows);
  FillTensor(A);
  B.setConstant(static_cast<T>(kOutputSentinel));
  const array<Index, 2> perm{{1, 0}};

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
  }

  if (!Validate2D(A, B, state)) return;
  SetTransposeCounters(state, A.size(), sizeof(T));
  state.counters["threads"] = threads;
}

BENCHMARK_TEMPLATE(BM_Transpose4D_NCHW_to_NHWC, uint16_t, RowMajor)->Args({4, 32, 256})->Args({1, 4, 16});

BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW, uint16_t, RowMajor)->Args({4, 32, 256})->Args({1, 4, 16});

// Column-major keeps the batch dimension innermost and unpermuted, copying
// contiguous 4-element runs rather than deinterleaving channels like RowMajor.
BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW, uint16_t, ColMajor)->Args({4, 32, 256});

BENCHMARK_TEMPLATE(BM_Transpose4D_NCHW_to_NHWC, uint8_t, RowMajor)
    ->Args({1, 3, 64})
    ->Args({8, 3, 250})
    ->Args({8, 3, 256})
    ->Args({4, 4, 256});

BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW, uint8_t, RowMajor)
    ->Args({1, 3, 64})
    ->Args({8, 3, 250})
    ->Args({8, 3, 256})
    ->Args({4, 4, 256});

BENCHMARK_TEMPLATE(BM_Transpose3D_021, float, RowMajor)->Args({256, 128, 64});

// Cache-resident sizes keep the combined source and destination working set in
// L1 (8-16 KiB) and L2 (128-256 KiB), matching the 2x side-length scaling used
// for the large cases between 1-/2-byte and 4-/8-byte scalars.
BENCHMARK_TEMPLATE(BM_Transpose2D, uint16_t, RowMajor)
    ->Args({64, 64})
    ->Args({256, 256})
    ->Args({2048, 2048})
    ->Args({2047, 2049});
BENCHMARK_TEMPLATE(BM_Transpose2D, uint8_t, RowMajor)
    ->Args({64, 64})
    ->Args({256, 256})
    ->Args({2048, 2048})
    ->Args({2047, 2049});
BENCHMARK_TEMPLATE(BM_Transpose2D, float, RowMajor)
    ->Args({4, 4})
    ->Args({32, 32})
    ->Args({128, 128})
    ->Args({1024, 1024})
    ->Args({1023, 1025});
BENCHMARK_TEMPLATE(BM_Transpose2D, double, RowMajor)->Args({32, 32})->Args({128, 128})->Args({1024, 1024});

BENCHMARK_TEMPLATE(BM_Transpose4D_NCHW_to_NHWC_ThreadPool, uint16_t, RowMajor)
    ->Args({4, 32, 256, 1})
    ->Args({4, 32, 256, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW_ThreadPool, uint16_t, RowMajor)
    ->Args({4, 32, 256, 1})
    ->Args({4, 32, 256, 8})
    ->UseRealTime();

// Column-major keeps the batch dimension innermost and unpermuted, copying
// contiguous 4-element runs rather than deinterleaving channels like RowMajor.
BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW_ThreadPool, uint16_t, ColMajor)
    ->Args({4, 32, 256, 1})
    ->Args({4, 32, 256, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose4D_NCHW_to_NHWC_ThreadPool, uint8_t, RowMajor)
    ->Args({8, 3, 256, 1})
    ->Args({8, 3, 256, 8})
    ->Args({4, 4, 256, 1})
    ->Args({4, 4, 256, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose4D_NHWC_to_NCHW_ThreadPool, uint8_t, RowMajor)
    ->Args({8, 3, 256, 1})
    ->Args({8, 3, 256, 8})
    ->Args({4, 4, 256, 1})
    ->Args({4, 4, 256, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose3D_021_ThreadPool, float, RowMajor)
    ->Args({256, 128, 64, 1})
    ->Args({256, 128, 64, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose2D_ThreadPool, uint16_t, RowMajor)
    ->Args({2048, 2048, 1})
    ->Args({2048, 2048, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose2D_ThreadPool, uint8_t, RowMajor)
    ->Args({2048, 2048, 1})
    ->Args({2048, 2048, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose2D_ThreadPool, float, RowMajor)
    ->Args({1024, 1024, 1})
    ->Args({1024, 1024, 8})
    ->UseRealTime();

BENCHMARK_TEMPLATE(BM_Transpose2D_ThreadPool, double, RowMajor)
    ->Args({1024, 1024, 1})
    ->Args({1024, 1024, 8})
    ->UseRealTime();

}  // namespace
