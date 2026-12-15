// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Products small enough that packing the operands is a visible share of the call, on operands whose leading
// dimension differs from their row count, as the blocks of a larger matrix have.

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

#ifndef SCALAR
#define SCALAR float
#endif

using Scalar = SCALAR;

template <typename A, typename B, typename C>
EIGEN_DONT_INLINE void gemm(const A& a, const B& b, C& c) {
  c.noalias() += a * b;
}

template <typename A, typename B, typename C>
EIGEN_DONT_INLINE void gemm_assign(const A& a, const B& b, C& c) {
  c.noalias() = a * b;
}

// Sampled coefficients of c = a * b: |c(i,j) - sum_q a(i,q) b(q,j)| <= 8 p eps sum_q |a(i,q)| |b(q,j)|, p the depth.
template <typename Lhs, typename Rhs, typename Res>
static bool gemm_result_ok(const Lhs& a, const Rhs& b, const Res& c) {
  for (Index i : {Index(0), a.rows() / 2, a.rows() - 1}) {
    for (Index j : {Index(0), b.cols() / 2, b.cols() - 1}) {
      Scalar expected(0);
      NumTraits<Scalar>::Real scale(0);
      for (Index p = 0; p < a.cols(); ++p) {
        expected += a(i, p) * b(p, j);
        scale += numext::abs(a(i, p)) * numext::abs(b(p, j));
      }
      if (!(numext::isfinite)(scale) ||
          !(numext::abs(c(i, j) - expected) <= 8 * a.cols() * NumTraits<Scalar>::epsilon() * scale))
        return false;
    }
  }
  return true;
}

// c = a * b (Assign) or c += a * b for an m x p matrix a and a p x n matrix b. Every operand is a block of a matrix
// whose outer stride is `stride`, or the block's own inner size when that is 0. b is stored in RhsOrder; a and c are
// column-major.
template <int RhsOrder, bool Assign>
static void eigen_gemm(benchmark::State& state, Index m, Index n, Index p, Index stride) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  auto outer = [stride](Index inner) { return stride ? stride : inner; };
  const Index rhs_inner = RhsOrder == ColMajor ? p : n, rhs_outer = RhsOrder == ColMajor ? n : p;
  const Mat a_storage = Mat::Random(outer(m), p);
  const Mat b_storage = Mat::Random(outer(rhs_inner), rhs_outer);
  Mat c_storage = Mat::Constant(outer(m), n, Scalar(Assign ? 7 : 0));
  Map<const Mat, 0, OuterStride<>> a(a_storage.data(), m, p, OuterStride<>(outer(m)));
  Map<const Rhs, 0, OuterStride<>> b(b_storage.data(), p, n, OuterStride<>(outer(rhs_inner)));
  Map<Mat, 0, OuterStride<>> c(c_storage.data(), m, n, OuterStride<>(outer(m)));
  // Validated through the timed operation, assignment from a nonzero c so that a coefficient it misses shows.
  if (Assign)
    gemm_assign(a, b, c);
  else
    gemm(a, b, c);
  if (!gemm_result_ok(a, b, c)) {
    state.SkipWithError("GEMM result check failed");
    return;
  }
  for (auto _ : state) {
    if (Assign)
      gemm_assign(a, b, c);
    else
      gemm(a, b, c);
    benchmark::DoNotOptimize(c_storage.data());
    benchmark::ClobberMemory();
  }
  state.counters["GFLOPS"] =
      benchmark::Counter((NumTraits<Scalar>::IsComplex ? 8.0 : 2.0) * double(m) * double(n) * double(p),
                         benchmark::Counter::kIsIterationInvariantRate, benchmark::Counter::kIs1000);
}

// range(0): the size of all three dimensions; range(1): the outer stride.
template <int RhsOrder, bool Assign>
static void square(benchmark::State& state) {
  eigen_gemm<RhsOrder, Assign>(state, state.range(0), state.range(0), state.range(0), state.range(1));
}

static void BM_EigenGemmSmall(benchmark::State& state) { square<ColMajor, false>(state); }
static void BM_EigenGemmSmallAssign(benchmark::State& state) { square<ColMajor, true>(state); }
static void BM_EigenGemmSmallRowMajorRhs(benchmark::State& state) { square<RowMajor, false>(state); }
// range(0), range(1), range(2): rows, columns, depth; range(3): the outer stride.
static void BM_EigenGemmSmallShape(benchmark::State& state) {
  eigen_gemm<ColMajor, false>(state, state.range(0), state.range(1), state.range(2), state.range(3));
}

// Sizes on both sides of a packet and of a register block, and the strides that put every column of an operand in
// the same cache set.
// clang-format off
#define SMALL_GEMM_SIZES \
    ->ArgsProduct({{8, 12, 16, 20, 24, 28, 31, 32, 33, 40, 48, 56, 64, 72, 80, 96, 100, 128, 160, 192, 256}, {0}}) \
    ->ArgsProduct({{16, 32, 48, 64, 96, 128}, {512, 4096}})
// clang-format on

BENCHMARK(BM_EigenGemmSmall) SMALL_GEMM_SIZES;
BENCHMARK(BM_EigenGemmSmallAssign) SMALL_GEMM_SIZES;
BENCHMARK(BM_EigenGemmSmallRowMajorRhs) SMALL_GEMM_SIZES;
BENCHMARK(BM_EigenGemmSmallShape)
    ->ArgsProduct({{16, 32}, {16, 32}, {256, 1024}, {0, 4096}})
    ->ArgsProduct({{256, 1024}, {16, 32}, {16, 32}, {0, 4096}})
    ->ArgsProduct({{16, 32}, {256, 1024}, {16, 32}, {0, 4096}})
    // Single packets and both sides of an eight-column block boundary.
    ->ArgsProduct({{2, 4, 8, 16}, {32}, {32, 128, 256}, {0}})
    ->ArgsProduct({{4, 8, 16}, {7, 8, 9, 13, 15, 17}, {64}, {0}})
    ->ArgsProduct({{7, 8, 9, 12, 16}, {4, 8, 12}, {16, 32}, {0}});
