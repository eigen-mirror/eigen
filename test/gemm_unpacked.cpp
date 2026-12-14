// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The size bound under test is the real one, not the one scaled to the test suite's cache model.
#define EIGEN_NO_DEBUG_SMALL_PRODUCT_BLOCKS
#include "main.h"
#include "product_test_helpers.h"

#include <array>
#include <functional>

// Row counts on both sides of every packet-count boundary of the row cover: one to seven packets of each width, a
// row short of and a row past each.
template <typename Scalar>
std::vector<Index> row_counts() {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  std::vector<Index> rows;
  for (Index r = Kernel::kMinRows; r <= 2 * Kernel::kFull + 1; ++r) rows.push_back(r);
  for (Index packets = 3; packets <= 7; ++packets)
    for (Index offset : {-1, 0, 1}) rows.push_back(packets * Kernel::kFull + offset);
  return rows;
}

// gemm_unpacked_kernel::run on blocks of larger matrices, in each mode and rhs order, against the lazy product.
template <typename Scalar, int RhsOrder>
void kernel_shapes(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  std::vector<Index> col_counts;
  for (Index c = Kernel::kMinCols; c <= 2 * Kernel::kCols + 1; ++c) col_counts.push_back(c);
  col_counts.push_back(3 * Kernel::kCols + 3);
  for (Index m : row_counts<Scalar>()) {
    for (Index n : col_counts) {
      for (Index k : {1, 2, 3, 5, 8, 17}) {
        const Lhs lhs = Lhs::Random(m + 3, k + 2);
        const Rhs rhs = Rhs::Random(k + 3, n + 2);
        const auto a = lhs.block(2, 1, m, k);
        const auto b = rhs.block(1, 2, k, n);
        const Index res_stride = m + 5;
        for (const bool overwrite : {false, true}) {
          const Scalar alpha = overwrite ? Scalar(-0.75) : Scalar(1);
          Lhs storage = Lhs::Random(res_stride, n + 2);
          const Lhs original = storage;
          const Lhs c0 = overwrite ? Lhs::Zero(m, n).eval() : storage.block(3, 1, m, n).eval();
          const Lhs expected = c0 + alpha * a.lazyProduct(b);
          Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/&a.coeffRef(0, 0),
                       /*lhsStride=*/a.outerStride(), /*rhs=*/&b.coeffRef(0, 0),
                       /*rhsDepthStride=*/RhsOrder == ColMajor ? Index(1) : b.outerStride(),
                       /*rhsColStride=*/RhsOrder == ColMajor ? b.outerStride() : Index(1),
                       /*res=*/&storage.coeffRef(3, 1), /*resStride=*/res_stride, /*alpha=*/alpha});
          VERIFY(verifyProductUpdateCoeffwise(storage.block(3, 1, m, n), expected, alpha, a, b, c0));
          VERIFY(strided_block_gaps_untouched(storage, original, 3 + res_stride, m, n, 1, res_stride));
        }
      }
    }
  }
}
template <typename Scalar, int RhsOrder>
void kernel_shapes(std::false_type) {}

// A coefficient of the result has the same bits whatever the rows and columns of the product it is computed in: each
// one is the same sum over the depth, whichever packet group, column block and packet width holds it.
template <typename Scalar, int RhsOrder>
void kernel_rounding_ignores_shape(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  const Index rows = 7 * Kernel::kFull + 1, cols = 3 * Kernel::kCols + 3, k = 19;
  const Lhs a = Lhs::Random(rows, k);
  const Rhs b = Rhs::Random(k, cols);
  const Lhs c0 = Lhs::Random(rows, cols);
  // The m x n product whose first coefficient is (row, col) of the whole one.
  auto run = [&](Index row, Index col, Index m, Index n, Lhs& c) {
    Kernel::run({/*overwrite=*/false, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/&a.coeffRef(row, 0),
                 /*lhsStride=*/a.outerStride(), /*rhs=*/&b.coeffRef(0, col),
                 /*rhsDepthStride=*/RhsOrder == ColMajor ? Index(1) : b.outerStride(),
                 /*rhsColStride=*/RhsOrder == ColMajor ? b.outerStride() : Index(1), /*res=*/&c.coeffRef(row, col),
                 /*resStride=*/c.outerStride(), /*alpha=*/Scalar(-0.75)});
  };
  Lhs whole = c0;
  run(0, 0, rows, cols, whole);
  for (Index m : row_counts<Scalar>()) {
    for (Index n : {Index(Kernel::kMinCols), Index(Kernel::kCols + 1), Index(2 * Kernel::kCols + 3), cols}) {
      for (Index row : {Index(0), (rows - m) / 2, rows - m}) {
        for (Index col : {Index(0), cols - n}) {
          Lhs part = c0;
          run(row, col, m, n, part);
          VERIFY(bitwise_equal(part.block(row, col, m, n), whole.block(row, col, m, n)));
        }
      }
    }
  }
}
template <typename Scalar, int RhsOrder>
void kernel_rounding_ignores_shape(std::false_type) {}

// Overwriting computes what accumulating into a zeroed result does, bit for bit. A NaN row of A or column of B reaches
// only the coefficients of C it enters, also where two packets share the row and where two column blocks share the
// column.
template <typename Scalar>
void kernel_overwrite_and_nan(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  const Index k = 5;
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  // Column counts whose last block moves left by one, two and three columns.
  for (Index n : {Index(Kernel::kMinCols + 3), Index(Kernel::kMinCols + 2), Index(Kernel::kCols + 1)})
    for (Index m : row_counts<Scalar>()) {
      const Mat a = Mat::Random(m, k), b = Mat::Random(k, n);
      auto run = [&](bool overwrite, const Mat& lhs, const Mat& rhs, Mat& c) {
        Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/lhs.data(), /*lhsStride=*/m,
                     /*rhs=*/rhs.data(), /*rhsDepthStride=*/Index(1), /*rhsColStride=*/k, /*res=*/c.data(),
                     /*resStride=*/m, /*alpha=*/Scalar(-0.75)});
      };
      Mat accumulated = Mat::Zero(m, n), overwritten = Mat::Random(m, n);
      run(false, a, b, accumulated);
      run(true, a, b, overwritten);
      VERIFY(bitwise_equal(overwritten, accumulated));

      // True where `actual` is NaN at exactly the coefficients `is_nan` names and has the bits of `accumulated`
      // elsewhere.
      auto nan_only_where = [&](const Mat& actual, const std::function<bool(Index, Index)>& is_nan) {
        for (Index j = 0; j < n; ++j)
          for (Index i = 0; i < m; ++i)
            if (is_nan(i, j) ? !(numext::isnan)(actual(i, j)) : !test::biteq(actual(i, j), accumulated(i, j)))
              return false;
        return true;
      };
      for (Index row = 0; row < m; ++row) {
        Mat special = a;
        special.row(row).setConstant(nan);
        Mat c = Mat::Zero(m, n);
        run(false, special, b, c);
        VERIFY(nan_only_where(c, [row](Index i, Index) { return i == row; }));
      }
      // The moved-left column block computes the columns before its first stored one a second time.
      for (Index col = 0; col < n; ++col) {
        Mat special = b;
        special.col(col).setConstant(nan);
        Mat c = Mat::Zero(m, n);
        run(false, a, special, c);
        VERIFY(nan_only_where(c, [col](Index, Index j) { return j == col; }));
      }
    }
}
template <typename Scalar>
void kernel_overwrite_and_nan(std::false_type) {}

// The gate's thresholds are tuning, so only its structure is pinned here: the minimum shape, gaps between columns
// counting toward the L1 span, the dense tier past L1, unknown caches, and no overflow at extreme sizes and strides.
template <typename Scalar>
void size_gate(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  const Index min_rows = Kernel::kMinRows, min_cols = Kernel::kMinCols;
  const Index huge = NumTraits<Index>::highest(), lowest = NumTraits<Index>::lowest();
  auto wins = [](Index rows, Index cols, Index depth, Index lhs_stride, Index rhs_depth_stride, Index rhs_col_stride,
                 Index res_stride) {
    return internal::gemm_unpacked_wins<Scalar, Index>(rows, cols, depth, lhs_stride, rhs_depth_stride, rhs_col_stride,
                                                       res_stride);
  };
  // Operands with no gap between their columns, the rhs column-major.
  auto contiguous = [&](Index rows, Index cols, Index depth) { return wins(rows, cols, depth, rows, 1, depth, rows); };
  std::ptrdiff_t l1, l2, l3, l3_per_cpu;
  internal::manage_caching_sizes(GetAction, &l1, &l2, &l3, &l3_per_cpu);
  setCpuCacheSizes(32 * 1024, 256 * 1024, l3);
  const Index bound = Index(l1CacheSize() / std::ptrdiff_t(sizeof(Scalar)));

  VERIFY(contiguous(min_rows, min_cols, 1));
  VERIFY(!contiguous(min_rows - 1, min_cols, 1));
  VERIFY(!contiguous(min_rows, min_cols - 1, 1));
  // An lhs with a power-of-two stride runs unpacked while its span fits in L1, and packs past it.
  const Index stride = 128, deep = bound / stride + 2;
  VERIFY(wins(min_rows, min_cols, 8, stride, 1, 8, min_rows));
  VERIFY(!wins(min_rows, min_cols, deep, stride, 1, deep, min_rows));
  // A single column of the lhs leaves no gap whatever its stride; a reversed stride has the span of its magnitude.
  VERIFY(wins(min_rows, min_cols, 1, huge, 1, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 1, lowest, lowest, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 2, -stride, 1, -stride, -stride));
  VERIFY(!wins(min_rows, min_cols, 2, -bound, 1, 2, min_rows));
  // Past L1: contiguous operands of 36-48 KB run unpacked except on AArch64; a gap or four times the size packs.
  const Index n = sizeof(Scalar) == 4 ? 96 : 72;
#if EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON)
  VERIFY(!contiguous(n, n, n));
#else
  VERIFY(contiguous(n, n, n));
  VERIFY(wins(n, n, n, n, n, 1, n));
#endif
  VERIFY(!wins(n, n, n, n + 1, 1, n, n));
  VERIFY(!contiguous(2 * n, 2 * n, 2 * n));
  // Sizes and strides whose products overflow Index, here and in a narrower index type.
  VERIFY(!contiguous(huge, min_cols, 1));
  VERIFY(!contiguous(min_rows, huge, 1));
  VERIFY(!contiguous(min_rows, min_cols, huge));
  VERIFY(!wins(min_rows, min_cols, 2, huge, 1, 2, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, min_rows, huge, 1, min_rows));
  VERIFY(!wins(min_rows, min_cols, 2, lowest, 1, 2, min_rows));
  VERIFY(!wins(huge, huge, huge, huge, huge, huge, huge));
  const int top = NumTraits<int>::highest();
  VERIFY(!(internal::gemm_unpacked_wins<Scalar, int>(top, top, top, top, top, top, top)));
  VERIFY(!(internal::gemm_unpacked_wins<Scalar, int>(int(min_rows), int(min_cols), 2, top, top, top, top)));
  // Caches of unknown size admit nothing.
  setCpuCacheSizes(0, 0, 0);
  VERIFY(!contiguous(min_rows, min_cols, 1));
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
}
template <typename Scalar>
void size_gate(std::false_type) {}

// Public assignment and accumulation of products the gate admits have the kernel's bits.
// A row-major result is the transposed product, C^T = B^T * A^T.
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder>
void entry_points_reach_kernel(std::true_type) {
  STATIC_CHECK((ResOrder == ColMajor ? LhsOrder == ColMajor : RhsOrder == RowMajor));
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index>;
  using Lhs = Matrix<Scalar, Dynamic, Dynamic, LhsOrder>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  using Res = Matrix<Scalar, Dynamic, Dynamic, ResOrder>;
  const bool transposed = ResOrder == RowMajor;
  const bool rhs_col_major = transposed ? LhsOrder == RowMajor : RhsOrder == ColMajor;
  // A product on several threads packs.
  const int threads = nbThreads();
  setNbThreads(1);
  // Shapes are in kernel order. Transpose the public product for a row-major result.
  const Index full = numext::maxi(Index(Kernel::kFull), Index(Kernel::kCols)), block = Kernel::kCols;
  const std::array<Index, 3> shapes[] = {
      {17, 24, 31}, {17, 24, 1}, {2 * full + 1, Index(Kernel::kMinCols), 40}, {5 * full - 1, block + 1, 7}};
  for (const auto& shape : shapes) {
    const Index rows = numext::maxi(shape[0], Index(Kernel::kMinRows));
    const Index m = transposed ? shape[1] : rows, n = transposed ? rows : shape[1], k = shape[2];
    VERIFY(m + n + k >= EIGEN_GEMM_TO_COEFFBASED_THRESHOLD);
    const Lhs lhs = Lhs::Random(m + 2, k + 3);
    const Rhs rhs = Rhs::Random(k + 2, n + 3);
    const auto a = lhs.block(1, 1, m, k);
    const auto b = rhs.block(1, 1, k, n);
    const Res c0 = Res::Random(m, n);
    Res from_kernel = c0, c = c0;
    const Index rhs_stride = transposed ? a.outerStride() : b.outerStride();
    typename Kernel::Operands op = {/*overwrite=*/false,
                                    /*rows=*/rows,
                                    /*cols=*/shape[1],
                                    /*depth=*/k,
                                    /*lhs=*/transposed ? b.data() : a.data(),
                                    /*lhsStride=*/transposed ? b.outerStride() : a.outerStride(),
                                    /*rhs=*/transposed ? a.data() : b.data(),
                                    /*rhsDepthStride=*/rhs_col_major ? Index(1) : rhs_stride,
                                    /*rhsColStride=*/rhs_col_major ? rhs_stride : Index(1),
                                    /*res=*/from_kernel.data(),
                                    /*resStride=*/from_kernel.outerStride(),
                                    /*alpha=*/Scalar(-0.75)};
    VERIFY((internal::gemm_unpacked_wins<Scalar, Index>(op.rows, op.cols, op.depth, op.lhsStride, op.rhsDepthStride,
                                                        op.rhsColStride, op.resStride)));
    // With a single depth step, the unused strides need not be valid pointer offsets.
    if (op.depth == 1) {
      op.lhsStride = NumTraits<Index>::highest();
      if (!rhs_col_major) op.rhsDepthStride = NumTraits<Index>::highest();
    }
    for (bool overwrite : {false, true}) {
      op.overwrite = overwrite;
      op.alpha = overwrite ? Scalar(1) : Scalar(-0.75);
      Kernel::run(op);
      if (overwrite)
        c.noalias() = a * b;
      else
        c.noalias() += op.alpha * a * b;
#ifdef EIGEN_USE_BLAS
      // External GEMM can sum in a different order.
      const Res initial = overwrite ? Res::Zero(m, n).eval() : c0;
      VERIFY(verifyProductUpdateCoeffwise(c, from_kernel, op.alpha, a, b, initial));
#else
      VERIFY(bitwise_equal(c, from_kernel));
#endif
    }
  }
  setNbThreads(threads);
}
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder>
void entry_points_reach_kernel(std::false_type) {}

template <typename Scalar>
void unpacked_kernel() {
  using Available = internal::bool_constant<internal::gemm_unpacked_kernel<Scalar, Index>::kAvailable>;
  kernel_shapes<Scalar, ColMajor>(Available());
  kernel_shapes<Scalar, RowMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, ColMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, RowMajor>(Available());
  kernel_overwrite_and_nan<Scalar>(Available());
  size_gate<Scalar>(Available());
}

template <typename Scalar>
void entry_points() {
  using Reached = internal::bool_constant<internal::gemm_has_unpacked_kernel<Scalar, Scalar, Index>::value>;
  entry_points_reach_kernel<Scalar, ColMajor, ColMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, RowMajor, RowMajor, RowMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, RowMajor>(Reached());
}

EIGEN_DECLARE_TEST(gemm_unpacked) {
  // The scalars that never take the kernel, whatever the target.
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<std::complex<float>, std::complex<float>, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<std::complex<double>, std::complex<double>, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<long double, long double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<float, double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<int, int, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<half, half, Index>::value));
  // float and double take it exactly where the target opts in and the kernel has a row cover.
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<float, Index>::kAvailable)));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<double, Index>::kAvailable)));
#if ((EIGEN_ARCH_x86_64 && defined(EIGEN_VECTORIZE_SSE2)) || (EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON))) && \
    (EIGEN_COMP_GNUC_STRICT || EIGEN_COMP_CLANG)
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value));
#endif

  CALL_SUBTEST_1(unpacked_kernel<float>());
  CALL_SUBTEST_2(unpacked_kernel<double>());
  CALL_SUBTEST_3(entry_points<float>());
  CALL_SUBTEST_4(entry_points<double>());
}
