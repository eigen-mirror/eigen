// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The size bound under test is the real one, not the one scaled to the test suite's cache model.
#define EIGEN_NO_DEBUG_SMALL_PRODUCT_BLOCKS
// Counts the products that run on the unpacked kernel.
long g_unpacked_runs = 0;
#define EIGEN_GEMM_UNPACKED_KERNEL_PLUGIN ++g_unpacked_runs;
#include "main.h"
#include "product_test_helpers.h"

#include <array>
#include <functional>

// A scale whose real and imaginary parts both differ from zero where the scalar is complex.
template <typename Real>
Real with_imag(const Real& x) {
  return x;
}
template <typename Real>
std::complex<Real> with_imag(const std::complex<Real>& x) {
  return std::complex<Real>(x.real(), Real(0.5));
}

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

// gemm_unpacked_kernel::run on blocks of larger matrices, in each mode and rhs order, against the lazy product of the
// factors, each conjugated as the kernel is told.
template <typename Scalar, int RhsOrder, bool ConjugateLhs = false, bool ConjugateRhs = false>
void kernel_shapes(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index, ConjugateLhs, ConjugateRhs>;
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
        const auto& x = a.template conjugateIf<ConjugateLhs>();
        const auto& y = b.template conjugateIf<ConjugateRhs>();
        const Index res_stride = m + 5;
        for (const bool overwrite : {false, true}) {
          const Scalar alpha = overwrite ? with_imag(Scalar(-0.75)) : Scalar(1);
          Lhs storage = Lhs::Random(res_stride, n + 2);
          const Lhs original = storage;
          const Lhs c0 = overwrite ? Lhs::Zero(m, n).eval() : storage.block(3, 1, m, n).eval();
          const Lhs expected = c0 + alpha * x.lazyProduct(y);
          Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/&a.coeffRef(0, 0),
                       /*lhsStride=*/a.outerStride(), /*rhs=*/&b.coeffRef(0, 0),
                       /*rhsDepthStride=*/RhsOrder == ColMajor ? Index(1) : b.outerStride(),
                       /*rhsColStride=*/RhsOrder == ColMajor ? b.outerStride() : Index(1),
                       /*res=*/&storage.coeffRef(3, 1), /*resStride=*/res_stride, /*alpha=*/alpha});
          VERIFY(verifyProductUpdateCoeffwise(storage.block(3, 1, m, n), expected, alpha, x, y, c0));
          VERIFY(strided_block_gaps_untouched(storage, original, 3 + res_stride, m, n, 1, res_stride));
        }
      }
    }
  }
}
template <typename Scalar, int RhsOrder, bool ConjugateLhs = false, bool ConjugateRhs = false>
void kernel_shapes(std::false_type) {}

// A coefficient of the result has the same bits whatever the rows and columns of the product it is computed in: each
// one is the same sum over the depth, whichever packet group, column block and packet width holds it.
template <typename Scalar, int RhsOrder, bool ConjugateLhs = false, bool ConjugateRhs = false>
void kernel_rounding_ignores_shape(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index, ConjugateLhs, ConjugateRhs>;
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
                 /*resStride=*/c.outerStride(), /*alpha=*/with_imag(Scalar(-0.75))});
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
template <typename Scalar, int RhsOrder, bool ConjugateLhs = false, bool ConjugateRhs = false>
void kernel_rounding_ignores_shape(std::false_type) {}

// Overwriting computes what accumulating into a zeroed result does, bit for bit. A NaN row of A or column of B reaches
// only the coefficients of C it enters, also where two packets share the row and where two column blocks share the
// column.
template <typename Scalar, bool ConjugateLhs = false, bool ConjugateRhs = false>
void kernel_overwrite_and_nan(std::true_type) {
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index, ConjugateLhs, ConjugateRhs>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  const Index k = 5;
  // In the real part alone where the scalar is complex: a finite factor then carries it to both parts.
  const Scalar nan(std::numeric_limits<typename NumTraits<Scalar>::Real>::quiet_NaN());
  // Column counts whose last block moves left by one, two and three columns.
  for (Index n : {Index(Kernel::kMinCols + 3), Index(Kernel::kMinCols + 2), Index(Kernel::kCols + 1)})
    for (Index m : row_counts<Scalar>()) {
      const Mat a = Mat::Random(m, k), b = Mat::Random(k, n);
      auto run = [&](bool overwrite, const Mat& lhs, const Mat& rhs, Mat& c) {
        Kernel::run({/*overwrite=*/overwrite, /*rows=*/m, /*cols=*/n, /*depth=*/k, /*lhs=*/lhs.data(), /*lhsStride=*/m,
                     /*rhs=*/rhs.data(), /*rhsDepthStride=*/Index(1), /*rhsColStride=*/k, /*res=*/c.data(),
                     /*resStride=*/m, /*alpha=*/with_imag(Scalar(-0.75))});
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
template <typename Scalar, bool ConjugateLhs = false, bool ConjugateRhs = false>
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
  // Cap the dense tier at L1 while testing the L1 boundary, even for wide packets.
  setCpuCacheSizes(32 * 1024, 128 * 1024, l3);
  const Index bound = Index(l1CacheSize() / std::ptrdiff_t(sizeof(Scalar)));

  VERIFY(contiguous(min_rows, min_cols, 1));
  VERIFY(!contiguous(min_rows - 1, min_cols, 1));
  VERIFY(!contiguous(min_rows, min_cols - 1, 1));
  // The wider of the lhs (rows x depth) and the rhs (depth x cols) reaches L1 first. min_rows is a quarter packet,
  // which exceeds min_cols on SVE and RVV, so there the lhs is the wider.
  const Index max_depth = bound / numext::maxi(min_rows, min_cols);
  VERIFY(contiguous(min_rows, min_cols, max_depth));
  VERIFY(!contiguous(min_rows, min_cols, max_depth + 1));
  // An lhs with a power-of-two stride runs unpacked while its span fits in L1, and packs past it.
  const Index stride = 128, deep = bound / stride + 2;
  VERIFY(wins(min_rows, min_cols, 8, stride, 1, 8, min_rows));
  VERIFY(!wins(min_rows, min_cols, deep, stride, 1, deep, min_rows));
  // A single column of the lhs leaves no gap whatever its stride; a reversed stride has the span of its magnitude.
  VERIFY(wins(min_rows, min_cols, 1, huge, 1, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 1, lowest, lowest, 1, min_rows));
  VERIFY(wins(min_rows, min_cols, 2, -stride, 1, -stride, -stride));
  VERIFY(!wins(min_rows, min_cols, 2, -bound, 1, 2, min_rows));
  setCpuCacheSizes(32 * 1024, 256 * 1024, l3);
  // Past L1: contiguous real operands of 36-48 KB run unpacked except on AArch64; a gap or four times the size packs.
  const Index n = sizeof(Scalar) == 4 ? 96 : 72;
#if EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON)
  constexpr bool dense = false;
#else
  constexpr bool dense = !NumTraits<Scalar>::IsComplex;
#endif
  VERIFY(contiguous(n, n, n) == dense);
  VERIFY(wins(n, n, n, n, n, 1, n) == dense);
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
// A row-major result is the transposed product, C^T = B^T * A^T, which swaps the conjugations with the factors.
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder, bool ConjugateLhs = false,
          bool ConjugateRhs = false>
void entry_points_reach_kernel(std::true_type) {
  STATIC_CHECK((ResOrder == ColMajor ? LhsOrder == ColMajor : RhsOrder == RowMajor));
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index, (ResOrder == RowMajor ? ConjugateRhs : ConjugateLhs),
                                                (ResOrder == RowMajor ? ConjugateLhs : ConjugateRhs)>;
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
  // The packed kernel scales the sum of each depth block by alpha, the unpacked one the whole sum. Past a depth block
  // the two round differently even where they sum in the same order, as the complex kernels do. Operands that deep
  // fill L1, so they are whole matrices.
  const Index few = numext::maxi(Index(Kernel::kMinRows), Index(2));
  const Index deep = Index(l1CacheSize() / std::ptrdiff_t(sizeof(Scalar))) / numext::maxi(few, Index(Kernel::kMinCols));
  const std::array<Index, 3> shapes[] = {{17, 24, 31},
                                         {few, Index(Kernel::kMinCols), deep},
                                         {17, 24, 1},
                                         {2 * full + 1, Index(Kernel::kMinCols), 40},
                                         {5 * full - 1, block + 1, 7}};
  for (const auto& shape : shapes) {
    const Index rows = numext::maxi(shape[0], Index(Kernel::kMinRows));
    const Index m = transposed ? shape[1] : rows, n = transposed ? rows : shape[1], k = shape[2];
    VERIFY(m + n + k >= EIGEN_GEMM_TO_COEFFBASED_THRESHOLD);
    const Index pad = k == deep ? 0 : 1;
    const Lhs lhs = Lhs::Random(m + 2 * pad, k + 3 * pad);
    const Rhs rhs = Rhs::Random(k + 2 * pad, n + 3 * pad);
    const auto a = lhs.block(pad, pad, m, k);
    const auto b = rhs.block(pad, pad, k, n);
    const auto& x = a.template conjugateIf<ConjugateLhs>();
    const auto& y = b.template conjugateIf<ConjugateRhs>();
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
                                    /*alpha=*/with_imag(Scalar(-0.75))};
    VERIFY((internal::gemm_unpacked_wins<Scalar, Index>(op.rows, op.cols, op.depth, op.lhsStride, op.rhsDepthStride,
                                                        op.rhsColStride, op.resStride)));
    // With a single depth step, the unused strides need not be valid pointer offsets.
    if (op.depth == 1) {
      op.lhsStride = NumTraits<Index>::highest();
      if (!rhs_col_major) op.rhsDepthStride = NumTraits<Index>::highest();
    }
    for (bool overwrite : {false, true}) {
      op.overwrite = overwrite;
      op.alpha = overwrite ? Scalar(1) : with_imag(Scalar(-0.75));
      Kernel::run(op);
      if (overwrite)
        c.noalias() = x * y;
      else
        c.noalias() += op.alpha * x * y;
#ifdef EIGEN_USE_BLAS
      // External GEMM can sum in a different order.
      const Res initial = overwrite ? Res::Zero(m, n).eval() : c0;
      VERIFY(verifyProductUpdateCoeffwise(c, from_kernel, op.alpha, x, y, initial));
#else
      VERIFY(bitwise_equal(c, from_kernel));
#endif
    }
  }
  setNbThreads(threads);
}
template <typename Scalar, int LhsOrder, int RhsOrder, int ResOrder, bool ConjugateLhs = false,
          bool ConjugateRhs = false>
void entry_points_reach_kernel(std::false_type) {}

template <typename Scalar>
void unpacked_kernel() {
  using Available = internal::bool_constant<internal::gemm_unpacked_kernel<Scalar, Index>::kAvailable>;
  kernel_shapes<Scalar, ColMajor>(Available());
  kernel_shapes<Scalar, RowMajor>(Available());
  // Conjugated factors, which only a complex product has.
  using Conjugates = internal::bool_constant<(Available::value && NumTraits<Scalar>::IsComplex)>;
  kernel_shapes<Scalar, RowMajor, false, true>(Conjugates());
  kernel_shapes<Scalar, ColMajor, true, false>(Conjugates());
  kernel_shapes<Scalar, RowMajor, true, true>(Conjugates());
  kernel_rounding_ignores_shape<Scalar, ColMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, RowMajor>(Available());
  kernel_rounding_ignores_shape<Scalar, ColMajor, true, true>(Conjugates());
  kernel_overwrite_and_nan<Scalar>(Available());
  kernel_overwrite_and_nan<Scalar, true, false>(Conjugates());
  kernel_overwrite_and_nan<Scalar, false, true>(Conjugates());
  size_gate<Scalar>(Available());
}

template <typename Scalar>
void entry_points() {
  using Reached = internal::bool_constant<internal::gemm_has_unpacked_kernel<Scalar, Scalar, Index>::value>;
  entry_points_reach_kernel<Scalar, ColMajor, ColMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, ColMajor>(Reached());
  entry_points_reach_kernel<Scalar, RowMajor, RowMajor, RowMajor>(Reached());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, RowMajor>(Reached());
  using Conjugates = internal::bool_constant<(Reached::value && NumTraits<Scalar>::IsComplex)>;
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, ColMajor, false, true>(Conjugates());
  entry_points_reach_kernel<Scalar, ColMajor, ColMajor, ColMajor, true, false>(Conjugates());
  entry_points_reach_kernel<Scalar, RowMajor, RowMajor, RowMajor, true, true>(Conjugates());
  entry_points_reach_kernel<Scalar, ColMajor, RowMajor, RowMajor, true, false>(Conjugates());
}

// The complex kernel against the lazy product, directly and through the public products, which must reach it: the
// packed kernel rounds these shapes alike. A NaN row of A and column of B reach only their row and column of C, and
// overwriting a NaN C does not read it.
template <typename Scalar, int RhsOrder, bool ConjugateLhs, bool ConjugateRhs>
void complex_block() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic, RhsOrder>;
  using Kernel = internal::gemm_unpacked_kernel<Scalar, Index, ConjugateLhs, ConjugateRhs>;
  using Real = typename NumTraits<Scalar>::Real;
  const Scalar alpha(-0.75, 0.5);
  const Scalar nan(NumTraits<Real>::quiet_NaN(), NumTraits<Real>::quiet_NaN());
  // A one-row product is a matrix-vector product, which never reaches the kernel.
  const Index few = numext::maxi(Index(Kernel::kMinRows), Index(2));
  for (Index m : {few, 3 * few}) {
    for (Index n : {4, 12}) {
      for (Index k : {1, 2, 15, 32}) {
        const Mat lhs = Mat::Random(m + 3, k);
        const Rhs rhs = Rhs::Random(k + 2, n + 1);
        const auto a = lhs.middleRows(1, m);
        const auto b = rhs.block(1, 1, k, n);
        const auto& x = a.template conjugateIf<ConjugateLhs>();
        const auto& y = b.template conjugateIf<ConjugateRhs>();
        Mat lhs_nan = lhs;
        Rhs rhs_nan = rhs;
        lhs_nan.row(m).setConstant(nan);
        rhs_nan.col(n - 1).setConstant(nan);
        const Mat original = Mat::Random(m + 3, n);
        for (bool overwrite : {false, true}) {
          Mat storage = original;
          auto c = storage.middleRows(1, m);
          const Mat initial = overwrite ? Mat::Zero(m, n).eval() : Mat(c);
          const Mat expected = initial + alpha * x.lazyProduct(y);
          auto run = [&](const Scalar* lhs_data, const Scalar* rhs_data, Mat& res) {
            return internal::gemm_run_unpacked<RhsOrder, ConjugateLhs, ConjugateRhs>(
                std::true_type(), overwrite, m, n, k, lhs_data, lhs.outerStride(), rhs_data, rhs.outerStride(),
                res.data(), res.outerStride(), alpha);
          };
          Mat direct = overwrite ? Mat::Constant(m, n, nan).eval() : initial;
          VERIFY(run(a.data(), b.data(), direct));
          VERIFY(verifyProductUpdateCoeffwise(direct, expected, alpha, x, y, initial));
          // Row m - 1 of A and column n - 2 of B are NaN.
          Mat poisoned = overwrite ? Mat::Constant(m, n, nan).eval() : initial;
          VERIFY(run(&lhs_nan(1, 0), &rhs_nan(1, 1), poisoned));
          for (Index j = 0; j < n; ++j)
            for (Index i = 0; i < m; ++i)
              VERIFY(i == m - 1 || j == n - 2
                         ? (numext::isnan)(poisoned(i, j).real()) && (numext::isnan)(poisoned(i, j).imag())
                         : test::biteq(poisoned(i, j), direct(i, j)));

          // Public products this shallow can be coefficient-based.
          if (k <= 2) continue;
          VERIFY(m + n + k >= EIGEN_GEMM_TO_COEFFBASED_THRESHOLD);
          const long runs = g_unpacked_runs;
          if (overwrite)
            c.noalias() = alpha * x * y;
          else
            c.noalias() += alpha * x * y;
          VERIFY(verifyProductUpdateCoeffwise(c, expected, alpha, x, y, initial));
          VERIFY(strided_block_gaps_untouched(storage, original, 1, m, n, 1, storage.outerStride()));
          // The transposed product swaps the operands and their conjugation flags.
          Matrix<Scalar, Dynamic, Dynamic, RowMajor> transposed = initial.transpose();
          transposed.noalias() += alpha * y.transpose() * x.transpose();
          VERIFY(verifyProductUpdateCoeffwise(transposed.transpose(), expected, alpha, x, y, initial));
#ifdef EIGEN_USE_BLAS
          VERIFY_IS_EQUAL(g_unpacked_runs, runs);
#else
          VERIFY_IS_EQUAL(g_unpacked_runs, runs + 2);
          VERIFY(bitwise_equal(c, direct));
#endif
        }
      }
    }
  }
}

template <typename Scalar>
void complex_products(std::true_type) {
  std::ptrdiff_t l1, l2, l3, l3_per_cpu;
  internal::manage_caching_sizes(GetAction, &l1, &l2, &l3, &l3_per_cpu);
  setCpuCacheSizes(32 * 1024, 256 * 1024, l3);
  const int threads = nbThreads();
  setNbThreads(1);
  complex_block<Scalar, ColMajor, false, false>();
  complex_block<Scalar, RowMajor, false, true>();
  complex_block<Scalar, ColMajor, true, false>();
  complex_block<Scalar, RowMajor, true, true>();
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
  setNbThreads(threads);
}
template <typename Scalar>
void complex_products(std::false_type) {}

EIGEN_DECLARE_TEST(gemm_unpacked) {
  // The scalars that never take the kernel, whatever the target.
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<std::complex<float>, float, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<double, std::complex<double>, Index>::value));
  STATIC_CHECK(
      (!internal::gemm_has_unpacked_kernel<std::complex<long double>, std::complex<long double>, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<long double, long double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<float, double, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<int, int, Index>::value));
  STATIC_CHECK((!internal::gemm_has_unpacked_kernel<half, half, Index>::value));
  // float and double take it exactly where the target opts in and the kernel has a row cover.
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<float, Index>::kAvailable)));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value ==
                (EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS && internal::gemm_unpacked_kernel<double, Index>::kAvailable)));
#if EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS &&                                                                            \
    ((EIGEN_ARCH_x86_64 && defined(EIGEN_VECTORIZE_SSE2)) || (EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON))) && \
    (EIGEN_COMP_GNUC_STRICT || EIGEN_COMP_CLANG)
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<float, float, Index>::value));
  STATIC_CHECK((internal::gemm_has_unpacked_kernel<double, double, Index>::value));
#endif

  using ComplexFloat = internal::gemm_has_unpacked_kernel<std::complex<float>, std::complex<float>, Index>;
  using ComplexDouble = internal::gemm_has_unpacked_kernel<std::complex<double>, std::complex<double>, Index>;
#if EIGEN_GEMM_UNPACKED_SMALL_PRODUCTS &&                                                                            \
    ((EIGEN_ARCH_x86_64 && defined(EIGEN_VECTORIZE_SSE2)) || (EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON))) && \
    (EIGEN_COMP_GNUC_STRICT || EIGEN_COMP_CLANG)
  STATIC_CHECK((ComplexFloat::value && ComplexDouble::value));
#else
  STATIC_CHECK((!ComplexFloat::value && !ComplexDouble::value));
#endif
  CALL_SUBTEST_1(unpacked_kernel<float>());
  CALL_SUBTEST_2(unpacked_kernel<double>());
  CALL_SUBTEST_3(entry_points<float>());
  CALL_SUBTEST_4(entry_points<double>());
  CALL_SUBTEST_5(unpacked_kernel<std::complex<float>>());
  CALL_SUBTEST_5(entry_points<std::complex<float>>());
  CALL_SUBTEST_5(complex_products<std::complex<float>>(ComplexFloat()));
  CALL_SUBTEST_6(unpacked_kernel<std::complex<double>>());
  CALL_SUBTEST_6(entry_points<std::complex<double>>());
  CALL_SUBTEST_6(complex_products<std::complex<double>>(ComplexDouble()));
}
