// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "product.h"
#include "guard_page_buffer.h"
#include <Eigen/LU>

// The GEMV kernels take the addressable-coefficient fast path only for the BLAS mappers with a unit inner stride whose
// storage order is the kernel's. Mappers that compute their coefficients, such as the tensor contraction mappers,
// return them by value and must not take it.
template <int>
void gemv_mapper_contiguity() {
  using internal::blas_data_mapper;
  using internal::const_blas_data_mapper;
  using internal::gemv_mapper_is_contiguous;
  // The mappers the Core, triangular and BLAS GEMV callers and Tensor evalGemvDirect pass.
  STATIC_CHECK((gemv_mapper_is_contiguous<const_blas_data_mapper<float, Index, ColMajor>, ColMajor>::value));
  STATIC_CHECK((gemv_mapper_is_contiguous<const_blas_data_mapper<double, Index, RowMajor>, RowMajor>::value));
  STATIC_CHECK((gemv_mapper_is_contiguous<blas_data_mapper<float, Index, ColMajor, Unaligned, 1>, ColMajor>::value));
  STATIC_CHECK((gemv_mapper_is_contiguous<blas_data_mapper<double, Index, RowMajor, Unaligned, 1>, RowMajor>::value));
  // A storage order other than the kernel's, or a non-unit inner stride.
  STATIC_CHECK((!gemv_mapper_is_contiguous<const_blas_data_mapper<float, Index, ColMajor>, RowMajor>::value));
  STATIC_CHECK((!gemv_mapper_is_contiguous<const_blas_data_mapper<float, Index, RowMajor>, ColMajor>::value));
  STATIC_CHECK((!gemv_mapper_is_contiguous<blas_data_mapper<float, Index, ColMajor, Unaligned, 2>, ColMajor>::value));
  // A mapper that is not a BLAS mapper.
  struct ByValueMapper {};
  STATIC_CHECK((!gemv_mapper_is_contiguous<ByValueMapper, ColMajor>::value));
  STATIC_CHECK((!gemv_mapper_is_contiguous<ByValueMapper, RowMajor>::value));
}

#if defined(__unix__)

#if defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)
template <int>
void gemv_bfloat16_strided_tail() {
  using MatrixType = Matrix<bfloat16, Dynamic, Dynamic, RowMajor>;
  using VectorType = Matrix<bfloat16, Dynamic, 1>;
  const test::GuardPageBuffer buffer(1024 * sizeof(bfloat16));

  // Put the last result coefficient against an inaccessible page: even one excess gather must fail.
  for (Index rows : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33}) {
    for (Index stride : {1, 2, 3, 17}) {
      const Index span = (rows - 1) * stride + 1;
      bfloat16* values = buffer.place_at_end<bfloat16>(span);
      for (Index i = 0; i < rows; ++i) new (values + i * stride) bfloat16(1);
      Map<VectorType, 0, InnerStride<Dynamic>> result(values, rows, InnerStride<Dynamic>(stride));
      const MatrixType A = MatrixType::Ones(rows, 65);
      const VectorType x = VectorType::Ones(65);
      result.noalias() += A * x;
      VERIFY_IS_CWISE_EQUAL(result, VectorType::Constant(rows, bfloat16(66)));
    }
  }
}
#endif

#if (defined(EIGEN_VECTORIZE_AVX512) && EIGEN_USE_AVX512_GEMM_KERNELS) || defined(EIGEN_VECTORIZE_VSX)
// Place packed A, packed B, and C right before PROT_NONE guard pages to catch
// any out-of-bounds lookahead or tail over-read in GEBP kernels.
template <typename Scalar, int ResIncr = Dynamic>
void gebp_guard_page_tail() {
  using Traits = internal::gebp_traits<Scalar, Scalar>;
  using ResMapper = internal::blas_data_mapper<Scalar, Index, ColMajor, Unaligned, ResIncr>;
  using LhsMapper = internal::const_blas_data_mapper<Scalar, Index, ColMajor>;
  using RhsMapper = internal::const_blas_data_mapper<Scalar, Index, ColMajor>;
  internal::gemm_pack_lhs<Scalar, Index, LhsMapper, Traits::mr, Traits::LhsProgress, typename Traits::LhsPacket4Packing,
                          ColMajor>
      pack_lhs;
  internal::gemm_pack_rhs<Scalar, Index, RhsMapper, Traits::nr, ColMajor> pack_rhs;
  internal::gebp_kernel<Scalar, Scalar, Index, ResMapper, Traits::mr, Traits::nr, false, false> gebp;

  test::GuardPageBuffer arenaA(64 * 64 * sizeof(Scalar));
  test::GuardPageBuffer arenaB(64 * 64 * sizeof(Scalar));
  test::GuardPageBuffer arenaC(64 * 64 * 2 * sizeof(Scalar));

  for (Index m : {0, 1, 2, 3, 4, 8, 16, 24, 32, 48, 53}) {
    for (Index n : {0, 1, 2, 3, 4, 5, 8, 9, 13}) {
      for (Index k : {0, 1, 2, 3, 4, 5, 8, 9, 17}) {
        Matrix<Scalar, Dynamic, Dynamic, ColMajor> A = Matrix<Scalar, Dynamic, Dynamic, ColMajor>::Random(m, k);
        Matrix<Scalar, Dynamic, Dynamic, ColMajor> B = Matrix<Scalar, Dynamic, Dynamic, ColMajor>::Random(k, n);
        Matrix<Scalar, Dynamic, Dynamic, ColMajor> C0 = Matrix<Scalar, Dynamic, Dynamic, ColMajor>::Random(m, n);

        // GEMM allocates packed blocks EIGEN_DEFAULT_ALIGN_BYTES-aligned, and GEBP may load them with aligned
        // packets. The resulting gap before the guard page is the smallest a real block can leave before a page end.
        Scalar* blockA = arenaA.place_at_end<Scalar>(m * k, EIGEN_DEFAULT_ALIGN_BYTES);
        Scalar* blockB = arenaB.place_at_end<Scalar>(k * n, EIGEN_DEFAULT_ALIGN_BYTES);
        if (m > 0 && k > 0) {
          Matrix<Scalar, Dynamic, 1> packedA(m * k);
          pack_lhs(packedA.data(), LhsMapper(A.data(), A.outerStride()), k, m);
          std::copy_n(packedA.data(), m * k, blockA);
        }
        if (k > 0 && n > 0) {
          pack_rhs(blockB, RhsMapper(B.data(), B.outerStride()), k, n);
        }

        for (Index inc : {1, 2}) {
          if (ResIncr == 1 && inc != 1) continue;
          for (Scalar alpha : {Scalar(1), Scalar(2)}) {
            Index ldc = m * inc;
            Scalar* C = arenaC.place_at_end<Scalar>(ldc * n);
            for (Index j = 0; j < n; ++j) {
              for (Index i = 0; i < m; ++i) {
                C[j * ldc + i * inc] = C0(i, j);
              }
            }

            ResMapper res(C, ldc, inc);
            gebp(res, blockA, blockB, m, k, n, alpha, -1, -1, 0, 0);

            if (m > 0 && n > 0) {
              Matrix<Scalar, Dynamic, Dynamic, ColMajor> Cref = C0;
              if (k > 0) Cref.noalias() += alpha * (A * B);
              Map<const Matrix<Scalar, Dynamic, Dynamic, ColMajor>, 0, InnerStride<Dynamic>> Cmap(
                  C, m, n, InnerStride<Dynamic>(inc));
              VERIFY_IS_APPROX(Cmap, Cref);
            }
          }
        }
      }
    }
  }
}
#endif

// Column-major GEMV on bfloat16 with every operand against a guard page: the kernel may read no further than the
// rows and columns it was given, whether x is contiguous or strided.
template <int>
void gemv_bfloat16_col_major_tail() {
  using MatrixType = Matrix<bfloat16, Dynamic, Dynamic>;
  using VectorType = Matrix<bfloat16, Dynamic, 1>;
  using FloatMatrix = Matrix<float, Dynamic, Dynamic>;
  using FloatVector = Matrix<float, Dynamic, 1>;
  const test::GuardPageBuffer arenaA(40 * 140 * sizeof(bfloat16));
  const test::GuardPageBuffer arenaX(140 * 2 * sizeof(bfloat16));
  const test::GuardPageBuffer arenaY(40 * sizeof(bfloat16));

  for (Index rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 23, 24, 25, 31, 32, 33}) {
    // From 128 columns on, x is split in blocks of 16 or 8 columns, and the last block ends where x does.
    for (Index cols : {1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 17, 128, 131, 137}) {
      for (Index incr : {1, 2}) {
        // Entries in {-1, 0, 1} make every partial sum an integer of magnitude <= cols < 2^8, which bfloat16 holds
        // exactly: the product is exact whatever type and order a kernel accumulates in.
        const FloatMatrix A = FloatMatrix::Random(rows, cols).cwiseSign();
        const FloatVector x = FloatVector::Random(cols).cwiseSign();
        bfloat16* a = arenaA.place_at_end<bfloat16>(rows * cols);
        Map<MatrixType>(a, rows, cols) = A.cast<bfloat16>();
        bfloat16* xs = arenaX.place_at_end<bfloat16>((cols - 1) * incr + 1);
        Map<VectorType, 0, InnerStride<Dynamic>> xm(xs, cols, InnerStride<Dynamic>(incr));
        xm = x.cast<bfloat16>();
        bfloat16* y = arenaY.place_at_end<bfloat16>(rows);
        Map<VectorType> ym(y, rows);
        ym.setZero();

        ym.noalias() = Map<const MatrixType>(a, rows, cols) * xm;

        const FloatVector expected = A * x;
        VERIFY_IS_CWISE_EQUAL(ym.cast<float>(), expected);
      }
    }
  }
}

// GEBP on bfloat16 with packed blocks in panel mode (stride > offset + depth), as triangular products and solves
// pack them. The kernel must read exactly the packed data: the blocks end at a guard page, and the unwritten gaps
// between panels hold NaN.
template <int>
void gebp_bfloat16_panel_mode() {
  using Traits = internal::gebp_traits<bfloat16, bfloat16>;
  using ResMapper = internal::blas_data_mapper<bfloat16, Index, ColMajor>;
  using Mapper = internal::const_blas_data_mapper<bfloat16, Index, ColMajor>;
  using FloatMatrix = Matrix<float, Dynamic, Dynamic>;
  using BfMatrix = Matrix<bfloat16, Dynamic, Dynamic>;
  internal::gemm_pack_lhs<bfloat16, Index, Mapper, Traits::mr, Traits::LhsProgress, typename Traits::LhsPacket4Packing,
                          ColMajor, false, true>
      pack_lhs;
  internal::gemm_pack_rhs<bfloat16, Index, Mapper, Traits::nr, ColMajor, false, true> pack_rhs;
  internal::gebp_kernel<bfloat16, bfloat16, Index, ResMapper, Traits::mr, Traits::nr, false, false> gebp;

  const bfloat16 poison = numext::bit_cast<bfloat16>(uint16_t(0x7fc1));
  const Index maxSize = 40 * 24;
  const test::GuardPageBuffer arenaA(maxSize * sizeof(bfloat16));
  const test::GuardPageBuffer arenaB(maxSize * sizeof(bfloat16));
  const test::GuardPageBuffer arenaC(40 * 40 * sizeof(bfloat16));

  // Copies the written prefix of a poisoned scratch block to the end of an arena and returns its start.
  auto place = [&](const test::GuardPageBuffer& arena, const BfMatrix& scratch) {
    Index used = scratch.size();
    while (used > 0 && (numext::isnan)(float(scratch.data()[used - 1]))) --used;
    bfloat16* block = arena.place_at_end<bfloat16>(used, EIGEN_DEFAULT_ALIGN_BYTES);
    std::copy_n(scratch.data(), used, block);
    return block;
  };

  for (Index m : {1, 3, 4, 5, 8, 9, 12, 16, 17, 24, 33}) {
    // The loop over several column panels followed by the extra-columns panel needs at least 16 (VSX) or 32 (MMA)
    // columns.
    for (Index n : {1, 2, 3, 4, 5, 9, 17, 19, 35}) {
      for (Index k : {1, 2, 3, 8, 9}) {
        for (Index offset : {0, 3}) {
          for (Index pad : {0, 2}) {
            const Index stride = offset + k + pad;
            // As in gemv_bfloat16_col_major_tail: |C0 + 2 * A * B| <= 1 + 2 * k is an integer that bfloat16 holds
            // exactly, so the product is exact.
            const FloatMatrix A = FloatMatrix::Random(m, k).cwiseSign();
            const FloatMatrix B = FloatMatrix::Random(k, n).cwiseSign();
            const FloatMatrix C0 = FloatMatrix::Random(m, n).cwiseSign();
            const BfMatrix Ab = A.cast<bfloat16>(), Bb = B.cast<bfloat16>();

            BfMatrix scratchA = BfMatrix::Constant(m * stride + 1, 1, poison);
            BfMatrix scratchB = BfMatrix::Constant(n * stride + 1, 1, poison);
            pack_lhs(scratchA.data(), Mapper(Ab.data(), Ab.outerStride()), k, m, stride, offset);
            pack_rhs(scratchB.data(), Mapper(Bb.data(), Bb.outerStride()), k, n, stride, offset);
            const bfloat16* blockA = place(arenaA, scratchA);
            const bfloat16* blockB = place(arenaB, scratchB);

            bfloat16* C = arenaC.place_at_end<bfloat16>(m * n);
            Map<BfMatrix>(C, m, n) = C0.cast<bfloat16>();
            const bfloat16 alpha(2);
            gebp(ResMapper(C, m), blockA, blockB, m, k, n, alpha, stride, stride, offset, offset);

            const FloatMatrix expected = C0 + 2.0f * (A * B);
            VERIFY_IS_CWISE_EQUAL(Map<BfMatrix>(C, m, n).cast<float>(), expected);
          }
        }
      }
    }
  }
}
#endif

template <typename T>
void test_aliasing() {
  int rows = internal::random<int>(1, 12);
  int cols = internal::random<int>(1, 12);
  using MatrixType = Matrix<T, Dynamic, Dynamic>;
  using VectorType = Matrix<T, Dynamic, 1>;
  VectorType x(cols);
  x.setRandom();
  VectorType z(x);
  VectorType y(rows);
  y.setZero();
  MatrixType A(rows, cols);
  A.setRandom();
  // CwiseBinaryOp
  VERIFY_IS_APPROX(x = y + A * x, A * z);  // OK because "y + A*x" is marked as "assume-aliasing"
  x = z;
  // CwiseUnaryOp
  VERIFY_IS_APPROX(x = T(1.) * (A * x),
                   A * z);  // OK because 1*(A*x) is replaced by (1*A*x) which is a Product<> expression
  x = z;
  // VERIFY_IS_APPROX(x = y-A*x, -A*z);   // Not OK in 3.3 because x is resized before A*x gets evaluated
  x = z;
}

template <int>
void product_large_regressions() {
  {
    // test a specific issue in DiagonalProduct
    int N = 1000000;
    VectorXf v = VectorXf::Ones(N);
    MatrixXf m = MatrixXf::Ones(N, 3);
    m = (v + v).asDiagonal() * m;
    VERIFY_IS_APPROX(m, MatrixXf::Constant(N, 3, 2));
  }

  {
    // test deferred resizing in Matrix::operator=
    MatrixXf a = MatrixXf::Random(10, 4), b = MatrixXf::Random(4, 10), c = a;
    VERIFY_IS_APPROX((a = a * b), (c * b).eval());
  }

  {
    // check the functions to setup blocking sizes compile and do not segfault
    // FIXME check they do what they are supposed to do !!
    std::ptrdiff_t old_l1 = l1CacheSize();
    std::ptrdiff_t old_l2 = l2CacheSize();
    std::ptrdiff_t old_l3 = l3CacheSize();
    std::ptrdiff_t l1 = internal::random<int>(10000, 20000);
    std::ptrdiff_t l2 = internal::random<int>(100000, 200000);
    std::ptrdiff_t l3 = internal::random<int>(1000000, 2000000);
    setCpuCacheSizes(l1, l2, l3);
    VERIFY(l1 == l1CacheSize());
    VERIFY(l2 == l2CacheSize());

    // Regression test for small synthetic caches with AVX512 and multiple threads.
    // The L2 model can report that fewer than one nr-wide RHS panel fits.
    setCpuCacheSizes(10000, 100000, 1000000);
    std::ptrdiff_t k2 = 5000;
    std::ptrdiff_t m2 = 5000;
    std::ptrdiff_t n2 = 256;
    internal::computeProductBlockingSizes<double, double, std::ptrdiff_t>(k2, m2, n2, 32);
    VERIFY(k2 > 0);
    VERIFY(m2 > 0);
    VERIFY(n2 > 0);

    // An explicit override has to govern blocking on its own. The detected per-CPU L3 share also
    // feeds the rhs-panel budget, so leaving it set would silently overrule callers that force
    // small cache sizes to exercise multi-pass blocking (contrib/test/tensor_contraction.cpp
    // does exactly that).
    setCpuCacheSizes(896, 1920, 2944);
    std::ptrdiff_t forced_l1, forced_l2, forced_l3, forced_l3_per_cpu = -1;
    internal::manage_caching_sizes(GetAction, &forced_l1, &forced_l2, &forced_l3, &forced_l3_per_cpu);
    VERIFY(forced_l1 == 896 && forced_l2 == 1920 && forced_l3 == 2944);
    VERIFY(forced_l3_per_cpu == 0);

    setCpuCacheSizes(old_l1, old_l2, old_l3);
  }

  {
    // test regression in row-vector by matrix (bad Map type)
    MatrixXf mat1(10, 32);
    mat1.setRandom();
    MatrixXf mat2(32, 32);
    mat2.setRandom();
    MatrixXf r1 = mat1.row(2) * mat2.transpose();
    VERIFY_IS_APPROX(r1, (mat1.row(2) * mat2.transpose()).eval());

    MatrixXf r2 = mat1.row(2) * mat2;
    VERIFY_IS_APPROX(r2, (mat1.row(2) * mat2).eval());
  }

  {
    Eigen::MatrixXd A(10, 10), B, C;
    A.setRandom();
    C = A;
    for (int k = 0; k < 79; ++k) C = C * A;
    B.noalias() =
        (((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) *
         ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A))) *
        (((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) *
         ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)) * ((A * A) * (A * A)));
    VERIFY_IS_APPROX(B, C);
  }
}

// Regression test: row-major GEMV with stride*sizeof > 32000 disables the
// 8-row main loop (n8=0). The cleanup must use `for` loops (not `if`) to
// process all remaining rows. Without the fix, only 7 out of `rows` results
// are computed. This manifests as loss of orthogonality in QR of tall-skinny
// matrices, since the Householder application uses row-major GEMV internally.
template <int>
void bug_gemv_rowmajor_large_stride() {
  // HouseholderQR of a col-major (m x n) matrix with m > 4000 uses row-major GEMV
  // internally during Householder application. The direct GEMV check at this stride
  // is gemv_rowmajor_large_stride_varied_rows.
  const int m = 5000;
  const int n = 50;
  MatrixXd A = MatrixXd::Random(m, n);
  MatrixXd Q = A.householderQr().householderQ() * MatrixXd::Identity(m, n);
  MatrixXd QtQ = Q.adjoint() * Q;
  VERIFY_IS_APPROX(QtQ, MatrixXd::Identity(n, n));
}

// Systematic test of row-major GEMV run_small_cols and main run() remainder paths.
// Varies cols from 1-7 (covers float PacketSize=8 and double PacketSize=4 boundaries)
// and rows across values that exercise all n8/n4/n2/n1 remainder combinations. The
// large-stride block covers the run_small_cols regression where remainder loops used
// `if (i < n4)` and skipped rows once several remainder blocks were needed (rows = 9).
template <int>
void gemv_small_cols_systematic() {
  const int test_cols[] = {1, 2, 3, 4, 5, 6, 7};
  const int test_rows[] = {1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 15, 16, 17, 25};

  // Large stride forces n8=0, exercising all remainder-only paths.
  {
    const int stride = 5000;  // 5000 * sizeof(double) = 40000 > 32000
    for (int ci = 0; ci < 7; ++ci) {
      for (int ri = 0; ri < 14; ++ri) {
        int rows = test_rows[ri], cols = test_cols[ci];
        Matrix<double, Dynamic, Dynamic, RowMajor> A_full(rows, stride);
        A_full.setRandom();
        auto A = A_full.leftCols(cols);
        VectorXd x = VectorXd::Random(cols);
        VectorXd y = A * x;
        VectorXd y_ref = VectorXd::Zero(rows);
        for (int i = 0; i < rows; ++i)
          for (int j = 0; j < cols; ++j) y_ref(i) += A(i, j) * x(j);
        VERIFY_IS_APPROX(y, y_ref);
      }
    }
  }

  // Normal stride (n8 active) to cover the 8-row main loop + remainders.
  for (int ci = 0; ci < 7; ++ci) {
    for (int ri = 0; ri < 14; ++ri) {
      int rows = test_rows[ri], cols = test_cols[ci];
      Matrix<double, Dynamic, Dynamic, RowMajor> A(rows, cols);
      A.setRandom();
      VectorXd x = VectorXd::Random(cols);
      VectorXd y = A * x;
      VectorXd y_ref = VectorXd::Zero(rows);
      for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) y_ref(i) += A(i, j) * x(j);
      VERIFY_IS_APPROX(y, y_ref);
    }
  }

  // Float with large stride: 9000 * sizeof(float) = 36000 > 32000
  {
    const int stride = 9000;
    for (int ci = 0; ci < 7; ++ci) {
      for (int ri = 0; ri < 14; ++ri) {
        int rows = test_rows[ri], cols = test_cols[ci];
        Matrix<float, Dynamic, Dynamic, RowMajor> A_full(rows, stride);
        A_full.setRandom();
        auto A = A_full.leftCols(cols);
        VectorXf x = VectorXf::Random(cols);
        VectorXf y = A * x;
        VectorXf y_ref = VectorXf::Zero(rows);
        for (int i = 0; i < rows; ++i)
          for (int j = 0; j < cols; ++j) y_ref(i) += A(i, j) * x(j);
        VERIFY_IS_APPROX(y, y_ref);
      }
    }
  }
}

// Test the main row-major GEMV n8=0 path (not run_small_cols) with varied row counts.
// The n8 threshold is stride*sizeof(Scalar) > 32000.
template <int>
void gemv_rowmajor_large_stride_varied_rows() {
  const int test_rows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 25, 100};
  // Double: cols=5000 (5000*8 > 32000), enough cols to stay on main run() path.
  {
    const int cols = 5000;
    for (int ri = 0; ri < 16; ++ri) {
      int rows = test_rows[ri];
      Matrix<double, Dynamic, Dynamic, RowMajor> A(rows, cols);
      A.setRandom();
      VectorXd x = VectorXd::Random(cols);
      VectorXd y = A * x;
      VectorXd y_ref = VectorXd::Zero(rows);
      for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) y_ref(i) += A(i, j) * x(j);
      VERIFY_IS_APPROX(y, y_ref);
    }
  }
  // Float: cols=9000 (9000*4 > 32000).
  {
    const int cols = 9000;
    for (int ri = 0; ri < 16; ++ri) {
      int rows = test_rows[ri];
      Matrix<float, Dynamic, Dynamic, RowMajor> A(rows, cols);
      A.setRandom();
      VectorXf x = VectorXf::Random(cols);
      VectorXf y = A * x;
      VectorXf y_ref = VectorXf::Zero(rows);
      for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) y_ref(i) += A(i, j) * x(j);
      VERIFY_IS_APPROX(y, y_ref);
    }
  }
}

// Test extreme aspect ratios that exercise GEMV, outer-product, and thin-GEMM dispatch.
template <int>
void product_extreme_aspect_ratios() {
  const int sizes[] = {1, 2, 3, 4, 8, 16, 48, 64, 128};
  for (int si = 0; si < 9; ++si) {
    int s = sizes[si];
    for (int ki = 0; ki < 9; ++ki) {
      int k = sizes[ki];
      // Thin result: s x k * k x 2  (2-column GEMM)
      {
        MatrixXd A = MatrixXd::Random(s, k);
        MatrixXd B = MatrixXd::Random(k, 2);
        MatrixXd C = A * B;
        MatrixXd Cref = MatrixXd::Zero(s, 2);
        for (int i = 0; i < s; ++i)
          for (int j = 0; j < 2; ++j)
            for (int kk = 0; kk < k; ++kk) Cref(i, j) += A(i, kk) * B(kk, j);
        VERIFY_IS_APPROX(C, Cref);
      }
      // Wide result: 2 x k * k x s  (2-row GEMM)
      {
        MatrixXd A = MatrixXd::Random(2, k);
        MatrixXd B = MatrixXd::Random(k, s);
        MatrixXd C = A * B;
        MatrixXd Cref = MatrixXd::Zero(2, s);
        for (int i = 0; i < 2; ++i)
          for (int j = 0; j < s; ++j)
            for (int kk = 0; kk < k; ++kk) Cref(i, j) += A(i, kk) * B(kk, j);
        VERIFY_IS_APPROX(C, Cref);
      }
      // GEMV: s x k * k x 1
      {
        MatrixXd A = MatrixXd::Random(s, k);
        VectorXd x = VectorXd::Random(k);
        VectorXd y = A * x;
        VectorXd yref = VectorXd::Zero(s);
        for (int i = 0; i < s; ++i)
          for (int kk = 0; kk < k; ++kk) yref(i) += A(i, kk) * x(kk);
        VERIFY_IS_APPROX(y, yref);
      }
      // Vec-mat: 1 x k * k x s
      {
        RowVectorXd v = RowVectorXd::Random(k);
        MatrixXd B = MatrixXd::Random(k, s);
        RowVectorXd r = v * B;
        RowVectorXd rref = RowVectorXd::Zero(s);
        for (int j = 0; j < s; ++j)
          for (int kk = 0; kk < k; ++kk) rref(j) += v(kk) * B(kk, j);
        VERIFY_IS_APPROX(r, rref);
      }
    }
  }
}

template <int>
void bug_1622() {
  using Mat2X = Matrix<double, 2, -1, 0, 2, -1>;
  Mat2X x(2, 2);
  x.setRandom();
  MatrixXd y(2, 2);
  y.setRandom();
  const Mat2X K1 = x * y.inverse();
  const Matrix2d K2 = x * y.inverse();
  VERIFY_IS_APPROX(K1, K2);
}

// The columns of an lhs may overlap, as for the sliding windows of a signal (a Map with outer stride 1), and then
// rows * depth need not fit Index. With the depth or the columns blocked the rows were not, and the size rows * kc of
// the packed lhs wrapped.
template <typename Scalar, typename IndexType>
void check_packed_lhs_is_countable() {
  const IndexType highest = NumTraits<IndexType>::highest();
  // Deep enough for the depth to be blocked, with the columns whole and blocked.
  for (IndexType cols : {2, 4000}) {
    IndexType kc = 1 << 16, mc = highest / 2, nc = cols;
    internal::computeProductBlockingSizes<Scalar, Scalar, IndexType>(kc, mc, nc);
    VERIFY(kc > 0 && mc > 0 && mc <= highest / kc);
  }
}

template <int>
void product_overlapping_columns() {
  // A 32-bit index, as on a 32-bit target, and the configured one.
  check_packed_lhs_is_countable<float, int>();
  check_packed_lhs_is_countable<std::complex<double>, int>();
  check_packed_lhs_is_countable<float, Index>();

  using Blocking = internal::gemm_blocking_space<ColMajor, float, float, Dynamic, Dynamic, Dynamic>;
  const Index rows = NumTraits<Index>::highest() / 2, cols = 2, depth = 1 << 16;
  Blocking blocking(rows, cols, depth, 1, true);
  VERIFY(blocking.mc() <= NumTraits<Index>::highest() / blocking.kc());
  // The threads of a parallel product share one packed lhs of all the rows, which cannot be blocked: the depth is.
  blocking.initParallel(rows, cols, depth, 2);
  VERIFY(blocking.kc() > 0 && blocking.mc() <= NumTraits<Index>::highest() / blocking.kc());
}

template <typename Scalar>
void gemm_padded_scaled_product() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = 67, cols = 19, depth = 35;
  Mat a = Mat::Random(rows + 2, depth), b = Mat::Random(depth + 3, cols);
  Mat storage = Mat::Constant(rows + 1, cols, Scalar(7));
  auto dst = storage.topRows(rows);
  const auto lhs = a.topRows(rows);
  const auto rhs = b.topRows(depth);
  const Mat expected = lhs.lazyProduct(rhs);
  dst.setConstant(NumTraits<Scalar>::quiet_NaN());
  dst.noalias() = lhs * rhs;
  VERIFY_IS_APPROX(dst, expected);
  dst.noalias() += Scalar(2) * lhs * rhs;
  VERIFY_IS_APPROX(dst, Scalar(3) * expected);
  VERIFY_IS_EQUAL(storage.bottomRows(1), Mat::Constant(1, cols, Scalar(7)));
}

// The bfloat16 kernels accumulate in a float scratch array that lives on the heap above EIGEN_STACK_ALLOCATION_LIMIT.
// Sizes that are not multiples of 8 end that array inside a packet of the conversion back to bfloat16.
template <int>
void bfloat16_products_above_stack_limit() {
  using FloatMatrix = Matrix<float, Dynamic, Dynamic>;
  using BfMatrix = Matrix<bfloat16, Dynamic, Dynamic>;
  const Index limit = EIGEN_STACK_ALLOCATION_LIMIT / Index(sizeof(float));
  // Entries in {-1, 0, 1} make the products exact in bfloat16 (see gemv_bfloat16_col_major_tail).
  const Index rows = limit + 3;
  const Index cols = 9;
  const FloatMatrix A = FloatMatrix::Random(rows, cols).cwiseSign();
  const Matrix<float, Dynamic, 1> x = Matrix<float, Dynamic, 1>::Random(cols).cwiseSign();
  const BfMatrix Ab = A.cast<bfloat16>();
  const Matrix<bfloat16, Dynamic, 1> xb = x.cast<bfloat16>();
  const Matrix<bfloat16, Dynamic, Dynamic, RowMajor> Arb = Ab;
  const Matrix<float, Dynamic, 1> expected = A * x;
  Matrix<bfloat16, Dynamic, 1> y = Matrix<bfloat16, Dynamic, 1>::Zero(rows);
  y.noalias() = Ab * xb;
  VERIFY_IS_CWISE_EQUAL(y.cast<float>(), expected);
  y.setZero();
  y.noalias() = Arb * xb;
  VERIFY_IS_CWISE_EQUAL(y.cast<float>(), expected);

  // A dense product accumulates in float and never reaches the bfloat16 GEBP kernel, so run the kernel itself, on a
  // result whose rows * cols floats exceed the limit, with rows * cols % 8 != 0.
  using Traits = internal::gebp_traits<bfloat16, bfloat16>;
  using ResMapper = internal::blas_data_mapper<bfloat16, Index, ColMajor>;
  using Mapper = internal::const_blas_data_mapper<bfloat16, Index, ColMajor>;
  const Index m = 185, n = limit / m + 6, depth = 8;
  const FloatMatrix C = FloatMatrix::Random(m, depth).cwiseSign();
  const FloatMatrix B = FloatMatrix::Random(depth, n).cwiseSign();
  const BfMatrix Cb = C.cast<bfloat16>(), Bb = B.cast<bfloat16>();
  Matrix<bfloat16, Dynamic, 1> blockA(m * depth), blockB(depth * n);
  internal::gemm_pack_lhs<bfloat16, Index, Mapper, Traits::mr, Traits::LhsProgress, typename Traits::LhsPacket4Packing,
                          ColMajor>()(blockA.data(), Mapper(Cb.data(), m), depth, m);
  internal::gemm_pack_rhs<bfloat16, Index, Mapper, Traits::nr, ColMajor>()(blockB.data(), Mapper(Bb.data(), depth),
                                                                           depth, n);
  BfMatrix product = BfMatrix::Zero(m, n);
  internal::gebp_kernel<bfloat16, bfloat16, Index, ResMapper, Traits::mr, Traits::nr, false, false>()(
      ResMapper(product.data(), m), blockA.data(), blockB.data(), m, depth, n, bfloat16(1));
  VERIFY_IS_CWISE_EQUAL(product.cast<float>(), FloatMatrix(C * B));
}

template <int>
void gemv_4k_stride_aliasing() {
  auto check_gemv = [](const auto& A) {
    VectorXf x = VectorXf::Random(A.cols());
    VectorXf y = VectorXf::Zero(A.rows());
    y.noalias() += A * x;
    VectorXf yref = VectorXf::Zero(A.rows());
    for (Index i = 0; i < A.rows(); ++i)
      for (Index j = 0; j < A.cols(); ++j) yref(i) += A(i, j) * x(j);
    VERIFY_IS_APPROX(y, yref);
  };

  // Pin a 32 KiB L1D, so that the aliasing paths run whatever the host has.
  std::ptrdiff_t l1, l2, l3, l3_per_cpu;
  internal::manage_caching_sizes(GetAction, &l1, &l2, &l3, &l3_per_cpu);
  setCpuCacheSizes(32 * 1024, l2, l3);

  // ColMajor 4096 B stride with cols >= 128 and non-multiple-of-4/packet tails, forwards and backwards.
  MatrixXf cm = MatrixXf::Random(1024, 131);
  check_gemv(cm.topRows(1019));
  check_gemv(Map<const MatrixXf, Unaligned, OuterStride<>>(&cm(0, 130), 1019, 131, OuterStride<>(-1024)));

  // RowMajor 4096 B and 8192 B strides: main run() and run_small_cols() (2 for NEON, 5 for AVX2/AVX-512),
  // using rows = 15 (4 + 4 + 4 + 2 + 1 when aliasing disables the 8-row unroll, which takes rows of at least 128 B)
  // to exercise all row-remainder paths.
  using RowMajorMatrix = Matrix<float, Dynamic, Dynamic, RowMajor>;
  for (Index stride : {Index(1024), Index(2048)}) {
    RowMajorMatrix rm = RowMajorMatrix::Random(15, stride);
    for (Index cols : {Index(2), Index(5), Index(37), stride}) {
      check_gemv(rm.leftCols(cols));
      check_gemv(Map<const RowMajorMatrix, Unaligned, OuterStride<>>(&rm(14, 0), 15, cols, OuterStride<>(-stride)));
    }
  }

  // Batches of 4 would stop at 1024, where 4 is half an ulp.
  using MatrixXbf = Matrix<bfloat16, Dynamic, Dynamic>;
  const MatrixXbf ones = MatrixXbf::Ones(2048, 1040);
  VERIFY_IS_CWISE_EQUAL((ones * ones.row(0).transpose()).eval(), MatrixXbf::Constant(2048, 1, bfloat16(1040.0f)));

  // The column batch determines the rounding, so the product must equal the sum over batches of the expected width.
  // Every backend leaves long double to the generic kernel.
  auto check_batch = [&](std::ptrdiff_t l1_bytes, Index stride, Index batch) {
    using LongDoubleMatrix = Matrix<long double, Dynamic, Dynamic>;
    using LongDoubleVector = Matrix<long double, Dynamic, 1>;
    setCpuCacheSizes(l1_bytes, l2, l3);
    const Index cols = 131;
    const LongDoubleMatrix storage = LongDoubleMatrix::Random(numext::abs(stride), cols);
    const Map<const LongDoubleMatrix, Unaligned, OuterStride<>> A(&storage(0, stride < 0 ? cols - 1 : 0), 7, cols,
                                                                  OuterStride<>(stride));
    const LongDoubleVector x = LongDoubleVector::Random(cols);
    LongDoubleVector expected = LongDoubleVector::Zero(7);
    for (Index j = 0; j < cols; j += batch) {
      const Index n = numext::mini(batch, cols - j);
      expected.noalias() += A.middleCols(j, n) * x.segment(j, n);
    }
    VERIFY_IS_CWISE_EQUAL((A * x).eval(), expected);
  };
  check_batch(32768, 7, 16);
  check_batch(32768, -7, 16);
  check_batch(32768, 1024, 4);
  check_batch(32768, -1024, 4);
  check_batch(36864, 1024, 16);
  check_batch(36864, Index(36864 / sizeof(long double)), 4);

  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);

  // Zero-inner-dimension maps reach the stride check with extreme unused outer strides without overflow.
  const Index max_stride = (std::numeric_limits<Index>::max)();
  const Index min_stride = (std::numeric_limits<Index>::min)();
  double buf[1] = {0.0};
  for (Index stride : {max_stride, min_stride}) {
    Map<const MatrixXd, Unaligned, OuterStride<Dynamic>> empty_cm(buf, 0, 128, OuterStride<Dynamic>(stride));
    VERIFY_IS_EQUAL((empty_cm * VectorXd::Ones(128)).eval().size(), Index(0));
    Map<const Matrix<double, Dynamic, Dynamic, RowMajor>, Unaligned, OuterStride<Dynamic>> empty_rm(
        buf, 8, 0, OuterStride<Dynamic>(stride));
    VERIFY_IS_CWISE_EQUAL((empty_rm * VectorXd(0)).eval(), VectorXd::Zero(8));
  }

  // Directly verify the predicate across 4 KiB multiples, boundaries, negative/extreme strides, and L1 <= 0.
  struct Bytes12 {
    float v[3];
  };
  const std::ptrdiff_t max_l1 = (std::numeric_limits<std::ptrdiff_t>::max)();
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(0), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(1023), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(1024), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(1025), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(2048), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(8193), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<double>(max_stride, 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(0), 0));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(0), -1));
  VERIFY(internal::gemv_stride_conflicts_l1<Bytes12>(Index(1024), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<Bytes12>(Index(512), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(1024), 49152));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(4096), 49152));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(12289), 49152));
  VERIFY(!internal::gemv_stride_conflicts_l1<Bytes12>(Index(1024), max_l1));
  VERIFY(!internal::gemv_stride_conflicts_l1<Bytes12>(Index(512), max_l1));
  VERIFY(!internal::gemv_stride_conflicts_l1<char>(max_l1, max_l1));

  // Without the aliasing check only the capacity counts.
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(1024), 32768, false));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(-8192), 32768, false));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(8193), 32768, false));

  // Only |stride| matters, also for the most negative stride and for index types narrower than int.
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(-1), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(-1023), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(-1024), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(-1025), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(-8193), 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<float>(Index(-12288), 49152));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(Index(-12289), 49152));
  VERIFY(internal::gemv_stride_conflicts_l1<float>(min_stride, 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<char>((std::numeric_limits<std::ptrdiff_t>::min)(), max_l1));
  const short min_short = (std::numeric_limits<short>::min)();
  VERIFY(!internal::gemv_stride_conflicts_l1<char>(short(-1), 32768));
  VERIFY(internal::gemv_stride_conflicts_l1<char>(min_short, 32768));
  VERIFY(!internal::gemv_stride_conflicts_l1<char>(min_short, 49152));
}

EIGEN_DECLARE_TEST(product_large) {
  CALL_SUBTEST_11(gemv_mapper_contiguity<0>());
  CALL_SUBTEST_11(bfloat16_products_above_stack_limit<0>());
#if (defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)) && defined(__unix__)
  CALL_SUBTEST_11(gemv_bfloat16_strided_tail<0>());
#endif
#if defined(__unix__)
  CALL_SUBTEST_11(gemv_bfloat16_col_major_tail<0>());
  CALL_SUBTEST_11(gebp_bfloat16_panel_mode<0>());
#endif
  CALL_SUBTEST_1(gemm_padded_scaled_product<float>());
  CALL_SUBTEST_2(gemm_padded_scaled_product<double>());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(product(
        MatrixXf(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_2(product(
        MatrixXd(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_2(product(MatrixXd(internal::random<int>(1, 10), internal::random<int>(1, 10))));

    CALL_SUBTEST_3(product(
        MatrixXi(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_4(product(MatrixXcf(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2),
                                     internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));
    CALL_SUBTEST_5(product(Matrix<float, Dynamic, Dynamic, RowMajor>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                                     internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));

    CALL_SUBTEST_1(test_aliasing<float>());

    CALL_SUBTEST_6(bug_1622<1>());

    CALL_SUBTEST_7(product(MatrixXcd(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2),
                                     internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));
    CALL_SUBTEST_8(product(Matrix<double, Dynamic, Dynamic, RowMajor>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                                      internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_9(product(Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_10(product(Matrix<std::complex<double>, Dynamic, Dynamic, RowMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_11(product(Matrix<bfloat16, Dynamic, Dynamic, RowMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_12(product(Matrix<Eigen::half, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                                  internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
  }

  CALL_SUBTEST_6(product_large_regressions<0>());
  CALL_SUBTEST_6(product_overlapping_columns<0>());
  CALL_SUBTEST_6(bug_gemv_rowmajor_large_stride<0>());
  CALL_SUBTEST_6(gemv_small_cols_systematic<0>());
  CALL_SUBTEST_6(gemv_rowmajor_large_stride_varied_rows<0>());
  CALL_SUBTEST_6(product_extreme_aspect_ratios<0>());
  CALL_SUBTEST_6(gemv_4k_stride_aliasing<0>());
#if defined(__unix__) && \
    ((defined(EIGEN_VECTORIZE_AVX512) && EIGEN_USE_AVX512_GEMM_KERNELS) || defined(EIGEN_VECTORIZE_VSX))
  CALL_SUBTEST_6(gebp_guard_page_tail<float>());
  CALL_SUBTEST_6(gebp_guard_page_tail<double>());
  CALL_SUBTEST_6(gebp_guard_page_tail<std::complex<float>>());
  CALL_SUBTEST_6(gebp_guard_page_tail<std::complex<double>>());
  CALL_SUBTEST_6((gebp_guard_page_tail<float, 1>()));
  CALL_SUBTEST_6((gebp_guard_page_tail<double, 1>()));
  CALL_SUBTEST_6((gebp_guard_page_tail<std::complex<float>, 1>()));
  CALL_SUBTEST_6((gebp_guard_page_tail<std::complex<double>, 1>()));
#endif

  // Regression test for bug 714:
#if defined EIGEN_HAS_OPENMP
  omp_set_dynamic(1);
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_6(product(Matrix<float, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                           internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
  }
#endif
}
