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
#include "NonCommutativeScalar.h"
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

template <typename Real>
bool gemv_real_bits_equal(const Real& a, const Real& b) {
  using Bits = typename numext::get_integer_by_size<sizeof(Real)>::unsigned_type;
  return numext::bit_cast<Bits>(a) == numext::bit_cast<Bits>(b);
}

template <typename Scalar>
bool gemv_scalar_bits_equal(const Scalar& a, const Scalar& b) {
  return gemv_real_bits_equal(numext::real(a), numext::real(b)) &&
         gemv_real_bits_equal(numext::imag(a), numext::imag(b));
}

template <typename VecA, typename VecB>
void gemv_verify_bitwise_equal(const VecA& a, const VecB& b) {
  VERIFY_IS_EQUAL(a.size(), b.size());
  for (Index i = 0; i < a.size(); ++i) VERIFY(gemv_scalar_bits_equal(a(i), b(i)));
}

template <typename Scalar>
void gemv_signed_zero_parity() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Scalar nan_s(NumTraits<RealScalar>::quiet_NaN());
  const Scalar neg_one(RealScalar(-1));
  const Index rows_sz[] = {15, 135};
  const Index cols_sz[] = {3, 19};
  for (int ri = 0; ri < 2; ++ri) {
    for (int ci = 0; ci < 2; ++ci) {
      const Index rows = rows_sz[ri];
      const Index cols = cols_sz[ci];
      Matrix<Scalar, Dynamic, Dynamic, ColMajor> Acm = Matrix<Scalar, Dynamic, Dynamic, ColMajor>::Ones(rows, cols);
      Matrix<Scalar, Dynamic, Dynamic, RowMajor> Arm = Acm;
      Matrix<Scalar, Dynamic, 1> x = Matrix<Scalar, Dynamic, 1>::Zero(cols);
      Matrix<Scalar, Dynamic, 1> deq(rows), dadd(rows);

      const auto check_parity = [&](const auto& lhs, const auto& rhs) {
        deq.setConstant(nan_s);
        dadd.setZero();
        deq.noalias() = neg_one * lhs * rhs;
        dadd.noalias() += neg_one * lhs * rhs;
        gemv_verify_bitwise_equal(deq, dadd);
      };
      check_parity(Acm, x);
      check_parity(Arm, x);
      check_parity(Acm + Acm, x);
      check_parity(Arm + Arm, x);
    }
  }

  // Single-column Matrix and 1xKx1 GemvProduct signed-zero parity.
  Matrix<Scalar, Dynamic, Dynamic, ColMajor> A1cm = Matrix<Scalar, Dynamic, Dynamic, ColMajor>::Ones(17, 1);
  Matrix<Scalar, Dynamic, Dynamic, RowMajor> A1rm = A1cm;
  Matrix<Scalar, Dynamic, 1> x1 = Matrix<Scalar, Dynamic, 1>::Zero(1);
  Matrix<Scalar, Dynamic, 1> d1eq = Matrix<Scalar, Dynamic, 1>::Constant(17, nan_s);
  Matrix<Scalar, Dynamic, 1> d1add = Matrix<Scalar, Dynamic, 1>::Zero(17);
  d1eq.noalias() = neg_one * A1cm * x1;
  d1add.noalias() += neg_one * A1cm * x1;
  gemv_verify_bitwise_equal(d1eq, d1add);
  d1eq.setConstant(nan_s);
  d1add.setZero();
  d1eq.noalias() = neg_one * A1rm * x1;
  d1add.noalias() += neg_one * A1rm * x1;
  gemv_verify_bitwise_equal(d1eq, d1add);

  Matrix<Scalar, Dynamic, 1> d1s = Matrix<Scalar, Dynamic, 1>::Constant(34, nan_s);
  Matrix<Scalar, Dynamic, 1> d1s_add = Matrix<Scalar, Dynamic, 1>::Zero(34);
  Map<Matrix<Scalar, Dynamic, 1>, 0, InnerStride<2>> d1s_eq(d1s.data(), 17);
  Map<Matrix<Scalar, Dynamic, 1>, 0, InnerStride<2>> d1s_acc(d1s_add.data(), 17);
  d1s_eq.noalias() = neg_one * A1cm * x1;
  d1s_acc.noalias() += neg_one * A1cm * x1;
  gemv_verify_bitwise_equal(d1s_eq, d1s_acc);

  Matrix<Scalar, Dynamic, Dynamic> A1x9 = Matrix<Scalar, Dynamic, Dynamic>::Ones(1, 9);
  Matrix<Scalar, Dynamic, 1> x9 = Matrix<Scalar, Dynamic, 1>::Zero(9);
  Matrix<Scalar, 1, 1> s1_eq, s1_add;
  s1_eq(0, 0) = nan_s;
  s1_add(0, 0) = Scalar(RealScalar(0));
  s1_eq.noalias() = neg_one * A1x9 * x9;
  s1_add.noalias() += neg_one * A1x9 * x9;
  gemv_verify_bitwise_equal(s1_eq.reshaped(), s1_add.reshaped());
}

template <typename Scalar, int StorageOrder>
void gemv_overwrite_edge_cases_impl() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Scalar nan(NumTraits<RealScalar>::quiet_NaN());

  const Index row_sizes[] = {1, 3, 4, 7, 17, 65, 67, 167};
  const Index col_sizes[] = {0, 1, 3, 7, 11, 19, 65, 133};
  const Scalar alpha = (internal::random<int>(0, 1) ? Scalar(RealScalar(1.5)) : Scalar(RealScalar(-2.25))) +
                       Scalar(RealScalar(0.25)) * internal::random<Scalar>();
  const Scalar inf_val(NumTraits<RealScalar>::infinity());

  for (Index ri = 0; ri < 8; ++ri) {
    for (Index ci = 0; ci < 8; ++ci) {
      const Index rows = row_sizes[ri];
      const Index cols = col_sizes[ci];
      Mat A = Mat::Random(rows, cols);
      Vec x = Vec::Random(cols);
      Mat A_poison(rows, cols);
      Vec x_poison(cols);
      for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < cols; ++j) A_poison(i, j) = ((i + j) % 2 == 0) ? nan : inf_val;
      for (Index j = 0; j < cols; ++j) x_poison(j) = (j % 2 == 0) ? inf_val : nan;

      Vec expected = Vec::Zero(rows);
      for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < cols; ++j) expected(i) += A(i, j) * x(j);

      // Overwrite from NaN without alpha and with non-trivial alpha.
      Vec dst = Vec::Constant(rows, nan);
      dst.noalias() = A * x;
      VERIFY(dst.allFinite());
      if (cols == 0)
        VERIFY_IS_EQUAL(dst, expected);
      else
        VERIFY_IS_APPROX(dst, expected);

      dst.setConstant(nan);
      dst.noalias() = alpha * A * x;
      VERIFY(dst.allFinite());
      if (cols == 0)
        VERIFY_IS_EQUAL(dst, Vec::Zero(rows));
      else
        VERIFY_IS_APPROX(dst, alpha * expected);

      // Overwrite with alpha == 0 from NaN and poisoned NaN/Inf operands.
      dst.setConstant(nan);
      dst.noalias() = Scalar(0) * A_poison * x_poison;
      VERIFY(dst.allFinite());
      VERIFY_IS_EQUAL(dst, Vec::Zero(rows));

      // Accumulate (+=) after overwrite.
      dst.noalias() = A * x;
      dst.noalias() += Scalar(2) * A * x;
      if (cols == 0)
        VERIFY_IS_EQUAL(dst, expected);
      else
        VERIFY_IS_APPROX(dst, Scalar(3) * expected);

      // OnTheLeft (row * A) overwrite from NaN and accumulate.
      RowVec rv = RowVec::Random(rows);
      RowVec rv_poison(rows);
      for (Index i = 0; i < rows; ++i) rv_poison(i) = (i % 2 == 0) ? nan : inf_val;
      RowVec rv_expected = RowVec::Zero(cols);
      for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < cols; ++j) rv_expected(j) += rv(i) * A(i, j);
      RowVec rv_dst = RowVec::Constant(cols, nan);
      rv_dst.noalias() = rv * A;
      VERIFY(rv_dst.allFinite());
      if (cols > 0) VERIFY_IS_APPROX(rv_dst, rv_expected);
      rv_dst.setConstant(nan);
      rv_dst.noalias() = Scalar(0) * rv_poison * A_poison;
      VERIFY(rv_dst.allFinite());
      VERIFY_IS_EQUAL(rv_dst, RowVec::Zero(cols));
      rv_dst.noalias() = rv * A;
      rv_dst.noalias() += alpha * rv * A;
      if (cols > 0) VERIFY_IS_APPROX(rv_dst, (Scalar(1) + alpha) * rv_expected);
    }
  }

  // Non-unit-stride dest and non-unit-stride rhs (overwrite from NaN, +=, and finite gap sentinel).
  {
    const Index rows = 37, cols = 29;
    Mat A = Mat::Random(rows, cols);
    Vec x_raw = Vec::Random(cols * 2);
    Map<const Vec, 0, InnerStride<2>> x_strided(x_raw.data(), cols);
    Mat A_poison = Mat::Constant(rows, cols, nan);
    Vec x_poison_raw = Vec::Constant(cols * 2, inf_val);
    Map<const Vec, 0, InnerStride<2>> x_poison_strided(x_poison_raw.data(), cols);

    Vec expected = Vec::Zero(rows);
    for (Index i = 0; i < rows; ++i)
      for (Index j = 0; j < cols; ++j) expected(i) += A(i, j) * x_strided(j);

    const Scalar sentinel(RealScalar(42.5));
    Vec dst_raw = Vec::Constant(rows * 2, sentinel);
    Map<Vec, 0, InnerStride<2>> dst_strided(dst_raw.data(), rows);
    dst_strided.setConstant(nan);
    dst_strided.noalias() = A * x_strided;
    VERIFY(dst_strided.allFinite());
    VERIFY_IS_APPROX(dst_strided, expected);
    dst_strided.noalias() += alpha * A * x_strided;
    VERIFY_IS_APPROX(dst_strided, (Scalar(1) + alpha) * expected);

    // Zero alpha overwrite on strided dest with poisoned operands.
    dst_strided.setConstant(nan);
    dst_strided.noalias() = Scalar(0) * A_poison * x_poison_strided;
    VERIFY(dst_strided.allFinite());
    VERIFY_IS_EQUAL(dst_strided, Vec::Zero(rows));
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(dst_raw(2 * i + 1), sentinel);
  }

  // 1 x K x 1 via GemvProduct and GeneralMatrixMatrix::evalWithoutGemm (plus 1 x N / M x 1 evalWithoutGemm).
  {
    const Index ks[] = {0, 1, 7, 33, 65};
    for (Index ki = 0; ki < 5; ++ki) {
      const Index k = ks[ki];
      Mat m_row = Mat::Random(1, k);
      Mat m_col = Mat::Random(k, 1);
      RowVec rv = m_row;
      Vec v = m_col;
      Scalar expected(0);
      for (Index j = 0; j < k; ++j) expected += m_row(0, j) * m_col(j, 0);

      // Mat(1, k) * Vec(k) -> GemvProduct
      Matrix<Scalar, 1, 1> res;
      res(0, 0) = nan;
      res.noalias() = m_row * v;
      VERIFY(res.allFinite());
      VERIFY_IS_APPROX(res(0, 0), expected);

      // RowVec(k) * Mat(k, 1) -> GemvProduct
      res(0, 0) = nan;
      res.noalias() = rv * m_col;
      VERIFY(res.allFinite());
      VERIFY_IS_APPROX(res(0, 0), expected);

      // Mat(1, k) * Mat(k, 1) -> GemmProduct -> evalWithoutGemm
      Mat res_mat(1, 1);
      res_mat(0, 0) = nan;
      res_mat.noalias() = m_row * m_col;
      VERIFY(res_mat.allFinite());
      VERIFY_IS_APPROX(res_mat(0, 0), expected);

      Mat m_row_poison = Mat::Constant(1, k, nan);
      Mat m_col_poison = Mat::Constant(k, 1, inf_val);
      res_mat(0, 0) = nan;
      res_mat.noalias() = Scalar(0) * m_row_poison * m_col_poison;
      VERIFY(res_mat.allFinite());
      VERIFY_IS_EQUAL(res_mat(0, 0), Scalar(0));

      res(0, 0) = alpha;
      res.noalias() += m_row * v;
      VERIFY(numext::abs(res(0, 0) - (alpha + expected)) <=
             test_precision<Scalar>() * (numext::abs(alpha) + m_row.norm() * v.norm() + RealScalar(1)));
      res_mat(0, 0) = alpha;
      res_mat.noalias() += m_row * m_col;
      VERIFY(numext::abs(res_mat(0, 0) - (alpha + expected)) <=
             test_precision<Scalar>() * (numext::abs(alpha) + m_row.norm() * m_col.norm() + RealScalar(1)));
    }
    // GeneralMatrixMatrix::evalWithoutGemm for Mat(m, k) * Mat(k, 1) and Mat(1, k) * Mat(k, n).
    Mat A_mxk = Mat::Random(17, 19);
    Mat B_kx1 = Mat::Random(19, 1);
    Mat C_mx1 = Mat::Constant(17, 1, nan);
    C_mx1.noalias() = A_mxk * B_kx1;
    VERIFY(C_mx1.allFinite());
    VERIFY_IS_APPROX(C_mx1, A_mxk.lazyProduct(B_kx1.col(0)));
    C_mx1.noalias() += A_mxk * B_kx1;
    VERIFY_IS_APPROX(C_mx1, Scalar(2) * A_mxk.lazyProduct(B_kx1.col(0)));

    Mat A_1xk = Mat::Random(1, 19);
    Mat B_kxn = Mat::Random(19, 17);
    Mat C_1xn = Mat::Constant(1, 17, nan);
    C_1xn.noalias() = A_1xk * B_kxn;
    VERIFY(C_1xn.allFinite());
    VERIFY_IS_APPROX(C_1xn, A_1xk.row(0).lazyProduct(B_kxn));
    C_1xn.noalias() += A_1xk * B_kxn;
    VERIFY_IS_APPROX(C_1xn, Scalar(2) * A_1xk.row(0).lazyProduct(B_kxn));
  }
}

struct MockGemvAccumOnly {
  static void run(Index rows, Index, const int*, const int*, double* res, Index resIncr, double alpha) {
    for (Index i = 0; i < rows; ++i) res[i * resIncr] += alpha * 3.0;
  }
};

struct MockGemvOptOut {
  static constexpr bool CanOverwrite = false;
  static void run(Index rows, Index, const int*, const int*, double* res, Index resIncr, double alpha) {
    for (Index i = 0; i < rows; ++i) res[i * resIncr] += alpha * 5.0;
  }
  static void run_overwrite(Index, Index, const int*, const int*, double*, Index, double) {
    VERIFY(false && "run_overwrite must not be called when CanOverwrite is false");
  }
};

template <typename Scalar, int Order>
void verify_gemv_indexed_view() {
  const Scalar nan_s = NumTraits<Scalar>::quiet_NaN();
  const Index cols_list[] = {1, 7};
  VectorXi idx(5);
  idx << 0, 2, 4, 6, 8;
  for (int ci = 0; ci < 2; ++ci) {
    const Index cols = cols_list[ci];
    Matrix<Scalar, Dynamic, Dynamic, Order> A = Matrix<Scalar, Dynamic, Dynamic, Order>::Random(5, cols);
    Matrix<Scalar, Dynamic, 1> x = Matrix<Scalar, Dynamic, 1>::Random(cols);
    Matrix<Scalar, Dynamic, 1> expected = A.lazyProduct(x);
    Matrix<Scalar, Dynamic, 1> storage = Matrix<Scalar, Dynamic, 1>::Constant(10, Scalar(42.5));
    storage(idx).setConstant(nan_s);
    storage(idx).noalias() = A * x;
    VERIFY(storage(idx).allFinite());
    VERIFY_IS_APPROX(storage(idx), expected);
    storage(idx).noalias() += A * x;
    VERIFY_IS_APPROX(storage(idx), Scalar(2) * expected);
    for (Index k = 0; k < 5; ++k) VERIFY_IS_EQUAL(storage(2 * k + 1), Scalar(42.5));
  }
}

template <typename S>
void gemv_16bit_overwrite_edge_cases() {
  const S nan_s = NumTraits<S>::quiet_NaN();
  const S inf_s = NumTraits<S>::infinity();
  const auto check_pz = [](const S& v) { VERIFY(v == S(0.0f) && !(numext::signbit)(v)); };

  gemv_signed_zero_parity<S>();

  // 1xKx1 zero-factor short-circuit must match multi-row zero on poisoned operands (0 * poison -> 0, not NaN).
  Matrix<S, Dynamic, Dynamic> A_1x5_poison = Matrix<S, Dynamic, Dynamic>::Constant(1, 5, nan_s);
  Matrix<S, Dynamic, 1> x_5_poison = Matrix<S, Dynamic, 1>::Constant(5, inf_s);
  Matrix<S, 1, 1> s1_p;
  s1_p(0, 0) = nan_s;
  s1_p.noalias() = S(0.0f) * A_1x5_poison * x_5_poison;
  check_pz(s1_p(0, 0));
  s1_p(0, 0) = nan_s;
  internal::generic_product_impl<Matrix<S, Dynamic, Dynamic>, Matrix<S, Dynamic, 1>, DenseShape, DenseShape,
                                 GemvProduct>::scaleAndEvalTo(s1_p, A_1x5_poison, x_5_poison, S(0.0f));
  check_pz(s1_p(0, 0));

  // Multi-column ColMajor and RowMajor overwrite from NaN and +=.
  Matrix<S, Dynamic, Dynamic, ColMajor> A_cm_mc = Matrix<S, Dynamic, Dynamic, ColMajor>::Random(15, 13);
  Matrix<S, Dynamic, Dynamic, RowMajor> A_rm_mc = A_cm_mc;
  Matrix<S, Dynamic, 1> x_mc = Matrix<S, Dynamic, 1>::Random(13);
  Matrix<S, Dynamic, 1> exp_mc = A_cm_mc.lazyProduct(x_mc);
  Matrix<S, Dynamic, 1> dst_mc = Matrix<S, Dynamic, 1>::Constant(15, nan_s);
  dst_mc.noalias() = A_cm_mc * x_mc;
  VERIFY(dst_mc.allFinite());
  VERIFY_IS_APPROX(dst_mc, exp_mc);
  dst_mc.noalias() += A_cm_mc * x_mc;
  VERIFY_IS_APPROX(dst_mc, S(2.0f) * exp_mc);
  dst_mc.setConstant(nan_s);
  dst_mc.noalias() = A_rm_mc * x_mc;
  VERIFY(dst_mc.allFinite());
  VERIFY_IS_APPROX(dst_mc, exp_mc);
  dst_mc.noalias() += A_rm_mc * x_mc;
  VERIFY_IS_APPROX(dst_mc, S(2.0f) * exp_mc);
}

template <int>
void gemv_can_overwrite_and_indexed_checks() {
  // Compile-time CanOverwrite checks for built-in vs unsupported kernels.
  {
#if defined(EIGEN_VECTORIZE_GENERIC) || !defined(EIGEN_VECTORIZE_VSX) || defined(EIGEN_USE_BLAS) || \
    defined(EIGEN_VECTORIZE_SME)
    using LhsMapF = internal::const_blas_data_mapper<float, Index, ColMajor>;
    using RhsMapF = internal::const_blas_data_mapper<float, Index, RowMajor>;
#endif
#if defined(EIGEN_VECTORIZE_GENERIC) || !defined(EIGEN_VECTORIZE_VSX)
    using LhsMapD = internal::const_blas_data_mapper<double, Index, ColMajor>;
    using RhsMapD = internal::const_blas_data_mapper<double, Index, RowMajor>;
    using CF = std::complex<float>;
    using LhsMapCF = internal::const_blas_data_mapper<CF, Index, ColMajor>;
    using RhsMapCF = internal::const_blas_data_mapper<CF, Index, RowMajor>;
    STATIC_CHECK((internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, float, LhsMapF, ColMajor, false, float, RhsMapF, false, BuiltIn>>::value));
    STATIC_CHECK((internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, double, LhsMapD, ColMajor, false, double, RhsMapD, false, BuiltIn>>::value));
    STATIC_CHECK((internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, CF, LhsMapCF, ColMajor, false, CF, RhsMapCF, false, BuiltIn>>::value));
#endif
#if defined(EIGEN_USE_BLAS) || (!defined(EIGEN_VECTORIZE_GENERIC) && defined(EIGEN_VECTORIZE_SME))
    STATIC_CHECK((!internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, float, LhsMapF, ColMajor, false, float, RhsMapF, false>>::value));
#endif
    using LhsMapH = internal::const_blas_data_mapper<Eigen::half, Index, ColMajor>;
    using RhsMapH = internal::const_blas_data_mapper<Eigen::half, Index, RowMajor>;
    STATIC_CHECK((!internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, Eigen::half, LhsMapH, ColMajor, false, Eigen::half, RhsMapH, false>>::value));
    using LhsMapBF = internal::const_blas_data_mapper<Eigen::bfloat16, Index, ColMajor>;
    using RhsMapBF = internal::const_blas_data_mapper<Eigen::bfloat16, Index, RowMajor>;
    STATIC_CHECK((!internal::gemv_can_overwrite<internal::general_matrix_vector_product<
                      Index, Eigen::bfloat16, LhsMapBF, ColMajor, false, Eigen::bfloat16, RhsMapBF, false>>::value));
    STATIC_CHECK((!internal::gemv_can_overwrite<MockGemvAccumOnly>::value));
    STATIC_CHECK((!internal::gemv_can_overwrite<MockGemvOptOut>::value));
  }
}

struct EtGemvProduct {
  double v;
};
struct EtGemvScalar {
  double v = 0;
  EtGemvScalar() = default;
  EtGemvScalar(double x) : v(x) {}
  EtGemvScalar& operator=(const EtGemvProduct& p) {
    v = p.v;
    return *this;
  }
  EtGemvScalar& operator+=(const EtGemvProduct& p) {
    v += p.v;
    return *this;
  }
  EtGemvScalar& operator+=(const EtGemvScalar& o) {
    v += o.v;
    return *this;
  }
  EtGemvScalar operator+(const EtGemvScalar& o) const { return EtGemvScalar(v + o.v); }
  bool operator==(const EtGemvScalar& o) const { return v == o.v; }
};
inline EtGemvScalar operator*(const EtGemvScalar& a, const EtGemvScalar& b) { return EtGemvScalar(a.v * b.v); }
namespace Eigen {
namespace internal {
template <>
EIGEN_DEVICE_FUNC inline EtGemvScalar pmul(const EtGemvScalar& a, const EtGemvScalar& b) {
  return EtGemvScalar(a.v * b.v);
}
template <>
struct mul_impl<EtGemvScalar, EtGemvScalar> {
  EIGEN_DEVICE_FUNC static inline EtGemvProduct run(const EtGemvScalar& a, const EtGemvScalar& b) {
    return EtGemvProduct{a.v * b.v};
  }
};
}  // namespace internal
}  // namespace Eigen

struct NoEqScalar {
  double v = 0;
  NoEqScalar() = default;
  NoEqScalar(double x) : v(x) {}
  NoEqScalar& operator+=(const NoEqScalar& o) {
    v += o.v;
    return *this;
  }
  NoEqScalar operator+(const NoEqScalar& o) const { return NoEqScalar(v + o.v); }
  NoEqScalar operator*(const NoEqScalar& o) const { return NoEqScalar(v * o.v); }
};
namespace Eigen {
template <>
struct NumTraits<NoEqScalar> : NumTraits<double> {
  using Real = NoEqScalar;
  using NonInteger = NoEqScalar;
  using Nested = NoEqScalar;
  enum { RequireInitialization = 0 };
};
}  // namespace Eigen

template <int>
void gemv_complex_overwrite_edge_cases() {
  // Mixed real-complex GEMV (ColMajor and RowMajor: overwrite from NaN, alpha=0, cols=0, and +=).
  {
    const float nan_f = NumTraits<float>::quiet_NaN();
    const std::complex<float> nan_cf(nan_f, nan_f);
    const Index rows = 35;
    const Index mixed_cols[] = {0, 27};
    for (int ci = 0; ci < 2; ++ci) {
      const Index cols = mixed_cols[ci];
      MatrixXcf Ac = MatrixXcf::Random(rows, cols);
      VectorXf xr = VectorXf::Random(cols);
      VectorXcf expected_cr = Ac.lazyProduct(xr.cast<std::complex<float>>());

      Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor> Ac_row = Ac;
      MatrixXf Ar = MatrixXf::Random(rows, cols);
      Matrix<float, Dynamic, Dynamic, RowMajor> Ar_row = Ar;
      VectorXcf xc = VectorXcf::Random(cols);
      VectorXcf expected_rc = Ar.cast<std::complex<float>>().lazyProduct(xc);

      std::complex<float> calpha(1.5f, -0.75f);
      const auto verify_order = [&](const auto& Am_c, const auto& Am_r) {
        VectorXcf dst_c = VectorXcf::Constant(rows, nan_cf);
        dst_c.noalias() = Am_c * xr;
        VERIFY(dst_c.allFinite());
        if (cols == 0)
          VERIFY_IS_EQUAL(dst_c, VectorXcf::Zero(rows));
        else
          VERIFY_IS_APPROX(dst_c, expected_cr);

        dst_c.setConstant(nan_cf);
        dst_c.noalias() = 2.0f * Am_c * xr;
        VERIFY(dst_c.allFinite());
        if (cols > 0) VERIFY_IS_APPROX(dst_c, 2.0f * expected_cr);

        dst_c.setConstant(nan_cf);
        dst_c.noalias() = calpha * Am_c * xr;
        VERIFY(dst_c.allFinite());
        if (cols > 0) VERIFY_IS_APPROX(dst_c, calpha * expected_cr);

        dst_c.noalias() += 2.0f * Am_c * xr;
        if (cols > 0) VERIFY_IS_APPROX(dst_c, (calpha + std::complex<float>(2.0f)) * expected_cr);

        dst_c.setConstant(nan_cf);
        dst_c.noalias() = Am_r * xc;
        VERIFY(dst_c.allFinite());
        if (cols == 0)
          VERIFY_IS_EQUAL(dst_c, VectorXcf::Zero(rows));
        else
          VERIFY_IS_APPROX(dst_c, expected_rc);

        dst_c.setConstant(nan_cf);
        dst_c.noalias() = calpha * Am_r * xc;
        VERIFY(dst_c.allFinite());
        if (cols > 0) VERIFY_IS_APPROX(dst_c, calpha * expected_rc);

        dst_c.setConstant(nan_cf);
        dst_c.noalias() = std::complex<float>(0) * Am_r * xc;
        VERIFY(dst_c.allFinite());
        VERIFY_IS_EQUAL(dst_c, VectorXcf::Zero(rows));
      };
      verify_order(Ac, Ar);
      verify_order(Ac_row, Ar_row);
    }
  }

  // RealView of strided complex vector (OnTheRight and OnTheLeft) and RowMajor matrix column.
  {
    const float nan_f = NumTraits<float>::quiet_NaN();
    const Index c_len = 9;
    const Index r_len = 2 * c_len;
    const Index cols = 13;
    MatrixXf A_col = MatrixXf::Random(r_len, cols);
    Matrix<float, Dynamic, Dynamic, RowMajor> A_row = A_col;
    VectorXf x = VectorXf::Random(cols);
    VectorXf expected = A_col.lazyProduct(x);

    VectorXcf storage(c_len * 2);
    const std::complex<float> sentinel_cf(42.5f, -13.25f);
    storage.setConstant(sentinel_cf);
    Map<VectorXcf, 0, InnerStride<Dynamic>> strided_map(storage.data(), c_len, InnerStride<Dynamic>(2));
    strided_map.realView().setConstant(nan_f);
    strided_map.realView().noalias() = A_col * x;
    VERIFY(strided_map.realView().allFinite());
    VERIFY_IS_APPROX(strided_map.realView().matrix(), expected);
    strided_map.realView().noalias() += A_col * x;
    VERIFY_IS_APPROX(strided_map.realView().matrix(), 2.0f * expected);
    for (Index i = 0; i < c_len; ++i) VERIFY_IS_EQUAL(storage(2 * i + 1), sentinel_cf);

    strided_map.realView().setConstant(nan_f);
    strided_map.realView().noalias() = A_row * x;
    VERIFY(strided_map.realView().allFinite());
    VERIFY_IS_APPROX(strided_map.realView().matrix(), expected);

    // OnTheLeft strided RealView destination.
    strided_map.realView().setConstant(nan_f);
    strided_map.realView().transpose().noalias() = x.transpose() * A_col.transpose();
    VERIFY(strided_map.realView().allFinite());
    VERIFY_IS_APPROX(strided_map.realView().matrix(), expected);
    strided_map.realView().transpose().noalias() += x.transpose() * A_row.transpose();
    VERIFY_IS_APPROX(strided_map.realView().matrix(), 2.0f * expected);
    for (Index i = 0; i < c_len; ++i) VERIFY_IS_EQUAL(storage(2 * i + 1), sentinel_cf);

    Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor> mat_rm =
        Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>::Constant(c_len, 3, sentinel_cf);
    mat_rm.col(1).realView().setConstant(nan_f);
    mat_rm.col(1).realView().noalias() = A_col * x;
    VERIFY(mat_rm.col(1).realView().allFinite());
    VERIFY_IS_APPROX(mat_rm.col(1).realView().matrix(), expected);
    mat_rm.col(1).realView().noalias() += A_col * x;
    VERIFY_IS_APPROX(mat_rm.col(1).realView().matrix(), 2.0f * expected);
    VERIFY_IS_EQUAL(mat_rm.col(0), VectorXcf::Constant(c_len, sentinel_cf));
    VERIFY_IS_EQUAL(mat_rm.col(2), VectorXcf::Constant(c_len, sentinel_cf));
  }

  // Complex Inf parity: (1, 0) * (inf, inf) must match += (and stay (inf, inf) on RowMajor & 1xKx1).
  {
    const float inf_f = NumTraits<float>::infinity();
    const std::complex<float> c_inf(inf_f, inf_f);
    const std::complex<float> c_inf_real(inf_f, 0.0f);
    const std::complex<float> c_one_one(1.0f, 1.0f);
    const std::complex<float> c_one(1.0f, 0.0f);
    const Index rows = 17, cols = 11;

    // A_rm = (inf, 0), xc = (1, 1): inner product is (inf, inf) without 0*inf.
    Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor> A_rm =
        Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>::Constant(rows, cols, c_inf_real);
    Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor> A_rm_cinf =
        Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>::Constant(rows, cols, c_inf);
    MatrixXcf A_cm = A_rm;
    VectorXcf xc = VectorXcf::Constant(cols, c_one_one);
    VectorXcf xc_inf = VectorXcf::Constant(cols, c_inf);
    VectorXf xr = VectorXf::Constant(cols, 1.0f);
    Matrix<float, Dynamic, Dynamic, RowMajor> Ar_rm =
        Matrix<float, Dynamic, Dynamic, RowMajor>::Constant(rows, cols, 1.0f);

    const auto verify_inf = [&](const VectorXcf& v) {
      for (Index i = 0; i < v.size(); ++i) VERIFY_IS_EQUAL(v(i), c_inf);
    };
    const auto verify_parity = [](const VectorXcf& a, const VectorXcf& b) {
      VERIFY_IS_EQUAL(a.size(), b.size());
      for (Index i = 0; i < a.size(); ++i) {
        VERIFY_IS_EQUAL((numext::isnan)(a(i).real()), (numext::isnan)(b(i).real()));
        VERIFY_IS_EQUAL((numext::isnan)(a(i).imag()), (numext::isnan)(b(i).imag()));
        if (!(numext::isnan)(a(i).real())) VERIFY_IS_EQUAL(a(i).real(), b(i).real());
        if (!(numext::isnan)(a(i).imag())) VERIFY_IS_EQUAL(a(i).imag(), b(i).imag());
      }
    };

    VectorXcf dst(rows);
    dst.setZero();
    dst.noalias() = c_one * A_rm * xc;
    verify_inf(dst);
    dst.setZero();
    dst.noalias() += c_one * A_rm * xc;
    verify_inf(dst);

    dst.setZero();
    dst.noalias() = c_one * A_rm_cinf * xr;
    verify_inf(dst);
    dst.setZero();
    dst.noalias() += c_one * A_rm_cinf * xr;
    verify_inf(dst);

    dst.setZero();
    dst.noalias() = c_one * Ar_rm * xc_inf;
    verify_inf(dst);
    dst.setZero();
    dst.noalias() += c_one * Ar_rm * xc_inf;
    verify_inf(dst);

    // ColMajor overwrite matches += parity; real scalar 1.0f scales components without 0*inf NaN.
    VectorXcf dst_eq = VectorXcf::Zero(rows);
    VectorXcf dst_add = VectorXcf::Zero(rows);
    dst_eq.noalias() = c_one * A_cm * xc;
    dst_add.noalias() += c_one * A_cm * xc;
    verify_parity(dst_eq, dst_add);
    dst.setZero();
    dst.noalias() = 1.0f * A_cm * xc;
    verify_inf(dst);
    dst.setZero();
    dst.noalias() += 1.0f * A_cm * xc;
    verify_inf(dst);

    MatrixXcf r_1xk = MatrixXcf::Constant(1, cols, c_inf_real);
    VectorXcf v_kx1 = VectorXcf::Constant(cols, c_one_one);
    MatrixXcf m_kx1 = v_kx1;
    Matrix<std::complex<float>, 1, 1> d1, d1_add;
    // When scalar alpha=(1,0) reaches GemvProduct (via evalWithoutGemm or scaleAndEvalTo),
    // internal::mul preserves (inf, inf) for both = and +=.
    d1(0, 0) = std::complex<float>(0);
    d1.noalias() = c_one * (r_1xk * m_kx1);
    VERIFY_IS_EQUAL(d1(0, 0), c_inf);
    d1(0, 0) = std::complex<float>(0);
    d1.noalias() += c_one * (r_1xk * m_kx1);
    VERIFY_IS_EQUAL(d1(0, 0), c_inf);
    using Gemv1x1 = internal::generic_product_impl<MatrixXcf, VectorXcf, DenseShape, DenseShape, GemvProduct>;
    d1(0, 0) = std::complex<float>(0);
    Gemv1x1::scaleAndEvalTo(d1, r_1xk, v_kx1, c_one);
    VERIFY_IS_EQUAL(d1(0, 0), c_inf);
    d1(0, 0) = std::complex<float>(0);
    Gemv1x1::scaleAndAddTo(d1, r_1xk, v_kx1, c_one);
    VERIFY_IS_EQUAL(d1(0, 0), c_inf);
    // When c_one folds into r_1xk, overwrite and += stay identical.
    d1(0, 0) = std::complex<float>(0);
    d1_add(0, 0) = std::complex<float>(0);
    d1.noalias() = c_one * r_1xk * v_kx1;
    d1_add.noalias() += c_one * r_1xk * v_kx1;
    verify_parity(VectorXcf::Constant(1, d1(0, 0)), VectorXcf::Constant(1, d1_add(0, 0)));
  }

  // ComplexByReal signed-zero with complex alpha (copy_back overwrite path).
  {
    const float nan_f = NumTraits<float>::quiet_NaN();
    const std::complex<float> nan_cf(nan_f, nan_f);
    MatrixXcf Ac_real_rhs = MatrixXcf::Ones(11, 7);
    VectorXf xr_zero = VectorXf::Zero(7);
    VectorXcf dc = VectorXcf::Constant(11, nan_cf);
    dc.noalias() = std::complex<float>(-1.0f, -1.0f) * Ac_real_rhs * xr_zero;
    for (Index i = 0; i < 11; ++i) {
      VERIFY(dc(i).real() == 0.0f && !(numext::signbit)(dc(i).real()));
      VERIFY(dc(i).imag() == 0.0f && !(numext::signbit)(dc(i).imag()));
    }
  }
}

template <int>
void gemv_int_bool_overwrite_edge_cases() {
  // int & uint16_t (including narrow unsigned wrapping under UBSan and direct scaleAndEvalTo/-= with alpha != 1).
  {
    MatrixXi Ai = random_for_arithmetic<MatrixXi>(17, 13);
    VectorXi xi = random_for_arithmetic<VectorXi>(13);
    VectorXi ei = VectorXi::Zero(17);
    for (Index i = 0; i < 17; ++i)
      for (Index j = 0; j < 13; ++j) ei(i) += Ai(i, j) * xi(j);
    const auto check_int = [&](const auto& Am) {
      VectorXi di = VectorXi::Constant(17, 999);
      di.noalias() = Am * xi;
      VERIFY_IS_EQUAL(di, ei);
      di.noalias() += 2 * Am * xi;
      VERIFY_IS_EQUAL(di, 3 * ei);
      di.noalias() = 0 * Am * xi;
      VERIFY_IS_EQUAL(di, VectorXi::Zero(17));
    };
    check_int(Ai);
    check_int(Matrix<int, Dynamic, Dynamic, RowMajor>(Ai));

    using U16 = std::uint16_t;
    const U16 ualpha = U16(0x8003);
    Matrix<U16, Dynamic, Dynamic, ColMajor> Au_cm(13, 11);
    for (Index i = 0; i < 13; ++i)
      for (Index j = 0; j < 11; ++j) Au_cm(i, j) = static_cast<U16>(0xFFFCu + ((i * 7 + j * 3) & 3));
    Matrix<U16, Dynamic, 1> xu(11);
    for (Index j = 0; j < 11; ++j) xu(j) = static_cast<U16>(0xFFF0u + j);
    Matrix<U16, Dynamic, 1> xu_onehot = Matrix<U16, Dynamic, 1>::Zero(11);
    xu_onehot(3) = U16(0xFFFF);
    Matrix<U16, Dynamic, 1> eu(13), eu_onehot(13), eu_nonblas(13), eu_nonblas_unit(13);
    for (Index i = 0; i < 13; ++i) {
      unsigned sum_u = 0, sum_oh = 0, sum_nb = 0;
      for (Index j = 0; j < 11; ++j) {
        sum_u += unsigned(Au_cm(i, j)) * unsigned(xu(j));
        sum_oh += unsigned(Au_cm(i, j)) * unsigned(xu_onehot(j));
        sum_nb += unsigned(U16(Au_cm(i, j) + U16(1))) * unsigned(xu(j));
      }
      eu(i) = static_cast<U16>(unsigned(ualpha) * sum_u);
      eu_onehot(i) = static_cast<U16>(unsigned(ualpha) * sum_oh);
      eu_nonblas(i) = static_cast<U16>(unsigned(ualpha) * sum_nb);
      eu_nonblas_unit(i) = static_cast<U16>(sum_nb);
    }
    const auto check_u16 = [&](const auto& Am) {
      Matrix<U16, Dynamic, 1> du = Matrix<U16, Dynamic, 1>::Constant(13, U16(77));
      du.noalias() = ualpha * Am * xu;
      VERIFY_IS_EQUAL(du, eu);
      du.noalias() += ualpha * Am * xu;
      VERIFY_IS_EQUAL(du, (U16(2) * eu).eval());
      du.noalias() = ualpha * Am * xu_onehot;
      VERIFY_IS_EQUAL(du, eu_onehot);
    };
    check_u16(Au_cm);
    Matrix<U16, Dynamic, Dynamic, RowMajor> Au_rm = Au_cm;
    check_u16(Au_rm);

    // Direct ColMajor & RowMajor non-BLAS scaleAndEvalTo with alpha != 1, and public -=.
    Matrix<U16, Dynamic, Dynamic, ColMajor> ones_cm = Matrix<U16, Dynamic, Dynamic, ColMajor>::Constant(13, 11, U16(1));
    Matrix<U16, Dynamic, Dynamic, RowMajor> ones_rm = ones_cm;
    Matrix<U16, Dynamic, 1> du(13);
    const auto check_nonblas_u16 = [&](const auto& expr_nb) {
      using Expr = internal::remove_all_t<decltype(expr_nb)>;
      du.setConstant(U16(77));
      internal::generic_product_impl<Expr, Matrix<U16, Dynamic, 1>, DenseShape, DenseShape, GemvProduct>::scaleAndEvalTo(
          du, expr_nb, xu, ualpha);
      VERIFY_IS_EQUAL(du, eu_nonblas);
      du.setConstant(U16(5));
      du.noalias() -= expr_nb * xu;
      for (Index i = 0; i < 13; ++i) VERIFY_IS_EQUAL(du(i), static_cast<U16>(5u - unsigned(eu_nonblas_unit(i))));
    };
    check_nonblas_u16(Au_cm + ones_cm);
    check_nonblas_u16(Au_rm + ones_rm);

    Matrix<U16, Dynamic, Dynamic> Au_1xk = Au_cm.row(0);
    Matrix<U16, 1, 1> du1;
    du1(0, 0) = U16(9);
    du1.noalias() = ualpha * Au_1xk * xu;
    VERIFY_IS_EQUAL(du1(0, 0), eu(0));
  }

  // bool scalar overwrite across Packet16b (rows >= 16), cols=0, alpha=false, and +=.
  {
    using MatB_cm = Matrix<bool, Dynamic, Dynamic, ColMajor>;
    using MatB_rm = Matrix<bool, Dynamic, Dynamic, RowMajor>;
    using VecB = Matrix<bool, Dynamic, 1>;
    const Index rows = 23, cols = 9;
    MatB_cm Ab_cm = MatB_cm::Random(rows, cols);
    MatB_rm Ab_rm = Ab_cm;
    VecB xb = VecB::Random(cols);
    VecB eb = VecB::Zero(rows);
    for (Index i = 0; i < rows; ++i)
      for (Index j = 0; j < cols; ++j) eb(i) = eb(i) || (Ab_cm(i, j) && xb(j));
    VecB db = VecB::Constant(rows, true);
    db.noalias() = Ab_cm * xb;
    VERIFY_IS_EQUAL(db, eb);
    db.setConstant(true);
    db.noalias() = Ab_rm * xb;
    VERIFY_IS_EQUAL(db, eb);
    db.noalias() += Ab_rm * xb;
    VERIFY_IS_EQUAL(db, eb);
    db.setConstant(true);
    internal::generic_product_impl<MatB_rm, VecB, DenseShape, DenseShape, GemvProduct>::scaleAndEvalTo(db, Ab_rm, xb,
                                                                                                       false);
    VERIFY_IS_EQUAL(db, VecB::Zero(rows));
    db.setConstant(true);
    db.noalias() = Ab_cm.leftCols(0) * xb.head(0);
    VERIFY_IS_EQUAL(db, VecB::Zero(rows));
  }
}

template <int>
void gemv_custom_and_dispatch_edge_cases() {
  gemv_can_overwrite_and_indexed_checks<0>();

  // rows == 0 overwrite, non-commutative scalars, EtGemvScalar, NoEqScalar, and mock dispatchers.
  {
    MatrixXf A0(0, 5);
    VectorXf x0 = VectorXf::Random(5);
    VectorXf dst0(0);
    dst0.noalias() = A0 * x0;
    VERIFY_IS_EQUAL(dst0.size(), Index(0));
    Matrix<float, Dynamic, Dynamic, RowMajor> A0_rm(0, 5);
    dst0.noalias() = A0_rm * x0;
    VERIFY_IS_EQUAL(dst0.size(), Index(0));

    // Non-commutative scalar overwrite and accumulate (OnTheRight and OnTheLeft).
    {
      using NC = noncommutative_scalar::Quaternion;
      using MatNC = Matrix<NC, Dynamic, Dynamic, ColMajor>;
      using VecNC = Matrix<NC, Dynamic, 1>;
      using RowVecNC = Matrix<NC, 1, Dynamic>;
      MatNC A_nc(5, 4);
      VecNC x_nc(4);
      RowVecNC rv_nc(5);
      for (Index i = 0; i < 5; ++i)
        for (Index j = 0; j < 4; ++j) A_nc(i, j) = NC(double(i + 1), double(j + 2), -1.0, double(i + j));
      for (Index j = 0; j < 4; ++j) x_nc(j) = NC(double(j + 3), -2.0, double(j + 1), 4.0);
      for (Index i = 0; i < 5; ++i) rv_nc(i) = NC(double(i + 2), 1.5, double(-i), 2.5);
      VecNC expected_nc = VecNC::Zero(5);
      for (Index i = 0; i < 5; ++i)
        for (Index j = 0; j < 4; ++j) expected_nc(i) += A_nc(i, j) * x_nc(j);
      VecNC dst_nc = VecNC::Constant(5, NC(99.0));
      dst_nc.noalias() = A_nc * x_nc;
      for (Index i = 0; i < 5; ++i) VERIFY(dst_nc(i) == expected_nc(i));
      dst_nc.noalias() += A_nc * x_nc;
      VecNC expected2 = expected_nc + expected_nc;
      for (Index i = 0; i < 5; ++i) VERIFY(dst_nc(i) == expected2(i));

      RowVecNC rv_expected = RowVecNC::Zero(4);
      for (Index j = 0; j < 4; ++j)
        for (Index i = 0; i < 5; ++i) rv_expected(j) += rv_nc(i) * A_nc(i, j);
      RowVecNC rv_dst = RowVecNC::Constant(4, NC(99.0));
      rv_dst.noalias() = rv_nc * A_nc;
      for (Index j = 0; j < 4; ++j) VERIFY(rv_dst(j) == rv_expected(j));
      rv_dst.noalias() += rv_nc * A_nc;
      RowVecNC rv_expected2 = rv_expected + rv_expected;
      for (Index j = 0; j < 4; ++j) VERIFY(rv_dst(j) == rv_expected2(j));
      rv_dst.noalias() = NC(0.0) * rv_nc * A_nc;
      for (Index j = 0; j < 4; ++j) VERIFY(rv_dst(j) == NC(0.0));
      rv_dst.setConstant(NC(7.0));
      rv_dst.noalias() = rv_nc.head(0) * A_nc.topRows(0);
      for (Index j = 0; j < 4; ++j) VERIFY(rv_dst(j) == NC(0.0));
    }

    // Expression-template scalar where internal::mul returns an unevaluated product.
    {
      using MatET = Matrix<EtGemvScalar, Dynamic, Dynamic>;
      using VecET = Matrix<EtGemvScalar, Dynamic, 1>;
      using GemvET = internal::generic_product_impl<MatET, VecET, DenseShape, DenseShape, GemvProduct>;
      STATIC_CHECK(
          (std::is_same<decltype(internal::mul(EtGemvScalar(1), EtGemvScalar(1))), EtGemvProduct>::value));
      MatET A_et(3, 2);
      VecET x_et(2);
      for (Index i = 0; i < 3; ++i)
        for (Index j = 0; j < 2; ++j) A_et(i, j) = EtGemvScalar(double(i + j + 1));
      x_et(0) = EtGemvScalar(2.0);
      x_et(1) = EtGemvScalar(3.0);
      VecET dst_et = VecET::Constant(3, EtGemvScalar(99.0));
      dst_et.noalias() = A_et * x_et;
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_et(i).v, A_et(i, 0).v * x_et(0).v + A_et(i, 1).v * x_et(1).v);
      }
      GemvET::scaleAndEvalTo(dst_et, A_et, x_et, EtGemvScalar(2.0));
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_et(i).v, 2.0 * (A_et(i, 0).v * x_et(0).v + A_et(i, 1).v * x_et(1).v));
      }
      dst_et.noalias() += A_et * x_et;
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_et(i).v, 3.0 * (A_et(i, 0).v * x_et(0).v + A_et(i, 1).v * x_et(1).v));
      }
      MatET A_1x2 = A_et.row(0);
      Matrix<EtGemvScalar, 1, 1> d1_et;
      d1_et(0, 0) = EtGemvScalar(99.0);
      internal::generic_product_impl<MatET, VecET, DenseShape, DenseShape, GemvProduct>::scaleAndEvalTo(
          d1_et, A_1x2, x_et, EtGemvScalar(2.0));
      VERIFY_IS_EQUAL(d1_et(0, 0).v, 2.0 * (A_et(0, 0).v * x_et(0).v + A_et(0, 1).v * x_et(1).v));

      // Direct RowMajor EtGemvScalar::run_overwrite exercises gemv_store_scalar<false>.
      using RowMatET = Matrix<EtGemvScalar, Dynamic, Dynamic, RowMajor>;
      using LhsMapETRM = internal::const_blas_data_mapper<EtGemvScalar, Index, RowMajor>;
      using RhsMapETCM = internal::const_blas_data_mapper<EtGemvScalar, Index, ColMajor>;
      using GemvETRM = internal::general_matrix_vector_product<Index, EtGemvScalar, LhsMapETRM, RowMajor, false,
                                                               EtGemvScalar, RhsMapETCM, false>;
      RowMatET A_et_rm = A_et;
      dst_et = VecET::Constant(3, EtGemvScalar(99.0));
      GemvETRM::run_overwrite(3, 2, LhsMapETRM(A_et_rm.data(), A_et_rm.outerStride()),
                              RhsMapETCM(x_et.data(), x_et.innerStride()), dst_et.data(), Index(1), EtGemvScalar(2.0));
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_et(i).v, 2.0 * (A_et(i, 0).v * x_et(0).v + A_et(i, 1).v * x_et(1).v));
      }
    }

    // Custom scalar lacking operator== must compile on non-BLAS (A + A) * x (= and +=) and 1xKx1.
    {
      using MatNE = Matrix<NoEqScalar, Dynamic, Dynamic>;
      using VecNE = Matrix<NoEqScalar, Dynamic, 1>;
      MatNE A_ne(3, 2);
      VecNE x_ne(2);
      for (Index i = 0; i < 3; ++i)
        for (Index j = 0; j < 2; ++j) A_ne(i, j) = NoEqScalar(double(i + j + 1));
      x_ne(0) = NoEqScalar(2.0);
      x_ne(1) = NoEqScalar(3.0);
      VecNE dst_ne(3);
      dst_ne.noalias() = (A_ne + A_ne) * x_ne;
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_ne(i).v, 2.0 * (A_ne(i, 0).v * x_ne(0).v + A_ne(i, 1).v * x_ne(1).v));
      }
      dst_ne.noalias() += (A_ne + A_ne) * x_ne;
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(dst_ne(i).v, 4.0 * (A_ne(i, 0).v * x_ne(0).v + A_ne(i, 1).v * x_ne(1).v));
      }
      MatNE A_ne_1x2 = A_ne.row(0);
      Matrix<NoEqScalar, 1, 1> d1_ne;
      d1_ne.noalias() = (A_ne_1x2 + A_ne_1x2) * x_ne;
      VERIFY_IS_EQUAL(d1_ne(0, 0).v, 2.0 * (A_ne(0, 0).v * x_ne(0).v + A_ne(0, 1).v * x_ne(1).v));
      d1_ne.noalias() += (A_ne_1x2 + A_ne_1x2) * x_ne;
      VERIFY_IS_EQUAL(d1_ne(0, 0).v, 4.0 * (A_ne(0, 0).v * x_ne(0).v + A_ne(0, 1).v * x_ne(1).v));
    }

    // gemv_run_overwrite dispatch: accumulate-only mock and CanOverwrite = false opt-out mock.
    {
      int dummy = 0;
      const double sentinel = 42.5;
      double buf[10];
      for (int i = 0; i < 10; ++i) buf[i] = (i % 2 == 0) ? NumTraits<double>::quiet_NaN() : sentinel;
      internal::gemv_run_overwrite<MockGemvAccumOnly>(5, 4, &dummy, &dummy, buf, Index(2), 2.0);
      for (Index i = 0; i < 5; ++i) {
        VERIFY_IS_EQUAL(buf[2 * i], 6.0);
        VERIFY_IS_EQUAL(buf[2 * i + 1], sentinel);
      }
      for (int i = 0; i < 10; ++i) buf[i] = (i % 2 == 0) ? NumTraits<double>::quiet_NaN() : sentinel;
      internal::gemv_run_overwrite<MockGemvOptOut>(5, 4, &dummy, &dummy, buf, Index(2), 2.0);
      for (Index i = 0; i < 5; ++i) {
        VERIFY_IS_EQUAL(buf[2 * i], 10.0);
        VERIFY_IS_EQUAL(buf[2 * i + 1], sentinel);
      }
      for (int i = 0; i < 10; ++i) buf[i] = NumTraits<double>::quiet_NaN();
      internal::gemv_run_overwrite<MockGemvOptOut>(5, 0, &dummy, &dummy, buf, Index(2), 2.0);
      for (Index i = 0; i < 5; ++i) VERIFY_IS_EQUAL(buf[2 * i], 0.0);
      for (int i = 0; i < 10; ++i) buf[i] = NumTraits<double>::quiet_NaN();
      internal::gemv_run_overwrite<MockGemvOptOut>(5, 4, &dummy, &dummy, buf, Index(2), 0.0);
      for (Index i = 0; i < 5; ++i) VERIFY_IS_EQUAL(buf[2 * i], 0.0);
      internal::gemv_run_overwrite<MockGemvOptOut>(0, 4, &dummy, &dummy, static_cast<double*>(nullptr), Index(1), 2.0);
    }
  }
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
  CALL_SUBTEST_1((gemv_overwrite_edge_cases_impl<float, ColMajor>()));
  CALL_SUBTEST_1((gemv_overwrite_edge_cases_impl<float, RowMajor>()));
  CALL_SUBTEST_1(gemv_signed_zero_parity<float>());
  CALL_SUBTEST_1((verify_gemv_indexed_view<float, ColMajor>()));
  CALL_SUBTEST_1((verify_gemv_indexed_view<float, RowMajor>()));
  CALL_SUBTEST_2((gemv_overwrite_edge_cases_impl<double, ColMajor>()));
  CALL_SUBTEST_2((gemv_overwrite_edge_cases_impl<double, RowMajor>()));
  CALL_SUBTEST_2(gemv_signed_zero_parity<double>());
  CALL_SUBTEST_2((verify_gemv_indexed_view<double, ColMajor>()));
  CALL_SUBTEST_2((verify_gemv_indexed_view<double, RowMajor>()));
  CALL_SUBTEST_3(gemv_int_bool_overwrite_edge_cases<0>());
  CALL_SUBTEST_4((gemv_overwrite_edge_cases_impl<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_4((gemv_overwrite_edge_cases_impl<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_4(gemv_signed_zero_parity<std::complex<float>>());
  CALL_SUBTEST_4(gemv_complex_overwrite_edge_cases<0>());
  CALL_SUBTEST_6(gemv_custom_and_dispatch_edge_cases<0>());
  CALL_SUBTEST_7((gemv_overwrite_edge_cases_impl<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_7((gemv_overwrite_edge_cases_impl<std::complex<double>, RowMajor>()));
  CALL_SUBTEST_11(gemv_16bit_overwrite_edge_cases<Eigen::bfloat16>());
  CALL_SUBTEST_12(gemv_16bit_overwrite_edge_cases<Eigen::half>());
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
