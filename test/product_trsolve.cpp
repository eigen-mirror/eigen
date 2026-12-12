// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// Enables the runtime malloc tracking that trsolve_no_malloc() needs. Allocation stays allowed
// by default; only the explicit set_is_malloc_allowed(false) windows below check it.
#define EIGEN_RUNTIME_NO_MALLOC

#include "main.h"
#include "fp_control.h"

#include <cfenv>

// Coefficients of a Mode triangle that flag every read outside the stored triangle, including the diagonal of a
// unit triangle.
template <typename Scalar, int Mode>
struct triangle_only_functor {
  bool* touched;
  Scalar operator()(Index i, Index j) const {
    const bool outside = ((Mode & Upper) ? i > j : i < j) || (i == j && (Mode & UnitDiag));
    if (outside) *touched = true;
    return i == j ? Scalar(2) : Scalar(1) / Scalar(Index(2) + i + j);
  }
};

template <int Mode, typename Scalar>
void trsolve_scaled_triangle_only(Index size) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  bool touched = false;
  const auto a = Mat::NullaryExpr(size, size, triangle_only_functor<Scalar, Mode>{&touched});
  const Mat dense = a.template triangularView<Mode>();
  VERIFY(!touched);
  const Scalar s(3);
  const Vec b = Vec::Random(size);
  Vec x = b;
  (s * a).template triangularView<Mode>().solveInPlace(x);
  VERIFY(!touched);
  Vec ref = b;
  (s * dense).eval().template triangularView<Mode>().solveInPlace(ref);
  VERIFY_IS_APPROX(x, ref);
}

template <typename Scalar>
void trsolve_scaled_reads_triangle_only(Index size) {
  trsolve_scaled_triangle_only<Lower, Scalar>(size);
  trsolve_scaled_triangle_only<Upper, Scalar>(size);
  trsolve_scaled_triangle_only<UnitLower, Scalar>(size);
  trsolve_scaled_triangle_only<UnitUpper, Scalar>(size);
}

#define VERIFY_TRSM(TRI, XB)                             \
  {                                                      \
    (XB).setRandom();                                    \
    ref = (XB);                                          \
    (TRI).solveInPlace(XB);                              \
    VERIFY_IS_APPROX((TRI).toDenseMatrix() * (XB), ref); \
    (XB).setRandom();                                    \
    ref = (XB);                                          \
    (XB) = (TRI).solve(XB);                              \
    VERIFY_IS_APPROX((TRI).toDenseMatrix() * (XB), ref); \
  }

#define VERIFY_TRSM_ONTHERIGHT(TRI, XB)                                                      \
  {                                                                                          \
    (XB).setRandom();                                                                        \
    ref = (XB);                                                                              \
    (TRI).transpose().template solveInPlace<OnTheRight>(XB.transpose());                     \
    VERIFY_IS_APPROX((XB).transpose() * (TRI).transpose().toDenseMatrix(), ref.transpose()); \
    (XB).setRandom();                                                                        \
    ref = (XB);                                                                              \
    (XB).transpose() = (TRI).transpose().template solve<OnTheRight>(XB.transpose());         \
    VERIFY_IS_APPROX((XB).transpose() * (TRI).transpose().toDenseMatrix(), ref.transpose()); \
  }

template <typename Scalar, int Size, int Cols>
void trsolve(int size = Size, int cols = Cols) {
  using RealScalar = typename NumTraits<Scalar>::Real;

  Matrix<Scalar, Size, Size, ColMajor> cmLhs(size, size);
  Matrix<Scalar, Size, Size, RowMajor> rmLhs(size, size);

  enum { colmajor = Size == 1 ? RowMajor : ColMajor, rowmajor = Cols == 1 ? ColMajor : RowMajor };
  Matrix<Scalar, Size, Cols, colmajor> cmRhs(size, cols);
  Matrix<Scalar, Size, Cols, rowmajor> rmRhs(size, cols);
  Matrix<Scalar, Dynamic, Dynamic, colmajor> ref(size, cols);

  cmLhs.setRandom();
  cmLhs *= static_cast<RealScalar>(0.1);
  cmLhs.diagonal().array() += static_cast<RealScalar>(1);
  rmLhs.setRandom();
  rmLhs *= static_cast<RealScalar>(0.1);
  rmLhs.diagonal().array() += static_cast<RealScalar>(1);

  VERIFY_TRSM(cmLhs.conjugate().template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM(cmLhs.adjoint().template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<Upper>(), cmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<Lower>(), rmRhs);
  VERIFY_TRSM(cmLhs.conjugate().template triangularView<Upper>(), rmRhs);
  VERIFY_TRSM(cmLhs.adjoint().template triangularView<Upper>(), rmRhs);

  VERIFY_TRSM(cmLhs.conjugate().template triangularView<UnitLower>(), cmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<UnitUpper>(), rmRhs);

  VERIFY_TRSM(rmLhs.template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM(rmLhs.conjugate().template triangularView<UnitUpper>(), rmRhs);

  VERIFY_TRSM_ONTHERIGHT(cmLhs.conjugate().template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Upper>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Lower>(), rmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.conjugate().template triangularView<Upper>(), rmRhs);

  VERIFY_TRSM_ONTHERIGHT(cmLhs.conjugate().template triangularView<UnitLower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<UnitUpper>(), rmRhs);

  VERIFY_TRSM_ONTHERIGHT(rmLhs.template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(rmLhs.conjugate().template triangularView<UnitUpper>(), rmRhs);

  // Triangles with a scalar factor, which a unit diagonal does not share.
  const Scalar s = Scalar(RealScalar(1.5)) + RealScalar(0.25) * internal::random<Scalar>();
  VERIFY_TRSM((s * cmLhs).template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM((-rmLhs).template triangularView<Upper>(), rmRhs);
  VERIFY_TRSM(s * cmLhs.template triangularView<Upper>(), rmRhs);
  VERIFY_TRSM((cmLhs * s).adjoint().template triangularView<UnitLower>(), cmRhs);
  VERIFY_TRSM((s * rmLhs).template triangularView<UnitUpper>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT((s * cmLhs).template triangularView<UnitLower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT((s * rmLhs).template triangularView<Upper>(), rmRhs);
  trsolve_scaled_reads_triangle_only<Scalar>(size);

  int c = internal::random<int>(0, cols - 1);
  VERIFY_TRSM(rmLhs.template triangularView<Lower>(), rmRhs.col(c));
  VERIFY_TRSM(cmLhs.template triangularView<Lower>(), rmRhs.col(c));

  // destination with a non-default inner-stride
  // see bug 1741
  {
    using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
    MatrixX buffer(2 * cmRhs.rows(), 2 * cmRhs.cols());
    Map<Matrix<Scalar, Size, Cols, colmajor>, 0, Stride<Dynamic, 2> > map1(
        buffer.data(), cmRhs.rows(), cmRhs.cols(), Stride<Dynamic, 2>(2 * cmRhs.outerStride(), 2));
    Map<Matrix<Scalar, Size, Cols, rowmajor>, 0, Stride<Dynamic, 2> > map2(
        buffer.data(), rmRhs.rows(), rmRhs.cols(), Stride<Dynamic, 2>(2 * rmRhs.outerStride(), 2));
    buffer.setZero();
    VERIFY_TRSM(cmLhs.conjugate().template triangularView<Lower>(), map1);
    buffer.setZero();
    VERIFY_TRSM(cmLhs.template triangularView<Lower>(), map2);

    // A runtime inner stride reaches the blocked kernels as OtherInnerStride == Dynamic, which the
    // compile-time 2 above does not; their panel offsets once multiplied by that constant.
    Map<Matrix<Scalar, Size, Cols, colmajor>, 0, Stride<Dynamic, Dynamic> > map3(
        buffer.data(), cmRhs.rows(), cmRhs.cols(), Stride<Dynamic, Dynamic>(2 * cmRhs.outerStride(), 2));
    Map<Matrix<Scalar, Size, Cols, rowmajor>, 0, Stride<Dynamic, Dynamic> > map4(
        buffer.data(), rmRhs.rows(), rmRhs.cols(), Stride<Dynamic, Dynamic>(2 * rmRhs.outerStride(), 2));
    buffer.setZero();
    VERIFY_TRSM(cmLhs.template triangularView<Lower>(), map3);
    buffer.setZero();
    VERIFY_TRSM(cmLhs.template triangularView<Upper>(), map4);
    buffer.setZero();
    VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Lower>(), map3);
    buffer.setZero();
    VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Upper>(), map4);
  }

  if (Size == Dynamic) {
    cmLhs.resize(0, 0);
    cmRhs.resize(0, cmRhs.cols());
    Matrix<Scalar, Size, Cols, colmajor> res = cmLhs.template triangularView<Lower>().solve(cmRhs);
    VERIFY_IS_EQUAL(res.rows(), 0);
    VERIFY_IS_EQUAL(res.cols(), cmRhs.cols());
    res = cmRhs;
    cmLhs.template triangularView<Lower>().solveInPlace(res);
    VERIFY_IS_EQUAL(res.rows(), 0);
    VERIFY_IS_EQUAL(res.cols(), cmRhs.cols());
  }
}

// Test triangular solve with non-unit inner stride at blocking boundary sizes.
// The scalar fallback path in trsmKernelR (TriangularSolverMatrix.h lines 156-166)
// is used when OtherInnerStride != 1. The existing bug 1741 test only uses
// InnerStride=2 at random sizes. This exercises the scalar path at sizes that
// trigger blocking transitions and tests additional configurations.
template <int>
void trsolve_strided_boundary() {
  using Scalar = double;
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;

  const int sizes[] = {1, 2, 3, 4, 8, 12, 16, 24, 32, 47, 48, 49, 64};
  for (int si = 0; si < 13; ++si) {
    int n = sizes[si];

    MatrixX lhs = MatrixX::Random(n, n);
    lhs *= 0.1;
    lhs.diagonal().array() += 1.0;

    // InnerStride = 2: ColMajor RHS, OnTheLeft, Lower
    {
      int cols = 5;
      MatrixX buffer(2 * n, 2 * cols);
      Map<MatrixX, 0, Stride<Dynamic, 2> > map(buffer.data(), n, cols, Stride<Dynamic, 2>(2 * n, 2));
      MatrixX ref(n, cols);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<Lower>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<Lower>().toDenseMatrix() * MatrixX(map), ref);
    }

    // InnerStride = 2: Upper triangular
    {
      int cols = 5;
      MatrixX buffer(2 * n, 2 * cols);
      Map<MatrixX, 0, Stride<Dynamic, 2> > map(buffer.data(), n, cols, Stride<Dynamic, 2>(2 * n, 2));
      MatrixX ref(n, cols);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<Upper>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<Upper>().toDenseMatrix() * MatrixX(map), ref);
    }

    // Runtime inner stride (OtherInnerStride == Dynamic), both sides
    {
      int cols = 5;
      MatrixX buffer(2 * n, 2 * cols);
      Map<MatrixX, 0, Stride<Dynamic, Dynamic> > map(buffer.data(), n, cols, Stride<Dynamic, Dynamic>(2 * n, 2));
      MatrixX ref(n, cols);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<Lower>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<Lower>().toDenseMatrix() * MatrixX(map), ref);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<Upper>().template solveInPlace<OnTheRight>(map.transpose());
      VERIFY_IS_APPROX(MatrixX(map.transpose()) * lhs.triangularView<Upper>().toDenseMatrix(), ref.transpose());
    }

    // InnerStride = 2: UnitLower (tests the UnitDiag path without diagonal scaling)
    {
      int cols = 3;
      MatrixX buffer(2 * n, 2 * cols);
      Map<MatrixX, 0, Stride<Dynamic, 2> > map(buffer.data(), n, cols, Stride<Dynamic, 2>(2 * n, 2));
      MatrixX ref(n, cols);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<UnitLower>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<UnitLower>().toDenseMatrix() * MatrixX(map), ref);
    }

    // InnerStride = 3: Less common stride to exercise the scalar path more thoroughly
    {
      int cols = 4;
      MatrixX buffer(3 * n, 3 * cols);
      Map<MatrixX, 0, Stride<Dynamic, 3> > map(buffer.data(), n, cols, Stride<Dynamic, 3>(3 * n, 3));
      MatrixX ref(n, cols);
      buffer.setZero();
      map.setRandom();
      ref = map;
      lhs.triangularView<Lower>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<Lower>().toDenseMatrix() * MatrixX(map), ref);
    }

    // Vector RHS with InnerStride = 2
    {
      using VecX = Matrix<Scalar, Dynamic, 1>;
      VecX buffer(2 * n);
      Map<VecX, 0, InnerStride<2> > map(buffer.data(), n, InnerStride<2>(2));
      buffer.setZero();
      map.setRandom();
      VecX ref = map;
      lhs.triangularView<Lower>().solveInPlace(map);
      VERIFY_IS_APPROX(lhs.triangularView<Lower>().toDenseMatrix() * VecX(map), ref);
    }
  }

  // Complex with non-unit stride: tests conjugation in the scalar fallback path.
  {
    using CScalar = std::complex<double>;
    using CMatrixX = Matrix<CScalar, Dynamic, Dynamic>;
    int n = 32;
    CMatrixX lhs = CMatrixX::Random(n, n);
    lhs *= CScalar(0.1);
    lhs.diagonal().array() += CScalar(1.0);

    int cols = 4;
    CMatrixX buffer(2 * n, 2 * cols);
    Map<CMatrixX, 0, Stride<Dynamic, 2> > map(buffer.data(), n, cols, Stride<Dynamic, 2>(2 * n, 2));
    CMatrixX ref(n, cols);

    // Conjugate Lower
    buffer.setZero();
    map.setRandom();
    ref = map;
    lhs.conjugate().triangularView<Lower>().solveInPlace(map);
    VERIFY_IS_APPROX(lhs.conjugate().triangularView<Lower>().toDenseMatrix() * CMatrixX(map), ref);

    // Adjoint Upper
    buffer.setZero();
    map.setRandom();
    ref = map;
    lhs.adjoint().triangularView<Lower>().solveInPlace(map);
    VERIFY_IS_APPROX(lhs.adjoint().triangularView<Lower>().toDenseMatrix() * CMatrixX(map), ref);
  }
}

void trsolve_indexed_view() {
  using MatrixX = Matrix<double, Dynamic, Dynamic>;
  using VectorX = Matrix<double, Dynamic, 1>;

  MatrixX lhs = MatrixX::Random(8, 8);
  lhs *= 0.1;
  lhs.diagonal().array() += 1.0;

  VectorX rhs = VectorX::Random(8);
  std::vector<int> indices{0, 1, 2, 7};

  MatrixX lhs_slice = lhs(indices, indices);
  VectorX rhs_slice = rhs(indices);
  VectorX expected = lhs_slice.triangularView<Upper>().solve(rhs_slice);

  VectorX actual = lhs(indices, indices).triangularView<Upper>().solve(rhs(indices));
  VERIFY_IS_APPROX(actual, expected);

  VectorX assigned = VectorX::Random(8);
  VectorX assigned_ref = assigned;
  assigned(indices) = lhs_slice.triangularView<Upper>().solve(rhs_slice);
  assigned_ref(indices) = expected;
  VERIFY_IS_APPROX(assigned, assigned_ref);

  VectorX inplace = rhs;
  VectorX inplace_ref = rhs;
  lhs_slice.triangularView<Upper>().solveInPlace(inplace(indices));
  inplace_ref(indices) = expected;
  VERIFY_IS_APPROX(inplace, inplace_ref);
}

#define VERIFY_TRSM_NO_MALLOC(TRI, XB, REF)                \
  {                                                        \
    (XB) = (REF);                                          \
    internal::set_is_malloc_allowed(false);                \
    (TRI).solveInPlace(XB);                                \
    internal::set_is_malloc_allowed(true);                 \
    VERIFY_IS_APPROX((TRI).toDenseMatrix() * (XB), (REF)); \
  }

#define VERIFY_TRSM_NO_MALLOC_ONTHERIGHT(TRI, XB, REF)     \
  {                                                        \
    (XB) = (REF);                                          \
    internal::set_is_malloc_allowed(false);                \
    (TRI).template solveInPlace<OnTheRight>(XB);           \
    internal::set_is_malloc_allowed(true);                 \
    VERIFY_IS_APPROX((XB) * (TRI).toDenseMatrix(), (REF)); \
  }

// Regression test for issue #3115: while malloc is disallowed, the AVX-512 trsm kernels delegate
// to the unspecialized kernel, which takes an upper-triangular panel by the opposite corner. The
// delegation used to keep the AVX-512 origin and solve outside the panel, reading and writing
// past the ends of both operands.
template <typename Scalar, int TriOptions>
void trsolve_no_malloc(int size, int cols) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using TriMatrix = Matrix<Scalar, Dynamic, Dynamic, TriOptions>;
  using RhsMatrix = Matrix<Scalar, Dynamic, Dynamic>;

  TriMatrix lhs = TriMatrix::Random(size, size) * RealScalar(0.1);
  lhs.diagonal().array() += RealScalar(1);

  RhsMatrix ref = RhsMatrix::Random(size, cols);
  RhsMatrix x(size, cols);

  VERIFY_TRSM_NO_MALLOC(lhs.template triangularView<Upper>(), x, ref);
  VERIFY_TRSM_NO_MALLOC(lhs.template triangularView<Lower>(), x, ref);
  VERIFY_TRSM_NO_MALLOC(lhs.template triangularView<UnitUpper>(), x, ref);
  VERIFY_TRSM_NO_MALLOC(lhs.template triangularView<UnitLower>(), x, ref);
  // The adjoint swaps the triangular operand's storage order.
  VERIFY_TRSM_NO_MALLOC(lhs.adjoint().template triangularView<Upper>(), x, ref);
  VERIFY_TRSM_NO_MALLOC(lhs.adjoint().template triangularView<Lower>(), x, ref);

  RhsMatrix refRight = RhsMatrix::Random(cols, size);
  RhsMatrix xRight(cols, size);

  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT(lhs.template triangularView<Upper>(), xRight, refRight);
  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT(lhs.template triangularView<Lower>(), xRight, refRight);
  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT(lhs.adjoint().template triangularView<Upper>(), xRight, refRight);
  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT(lhs.adjoint().template triangularView<Lower>(), xRight, refRight);
}

// A right-hand side of fixed size at most 8 takes the unrolled solver, which reads the coefficients of a scaled
// triangle itself: it needs no evaluated copy, and so no allocation, even when the matrix is dynamic.
template <typename Scalar, int Mode>
void trsolve_scaled_unrolled_no_malloc() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, 4, 1>;
  using RowVec = Matrix<Scalar, 1, 4>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  STATIC_CHECK((int(internal::trsolve_traits<Mat, Vec, OnTheLeft>::Unrolling) == CompleteUnrolling));
  STATIC_CHECK((int(internal::trsolve_traits<Mat, RowVec, OnTheRight>::Unrolling) == CompleteUnrolling));

  Mat lhs = Mat::Random(4, 4) * RealScalar(0.1);
  lhs.diagonal().array() += RealScalar(1);
  const Scalar s(3);
  Vec x, ref = Vec::Random();
  VERIFY_TRSM_NO_MALLOC((s * lhs).template triangularView<Mode>(), x, ref);
  RowVec xRight, refRight = RowVec::Random();
  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT((s * lhs).template triangularView<Mode>(), xRight, refRight);

  bool touched = false;
  const auto a = Mat::NullaryExpr(4, 4, triangle_only_functor<Scalar, Mode>{&touched});
  VERIFY_TRSM_NO_MALLOC((s * a).template triangularView<Mode>(), x, ref);
  VERIFY_TRSM_NO_MALLOC_ONTHERIGHT((s * a).template triangularView<Mode>(), xRight, refRight);
  VERIFY(!touched);
}

template <typename Scalar>
void trsolve_scaled_unrolled_no_malloc_all() {
  trsolve_scaled_unrolled_no_malloc<Scalar, Lower>();
  trsolve_scaled_unrolled_no_malloc<Scalar, Upper>();
  trsolve_scaled_unrolled_no_malloc<Scalar, UnitLower>();
  trsolve_scaled_unrolled_no_malloc<Scalar, UnitUpper>();
}

template <int>
void trsolve_no_malloc_all() {
  // The packed solver walks the triangular matrix in panels of max(mr, nr) columns; these sizes
  // straddle that width for both float and double. They also stay small enough that the solver's
  // blocking buffers come off the stack, since a heap allocation inside the windows below would
  // trip the guard for an unrelated reason.
  const int sizes[] = {1, 4, 17, 20, 24, 25, 40, 64};
  const int colCounts[] = {1, 5, 20};
  for (int size : sizes) {
    for (int cols : colCounts) {
      trsolve_no_malloc<float, ColMajor>(size, cols);
      trsolve_no_malloc<float, RowMajor>(size, cols);
      trsolve_no_malloc<double, ColMajor>(size, cols);
      trsolve_no_malloc<double, RowMajor>(size, cols);
      trsolve_no_malloc<std::complex<double>, ColMajor>(size, cols);
    }
  }
  trsolve_scaled_unrolled_no_malloc_all<float>();
  trsolve_scaled_unrolled_no_malloc_all<double>();
  trsolve_scaled_unrolled_no_malloc_all<std::complex<double>>();
}

// The blocked solvers take their k-block depth, and a solve on the left its column panels, from the
// cache sizes (issue #3162). Both take effect only for operands larger than the cache, which test-sized
// solves are not on most hosts, so the caches are set here for a budget of 520 columns of the operand:
// 1100 right-hand sides then span two full panels and a partial one, and on x86 the depth rises above
// the blocking's on either side. Both storage orders of the right-hand side reach both kernels from
// either side, since the dispatcher transposes a row-major operand.
template <typename Scalar>
void trsolve_panels(int size, int cols, bool allCases) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
  using RowMatrixX = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;

  const std::ptrdiff_t l1 = 32768, l2 = 65536;
  const std::ptrdiff_t panelL3 = 4 * 520 * std::ptrdiff_t(size) * std::ptrdiff_t(sizeof(Scalar));
  setCpuCacheSizes(l1, l2, panelL3);
  const std::ptrdiff_t budget = internal::triangular_solve_budget<Scalar>(l2, panelL3);
  // Reach: the budget holds fewer columns than the right-hand side has, and the operand exceeds it,
  // which deepens the k-blocks wherever the blocking leaves room.
  VERIFY(internal::triangular_solve_panel_columns(Index(size), Index(cols), budget,
                                                  Index(internal::gebp_traits<Scalar, Scalar>::nr)) < cols);
  VERIFY(std::ptrdiff_t(size) * cols > budget);

  // Scaling the off-diagonal part by 1/size keeps the triangles well conditioned whether the diagonal
  // is used or, for the unit views, taken as 1.
  MatrixX cmLhs = MatrixX::Random(size, size) / RealScalar(size);
  cmLhs.diagonal().array() += RealScalar(1);
  RowMatrixX rmLhs = cmLhs;
  MatrixX cmRhs(size, cols);
  RowMatrixX rmRhs(size, cols);
  MatrixX ref(size, cols);

  VERIFY_TRSM(cmLhs.template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<Upper>(), cmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<Lower>(), rmRhs);
  VERIFY_TRSM(cmLhs.template triangularView<Upper>(), rmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Upper>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Lower>(), rmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Upper>(), rmRhs);
  if (!allCases) return;

  VERIFY_TRSM(cmLhs.template triangularView<UnitLower>(), cmRhs);
  VERIFY_TRSM(cmLhs.adjoint().template triangularView<Upper>(), rmRhs);
  VERIFY_TRSM(rmLhs.template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM(rmLhs.conjugate().template triangularView<UnitUpper>(), rmRhs);

  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<UnitUpper>(), rmRhs);
  VERIFY_TRSM_ONTHERIGHT(cmLhs.adjoint().template triangularView<Lower>(), cmRhs);
  VERIFY_TRSM_ONTHERIGHT(rmLhs.template triangularView<Lower>(), rmRhs);
  VERIFY_TRSM_ONTHERIGHT(rmLhs.conjugate().template triangularView<UnitUpper>(), cmRhs);

  // A runtime inner stride, by which the panel origins must not be scaled.
  MatrixX buffer(2 * size, 2 * cols);
  Map<MatrixX, 0, Stride<Dynamic, Dynamic> > cmMap(buffer.data(), size, cols, Stride<Dynamic, Dynamic>(2 * size, 2));
  Map<RowMatrixX, 0, Stride<Dynamic, Dynamic> > rmMap(buffer.data(), size, cols, Stride<Dynamic, Dynamic>(2 * cols, 2));
  buffer.setZero();
  VERIFY_TRSM(cmLhs.template triangularView<Lower>(), cmMap);
  buffer.setZero();
  VERIFY_TRSM(cmLhs.template triangularView<Upper>(), rmMap);
  buffer.setZero();
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Upper>(), cmMap);
  buffer.setZero();
  VERIFY_TRSM_ONTHERIGHT(cmLhs.template triangularView<Lower>(), rmMap);

  // A few rows beside a column-major triangle half of which exceeds the budget: only the triangle makes
  // this solve on the right deep.
  const std::ptrdiff_t triangleL3 = std::ptrdiff_t(size) * size * std::ptrdiff_t(sizeof(Scalar));
  setCpuCacheSizes(l1, l2, triangleL3);
  const std::ptrdiff_t triangleBudget = internal::triangular_solve_budget<Scalar>(l2, triangleL3);
  VERIFY(std::ptrdiff_t(size) * size / 2 > triangleBudget && std::ptrdiff_t(size) * 7 <= triangleBudget);
  RowMatrixX fewRows(size, 7);
  VERIFY_TRSM_ONTHERIGHT(rmLhs.template triangularView<Lower>(), fewRows);
  VERIFY_TRSM_ONTHERIGHT(rmLhs.template triangularView<Upper>(), fewRows);
}

template <typename Scalar>
void trsolve_panels_restoring_caches(int size, int cols, bool allCases) {
  std::ptrdiff_t l1, l2, l3, l3_per_cpu;
  internal::manage_caching_sizes(GetAction, &l1, &l2, &l3, &l3_per_cpu);
  trsolve_panels<Scalar>(size, cols, allCases);
  internal::manage_caching_sizes(SetAction, &l1, &l2, &l3, &l3_per_cpu);
}

// The AVX-512 kernel solves a column-major right-hand side in a row-major scratch panel whose width is rounded up.
// The padding is uninitialized and must not be solved for: here it would overflow when scaled by the inverse of the
// diagonal. The check relies on the allocator handing the freed block of huge values back to the kernel, so with
// another allocator it can pass without reaching the padding; it cannot fail spuriously. The block's size is that of
// the kernel's panel, sizeBTemp in triSolve().
template <typename Scalar>
void trsolve_ignores_scratch_padding() {
#if defined(FE_OVERFLOW) && defined(FE_INVALID)
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
  for (int rows : {6, 9, 17}) {
    for (int cols : {5, 13, 29}) {
      MatrixX tri = MatrixX::Random(rows, rows) / Scalar(512 * rows);
      tri.diagonal().setConstant(Scalar(1) / Scalar(256));
      const MatrixX rhs = MatrixX::Random(rows, cols);
      MatrixX x = rhs;
      {
        const Index psize = internal::packet_traits<Scalar>::size;
        const Index size = ((numext::mini<Index>(15 * psize, cols) + psize - 1) / psize + 4) * psize * 64;
        Scalar* block = static_cast<Scalar*>(internal::handmade_aligned_malloc(sizeof(Scalar) * size, 64));
        std::fill(block, block + size, NumTraits<Scalar>::highest());
        internal::handmade_aligned_free(block);
      }
      const int raised = fp_exceptions_raised_by(FE_OVERFLOW | FE_INVALID,
                                                 [&]() { tri.template triangularView<Upper>().solveInPlace(x); });
      if (raised >= 0) VERIFY_IS_EQUAL(raised, 0);
      VERIFY_IS_APPROX(tri.template triangularView<Upper>() * x, rhs);
    }
  }
#else
  std::cout << "SKIP: scratch padding check: FE_OVERFLOW or FE_INVALID is unavailable.\n";
#endif
}

// Row k of T scaled by a subnormal s (column k for a solve on the right) leaves the solution of T X = B (X T = B)
// unchanged, but |t_kk| = min / 8, whose reciprocal overflows. The solves are judged by the componentwise backward
// error max |B - T X| / (|T| |X| + |B|), which the scaling leaves unchanged. Right-hand sides of one column take the
// vector solver; those of 16 columns take the matrix solver's packet kernels.
template <typename Scalar, int StorageOrder>
void trsolve_extreme_diagonal(Index n, const Scalar& phase) {
  using Real = typename NumTraits<Scalar>::Real;
  using RealMatrix = Matrix<Real, Dynamic, Dynamic>;
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic>;
  const Real smallest = (std::numeric_limits<Real>::min)();
  const Real denormMin = (std::numeric_limits<Real>::denorm_min)();
  const bool gradualUnderflow = subnormalDivisionIsExact<Real>() && underflowProbe<Real>() != Real(0);
  if (!gradualUnderflow)
    std::cout << "SKIP: trsolve_extreme_diagonal's small diagonals need gradual underflow and IEEE 754 division by "
                 "subnormals."
              << std::endl;
  const auto check = [&](const Tri& tri, const Rhs& b, const Rhs& x, bool right) {
    VERIFY(x.allFinite());
    const Rhs residual = right ? Rhs(b - x * tri) : Rhs(b - tri * x);
    const RealMatrix scale =
        right ? RealMatrix(x.cwiseAbs() * tri.cwiseAbs()) : RealMatrix(tri.cwiseAbs() * x.cwiseAbs());
    const Real relative = Real(16 * n) * NumTraits<Real>::epsilon();
    // Products that underflow carry an absolute error of up to denorm_min / 2 instead of a relative one.
    const Real absolute = Real(16 * n) * denormMin;
    VERIFY((residual.cwiseAbs().array() <= relative * (scale + b.cwiseAbs()).array() + absolute).all());
  };
  // A real solve, all of it Eigen's arithmetic, must not form the reciprocals that overflow. Complex solves divide
  // with std::complex, whose implementations may raise FE_OVERFLOW on their own. Only GCC is held to this: its default
  // -ftrapping-math keeps a division behind the check that guards it, while Clang by default assumes that
  // floating-point operations do not trap and may hoist it (Apple clang 21 does, on an Apple M4).
  const auto solve = [](const Tri& tri, bool upper, bool right, auto& x) {
    const auto run = [&]() {
      if (upper && right)
        tri.template triangularView<Upper>().template solveInPlace<OnTheRight>(x);
      else if (upper)
        tri.template triangularView<Upper>().solveInPlace(x);
      else if (right)
        tri.template triangularView<Lower>().template solveInPlace<OnTheRight>(x);
      else
        tri.template triangularView<Lower>().solveInPlace(x);
    };
#if defined(FE_OVERFLOW)
    const int raised = fp_exceptions_raised_by(FE_OVERFLOW, run);
    if (EIGEN_COMP_GNUC_STRICT && !NumTraits<Scalar>::IsComplex && raised >= 0) VERIFY_IS_EQUAL(raised, 0);
#else
    run();
#endif
  };
  // Cases 0-2 scale row (column) k by s, so the diagonal coefficient is (n + 1) s phase: subnormal, whose reciprocal
  // overflows, then two whose reciprocals are near 1 / min and near min. Case 3 sets the diagonal coefficient alone to
  // 3/4 max phase, above 1 / min; for complex phases its norm1 overflows.
  const Real scales[] = {smallest / Real(8 * (n + 1)), smallest, Real(1) / (Real(4 * (n + 1)) * smallest)};
  for (int c = gradualUnderflow ? 0 : 2; c < 4; ++c) {
    for (Index k : {Index(0), n / 2, n - 1}) {
      for (int right = 0; right < 2; ++right) {
        Tri t = Tri::Ones(n, n);
        t.diagonal().array() += Scalar(Real(n));
        if (c == 3)
          t(k, k) = Scalar(Real(0.75) * (std::numeric_limits<Real>::max)()) * phase;
        else if (right)
          t.col(k) *= Scalar(scales[c]) * phase;
        else
          t.row(k) *= Scalar(scales[c]) * phase;
        // The solution is all ones, except in case 3: there x(k) = 1 / sqrt(max) keeps the right-hand side far below
        // max, where std::complex division (libc++'s) can overflow.
        Matrix<Scalar, Dynamic, 1> w = Matrix<Scalar, Dynamic, 1>::Ones(n);
        if (c == 3) w(k) = Scalar(Real(1) / numext::sqrt((std::numeric_limits<Real>::max)()));
        for (int upper = 0; upper < 2; ++upper) {
          const Tri tri = upper ? Tri(t.template triangularView<Upper>()) : Tri(t.template triangularView<Lower>());
          for (Index cols : {1, 16}) {
            const Rhs b = right ? Rhs(w.transpose().replicate(cols, 1) * tri) : Rhs(tri * w.replicate(1, cols));
            Rhs x = b;
            solve(tri, upper, right, x);
            check(tri, b, x, right);
          }
          if (right) {
            Matrix<Scalar, 1, Dynamic> x = w.transpose() * tri;
            const Rhs b = x;
            solve(tri, upper, true, x);
            check(tri, b, x, true);
          } else {
            Matrix<Scalar, Dynamic, 1> x = tri * w;
            const Rhs b = x;
            solve(tri, upper, false, x);
            check(tri, b, x, false);
          }
        }
      }
    }
  }
}

// Solves with d as the one non-unit diagonal coefficient, at three positions k, and b in row k of a zero x (column k on
// the right): for a vector and for 1, 3 and 16 right-hand sides in both storage orders, on both sides. Row (column) k
// must become expected = b / d to within 8 epsilon |expected|, and the rest stay 0. diagonal_divider rounds at most 6
// times to form its factors and 3 times to apply them, 4.5 epsilon in all; the rest is for rounding in expected. The
// bound is formed from expected / 2, as |expected| can exceed max.
template <typename Scalar, int StorageOrder>
void trsolve_check_diagonal_quotient(const Scalar& d, const Scalar& b, const Scalar& expected) {
  using Real = typename NumTraits<Scalar>::Real;
  const Real tolerance = Real(16) * NumTraits<Real>::epsilon() * numext::abs(expected * Real(0.5));
  VERIFY((numext::isfinite)(tolerance));
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  using ColMajorRhs = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMajorRhs = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  const auto check = [&](const Tri& tri, bool upper, bool right, Index k, auto x) {
    if (right)
      x.col(k).setConstant(b);
    else
      x.row(k).setConstant(b);
    if (upper && right)
      tri.template triangularView<Upper>().template solveInPlace<OnTheRight>(x);
    else if (upper)
      tri.template triangularView<Upper>().solveInPlace(x);
    else if (right)
      tri.template triangularView<Lower>().template solveInPlace<OnTheRight>(x);
    else
      tri.template triangularView<Lower>().solveInPlace(x);
    VERIFY(x.allFinite());
    for (Index i = 0; i < x.rows(); ++i) {
      for (Index j = 0; j < x.cols(); ++j) {
        if ((right ? j : i) == k)
          VERIFY(numext::abs(x(i, j) - expected) <= tolerance);
        else
          VERIFY_IS_EQUAL(x(i, j), Scalar(0));
      }
    }
  };
  for (Index n : {1, 8, 9, 19, 70}) {
    for (Index k : {Index(0), n / 2, n - 1}) {
      Tri tri = Tri::Identity(n, n);
      tri(k, k) = d;
      for (bool upper : {false, true}) {
        check(tri, upper, /*right=*/false, k, Matrix<Scalar, Dynamic, 1>::Zero(n).eval());
        for (Index m : {1, 3, 16}) {
          check(tri, upper, /*right=*/false, k, ColMajorRhs::Zero(n, m).eval());
          check(tri, upper, /*right=*/false, k, RowMajorRhs::Zero(n, m).eval());
          check(tri, upper, /*right=*/true, k, ColMajorRhs::Zero(m, n).eval());
          check(tri, upper, /*right=*/true, k, RowMajorRhs::Zero(m, n).eval());
        }
      }
    }
  }
}

// No solver, for one right-hand side or several, on either side, may overflow where b / a(k, k) does not. For
// a(k, k) = (0.75, -0.25) the quotient is about (0.95, 0.65) max, while b (1 / a(k, k)) passes through 1.05 max without
// fused multiply-adds. For a(k, k) = (1, 10) and b = (max, max) the quotient is (11, -9) max / 101, but the real part
// of b conj(a / norm1(a)) is max (1 + 10) / 11 = max before rounding: unless diagonal_divider halves it, rounding the
// two products overflows it (in double).
template <typename Real, int StorageOrder>
void trsolve_complex_near_overflow() {
  using Scalar = std::complex<Real>;
  const Real big = (std::numeric_limits<Real>::max)();
  const Real big_over_20 = big / Real(20);
  const Real big_over_101 = big / Real(101);
  // The quotients are (19, 13) max / 20 and (11, -9) max / 101: a literal 0.95 is a double, too coarse for long double.
  const Scalar cases[][3] = {
      {Scalar(Real(0.75), Real(-0.25)), Scalar(Real(0.875) * big, Real(0.25) * big),
       Scalar(Real(19) * big_over_20, Real(13) * big_over_20)},
      {Scalar(Real(1), Real(10)), Scalar(big, big), Scalar(Real(11) * big_over_101, Real(-9) * big_over_101)}};
  for (const auto& c : cases) trsolve_check_diagonal_quotient<Scalar, StorageOrder>(c[0], c[1], c[2]);
}

// (inf, 0) / (0.6, 0.8) = (inf, -inf) in packets and in scalar code alike: multiplying (inf, -inf) by the complex
// number (r, 0) would give NaN through -inf * 0. On the right, the 17 rows of x fill whole packets and leave a tail
// for every packet size from 2 to 16. Dividing by (3, 4) takes diagonal_divider's other form (s <= 1).
template <typename Real>
void trsolve_complex_infinite_rhs() {
  using Scalar = std::complex<Real>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Real inf = std::numeric_limits<Real>::infinity();
  for (const Scalar d : {Scalar(Real(0.6), Real(0.8)), Scalar(Real(3), Real(4))}) {
    const Mat tri = Mat::Constant(1, 1, d);
    for (bool right : {false, true}) {
      Mat x = right ? Mat::Constant(17, 1, Scalar(inf, 0)) : Mat::Constant(1, 17, Scalar(inf, 0));
      if (right)
        tri.template triangularView<Lower>().template solveInPlace<OnTheRight>(x);
      else
        tri.template triangularView<Lower>().solveInPlace(x);
      for (Index j = 0; j < x.cols(); ++j) {
        for (Index i = 0; i < x.rows(); ++i) VERIFY_IS_EQUAL(x(i, j), Scalar(inf, -inf));
      }
    }
  }
}

// One evaluation of a lazy triangle reads each coefficient once.
struct trsolve_counting_diagonal {
  int* calls;
  double operator()(Index i, Index j) const {
    ++*calls;
    return i == j ? 2.0 : 0.0;
  }
};

// A right-hand side of one column takes the vector solver, which evaluates a lazy triangle once, as the matrix solver
// does: the dispatch to it must not evaluate the triangle first.
void trsolve_lazy_triangle_evaluated_once() {
  const Index n = 9;
  for (bool right : {false, true}) {
    int calls = 0;
    const auto tri = MatrixXd::NullaryExpr(n, n, trsolve_counting_diagonal{&calls});
    MatrixXd x = right ? MatrixXd::Ones(1, n) : MatrixXd::Ones(n, 1);
    if (right)
      tri.triangularView<Lower>().solveInPlace<OnTheRight>(x);
    else
      tri.triangularView<Lower>().solveInPlace(x);
    VERIFY(calls <= n * n);
    VERIFY_IS_APPROX(x, MatrixXd::Constant(x.rows(), x.cols(), 0.5));
  }
}

// The reciprocal check rejects a complex coefficient near max without overflowing in |Re a| + |Im a|.
template <typename Real>
void trsolve_reciprocal_check_near_max() {
#if defined(FE_OVERFLOW)
  using Scalar = std::complex<Real>;
  const Real big = Real(0.75) * (std::numeric_limits<Real>::max)();
  const Scalar in[1] = {Scalar(big, big)};
  Scalar safe[1];
  const int raised = fp_exceptions_raised_by_staged<1, 1>(FE_OVERFLOW, in, safe, [](const Scalar* a, Scalar* out) {
    out[0] = Scalar(Real(internal::has_safe_reciprocal(a[0])));
  });
  VERIFY_IS_EQUAL(safe[0], Scalar(0));
  if (raised >= 0) VERIFY_IS_EQUAL(raised, 0);
#endif
}

// Solves T x = b in place for a vector x and for x of one column (both take the vector solver) and, when cols > 1, for
// x of cols columns; b(k, :) = value, b is zero elsewhere. Returns the solutions side by side.
template <typename Tri>
Matrix<typename Tri::Scalar, Dynamic, Dynamic> trsolve_single_row_rhs(const Tri& tri, bool upper, Index k,
                                                                      const typename Tri::Scalar& value, Index cols) {
  using Scalar = typename Tri::Scalar;
  using Rhs = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = tri.rows();
  const auto solve = [&](auto& x) {
    if (upper)
      tri.template triangularView<Upper>().solveInPlace(x);
    else
      tri.template triangularView<Lower>().solveInPlace(x);
  };
  Matrix<Scalar, Dynamic, 1> vector = Matrix<Scalar, Dynamic, 1>::Zero(n);
  vector(k) = value;
  Rhs column = vector;
  Rhs matrix = Rhs::Zero(n, cols);
  matrix.row(k).setConstant(value);
  solve(vector);
  solve(column);
  if (cols > 1) solve(matrix);
  Rhs all(n, cols > 1 ? cols + 2 : 2);
  all.col(0) = vector;
  all.col(1) = column;
  if (cols > 1) all.rightCols(cols) = matrix;
  return all;
}

// Under x86 FTZ without DAZ, min - |Im a| and |Re a| + |Im a| flush to 0 for a = i |Im a| with |Im a| subnormal. The
// reciprocal check must still reject a, so that every solver divides by it, as std::complex does. The right-hand side
// b = i min stays normal: FTZ would flush a subnormal one as soon as the solvers add 0 to it.
template <typename Real, int StorageOrder>
void trsolve_subnormal_diagonal_flush_to_zero() {
  using Scalar = std::complex<Real>;
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const ScopedFlushToZero flush(FlushToZeroMode::Results);
  if (!flush.isSupported() || flush.mode() != FlushToZeroMode::Results) {
    std::cout << "SKIP: trsolve_subnormal_diagonal_flush_to_zero needs flush-to-zero of results alone (x86 FTZ)."
              << std::endl;
    return;
  }
  const Real smallest = (std::numeric_limits<Real>::min)();
  for (const Real im : {smallest / Real(2), (std::numeric_limits<Real>::denorm_min)()}) {
    volatile Real opaque = im;
    const Scalar a(Real(0), Real(opaque));
    const Scalar b(Real(0), smallest);
    // min / |Im a| is 2 or 2^(digits - 1), exact.
    const Scalar expected(smallest / im, Real(0));
    volatile Real quotient = numext::real(b / a);
    if (!(Real(quotient) == numext::real(expected))) {
      std::cout << "SKIP: std::complex division by i |Im a| is inexact under FTZ." << std::endl;
      continue;
    }
    for (Index n : {1, 9}) {
      for (Index k : {Index(0), n / 2, n - 1}) {
        Tri tri = Tri::Identity(n, n);
        tri(k, k) = a;
        for (bool upper : {false, true}) {
          const Matrix<Scalar, Dynamic, Dynamic> x = trsolve_single_row_rhs(tri, upper, k, b, 16);
          Matrix<Scalar, Dynamic, Dynamic> solution = Matrix<Scalar, Dynamic, Dynamic>::Zero(n, x.cols());
          solution.row(k).setConstant(expected);
          VERIFY_IS_EQUAL(x, solution);
        }
      }
    }
  }
}

// 1 / (2 norm1(a)) is subnormal for norm1(a) in (1 / (2 min), 1 / min], which the reciprocal check accepts: flushed to
// 0 as a result (x86 FTZ) or as an input (x86 DAZ), it makes a divider that returns NaN. The first two diagonals have
// norm1(a) = 1 / min and 3 / (4 min); the quotients (1, 0.5) and (1, 1) are normal. The last two divide a right-hand
// side equal to a, of about min: the products of x conj(a / norm1(a)) / 2 would flush to 0 although the quotient is 1.
// min is volatile, so that the compiler cannot fold the divider under gradual underflow.
template <typename Real, int StorageOrder>
void trsolve_complex_quotient_flush_to_zero() {
  using Scalar = std::complex<Real>;
  forEachFlushToZeroMode([](FlushToZeroMode) {
    volatile Real opaque = (std::numeric_limits<Real>::min)();
    const Real smallest = opaque;
    const Real top = Real(1) / smallest;
    const Scalar tiny(Real(4) * smallest, Real(3) * smallest);
    const Scalar cases[][3] = {{Scalar(top, Real(0)), Scalar(top, top / Real(2)), Scalar(Real(1), Real(0.5))},
                               {Scalar(top / Real(2), top / Real(4)), Scalar(top / Real(4), Real(3) * (top / Real(4))),
                                Scalar(Real(1), Real(1))},
                               {Scalar(smallest, Real(0)), Scalar(smallest, Real(0)), Scalar(Real(1), Real(0))},
                               {tiny, tiny, Scalar(Real(1), Real(0))}};
    for (const auto& c : cases) {
      VERIFY(internal::has_safe_reciprocal(c[0]));
      trsolve_check_diagonal_quotient<Scalar, StorageOrder>(c[0], c[1], c[2]);
    }
  });
}

// b(k) / a(k, k) where rotating b(k) by conj(a) / norm1(a) rounds past max although the quotient is about 0.14 max, and
// where halving that rotation rounds a subnormal b(k) to 0 although the quotient is about epsilon: the solvers must
// stay finite in the one and keep the quotient's digits in the other.
template <typename Real, int StorageOrder>
void trsolve_complex_division_range() {
  using Scalar = std::complex<Real>;
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const Real smallest = (std::numeric_limits<Real>::min)();
  const Real big = (std::numeric_limits<Real>::max)();
  const Real eps = NumTraits<Real>::epsilon();
  const bool gradualUnderflow = subnormalDivisionIsExact<Real>() && underflowProbe<Real>() != Real(0);
  if (!gradualUnderflow)
    std::cout << "SKIP: trsolve_complex_division_range's subnormal case needs gradual underflow." << std::endl;
  struct Case {
    Scalar d, b, expected;
    Real tolerance;
  };
  // (big + i big) / (1 + 10 i) = big (11 - 9 i) / 101, and denorm_min / (min (1 + i)) = (eps / 2) (1 - i).
  const Scalar large(big / Real(101) * Real(11), -(big / Real(101) * Real(9)));
  const Scalar small(eps / Real(2), -eps / Real(2));
  const Case cases[] = {{Scalar(Real(1), Real(10)), Scalar(big, big), large, Real(4) * eps * numext::abs(large)},
                        {Scalar(smallest, smallest), Scalar((std::numeric_limits<Real>::denorm_min)(), Real(0)), small,
                         Real(4) * eps * numext::abs(small)}};
  for (int c = 0; c < (gradualUnderflow ? 2 : 1); ++c) {
    const Case& test = cases[c];
    for (Index n : {1, 9}) {
      for (Index k : {Index(0), n / 2, n - 1}) {
        Tri tri = Tri::Identity(n, n);
        tri(k, k) = test.d;
        for (bool upper : {false, true}) {
          const Matrix<Scalar, Dynamic, Dynamic> x = trsolve_single_row_rhs(tri, upper, k, test.b, 16);
          Matrix<Scalar, Dynamic, Dynamic> solution = Matrix<Scalar, Dynamic, Dynamic>::Zero(n, x.cols());
          solution.row(k).setConstant(test.expected);
          VERIFY(x.allFinite());
          VERIFY((x - solution).cwiseAbs().maxCoeff() <= test.tolerance);
        }
      }
    }
  }
}

struct trsolve_custom_complex {};

namespace Eigen {
template <>
struct NumTraits<trsolve_custom_complex> : NumTraits<std::complex<double>> {};
}  // namespace Eigen

// The vector solver's register panels take built-in real scalars with IEEE 754 limits and std::complex of them, when
// the triangle has the same scalar type.
void trsolve_register_panel_scalars() {
  STATIC_CHECK((internal::trsv_solves_in_registers<float, float>::value));
  STATIC_CHECK((internal::trsv_solves_in_registers<double, double>::value));
  STATIC_CHECK((internal::trsv_solves_in_registers<std::complex<float>, std::complex<float>>::value));
  STATIC_CHECK((internal::trsv_solves_in_registers<std::complex<double>, std::complex<double>>::value));
  STATIC_CHECK((internal::trsv_solves_in_registers<long double, long double>::value ==
                std::numeric_limits<long double>::is_iec559));
  STATIC_CHECK((!internal::trsv_solves_in_registers<std::complex<double>, double>::value));
  STATIC_CHECK((!internal::trsv_solves_in_registers<trsolve_custom_complex, trsolve_custom_complex>::value));
  STATIC_CHECK((!internal::trsv_solves_in_registers<half, half>::value));
}

template <typename Real>
void trsolve_is_finite_values() {
  using Complex = std::complex<Real>;
  const Real finite_vals[] = {Real(0), Real(1), -Real(1), (std::numeric_limits<Real>::min)(),
                              (std::numeric_limits<Real>::max)()};
  for (const Real v : finite_vals) {
    VERIFY(internal::trsv_is_finite(v));
    VERIFY(internal::trsv_is_finite(Complex(v, Real(1))));
    VERIFY(internal::trsv_is_finite(Complex(Real(1), v)));
  }
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) && !defined(_M_FP_FAST)
  if (std::numeric_limits<Real>::has_infinity) {
    const Real inf = (std::numeric_limits<Real>::infinity)();
    VERIFY(!internal::trsv_is_finite(inf));
    VERIFY(!internal::trsv_is_finite(-inf));
    VERIFY(!internal::trsv_is_finite(Complex(inf, Real(0))));
    VERIFY(!internal::trsv_is_finite(Complex(Real(0), inf)));
    VERIFY(!internal::trsv_is_finite(Complex(inf, -inf)));
  }
  if (std::numeric_limits<Real>::has_quiet_NaN) {
    const Real nan = (std::numeric_limits<Real>::quiet_NaN)();
    VERIFY(!internal::trsv_is_finite(nan));
    VERIFY(!internal::trsv_is_finite(Complex(nan, Real(1))));
    VERIFY(!internal::trsv_is_finite(Complex(Real(1), nan)));
    VERIFY(!internal::trsv_is_finite(Complex(nan, nan)));
  }
#endif
}

template <typename Real>
void trsolve_safe_reciprocal_scalars() {
  const Real smallest = (std::numeric_limits<Real>::min)();
  const Real largest = (std::numeric_limits<Real>::max)();
  VERIFY(internal::has_safe_reciprocal(Real(1)));
  VERIFY(internal::has_safe_reciprocal(-Real(1)));
  VERIFY(internal::has_safe_reciprocal(smallest));
  VERIFY(internal::has_safe_reciprocal(Real(1) / smallest));
  VERIFY(!internal::has_safe_reciprocal(Real(0)));
  VERIFY(!internal::has_safe_reciprocal(largest));
  if (std::numeric_limits<Real>::has_denorm != std::denorm_absent) {
    VERIFY(!internal::has_safe_reciprocal((std::numeric_limits<Real>::denorm_min)()));
  }
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) && !defined(_M_FP_FAST)
  if (std::numeric_limits<Real>::has_infinity) {
    VERIFY(!internal::has_safe_reciprocal((std::numeric_limits<Real>::infinity)()));
  }
  if (std::numeric_limits<Real>::has_quiet_NaN) {
    VERIFY(!internal::has_safe_reciprocal((std::numeric_limits<Real>::quiet_NaN)()));
  }
#endif
}

// The integers modulo a prime: a field without ordering, abs or numeric_limits. Triangular solves need only the field
// operations and equality, and are exact in it.
struct trsolve_mod_prime {
  static constexpr long long kPrime = 65521;
  long long v = 0;
  trsolve_mod_prime() = default;
  trsolve_mod_prime(long long x) : v((x % kPrime + kPrime) % kPrime) {}
  friend trsolve_mod_prime operator+(trsolve_mod_prime a, trsolve_mod_prime b) { return a.v + b.v; }
  friend trsolve_mod_prime operator-(trsolve_mod_prime a, trsolve_mod_prime b) { return a.v - b.v; }
  friend trsolve_mod_prime operator-(trsolve_mod_prime a) { return -a.v; }
  friend trsolve_mod_prime operator*(trsolve_mod_prime a, trsolve_mod_prime b) { return a.v * b.v; }
  // a / b = a b^(p - 2) by Fermat's little theorem.
  friend trsolve_mod_prime operator/(trsolve_mod_prime a, trsolve_mod_prime b) {
    trsolve_mod_prime inverse = 1;
    for (long long e = kPrime - 2; e > 0; e >>= 1, b = b * b) {
      if (e & 1) inverse = inverse * b;
    }
    return a * inverse;
  }
  trsolve_mod_prime& operator+=(trsolve_mod_prime b) { return *this = *this + b; }
  trsolve_mod_prime& operator-=(trsolve_mod_prime b) { return *this = *this - b; }
  trsolve_mod_prime& operator*=(trsolve_mod_prime b) { return *this = *this * b; }
  trsolve_mod_prime& operator/=(trsolve_mod_prime b) { return *this = *this / b; }
  friend bool operator==(trsolve_mod_prime a, trsolve_mod_prime b) { return a.v == b.v; }
  friend bool operator!=(trsolve_mod_prime a, trsolve_mod_prime b) { return a.v != b.v; }
};

namespace Eigen {
template <>
struct NumTraits<trsolve_mod_prime> : GenericNumTraits<trsolve_mod_prime> {};
}  // namespace Eigen

template <int StorageOrder>
void trsolve_field_scalar(Index n) {
  using F = trsolve_mod_prime;
  using Tri = Matrix<F, Dynamic, Dynamic, StorageOrder>;
  using Mat = Matrix<F, Dynamic, Dynamic>;
  const auto random_matrix = [](Index rows, Index cols, int lowest) {
    Mat a(rows, cols);
    for (Index j = 0; j < cols; ++j)
      for (Index i = 0; i < rows; ++i) a(i, j) = F(internal::random<int>(lowest, int(F::kPrime) - 1));
    return a;
  };
  Tri t = random_matrix(n, n, 0);
  t.diagonal() = random_matrix(n, 1, 1);  // invertible
  const Tri lower = t.template triangularView<Lower>(), upper = t.template triangularView<Upper>();
  for (Index cols : {1, 5}) {
    const Mat b = random_matrix(n, cols, 0);
    Mat x = b;
    t.template triangularView<Lower>().solveInPlace(x);
    VERIFY(((lower * x).array() == b.array()).all());
    x = b;
    t.template triangularView<Upper>().solveInPlace(x);
    VERIFY(((upper * x).array() == b.array()).all());
    x = b.transpose();
    t.template triangularView<Lower>().template solveInPlace<OnTheRight>(x);
    VERIFY(((x * lower).array() == b.transpose().array()).all());
    x = b.transpose();
    t.template triangularView<Upper>().template solveInPlace<OnTheRight>(x);
    VERIFY(((x * upper).array() == b.transpose().array()).all());
  }
  const Matrix<F, Dynamic, 1> b = random_matrix(n, 1, 0);
  Matrix<F, Dynamic, 1> v = b;
  t.template triangularView<Lower>().solveInPlace(v);
  VERIFY(((lower * v).array() == b.array()).all());
  v = b;
  t.template triangularView<Upper>().solveInPlace(v);
  VERIFY(((upper * v).array() == b.array()).all());
}

EIGEN_DECLARE_TEST(product_trsolve) {
  for (int i = 0; i < g_repeat; i++) {
    // matrices
    CALL_SUBTEST_1((trsolve<float, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                     internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_2((trsolve<double, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE),
                                                      internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_3((trsolve<std::complex<float>, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2),
                                                                   internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));
    CALL_SUBTEST_4((trsolve<std::complex<double>, Dynamic, Dynamic>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2), internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2))));
    // Matrices of one column or row, which take the vector solver at run time.
    CALL_SUBTEST_1((trsolve<float, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), 1)));
    CALL_SUBTEST_2((trsolve<double, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), 1)));
    CALL_SUBTEST_3(
        (trsolve<std::complex<float>, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2), 1)));
    CALL_SUBTEST_4(
        (trsolve<std::complex<double>, Dynamic, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE / 2), 1)));

    // vectors
    CALL_SUBTEST_5((trsolve<float, Dynamic, 1>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_6((trsolve<double, Dynamic, 1>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_7((trsolve<std::complex<float>, Dynamic, 1>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_8((trsolve<std::complex<double>, Dynamic, 1>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));

    // meta-unrollers
    CALL_SUBTEST_9((trsolve<float, 4, 1>()));
    CALL_SUBTEST_10((trsolve<double, 4, 1>()));
    CALL_SUBTEST_11((trsolve<std::complex<float>, 4, 1>()));
    CALL_SUBTEST_12((trsolve<float, 1, 1>()));
    CALL_SUBTEST_13((trsolve<float, 1, 2>()));
    CALL_SUBTEST_14((trsolve<float, 3, 1>()));
  }

  // Strided solve at blocking boundaries (deterministic, outside g_repeat).
  CALL_SUBTEST_15(trsolve_strided_boundary<0>());
  CALL_SUBTEST_16(trsolve_indexed_view());
  CALL_SUBTEST_17(trsolve_no_malloc_all<0>());
  // 193 raises the depth of every x86 build except SSE2 float and double, which 391 raises; both leave a
  // partial last k-block at every depth they reach. Three parts, because under QEMU's SVE emulation the five
  // calls together reach CI's 3000 s per-test timeout.
  CALL_SUBTEST_18(trsolve_panels_restoring_caches<float>(193, 1100, true));
  CALL_SUBTEST_18(trsolve_panels_restoring_caches<double>(193, 1100, true));
  CALL_SUBTEST_19(trsolve_panels_restoring_caches<std::complex<double> >(193, 1100, true));
  CALL_SUBTEST_20(trsolve_panels_restoring_caches<float>(391, 1100, false));
  CALL_SUBTEST_20(trsolve_panels_restoring_caches<double>(391, 1100, false));
  CALL_SUBTEST_21(trsolve_ignores_scratch_padding<float>());
  CALL_SUBTEST_21(trsolve_ignores_scratch_padding<double>());
  // 19 spans three panels of the vector solver; 300 exceeds the 128 rows of the matrix solver's unblocked kernel.
  CALL_SUBTEST_21((trsolve_extreme_diagonal<float, ColMajor>(19, 1.0f)));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<float, RowMajor>(19, 1.0f)));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<double, ColMajor>(19, 1.0)));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<double, RowMajor>(19, 1.0)));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<double, ColMajor>(300, 1.0)));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<std::complex<float>, ColMajor>(19, std::complex<float>(0.6f, 0.8f))));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<std::complex<float>, RowMajor>(19, std::complex<float>(0.6f, 0.8f))));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<std::complex<double>, ColMajor>(19, std::complex<double>(0.6, 0.8))));
  CALL_SUBTEST_21((trsolve_extreme_diagonal<std::complex<double>, RowMajor>(19, std::complex<double>(0.6, 0.8))));
  CALL_SUBTEST_21((trsolve_complex_near_overflow<float, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_near_overflow<float, RowMajor>()));
  CALL_SUBTEST_21((trsolve_complex_near_overflow<double, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_near_overflow<double, RowMajor>()));
#ifndef EIGEN_TEST_NO_LONGDOUBLE
  CALL_SUBTEST_21((trsolve_complex_near_overflow<long double, ColMajor>()));
#endif
  CALL_SUBTEST_21(trsolve_complex_infinite_rhs<float>());
  CALL_SUBTEST_21(trsolve_complex_infinite_rhs<double>());
  CALL_SUBTEST_21(trsolve_lazy_triangle_evaluated_once());
  CALL_SUBTEST_21(trsolve_reciprocal_check_near_max<float>());
  CALL_SUBTEST_21(trsolve_reciprocal_check_near_max<double>());
  CALL_SUBTEST_21((trsolve_subnormal_diagonal_flush_to_zero<float, ColMajor>()));
  CALL_SUBTEST_21((trsolve_subnormal_diagonal_flush_to_zero<double, ColMajor>()));
  CALL_SUBTEST_21((trsolve_subnormal_diagonal_flush_to_zero<double, RowMajor>()));
  CALL_SUBTEST_21((trsolve_complex_quotient_flush_to_zero<float, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_quotient_flush_to_zero<double, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_quotient_flush_to_zero<double, RowMajor>()));
  CALL_SUBTEST_21(trsolve_register_panel_scalars());
  CALL_SUBTEST_21(trsolve_is_finite_values<float>());
  CALL_SUBTEST_21(trsolve_is_finite_values<double>());
  CALL_SUBTEST_21(trsolve_is_finite_values<long double>());
  CALL_SUBTEST_21(trsolve_safe_reciprocal_scalars<half>());
  CALL_SUBTEST_21(trsolve_safe_reciprocal_scalars<bfloat16>());
  CALL_SUBTEST_21(trsolve_safe_reciprocal_scalars<float>());
  CALL_SUBTEST_21(trsolve_safe_reciprocal_scalars<double>());
  CALL_SUBTEST_21((trsolve_complex_division_range<float, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_division_range<double, ColMajor>()));
  CALL_SUBTEST_21((trsolve_complex_division_range<double, RowMajor>()));
  // 70 spans several panels of both the vector and the matrix solver.
  CALL_SUBTEST_22(trsolve_field_scalar<ColMajor>(70));
  CALL_SUBTEST_22(trsolve_field_scalar<RowMajor>(70));
}
