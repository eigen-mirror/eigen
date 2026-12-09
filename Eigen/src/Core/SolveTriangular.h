// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SOLVETRIANGULAR_H
#define EIGEN_SOLVETRIANGULAR_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

// Forward declarations:
// The following two routines are implemented in the products/TriangularSolver*.h files
// SafeDiagonal promises that every diagonal coefficient has a safe reciprocal (see has_safe_reciprocal); the vector
// kernels then multiply by the reciprocals without checking them.
template <typename LhsScalar, typename RhsScalar, typename Index, int Side, int Mode, bool Conjugate, int StorageOrder,
          bool SafeDiagonal = false>
struct triangular_solve_vector;

template <typename Scalar, typename Index, int Side, int Mode, bool Conjugate, int TriStorageOrder,
          int OtherStorageOrder, int OtherInnerStride>
struct triangular_solve_matrix;

// small helper struct extracting some traits on the underlying solver operation
template <typename Lhs, typename Rhs, int Side>
class trsolve_traits {
 private:
  enum { RhsIsVectorAtCompileTime = (Side == OnTheLeft ? Rhs::ColsAtCompileTime : Rhs::RowsAtCompileTime) == 1 };

 public:
  enum {
    Unrolling = (RhsIsVectorAtCompileTime && Rhs::SizeAtCompileTime != Dynamic && Rhs::SizeAtCompileTime <= 8)
                    ? CompleteUnrolling
                    : NoUnrolling,
    RhsVectors = RhsIsVectorAtCompileTime ? 1 : Dynamic
  };
};

template <typename Lhs, typename Rhs,
          int Side,  // can be OnTheLeft/OnTheRight
          int Mode,  // can be Upper/Lower | UnitDiag
          int Unrolling = trsolve_traits<Lhs, Rhs, Side>::Unrolling,
          int RhsVectors = trsolve_traits<Lhs, Rhs, Side>::RhsVectors, bool SafeDiagonal = false>
struct triangular_solver_selector;

template <typename Lhs, typename Rhs, int Side, int Mode, bool SafeDiagonal>
struct triangular_solver_selector<Lhs, Rhs, Side, Mode, NoUnrolling, 1, SafeDiagonal> {
  using LhsScalar = typename Lhs::Scalar;
  using RhsScalar = typename Rhs::Scalar;
  using LhsProductTraits = blas_traits<Lhs>;
  using ActualLhsType = typename LhsProductTraits::DirectLinearAccessType;
  using ActualLhsTypeCleaned = remove_all_t<ActualLhsType>;
  using MappedRhs = Map<Matrix<RhsScalar, Dynamic, 1>, Aligned>;
  static EIGEN_DEVICE_FUNC void run(const Lhs& lhs, Rhs& rhs) {
    add_const_on_value_type_t<ActualLhsType> actualLhs = LhsProductTraits::extract(lhs);

    // FIXME find a way to allow an inner stride if packet_traits<Scalar>::size==1

    bool useRhsDirectly = Rhs::InnerStrideAtCompileTime == 1 || rhs.innerStride() == 1;

    ei_declare_aligned_stack_constructed_variable(RhsScalar, actualRhs, rhs.size(), (useRhsDirectly ? rhs.data() : 0));

    if (!useRhsDirectly) MappedRhs(actualRhs, rhs.size()) = rhs;

    triangular_solve_vector<LhsScalar, RhsScalar, Index, Side, Mode, LhsProductTraits::NeedToConjugate,
                            (int(ActualLhsTypeCleaned::Flags) & RowMajorBit) ? RowMajor : ColMajor,
                            SafeDiagonal>::run(actualLhs.cols(), actualLhs.data(), actualLhs.outerStride(), actualRhs);

    if (!useRhsDirectly) rhs = MappedRhs(actualRhs, rhs.size());
  }
};

// the rhs is a matrix
template <typename Lhs, typename Rhs, int Side, int Mode, bool SafeDiagonal>
struct triangular_solver_selector<Lhs, Rhs, Side, Mode, NoUnrolling, Dynamic, SafeDiagonal> {
  using Scalar = typename Rhs::Scalar;
  using LhsProductTraits = blas_traits<Lhs>;
  using ActualLhsType = typename LhsProductTraits::DirectLinearAccessType;

  // Only a Dynamic other dimension can be 1 at run time; a fixed 1 selects the vector solver. Instantiating the block
  // for a dimension fixed at 0 would not compile: a Block keeps that dimension 0 whatever its block size.
  static constexpr bool OtherSizeIsDynamic =
      int(Side == OnTheLeft ? Rhs::ColsAtCompileTime : Rhs::RowsAtCompileTime) == Dynamic;

  static EIGEN_DEVICE_FUNC void run_one_column(const Lhs&, Rhs&, false_type) {}

  static EIGEN_DEVICE_FUNC void run_one_column(const Lhs& lhs, Rhs& rhs, true_type) {
    using RhsVector = Block<Rhs, Side == OnTheLeft ? int(Rhs::RowsAtCompileTime) : 1,
                            Side == OnTheLeft ? 1 : int(Rhs::ColsAtCompileTime)>;
    RhsVector rhsVector(rhs, 0);
    triangular_solver_selector<Lhs, RhsVector, Side, Mode, NoUnrolling, 1, SafeDiagonal>::run(lhs, rhsVector);
  }

  static EIGEN_DEVICE_FUNC void run(const Lhs& lhs, Rhs& rhs) {
    const Index size = lhs.rows();
    const Index othersize = Side == OnTheLeft ? rhs.cols() : rhs.rows();

    // Ahead of extracting lhs, which evaluates a lazy triangle that the vector solver would evaluate again.
    if (OtherSizeIsDynamic && othersize == 1) {
      run_one_column(lhs, rhs, bool_constant<OtherSizeIsDynamic>());
      return;
    }

    add_const_on_value_type_t<ActualLhsType> actualLhs = LhsProductTraits::extract(lhs);

    using BlockingType = internal::gemm_blocking_space<(Rhs::Flags & RowMajorBit) ? RowMajor : ColMajor, Scalar, Scalar,
                                                       Rhs::MaxRowsAtCompileTime, Rhs::MaxColsAtCompileTime,
                                                       Lhs::MaxRowsAtCompileTime, 4>;

    // Nothing to solve.
    if (actualLhs.size() == 0 || rhs.size() == 0) {
      return;
    }

    BlockingType blocking(rhs.rows(), rhs.cols(), size, 1, false);

    triangular_solve_matrix<Scalar, Index, Side, Mode, LhsProductTraits::NeedToConjugate,
                            (int(Lhs::Flags) & RowMajorBit) ? RowMajor : ColMajor,
                            (Rhs::Flags & RowMajorBit) ? RowMajor : ColMajor,
                            Rhs::InnerStrideAtCompileTime>::run(size, othersize, &actualLhs.coeffRef(0, 0),
                                                                actualLhs.outerStride(), &rhs.coeffRef(0, 0),
                                                                rhs.innerStride(), rhs.outerStride(), blocking);
  }
};

/***************************************************************************
 * meta-unrolling implementation
 ***************************************************************************/

template <typename Lhs, typename Rhs, int Mode, int LoopIndex, int Size, bool Stop = LoopIndex == Size>
struct triangular_solver_unroller;

template <typename Lhs, typename Rhs, int Mode, int LoopIndex, int Size>
struct triangular_solver_unroller<Lhs, Rhs, Mode, LoopIndex, Size, false> {
  enum {
    IsLower = ((Mode & Lower) == Lower),
    DiagIndex = IsLower ? LoopIndex : Size - LoopIndex - 1,
    StartIndex = IsLower ? 0 : DiagIndex + 1
  };
  static EIGEN_DEVICE_FUNC void run(const Lhs& lhs, Rhs& rhs) {
    if (LoopIndex > 0)
      rhs.coeffRef(DiagIndex) -= lhs.row(DiagIndex)
                                     .template segment<LoopIndex>(StartIndex)
                                     .transpose()
                                     .cwiseProduct(rhs.template segment<LoopIndex>(StartIndex))
                                     .sum();

    EIGEN_IF_CONSTEXPR (!(Mode & UnitDiag)) rhs.coeffRef(DiagIndex) /= lhs.coeff(DiagIndex, DiagIndex);

    triangular_solver_unroller<Lhs, Rhs, Mode, LoopIndex + 1, Size>::run(lhs, rhs);
  }
};

template <typename Lhs, typename Rhs, int Mode, int LoopIndex, int Size>
struct triangular_solver_unroller<Lhs, Rhs, Mode, LoopIndex, Size, true> {
  static EIGEN_DEVICE_FUNC void run(const Lhs&, Rhs&) {}
};

template <typename Lhs, typename Rhs, int Mode, bool SafeDiagonal>
struct triangular_solver_selector<Lhs, Rhs, OnTheLeft, Mode, CompleteUnrolling, 1, SafeDiagonal> {
  static EIGEN_DEVICE_FUNC void run(const Lhs& lhs, Rhs& rhs) {
    triangular_solver_unroller<Lhs, Rhs, Mode, 0, Rhs::SizeAtCompileTime>::run(lhs, rhs);
  }
};

template <typename Lhs, typename Rhs, int Mode, bool SafeDiagonal>
struct triangular_solver_selector<Lhs, Rhs, OnTheRight, Mode, CompleteUnrolling, 1, SafeDiagonal> {
  static EIGEN_DEVICE_FUNC void run(const Lhs& lhs, Rhs& rhs) {
    Transpose<const Lhs> trLhs(lhs);
    Transpose<Rhs> trRhs(rhs);

    triangular_solver_unroller<Transpose<const Lhs>, Transpose<Rhs>,
                               ((Mode & Upper) == Upper ? Lower : Upper) | (Mode & UnitDiag), 0,
                               Rhs::SizeAtCompileTime>::run(trLhs, trRhs);
  }
};

// What a triangular solve reads its matrix from: the view itself when it must be evaluated, which reads only the
// triangle, or else its nested expression.
template <bool EvalLhs>
struct triangular_solve_lhs_source {
  template <typename TriangularType>
  EIGEN_DEVICE_FUNC static const TriangularType& run(const TriangularType& tri) {
    return tri;
  }
};

template <>
struct triangular_solve_lhs_source<false> {
  template <typename TriangularType>
  EIGEN_DEVICE_FUNC static const typename TriangularType::NestedExpression& run(const TriangularType& tri) {
    return tri.nestedExpression();
  }
};

}  // end namespace internal

/***************************************************************************
 * TriangularView methods
 ***************************************************************************/

#ifndef EIGEN_PARSED_BY_DOXYGEN
namespace internal {

// TriangularView::solveInPlace. SafeDiagonal = true skips the reciprocal checks of the vector kernels; see
// triangular_solve_vector.
template <int Side, bool SafeDiagonal, typename MatrixType, unsigned int Mode, typename OtherDerived>
EIGEN_DEVICE_FUNC void triangular_solve_in_place(const TriangularView<MatrixType, Mode>& tri,
                                                 const MatrixBase<OtherDerived>& _other) {
  OtherDerived& other = _other.const_cast_derived();
  EIGEN_INTERNAL_ASSERT_SQUARE(tri);
  // TODO(C++17): use if constexpr (Side == OnTheLeft) with PRODUCT_SHAPE/SAME_COLS checks directly.
  EIGEN_INTERNAL_CHECK_SHAPE((Side == OnTheLeft ? tri.cols() == other.rows() : tri.cols() == other.cols()),
                             YOU_MIXED_MATRICES_OF_DIFFERENT_SIZES,
                             std::conditional_t<Side == OnTheLeft, product_dimensions<MatrixType, OtherDerived>,
                                                matching_cols<MatrixType, OtherDerived>>);
  eigen_assert((!(int(Mode) & int(ZeroDiag))) && bool(int(Mode) & (int(Upper) | int(Lower))));
  // If solving for a 0x0 matrix, nothing to do, simply return.
  if (tri.cols() == 0) return;

  enum {
    OtherFlags = traits<OtherDerived>::Flags,
    IsRowMajorVector =
        (OtherFlags & RowMajorBit) && OtherDerived::IsVectorAtCompileTime && OtherDerived::SizeAtCompileTime != 1,
    copy = IsRowMajorVector || ((OtherFlags & DirectAccessBit) == 0)
  };
  using OtherPlainObject =
      std::conditional_t<IsRowMajorVector, typename plain_matrix_type_column_major<OtherDerived>::type,
                         typename plain_matrix_type<OtherDerived>::type>;
  using OtherCopy = std::conditional_t<copy, OtherPlainObject, OtherDerived&>;
  OtherCopy otherCopy(other);
  using OtherCopyCleaned = std::remove_reference_t<OtherCopy>;

  // The kernels read the matrix blas_traits extracts, without its scalar factor. A unit diagonal does not
  // scale with that factor, so a scaled matrix is evaluated rather than its factor applied to the solution.
  // Only the triangle is evaluated: the other coefficients, and an implicit unit diagonal, need not be readable.
  // The unrolled solver reads the scaled coefficients itself and needs no evaluated copy.
  constexpr bool EvalLhs = blas_traits<MatrixType>::HasScalarFactor &&
                           int(trsolve_traits<MatrixType, OtherCopyCleaned, Side>::Unrolling) != int(CompleteUnrolling);
  using Lhs = std::conditional_t<EvalLhs, typename MatrixType::PlainObject, MatrixType>;
  std::conditional_t<EvalLhs, const Lhs, const MatrixType&> lhs(triangular_solve_lhs_source<EvalLhs>::run(tri));

  using Traits = trsolve_traits<Lhs, OtherCopyCleaned, Side>;
  triangular_solver_selector<Lhs, OtherCopyCleaned, Side, Mode, Traits::Unrolling, Traits::RhsVectors,
                             SafeDiagonal>::run(lhs, otherCopy);

  if (copy) other = otherCopy;
}

}  // namespace internal

template <typename MatrixType, unsigned int Mode>
template <int Side, typename OtherDerived>
EIGEN_DEVICE_FUNC void TriangularViewImpl<MatrixType, Mode, Dense>::solveInPlace(
    const MatrixBase<OtherDerived>& other) const {
  internal::triangular_solve_in_place<Side, false>(derived(), other);
}

template <typename Derived, unsigned int Mode>
template <int Side, typename Other>
const internal::triangular_solve_retval<Side, TriangularView<Derived, Mode>, Other>
TriangularViewImpl<Derived, Mode, Dense>::solve(const MatrixBase<Other>& other) const {
  return internal::triangular_solve_retval<Side, TriangularViewType, Other>(derived(), other.derived());
}
#endif

namespace internal {

template <int Side, typename TriangularType, typename Rhs>
struct traits<triangular_solve_retval<Side, TriangularType, Rhs> > {
  using ReturnType = typename internal::plain_matrix_type_column_major<Rhs>::type;
};

template <int Side, typename TriangularType, typename Rhs>
struct triangular_solve_retval : public ReturnByValue<triangular_solve_retval<Side, TriangularType, Rhs> > {
  using Base = ReturnByValue<triangular_solve_retval>;

  triangular_solve_retval(const TriangularType& tri, const Rhs& rhs) : m_triangularMatrix(tri), m_rhs(rhs) {}

  constexpr Index rows() const noexcept { return m_rhs.rows(); }
  constexpr Index cols() const noexcept { return m_rhs.cols(); }

  template <typename Dest>
  inline void evalTo(Dest& dst) const {
    if (!is_same_dense(dst, m_rhs)) dst = m_rhs;
    m_triangularMatrix.template solveInPlace<Side>(dst);
  }

 protected:
  const TriangularType& m_triangularMatrix;
  typename Rhs::Nested m_rhs;
};

}  // namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SOLVETRIANGULAR_H
