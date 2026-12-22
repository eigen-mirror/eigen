// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_CWISE_UNARY_VIEW_H
#define EIGEN_CWISE_UNARY_VIEW_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
// A stride counted in NestedScalar, in units of ViewScalar. traits<CwiseUnaryView> asserts that sizeof(ViewScalar)
// divides sizeof(NestedScalar) for every view with strides. Dividing first never forms stride * sizeof(NestedScalar).
template <typename NestedScalar, typename ViewScalar, typename T>
EIGEN_DEVICE_FUNC constexpr T scale_view_stride(T stride) {
  return stride * static_cast<T>(sizeof(NestedScalar) / sizeof(ViewScalar));
}

template <typename ViewOp, typename MatrixType, typename StrideType>
struct traits<CwiseUnaryView<ViewOp, MatrixType, StrideType> > : traits<MatrixType> {
  using ScalarRef = typename result_of<ViewOp(typename traits<MatrixType>::Scalar&)>::type1;
  static_assert(std::is_reference<ScalarRef>::value, "Views must return a reference type.");
  using Scalar = remove_cvref_t<ScalarRef>;
  using MatrixTypeNested = typename MatrixType::Nested;
  using MatrixTypeNested_ = remove_all_t<MatrixTypeNested>;
  // The strides of a direct-access view are those of the nested expression times sizeof(NestedScalar) / sizeof(Scalar).
  static_assert(
      !view_functor_has_direct_access<ViewOp>::value ||
          sizeof(typename traits<MatrixType>::Scalar) % sizeof(Scalar) == 0,
      "A view functor declared fixed-offset needs sizeof(nested scalar) to be a multiple of sizeof(view scalar).");
  enum {
    FlagsLvalueBit = is_lvalue<MatrixType>::value ? LvalueBit : 0,
    FlagsDirectAccessBit = view_functor_has_direct_access<ViewOp>::value ? DirectAccessBit : 0,
    Flags = traits<MatrixTypeNested_>::Flags & (RowMajorBit | FlagsLvalueBit | FlagsDirectAccessBit),
    MatrixTypeInnerStride = inner_stride_at_compile_time<MatrixType>::value,
    // need to cast the sizeof's from size_t to int explicitly, otherwise:
    // "error: no integral type can represent all of the enumerator values
    InnerStrideAtCompileTime =
        StrideType::InnerStrideAtCompileTime == 0
            ? (MatrixTypeInnerStride == Dynamic
                   ? int(Dynamic)
                   : int(MatrixTypeInnerStride) * int(sizeof(typename traits<MatrixType>::Scalar) / sizeof(Scalar)))
            : int(StrideType::InnerStrideAtCompileTime),

    OuterStrideAtCompileTime = StrideType::OuterStrideAtCompileTime == 0
                                   ? (outer_stride_at_compile_time<MatrixType>::value == Dynamic
                                          ? int(Dynamic)
                                          : outer_stride_at_compile_time<MatrixType>::value *
                                                int(sizeof(typename traits<MatrixType>::Scalar) / sizeof(Scalar)))
                                   : int(StrideType::OuterStrideAtCompileTime),
    // As in Block: the viewed member, e.g. the imaginary part, can lie at a nonzero offset inside a coefficient,
    // so data() does not have the alignment of the nested expression's storage.
    Alignment = 0
  };
};

// Generic API dispatcher
template <typename ViewOp, typename XprType, typename StrideType, typename StorageKind,
          bool Mutable = !std::is_const<XprType>::value>
class CwiseUnaryViewImpl : public generic_xpr_base<CwiseUnaryView<ViewOp, XprType, StrideType> >::type {
 public:
  using Base = typename generic_xpr_base<CwiseUnaryView<ViewOp, XprType, StrideType>>::type;
};

template <typename ViewOp, typename MatrixType, typename StrideType>
class CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType, Dense, false>
    : public dense_xpr_base<CwiseUnaryView<ViewOp, MatrixType, StrideType> >::type {
 public:
  using Derived = CwiseUnaryView<ViewOp, MatrixType, StrideType>;
  using Base = typename dense_xpr_base<CwiseUnaryView<ViewOp, MatrixType, StrideType>>::type;
  EIGEN_DENSE_PUBLIC_INTERFACE(Derived)
  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(CwiseUnaryViewImpl)

  // data() and the strides exist only for views with direct access (see view_functor_has_direct_access).
  // coeffRef(0) applies the functor to coefficient 0 of the nested expression, which an empty view does not have.
  template <bool Enable = (int(traits<Derived>::Flags) & DirectAccessBit) != 0, std::enable_if_t<Enable, bool> = true>
  EIGEN_DEVICE_FUNC inline const Scalar* data() const {
    return this->size() > 0 ? &(this->coeffRef(0)) : nullptr;
  }

  template <bool Enable = (int(traits<Derived>::Flags) & DirectAccessBit) != 0, std::enable_if_t<Enable, bool> = true>
  EIGEN_DEVICE_FUNC constexpr Index innerStride() const {
    EIGEN_IF_CONSTEXPR (StrideType::InnerStrideAtCompileTime != 0) return StrideType::InnerStrideAtCompileTime;
    constexpr Index nestedStride = inner_stride_at_compile_time<MatrixType>::value;
    const Index stride = (Base::Flags & DirectAccessBit) && nestedStride != Dynamic
                             ? nestedStride
                             : derived().nestedExpression().innerStride();
    return scale_view_stride<typename traits<MatrixType>::Scalar, Scalar>(stride);
  }

  template <bool Enable = (int(traits<Derived>::Flags) & DirectAccessBit) != 0, std::enable_if_t<Enable, bool> = true>
  EIGEN_DEVICE_FUNC constexpr Index outerStride() const {
    EIGEN_IF_CONSTEXPR (StrideType::OuterStrideAtCompileTime != 0) return StrideType::OuterStrideAtCompileTime;
    constexpr Index nestedStride = outer_stride_at_compile_time<MatrixType>::value;
    const Index stride = (Base::Flags & DirectAccessBit) && nestedStride != Dynamic
                             ? nestedStride
                             : derived().nestedExpression().outerStride();
    return scale_view_stride<typename traits<MatrixType>::Scalar, Scalar>(stride);
  }

 protected:
  EIGEN_DEFAULT_EMPTY_CONSTRUCTOR_AND_DESTRUCTOR(CwiseUnaryViewImpl)

  // Allow const access to coeffRef for the case of direct access being enabled.
  EIGEN_DEVICE_FUNC inline const Scalar& coeffRef(Index index) const {
    return internal::evaluator<Derived>(derived()).coeffRef(index);
  }

  EIGEN_DEVICE_FUNC inline const Scalar& coeffRef(Index row, Index col) const {
    return internal::evaluator<Derived>(derived()).coeffRef(row, col);
  }
};

template <typename ViewOp, typename MatrixType, typename StrideType>
class CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType, Dense, true>
    : public CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType, Dense, false> {
 public:
  using Base = CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType, Dense, false>;
  using Derived = CwiseUnaryView<ViewOp, MatrixType, StrideType>;
  EIGEN_DENSE_PUBLIC_INTERFACE(Derived)
  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(CwiseUnaryViewImpl)

  using Base::coeffRef;
  using Base::data;
  template <bool Enable = (int(traits<Derived>::Flags) & DirectAccessBit) != 0, std::enable_if_t<Enable, bool> = true>
  EIGEN_DEVICE_FUNC inline Scalar* data() {
    return this->size() > 0 ? &(this->coeffRef(0)) : nullptr;
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar& coeffRef(Index row, Index col) {
    return internal::evaluator<Derived>(derived()).coeffRef(row, col);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar& coeffRef(Index index) {
    return internal::evaluator<Derived>(derived()).coeffRef(index);
  }

 protected:
  EIGEN_DEFAULT_EMPTY_CONSTRUCTOR_AND_DESTRUCTOR(CwiseUnaryViewImpl)
};

}  // namespace internal

/** \class CwiseUnaryView
 * \ingroup Core_Module
 *
 * \brief Generic lvalue expression of a coefficient-wise unary operator of a matrix or a vector
 *
 * \tparam ViewOp template functor implementing the view
 * \tparam MatrixType the type of the matrix we are applying the unary operator
 *
 * This class represents a lvalue expression of a generic unary view operator of a matrix or a vector.
 * It is the return type of real() and imag(), and most of the time this is the only way it is used.
 *
 * The functor is applied to the coefficients of the nested expression and must return an lvalue reference. Only
 * a view whose functor returns a reference to a sub-object at a fixed byte offset inside its argument, such as the real
 * or imaginary part of a complex number or a data member of a struct, is a strided array of the nested expression's
 * storage. Such a functor opts in to direct access (\c DirectAccessBit, data(), innerStride(), outerStride(), and with
 * them \c Ref, \c Map-based products and blocks) by declaring
 * \code using IsFixedOffsetView = std::true_type; \endcode
 * The strides are those of the nested expression scaled by the ratio of the scalar sizes, which must be an integer
 * (checked at compile time). A lambda, or a functor you cannot edit, opts in through Eigen::fixedOffsetView().
 * Do not declare it for a functor that follows an index or a pointer (a gather): the view is then no array and
 * direct access would read and write the wrong memory. Without the declaration, the view has no data() and no
 * strides, and every operation reads and writes through the functor.
 *
 * \sa MatrixBase::unaryViewExpr(const CustomUnaryOp &) const, class CwiseUnaryOp
 */
template <typename ViewOp, typename MatrixType, typename StrideType>
class CwiseUnaryView : public internal::CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType,
                                                           typename internal::traits<MatrixType>::StorageKind> {
 public:
  using Base = typename internal::CwiseUnaryViewImpl<ViewOp, MatrixType, StrideType,
                                                     typename internal::traits<MatrixType>::StorageKind>::Base;
  EIGEN_GENERIC_PUBLIC_INTERFACE(CwiseUnaryView)
  using MatrixTypeNested = typename internal::ref_selector<MatrixType>::non_const_type;
  using NestedExpression = internal::remove_all_t<MatrixType>;

  explicit EIGEN_DEVICE_FUNC constexpr inline CwiseUnaryView(MatrixType& mat, const ViewOp& func = ViewOp())
      : m_matrix(mat), m_functor(func) {
    checkStrideExtent(internal::bool_constant<(int(internal::traits<CwiseUnaryView>::Flags) & DirectAccessBit) != 0>());
  }

  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(CwiseUnaryView)

  EIGEN_DEVICE_FUNC constexpr Index rows() const noexcept { return m_matrix.rows(); }
  EIGEN_DEVICE_FUNC constexpr Index cols() const noexcept { return m_matrix.cols(); }

  /** \returns the functor representing unary operation */
  EIGEN_DEVICE_FUNC constexpr const ViewOp& functor() const { return m_functor; }

  /** \returns the nested expression */
  EIGEN_DEVICE_FUNC constexpr const internal::remove_all_t<MatrixTypeNested>& nestedExpression() const {
    return m_matrix;
  }

  /** \returns the nested expression */
  EIGEN_DEVICE_FUNC constexpr std::remove_reference_t<MatrixTypeNested>& nestedExpression() { return m_matrix; }

 protected:
  EIGEN_DEVICE_FUNC constexpr void checkStrideExtent(std::false_type) const {}

  // The strides are those of the nested expression scaled by the ratio of scalar sizes, e.g. 2 for real(), and
  // kernels form offsets i * stride in Index.
  EIGEN_DEVICE_FUNC constexpr void checkStrideExtent(std::true_type) const {
    EIGEN_IF_CONSTEXPR (internal::index_narrower_than_ptrdiff) {
      using NestedScalar = typename internal::traits<MatrixType>::Scalar;
      const bool rowMajor = (int(internal::traits<CwiseUnaryView>::Flags) & RowMajorBit) != 0;
      const std::ptrdiff_t inner =
          StrideType::InnerStrideAtCompileTime != 0
              ? std::ptrdiff_t(StrideType::InnerStrideAtCompileTime)
              : internal::scale_view_stride<NestedScalar, Scalar>(std::ptrdiff_t(m_matrix.innerStride()));
      const std::ptrdiff_t outer =
          StrideType::OuterStrideAtCompileTime != 0
              ? std::ptrdiff_t(StrideType::OuterStrideAtCompileTime)
              : internal::scale_view_stride<NestedScalar, Scalar>(std::ptrdiff_t(m_matrix.outerStride()));
      internal::check_strided_extent(rowMajor ? cols() : rows(), rowMajor ? rows() : cols(), inner, outer);
    }
  }

  MatrixTypeNested m_matrix;
  ViewOp m_functor;
};

}  // namespace Eigen

#endif  // EIGEN_CWISE_UNARY_VIEW_H
