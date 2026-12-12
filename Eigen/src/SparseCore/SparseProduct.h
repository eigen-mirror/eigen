// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPARSEPRODUCT_H
#define EIGEN_SPARSEPRODUCT_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

/** \returns an expression of the product of two sparse matrices.
 * By default a conservative product preserving the symbolic non zeros is performed.
 * The automatic pruning of the small values can be achieved by calling the pruned() function
 * in which case a totally different product algorithm is employed:
 * \code
 * C = (A*B).pruned();             // suppress numerical zeros (exact)
 * C = (A*B).pruned(ref);
 * C = (A*B).pruned(ref,epsilon);
 * \endcode
 * where \c ref is a meaningful non zero reference value.
 * */
template <typename Derived>
template <typename OtherDerived>
inline const Product<Derived, OtherDerived, AliasFreeProduct> SparseMatrixBase<Derived>::operator*(
    const SparseMatrixBase<OtherDerived>& other) const {
  return Product<Derived, OtherDerived, AliasFreeProduct>(derived(), other.derived());
}

/** Replaces \c *this by the sparse product \c *this * \a other. */
template <typename Derived>
template <typename OtherDerived>
Derived& SparseMatrixBase<Derived>::operator*=(const SparseMatrixBase<OtherDerived>& other) {
  return derived() = derived() * other.derived();
}

namespace internal {

// sparse * sparse
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    evalTo(dst, lhs, rhs, typename evaluator_traits<Dest>::Shape());
  }

  // dense += sparse * sparse
  template <typename Dest, typename ActualLhs,
            std::enable_if_t<std::is_same<typename evaluator_traits<Dest>::Shape, DenseShape>::value, int> = 0>
  static void addTo(Dest& dst, const ActualLhs& lhs, const Rhs& rhs) {
    using LhsNested = typename nested_eval<ActualLhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhs);
    RhsNested rhsNested(rhs);
    internal::sparse_sparse_to_dense_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dest>::run(
        lhsNested, rhsNested, dst);
  }

  // dense -= sparse * sparse
  template <typename Dest,
            std::enable_if_t<std::is_same<typename evaluator_traits<Dest>::Shape, DenseShape>::value, int> = 0>
  static void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    addTo(dst, -lhs, rhs);
  }

 protected:
  // sparse = sparse * sparse
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, SparseShape) {
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhs);
    RhsNested rhsNested(rhs);
    internal::conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dest>::run(
        lhsNested, rhsNested, dst);
  }

  // dense = sparse * sparse
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, DenseShape) {
    dst.setZero();
    addTo(dst, lhs, rhs);
  }
};

// sparse * sparse-triangular
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseShape, SparseTriangularShape, ProductType>
    : public generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {};

// sparse-triangular * sparse
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseTriangularShape, SparseShape, ProductType>
    : public generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {};

// dense = sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    Index dstRows = src.rows();
    Index dstCols = src.cols();
    if ((dst.rows() != dstRows) || (dst.cols() != dstCols)) dst.resize(dstRows, dstCols);

    generic_product_impl<Lhs, Rhs>::evalTo(dst, src.lhs(), src.rhs());
  }
};

// dense += sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::add_assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::add_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    generic_product_impl<Lhs, Rhs>::addTo(dst, src.lhs(), src.rhs());
  }
};

// dense -= sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::sub_assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::sub_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    generic_product_impl<Lhs, Rhs>::subTo(dst, src.lhs(), src.rhs());
  }
};

// dst = dst + s(lhs * rhs) with dst as the kernel's addend. Fused: p + c, which equals the c + p of a temporary sum
// without FMA contraction, up to the sign of a zero. Merged: c + p, c + 0, 0 + p, as the temporary sum. In place, an
// exception gives only the basic guarantee (sparse_product_addend::addInPlace).
template <bool PruneProduct = false, typename Dst, typename Lhs, typename Rhs, typename Scale,
          typename Merge = sparse_product_fused, typename Keep = sparse_product_keep_all>
void sparse_product_add_to(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scale& scale, const Merge& merge = Merge(),
                           const Keep& keep = Keep()) {
  eigen_assert(dst.rows() == lhs.rows() && dst.cols() == rhs.cols() && "invalid sparse matrix sum");
  using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
  using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
  LhsNested lhsNested(lhs);
  RhsNested rhsNested(rhs);
  conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dst>::run(
      lhsNested, rhsNested, dst, keep, sparse_product_addend<Dst, Scale, Merge, PruneProduct>(dst, scale, merge));
}

// Whether the product selectors' final res = result writes into dst: a SparseMatrix, a SparseVector, or an inner
// panel of a SparseMatrix, which has an assignment of its own. Not a Ref, which that assignment would rebind to the
// result instead, a Map, or another block, which is read-only: dst += src keeps computing dst = dst + src for those.
template <typename Dst>
struct sparse_product_assignable_addend : std::false_type {};
template <typename Scalar, int Options, typename StorageIndex>
struct sparse_product_assignable_addend<SparseMatrix<Scalar, Options, StorageIndex>> : std::true_type {};
template <typename Scalar, int Options, typename StorageIndex>
struct sparse_product_assignable_addend<SparseVector<Scalar, Options, StorageIndex>> : std::true_type {};
template <typename Scalar, int Options, typename StorageIndex, int BlockRows, int BlockCols>
struct sparse_product_assignable_addend<Block<SparseMatrix<Scalar, Options, StorageIndex>, BlockRows, BlockCols, true>>
    : std::true_type {};

// Whether the conservative kernel takes lhs * rhs into dst as an addend.
template <typename Dst, typename Lhs, typename Rhs>
struct sparse_product_takes_addend
    : bool_constant<sparse_product_assignable_addend<Dst>::value &&
                    (std::is_same<typename evaluator_traits<Lhs>::Shape, SparseShape>::value ||
                     std::is_same<typename evaluator_traits<Lhs>::Shape, SparseTriangularShape>::value) &&
                    (std::is_same<typename evaluator_traits<Rhs>::Shape, SparseShape>::value ||
                     std::is_same<typename evaluator_traits<Rhs>::Shape, SparseTriangularShape>::value) &&
                    std::is_same<typename Dst::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>::value> {};

// Whether -y is exact for every value y of Scalar, and x * (-y) = -(x * y) up to the sign of a zero: a signed
// floating-point type or std::complex of one. Not an integer, whose most negative value has no negation where c - x * y
// may still be defined, nor a custom scalar, which need not have that property, as a fixed-point type with an
// asymmetric range does not.
template <typename Scalar, typename Real = typename NumTraits<Scalar>::Real>
struct sparse_exactly_negatable
    : bool_constant<NumTraits<Real>::IsSigned && !NumTraits<Real>::IsInteger &&
                    (is_arithmetic<Scalar>::value ||
                     (is_arithmetic<Real>::value && std::is_same<Scalar, std::complex<Real>>::value))> {};

// Whether -= may negate each rhs value of a fused product: the scalars of both factors are exactly negatable.
template <typename Lhs, typename Rhs>
struct sparse_product_moves_negation : bool_constant<sparse_exactly_negatable<typename Lhs::Scalar>::value &&
                                                     sparse_exactly_negatable<typename Rhs::Scalar>::value> {};

// dst += lhs * rhs and dst -= lhs * rhs. The fused kernel sums p + c and keeps c or p where only one holds an index,
// so += takes it only where + commutes and 0 is its identity (sparse_sum_has_identity), and otherwise adds the
// finished product as c + p, c + 0 and 0 + p. -= negates each rhs value where that is exact, and otherwise subtracts
// the finished product. Adding or subtracting the finished product needs the vectors of dst to have increasing
// indices, as dst + product and dst - product do.
template <typename Dst, typename Lhs, typename Rhs>
struct sparse_compound_assign<Dst, Product<Lhs, Rhs, AliasFreeProduct>,
                              std::enable_if_t<sparse_product_takes_addend<Dst, Lhs, Rhs>::value>> {
  using Src = Product<Lhs, Rhs, AliasFreeProduct>;
  using Scalar = typename Dst::Scalar;
  static void add(Dst& dst, const Src& src) { add(dst, src, sparse_sum_has_identity<Scalar>()); }
  static void sub(Dst& dst, const Src& src) { sub(dst, src, sparse_product_moves_negation<Lhs, Rhs>()); }

 private:
  static void add(Dst& dst, const Src& src, std::true_type) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_unscaled());
  }
  static void add(Dst& dst, const Src& src, std::false_type) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_unscaled(),
                          sparse_product_merged<sparse_product_unscaled, false>());
  }
  static void sub(Dst& dst, const Src& src, std::true_type) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_negated());
  }
  static void sub(Dst& dst, const Src& src, std::false_type) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_unscaled(),
                          sparse_product_merged<sparse_product_unscaled, true>());
  }
};

// dst += (lhs * rhs).pruned(reference, epsilon) and dst -= (lhs * rhs).pruned(reference, epsilon): the product is
// pruned before dst is merged with it, so dst keeps all its entries, and an entry is c + p, c + 0 or 0 + p (or the
// differences), as dst + pruned product gives. The vectors of dst must have increasing indices, as that sum requires.
template <typename Dst, typename Lhs, typename Rhs>
struct sparse_compound_assign<Dst, SparseView<Product<Lhs, Rhs, AliasFreeProduct>>,
                              std::enable_if_t<sparse_product_takes_addend<Dst, Lhs, Rhs>::value>> {
  using Src = SparseView<Product<Lhs, Rhs, AliasFreeProduct>>;
  static void add(Dst& dst, const Src& src) { run(dst, src, sparse_product_merged<sparse_product_unscaled, false>()); }
  static void sub(Dst& dst, const Src& src) { run(dst, src, sparse_product_merged<sparse_product_unscaled, true>()); }

 private:
  template <typename Merge>
  static void run(Dst& dst, const Src& src, const Merge& merge) {
    using RealScalar = typename NumTraits<typename Dst::Scalar>::Real;
    sparse_product_keep_above<RealScalar> keep{static_cast<RealScalar>(numext::abs(src.reference()) * src.epsilon())};
    sparse_product_add_to<true>(dst, src.nestedExpression().lhs(), src.nestedExpression().rhs(),
                                sparse_product_unscaled(), merge, keep);
  }
};

// dst += alpha * (lhs * rhs) and dst -= alpha * (lhs * rhs), and the same with alpha on the right: the finished sum p
// of the product is scaled, then merged with dst, so an entry is c + alpha * p (or c - alpha * p), as through a
// temporary product, and never overflows or underflows where that does not. The vectors of dst must have increasing
// indices, as that sum requires.
template <typename Dst, typename Lhs, typename Rhs, typename Scalar>
struct sparse_takes_scaled_product : bool_constant<sparse_product_takes_addend<Dst, Lhs, Rhs>::value &&
                                                   std::is_same<typename Dst::Scalar, Scalar>::value> {};

template <typename Dst, typename Lhs, typename Rhs, typename Scalar, bool OnRight>
void sparse_add_scaled_product(Dst& dst, const Product<Lhs, Rhs, AliasFreeProduct>& product, const Scalar& alpha,
                               bool subtract) {
  using Post = sparse_product_post_scaled<Scalar, OnRight>;
  if (subtract)
    sparse_product_add_to(dst, product.lhs(), product.rhs(), sparse_product_unscaled(),
                          sparse_product_merged<Post, true>(Post{alpha}));
  else
    sparse_product_add_to(dst, product.lhs(), product.rhs(), sparse_product_unscaled(),
                          sparse_product_merged<Post, false>(Post{alpha}));
}

template <typename Dst, typename Lhs, typename Rhs, typename Scalar, typename Plain>
struct sparse_compound_assign<
    Dst,
    CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>,
                  const Product<Lhs, Rhs, AliasFreeProduct>>,
    std::enable_if_t<sparse_takes_scaled_product<Dst, Lhs, Rhs, Scalar>::value>> {
  using Src = CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>,
                            const Product<Lhs, Rhs, AliasFreeProduct>>;
  static void add(Dst& dst, const Src& src) {
    sparse_add_scaled_product<Dst, Lhs, Rhs, Scalar, false>(dst, src.rhs(), src.lhs().functor()(), false);
  }
  static void sub(Dst& dst, const Src& src) {
    sparse_add_scaled_product<Dst, Lhs, Rhs, Scalar, false>(dst, src.rhs(), src.lhs().functor()(), true);
  }
};

template <typename Dst, typename Lhs, typename Rhs, typename Scalar, typename Plain>
struct sparse_compound_assign<
    Dst,
    CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const Product<Lhs, Rhs, AliasFreeProduct>,
                  const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>,
    std::enable_if_t<sparse_takes_scaled_product<Dst, Lhs, Rhs, Scalar>::value>> {
  using Src = CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const Product<Lhs, Rhs, AliasFreeProduct>,
                            const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>;
  static void add(Dst& dst, const Src& src) {
    sparse_add_scaled_product<Dst, Lhs, Rhs, Scalar, true>(dst, src.lhs(), src.rhs().functor()(), false);
  }
  static void sub(Dst& dst, const Src& src) {
    sparse_add_scaled_product<Dst, Lhs, Rhs, Scalar, true>(dst, src.lhs(), src.rhs().functor()(), true);
  }
};

template <typename Lhs, typename Rhs, int Options>
struct unary_evaluator<SparseView<Product<Lhs, Rhs, Options> >, IteratorBased>
    : public evaluator<typename Product<Lhs, Rhs, DefaultProduct>::PlainObject> {
  using XprType = SparseView<Product<Lhs, Rhs, Options>>;
  using PlainObject = typename XprType::PlainObject;
  using Base = evaluator<PlainObject>;

  explicit unary_evaluator(const XprType& xpr) : m_result(xpr.rows(), xpr.cols()) {
    internal::construct_at<Base>(this, m_result);
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(xpr.nestedExpression().lhs());
    RhsNested rhsNested(xpr.nestedExpression().rhs());

    using RealScalar = typename PlainObject::RealScalar;
    // The product of narrow integers is an int, which brace initialization would not narrow.
    sparse_product_keep_above<RealScalar> keep{static_cast<RealScalar>(numext::abs(xpr.reference()) * xpr.epsilon())};
    internal::conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>,
                                                          PlainObject>::run(lhsNested, rhsNested, m_result, keep);
  }

 protected:
  PlainObject m_result;
};

}  // end namespace internal

// sparse matrix = sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename Scalar, int Options_, typename StorageIndex_>
template <typename Lhs, typename Rhs>
SparseMatrix<Scalar, Options_, StorageIndex_>& SparseMatrix<Scalar, Options_, StorageIndex_>::operator=(
    const Product<Lhs, Rhs, AliasFreeProduct>& src) {
  SparseMatrix dst(src.rows(), src.cols());
  internal::generic_product_impl<Lhs, Rhs>::evalTo(dst, src.lhs(), src.rhs());
  this->swap(dst);
  return *this;
}

// sparse matrix = (sparse-product).pruned(), evaluated in the storage order and index type of the destination. The
// evaluator of the view holds a column-major result, which a row-major destination would then copy transposed.
template <typename Scalar, int Options_, typename StorageIndex_>
template <typename Lhs, typename Rhs>
SparseMatrix<Scalar, Options_, StorageIndex_>& SparseMatrix<Scalar, Options_, StorageIndex_>::operator=(
    const SparseView<Product<Lhs, Rhs, AliasFreeProduct>>& src) {
  EIGEN_STATIC_ASSERT(
      (std::is_same<Scalar, typename SparseView<Product<Lhs, Rhs, AliasFreeProduct>>::Scalar>::value),
      YOU_MIXED_DIFFERENT_NUMERIC_TYPES__YOU_NEED_TO_USE_THE_CAST_METHOD_OF_MATRIXBASE_TO_CAST_NUMERIC_TYPES_EXPLICITLY)
  using LhsNested = typename internal::nested_eval<Lhs, Dynamic>::type;
  using RhsNested = typename internal::nested_eval<Rhs, Dynamic>::type;
  LhsNested lhsNested(src.nestedExpression().lhs());
  RhsNested rhsNested(src.nestedExpression().rhs());
  // Built aside and swapped in, so that the product may read this matrix.
  SparseMatrix dst(src.rows(), src.cols());
  internal::sparse_product_keep_above<RealScalar> keep{
      static_cast<RealScalar>(numext::abs(src.reference()) * src.epsilon())};
  using Selector =
      internal::conservative_sparse_sparse_product_selector<internal::remove_all_t<LhsNested>,
                                                            internal::remove_all_t<RhsNested>, SparseMatrix>;
  Selector::run(lhsNested, rhsNested, dst, keep);
  this->swap(dst);
  return *this;
}

}  // end namespace Eigen

#endif  // EIGEN_SPARSEPRODUCT_H
