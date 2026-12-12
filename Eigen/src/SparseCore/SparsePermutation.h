// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2012 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPARSE_PERMUTATION_H
#define EIGEN_SPARSE_PERMUTATION_H

// This file implements sparse * permutation products

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename ExpressionType, typename PlainObjectType,
          bool NeedEval = !std::is_same<ExpressionType, PlainObjectType>::value>
struct XprHelper {
  XprHelper(const ExpressionType& xpr) : m_xpr(xpr) {}
  inline const PlainObjectType& xpr() const { return m_xpr; }
  // this is a new PlainObjectType initialized by xpr
  const PlainObjectType m_xpr;
};
template <typename ExpressionType, typename PlainObjectType>
struct XprHelper<ExpressionType, PlainObjectType, false> {
  XprHelper(const ExpressionType& xpr) : m_xpr(xpr) {}
  inline const PlainObjectType& xpr() const { return m_xpr; }
  // this is a reference to xpr
  const PlainObjectType& m_xpr;
};

template <typename PermDerived, bool NeedInverseEval>
struct PermHelper {
  using IndicesType = typename PermDerived::IndicesType;
  using PermutationIndex = typename IndicesType::Scalar;
  using type = PermutationMatrix<IndicesType::SizeAtCompileTime, IndicesType::MaxSizeAtCompileTime, PermutationIndex>;
  PermHelper(const PermDerived& perm) : m_perm(perm.inverse()) {}
  inline const type& perm() const { return m_perm; }
  // this is a new PermutationMatrix initialized by perm.inverse()
  const type m_perm;
};
template <typename PermDerived>
struct PermHelper<PermDerived, false> {
  using type = PermDerived;
  PermHelper(const PermDerived& perm) : m_perm(perm) {}
  inline const type& perm() const { return m_perm; }
  // this is a reference to perm
  const type& m_perm;
};

// The matrix the sparse permutation kernel builds for a destination Dest: Dest itself when it is a sparse matrix of the
// kernel's scalar type and storage order, whatever its index type, so that the result moves into it. A converting copy
// would require sorted inner vectors, and a permutation of the outer index keeps the operand's order, sorted or not.
template <typename Dest, typename ReturnType>
struct sparse_permutation_result {
  using type = ReturnType;
};
template <typename Scalar, int Options, typename DestIndex, typename ReturnType>
struct sparse_permutation_result<SparseMatrix<Scalar, Options, DestIndex>, ReturnType> {
  static constexpr bool kSameLayout = std::is_same<Scalar, typename ReturnType::Scalar>::value &&
                                      ((Options & RowMajorBit) != 0) == bool(ReturnType::IsRowMajor);
  using type = std::conditional_t<kSameLayout, SparseMatrix<Scalar, Options, DestIndex>, ReturnType>;
};

template <typename ExpressionType, int Side, bool Transposed>
struct permutation_matrix_product<ExpressionType, Side, Transposed, SparseShape> {
  using MatrixType = typename nested_eval<ExpressionType, 1>::type;
  using MatrixTypeCleaned = remove_all_t<MatrixType>;

  using Scalar = typename MatrixTypeCleaned::Scalar;
  using StorageIndex = typename MatrixTypeCleaned::StorageIndex;

  // the actual "return type" is `Dest`. this is a temporary type
  using ReturnType = SparseMatrix<Scalar, MatrixTypeCleaned::IsRowMajor ? RowMajor : ColMajor, StorageIndex>;
  using TmpHelper = XprHelper<ExpressionType, ReturnType>;

  // The storage order of the matrix that is permuted is that of ReturnType, which can differ from ExpressionType's
  // (e.g. for a product whose evaluated plain object is row-major).
  static constexpr bool NeedOuterPermutation = ReturnType::IsRowMajor ? Side == OnTheLeft : Side == OnTheRight;
  static constexpr bool NeedInversePermutation = Transposed ? Side == OnTheLeft : Side == OnTheRight;

  // A permutation keeps the entry count, which the result's offsets must hold in its index type. The stored
  // coordinates are checked one by one, so a dimension beyond that type's range is fine when they all fit; dst is
  // assigned only after the last.
  template <typename ResultIndex>
  static void check_entry_count(const ReturnType& tmp) {
    if (tmp.nonZeros() > sparse_max_stored_entries<ResultIndex>()) throw_std_bad_alloc();
  }

  template <typename Dest, typename PermutationType>
  static inline void permute_outer(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    // if ExpressionType is not ReturnType, evaluate `xpr` (allocation)
    // otherwise, just reference `xpr`
    // TODO: handle trivial expressions such as CwiseBinaryOp without temporary
    const TmpHelper tmpHelper(xpr);
    const ReturnType& tmp = tmpHelper.xpr();

    using ResultType = typename sparse_permutation_result<Dest, ReturnType>::type;
    using ResultIndex = typename ResultType::StorageIndex;
    check_entry_count<ResultIndex>(tmp);
    ResultType result(tmp.rows(), tmp.cols());

    for (Index j = 0; j < tmp.outerSize(); j++) {
      Index jp = convert_index<Index>(perm.indices().coeff(j));
      Index jsrc = NeedInversePermutation ? jp : j;
      Index jdst = NeedInversePermutation ? j : jp;
      Index begin = convert_index<Index>(tmp.outerIndexPtr()[jsrc]);
      Index end = convert_index<Index>(tmp.isCompressed() ? tmp.outerIndexPtr()[jsrc + 1]
                                                          : tmp.outerIndexPtr()[jsrc] + tmp.innerNonZeroPtr()[jsrc]);
      result.outerIndexPtr()[jdst + 1] += end - begin;
    }

    std::partial_sum(result.outerIndexPtr(), result.outerIndexPtr() + result.outerSize() + 1, result.outerIndexPtr());
    result.resizeNonZeros(result.nonZeros());

    for (Index j = 0; j < tmp.outerSize(); j++) {
      Index jp = convert_index<Index>(perm.indices().coeff(j));
      Index jsrc = NeedInversePermutation ? jp : j;
      Index jdst = NeedInversePermutation ? j : jp;
      Index begin = convert_index<Index>(tmp.outerIndexPtr()[jsrc]);
      Index end = convert_index<Index>(tmp.isCompressed() ? tmp.outerIndexPtr()[jsrc + 1]
                                                          : tmp.outerIndexPtr()[jsrc] + tmp.innerNonZeroPtr()[jsrc]);
      Index target = convert_index<Index>(result.outerIndexPtr()[jdst]);
      std::transform(tmp.innerIndexPtr() + begin, tmp.innerIndexPtr() + end, result.innerIndexPtr() + target,
                     [](StorageIndex i) { return sparse_stored_index<ResultIndex>(i); });
      smart_copy(tmp.valuePtr() + begin, tmp.valuePtr() + end, result.valuePtr() + target);
    }
    dst = std::move(result);
  }

  template <typename Dest, typename PermutationType>
  static inline void permute_inner(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    using InnerPermHelper = PermHelper<PermutationType, NeedInversePermutation>;
    using InnerPermType = typename InnerPermHelper::type;

    // if ExpressionType is not ReturnType, evaluate `xpr` (allocation)
    // otherwise, just reference `xpr`
    // TODO: handle trivial expressions such as CwiseBinaryOp without temporary
    const TmpHelper tmpHelper(xpr);
    const ReturnType& tmp = tmpHelper.xpr();

    // if inverse permutation of inner indices is requested, calculate perm.inverse() (allocation)
    // otherwise, just reference `perm`
    const InnerPermHelper permHelper(perm);
    const InnerPermType& innerPerm = permHelper.perm();

    using ResultType = typename sparse_permutation_result<Dest, ReturnType>::type;
    using ResultIndex = typename ResultType::StorageIndex;
    check_entry_count<ResultIndex>(tmp);
    ResultType result(tmp.rows(), tmp.cols());

    for (Index j = 0; j < tmp.outerSize(); j++) {
      Index begin = convert_index<Index>(tmp.outerIndexPtr()[j]);
      Index end = convert_index<Index>(tmp.isCompressed() ? tmp.outerIndexPtr()[j + 1]
                                                          : tmp.outerIndexPtr()[j] + tmp.innerNonZeroPtr()[j]);
      result.outerIndexPtr()[j + 1] += end - begin;
    }

    std::partial_sum(result.outerIndexPtr(), result.outerIndexPtr() + result.outerSize() + 1, result.outerIndexPtr());
    result.resizeNonZeros(result.nonZeros());

    for (Index j = 0; j < tmp.outerSize(); j++) {
      Index begin = convert_index<Index>(tmp.outerIndexPtr()[j]);
      Index end = convert_index<Index>(tmp.isCompressed() ? tmp.outerIndexPtr()[j + 1]
                                                          : tmp.outerIndexPtr()[j] + tmp.innerNonZeroPtr()[j]);
      Index target = convert_index<Index>(result.outerIndexPtr()[j]);
      std::transform(tmp.innerIndexPtr() + begin, tmp.innerIndexPtr() + end, result.innerIndexPtr() + target,
                     [&innerPerm](StorageIndex i) {
                       return sparse_stored_index<ResultIndex>(innerPerm.indices().coeff(convert_index<Index>(i)));
                     });
      smart_copy(tmp.valuePtr() + begin, tmp.valuePtr() + end, result.valuePtr() + target);
    }
    // the inner indices were permuted, and must be sorted
    result.sortInnerIndices();
    dst = std::move(result);
  }

  template <typename Dest, typename PermutationType, bool DoOuter = NeedOuterPermutation,
            std::enable_if_t<DoOuter, int> = 0>
  static inline void run(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    permute_outer(dst, perm, xpr);
  }

  template <typename Dest, typename PermutationType, bool DoOuter = NeedOuterPermutation,
            std::enable_if_t<!DoOuter, int> = 0>
  static inline void run(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    permute_inner(dst, perm, xpr);
  }
};

}  // namespace internal

namespace internal {

template <int ProductTag>
struct product_promote_storage_type<Sparse, PermutationStorage, ProductTag> {
  using ret = Sparse;
};
template <int ProductTag>
struct product_promote_storage_type<PermutationStorage, Sparse, ProductTag> {
  using ret = Sparse;
};

// The default product_evaluator serves these products: it materializes a plain object of the storage order that
// traits<Product> reports.

/** \internal
 * Types of the product of a sparse matrix S and a scaled permutation Q = P D, a plain sparse matrix with the
 * storage order and index type of S. With tau = Q.indices() and v = Q.scales():
 *   (S Q)(i, k) = S(i, tau(k)) v_k,   (Q S)(tau(k), j) = v_k S(k, j),
 * that is S Q = (S P) D and Q S = (P D P^T) (P S): a sparse-permutation product followed by a sparse-diagonal one.
 * The product is evaluated rather than returned as an expression: a scaled permutation has dense storage, so
 * Product<> of it and a sparse operand is a dense expression.
 */
template <typename SparseDerived, typename ScaledDerived, int Side>
struct sparse_scaled_permutation_product {
  using SparseScalar = typename SparseDerived::Scalar;
  using ScaleScalar = typename ScaledDerived::Scalar;
  using Scalar = typename std::conditional_t<Side == OnTheLeft, ScalarBinaryOpTraits<ScaleScalar, SparseScalar>,
                                             ScalarBinaryOpTraits<SparseScalar, ScaleScalar>>::ReturnType;
  // S with its rows or columns permuted, as the sparse permutation kernel returns it.
  using PermutationProduct = permutation_matrix_product<SparseDerived, Side, false, SparseShape>;
  using Permuted = typename PermutationProduct::ReturnType;
  using ReturnType = SparseMatrix<Scalar, Permuted::IsRowMajor ? RowMajor : ColMajor, typename Permuted::StorageIndex>;
};

}  // end namespace internal

/** \returns the matrix with the permutation applied to the columns
 */
template <typename SparseDerived, typename PermDerived>
inline const Product<SparseDerived, PermDerived, AliasFreeProduct> operator*(
    const SparseMatrixBase<SparseDerived>& matrix, const PermutationBase<PermDerived>& perm) {
  return Product<SparseDerived, PermDerived, AliasFreeProduct>(matrix.derived(), perm.derived());
}

/** \returns the matrix with the permutation applied to the rows
 */
template <typename SparseDerived, typename PermDerived>
inline const Product<PermDerived, SparseDerived, AliasFreeProduct> operator*(
    const PermutationBase<PermDerived>& perm, const SparseMatrixBase<SparseDerived>& matrix) {
  return Product<PermDerived, SparseDerived, AliasFreeProduct>(perm.derived(), matrix.derived());
}

/** \returns the matrix with the inverse permutation applied to the columns.
 */
template <typename SparseDerived, typename PermutationType>
inline const Product<SparseDerived, Inverse<PermutationType>, AliasFreeProduct> operator*(
    const SparseMatrixBase<SparseDerived>& matrix, const InverseImpl<PermutationType, PermutationStorage>& tperm) {
  return Product<SparseDerived, Inverse<PermutationType>, AliasFreeProduct>(matrix.derived(), tperm.derived());
}

/** \returns the matrix with the inverse permutation applied to the rows.
 */
template <typename SparseDerived, typename PermutationType>
inline const Product<Inverse<PermutationType>, SparseDerived, AliasFreeProduct> operator*(
    const InverseImpl<PermutationType, PermutationStorage>& tperm, const SparseMatrixBase<SparseDerived>& matrix) {
  return Product<Inverse<PermutationType>, SparseDerived, AliasFreeProduct>(tperm.derived(), matrix.derived());
}

/** \returns the product of the sparse matrix \a matrix and the scaled permutation \a scaled \f$ = P D \f$: the
 * columns of \a matrix are permuted by \f$ P \f$ and then scaled by \f$ D \f$.
 *
 * The result is a plain sparse matrix with the storage order of \a matrix, not a lazy expression. It keeps the
 * entries of \a matrix, explicit zeros included. As for the sparse-diagonal product, the inner indices of
 * \a matrix must be sorted; those of the result are sorted too.
 */
template <typename SparseDerived, typename ScaledDerived>
typename internal::sparse_scaled_permutation_product<SparseDerived, ScaledDerived, OnTheRight>::ReturnType operator*(
    const SparseMatrixBase<SparseDerived>& matrix, const ScaledPermutationBase<ScaledDerived>& scaled) {
  EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(matrix, scaled);
  using Types = internal::sparse_scaled_permutation_product<SparseDerived, ScaledDerived, OnTheRight>;
  typename Types::Permuted permuted;
  Types::PermutationProduct::run(permuted, scaled.derived().permutation(), matrix.derived());
  return typename Types::ReturnType(permuted * scaled.derived().scales().asDiagonal());
}

/** \returns the product of the scaled permutation \a scaled \f$ = P D \f$ and the sparse matrix \a matrix: the
 * rows of \a matrix are scaled by \f$ D \f$ and then permuted by \f$ P \f$.
 *
 * The result is a plain sparse matrix with the storage order of \a matrix, not a lazy expression. It keeps the
 * entries of \a matrix, explicit zeros included. As for the sparse-diagonal product, the inner indices of
 * \a matrix must be sorted; those of the result are sorted too.
 */
template <typename ScaledDerived, typename SparseDerived>
typename internal::sparse_scaled_permutation_product<SparseDerived, ScaledDerived, OnTheLeft>::ReturnType operator*(
    const ScaledPermutationBase<ScaledDerived>& scaled, const SparseMatrixBase<SparseDerived>& matrix) {
  EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(scaled, matrix);
  using Types = internal::sparse_scaled_permutation_product<SparseDerived, ScaledDerived, OnTheLeft>;
  typename Types::Permuted permuted;
  Types::PermutationProduct::run(permuted, scaled.derived().permutation(), matrix.derived());
  // Row tau(k) of the permuted matrix is row k of S.
  const typename ScaledDerived::ScalesType rowScales = scaled.derived().permutation() * scaled.derived().scales();
  return typename Types::ReturnType(rowScales.asDiagonal() * permuted);
}

/** \returns the sparse matrix \a matrix with \a transpositions, a transposition sequence or its transpose,
 * applied to the columns as it is to those of a dense matrix.
 * \relates Transpositions */
template <typename SparseDerived, typename TranspositionsFactor,
          std::enable_if_t<internal::transpositions_factor_traits<TranspositionsFactor>::value, int> = 0>
typename internal::permutation_matrix_product<SparseDerived, OnTheRight, false, SparseShape>::ReturnType operator*(
    const SparseMatrixBase<SparseDerived>& matrix, const TranspositionsFactor& transpositions) {
  EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(matrix, transpositions);
  using FactorTraits = internal::transpositions_factor_traits<TranspositionsFactor>;
  typename internal::permutation_matrix_product<SparseDerived, OnTheRight, false, SparseShape>::ReturnType result;
  internal::transposition_matrix_product<SparseDerived, OnTheRight, FactorTraits::Transposed, SparseShape>::run(
      result, FactorTraits::sequence(transpositions), matrix.derived());
  return result;
}

/** \returns the sparse matrix \a matrix with \a transpositions, a transposition sequence or its transpose,
 * applied to the rows as it is to those of a dense matrix.
 * \relates Transpositions */
template <typename TranspositionsFactor, typename SparseDerived,
          std::enable_if_t<internal::transpositions_factor_traits<TranspositionsFactor>::value, int> = 0>
typename internal::permutation_matrix_product<SparseDerived, OnTheLeft, false, SparseShape>::ReturnType operator*(
    const TranspositionsFactor& transpositions, const SparseMatrixBase<SparseDerived>& matrix) {
  EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(transpositions, matrix);
  using FactorTraits = internal::transpositions_factor_traits<TranspositionsFactor>;
  typename internal::permutation_matrix_product<SparseDerived, OnTheLeft, false, SparseShape>::ReturnType result;
  internal::transposition_matrix_product<SparseDerived, OnTheLeft, FactorTraits::Transposed, SparseShape>::run(
      result, FactorTraits::sequence(transpositions), matrix.derived());
  return result;
}

}  // end namespace Eigen

#endif  // EIGEN_SPARSE_PERMUTATION_H
