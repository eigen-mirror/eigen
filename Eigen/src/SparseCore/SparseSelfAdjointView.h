// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009-2014 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPARSE_SELFADJOINTVIEW_H
#define EIGEN_SPARSE_SELFADJOINTVIEW_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

/** \ingroup SparseCore_Module
 * \class SparseSelfAdjointView
 *
 * \brief Pseudo expression to manipulate a triangular sparse matrix as a selfadjoint matrix.
 *
 * \tparam MatrixType the sparse matrix storing the coefficients
 * \tparam Mode the stored triangle, \c #Lower, \c #Upper or both
 *
 * The view ignores the imaginary part of each stored diagonal entry.
 *
 * \sa SparseMatrixBase::selfadjointView()
 */
namespace internal {

template <typename MatrixType, unsigned int Mode>
struct traits<SparseSelfAdjointView<MatrixType, Mode> > : traits<MatrixType> {
  // The view owns no coefficients and is usually a temporary, so an expression must nest it by value.
  static constexpr unsigned int Flags = traits<MatrixType>::Flags & ~NestByRefBit;
};

template <int SrcMode, int DstMode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void permute_symm_to_symm(const MatrixType& mat, SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& _dest,
                          const typename MatrixType::StorageIndex* perm = 0);

// NonHermitian selects the complex symmetric copy, which retains the full diagonal.
template <bool NonHermitian, typename Scalar>
EIGEN_STRONG_INLINE Scalar symmetric_diagonal_value(const Scalar& value) {
  EIGEN_IF_CONSTEXPR (!NonHermitian && NumTraits<Scalar>::IsComplex) return Scalar(numext::real(value));
  return value;
}

template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void permute_symm_to_fullsymm(const MatrixType& mat,
                              SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& _dest,
                              const typename MatrixType::StorageIndex* perm = 0);

template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void symm_to_fullsymm(const MatrixType& mat, SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& dest);

}  // namespace internal

template <typename MatrixType, unsigned int Mode_>
class SparseSelfAdjointView : public EigenBase<SparseSelfAdjointView<MatrixType, Mode_> > {
 public:
  enum {
    Mode = Mode_,
    TransposeMode = ((int(Mode) & int(Upper)) ? Lower : 0) | ((int(Mode) & int(Lower)) ? Upper : 0),
    RowsAtCompileTime = internal::traits<SparseSelfAdjointView>::RowsAtCompileTime,
    ColsAtCompileTime = internal::traits<SparseSelfAdjointView>::ColsAtCompileTime
  };

  using Base = EigenBase<SparseSelfAdjointView>;
  using Scalar = typename MatrixType::Scalar;
  using StorageIndex = typename MatrixType::StorageIndex;
  using VectorI = Matrix<StorageIndex, Dynamic, 1>;
  using MatrixTypeNested = typename internal::ref_selector<MatrixType>::non_const_type;
  using MatrixTypeNested_ = internal::remove_all_t<MatrixTypeNested>;
  using PlainObject =
      SparseMatrix<Scalar, (MatrixTypeNested_::Flags & RowMajorBit) ? RowMajor : ColMajor, StorageIndex>;

  explicit inline SparseSelfAdjointView(MatrixType& matrix) : m_matrix(matrix) {
    EIGEN_INTERNAL_ASSERT_SQUARE_MSG(matrix, "SelfAdjointView is only for squared matrices");
  }

  inline Index rows() const { return m_matrix.rows(); }
  inline Index cols() const { return m_matrix.cols(); }

  /** \internal \returns a reference to the nested matrix */
  const MatrixTypeNested_& matrix() const { return m_matrix; }
  std::remove_reference_t<MatrixTypeNested>& matrix() { return m_matrix; }

  /** \returns an expression of the matrix product between a sparse self-adjoint matrix \c *this and a sparse matrix \a
   * rhs.
   *
   * Note that there is no algorithmic advantage of performing such a product compared to a general sparse-sparse matrix
   * product. Indeed, the SparseSelfadjointView operand is first copied into a temporary SparseMatrix before computing
   * the product.
   */
  template <typename OtherDerived>
  Product<SparseSelfAdjointView, OtherDerived> operator*(const SparseMatrixBase<OtherDerived>& rhs) const {
    return Product<SparseSelfAdjointView, OtherDerived>(*this, rhs.derived());
  }

  /** \returns an expression of the matrix product between a sparse matrix \a lhs and a sparse self-adjoint matrix \a
   * rhs.
   *
   * Note that there is no algorithmic advantage of performing such a product compared to a general sparse-sparse matrix
   * product. Indeed, the SparseSelfadjointView operand is first copied into a temporary SparseMatrix before computing
   * the product.
   */
  template <typename OtherDerived>
  friend Product<OtherDerived, SparseSelfAdjointView> operator*(const SparseMatrixBase<OtherDerived>& lhs,
                                                                const SparseSelfAdjointView& rhs) {
    return Product<OtherDerived, SparseSelfAdjointView>(lhs.derived(), rhs);
  }

  /** Efficient sparse self-adjoint matrix times dense vector/matrix product */
  template <typename OtherDerived>
  Product<SparseSelfAdjointView, OtherDerived> operator*(const MatrixBase<OtherDerived>& rhs) const {
    return Product<SparseSelfAdjointView, OtherDerived>(*this, rhs.derived());
  }

  template <typename OtherDerived>
  Product<SparseSelfAdjointView, OtherDerived> operator*(const DiagonalBase<OtherDerived>& rhs) const {
    return Product<SparseSelfAdjointView, OtherDerived>(*this, rhs.derived());
  }

  /** Efficient dense vector/matrix times sparse self-adjoint matrix product */
  template <typename OtherDerived>
  friend Product<OtherDerived, SparseSelfAdjointView> operator*(const MatrixBase<OtherDerived>& lhs,
                                                                const SparseSelfAdjointView& rhs) {
    return Product<OtherDerived, SparseSelfAdjointView>(lhs.derived(), rhs);
  }

  template <typename OtherDerived>
  friend Product<OtherDerived, SparseSelfAdjointView> operator*(const DiagonalBase<OtherDerived>& lhs,
                                                                const SparseSelfAdjointView& rhs) {
    return Product<OtherDerived, SparseSelfAdjointView>(lhs.derived(), rhs);
  }

  /** \returns the dense product of \c *this and the dense triangular or self-adjoint view \a rhs, which is
   * evaluated into a dense matrix first. */
  template <typename OtherDerived>
  Product<SparseSelfAdjointView, OtherDerived> operator*(const TriangularBase<OtherDerived>& rhs) const {
    return Product<SparseSelfAdjointView, OtherDerived>(*this, rhs.derived());
  }

  /** \returns the dense product of the dense triangular or self-adjoint view \a lhs, which is evaluated into a
   * dense matrix first, and the sparse self-adjoint matrix \a rhs. */
  template <typename OtherDerived>
  friend Product<OtherDerived, SparseSelfAdjointView> operator*(const TriangularBase<OtherDerived>& lhs,
                                                                const SparseSelfAdjointView& rhs) {
    return Product<OtherDerived, SparseSelfAdjointView>(lhs.derived(), rhs);
  }

  // Scalar multiplication intentionally materializes the full matrix, unlike dense SelfAdjointView's lazy wrapper,
  // matching the existing SparseSelfAdjointView products.
  PlainObject operator*(const Scalar& s) const { return s * *this; }

  friend PlainObject operator*(const Scalar& s, const SparseSelfAdjointView& mat) {
    PlainObject res(mat);
    res *= s;
    return res;
  }

  /** Perform a symmetric rank K update of the selfadjoint matrix \c *this:
   * \f$ this = this + \alpha ( u u^* ) \f$ where \a u is a vector or matrix.
   * As a special case, if \a alpha is zero then the previous contents of \c *this are discarded and overwritten,
   * yielding \f$ this = u u^* \f$ instead of leaving \c *this unchanged.
   *
   * \returns a reference to \c *this
   *
   * To perform \f$ this = this + \alpha ( u^* u ) \f$ you can simply
   * call this function with u.adjoint().
   */
  template <typename DerivedU>
  SparseSelfAdjointView& rankUpdate(const SparseMatrixBase<DerivedU>& u, const Scalar& alpha = Scalar(1));

  /** \returns an expression of P H P^-1 */
  // TODO: implement twists in a more evaluator friendly fashion
  auto twistedBy(const PermutationMatrix<Dynamic, Dynamic, StorageIndex>& perm) const {
    // Distinguish a full Hermitian view from a plain sparse matrix twisted by the same permutation.
    constexpr int mode = Mode_ == (Upper | Lower) ? Mode_ | SelfAdjoint : Mode_;
    return SparseSymmetricPermutationProduct<MatrixTypeNested_, mode>(m_matrix, perm);
  }

  template <typename SrcMatrixType, int SrcMode>
  SparseSelfAdjointView& operator=(const SparseSymmetricPermutationProduct<SrcMatrixType, SrcMode>& permutedMatrix) {
    internal::call_assignment_no_alias_no_transpose(*this, permutedMatrix);
    return *this;
  }

  SparseSelfAdjointView& operator=(const SparseSelfAdjointView& src) {
    PermutationMatrix<Dynamic, Dynamic, StorageIndex> pnull;
    return *this = src.twistedBy(pnull);
  }

  // Since we override the copy-assignment operator, we need to explicitly redeclare the copy-constructor
  EIGEN_DEFAULT_COPY_CONSTRUCTOR(SparseSelfAdjointView)

  template <typename SrcMatrixType, unsigned int SrcMode>
  SparseSelfAdjointView& operator=(const SparseSelfAdjointView<SrcMatrixType, SrcMode>& src) {
    PermutationMatrix<Dynamic, Dynamic, typename SrcMatrixType::StorageIndex> pnull;
    return *this = src.twistedBy(pnull);
  }

  void resize(Index rows, Index cols) {
    EIGEN_ONLY_USED_FOR_DEBUG(rows);
    EIGEN_ONLY_USED_FOR_DEBUG(cols);
    eigen_assert(rows == this->rows() && cols == this->cols() &&
                 "SparseSelfadjointView::resize() does not actually allow to resize.");
  }

 protected:
  MatrixTypeNested m_matrix;

 private:
  template <typename Dest>
  void evalTo(Dest&) const;
};

/***************************************************************************
 * Implementation of SparseMatrixBase methods
 ***************************************************************************/

template <typename Derived>
template <unsigned int UpLo>
typename SparseMatrixBase<Derived>::template ConstSelfAdjointViewReturnType<UpLo>::Type
SparseMatrixBase<Derived>::selfadjointView() const {
  return SparseSelfAdjointView<const Derived, UpLo>(derived());
}

template <typename Derived>
template <unsigned int UpLo>
typename SparseMatrixBase<Derived>::template SelfAdjointViewReturnType<UpLo>::Type
SparseMatrixBase<Derived>::selfadjointView() {
  return SparseSelfAdjointView<Derived, UpLo>(derived());
}

/***************************************************************************
 * Implementation of SparseSelfAdjointView methods
 ***************************************************************************/

template <typename MatrixType, unsigned int Mode>
template <typename DerivedU>
SparseSelfAdjointView<MatrixType, Mode>& SparseSelfAdjointView<MatrixType, Mode>::rankUpdate(
    const SparseMatrixBase<DerivedU>& u, const Scalar& alpha) {
  SparseMatrix<Scalar, (MatrixType::Flags & RowMajorBit) ? RowMajor : ColMajor> tmp = u * u.adjoint();
  if (alpha == Scalar(0))
    m_matrix = tmp.template triangularView<Mode>();
  else
    m_matrix += alpha * tmp.template triangularView<Mode>();

  return *this;
}

namespace internal {

// TODO: currently a selfadjoint expression has the form SelfAdjointView<.,.>
//      in the future selfadjoint-ness should be defined by the expression traits
//      such that Transpose<SelfAdjointView<.,.> > is valid. (currently TriangularBase::transpose() is overloaded to
//      make it work)
template <typename MatrixType, unsigned int Mode>
struct evaluator_traits<SparseSelfAdjointView<MatrixType, Mode> > {
  using Kind = typename storage_kind_to_evaluator_kind<typename MatrixType::StorageKind>::Kind;
  using Shape = SparseSelfAdjointShape;
};

struct SparseSelfAdjoint2Sparse {};

template <>
struct AssignmentKind<SparseShape, SparseSelfAdjointShape> {
  using Kind = SparseSelfAdjoint2Sparse;
};
template <>
struct AssignmentKind<SparseSelfAdjointShape, SparseShape> {
  using Kind = Sparse2Sparse;
};

template <typename DstXprType, typename SrcXprType, typename Functor>
struct Assignment<DstXprType, SrcXprType, Functor, SparseSelfAdjoint2Sparse> {
  using StorageIndex = typename DstXprType::StorageIndex;
  using AssignOpType = internal::assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>;

  template <typename DestScalar, int StorageOrder>
  static void run(SparseMatrix<DestScalar, StorageOrder, StorageIndex>& dst, const SrcXprType& src,
                  const AssignOpType& /*func*/) {
    // src may refer to dst, as in A = (A + B).selfadjointView<Lower>(), and symm_to_fullsymm() clears dst
    // before it reads src: eval through a temporary. It has the scalar type of src, as the kernel requires.
    SparseMatrix<typename SrcXprType::Scalar, StorageOrder, StorageIndex> tmp;
    internal::symm_to_fullsymm<SrcXprType::Mode, false>(src.matrix(), tmp);
    dst = tmp.markAsRValue();
  }

  // FIXME: the handling of += and -= in sparse matrices should be cleanup so that next two overloads could be reduced
  // to:
  template <typename DestScalar, int StorageOrder, typename AssignFunc>
  static void run(SparseMatrix<DestScalar, StorageOrder, StorageIndex>& dst, const SrcXprType& src,
                  const AssignFunc& func) {
    SparseMatrix<DestScalar, StorageOrder, StorageIndex> tmp(src.rows(), src.cols());
    run(tmp, src, AssignOpType());
    call_assignment_no_alias_no_transpose(dst, tmp, func);
  }

  template <typename DestScalar, int StorageOrder>
  static void run(SparseMatrix<DestScalar, StorageOrder, StorageIndex>& dst, const SrcXprType& src,
                  const internal::add_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>& /* func */) {
    SparseMatrix<DestScalar, StorageOrder, StorageIndex> tmp(src.rows(), src.cols());
    run(tmp, src, AssignOpType());
    dst += tmp;
  }

  template <typename DestScalar, int StorageOrder>
  static void run(SparseMatrix<DestScalar, StorageOrder, StorageIndex>& dst, const SrcXprType& src,
                  const internal::sub_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>& /* func */) {
    SparseMatrix<DestScalar, StorageOrder, StorageIndex> tmp(src.rows(), src.cols());
    run(tmp, src, AssignOpType());
    dst -= tmp;
  }
};

}  // end namespace internal

/***************************************************************************
 * Implementation of sparse self-adjoint times dense matrix
 ***************************************************************************/

namespace internal {

template <int Mode, typename SparseLhsType, typename DenseRhsType, typename DenseResType, typename AlphaType>
inline void sparse_selfadjoint_time_dense_product(const SparseLhsType& lhs, const DenseRhsType& rhs, DenseResType& res,
                                                  const AlphaType& alpha) {
  EIGEN_ONLY_USED_FOR_DEBUG(alpha);

  using SparseLhsTypeNested = typename internal::nested_eval<SparseLhsType, DenseRhsType::MaxColsAtCompileTime>::type;
  using SparseLhsTypeNestedCleaned = internal::remove_all_t<SparseLhsTypeNested>;
  using LhsEval = evaluator<SparseLhsTypeNestedCleaned>;
  using LhsIterator = typename LhsEval::InnerIterator;
  using LhsScalar = typename SparseLhsType::Scalar;

  enum {
    LhsIsRowMajor = (LhsEval::Flags & RowMajorBit) == RowMajorBit,
    ProcessFirstHalf = ((Mode & (Upper | Lower)) == (Upper | Lower)) || ((Mode & Upper) && !LhsIsRowMajor) ||
                       ((Mode & Lower) && LhsIsRowMajor),
    ProcessSecondHalf = !ProcessFirstHalf
  };

  SparseLhsTypeNested lhs_nested(lhs);
  LhsEval lhsEval(lhs_nested);

  // work on one column at once
  for (Index k = 0; k < rhs.cols(); ++k) {
    for (Index j = 0; j < lhs.outerSize(); ++j) {
      LhsIterator i(lhsEval, j);
      // handle diagonal coeff
      EIGEN_IF_CONSTEXPR (ProcessSecondHalf) {
        while (i && i.index() < j) ++i;
        if (i && i.index() == j) {
          res.coeffRef(j, k) += alpha * LhsScalar(numext::real(i.value())) * rhs.coeff(j, k);
          ++i;
        }
      }

      // premultiplied rhs for scatters
      typename ScalarBinaryOpTraits<AlphaType, typename DenseRhsType::Scalar>::ReturnType rhs_j(alpha * rhs(j, k));
      // accumulator for partial scalar product
      typename DenseResType::Scalar res_j(0);
      for (; (ProcessFirstHalf ? i && i.index() < j : i); ++i) {
        LhsScalar lhs_ij = i.value();
        EIGEN_IF_CONSTEXPR (!LhsIsRowMajor) {
          lhs_ij = numext::conj(lhs_ij);
        }
        res_j += lhs_ij * rhs.coeff(convert_index<Index>(i.index()), k);
        res(convert_index<Index>(i.index()), k) += numext::conj(lhs_ij) * rhs_j;
      }
      res.coeffRef(j, k) += alpha * res_j;

      // handle diagonal coeff
      if (ProcessFirstHalf && i && i.index() == j) {
        res.coeffRef(j, k) += alpha * LhsScalar(numext::real(i.value())) * rhs.coeff(j, k);
      }
    }
  }
}

template <typename LhsView, typename Rhs, int ProductType>
struct generic_product_impl<LhsView, Rhs, SparseSelfAdjointShape, DenseShape, ProductType>
    : generic_product_impl_base<LhsView, Rhs,
                                generic_product_impl<LhsView, Rhs, SparseSelfAdjointShape, DenseShape, ProductType> > {
  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const LhsView& lhsView, const Rhs& rhs, const typename Dest::Scalar& alpha) {
    using Lhs = typename LhsView::MatrixTypeNested_;
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhsView.matrix());
    RhsNested rhsNested(rhs);

    internal::sparse_selfadjoint_time_dense_product<LhsView::Mode>(lhsNested, rhsNested, dst, alpha);
  }
};

template <typename Lhs, typename RhsView, int ProductType>
struct generic_product_impl<Lhs, RhsView, DenseShape, SparseSelfAdjointShape, ProductType>
    : generic_product_impl_base<Lhs, RhsView,
                                generic_product_impl<Lhs, RhsView, DenseShape, SparseSelfAdjointShape, ProductType> > {
  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const RhsView& rhsView, const typename Dest::Scalar& alpha) {
    using Rhs = typename RhsView::MatrixTypeNested_;
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhs);
    RhsNested rhsNested(rhsView.matrix());

    // transpose everything
    Transpose<Dest> dstT(dst);
    internal::sparse_selfadjoint_time_dense_product<RhsView::TransposeMode>(rhsNested.transpose(),
                                                                            lhsNested.transpose(), dstT, alpha);
  }
};

// NOTE: these two overloads are needed to evaluate the sparse selfadjoint view into a full sparse matrix
// TODO: maybe the copy could be handled by generic_product_impl so that these overloads would not be needed anymore

template <typename LhsView, typename Rhs, int ProductTag>
struct product_evaluator<Product<LhsView, Rhs, DefaultProduct>, ProductTag, SparseSelfAdjointShape, SparseShape>
    : public evaluator<typename Product<typename Rhs::PlainObject, Rhs, DefaultProduct>::PlainObject> {
  using XprType = Product<LhsView, Rhs, DefaultProduct>;
  using PlainObject = typename XprType::PlainObject;
  using Base = evaluator<PlainObject>;

  product_evaluator(const XprType& xpr) : m_lhs(xpr.lhs()), m_result(xpr.rows(), xpr.cols()) {
    internal::construct_at<Base>(this, m_result);
    generic_product_impl<typename Rhs::PlainObject, Rhs, SparseShape, SparseShape, ProductTag>::evalTo(m_result, m_lhs,
                                                                                                       xpr.rhs());
  }

 protected:
  typename Rhs::PlainObject m_lhs;
  PlainObject m_result;
};

template <typename Lhs, typename RhsView, int ProductTag>
struct product_evaluator<Product<Lhs, RhsView, DefaultProduct>, ProductTag, SparseShape, SparseSelfAdjointShape>
    : public evaluator<typename Product<Lhs, typename Lhs::PlainObject, DefaultProduct>::PlainObject> {
  using XprType = Product<Lhs, RhsView, DefaultProduct>;
  using PlainObject = typename XprType::PlainObject;
  using Base = evaluator<PlainObject>;

  product_evaluator(const XprType& xpr) : m_rhs(xpr.rhs()), m_result(xpr.rows(), xpr.cols()) {
    ::new (static_cast<Base*>(this)) Base(m_result);
    generic_product_impl<Lhs, typename Lhs::PlainObject, SparseShape, SparseShape, ProductTag>::evalTo(
        m_result, xpr.lhs(), m_rhs);
  }

 protected:
  typename Lhs::PlainObject m_rhs;
  PlainObject m_result;
};

}  // namespace internal

/***************************************************************************
 * Implementation of symmetric copies and permutations
 ***************************************************************************/
namespace internal {

// Whether the arrays of a sparse object with compressed access include an outer index array. Its pointer is null only
// for an empty object, such as a Map made with none. Inner panels and transposes forward the arrays of the object they
// view. A SparseVector has none, nor has a panel or transpose of one. A Ref to a vector has one, but is excluded too,
// as a vector at compile time.
template <typename Xpr>
struct symm_to_fullsymm_has_outer_array : bool_constant<!Xpr::IsVectorAtCompileTime> {};
template <typename Xpr>
struct symm_to_fullsymm_has_outer_array<const Xpr> : symm_to_fullsymm_has_outer_array<Xpr> {};
template <typename Xpr, int BlockRows, int BlockCols>
struct symm_to_fullsymm_has_outer_array<Block<Xpr, BlockRows, BlockCols, true> >
    : symm_to_fullsymm_has_outer_array<Xpr> {};
template <typename Xpr>
struct symm_to_fullsymm_has_outer_array<Transpose<Xpr> > : symm_to_fullsymm_has_outer_array<Xpr> {};

// Whether symm_to_fullsymm reads the triangle Mode of a MatrixType from its arrays, into a destination with index type
// DestIndex. Deriving from SparseCompressedBase is not enough: an inner panel of an expression, such as
// (A + B).leftCols(k), does and has none.
template <int Mode, typename MatrixType, typename DestIndex = typename MatrixType::StorageIndex>
struct symm_to_fullsymm_reads_arrays
    : bool_constant<(Mode == Lower || Mode == Upper) && has_compressed_access<MatrixType>::value &&
                    symm_to_fullsymm_has_outer_array<MatrixType>::value &&
                    std::is_same<DestIndex, typename MatrixType::StorageIndex>::value> {};

// The full matrix of the triangle Mode of mat, without a permutation, read from mat's arrays. In mat's orientation,
// an entry with inner index i of vector j is in the triangle iff i >= j (InnerGE) or i <= j, and vector v of dest is
//   InnerGE: [ entries (v, k) of the vectors k < v, as k ] [ the entries of vector v in the triangle ]
//   else:    [ the entries of vector v in the triangle ] [ entries (v, k) of the vectors k > v, as k ]
// Both parts are increasing when mat is sorted. Off the diagonal, the Hermitian copy conjugates the mirrored entries,
// or, when dest has the other storage order, the entries kept in place.
template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder>
void symm_to_fullsymm_unpermuted(
    const MatrixType& mat,
    SparseMatrix<typename MatrixType::Scalar, DestOrder, typename MatrixType::StorageIndex>& dest) {
  using StorageIndex = typename MatrixType::StorageIndex;
  using Scalar = typename MatrixType::Scalar;
  using VectorI = Matrix<StorageIndex, Dynamic, 1>;
  constexpr bool InnerGE = (Mode == Lower) != bool(MatrixType::IsRowMajor);
  constexpr bool SameOrder = bool(MatrixType::IsRowMajor) == (DestOrder == RowMajor);
  constexpr bool Conjugate = !NonHermitian && NumTraits<Scalar>::IsComplex;
  constexpr bool ConjugateInPlace = Conjugate && !SameOrder;
  constexpr bool ConjugateMirrored = Conjugate && SameOrder;
  // Below this many entries, copying a vector in place as a block costs more than it saves.
  constexpr Index kMinBlockCopy = 8;

  const StorageIndex* outer = mat.outerIndexPtr();
  const StorageIndex* innerNonZeros = mat.innerNonZeroPtr();
  const StorageIndex* indices = mat.innerIndexPtr();
  const Scalar* values = mat.valuePtr();
  Index size = mat.outerSize();
  eigen_internal_assert(size == 0 || outer != nullptr);

  // kept[j] = entries of vector j in the triangle, count[v] = entries mirrored into vector v. Each fits StorageIndex,
  // as mat stores that many entries, but their sum need not. A mirrored entry stores its outer index j as an inner
  // index, which exceeds the range of StorageIndex when j does and i < j (!InnerGE). Either throws std::bad_alloc
  // before dest is modified, as in permute_symm_to_fullsymm.
  VectorI kept(size), count = VectorI::Zero(size);
  const Index maxStored = sparse_max_stored_entries<StorageIndex>();
  Index total = 0;
  for (Index j = 0; j < size; ++j) {
    Index begin = Index(outer[j]), end = innerNonZeros ? begin + Index(innerNonZeros[j]) : Index(outer[j + 1]);
    Index inPlace = 0, mirrored = 0;
    for (Index p = begin; p < end; ++p) {
      Index i = Index(indices[p]);
      if (!(InnerGE ? i >= j : i <= j)) continue;
      ++inPlace;
      if (i != j) {
        ++mirrored;
        ++count[i];
      }
    }
    if ((!InnerGE && mirrored > 0 && j > maxStored) || inPlace > maxStored - total) throw_std_bad_alloc();
    total += inPlace;
    if (mirrored > maxStored - total) throw_std_bad_alloc();
    total += mirrored;
    kept[j] = convert_index<StorageIndex>(inPlace);
  }
  dest.resize(size, size);
  StorageIndex* destOuter = dest.outerIndexPtr();
  destOuter[0] = 0;
  for (Index v = 0; v < size; ++v)
    destOuter[v + 1] = convert_index<StorageIndex>(Index(destOuter[v]) + Index(kept[v]) + Index(count[v]));
  dest.resizeNonZeros(Index(destOuter[size]));
  StorageIndex* destIndices = dest.innerIndexPtr();
  Scalar* destValues = dest.valuePtr();
  // count[v] becomes the next position of a mirrored entry of vector v. When vector j is reached, every vector that
  // mirrors into it precedes it (InnerGE) or none does yet, so the part in place starts at count[j] or ends there.
  for (Index v = 0; v < size; ++v) count[v] = InnerGE ? destOuter[v] : destOuter[v + 1] - count[v];

  for (Index j = 0; j < size; ++j) {
    Index begin = Index(outer[j]), end = innerNonZeros ? begin + Index(innerNonZeros[j]) : Index(outer[j + 1]);
    Index dst = InnerGE ? Index(count[j]) : Index(destOuter[j]);
    Index inPlace = InnerGE ? Index(destOuter[j + 1]) - dst : Index(count[j]) - dst;
    if (inPlace == end - begin && inPlace >= kMinBlockCopy) {
      smart_copy(indices + begin, indices + end, destIndices + dst);
      EIGEN_IF_CONSTEXPR (ConjugateInPlace) {
        for (Index p = begin; p < end; ++p) destValues[dst + p - begin] = numext::conj(values[p]);
      } else {
        smart_copy(values + begin, values + end, destValues + dst);
      }
      for (Index p = begin; p < end; ++p) {
        Index i = Index(indices[p]);
        if (i == j) {
          EIGEN_IF_CONSTEXPR (Conjugate) destValues[dst + p - begin] = Scalar(numext::real(values[p]));
          continue;
        }
        StorageIndex k = count[i]++;
        destIndices[k] = convert_index<StorageIndex>(j);
        destValues[k] = ConjugateMirrored ? numext::conj(values[p]) : values[p];
      }
    } else {
      for (Index p = begin; p < end; ++p) {
        Index i = Index(indices[p]);
        if (!(InnerGE ? i >= j : i <= j)) continue;
        destIndices[dst] = indices[p];
        if (i == j) {
          destValues[dst++] = symmetric_diagonal_value<NonHermitian>(values[p]);
          continue;
        }
        destValues[dst++] = ConjugateInPlace ? numext::conj(values[p]) : values[p];
        StorageIndex k = count[i]++;
        destIndices[k] = convert_index<StorageIndex>(j);
        destValues[k] = ConjugateMirrored ? numext::conj(values[p]) : values[p];
      }
    }
  }
}

// The destination has an index type of its own: the full matrix has up to twice the entries of the stored triangle,
// so they are counted in Index. The entry count and every stored inner index must fit DestIndex, or std::bad_alloc is
// thrown as by the other insertion paths, before the destination is modified. The dimension itself may exceed the
// range of DestIndex when the stored coordinates do not.
template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void permute_symm_to_fullsymm(const MatrixType& mat,
                              SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& _dest,
                              const typename MatrixType::StorageIndex* perm) {
  using Scalar = typename MatrixType::Scalar;
  using Dest = SparseMatrix<Scalar, DestOrder, DestIndex>;
  using VectorI = Matrix<Index, Dynamic, 1>;
  using Input = sparse_two_pass_input<MatrixType>;
  using MatEval = evaluator<remove_all_t<Input>>;
  using MatIterator = typename MatEval::InnerIterator;

  Input input(mat);
  MatEval matEval(input);
  Dest& dest(_dest.derived());
  enum { StorageOrderMatch = int(Dest::IsRowMajor) == int(MatrixType::IsRowMajor) };

  const Index maxStored = sparse_max_stored_entries<DestIndex>();
  const auto checkStoredIndex = [maxStored](Index inner) {
    if (inner > maxStored) throw_std_bad_alloc();
  };

  Index size = mat.rows();
  VectorI count;
  count.resize(size);
  count.setZero();
  for (Index j = 0; j < size; ++j) {
    Index jp = perm ? internal::convert_index<Index>(perm[j]) : j;
    for (MatIterator it(matEval, j); it; ++it) {
      Index i = internal::convert_index<Index>(it.index());
      Index r = it.row();
      Index c = it.col();
      Index ip = perm ? internal::convert_index<Index>(perm[i]) : i;
      EIGEN_IF_CONSTEXPR (Mode == int(Upper | Lower)) {
        checkStoredIndex(StorageOrderMatch ? ip : jp);
        count[StorageOrderMatch ? jp : ip]++;
      } else if (r == c) {
        checkStoredIndex(ip);
        count[ip]++;
      } else if ((Mode == Lower && r > c) || (Mode == Upper && r < c)) {
        checkStoredIndex(numext::maxi(ip, jp));
        count[ip]++;
        count[jp]++;
      }
    }
  }
  // The sum of the counts can exceed the range of Index.
  Index nnz = 0;
  for (Index j = 0; j < size; ++j) {
    if (count[j] > maxStored - nnz) throw_std_bad_alloc();
    nnz += count[j];
  }

  // reserve space
  dest.resize(size, size);
  dest.resizeNonZeros(nnz);
  dest.outerIndexPtr()[0] = 0;
  for (Index j = 0; j < size; ++j)
    dest.outerIndexPtr()[j + 1] = internal::convert_index<DestIndex>(dest.outerIndexPtr()[j] + count[j]);
  for (Index j = 0; j < size; ++j) count[j] = internal::convert_index<Index>(dest.outerIndexPtr()[j]);

  // copy data
  for (Index j = 0; j < size; ++j) {
    for (MatIterator it(matEval, j); it; ++it) {
      Index i = internal::convert_index<Index>(it.index());
      Index r = it.row();
      Index c = it.col();

      // Outer indices can exceed the range of DestIndex; only the stored inner indices are narrowed.
      Index jp = perm ? internal::convert_index<Index>(perm[j]) : j;
      Index ip = perm ? internal::convert_index<Index>(perm[i]) : i;

      EIGEN_IF_CONSTEXPR (Mode == int(Upper | Lower)) {
        Index k = count[StorageOrderMatch ? jp : ip]++;
        dest.innerIndexPtr()[k] = internal::convert_index<DestIndex>(StorageOrderMatch ? ip : jp);
        dest.valuePtr()[k] = r == c ? symmetric_diagonal_value<NonHermitian>(it.value()) : it.value();
      } else if (r == c) {
        Index k = count[ip]++;
        dest.innerIndexPtr()[k] = internal::convert_index<DestIndex>(ip);
        dest.valuePtr()[k] = symmetric_diagonal_value<NonHermitian>(it.value());
      } else if (((Mode & Lower) == Lower && r > c) || ((Mode & Upper) == Upper && r < c)) {
        EIGEN_IF_CONSTEXPR (!StorageOrderMatch) std::swap(ip, jp);
        Index k = count[jp]++;
        dest.innerIndexPtr()[k] = internal::convert_index<DestIndex>(ip);
        dest.valuePtr()[k] = it.value();
        k = count[ip]++;
        dest.innerIndexPtr()[k] = internal::convert_index<DestIndex>(jp);
        dest.valuePtr()[k] = (NonHermitian ? it.value() : numext::conj(it.value()));
      }
    }
  }
}

template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void symm_to_fullsymm_dispatch(const MatrixType& mat,
                               SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& dest, std::true_type) {
  symm_to_fullsymm_unpermuted<Mode, NonHermitian>(mat, dest);
}

template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void symm_to_fullsymm_dispatch(const MatrixType& mat,
                               SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& dest, std::false_type) {
  permute_symm_to_fullsymm<Mode, NonHermitian>(mat, dest, nullptr);
}

// The full matrix of the triangle Mode of mat, without a permutation. The source is read from its arrays when it has
// them, and only otherwise through permute_symm_to_fullsymm, so that path is not instantiated for it.
template <int Mode, bool NonHermitian, typename MatrixType, int DestOrder, typename DestIndex>
void symm_to_fullsymm(const MatrixType& mat, SparseMatrix<typename MatrixType::Scalar, DestOrder, DestIndex>& dest) {
  symm_to_fullsymm_dispatch<Mode, NonHermitian>(
      mat, dest, bool_constant<symm_to_fullsymm_reads_arrays<Mode, MatrixType, DestIndex>::value>());
}

// The destination has an index type of its own. The entry count and every stored inner index must fit DstIndex, or
// std::bad_alloc is thrown before the destination is modified, as in permute_symm_to_fullsymm.
template <int SrcMode_, int DstMode_, bool NonHermitian, typename MatrixType, int DstOrder, typename DstIndex>
void permute_symm_to_symm(const MatrixType& mat, SparseMatrix<typename MatrixType::Scalar, DstOrder, DstIndex>& _dest,
                          const typename MatrixType::StorageIndex* perm) {
  using Scalar = typename MatrixType::Scalar;
  SparseMatrix<Scalar, DstOrder, DstIndex>& dest(_dest.derived());
  using VectorI = Matrix<Index, Dynamic, 1>;
  using Input = sparse_two_pass_input<MatrixType>;
  using MatEval = evaluator<remove_all_t<Input>>;
  using MatIterator = typename MatEval::InnerIterator;

  enum {
    SrcOrder = MatrixType::IsRowMajor ? RowMajor : ColMajor,
    StorageOrderMatch = int(SrcOrder) == int(DstOrder),
    DstMode = DstOrder == RowMajor ? (DstMode_ == Upper ? Lower : Upper) : DstMode_,
    // A source viewed as Upper | Lower stores both triangles: copy the upper one.
    SrcMode =
        SrcOrder == RowMajor ? (SrcMode_ == Upper ? Lower : Upper) : (SrcMode_ == (Upper | Lower) ? Upper : SrcMode_)
  };

  Input input(mat);
  MatEval matEval(input);
  const Index maxStored = sparse_max_stored_entries<DstIndex>();

  Index size = mat.rows();
  VectorI count(size);
  count.setZero();
  // Outer indices can exceed the range of DstIndex; only the stored inner indices are narrowed.
  for (Index j = 0; j < size; ++j) {
    Index jp = perm ? internal::convert_index<Index>(perm[j]) : j;
    for (MatIterator it(matEval, j); it; ++it) {
      Index i = internal::convert_index<Index>(it.index());
      if ((int(SrcMode) == int(Lower) && i < j) || (int(SrcMode) == int(Upper) && i > j)) continue;

      Index ip = perm ? internal::convert_index<Index>(perm[i]) : i;
      Index outer = int(DstMode) == int(Lower) ? (std::min)(ip, jp) : (std::max)(ip, jp);
      Index inner = int(DstMode) == int(Lower) ? (std::max)(ip, jp) : (std::min)(ip, jp);
      if (inner > maxStored) throw_std_bad_alloc();
      count[outer]++;
    }
  }
  // The sum of the counts can exceed the range of Index.
  Index nnz = 0;
  for (Index j = 0; j < size; ++j) {
    if (count[j] > maxStored - nnz) throw_std_bad_alloc();
    nnz += count[j];
  }

  dest.resize(size, size);
  dest.resizeNonZeros(nnz);
  dest.outerIndexPtr()[0] = 0;
  for (Index j = 0; j < size; ++j)
    dest.outerIndexPtr()[j + 1] = internal::convert_index<DstIndex>(dest.outerIndexPtr()[j] + count[j]);
  for (Index j = 0; j < size; ++j) count[j] = internal::convert_index<Index>(dest.outerIndexPtr()[j]);

  for (Index j = 0; j < size; ++j) {
    for (MatIterator it(matEval, j); it; ++it) {
      Index i = internal::convert_index<Index>(it.index());
      if ((int(SrcMode) == int(Lower) && i < j) || (int(SrcMode) == int(Upper) && i > j)) continue;

      Index jp = perm ? internal::convert_index<Index>(perm[j]) : j;
      Index ip = perm ? internal::convert_index<Index>(perm[i]) : i;

      Index outer = int(DstMode) == int(Lower) ? (std::min)(ip, jp) : (std::max)(ip, jp);
      Index inner = int(DstMode) == int(Lower) ? (std::max)(ip, jp) : (std::min)(ip, jp);
      Index k = count[outer]++;
      dest.innerIndexPtr()[k] = internal::convert_index<DstIndex>(inner);

      EIGEN_IF_CONSTEXPR (!StorageOrderMatch) std::swap(ip, jp);
      if (ip == jp)
        dest.valuePtr()[k] = symmetric_diagonal_value<NonHermitian>(it.value());
      else if ((int(DstMode) == int(Lower) && ip < jp) || (int(DstMode) == int(Upper) && ip > jp))
        dest.valuePtr()[k] = (NonHermitian ? it.value() : numext::conj(it.value()));
      else
        dest.valuePtr()[k] = it.value();
    }
  }
}

}  // namespace internal

namespace internal {

template <typename MatrixType, int Mode>
struct traits<SparseSymmetricPermutationProduct<MatrixType, Mode> > : traits<MatrixType> {};

}  // namespace internal

template <typename MatrixType, int Mode>
class SparseSymmetricPermutationProduct : public EigenBase<SparseSymmetricPermutationProduct<MatrixType, Mode> > {
 public:
  using Scalar = typename MatrixType::Scalar;
  using StorageIndex = typename MatrixType::StorageIndex;
  enum {
    RowsAtCompileTime = internal::traits<SparseSymmetricPermutationProduct>::RowsAtCompileTime,
    ColsAtCompileTime = internal::traits<SparseSymmetricPermutationProduct>::ColsAtCompileTime
  };

 protected:
  using Perm = PermutationMatrix<Dynamic, Dynamic, StorageIndex>;

 public:
  using VectorI = Matrix<StorageIndex, Dynamic, 1>;
  using MatrixTypeNested = typename MatrixType::Nested;
  using NestedExpression = internal::remove_all_t<MatrixTypeNested>;

  SparseSymmetricPermutationProduct(const MatrixType& mat, const Perm& perm) : m_matrix(mat), m_perm(perm) {}

  inline Index rows() const { return m_matrix.rows(); }
  inline Index cols() const { return m_matrix.cols(); }

  const NestedExpression& matrix() const { return m_matrix; }
  const Perm& perm() const { return m_perm; }

 protected:
  MatrixTypeNested m_matrix;
  const Perm& m_perm;
};

namespace internal {

template <typename DstXprType, typename MatrixType, int Mode, typename Scalar>
struct Assignment<DstXprType, SparseSymmetricPermutationProduct<MatrixType, Mode>,
                  internal::assign_op<Scalar, typename MatrixType::Scalar>, Sparse2Sparse> {
  using SrcXprType = SparseSymmetricPermutationProduct<MatrixType, Mode>;
  static constexpr int Triangle = Mode & (Upper | Lower);
  using DstIndex = typename DstXprType::StorageIndex;
  // The permutation leaves the inner indices unsorted. In the Upper|Lower mode the kernel checks only the inner index
  // of each entry against DstIndex, so tmp takes dst's storage order and is sorted in place; dst's outer indices may
  // exceed the range of DstIndex. The other modes check both coordinates, and the transposed copy from a temporary of
  // the other storage order sorts. src may refer to dst.
  template <int Options>
  static void run(SparseMatrix<Scalar, Options, DstIndex>& dst, const SrcXprType& src,
                  const internal::assign_op<Scalar, typename MatrixType::Scalar>&) {
    EIGEN_IF_CONSTEXPR (Triangle == int(Upper | Lower)) {
      SparseMatrix<Scalar, Options, DstIndex> tmp;
      internal::permute_symm_to_fullsymm<Triangle, (Mode & SelfAdjoint) == 0>(src.matrix(), tmp,
                                                                              src.perm().indices().data());
      tmp.sortInnerIndices();
      dst = std::move(tmp);
    } else {
      SparseMatrix<Scalar, (Options & RowMajor) == RowMajor ? ColMajor : RowMajor, DstIndex> tmp;
      internal::permute_symm_to_fullsymm<Mode, false>(src.matrix(), tmp, src.perm().indices().data());
      dst = tmp;
    }
  }

  template <typename DestType, unsigned int DestMode>
  static void run(SparseSelfAdjointView<DestType, DestMode>& dst, const SrcXprType& src,
                  const internal::assign_op<Scalar, typename MatrixType::Scalar>&) {
    // src may refer to dst.matrix(), which permute_symm_to_symm() clears before it reads src: eval through a temporary
    DestType tmp;
    internal::permute_symm_to_symm<Triangle, DestMode, false>(src.matrix(), tmp, src.perm().indices().data());
    dst.matrix() = tmp.markAsRValue();
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SPARSE_SELFADJOINTVIEW_H
