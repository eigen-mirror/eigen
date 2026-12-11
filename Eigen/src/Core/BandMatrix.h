// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_BANDMATRIX_H
#define EIGEN_BANDMATRIX_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

// Compile-time bandwidth of a product of two band matrices; that of a sum is max_size_prefer_dynamic.
constexpr int band_size_sum(int a, int b) { return (a == Dynamic || b == Dynamic) ? Dynamic : a + b; }

// dst = d * scales on the right, scales * d on the left. One specialization per side, so that C++14, where
// EIGEN_IF_CONSTEXPR is a plain if, instantiates only the product of the side taken: with mixed scalar types the
// other order may not be defined.
template <int Side>
struct band_diagonal_scale;

template <>
struct band_diagonal_scale<OnTheRight> {
  template <typename Dst, typename Diagonal, typename Scales>
  static void run(Dst&& dst, const Diagonal& d, const Scales& scales) {
    dst = d.cwiseProduct(scales);
  }
};

template <>
struct band_diagonal_scale<OnTheLeft> {
  template <typename Dst, typename Diagonal, typename Scales>
  static void run(Dst&& dst, const Diagonal& d, const Scales& scales) {
    dst = scales.cwiseProduct(d);
  }
};

template <typename Derived>
class BandMatrixBase : public EigenBase<Derived> {
 public:
  static constexpr unsigned int Flags = internal::traits<Derived>::Flags;
  static constexpr int CoeffReadCost = internal::traits<Derived>::CoeffReadCost;
  static constexpr int RowsAtCompileTime = internal::traits<Derived>::RowsAtCompileTime;
  static constexpr int ColsAtCompileTime = internal::traits<Derived>::ColsAtCompileTime;
  static constexpr int MaxRowsAtCompileTime = internal::traits<Derived>::MaxRowsAtCompileTime;
  static constexpr int MaxColsAtCompileTime = internal::traits<Derived>::MaxColsAtCompileTime;
  static constexpr int Supers = internal::traits<Derived>::Supers;
  static constexpr int Subs = internal::traits<Derived>::Subs;
  static constexpr int Options = internal::traits<Derived>::Options;
  using Scalar = typename internal::traits<Derived>::Scalar;
  using DenseMatrixType = Matrix<Scalar, RowsAtCompileTime, ColsAtCompileTime>;
  using StorageIndex = typename DenseMatrixType::StorageIndex;
  using CoefficientsType = typename internal::traits<Derived>::CoefficientsType;
  using Base = EigenBase<Derived>;

  static constexpr bool IsSelfAdjoint = (Options & int(SelfAdjoint)) != 0;
  // Bandwidths of the matrix itself. A self-adjoint band matrix stores the diagonals of one side only; the other
  // side mirrors them, conjugated.
  static constexpr int FullSupers = IsSelfAdjoint ? max_size_prefer_dynamic(Supers, Subs) : Supers;
  static constexpr int FullSubs = IsSelfAdjoint ? max_size_prefer_dynamic(Supers, Subs) : Subs;

  // Plain band results. A product or a sum of self-adjoint matrices is not self-adjoint in general, so they store
  // both sides.
  template <typename OtherScalar, int ResCols, int ResSupers, int ResSubs>
  using PlainBandType = BandMatrix<typename ScalarBinaryOpTraits<Scalar, OtherScalar>::ReturnType, RowsAtCompileTime,
                                   ResCols, ResSupers, ResSubs, Options & ~int(SelfAdjoint)>;
  template <typename DiagonalDerived>
  using DiagonalProductType =
      PlainBandType<typename traits<DiagonalDerived>::Scalar, ColsAtCompileTime, FullSupers, FullSubs>;
  // The diagonal matrix is the left factor: its scalar comes first in the product traits.
  template <typename DiagonalDerived>
  using LeftDiagonalProductType =
      BandMatrix<typename ScalarBinaryOpTraits<typename traits<DiagonalDerived>::Scalar, Scalar>::ReturnType,
                 RowsAtCompileTime, ColsAtCompileTime, FullSupers, FullSubs, Options & ~int(SelfAdjoint)>;
  template <typename OtherDerived>
  using BandSumType = PlainBandType<typename traits<OtherDerived>::Scalar, ColsAtCompileTime,
                                    max_size_prefer_dynamic(FullSupers, BandMatrixBase<OtherDerived>::FullSupers),
                                    max_size_prefer_dynamic(FullSubs, BandMatrixBase<OtherDerived>::FullSubs)>;
  template <typename OtherDerived>
  using BandProductType = PlainBandType<typename traits<OtherDerived>::Scalar, traits<OtherDerived>::ColsAtCompileTime,
                                        band_size_sum(FullSupers, BandMatrixBase<OtherDerived>::FullSupers),
                                        band_size_sum(FullSubs, BandMatrixBase<OtherDerived>::FullSubs)>;
  template <typename OtherDerived>
  using DenseSumType = typename make_proper_matrix_type<
      typename ScalarBinaryOpTraits<Scalar, typename traits<OtherDerived>::Scalar>::ReturnType,
      traits<OtherDerived>::RowsAtCompileTime, traits<OtherDerived>::ColsAtCompileTime,
      AutoAlign | ((int(traits<OtherDerived>::Flags) & RowMajorBit) ? RowMajor : ColMajor),
      traits<OtherDerived>::MaxRowsAtCompileTime, traits<OtherDerived>::MaxColsAtCompileTime>::type;

 protected:
  static constexpr int DataRowsAtCompileTime = ((Supers != Dynamic) && (Subs != Dynamic)) ? 1 + Supers + Subs : Dynamic;
  static constexpr int SizeAtCompileTime = min_size_prefer_dynamic(RowsAtCompileTime, ColsAtCompileTime);

 public:
  using Base::cols;
  using Base::derived;
  using Base::rows;

  /** \returns the number of super diagonals */
  inline Index supers() const { return derived().supers(); }

  /** \returns the number of sub diagonals */
  inline Index subs() const { return derived().subs(); }

  /** \returns an expression of the underlying coefficient matrix */
  inline const CoefficientsType& coeffs() const { return derived().coeffs(); }

  /** \returns an expression of the underlying coefficient matrix */
  inline CoefficientsType& coeffs() { return derived().coeffs(); }

  /** \returns the number of super diagonals of the matrix itself, the mirrored ones of a self-adjoint matrix
   * included */
  Index fullSupers() const { return IsSelfAdjoint ? numext::maxi(supers(), subs()) : supers(); }

  /** \returns the number of sub diagonals of the matrix itself, the mirrored ones of a self-adjoint matrix
   * included */
  Index fullSubs() const { return IsSelfAdjoint ? numext::maxi(supers(), subs()) : subs(); }

  /** \returns the coefficient at (\a row, \a col), which is zero outside of the band */
  Scalar coeff(Index row, Index col) const {
    eigen_assert(row >= 0 && row < rows() && col >= 0 && col < cols());
    const Index k = col - row;
    if (k >= -subs() && k <= supers()) return coeffs().coeff(supers() - k, col);
    if (IsSelfAdjoint && k >= -supers() && k <= subs()) return numext::conj(coeffs().coeff(supers() + k, row));
    return Scalar(0);
  }

  /** \returns a vector expression of the \a i -th column,
   * only the meaningful part is returned.
   * \warning the internal storage must be column major. */
  inline Block<CoefficientsType, Dynamic, 1> col(Index i) {
    EIGEN_STATIC_ASSERT((int(Options) & int(RowMajor)) == 0, THIS_METHOD_IS_ONLY_FOR_COLUMN_MAJOR_MATRICES);
    Index start = 0;
    Index len = coeffs().rows();
    if (i <= supers()) {
      start = supers() - i;
      len = (std::min)(rows(), std::max<Index>(0, coeffs().rows() - (supers() - i)));
    } else if (i >= rows() - subs())
      len = std::max<Index>(0, coeffs().rows() - (i + 1 - rows() + subs()));
    return Block<CoefficientsType, Dynamic, 1>(coeffs(), start, i, len, 1);
  }

  /** \returns a vector expression of the main diagonal */
  inline Block<CoefficientsType, 1, SizeAtCompileTime> diagonal() {
    return Block<CoefficientsType, 1, SizeAtCompileTime>(coeffs(), supers(), 0, 1, (std::min)(rows(), cols()));
  }

  /** \returns a vector expression of the main diagonal (const version) */
  inline const Block<const CoefficientsType, 1, SizeAtCompileTime> diagonal() const {
    return Block<const CoefficientsType, 1, SizeAtCompileTime>(coeffs(), supers(), 0, 1, (std::min)(rows(), cols()));
  }

  template <int Index>
  struct DiagonalIntReturnType {
    static constexpr bool ReturnOpposite = IsSelfAdjoint && ((Index > 0 && Supers == 0) || (Index < 0 && Subs == 0));
    static constexpr bool Conjugate = ReturnOpposite && NumTraits<Scalar>::IsComplex;
    static constexpr int ActualIndex = ReturnOpposite ? -Index : Index;
    static constexpr int DiagonalSize =
        (RowsAtCompileTime == Dynamic || ColsAtCompileTime == Dynamic)
            ? Dynamic
            : (ActualIndex < 0 ? min_size_prefer_dynamic(ColsAtCompileTime, RowsAtCompileTime + ActualIndex)
                               : min_size_prefer_dynamic(RowsAtCompileTime, ColsAtCompileTime - ActualIndex));
    using BuildType = Block<CoefficientsType, 1, DiagonalSize>;
    using Type =
        std::conditional_t<Conjugate, CwiseUnaryOp<internal::scalar_conjugate_op<Scalar>, BuildType>, BuildType>;
    using ConstBuildType = Block<const CoefficientsType, 1, DiagonalSize>;
    using ConstType = std::conditional_t<Conjugate, CwiseUnaryOp<internal::scalar_conjugate_op<Scalar>, ConstBuildType>,
                                         ConstBuildType>;
  };

  /** \returns a vector expression of the \a N -th sub or super diagonal; for a self-adjoint matrix that stores
   * only the opposite diagonal, the conjugate of that one */
  template <int N>
  inline typename DiagonalIntReturnType<N>::Type diagonal() {
    constexpr int ActualN = DiagonalIntReturnType<N>::ActualIndex;
    return typename DiagonalIntReturnType<N>::Type(typename DiagonalIntReturnType<N>::BuildType(
        coeffs(), supers() - ActualN, (std::max)(0, ActualN), 1, diagonalLength(ActualN)));
  }

  /** \returns a vector expression of the \a N -th sub or super diagonal; for a self-adjoint matrix that stores
   * only the opposite diagonal, the conjugate of that one */
  template <int N>
  inline const typename DiagonalIntReturnType<N>::ConstType diagonal() const {
    constexpr int ActualN = DiagonalIntReturnType<N>::ActualIndex;
    return typename DiagonalIntReturnType<N>::ConstType(typename DiagonalIntReturnType<N>::ConstBuildType(
        coeffs(), supers() - ActualN, (std::max)(0, ActualN), 1, diagonalLength(ActualN)));
  }

  /** \returns a vector expression of the \a i -th sub or super diagonal */
  inline Block<CoefficientsType, 1, Dynamic> diagonal(Index i) {
    eigen_assert((i < 0 && -i <= subs()) || (i >= 0 && i <= supers()));
    return Block<CoefficientsType, 1, Dynamic>(coeffs(), supers() - i, std::max<Index>(0, i), 1, diagonalLength(i));
  }

  /** \returns a vector expression of the \a i -th sub or super diagonal */
  inline const Block<const CoefficientsType, 1, Dynamic> diagonal(Index i) const {
    eigen_assert((i < 0 && -i <= subs()) || (i >= 0 && i <= supers()));
    return Block<const CoefficientsType, 1, Dynamic>(coeffs(), supers() - i, std::max<Index>(0, i), 1,
                                                     diagonalLength(i));
  }

  /** Calls \a func(k, d) for each diagonal \a k of the matrix that is not empty, the mirrored ones of a
   * self-adjoint matrix included. \a d is a row vector expression of that diagonal: its coefficient \a j is the
   * matrix coefficient at row \a j - min(k, 0) and column \a j + max(k, 0). The main diagonal of a self-adjoint
   * matrix is read as stored. */
  template <typename Func>
  void forEachDiagonal(Func&& func) const {
    for (Index k = -subs(); k <= supers(); ++k)
      if (diagonalLength(k) > 0) func(k, diagonal(k));
    EIGEN_IF_CONSTEXPR (IsSelfAdjoint) {
      eigen_assert(rows() == cols() && (supers() == 0 || subs() == 0));
      for (Index k = -subs(); k <= supers(); ++k)
        if (k != 0 && diagonalLength(k) > 0) func(-k, diagonal(k).conjugate());
    }
  }

  template <typename Dest>
  inline void evalTo(Dest& dst) const {
    dst.resize(rows(), cols());
    dst.setZero();
    forEachDiagonal([&dst](Index k, const auto& d) { dst.diagonal(k) = d.transpose(); });
  }

  // dst += *this and dst -= *this update the diagonals in place: O(size * bandwidth), no dense temporary.
  template <typename Dest>
  void addTo(Dest& dst) const {
    forEachDiagonal([&dst](Index k, const auto& d) { dst.diagonal(k) += d.transpose(); });
  }

  template <typename Dest>
  void subTo(Dest& dst) const {
    forEachDiagonal([&dst](Index k, const auto& d) { dst.diagonal(k) -= d.transpose(); });
  }

  DenseMatrixType toDenseMatrix() const {
    DenseMatrixType res(rows(), cols());
    evalTo(res);
    return res;
  }

  /** \returns the product with the dense matrix or vector \a rhs, a dense expression */
  template <typename OtherDerived>
  const Product<Derived, OtherDerived> operator*(const MatrixBase<OtherDerived>& rhs) const {
    return Product<Derived, OtherDerived>(derived(), rhs.derived());
  }

  /** \returns the product of the dense matrix or vector \a lhs and the band matrix \a rhs, a dense expression */
  template <typename OtherDerived>
  friend const Product<OtherDerived, Derived> operator*(const MatrixBase<OtherDerived>& lhs,
                                                        const BandMatrixBase& rhs) {
    return Product<OtherDerived, Derived>(lhs.derived(), rhs.derived());
  }

  /** \returns the band matrix with the permutation \a perm applied to its columns, a dense expression */
  template <typename PermutationDerived>
  const Product<Derived, PermutationDerived> operator*(const PermutationBase<PermutationDerived>& perm) const {
    return Product<Derived, PermutationDerived>(derived(), perm.derived());
  }

  /** \returns the band matrix \a band with the permutation \a perm applied to its rows, a dense expression */
  template <typename PermutationDerived>
  friend const Product<PermutationDerived, Derived> operator*(const PermutationBase<PermutationDerived>& perm,
                                                              const BandMatrixBase& band) {
    return Product<PermutationDerived, Derived>(perm.derived(), band.derived());
  }

  /** \returns the band matrix with the inverse permutation \a perm applied to its columns, a dense expression */
  template <typename PermutationDerived>
  const Product<Derived, Inverse<PermutationDerived>> operator*(
      const InverseImpl<PermutationDerived, PermutationStorage>& perm) const {
    return Product<Derived, Inverse<PermutationDerived>>(derived(), perm.derived());
  }

  /** \returns the band matrix \a band with the inverse permutation \a perm applied to its rows, a dense
   * expression */
  template <typename PermutationDerived>
  friend const Product<Inverse<PermutationDerived>, Derived> operator*(
      const InverseImpl<PermutationDerived, PermutationStorage>& perm, const BandMatrixBase& band) {
    return Product<Inverse<PermutationDerived>, Derived>(perm.derived(), band.derived());
  }

  /** \returns the product with the diagonal matrix \a rhs, a band matrix of the same bandwidths */
  template <typename DiagonalDerived>
  DiagonalProductType<DiagonalDerived> operator*(const DiagonalBase<DiagonalDerived>& rhs) const {
    EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(*this, rhs);
    return diagonalProduct<OnTheRight, DiagonalProductType<DiagonalDerived>>(rhs.derived());
  }

  /** \returns the product of the diagonal matrix \a lhs and the band matrix \a rhs, a band matrix of the same
   * bandwidths */
  template <typename DiagonalDerived>
  friend LeftDiagonalProductType<DiagonalDerived> operator*(const DiagonalBase<DiagonalDerived>& lhs,
                                                            const BandMatrixBase& rhs) {
    EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(lhs, rhs);
    return rhs.template diagonalProduct<OnTheLeft, LeftDiagonalProductType<DiagonalDerived>>(lhs.derived());
  }

  /** \returns the product with the band matrix \a other, a band matrix whose bandwidths are the sums of those of
   * the factors */
  template <typename OtherDerived>
  BandProductType<OtherDerived> operator*(const BandMatrixBase<OtherDerived>& other) const {
    EIGEN_INTERNAL_ASSERT_PRODUCT_SHAPE(*this, other);
    BandProductType<OtherDerived> res(rows(), other.cols(), fullSupers() + other.fullSupers(),
                                      fullSubs() + other.fullSubs());
    res.coeffs().setZero();
    forEachDiagonal([&res, &other](Index lhsIndex, const auto& lhsDiag) {
      other.forEachDiagonal([&res, &lhsDiag, lhsIndex](Index rhsIndex, const auto& rhsDiag) {
        // lhsDiag(j) is in column lhsCol + j and rhsDiag(j) in row rhsRow + j: multiply those that meet.
        const Index lhsCol = numext::maxi<Index>(0, lhsIndex);
        const Index rhsRow = numext::maxi<Index>(0, -rhsIndex);
        const Index first = numext::maxi(lhsCol, rhsRow);
        const Index size = numext::mini(lhsCol + lhsDiag.size(), rhsRow + rhsDiag.size()) - first;
        if (size <= 0) return;
        const Index index = lhsIndex + rhsIndex;
        const Index row = first - lhsIndex;
        res.diagonal(index).segment(row - numext::maxi<Index>(0, -index), size) +=
            lhsDiag.segment(first - lhsCol, size).cwiseProduct(rhsDiag.segment(first - rhsRow, size));
      });
    });
    return res;
  }

  /** \returns the sum with the band matrix \a other, a band matrix of the larger bandwidths */
  template <typename OtherDerived>
  BandSumType<OtherDerived> operator+(const BandMatrixBase<OtherDerived>& other) const {
    return bandSum(other.derived(), false);
  }

  /** \returns the difference with the band matrix \a other, a band matrix of the larger bandwidths */
  template <typename OtherDerived>
  BandSumType<OtherDerived> operator-(const BandMatrixBase<OtherDerived>& other) const {
    return bandSum(other.derived(), true);
  }

  // Sums with a dense matrix are evaluated: one copy of the dense operand, then O(size * bandwidth) updates of its
  // diagonals. A lazy coefficient-wise sum would test every coefficient of the result against the band.

  /** \returns the sum of the dense matrix \a lhs and the band matrix \a rhs, a plain dense matrix */
  template <typename OtherDerived>
  friend DenseSumType<OtherDerived> operator+(const MatrixBase<OtherDerived>& lhs, const BandMatrixBase& rhs) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(lhs, rhs);
    DenseSumType<OtherDerived> res(lhs.template cast<typename DenseSumType<OtherDerived>::Scalar>());
    rhs.addTo(res);
    return res;
  }

  /** \returns the sum of the band matrix \a lhs and the dense matrix \a rhs, a plain dense matrix */
  template <typename OtherDerived>
  friend DenseSumType<OtherDerived> operator+(const BandMatrixBase& lhs, const MatrixBase<OtherDerived>& rhs) {
    return rhs + lhs;
  }

  /** \returns the difference of the dense matrix \a lhs and the band matrix \a rhs, a plain dense matrix */
  template <typename OtherDerived>
  friend DenseSumType<OtherDerived> operator-(const MatrixBase<OtherDerived>& lhs, const BandMatrixBase& rhs) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(lhs, rhs);
    DenseSumType<OtherDerived> res(lhs.template cast<typename DenseSumType<OtherDerived>::Scalar>());
    rhs.subTo(res);
    return res;
  }

  /** \returns the difference of the band matrix \a lhs and the dense matrix \a rhs, a plain dense matrix */
  template <typename OtherDerived>
  friend DenseSumType<OtherDerived> operator-(const BandMatrixBase& lhs, const MatrixBase<OtherDerived>& rhs) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(lhs, rhs);
    DenseSumType<OtherDerived> res(-rhs.template cast<typename DenseSumType<OtherDerived>::Scalar>());
    lhs.addTo(res);
    return res;
  }

 protected:
  // (B * D)(i, j) = B(i, j) * D(j) and (D * B)(i, j) = D(i) * B(i, j): each diagonal of B times a segment of D, with
  // the factors in that order.
  template <int Side, typename ResultType, typename DiagonalDerived>
  ResultType diagonalProduct(const DiagonalDerived& diag) const {
    typename nested_eval<typename DiagonalDerived::DiagonalVectorType, Dynamic>::type diagVector(diag.diagonal());
    ResultType res(rows(), cols(), fullSupers(), fullSubs());
    forEachDiagonal([&res, &diagVector](Index k, const auto& d) {
      // d is a row; reshaped() reads the diagonal vector as a column whether it is stored as a row or a column.
      const auto scales =
          diagVector.reshaped().segment(numext::maxi<Index>(0, Side == OnTheRight ? k : -k), d.size()).transpose();
      band_diagonal_scale<Side>::run(res.diagonal(k), d, scales);
    });
    return res;
  }

  template <typename OtherDerived>
  BandSumType<OtherDerived> bandSum(const OtherDerived& other, bool subtract) const {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(*this, other);
    BandSumType<OtherDerived> res(rows(), cols(), numext::maxi(fullSupers(), other.fullSupers()),
                                  numext::maxi(fullSubs(), other.fullSubs()));
    res.coeffs().setZero();
    forEachDiagonal([&res](Index k, const auto& d) { res.diagonal(k) += d; });
    other.forEachDiagonal([&res, subtract](Index k, const auto& d) {
      if (subtract)
        res.diagonal(k) -= d;
      else
        res.diagonal(k) += d;
    });
    return res;
  }

  inline Index diagonalLength(Index i) const {
    return i < 0 ? (std::min)(cols(), rows() + i) : (std::min)(rows(), cols() - i);
  }
};

// Redundant out-of-class definitions are required pre-C++17 but deprecated since.
#if EIGEN_COMP_CXXVER < 17
template <typename Derived>
constexpr unsigned int BandMatrixBase<Derived>::Flags;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::CoeffReadCost;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::RowsAtCompileTime;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::ColsAtCompileTime;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::MaxRowsAtCompileTime;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::MaxColsAtCompileTime;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::Supers;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::Subs;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::Options;
template <typename Derived>
constexpr bool BandMatrixBase<Derived>::IsSelfAdjoint;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::FullSupers;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::FullSubs;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::DataRowsAtCompileTime;
template <typename Derived>
constexpr int BandMatrixBase<Derived>::SizeAtCompileTime;
template <typename Derived>
template <int Index>
constexpr bool BandMatrixBase<Derived>::DiagonalIntReturnType<Index>::ReturnOpposite;
template <typename Derived>
template <int Index>
constexpr bool BandMatrixBase<Derived>::DiagonalIntReturnType<Index>::Conjugate;
template <typename Derived>
template <int Index>
constexpr int BandMatrixBase<Derived>::DiagonalIntReturnType<Index>::ActualIndex;
template <typename Derived>
template <int Index>
constexpr int BandMatrixBase<Derived>::DiagonalIntReturnType<Index>::DiagonalSize;
#endif

/**
 * \class BandMatrix
 * \ingroup Core_Module
 *
 * \brief Represents a rectangular matrix with a banded storage
 *
 * \tparam Scalar_ Numeric type, i.e. float, double, int
 * \tparam Rows_ Number of rows, or \b Dynamic
 * \tparam Cols_ Number of columns, or \b Dynamic
 * \tparam Supers_ Number of super diagonal
 * \tparam Subs_ Number of sub diagonal
 * \tparam Options_ A combination of either \b #RowMajor or \b #ColMajor, and of \b #SelfAdjoint
 *                  The former controls \ref TopicStorageOrders "storage order", and defaults to
 *                  column-major. The latter controls whether the matrix represents a selfadjoint
 *                  matrix in which case either Supers of Subs have to be null.
 *
 * \sa class TridiagonalMatrix
 */

template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
struct traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>> {
  using Scalar = Scalar_;
  using StorageKind = Dense;
  using StorageIndex = Eigen::Index;
  static constexpr int CoeffReadCost = NumTraits<Scalar>::ReadCost;
  static constexpr int RowsAtCompileTime = Rows_;
  static constexpr int ColsAtCompileTime = Cols_;
  static constexpr int MaxRowsAtCompileTime = Rows_;
  static constexpr int MaxColsAtCompileTime = Cols_;
  // An expression holds the owning class by reference; BandMatrixWrapper is a view and is copied.
  static constexpr unsigned int Flags = LvalueBit | NestByRefBit;
  static constexpr int Supers = Supers_;
  static constexpr int Subs = Subs_;
  static constexpr int Options = Options_;
  static constexpr int DataRowsAtCompileTime = ((Supers != Dynamic) && (Subs != Dynamic)) ? 1 + Supers + Subs : Dynamic;
  // A coefficient matrix of one row or one column takes the storage order that Matrix requires for its shape.
  using CoefficientsType = typename make_proper_matrix_type<Scalar, DataRowsAtCompileTime, ColsAtCompileTime,
                                                            (Options & int(RowMajor)) ? RowMajor : ColMajor,
                                                            DataRowsAtCompileTime, ColsAtCompileTime>::type;
};

#if EIGEN_COMP_CXXVER < 17
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::CoeffReadCost;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::RowsAtCompileTime;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::ColsAtCompileTime;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::MaxRowsAtCompileTime;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::MaxColsAtCompileTime;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr unsigned int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::Flags;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::Supers;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::Subs;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::Options;
template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_>>::DataRowsAtCompileTime;
#endif

template <typename Scalar_, int Rows, int Cols, int Supers, int Subs, int Options>
class BandMatrix : public BandMatrixBase<BandMatrix<Scalar_, Rows, Cols, Supers, Subs, Options> > {
 public:
  using Scalar = typename internal::traits<BandMatrix>::Scalar;
  using StorageIndex = typename internal::traits<BandMatrix>::StorageIndex;
  using CoefficientsType = typename internal::traits<BandMatrix>::CoefficientsType;

  explicit inline BandMatrix(Index rows = Rows, Index cols = Cols, Index supers = Supers, Index subs = Subs)
      : m_coeffs(1 + supers + subs, cols), m_rows(rows), m_supers(supers), m_subs(subs) {}

  /** \returns the number of rows */
  constexpr Index rows() const { return m_rows.value(); }

  /** \returns the number of columns */
  constexpr Index cols() const { return m_coeffs.cols(); }

  /** \returns the number of super diagonals */
  constexpr Index supers() const { return m_supers.value(); }

  /** \returns the number of sub diagonals */
  constexpr Index subs() const { return m_subs.value(); }

  inline const CoefficientsType& coeffs() const { return m_coeffs; }
  inline CoefficientsType& coeffs() { return m_coeffs; }

 protected:
  CoefficientsType m_coeffs;
  internal::variable_if_dynamic<Index, Rows> m_rows;
  internal::variable_if_dynamic<Index, Supers> m_supers;
  internal::variable_if_dynamic<Index, Subs> m_subs;
};

template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
class BandMatrixWrapper;

template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
struct traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>> {
  using Scalar = typename CoefficientsType_::Scalar;
  using StorageKind = typename CoefficientsType_::StorageKind;
  using StorageIndex = typename CoefficientsType_::StorageIndex;
  static constexpr int CoeffReadCost = NumTraits<Scalar>::ReadCost;
  static constexpr int RowsAtCompileTime = Rows_;
  static constexpr int ColsAtCompileTime = Cols_;
  static constexpr int MaxRowsAtCompileTime = Rows_;
  static constexpr int MaxColsAtCompileTime = Cols_;
  static constexpr unsigned int Flags = LvalueBit;
  static constexpr int Supers = Supers_;
  static constexpr int Subs = Subs_;
  static constexpr int Options = Options_;
  static constexpr int DataRowsAtCompileTime = ((Supers != Dynamic) && (Subs != Dynamic)) ? 1 + Supers + Subs : Dynamic;
  using CoefficientsType = CoefficientsType_;
};

#if EIGEN_COMP_CXXVER < 17
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::CoeffReadCost;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::RowsAtCompileTime;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::ColsAtCompileTime;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int
    traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::MaxRowsAtCompileTime;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int
    traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::MaxColsAtCompileTime;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr unsigned int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::Flags;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::Supers;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::Subs;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::Options;
template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
constexpr int
    traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_>>::DataRowsAtCompileTime;
#endif

template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
class BandMatrixWrapper
    : public BandMatrixBase<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_> > {
 public:
  using Scalar = typename internal::traits<BandMatrixWrapper>::Scalar;
  using CoefficientsType = typename internal::traits<BandMatrixWrapper>::CoefficientsType;
  using StorageIndex = typename internal::traits<BandMatrixWrapper>::StorageIndex;

  explicit inline BandMatrixWrapper(const CoefficientsType& coeffs, Index rows = Rows_, Index cols = Cols_,
                                    Index supers = Supers_, Index subs = Subs_)
      : m_coeffs(coeffs), m_rows(rows), m_supers(supers), m_subs(subs) {
    EIGEN_UNUSED_VARIABLE(cols);
    // eigen_assert(coeffs.cols()==cols() && (supers()+subs()+1)==coeffs.rows());
  }

  /** \returns the number of rows */
  constexpr Index rows() const { return m_rows.value(); }

  /** \returns the number of columns */
  constexpr Index cols() const { return m_coeffs.cols(); }

  /** \returns the number of super diagonals */
  constexpr Index supers() const { return m_supers.value(); }

  /** \returns the number of sub diagonals */
  constexpr Index subs() const { return m_subs.value(); }

  inline const CoefficientsType& coeffs() const { return m_coeffs; }

 protected:
  const CoefficientsType& m_coeffs;
  internal::variable_if_dynamic<Index, Rows_> m_rows;
  internal::variable_if_dynamic<Index, Supers_> m_supers;
  internal::variable_if_dynamic<Index, Subs_> m_subs;
};

/**
 * \class TridiagonalMatrix
 * \ingroup Core_Module
 *
 * \brief Represents a tridiagonal matrix with a compact banded storage
 *
 * \tparam Scalar Numeric type, i.e. float, double, int
 * \tparam Size Number of rows and cols, or \b Dynamic
 * \tparam Options Can be 0 or \b SelfAdjoint
 *
 * \sa class BandMatrix
 */
template <typename Scalar, int Size, int Options>
class TridiagonalMatrix : public BandMatrix<Scalar, Size, Size, Options & SelfAdjoint ? 0 : 1, 1, Options | RowMajor> {
  using Base = BandMatrix<Scalar, Size, Size, Options & SelfAdjoint ? 0 : 1, 1, Options | RowMajor>;
  using StorageIndex = typename Base::StorageIndex;

 public:
  explicit TridiagonalMatrix(Index size = Size) : Base(size, size, Options & SelfAdjoint ? 0 : 1, 1) {}

  inline typename Base::template DiagonalIntReturnType<1>::Type super() { return Base::template diagonal<1>(); }
  inline const typename Base::template DiagonalIntReturnType<1>::ConstType super() const {
    return Base::template diagonal<1>();
  }
  inline typename Base::template DiagonalIntReturnType<-1>::Type sub() { return Base::template diagonal<-1>(); }
  inline const typename Base::template DiagonalIntReturnType<-1>::ConstType sub() const {
    return Base::template diagonal<-1>();
  }
};

template <typename Scalar_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
struct evaluator_traits<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_> >
    : public evaluator_traits_base<BandMatrix<Scalar_, Rows_, Cols_, Supers_, Subs_, Options_> > {
  using Shape = BandShape;
};

template <typename CoefficientsType_, int Rows_, int Cols_, int Supers_, int Subs_, int Options_>
struct evaluator_traits<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_> >
    : public evaluator_traits_base<BandMatrixWrapper<CoefficientsType_, Rows_, Cols_, Supers_, Subs_, Options_> > {
  using Shape = BandShape;
};

// Whether two expressions may occupy common memory: false only when both have direct access and their address
// ranges are disjoint.
template <typename A, typename B,
          bool DirectAccess = (int(traits<A>::Flags) & DirectAccessBit) && (int(traits<B>::Flags) & DirectAccessBit)>
struct band_storage_may_overlap {
  static bool run(const A&, const B&) { return true; }
};

template <typename A, typename B>
struct band_storage_may_overlap<A, B, true> {
  // Strides may be negative (Map, IndexedView with a negative step), so data() need not be the lowest address.
  template <typename Xpr>
  static void range(const Xpr& xpr, std::uintptr_t& begin, std::uintptr_t& end) {
    const Index innerSpan = (xpr.innerSize() - 1) * xpr.innerStride();
    const Index outerSpan = (xpr.outerSize() - 1) * xpr.outerStride();
    const Index first = numext::mini<Index>(0, innerSpan) + numext::mini<Index>(0, outerSpan);
    const Index last = numext::maxi<Index>(0, innerSpan) + numext::maxi<Index>(0, outerSpan);
    begin = reinterpret_cast<std::uintptr_t>(xpr.data() + first);
    end = reinterpret_cast<std::uintptr_t>(xpr.data() + last + 1);
  }

  static bool run(const A& a, const B& b) {
    if (a.size() == 0 || b.size() == 0) return false;
    std::uintptr_t aBegin, aEnd, bBegin, bEnd;
    range(a, aBegin, aEnd);
    range(b, bBegin, bEnd);
    return aBegin < bEnd && bBegin < aEnd;
  }
};

struct Band2Dense {};

template <>
struct AssignmentKind<DenseShape, BandShape> {
  using Kind = Band2Dense;
};

// Dense ?= band. Assignment resizes the destination; += and -= require matching sizes and update its diagonals in
// place. A destination that may share the band's storage, such as band.coeffs() itself, gets a dense copy of the band
// instead, since each diagonal update would overwrite coefficients that later ones read.
template <typename DstXprType, typename SrcXprType, typename Functor>
struct Assignment<DstXprType, SrcXprType, Functor, Band2Dense> {
  using DstScalar = typename DstXprType::Scalar;

  static void run(DstXprType& dst, const SrcXprType& src, const Functor& func) {
    if (band_storage_may_overlap<DstXprType, typename SrcXprType::CoefficientsType>::run(dst, src.coeffs())) {
      const typename SrcXprType::DenseMatrixType copy = src.toDenseMatrix();
      call_assignment_no_alias(dst, copy, func);
    } else {
      update(dst, src, func);
    }
  }

  template <typename SrcScalar>
  static void update(DstXprType& dst, const SrcXprType& src, const assign_op<DstScalar, SrcScalar>& func) {
    resize_if_allowed(dst, src, func);
    src.evalTo(dst);
  }

  template <typename SrcScalar>
  static void update(DstXprType& dst, const SrcXprType& src, const add_assign_op<DstScalar, SrcScalar>&) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(dst, src);
    src.addTo(dst);
  }

  template <typename SrcScalar>
  static void update(DstXprType& dst, const SrcXprType& src, const sub_assign_op<DstScalar, SrcScalar>&) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(dst, src);
    src.subTo(dst);
  }
};

// Band * dense: dst += alpha * lhs * rhs, one scaled block of rhs rows per diagonal of lhs.
//
// The unscaled products do not pass the unit scale that generic_product_impl_base would: it costs a multiplication
// per term and, for complex scalars, turns an infinite coefficient into (1, 0) * (inf, 0) = (inf, NaN).
template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, BandShape, DenseShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, BandShape, DenseShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.setZero();
    accumulate<1>(dst, lhs, rhs);
  }

  template <typename Dest>
  static void addTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    accumulate<1>(dst, lhs, rhs);
  }

  template <typename Dest>
  static void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    accumulate<-1>(dst, lhs, rhs);
  }

  // dst += Sign * lhs * rhs. dense_block_update instantiates only the operator of that sign: C++14 compiles both arms
  // of EIGEN_IF_CONSTEXPR, and bool has no subtraction. dst may be an Array, so the blocks are viewed as matrices.
  template <int Sign, typename Dest>
  static void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    typename nested_eval<Rhs, Dynamic>::type actualRhs(rhs);
    lhs.forEachDiagonal([&dst, &actualRhs](Index k, const auto& d) {
      dense_block_update<false, Sign>::run(dst.middleRows(numext::maxi<Index>(0, -k), d.size()).matrix(),
                                           d.asDiagonal() * actualRhs.middleRows(numext::maxi<Index>(0, k), d.size()));
    });
  }

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    // Each diagonal reads the dense operand again.
    typename nested_eval<Rhs, Dynamic>::type actualRhs(rhs);
    lhs.forEachDiagonal([&dst, &actualRhs, &alpha](Index k, const auto& d) {
      dst.middleRows(numext::maxi<Index>(0, -k), d.size()).matrix() +=
          (alpha * d).asDiagonal() * actualRhs.middleRows(numext::maxi<Index>(0, k), d.size());
    });
  }
};

// Dense * band: dst += alpha * lhs * rhs, one scaled block of lhs columns per diagonal of rhs. The unscaled products
// pass no scale, as for band * dense.
template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, DenseShape, BandShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, BandShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.setZero();
    accumulate<1>(dst, lhs, rhs);
  }

  template <typename Dest>
  static void addTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    accumulate<1>(dst, lhs, rhs);
  }

  template <typename Dest>
  static void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    accumulate<-1>(dst, lhs, rhs);
  }

  template <int Sign, typename Dest>
  static void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    typename nested_eval<Lhs, Dynamic>::type actualLhs(lhs);
    rhs.forEachDiagonal([&dst, &actualLhs](Index k, const auto& d) {
      dense_block_update<false, Sign>::run(dst.middleCols(numext::maxi<Index>(0, k), d.size()).matrix(),
                                           actualLhs.middleCols(numext::maxi<Index>(0, -k), d.size()) * d.asDiagonal());
    });
  }

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    typename nested_eval<Lhs, Dynamic>::type actualLhs(lhs);
    rhs.forEachDiagonal([&dst, &actualLhs, &alpha](Index k, const auto& d) {
      dst.middleCols(numext::maxi<Index>(0, k), d.size()).matrix() +=
          (alpha * actualLhs.middleCols(numext::maxi<Index>(0, -k), d.size())) * d.asDiagonal();
    });
  }
};

// Permutation * band and band * permutation: the result is dense. Row i of the band goes to row indices(i) of dst,
// and column i of dst comes from column indices(i) of the band; an inverse permutation swaps the two directions, as
// in indexed_matrix_update.
template <typename ExpressionType, int Side, bool Transposed>
struct permutation_matrix_product<ExpressionType, Side, Transposed, BandShape> {
  template <typename Dest, typename Indices, typename Func>
  static void accumulate(Dest& dst, const Indices& indices, const ExpressionType& band, const Func& func) {
    const Index before = Side == OnTheLeft ? band.fullSubs() : band.fullSupers();
    const Index after = Side == OnTheLeft ? band.fullSupers() : band.fullSubs();
    const Index innerSize = Side == OnTheLeft ? band.cols() : band.rows();
    for (Index i = 0; i < indices.size(); ++i) {
      const Index p = indices.coeff(i);
      const Index target = ((Side == OnTheLeft) ^ Transposed) ? p : i;
      const Index source = ((Side == OnTheRight) ^ Transposed) ? p : i;
      const Index end = numext::mini(innerSize, source + after + 1);
      for (Index j = numext::maxi<Index>(0, source - before); j < end; ++j) {
        EIGEN_IF_CONSTEXPR (Side == OnTheLeft)
          func.assignCoeff(dst.coeffRef(target, j), band.coeff(source, j));
        else
          func.assignCoeff(dst.coeffRef(j, target), band.coeff(j, source));
      }
    }
  }

  template <typename Dest, typename PermutationType>
  static void run(Dest& dst, const PermutationType& perm, const ExpressionType& band) {
    dst.setZero();
    accumulate(dst, perm.indices(), band, assign_op<typename Dest::Scalar, typename ExpressionType::Scalar>());
  }
};

template <typename Lhs, typename Rhs, typename Derived>
struct indexed_product_accumulation<Lhs, Rhs, Derived, BandShape>
    : indexed_product_accumulation<Lhs, Rhs, Derived, DenseShape> {};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_BANDMATRIX_H
