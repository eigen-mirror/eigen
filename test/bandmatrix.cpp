// This file is triangularView of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_RUNTIME_NO_MALLOC
#include "main.h"
#include "NonCommutativeScalar.h"

template <typename MatrixType>
void bandmatrix(const MatrixType& _m) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using DenseMatrixType = Matrix<Scalar, Dynamic, Dynamic>;

  Index rows = _m.rows();
  Index cols = _m.cols();
  Index supers = _m.supers();
  Index subs = _m.subs();

  MatrixType m(rows, cols, supers, subs);

  DenseMatrixType dm1(rows, cols);
  dm1.setZero();

  m.diagonal().setConstant(123);
  dm1.diagonal().setConstant(123);
  for (int i = 1; i <= m.supers(); ++i) {
    m.diagonal(i).setConstant(static_cast<RealScalar>(i));
    dm1.diagonal(i).setConstant(static_cast<RealScalar>(i));
  }
  for (int i = 1; i <= m.subs(); ++i) {
    m.diagonal(-i).setConstant(-static_cast<RealScalar>(i));
    dm1.diagonal(-i).setConstant(-static_cast<RealScalar>(i));
  }
  // std::cerr << m.m_data << "\n\n" << m.toDense() << "\n\n" << dm1 << "\n\n\n\n";
  VERIFY_IS_APPROX(dm1, m.toDenseMatrix());

  for (int i = 0; i < cols; ++i) {
    m.col(i).setConstant(static_cast<RealScalar>(i + 1));
    dm1.col(i).setConstant(static_cast<RealScalar>(i + 1));
  }
  Index d = (std::min)(rows, cols);
  Index a = std::max<Index>(0, cols - d - supers);
  Index b = std::max<Index>(0, rows - d - subs);
  if (a > 0) dm1.block(0, d + supers, rows, a).setZero();
  dm1.block(0, supers + 1, cols - supers - 1 - a, cols - supers - 1 - a).template triangularView<Upper>().setZero();
  dm1.block(subs + 1, 0, rows - subs - 1 - b, rows - subs - 1 - b).template triangularView<Lower>().setZero();
  if (b > 0) dm1.block(d + subs, 0, b, cols).setZero();
  // std::cerr << m.m_data << "\n\n" << m.toDense() << "\n\n" << dm1 << "\n\n";
  VERIFY_IS_APPROX(dm1, m.toDenseMatrix());
}

using Eigen::internal::BandMatrix;

template <int>
void bandmatrix_random_shape() {
  Index rows = internal::random<Index>(1, 10);
  Index cols = internal::random<Index>(1, 10);
  Index sups = internal::random<Index>(0, cols - 1);
  Index subs = internal::random<Index>(0, rows - 1);
  CALL_SUBTEST(bandmatrix(BandMatrix<float>(rows, cols, sups, subs)));
}

// diagonal<N>() of a const band matrix, and the sub and super diagonals of a const tridiagonal one.
template <int>
void bandmatrix_const_diagonals() {
  BandMatrix<double, Dynamic, Dynamic, 2, 1> band(6, 7, 2, 1);
  band.coeffs().setRandom();
  const BandMatrix<double, Dynamic, Dynamic, 2, 1>& constBand = band;
  VERIFY_IS_EQUAL(RowVectorXd(constBand.diagonal<2>()), RowVectorXd(band.diagonal(2)));
  VERIFY_IS_EQUAL(RowVectorXd(constBand.diagonal<-1>()), RowVectorXd(band.diagonal(-1)));

  BandMatrix<double, Dynamic, Dynamic, 1, 1, RowMajor> tri(5, 5);
  tri.coeffs().setRandom();
  const auto& constTri = tri;
  VERIFY_IS_EQUAL(RowVectorXd(constTri.diagonal<1>()), RowVectorXd(tri.diagonal(1)));
  VERIFY_IS_EQUAL(RowVectorXd(constTri.diagonal<-1>()), RowVectorXd(tri.diagonal(-1)));
}

// A self-adjoint tridiagonal matrix stores the subdiagonal only; its superdiagonal is the conjugate.
template <typename Scalar>
void bandmatrix_selfadjoint_diagonals() {
  using RowVector = Matrix<Scalar, 1, Dynamic>;
  BandMatrix<Scalar, Dynamic, Dynamic, 0, 1, int(SelfAdjoint) | int(RowMajor)> tri(5, 5);
  tri.coeffs().setRandom();
  const auto& constTri = tri;
  const RowVector sub = tri.diagonal(-1);
  VERIFY_IS_EQUAL(RowVector(tri.template diagonal<-1>()), sub);
  VERIFY_IS_EQUAL(RowVector(tri.template diagonal<1>()), RowVector(sub.conjugate()));
  VERIFY_IS_EQUAL(RowVector(constTri.template diagonal<1>()), RowVector(sub.conjugate()));
}

// Integer-valued random coefficients: every product and sum below is then exact, whatever the summation order.
template <typename MatrixType>
void setRandomIntegers(MatrixType& m) {
  m = RandomIntegerMatrix<MatrixType>(m.rows(), m.cols(), -9, 9);
}
template <typename Scalar>
Matrix<Scalar, Dynamic, Dynamic> randomIntegers(Index rows, Index cols) {
  return RandomIntegerMatrix<Matrix<Scalar, Dynamic, Dynamic>>(rows, cols, -9, 9);
}

// The dense matrix that a band matrix represents, read off the storage layout without any band accessor: the
// coefficient (i, j) is stored at coeffs()(supers + i - j, j), and a self-adjoint matrix mirrors the stored side.
template <typename BandType>
Matrix<typename BandType::Scalar, Dynamic, Dynamic> referenceDense(const BandType& band) {
  using Scalar = typename BandType::Scalar;
  const bool selfAdjoint = (int(BandType::Options) & int(SelfAdjoint)) != 0;
  const Index supers = band.supers(), subs = band.subs();
  Matrix<Scalar, Dynamic, Dynamic> ref = Matrix<Scalar, Dynamic, Dynamic>::Zero(band.rows(), band.cols());
  for (Index j = 0; j < band.cols(); ++j)
    for (Index i = 0; i < band.rows(); ++i) {
      if (j - i <= supers && i - j <= subs)
        ref(i, j) = band.coeffs()(supers + i - j, j);
      else if (selfAdjoint && i - j <= supers && j - i <= subs)
        ref(i, j) = numext::conj(band.coeffs()(supers + j - i, i));
    }
  return ref;
}

// Conversion to dense, and products and sums with dense matrices, diagonal matrices and permutations.
template <typename BandType>
void bandmatrix_composition(const BandType& band) {
  using Scalar = typename BandType::Scalar;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using RowVectorType = Matrix<Scalar, 1, Dynamic>;
  const Index rows = band.rows(), cols = band.cols();
  const DenseType ref = referenceDense(band);
  const Scalar s = randomIntegerValued<Scalar>(-9, 9);

  VERIFY_IS_EQUAL(band.toDenseMatrix(), ref);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(band.coeff(i, j), ref(i, j));

  const DenseType a = randomIntegers<Scalar>(rows, cols);
  DenseType res = band;
  VERIFY_IS_EQUAL(res, ref);
  res = a;
  res += band;
  VERIFY_IS_EQUAL(res, a + ref);
  res -= band;
  VERIFY_IS_EQUAL(res, a);
  // Assignment resizes the destination; += and -= require its size to match.
  DenseType larger = DenseType::Zero(rows + 1, cols + 2);
  VERIFY_RAISES_ASSERT(larger += band);
  VERIFY_RAISES_ASSERT(larger -= band);
  larger = band;
  VERIFY_IS_EQUAL(larger, ref);

  // Sums with a dense matrix are plain dense matrices.
  VERIFY((std::is_same<decltype(a + band), DenseType>::value));
  VERIFY_IS_EQUAL(a + band, a + ref);
  VERIFY_IS_EQUAL(band + a, ref + a);
  VERIFY_IS_EQUAL(a - band, a - ref);
  VERIFY_IS_EQUAL(band - a, ref - a);
  VERIFY_IS_EQUAL(s * a + band, s * a + ref);
  VERIFY_IS_EQUAL(band - a.conjugate(), ref - a.conjugate());

  // Band * dense and dense * band, for a vector and for a matrix.
  for (Index other : {Index(1), Index(3)}) {
    const DenseType x = randomIntegers<Scalar>(cols, other), y = randomIntegers<Scalar>(rows, other);
    VERIFY_IS_EQUAL(DenseType(band * x), ref * x);
    res = y;
    res += band * x;
    VERIFY_IS_EQUAL(res, y + ref * x);
    res -= band * x;
    VERIFY_IS_EQUAL(res, y);
    res.setConstant(Scalar(42));
    res.noalias() = band * x;
    VERIFY_IS_EQUAL(res, ref * x);
    res.noalias() += band * x;
    VERIFY_IS_EQUAL(res, Scalar(2) * (ref * x));
    res.noalias() -= s * (band * x);
    VERIFY_IS_EQUAL(res, (Scalar(2) - s) * (ref * x));
    VERIFY_IS_EQUAL(DenseType(band * (x + s * x)), ref * (x + s * x));
    VERIFY_IS_EQUAL(DenseType(y - band * x), y - ref * x);
    VERIFY_IS_EQUAL(DenseType((band * x).adjoint()), (ref * x).adjoint());

    const DenseType u = randomIntegers<Scalar>(other, rows), v = randomIntegers<Scalar>(other, cols);
    VERIFY_IS_EQUAL(DenseType(u * band), u * ref);
    res = v;
    res += u * band;
    VERIFY_IS_EQUAL(res, v + u * ref);
    res -= u * band;
    VERIFY_IS_EQUAL(res, v);
    res.setConstant(Scalar(42));
    res.noalias() = u * band;
    VERIFY_IS_EQUAL(res, u * ref);
    res.noalias() += s * (u * band);
    VERIFY_IS_EQUAL(res, (Scalar(1) + s) * (u * ref));
    VERIFY_IS_EQUAL(DenseType((u - s * u) * band), (u - s * u) * ref);
    VERIFY_IS_EQUAL(DenseType(v + u * band), v + u * ref);
  }
  {
    const VectorType x = randomIntegers<Scalar>(cols, 1);
    const RowVectorType u = randomIntegers<Scalar>(1, rows);
    VectorType y = band * x;
    VERIFY_IS_EQUAL(y, ref * x);
    RowVectorType v = u * band;
    VERIFY_IS_EQUAL(v, u * ref);
    // Row-major operands and a destination inside a larger matrix.
    const Matrix<Scalar, Dynamic, Dynamic, RowMajor> xr = randomIntegers<Scalar>(cols, 3);
    Matrix<Scalar, Dynamic, Dynamic, RowMajor> big =
        Matrix<Scalar, Dynamic, Dynamic, RowMajor>::Constant(rows + 2, 5, s);
    big.block(1, 1, rows, 3) = band * xr;
    Matrix<Scalar, Dynamic, Dynamic, RowMajor> bigRef =
        Matrix<Scalar, Dynamic, Dynamic, RowMajor>::Constant(rows + 2, 5, s);
    bigRef.block(1, 1, rows, 3) = ref * xr;
    VERIFY_IS_EQUAL(big, bigRef);
  }

  // Aliasing: the product is evaluated before it is assigned.
  if (rows == cols) {
    DenseType m = randomIntegers<Scalar>(rows, rows);
    const DenseType m0 = m;
    m = band * m;
    VERIFY_IS_EQUAL(m, ref * m0);
    m = m0;
    m = m * band;
    VERIFY_IS_EQUAL(m, m0 * ref);
    m = m0;
    m *= band;
    VERIFY_IS_EQUAL(m, m0 * ref);
    m = m0;
    m += band * m;
    VERIFY_IS_EQUAL(m, m0 + ref * m0);
    const VectorType x0 = randomIntegers<Scalar>(rows, 1);
    VectorType x = x0;
    x = band * x;
    VERIFY_IS_EQUAL(x, ref * x0);
  }

  // Products with a diagonal matrix are band matrices of the same bandwidths.
  {
    const VectorType left = randomIntegers<Scalar>(rows, 1), right = randomIntegers<Scalar>(cols, 1);
    const DiagonalMatrix<Scalar, Dynamic> leftDiag(left);
    const auto scaledRows = leftDiag * band;
    const auto scaledCols = band * right.asDiagonal();
    VERIFY_IS_EQUAL(scaledRows.supers(), band.fullSupers());
    VERIFY_IS_EQUAL(scaledRows.subs(), band.fullSubs());
    VERIFY_IS_EQUAL(scaledCols.supers(), band.fullSupers());
    VERIFY_IS_EQUAL(scaledCols.subs(), band.fullSubs());
    VERIFY_IS_EQUAL(scaledRows.toDenseMatrix(), DenseType(left.asDiagonal() * ref));
    VERIFY_IS_EQUAL(referenceDense(scaledRows), DenseType(left.asDiagonal() * ref));
    VERIFY_IS_EQUAL(scaledCols.toDenseMatrix(), DenseType(ref * right.asDiagonal()));
    VERIFY_IS_EQUAL((band * (s * right).asDiagonal()).toDenseMatrix(), DenseType(ref * (s * right).asDiagonal()));
    // A diagonal stored as a row vector.
    const RowVectorType leftRow = left.transpose(), rightRow = right.transpose();
    VERIFY_IS_EQUAL((leftRow.asDiagonal() * band).toDenseMatrix(), DenseType(left.asDiagonal() * ref));
    VERIFY_IS_EQUAL((band * rightRow.asDiagonal()).toDenseMatrix(), DenseType(ref * right.asDiagonal()));
    // The band result composes further.
    const DenseType x = randomIntegers<Scalar>(cols, 2);
    VERIFY_IS_EQUAL(DenseType((leftDiag * band) * x), left.asDiagonal() * (ref * x));
  }

  // Products with a permutation are dense.
  {
    PermutationMatrix<Dynamic> rowPerm(rows), colPerm(cols);
    randomPermutationVector(rowPerm.indices(), rows);
    randomPermutationVector(colPerm.indices(), cols);
    const DenseType rowPermDense = rowPerm.toDenseMatrix().template cast<Scalar>();
    const DenseType colPermDense = colPerm.toDenseMatrix().template cast<Scalar>();
    VERIFY_IS_EQUAL(DenseType(rowPerm * band), rowPermDense * ref);
    VERIFY_IS_EQUAL(DenseType(band * colPerm), ref * colPermDense);
    VERIFY_IS_EQUAL(DenseType(rowPerm.inverse() * band), rowPermDense.transpose() * ref);
    VERIFY_IS_EQUAL(DenseType(band * colPerm.inverse()), ref * colPermDense.transpose());
    VERIFY_IS_EQUAL(DenseType(rowPerm.transpose() * band), rowPermDense.transpose() * ref);
    VERIFY_IS_EQUAL(DenseType(band * colPerm.transpose()), ref * colPermDense.transpose());
    res = a;
    res += rowPerm * band;
    VERIFY_IS_EQUAL(res, a + rowPermDense * ref);
    res -= band * colPerm;
    VERIFY_IS_EQUAL(res, a + rowPermDense * ref - ref * colPermDense);
    res.noalias() = band * colPerm.inverse();
    VERIFY_IS_EQUAL(res, ref * colPermDense.transpose());
    res.noalias() -= rowPerm.inverse() * band;
    VERIFY_IS_EQUAL(res, ref * colPermDense.transpose() - rowPermDense.transpose() * ref);
    PermutationWrapper<const Matrix<int, Dynamic, 1>> wrapper(rowPerm.indices());
    VERIFY_IS_EQUAL(DenseType(wrapper * band), rowPermDense * ref);
  }

  // The kernels work in place: no dense copy of the band, and no temporary without aliasing.
  {
    const DenseType x = randomIntegers<Scalar>(cols, 2), u = randomIntegers<Scalar>(2, rows);
    DenseType y = randomIntegers<Scalar>(rows, 2), v = randomIntegers<Scalar>(2, cols);
    const DenseType y0 = y, v0 = v;
    PermutationMatrix<Dynamic> rowPerm(rows);
    randomPermutationVector(rowPerm.indices(), rows);
    res = a;
    internal::set_is_malloc_allowed(false);
    y.noalias() += band * x;
    v.noalias() -= u * band;
    res += band;
    res.noalias() += rowPerm * band;
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_EQUAL(y, y0 + ref * x);
    VERIFY_IS_EQUAL(v, v0 - u * ref);
    VERIFY_IS_EQUAL(res, a + ref + rowPerm.toDenseMatrix().template cast<Scalar>() * ref);
  }
}

// A square band matrix times a diagonal matrix made of its own main diagonal, a row vector expression.
template <typename BandType>
void bandmatrix_own_diagonal(const BandType& band) {
  using DenseType = Matrix<typename BandType::Scalar, Dynamic, Dynamic>;
  using RowVectorType = Matrix<typename BandType::Scalar, 1, Dynamic>;
  const DenseType ref = referenceDense(band);
  const RowVectorType mainDiagonal = band.diagonal();
  VERIFY_IS_EQUAL((band * band.diagonal().asDiagonal()).toDenseMatrix(), DenseType(ref * mainDiagonal.asDiagonal()));
  VERIFY_IS_EQUAL((band.diagonal().asDiagonal() * band).toDenseMatrix(), DenseType(mainDiagonal.asDiagonal() * ref));
}

// Sums and products of two band matrices are band matrices.
template <typename LhsType, typename RhsType>
void bandmatrix_band_sum(const LhsType& lhs, const RhsType& rhs) {
  using DenseType = Matrix<typename LhsType::Scalar, Dynamic, Dynamic>;
  const DenseType lhsRef = referenceDense(lhs), rhsRef = referenceDense(rhs);
  const auto sum = lhs + rhs;
  const auto difference = lhs - rhs;
  VERIFY_IS_EQUAL(sum.supers(), (std::max)(lhs.fullSupers(), rhs.fullSupers()));
  VERIFY_IS_EQUAL(sum.subs(), (std::max)(lhs.fullSubs(), rhs.fullSubs()));
  VERIFY_IS_EQUAL(referenceDense(sum), lhsRef + rhsRef);
  VERIFY_IS_EQUAL(referenceDense(difference), lhsRef - rhsRef);
  VERIFY_IS_EQUAL(referenceDense(lhs - lhs), DenseType::Zero(lhs.rows(), lhs.cols()));
}

template <typename LhsType, typename RhsType>
void bandmatrix_band_product(const LhsType& lhs, const RhsType& rhs) {
  using DenseType = Matrix<typename LhsType::Scalar, Dynamic, Dynamic>;
  const auto product = lhs * rhs;
  VERIFY_IS_EQUAL(product.rows(), lhs.rows());
  VERIFY_IS_EQUAL(product.cols(), rhs.cols());
  VERIFY_IS_EQUAL(product.supers(), lhs.fullSupers() + rhs.fullSupers());
  VERIFY_IS_EQUAL(product.subs(), lhs.fullSubs() + rhs.fullSubs());
  VERIFY_IS_EQUAL(referenceDense(product), DenseType(referenceDense(lhs) * referenceDense(rhs)));
}

template <typename Scalar>
void bandmatrix_composition_types() {
  using internal::BandMatrixWrapper;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;

  // Shapes: square, wide, tall, empty, a single coefficient, and more diagonals than the matrix has.
  const Index shapes[][4] = {{0, 0, 0, 0}, {0, 3, 1, 1}, {3, 0, 1, 1}, {1, 1, 0, 0}, {1, 1, 2, 3},  {1, 5, 2, 1},
                             {5, 1, 1, 2}, {6, 6, 0, 0}, {6, 6, 2, 0}, {6, 6, 0, 3}, {6, 6, 9, 8},  {4, 9, 3, 2},
                             {9, 4, 1, 5}, {7, 5, 6, 0}, {3, 8, 0, 4}, {8, 8, 1, 1}, {17, 13, 4, 2}};
  for (const auto& shape : shapes) {
    // All of the storage is random: the coefficients that lie outside of the matrix must be ignored.
    BandMatrix<Scalar> colMajor(shape[0], shape[1], shape[2], shape[3]);
    setRandomIntegers(colMajor.coeffs());
    CALL_SUBTEST(bandmatrix_composition(colMajor));
    BandMatrix<Scalar, Dynamic, Dynamic, Dynamic, Dynamic, RowMajor> rowMajor(shape[0], shape[1], shape[2], shape[3]);
    setRandomIntegers(rowMajor.coeffs());
    CALL_SUBTEST(bandmatrix_composition(rowMajor));

    const DenseType coeffs = randomIntegers<Scalar>(1 + shape[2] + shape[3], shape[1]);
    BandMatrixWrapper<DenseType, Dynamic, Dynamic, Dynamic, Dynamic, 0> wrapper(coeffs, shape[0], shape[1], shape[2],
                                                                                shape[3]);
    CALL_SUBTEST(bandmatrix_composition(wrapper));

    BandMatrix<Scalar> sameShape(shape[0], shape[1], shape[3], shape[2]);
    setRandomIntegers(sameShape.coeffs());
    CALL_SUBTEST(bandmatrix_band_sum(colMajor, sameShape));
    CALL_SUBTEST(bandmatrix_band_sum(rowMajor, wrapper));
    for (Index otherCols : {Index(0), Index(1), Index(5), Index(11)}) {
      BandMatrix<Scalar> other(shape[1], otherCols, shape[3], 1);
      setRandomIntegers(other.coeffs());
      CALL_SUBTEST(bandmatrix_band_product(colMajor, other));
      CALL_SUBTEST(bandmatrix_band_product(wrapper, other));
    }
  }

  for (Index size : {Index(0), Index(1), Index(2), Index(3), Index(8), Index(19)}) {
    BandMatrix<Scalar, Dynamic, Dynamic, 1, 1, RowMajor> tri(size, size);
    setRandomIntegers(tri.coeffs());
    CALL_SUBTEST(bandmatrix_composition(tri));
    BandMatrix<Scalar, Dynamic, Dynamic, 0, 1, int(SelfAdjoint) | int(RowMajor)> selfAdjointTri(size, size);
    setRandomIntegers(selfAdjointTri.coeffs());
    CALL_SUBTEST(bandmatrix_composition(selfAdjointTri));
    // Self-adjoint band matrices that store their lower and their upper side.
    BandMatrix<Scalar, Dynamic, Dynamic, 0, Dynamic, SelfAdjoint> lower(size, size, 0, 3);
    setRandomIntegers(lower.coeffs());
    CALL_SUBTEST(bandmatrix_composition(lower));
    BandMatrix<Scalar, Dynamic, Dynamic, Dynamic, 0, int(SelfAdjoint) | int(RowMajor)> upper(size, size, 2, 0);
    setRandomIntegers(upper.coeffs());
    CALL_SUBTEST(bandmatrix_composition(upper));
    CALL_SUBTEST(bandmatrix_own_diagonal(tri));
    CALL_SUBTEST(bandmatrix_own_diagonal(selfAdjointTri));
    CALL_SUBTEST(bandmatrix_own_diagonal(lower));
    CALL_SUBTEST(bandmatrix_own_diagonal(upper));

    CALL_SUBTEST(bandmatrix_band_sum(tri, selfAdjointTri));
    CALL_SUBTEST(bandmatrix_band_sum(lower, upper));
    CALL_SUBTEST(bandmatrix_band_sum(selfAdjointTri, selfAdjointTri));
    CALL_SUBTEST(bandmatrix_band_product(tri, selfAdjointTri));
    CALL_SUBTEST(bandmatrix_band_product(lower, tri));
    CALL_SUBTEST(bandmatrix_band_product(upper, upper));
  }
}

// Updates a 6 x 6 destination at buf.data() + dstOffset from a tridiagonal view of coeffs, which shares buf, and
// checks all of buf.
template <typename Buffer, typename Coeffs>
void bandmatrix_shared_strided_update(Buffer& buf, Index dstOffset, const Coeffs& coeffs) {
  using DenseType = Matrix<typename Buffer::Scalar, Dynamic, Dynamic>;
  STATIC_CHECK((int(internal::traits<Coeffs>::Flags) & DirectAccessBit) != 0);
  const internal::BandMatrixWrapper<Coeffs, Dynamic, Dynamic, Dynamic, Dynamic, 0> view(coeffs, 6, 6, 1, 1);
  Map<DenseType> dst(buf.data() + dstOffset, 6, 6);
  const Buffer buf0 = buf;
  const DenseType dst0 = dst, viewRef = referenceDense(view);
  const auto expected = [&](const DenseType& result) {
    Buffer res = buf0;
    Map<DenseType>(res.data() + dstOffset, 6, 6) = result;
    return res;
  };
  dst += view;
  VERIFY_IS_EQUAL(buf, expected(dst0 + viewRef));
  buf = buf0;
  dst -= view;
  VERIFY_IS_EQUAL(buf, expected(dst0 - viewRef));
  buf = buf0;
  dst = view;
  VERIFY_IS_EQUAL(buf, expected(viewRef));
  buf = buf0;
}

// A destination that shares storage with the band: the band is read in full before the destination is written.
template <typename Scalar>
void bandmatrix_shared_storage() {
  using internal::BandMatrixWrapper;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  // The coefficients of a 3 x 3 tridiagonal matrix form a 3 x 3 matrix.
  BandMatrix<Scalar> band(3, 3, 1, 1);
  setRandomIntegers(band.coeffs());
  const DenseType coeffs = band.coeffs(), ref = referenceDense(band);
  band.coeffs() += band;
  VERIFY_IS_EQUAL(band.coeffs(), coeffs + ref);
  band.coeffs() = coeffs;
  band.coeffs() -= band;
  VERIFY_IS_EQUAL(band.coeffs(), coeffs - ref);
  band.coeffs() = coeffs;
  band.coeffs() = band;
  VERIFY_IS_EQUAL(band.coeffs(), ref);

  // A view of the leading rows of the destination, which overlaps it in part.
  DenseType big = randomIntegers<Scalar>(6, 6);
  const DenseType big0 = big;
  using TopRows = decltype(big.topRows(3));
  const TopRows top = big.topRows(3);
  const BandMatrixWrapper<TopRows, Dynamic, Dynamic, Dynamic, Dynamic, 0> view(top, 6, 6, 1, 1);
  const DenseType viewRef = referenceDense(view);
  big += view;
  VERIFY_IS_EQUAL(big, big0 + viewRef);
  big = big0;
  big -= view;
  VERIFY_IS_EQUAL(big, big0 - viewRef);
  big = big0;
  big = view;
  VERIFY_IS_EQUAL(big, viewRef);

  // Coefficient views with negative strides. Each destination lies inside the coefficients' address range but
  // outside the range [data, data + innerSpan + outerSpan] that nonnegative strides would give.
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using ColMajorType = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  VectorType buf = randomIntegers<Scalar>(160, 1);
  // Column j of the coefficients starts at 150 - 30 j.
  const Map<ColMajorType, 0, OuterStride<>> backward(buf.data() + 150, 3, 6, OuterStride<>(-30));
  bandmatrix_shared_strided_update(buf, 60, backward);
  // Coefficient (i, j) at 2 - i + 6 j.
  const Map<ColMajorType, 0, Stride<Dynamic, Dynamic>> mixed(buf.data() + 2, 3, 6, Stride<Dynamic, Dynamic>(6, -1));
  bandmatrix_shared_strided_update(buf, 31, mixed);
  // Runtime steps: coefficient (i, j) at 152 - i - 30 j, then at 150 + i - 30 j.
  Map<ColMajorType> grid(buf.data(), 3, 51);
  const auto reversed = grid(seq(2, 0, -1), seq(50, 0, -10));
  bandmatrix_shared_strided_update(buf, 60, reversed);
  const auto reversedCols = grid(placeholders::all, seq(50, 0, -10));
  bandmatrix_shared_strided_update(buf, 60, reversedCols);
}

// Products without a scale multiply each stored coefficient once: an infinite coefficient times a finite one whose
// real and imaginary parts are both nonzero has infinite real and imaginary parts, as in the sum over the band, not the
// NaN that a unit scale (1, 0) * (inf, 0) = (inf, NaN) would introduce. The diagonals of a row-major band are
// contiguous, so its band * dense products take the packet path, whose complex multiplication does not recover
// infinities as std::complex's does.
template <int Options>
void bandmatrix_complex_infinity() {
  using Scalar = std::complex<double>;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  const double inf = std::numeric_limits<double>::infinity();
  BandMatrix<Scalar, Dynamic, Dynamic, Dynamic, Dynamic, Options> band(4, 4, 1, 1);
  band.coeffs().setConstant(Scalar(2, 3));
  const DenseType x = DenseType::Constant(4, 2, Scalar(1, 1)), u = DenseType::Constant(2, 4, Scalar(1, -1));
  DenseType xInf = x, uInf = u;
  xInf(1, 0) = Scalar(inf, 0);
  uInf(0, 1) = Scalar(inf, 0);
  // Sums over the stored coefficients only.
  const auto bandTimesDense = [&](const DenseType& lhs, const DenseType& rhs) {
    DenseType res = DenseType::Zero(lhs.rows(), rhs.cols());
    for (Index i = 0; i < lhs.rows(); ++i)
      for (Index j = 0; j < rhs.cols(); ++j)
        for (Index k = numext::maxi<Index>(0, i - 1); k <= numext::mini<Index>(lhs.cols() - 1, i + 1); ++k)
          res(i, j) += lhs(i, k) * rhs(k, j);
    return res;
  };
  const auto denseTimesBand = [&](const DenseType& lhs, const auto& rhs) {
    DenseType res = DenseType::Zero(lhs.rows(), rhs.cols());
    for (Index i = 0; i < lhs.rows(); ++i)
      for (Index j = 0; j < rhs.cols(); ++j)
        for (Index k = numext::maxi<Index>(0, j - 1); k <= numext::mini<Index>(rhs.rows() - 1, j + 1); ++k)
          res(i, j) += lhs(i, k) * rhs(k, j);
    return res;
  };
  // = calls evalTo; noalias() += and -= call addTo and subTo, which plain += and -= bypass through a temporary.
  const auto check = [](const auto& product, const DenseType& expected) {
    VERIFY((expected.array().real().isInf() || expected.array().imag().isInf()).any());
    VERIFY(!expected.hasNaN());
    DenseType res = product;
    VERIFY_IS_EQUAL(res, expected);
    res.setZero();
    res.noalias() += product;
    VERIFY_IS_EQUAL(res, expected);
    res.setZero();
    res.noalias() -= product;
    VERIFY_IS_EQUAL(res, DenseType(-expected));
  };
  const DenseType ref = referenceDense(band);
  check(band * xInf, bandTimesDense(ref, xInf));
  check(uInf * band, denseTimesBand(uInf, ref));

  // An infinite band coefficient.
  band.coeffs()(1, 2) = Scalar(inf, 0);
  const DenseType refInf = referenceDense(band);
  check(band * x, bandTimesDense(refInf, x));
  check(u * band, denseTimesBand(u, refInf));

  // A complex dense operand times a real band. Each term is complex * real, which scales both parts, while a unit
  // scale would give (1, 0) * (inf, 1) = (inf, NaN), which no later multiplication recovers, with or without
  // vectorization. Band * dense is not checked this way: its terms are real * complex, which MSVC's STL evaluates as
  // complex<T>(a) * b, so 2 * (inf, 1) = (inf, NaN).
  BandMatrix<double, Dynamic, Dynamic, Dynamic, Dynamic, Options> realBand(4, 4, 1, 1);
  realBand.coeffs().setConstant(2.0);
  DenseType uMixed = u;
  uMixed(0, 1) = Scalar(inf, 1);
  check(uMixed * realBand, denseTimesBand(uMixed, referenceDense(realBand)));
}

// bool has no subtraction, and C++14 compiles both arms of EIGEN_IF_CONSTEXPR: =, += and the products must not
// instantiate -=. For bool, a + b is a || b and a * b is a && b.
template <int>
void bandmatrix_bool_products() {
  using DenseType = Matrix<bool, Dynamic, Dynamic>;
  const auto randomBools = [](Index rows, Index cols) {
    DenseType m(rows, cols);
    for (Index j = 0; j < cols; ++j)
      for (Index i = 0; i < rows; ++i) m(i, j) = internal::random<int>(0, 1) != 0;
    return m;
  };
  const auto multiply = [](const DenseType& lhs, const DenseType& rhs) {
    DenseType res = DenseType::Zero(lhs.rows(), rhs.cols());
    for (Index i = 0; i < lhs.rows(); ++i)
      for (Index j = 0; j < rhs.cols(); ++j)
        for (Index k = 0; k < lhs.cols(); ++k) res(i, j) = res(i, j) || (lhs(i, k) && rhs(k, j));
    return res;
  };
  const auto equal = [](const DenseType& a, const DenseType& b) { return (a.array() == b.array()).all(); };
  BandMatrix<bool> band(5, 4, 1, 2);
  band.coeffs() = randomBools(band.coeffs().rows(), band.coeffs().cols());
  const DenseType ref = referenceDense(band), x = randomBools(4, 3), u = randomBools(2, 5);
  DenseType res = band * x;
  VERIFY(equal(res, multiply(ref, x)));
  res = randomBools(5, 3);
  DenseType expected = res;
  expected.array() = expected.array() || multiply(ref, x).array();
  res.noalias() += band * x;
  VERIFY(equal(res, expected));
  res = u * band;
  VERIFY(equal(res, multiply(u, ref)));
  res = randomBools(2, 4);
  expected = res;
  expected.array() = expected.array() || multiply(u, ref).array();
  res.noalias() += u * band;
  VERIFY(equal(res, expected));
}

// Constructing an Array passes it to the product kernel itself, which must not add a Matrix expression to it (#3227).
template <int>
void bandmatrix_array_destination() {
  BandMatrix<double> band(5, 4, 1, 2);
  setRandomIntegers(band.coeffs());
  const MatrixXd ref = referenceDense(band), x = randomIntegers<double>(4, 3), u = randomIntegers<double>(2, 5);
  const ArrayXXd bandTimesDense = band * x;
  VERIFY_IS_EQUAL(bandTimesDense.matrix(), ref * x);
  const ArrayXXd denseTimesBand = u * band;
  VERIFY_IS_EQUAL(denseTimesBand.matrix(), u * ref);
  ArrayXXd scaled = ArrayXXd::Zero(5, 3);
  internal::generic_product_impl<BandMatrix<double>, MatrixXd, BandShape, DenseShape, GemmProduct>::scaleAndAddTo(
      scaled, band, x, 2.0);
  VERIFY_IS_EQUAL(scaled.matrix(), MatrixXd(2.0 * (ref * x)));
  scaled = ArrayXXd::Zero(2, 4);
  internal::generic_product_impl<MatrixXd, BandMatrix<double>, DenseShape, BandShape, GemmProduct>::scaleAndAddTo(
      scaled, u, band, 2.0);
  VERIFY_IS_EQUAL(scaled.matrix(), MatrixXd(2.0 * (u * ref)));
}

// Diagonal products with scalar types whose product type depends on the operand order: C++14 instantiates only the
// order of the side taken.
template <int>
void bandmatrix_mixed_scalar_diagonal() {
  using Tag0 = noncommutative_scalar::TaggedScalar<0>;
  using Tag1 = noncommutative_scalar::TaggedScalar<1>;
  using Tag2 = noncommutative_scalar::TaggedScalar<2>;
  using Tag3 = noncommutative_scalar::TaggedScalar<3>;
  BandMatrix<Tag0, 4, 4, 1, 2> band;
  for (Index j = 0; j < 4; ++j)
    for (Index i = 0; i < 4; ++i) band.coeffs()(i, j) = Tag0(int(1 + i + 4 * j));
  Matrix<Tag1, 4, 1> d;
  for (Index i = 0; i < 4; ++i) d(i) = Tag1(int(2 + 3 * i));
  const auto right = band * d.asDiagonal();
  const auto left = d.asDiagonal() * band;
  VERIFY((std::is_same<std::remove_const_t<decltype(right)>, BandMatrix<Tag2, 4, 4, 1, 2>>::value));
  VERIFY((std::is_same<std::remove_const_t<decltype(left)>, BandMatrix<Tag3, 4, 4, 1, 2>>::value));
  for (Index j = 0; j < 4; ++j)
    for (Index i = 0; i < 4; ++i) {
      VERIFY_IS_EQUAL(right.coeff(i, j).value, band.coeff(i, j).value * d(j).value);
      VERIFY_IS_EQUAL(left.coeff(i, j).value, d(i).value * band.coeff(i, j).value);
    }
}

// A self-adjoint band matrix converts to the whole matrix, not only to its stored side.
template <typename Scalar>
void bandmatrix_selfadjoint_dense() {
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  BandMatrix<Scalar, Dynamic, Dynamic, 0, 1, int(SelfAdjoint) | int(RowMajor)> tri(5, 5);
  setRandomIntegers(tri.coeffs());
  const DenseType dense = tri.toDenseMatrix();
  VERIFY_IS_EQUAL(dense.diagonal(-1).transpose(), DenseType(tri.template diagonal<-1>()));
  VERIFY_IS_EQUAL(dense.diagonal(1).transpose(), DenseType(tri.template diagonal<1>()));
  VERIFY_IS_EQUAL(dense.diagonal(1), dense.diagonal(-1).conjugate());
}

// Products keep the operand order for a scalar whose multiplication does not commute.
template <int>
void bandmatrix_noncommutative() {
  using Q = noncommutative_scalar::Quaternion;
  using DenseType = Matrix<Q, Dynamic, Dynamic>;
  using VectorType = Matrix<Q, Dynamic, 1>;
  const auto randomQ = []() {
    return Q(internal::random<int>(-3, 3), internal::random<int>(-3, 3), internal::random<int>(-3, 3),
             internal::random<int>(-3, 3));
  };
  const auto randomDense = [&randomQ](Index rows, Index cols) {
    DenseType m(rows, cols);
    for (Index j = 0; j < cols; ++j)
      for (Index i = 0; i < rows; ++i) m(i, j) = randomQ();
    return m;
  };
  const auto multiply = [](const DenseType& lhs, const DenseType& rhs) {
    DenseType res = DenseType::Zero(lhs.rows(), rhs.cols());
    for (Index i = 0; i < lhs.rows(); ++i)
      for (Index j = 0; j < rhs.cols(); ++j)
        for (Index k = 0; k < lhs.cols(); ++k) res(i, j) += lhs(i, k) * rhs(k, j);
    return res;
  };
  const auto scaled = [](const Q& alpha, const DenseType& m) {
    DenseType res = m;
    for (Index j = 0; j < m.cols(); ++j)
      for (Index i = 0; i < m.rows(); ++i) res(i, j) = alpha * m(i, j);
    return res;
  };
  const auto equal = [](const DenseType& a, const DenseType& b) { return (a.array() == b.array()).all(); };

  const Index shapes[][4] = {{6, 6, 2, 1}, {5, 8, 1, 2}, {8, 5, 3, 0}, {7, 7, 0, 3}, {4, 9, 6, 7}};
  for (const auto& shape : shapes) {
    BandMatrix<Q> band(shape[0], shape[1], shape[2], shape[3]);
    band.coeffs() = randomDense(band.coeffs().rows(), band.coeffs().cols());
    const Index rows = band.rows(), cols = band.cols();
    const DenseType ref = referenceDense(band);

    // Diagonal * band scales the rows from the left, band * diagonal the columns from the right.
    const VectorType left = randomDense(rows, 1), right = randomDense(cols, 1);
    DenseType scaledRows = ref, scaledCols = ref, scaledBoth = ref;
    for (Index j = 0; j < cols; ++j)
      for (Index i = 0; i < rows; ++i) {
        scaledRows(i, j) = left(i) * ref(i, j);
        scaledCols(i, j) = ref(i, j) * right(j);
        scaledBoth(i, j) = left(i) * ref(i, j) * right(j);
      }
    VERIFY(equal(referenceDense(left.asDiagonal() * band), scaledRows));
    VERIFY(equal(referenceDense(band * right.asDiagonal()), scaledCols));
    VERIFY(equal(referenceDense((left.asDiagonal() * band) * right.asDiagonal()), scaledBoth));
    VERIFY(equal(referenceDense(left.asDiagonal() * (band * right.asDiagonal())), scaledBoth));

    // Band * band and sums of band matrices.
    BandMatrix<Q> afterBand(cols, 4, 2, 1), beforeBand(3, rows, 1, 2);
    afterBand.coeffs() = randomDense(afterBand.coeffs().rows(), afterBand.coeffs().cols());
    beforeBand.coeffs() = randomDense(beforeBand.coeffs().rows(), beforeBand.coeffs().cols());
    VERIFY(equal(referenceDense(band * afterBand), multiply(ref, referenceDense(afterBand))));
    VERIFY(equal(referenceDense(beforeBand * band), multiply(referenceDense(beforeBand), ref)));
    BandMatrix<Q> same(rows, cols, 1, 2);
    same.coeffs() = randomDense(same.coeffs().rows(), same.coeffs().cols());
    const DenseType sameRef = referenceDense(same);
    VERIFY(equal(referenceDense(band + same), DenseType(ref + sameRef)));
    VERIFY(equal(referenceDense(band - same), DenseType(ref - sameRef)));

    // Band * dense and dense * band, also scaled and accumulated.
    const Q alpha(1, -2, 3, 1);
    const DenseType x = randomDense(cols, 3), u = randomDense(2, rows), a = randomDense(rows, cols);
    DenseType res = band * x;
    VERIFY(equal(res, multiply(ref, x)));
    res = u * band;
    VERIFY(equal(res, multiply(u, ref)));
    res = DenseType::Zero(rows, 3);
    res.noalias() += alpha * (band * x);
    VERIFY(equal(res, scaled(alpha, multiply(ref, x))));
    // The kernels apply a scale passed to them from the left: dst += alpha * lhs * rhs.
    res = DenseType::Zero(rows, 3);
    internal::generic_product_impl<BandMatrix<Q>, DenseType, BandShape, DenseShape, GemmProduct>::scaleAndAddTo(
        res, band, x, alpha);
    VERIFY(equal(res, scaled(alpha, multiply(ref, x))));
    res = DenseType::Zero(2, cols);
    internal::generic_product_impl<DenseType, BandMatrix<Q>, DenseShape, BandShape, GemmProduct>::scaleAndAddTo(
        res, u, band, alpha);
    VERIFY(equal(res, scaled(alpha, multiply(u, ref))));
    res = DenseType::Zero(2, cols);
    res.noalias() += alpha * (u * band);
    VERIFY(equal(res, scaled(alpha, multiply(u, ref))));
    res = DenseType::Zero(2, cols);
    res.noalias() -= alpha * (u * band);
    VERIFY(equal(res, -scaled(alpha, multiply(u, ref))));
    VERIFY(equal(a + band, DenseType(a + ref)));
    VERIFY(equal(band - a, DenseType(ref - a)));
  }
}

// Fixed sizes and fixed bandwidths, and operands of another scalar type.
template <int>
void bandmatrix_composition_fixed() {
  BandMatrix<double, 4, 6, 2, 1> band;
  setRandomIntegers(band.coeffs());
  CALL_SUBTEST(bandmatrix_composition(band));
  const Matrix<double, 4, 6> ref = referenceDense(band);
  const Matrix<double, 6, 1> x = randomIntegers<double>(6, 1);
  const Matrix<double, 3, 4> u = randomIntegers<double>(3, 4);
  const Matrix<double, 4, 1> y = band * x;
  VERIFY_IS_EQUAL(y, ref * x);
  const Matrix<double, 3, 6> v = u * band;
  VERIFY_IS_EQUAL(v, u * ref);
  const Matrix<double, 4, 6> a = randomIntegers<double>(4, 6);
  VERIFY((std::is_same<decltype(a - band), Matrix<double, 4, 6>>::value));
  VERIFY_IS_EQUAL(a - band, a - ref);
  VERIFY((std::is_same<decltype(band * x.asDiagonal()), BandMatrix<double, 4, 6, 2, 1>>::value));

  // Coefficient matrices of one column or one row, whatever the storage order of the band.
  BandMatrix<double, 3, 3, 1, 1, RowMajor> rowMajor;
  setRandomIntegers(rowMajor.coeffs());
  BandMatrix<double, 3, 1, 0, 1> column;
  setRandomIntegers(column.coeffs());
  CALL_SUBTEST(bandmatrix_band_product(rowMajor, column));
  VERIFY((std::is_same<decltype(rowMajor * column), BandMatrix<double, 3, 1, 1, 2, RowMajor>>::value));
  BandMatrix<double, 4, 4, 0, 0> diagonalOnly;
  setRandomIntegers(diagonalOnly.coeffs());
  CALL_SUBTEST(bandmatrix_composition(diagonalOnly));
  CALL_SUBTEST(bandmatrix_own_diagonal(diagonalOnly));

  BandMatrix<double, 5, 5, 1, 1, RowMajor> tri;
  setRandomIntegers(tri.coeffs());
  CALL_SUBTEST(bandmatrix_composition(tri));
  CALL_SUBTEST(bandmatrix_own_diagonal(tri));
  BandMatrix<std::complex<double>, 5, 5, 0, 1, int(SelfAdjoint) | int(RowMajor)> selfAdjointTri;
  setRandomIntegers(selfAdjointTri.coeffs());
  CALL_SUBTEST(bandmatrix_composition(selfAdjointTri));
  VERIFY((std::is_same<decltype(selfAdjointTri * selfAdjointTri),
                       BandMatrix<std::complex<double>, 5, 5, 2, 2, RowMajor>>::value));
  VERIFY((std::is_same<decltype(tri + tri), BandMatrix<double, 5, 5, 1, 1, RowMajor>>::value));

  // A real band matrix and complex operands.
  const MatrixXcd xc = randomIntegers<std::complex<double>>(5, 2);
  const MatrixXd triRef = referenceDense(tri);
  VERIFY_IS_EQUAL(MatrixXcd(tri * xc), triRef * xc);
  VERIFY_IS_EQUAL(MatrixXcd(xc.transpose() * tri), xc.transpose() * triRef);
  const MatrixXcd ac = randomIntegers<std::complex<double>>(5, 5);
  VERIFY_IS_EQUAL(ac + tri, ac + triRef);
  VERIFY_IS_EQUAL(tri - ac, triRef - ac);
  VERIFY_IS_EQUAL(referenceDense(tri * xc.col(0).asDiagonal()), MatrixXcd(triRef * xc.col(0).asDiagonal()));
  VERIFY_IS_EQUAL(referenceDense(tri + selfAdjointTri), triRef + referenceDense(selfAdjointTri));
  VERIFY_IS_EQUAL(referenceDense(selfAdjointTri * tri), MatrixXcd(referenceDense(selfAdjointTri) * triRef));
}

template <typename BandType>
struct BandBaseProtectedProbe : BandType {
  static void check(int expectedDataRows, int expectedSize) {
    STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandBaseProtectedProbe::DataRowsAtCompileTime)>, int>::value));
    STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandBaseProtectedProbe::SizeAtCompileTime)>, int>::value));
    VERIFY_IS_EQUAL(BandBaseProtectedProbe::DataRowsAtCompileTime, expectedDataRows);
    VERIFY_IS_EQUAL(BandBaseProtectedProbe::SizeAtCompileTime, expectedSize);
  }
};

// Compile-time traits in BandMatrix.h are typed static constexpr constants rather than unnamed enums (avoiding
// Clang header-modules ODR mismatches) and have C++14-safe out-of-class definitions when ODR-used.
template <int>
void bandmatrix_compile_time_traits() {
  using Band = BandMatrix<std::complex<double>, 5, 5, 0, 2, SelfAdjoint>;
  using BandTraits = internal::traits<Band>;
  using DiagRet = typename Band::template DiagonalIntReturnType<1>;
  using RectBand = BandMatrix<double, 4, 6, 2, 1>;
  using Wrapper = internal::BandMatrixWrapper<MatrixXd, 4, 6, 1, 2, 0>;
  using WrapperTraits = internal::traits<Wrapper>;

  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::Flags)>, unsigned int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::CoeffReadCost)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::RowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::ColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::MaxRowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::MaxColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::Supers)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::Subs)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::Options)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::IsSelfAdjoint)>, bool>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::FullSupers)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(Band::FullSubs)>, int>::value));

  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(DiagRet::ReturnOpposite)>, bool>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(DiagRet::Conjugate)>, bool>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(DiagRet::ActualIndex)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(DiagRet::DiagonalSize)>, int>::value));

  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::Flags)>, unsigned int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::CoeffReadCost)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::RowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::ColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::MaxRowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::MaxColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::Supers)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::Subs)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::Options)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(BandTraits::DataRowsAtCompileTime)>, int>::value));

  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::Flags)>, unsigned int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::CoeffReadCost)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::RowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::ColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::MaxRowsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::MaxColsAtCompileTime)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::Supers)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::Subs)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::Options)>, int>::value));
  STATIC_CHECK((std::is_same<std::remove_cv_t<decltype(WrapperTraits::DataRowsAtCompileTime)>, int>::value));

  VERIFY_IS_EQUAL(Band::Flags, LvalueBit | NestByRefBit);
  VERIFY_IS_EQUAL(Band::CoeffReadCost, int(NumTraits<std::complex<double>>::ReadCost));
  VERIFY_IS_EQUAL(Band::RowsAtCompileTime, 5);
  VERIFY_IS_EQUAL(Band::ColsAtCompileTime, 5);
  VERIFY_IS_EQUAL(Band::MaxRowsAtCompileTime, 5);
  VERIFY_IS_EQUAL(Band::MaxColsAtCompileTime, 5);
  VERIFY_IS_EQUAL(Band::Supers, 0);
  VERIFY_IS_EQUAL(Band::Subs, 2);
  VERIFY_IS_EQUAL(Band::Options, int(SelfAdjoint));
  VERIFY_IS_EQUAL(Band::IsSelfAdjoint, true);
  VERIFY_IS_EQUAL(Band::FullSupers, 2);
  VERIFY_IS_EQUAL(Band::FullSubs, 2);

  VERIFY_IS_EQUAL(DiagRet::ReturnOpposite, true);
  VERIFY_IS_EQUAL(DiagRet::Conjugate, true);
  VERIFY_IS_EQUAL(DiagRet::ActualIndex, -1);
  VERIFY_IS_EQUAL(DiagRet::DiagonalSize, 4);

  VERIFY_IS_EQUAL(BandTraits::Flags, LvalueBit | NestByRefBit);
  VERIFY_IS_EQUAL(BandTraits::CoeffReadCost, int(NumTraits<std::complex<double>>::ReadCost));
  VERIFY_IS_EQUAL(BandTraits::RowsAtCompileTime, 5);
  VERIFY_IS_EQUAL(BandTraits::ColsAtCompileTime, 5);
  VERIFY_IS_EQUAL(BandTraits::MaxRowsAtCompileTime, 5);
  VERIFY_IS_EQUAL(BandTraits::MaxColsAtCompileTime, 5);
  VERIFY_IS_EQUAL(BandTraits::Supers, 0);
  VERIFY_IS_EQUAL(BandTraits::Subs, 2);
  VERIFY_IS_EQUAL(BandTraits::Options, int(SelfAdjoint));
  VERIFY_IS_EQUAL(BandTraits::DataRowsAtCompileTime, 3);

  VERIFY_IS_EQUAL(WrapperTraits::Flags, LvalueBit);
  VERIFY_IS_EQUAL(WrapperTraits::CoeffReadCost, int(NumTraits<double>::ReadCost));
  VERIFY_IS_EQUAL(WrapperTraits::RowsAtCompileTime, 4);
  VERIFY_IS_EQUAL(WrapperTraits::ColsAtCompileTime, 6);
  VERIFY_IS_EQUAL(WrapperTraits::MaxRowsAtCompileTime, 4);
  VERIFY_IS_EQUAL(WrapperTraits::MaxColsAtCompileTime, 6);
  VERIFY_IS_EQUAL(WrapperTraits::Supers, 1);
  VERIFY_IS_EQUAL(WrapperTraits::Subs, 2);
  VERIFY_IS_EQUAL(WrapperTraits::Options, 0);
  VERIFY_IS_EQUAL(WrapperTraits::DataRowsAtCompileTime, 4);

  BandBaseProtectedProbe<Band>::check(3, 5);
  BandBaseProtectedProbe<RectBand>::check(4, 4);
}

EIGEN_DECLARE_TEST(bandmatrix) {
  CALL_SUBTEST_1(bandmatrix_compile_time_traits<0>());
  CALL_SUBTEST_1(bandmatrix_const_diagonals<0>());
  CALL_SUBTEST_1(bandmatrix_selfadjoint_diagonals<double>());
  CALL_SUBTEST_1(bandmatrix_selfadjoint_diagonals<std::complex<double>>());
  CALL_SUBTEST_1(bandmatrix_selfadjoint_dense<double>());
  CALL_SUBTEST_1(bandmatrix_selfadjoint_dense<std::complex<double>>());
  for (int i = 0; i < 10 * g_repeat; i++) CALL_SUBTEST_1(bandmatrix_random_shape<0>());
  CALL_SUBTEST_2(bandmatrix_composition_fixed<0>());
  CALL_SUBTEST_5(bandmatrix_noncommutative<0>());
  CALL_SUBTEST_5(bandmatrix_mixed_scalar_diagonal<0>());
  CALL_SUBTEST_5(bandmatrix_bool_products<0>());
  CALL_SUBTEST_5(bandmatrix_array_destination<0>());
  CALL_SUBTEST_6(bandmatrix_shared_storage<double>());
  CALL_SUBTEST_6(bandmatrix_shared_storage<std::complex<double>>());
  CALL_SUBTEST_6(bandmatrix_complex_infinity<ColMajor>());
  CALL_SUBTEST_6(bandmatrix_complex_infinity<RowMajor>());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_3(bandmatrix_composition_types<float>());
    CALL_SUBTEST_4(bandmatrix_composition_types<std::complex<double>>());
  }
}
