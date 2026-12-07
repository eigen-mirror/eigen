// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define TEST_ENABLE_TEMPORARY_TRACKING

#include "main.h"
#include <Eigen/Core>
#include <cstdint>

using namespace std;
template <typename MatrixType>
void permutationmatrices(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  enum { Rows = MatrixType::RowsAtCompileTime, Cols = MatrixType::ColsAtCompileTime, Options = MatrixType::Options };
  using LeftPermutationType = PermutationMatrix<Rows>;
  using LeftTranspositionsType = Transpositions<Rows>;
  using LeftPermutationVectorType = Matrix<int, Rows, 1>;
  using MapLeftPerm = Map<LeftPermutationType>;
  using RightPermutationType = PermutationMatrix<Cols>;
  using RightTranspositionsType = Transpositions<Cols>;
  using RightPermutationVectorType = Matrix<int, Cols, 1>;
  using MapRightPerm = Map<RightPermutationType>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m_original = MatrixType::Random(rows, cols);
  LeftPermutationVectorType lv;
  randomPermutationVector(lv, rows);
  LeftPermutationType lp(lv);
  RightPermutationVectorType rv;
  randomPermutationVector(rv, cols);
  RightPermutationType rp(rv);
  LeftTranspositionsType lt(lv);
  RightTranspositionsType rt(rv);
  MatrixType m_permuted = MatrixType::Random(rows, cols);

  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = lp * m_original * rp,
                          1);  // 1 temp for sub expression "lp * m_original"

  for (int i = 0; i < rows; i++)
    for (int j = 0; j < cols; j++) VERIFY_IS_APPROX(m_permuted(lv(i), j), m_original(i, rv(j)));

  Matrix<Scalar, Rows, Rows> lm(lp);
  Matrix<Scalar, Cols, Cols> rm(rp);

  VERIFY_IS_APPROX(m_permuted, lm * m_original * rm);

  m_permuted = m_original;
  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = lp * m_permuted * rp, 1);
  VERIFY_IS_APPROX(m_permuted, lm * m_original * rm);

  LeftPermutationType lpi;
  lpi = lp.inverse();
  VERIFY_IS_APPROX(lpi * m_permuted, lp.inverse() * m_permuted);

  VERIFY_IS_APPROX(lp.inverse() * m_permuted * rp.inverse(), m_original);
  VERIFY_IS_APPROX(lv.asPermutation().inverse() * m_permuted * rv.asPermutation().inverse(), m_original);
  VERIFY_IS_APPROX(
      MapLeftPerm(lv.data(), lv.size()).inverse() * m_permuted * MapRightPerm(rv.data(), rv.size()).inverse(),
      m_original);

  VERIFY((lp * lp.inverse()).toDenseMatrix().isIdentity());
  VERIFY((lv.asPermutation() * lv.asPermutation().inverse()).toDenseMatrix().isIdentity());
  VERIFY(
      (MapLeftPerm(lv.data(), lv.size()) * MapLeftPerm(lv.data(), lv.size()).inverse()).toDenseMatrix().isIdentity());

  LeftPermutationVectorType lv2;
  randomPermutationVector(lv2, rows);
  LeftPermutationType lp2(lv2);
  Matrix<Scalar, Rows, Rows> lm2(lp2);
  VERIFY_IS_APPROX((lp * lp2).toDenseMatrix().template cast<Scalar>(), lm * lm2);
  VERIFY_IS_APPROX((lv.asPermutation() * lv2.asPermutation()).toDenseMatrix().template cast<Scalar>(), lm * lm2);
  VERIFY_IS_APPROX(
      (MapLeftPerm(lv.data(), lv.size()) * MapLeftPerm(lv2.data(), lv2.size())).toDenseMatrix().template cast<Scalar>(),
      lm * lm2);

  LeftPermutationType identityp;
  identityp.setIdentity(rows);
  VERIFY_IS_APPROX(m_original, identityp * m_original);

  // check inplace permutations
  m_permuted = m_original;
  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = lp.inverse() * m_permuted, 1);  // 1 temp to allocate the mask
  VERIFY_IS_APPROX(m_permuted, lp.inverse() * m_original);

  m_permuted = m_original;
  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = m_permuted * rp.inverse(), 1);  // 1 temp to allocate the mask
  VERIFY_IS_APPROX(m_permuted, m_original * rp.inverse());

  m_permuted = m_original;
  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = lp * m_permuted, 1);  // 1 temp to allocate the mask
  VERIFY_IS_APPROX(m_permuted, lp * m_original);

  m_permuted = m_original;
  VERIFY_EVALUATION_COUNT(m_permuted.noalias() = m_permuted * rp, 1);  // 1 temp to allocate the mask
  VERIFY_IS_APPROX(m_permuted, m_original * rp);

  if (rows > 1 && cols > 1) {
    lp2 = lp;
    Index i = internal::random<Index>(0, rows - 1);
    Index j;
    do j = internal::random<Index>(0, rows - 1);
    while (j == i);
    lp2.applyTranspositionOnTheLeft(i, j);
    lm = lp;
    lm.row(i).swap(lm.row(j));
    VERIFY_IS_APPROX(lm, lp2.toDenseMatrix().template cast<Scalar>());

    RightPermutationType rp2 = rp;
    i = internal::random<Index>(0, cols - 1);
    do j = internal::random<Index>(0, cols - 1);
    while (j == i);
    rp2.applyTranspositionOnTheRight(i, j);
    rm = rp;
    rm.col(i).swap(rm.col(j));
    VERIFY_IS_APPROX(rm, rp2.toDenseMatrix().template cast<Scalar>());
  }

  {
    // simple compilation check
    Matrix<Scalar, Cols, Cols> A = rp;
    Matrix<Scalar, Cols, Cols> B = rp.transpose();
    VERIFY_IS_APPROX(A, B.transpose());
  }

  // A permutation matrix is real and orthogonal: P^H = P^T = P^-1.
  {
    using LeftPermutationDense = typename LeftPermutationType::DenseMatrixType;
    VERIFY_IS_EQUAL(LeftPermutationDense(lp.adjoint().toDenseMatrix()),
                    LeftPermutationDense(lp.toDenseMatrix().adjoint()));
    VERIFY_IS_APPROX(lp.adjoint() * m_permuted, lp.inverse() * m_permuted);
    VERIFY_IS_APPROX(m_permuted * rp.adjoint(), m_permuted * rp.inverse());
    VERIFY((lp * lp.adjoint()).toDenseMatrix().isIdentity());
    VERIFY_IS_APPROX(lv.asPermutation().adjoint() * m_permuted, lv.asPermutation().inverse() * m_permuted);
    VERIFY_IS_APPROX(MapLeftPerm(lv.data(), lv.size()).adjoint() * m_permuted, lp.inverse() * m_permuted);
  }

  m_permuted = m_original;
  lp = lt;
  rp = rt;
  VERIFY_EVALUATION_COUNT(m_permuted = lt * m_permuted * rt, 1);
  VERIFY_IS_APPROX(m_permuted, lp * m_original * rp.transpose());

  VERIFY_IS_APPROX(lt.inverse() * m_permuted * rt.inverse(), m_original);

  // Check inplace transpositions
  m_permuted = m_original;
  VERIFY_IS_APPROX(m_permuted = lt * m_permuted, lp * m_original);
  m_permuted = m_original;
  VERIFY_IS_APPROX(m_permuted = lt.inverse() * m_permuted, lp.inverse() * m_original);
  m_permuted = m_original;
  VERIFY_IS_APPROX(m_permuted = m_permuted * rt, m_original * rt);
  m_permuted = m_original;
  VERIFY_IS_APPROX(m_permuted = m_permuted * rt.inverse(), m_original * rt.inverse());

  // Transpositions represent a real permutation: T^H = T^T = T^-1. With lp = lt and rp = rt as above,
  // lt * M = lp * M and M * rt = M * rp^T.
  VERIFY_IS_APPROX(lt.adjoint() * m_original, lp.inverse() * m_original);
  VERIFY_IS_APPROX(m_original * rt.adjoint(), m_original * rp);
  m_permuted = m_original;
  VERIFY_IS_APPROX(m_permuted = lt.adjoint() * m_permuted, lp.inverse() * m_original);

  // Accumulating permutation and transposition products without aliasing.
  const MatrixType m_base = MatrixType::Random(rows, cols);
  lm = lp;
  rm = rp;
  m_permuted = m_base;
  m_permuted.noalias() += lp * m_original;
  VERIFY_IS_APPROX(m_permuted, m_base + lm * m_original);
  m_permuted = m_base;
  m_permuted.noalias() -= m_original * rp.inverse();
  VERIFY_IS_APPROX(m_permuted, m_base - m_original * rm.transpose());
  m_permuted = m_base;
  m_permuted.noalias() += Scalar(2) * (m_original * rp);
  VERIFY_IS_APPROX(m_permuted, m_base + Scalar(2) * (m_original * rm));
  m_permuted = m_base;
  m_permuted.noalias() -= lt * m_original;
  VERIFY_IS_APPROX(m_permuted, m_base - lm * m_original);
  m_permuted = m_base;
  m_permuted.noalias() += m_original * rt.transpose();
  VERIFY_IS_APPROX(m_permuted, m_base + m_original * rm);
}

template <typename T>
void bug890() {
  using MatrixType = Matrix<T, Dynamic, Dynamic>;
  using VectorType = Matrix<T, Dynamic, 1>;
  using S = Stride<Dynamic, Dynamic>;
  using MapType = Map<MatrixType, Aligned, S>;
  using Perm = PermutationMatrix<Dynamic>;

  VectorType v1(2), v2(2), op(4), rhs(2);
  v1 << 666, 667;
  op << 1, 0, 0, 1;
  rhs << 42, 42;

  Perm P(2);
  P.indices() << 1, 0;

  MapType(v1.data(), 2, 1, S(1, 1)) = P * MapType(rhs.data(), 2, 1, S(1, 1));
  VERIFY_IS_APPROX(v1, (P * rhs).eval());

  MapType(v1.data(), 2, 1, S(1, 1)) = P.inverse() * MapType(rhs.data(), 2, 1, S(1, 1));
  VERIFY_IS_APPROX(v1, (P.inverse() * rhs).eval());
}

void test_aliasing() {
  // Bug #2869.
  auto P = Eigen::PermutationMatrix<4>{Eigen::Vector4i{0, 2, 3, 1}};
  {
    Eigen::Vector<float, 5> z = {0.0f, 1.1f, 2.2f, 3.3f, 4.4f};
    Eigen::Vector<float, 5> expected = z;
    z.tail<4>() = P * z.head<4>();
    expected.tail<4>() = (P * expected.head<4>()).eval();
    VERIFY_IS_APPROX(z, expected);
  }

  {
    // Obfuscate the aliasing in the RHS expression.
    Eigen::Vector4f a = {1.1f, 2.2f, 3.3f, 4.4f};
    Eigen::Vector4f expected = P * (a + Eigen::Vector4f::Zero()).cwiseSqrt();
    a = P * (a + Eigen::Vector4f::Zero()).cwiseSqrt();
    VERIFY_IS_APPROX(a, expected);
  }
}

template <typename PermutationType, typename OtherPermutationType = PermutationType>
void permutation_inverse_product(Index size) {
  PermutationType lhs(size), result(size);
  OtherPermutationType rhs(size);
  randomPermutationVector(lhs.indices(), size);
  randomPermutationVector(rhs.indices(), size);
  const MatrixXi lhsDense = lhs.toDenseMatrix().template cast<int>();
  const MatrixXi rhsDense = rhs.toDenseMatrix().template cast<int>();
  const MatrixXi expected = lhsDense * rhsDense.transpose();
  result = lhs * rhs.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result = lhs * rhs.transpose();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result = lhs.indices().asPermutation() * rhs.indices().asPermutation().inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result = Map<PermutationType>(lhs.indices().data(), size) *
           Map<OtherPermutationType>(rhs.indices().data(), size).inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  using OtherStorageIndex = typename OtherPermutationType::StorageIndex;
  Matrix<OtherStorageIndex, Dynamic, 1> storage(2 * size);
  Map<Matrix<OtherStorageIndex, Dynamic, 1>, 0, InnerStride<2>> strided(storage.data(), size);
  strided = rhs.indices();
  result = lhs * strided.asPermutation().inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result = lhs;
  result = result * rhs.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result.indices() = rhs.indices().template cast<typename PermutationType::StorageIndex>();
  result = lhs * result.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == expected);
  result = lhs;
  result = result * result.inverse();
  VERIFY(result.toDenseMatrix().isIdentity());
  result = lhs.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == lhsDense.transpose());
  result = lhs;
  result = result.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == lhsDense.transpose());
  const OtherPermutationType inverse = strided.asPermutation().inverse();
  VERIFY(inverse.toDenseMatrix().template cast<int>() == rhsDense.transpose());

  // P^-1 * Q^-1 is a plain permutation of the left factor's type, for every kind of permutation expression.
  const MatrixXi inverseProduct = lhsDense.transpose() * rhsDense.transpose();
  STATIC_CHECK(
      (std::is_same<decltype(lhs.inverse() * rhs.inverse()), typename PermutationType::PlainPermutationType>::value));
  result = lhs.inverse() * rhs.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == inverseProduct);
  result = lhs.transpose() * rhs.adjoint();
  VERIFY(result.toDenseMatrix().template cast<int>() == inverseProduct);
  result = lhs.indices().asPermutation().inverse() * strided.asPermutation().inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == inverseProduct);
  result = Map<PermutationType>(lhs.indices().data(), size).inverse() *
           Map<OtherPermutationType>(rhs.indices().data(), size).inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == inverseProduct);
  result = lhs;
  result = result.inverse() * rhs.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == inverseProduct);
  result = lhs;
  result = result.inverse() * result.inverse();
  VERIFY(result.toDenseMatrix().template cast<int>() == MatrixXi(lhsDense.transpose() * lhsDense.transpose()));
  result = lhs.inverse() * lhs.inverse().eval().inverse();
  VERIFY(result.toDenseMatrix().isIdentity());
}

template <typename PermutationType>
void permutation_left_transposition(Index size) {
  PermutationType original(size);
  randomPermutationVector(original.indices(), size);
  const MatrixXi dense = original.toDenseMatrix().template cast<int>();
  PermutationType result(size);
  MatrixXi expected(size, size);
  for (Index i = 0; i < size; ++i) {
    for (Index j = 0; j < size; ++j) {
      result = original;
      expected = dense;
      expected.row(i).swap(expected.row(j));
      VERIFY(&result.applyTranspositionOnTheLeft(i, j) == &result);
      VERIFY(result.toDenseMatrix().template cast<int>() == expected);
    }
  }
}

// Sums with a dense or diagonal matrix are lazy: the permutation is read as a 0/1 matrix of the other
// operand's scalar type, so no temporary is formed and the results are bit-exact.
template <typename Scalar, int Size>
void permutation_dense_sums(Index size) {
  using PermutationType = PermutationMatrix<Size>;
  using MatrixType = Matrix<Scalar, Size, Size>;
  using VectorType = Matrix<Scalar, Size, 1>;

  Matrix<int, Size, 1> indices;
  randomPermutationVector(indices, size);
  const PermutationType perm(indices);
  const MatrixType permDense = perm.toDenseMatrix().template cast<Scalar>();
  const MatrixType a = MatrixType::Random(size, size);
  const DiagonalMatrix<Scalar, Size> diag(VectorType::Random(size));
  const MatrixType diagDense = diag.toDenseMatrix();

  MatrixType result(size, size);
  VERIFY_EVALUATION_COUNT(result.noalias() = a + perm, 0);
  VERIFY_IS_EQUAL(result, MatrixType(a + permDense));
  VERIFY_EVALUATION_COUNT(result.noalias() = perm - a, 0);
  VERIFY_IS_EQUAL(result, MatrixType(permDense - a));
  result = perm + a;
  VERIFY_IS_EQUAL(result, MatrixType(permDense + a));
  result = a - indices.asPermutation();
  VERIFY_IS_EQUAL(result, MatrixType(a - permDense));
  result = diag + perm;
  VERIFY_IS_EQUAL(result, MatrixType(diagDense + permDense));
  result = perm - diag;
  VERIFY_IS_EQUAL(result, MatrixType(permDense - diagDense));
  result = perm + diag.diagonal().asDiagonal();
  VERIFY_IS_EQUAL(result, MatrixType(permDense + diagDense));
  result = diag - Map<PermutationType>(indices.data(), size);
  VERIFY_IS_EQUAL(result, MatrixType(diagDense - permDense));
  result = a + perm + diag;
  VERIFY_IS_EQUAL(result, MatrixType(a + permDense + diagDense));
  VERIFY_IS_APPROX((a + perm) * a, (a + permDense) * a);

  // Direct assignment writes each column around its one: compound assignment, the negated forms,
  // self-assignment, and a product operand on either side.
  MatrixType expected = a;
  result = a;
  result += a + perm;
  expected += a + permDense;
  VERIFY_IS_EQUAL(result, expected);
  result -= perm - diag;
  expected -= permDense - diagDense;
  VERIFY_IS_EQUAL(result, expected);
  result -= a - perm;
  expected -= a - permDense;
  VERIFY_IS_EQUAL(result, expected);
  result = a;
  result = perm - result;
  VERIFY_IS_EQUAL(result, MatrixType(permDense - a));
  VERIFY_IS_APPROX(result = a * a + perm, MatrixType(a * a + permDense));
  VERIFY_IS_APPROX(result = perm + a * a, MatrixType(permDense + a * a));
  VERIFY_IS_APPROX(result = perm - a * a, MatrixType(permDense - a * a));
  VERIFY_IS_APPROX(result = a * a - perm, MatrixType(a * a - permDense));

  // The inverse (transpose) of a permutation sums the same way.
  const MatrixType permInverseDense = permDense.transpose();
  VERIFY_EVALUATION_COUNT(result.noalias() = a + perm.inverse(), 0);
  VERIFY_IS_EQUAL(result, MatrixType(a + permInverseDense));
  result = perm.transpose() - a;
  VERIFY_IS_EQUAL(result, MatrixType(permInverseDense - a));
  result = perm.inverse() + diag;
  VERIFY_IS_EQUAL(result, MatrixType(permInverseDense + diagDense));
  result = diag - perm.inverse();
  VERIFY_IS_EQUAL(result, MatrixType(diagDense - permInverseDense));
  result = a;
  result += perm.inverse() + a;
  VERIFY_IS_EQUAL(result, MatrixType(a + permInverseDense + a));
  VERIFY_IS_APPROX(result = perm.inverse() - a * a, MatrixType(permInverseDense - a * a));
  VERIFY_IS_APPROX((a - perm.inverse()) * a, (a - permInverseDense) * a);

  // The result is the coefficient-wise one, bit for bit. With dst scaled by 1024, dst + a drops low bits of a,
  // so += and -= must add the exact sum at each one; and a diagonal taken from the destination is read before
  // it is overwritten.
  const MatrixType dst0 = Scalar(1024) * MatrixType::Random(size, size);
  const MatrixType dst0Diagonal = dst0.diagonal().asDiagonal();
  result = dst0;
  expected = dst0;
  result += a + perm;
  expected += a + permDense;
  VERIFY_IS_EQUAL(result, expected);
  result -= perm - a;
  expected -= permDense - a;
  VERIFY_IS_EQUAL(result, expected);
  result += diag - perm;
  expected += diagDense - permDense;
  VERIFY_IS_EQUAL(result, expected);
  result = dst0;
  result = result.diagonal().asDiagonal() - perm;
  VERIFY_IS_EQUAL(result, MatrixType(dst0Diagonal - permDense));
  result = dst0;
  result = perm + result.diagonal().asDiagonal();
  VERIFY_IS_EQUAL(result, MatrixType(permDense + dst0Diagonal));

  // A row-major destination has the ones of the inverse along its rows.
  using RowMajorMatrixType = Matrix<Scalar, Size, Size, RowMajor>;
  RowMajorMatrixType rowResult = dst0, rowExpected = dst0;
  rowResult += a + perm.inverse();
  rowExpected += a + permInverseDense;
  VERIFY_IS_EQUAL(rowResult, rowExpected);
  rowResult -= perm.transpose() - diag;
  rowExpected -= permInverseDense - diagDense;
  VERIFY_IS_EQUAL(rowResult, rowExpected);
  rowResult = perm.transpose() - a;
  VERIFY_IS_EQUAL(rowResult, RowMajorMatrixType(permInverseDense - a));
  rowResult = dst0;
  rowResult = rowResult.diagonal().asDiagonal() + perm.inverse();
  VERIFY_IS_EQUAL(rowResult, RowMajorMatrixType(dst0Diagonal + permInverseDense));
  rowResult = a + perm;
  VERIFY_IS_EQUAL(rowResult, RowMajorMatrixType(a + permDense));
}

// m += P and m -= P update the n coefficients where the permutation has its ones, for any destination scalar.
// The dense reference adds the same 0/1 values, so the results are bit-exact.
template <typename Scalar, int Size, int Options>
void permutation_dense_compound_assignment(Index size) {
  using PermutationType = PermutationMatrix<Size>;
  using MatrixType = Matrix<Scalar, Size, Size, Options>;
  using DynamicMatrixType = Matrix<Scalar, Dynamic, Dynamic, Options>;

  Matrix<int, Size, 1> indices(size);
  randomPermutationVector(indices, size);
  const PermutationType perm(indices);
  const MatrixType permDense = perm.toDenseMatrix().template cast<Scalar>();
  const MatrixType a = MatrixType::Random(size, size);

  MatrixType result = a, expected = a;
  VERIFY_EVALUATION_COUNT(result += perm, 0);
  expected += permDense;
  VERIFY_IS_EQUAL(result, expected);
  VERIFY_EVALUATION_COUNT(result -= perm.inverse(), 0);
  expected -= permDense.transpose();
  VERIFY_IS_EQUAL(result, expected);
  result -= indices.asPermutation();
  expected -= permDense;
  VERIFY_IS_EQUAL(result, expected);
  result += Map<PermutationType>(indices.data(), size).transpose();
  expected += permDense.transpose();
  VERIFY_IS_EQUAL(result, expected);
  VERIFY(&(result += perm) == &result);
  VERIFY(&(result -= perm) == &result);

  // Destinations that are expressions: a block, and views without direct access.
  DynamicMatrixType big = DynamicMatrixType::Random(size + 2, size + 3);
  DynamicMatrixType bigExpected = big;
  big.block(1, 2, size, size) += perm;
  bigExpected.block(1, 2, size, size) += permDense;
  VERIFY_IS_EQUAL(big, bigExpected);
  big.bottomRightCorner(size, size) -= perm.inverse();
  bigExpected.bottomRightCorner(size, size) -= permDense.transpose();
  VERIFY_IS_EQUAL(big, bigExpected);
  big.block(1, 2, size, size).transpose() += perm;
  bigExpected.block(1, 2, size, size) += permDense.transpose();
  VERIFY_IS_EQUAL(big, bigExpected);
  big.topLeftCorner(size, size).reverse() -= perm.inverse();
  bigExpected.topLeftCorner(size, size) -= permDense.transpose().reverse();
  VERIFY_IS_EQUAL(big, bigExpected);

  // += and -= never resize: a destination of another size is an error and stays untouched.
  DynamicMatrixType larger = DynamicMatrixType::Zero(size + 1, size + 1);
  VERIFY_RAISES_ASSERT(larger += perm);
  VERIFY_RAISES_ASSERT(larger -= perm.inverse());
  VERIFY_IS_EQUAL(larger, DynamicMatrixType(DynamicMatrixType::Zero(size + 1, size + 1)));
  // Plain assignment still resizes.
  larger = perm;
  VERIFY_IS_EQUAL(larger, DynamicMatrixType(permDense));
  larger.resize(size + 1, size + 1);
  larger = perm.inverse();
  VERIFY_IS_EQUAL(larger, DynamicMatrixType(permDense.transpose()));
}

// Operands for which a two-pass assignment (other operand, then the ones) differs from the coefficient-wise sum.
void permutation_dense_sum_assignment_regressions() {
  // dst + (a + 1) = 0 for dst = -2^53 and a = 2^53, (dst + a) + 1 = 1.
  Matrix<double, 1, 1> dst, a;
  dst << -std::ldexp(1.0, 53);
  a << std::ldexp(1.0, 53);
  PermutationMatrix<1> identity;
  identity.setIdentity();
  dst += a + identity;
  VERIFY_IS_EQUAL(dst(0, 0), 0.0);
  // dst + (a + 1) is defined for dst = INT_MIN and a = -1, dst + a is not.
  Matrix<int, 1, 1> r, ai;
  r << NumTraits<int>::lowest();
  ai << -1;
  r += ai + identity;
  VERIFY_IS_EQUAL(r(0, 0), NumTraits<int>::lowest());
  // bool has no negation or subtraction, so a sum must not instantiate them.
  Matrix<int, 3, 1> indices;
  indices << 2, 0, 1;
  const PermutationMatrix<3> perm(indices);
  const Matrix<bool, 3, 3> b = Matrix<bool, 3, 3>::Identity();
  const Matrix<bool, 3, 3> expected = b.array() || perm.toDenseMatrix().cast<bool>().array();
  Matrix<bool, 3, 3> bs = b + perm;
  VERIFY((bs.array() == expected.array()).all());
  bs = perm + b;
  VERIFY((bs.array() == expected.array()).all());
}

void permutation_inverse_product_temporaries() {
  PermutationMatrix<Dynamic> lhs(17), rhs(17), result(17);
  randomPermutationVector(lhs.indices(), lhs.size());
  randomPermutationVector(rhs.indices(), rhs.size());
  VERIFY_EVALUATION_COUNT(result = lhs * rhs.inverse(), 1);
  const MatrixXi expected = lhs.toDenseMatrix() * rhs.toDenseMatrix().transpose();
  VERIFY(result.toDenseMatrix() == expected);
  PermutationMatrix<Dynamic> mismatched(18);
  mismatched.setIdentity();
  VERIFY_RAISES_ASSERT(lhs * mismatched.inverse());
  PermutationMatrix<Dynamic> empty(0);
  VERIFY_EVALUATION_COUNT(result = empty * empty.inverse(), 0);
  VERIFY_IS_EQUAL(result.size(), 0);

  // P^-1 * Q^-1 allocates only its result and checks the sizes, as the other products do.
  result.resize(17);
  VERIFY_EVALUATION_COUNT(result = lhs.inverse() * rhs.inverse(), 1);
  VERIFY(result.toDenseMatrix() == MatrixXi(lhs.toDenseMatrix().transpose() * rhs.toDenseMatrix().transpose()));
  VERIFY_RAISES_ASSERT(lhs.inverse() * mismatched.inverse());
  VERIFY_RAISES_ASSERT(mismatched.inverse() * lhs.inverse());
  VERIFY_EVALUATION_COUNT(result = empty.inverse() * empty.inverse(), 0);
  VERIFY_IS_EQUAL(result.size(), 0);
}

// A size n fits StorageIndex when n - 1 does, because only the indices 0 ... n - 1 are stored. Every owning
// construction path and resize() apply the same bound.
void permutation_size_exceeds_storage_index() {
  using PermutationType = PermutationMatrix<Dynamic, Dynamic, std::int8_t>;
  using TranspositionsType = Transpositions<Dynamic, Dynamic, std::int8_t>;
  PermutationType perm(128);
  perm.setIdentity();
  VERIFY_IS_EQUAL(perm.indices().coeff(127), std::int8_t(127));
  perm.applyTranspositionOnTheRight(0, 127);
  VERIFY((perm * perm.inverse()).toDenseMatrix().isIdentity());
  VERIFY_RAISES_ASSERT(PermutationType tooLarge(129));
  VERIFY_RAISES_ASSERT(perm.resize(129));
  VERIFY_RAISES_ASSERT(perm.setIdentity(300));
  VERIFY_IS_EQUAL(perm.size(), 128);
  PermutationMatrix<Dynamic> wide(300);
  wide.setIdentity();
  VERIFY_RAISES_ASSERT(PermutationType narrowed(wide.inverse()));
  PermutationMatrix<200, 200, std::int8_t> fixedSize;
  VERIFY_RAISES_ASSERT(fixedSize.setIdentity());

  // The indices constructor accepts the identity 0 ... 127 and rejects 129 entries, as the size constructor does.
  Matrix<std::int8_t, Dynamic, 1> ids128 = perm.indices();
  PermutationType fromIndices(ids128);
  VERIFY_IS_EQUAL(fromIndices.size(), 128);
  VERIFY_RAISES_ASSERT(PermutationType bad(Matrix<std::int8_t, Dynamic, 1>(129)));

  TranspositionsType tr(128);
  tr.setIdentity();
  VERIFY_IS_EQUAL(tr.coeff(127), std::int8_t(127));
  VERIFY_RAISES_ASSERT(TranspositionsType tooLarge(129));
  VERIFY_RAISES_ASSERT(tr.resize(129));
  VERIFY_IS_EQUAL(tr.size(), 128);
  TranspositionsType trFromIndices(tr.indices());
  VERIFY_IS_EQUAL(trFromIndices.size(), 128);
  VERIFY_RAISES_ASSERT(TranspositionsType bad(Matrix<std::int8_t, Dynamic, 1>(129)));
  Transpositions<Dynamic> wideTr(300);
  wideTr.setIdentity();
  VERIFY_RAISES_ASSERT(perm = wideTr);
  VERIFY_IS_EQUAL(perm.size(), 128);

  // The bound is that of StorageIndex, also where StorageIndex is unsigned or as wide as Index.
  PermutationMatrix<Dynamic, Dynamic, std::uint8_t> unsignedPerm(256);
  VERIFY_RAISES_ASSERT(unsignedPerm.resize(257));
  PermutationMatrix<Dynamic, Dynamic, std::uint64_t> widePerm(300);
  widePerm.setIdentity();
  VERIFY_IS_EQUAL(widePerm.indices().coeff(299), std::uint64_t(299));
}

// Products of a transposition sequence with a permutation, a diagonal matrix and a scaled permutation, against
// dense references. A sequence acts as left = tr * I on the left of its operand and as right = I * tr on the right.
template <typename Scalar, typename Tr>
void transposition_structured_products(const Tr& tr) {
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Indices = typename internal::traits<Tr>::IndicesType;
  using Perm = PermutationMatrix<Indices::SizeAtCompileTime, Indices::MaxSizeAtCompileTime, typename Tr::StorageIndex>;
  const Index n = tr.size();
  const Dense identity = Dense::Identity(n, n);
  const Dense left = tr * identity, right = identity * tr;
  // The rule that every product follows: with P the PermutationMatrix of tr, tr * M == P * M and M * tr == M * P^-1.
  const PermutationMatrix<Dynamic> p(tr);
  VERIFY_IS_EQUAL(left, Dense(p));
  VERIFY_IS_EQUAL(right, Dense(p.inverse()));
  VERIFY_IS_EQUAL(Dense(tr.transpose() * identity), right);
  VERIFY_IS_EQUAL(Dense(identity * tr.transpose()), left);

  PermutationMatrix<Dynamic, Dynamic, std::int64_t> q(n);
  randomPermutationVector(q.indices(), n);
  const Dense Q(q);
  VERIFY((std::is_same<decltype(tr * q), Perm>::value));
  VERIFY((std::is_same<decltype(tr.transpose() * q.inverse()), Perm>::value));
  VERIFY((std::is_same<decltype(q * tr), decltype(q)>::value));
  // As for inverse * permutation, the result has the plain type of the right factor.
  VERIFY((std::is_same<decltype(q.inverse() * tr.transpose()), Perm>::value));
  VERIFY_IS_EQUAL(Dense(tr * q), left * Q);
  VERIFY_IS_EQUAL(Dense(q * tr), Q * right);
  VERIFY_IS_EQUAL(Dense(tr.transpose() * q), right * Q);
  VERIFY_IS_EQUAL(Dense(q * tr.inverse()), Q * left);
  VERIFY_IS_EQUAL(Dense(tr * q.inverse()), left * Q.transpose());
  VERIFY_IS_EQUAL(Dense(q.inverse() * tr), Q.transpose() * right);
  VERIFY_IS_EQUAL(Dense(tr.adjoint() * q.transpose()), right * Q.transpose());
  VERIFY_IS_EQUAL(Dense(q.transpose() * tr.adjoint()), Q.transpose() * left);
  VERIFY_IS_EQUAL(Dense(tr * q.indices().asPermutation()), left * Q);
  VERIFY_IS_EQUAL(Dense(q.indices().asPermutation() * tr), Q * right);

  const Matrix<Scalar, Dynamic, 1> d = Matrix<Scalar, Dynamic, 1>::Random(n);
  const Dense D = d.asDiagonal();
  VERIFY((std::is_same<decltype(tr * d.asDiagonal()), decltype(std::declval<Perm>() * d.asDiagonal())>::value));
  VERIFY_IS_APPROX(Dense(tr * d.asDiagonal()), left * D);
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * tr), D * right);
  VERIFY_IS_APPROX(Dense(tr.transpose() * d.asDiagonal()), right * D);
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * tr.inverse()), D * left);

  const auto scaled = q * d.asDiagonal();
  const Dense S(scaled);
  VERIFY((std::is_same<decltype(tr * scaled), decltype(std::declval<Perm>() * scaled)>::value));
  VERIFY((std::is_same<decltype(scaled * tr), decltype(scaled * std::declval<Perm>())>::value));
  VERIFY_IS_APPROX(Dense(tr * scaled), left * S);
  VERIFY_IS_APPROX(Dense(scaled * tr), S * right);
  VERIFY_IS_APPROX(Dense(tr.adjoint() * scaled), right * S);
  VERIFY_IS_APPROX(Dense(scaled * tr.transpose()), S * left);
}

template <typename Scalar>
void transposition_structured_product_cases() {
  for (Index n : {0, 1, 2, 7, 16}) {
    Transpositions<Dynamic> dynamic(n);
    Transpositions<Dynamic, 20, std::int8_t> narrow(n);
    for (Index i = 0; i < n; ++i) {
      dynamic.coeffRef(i) = internal::random<int>(0, int(n) - 1);
      narrow.coeffRef(i) = std::int8_t(dynamic.coeff(i));
    }
    transposition_structured_products<Scalar>(dynamic);
    transposition_structured_products<Scalar>(narrow);
    const Map<Transpositions<Dynamic>> mapped(dynamic.indices().data(), n);
    transposition_structured_products<Scalar>(mapped);
    const TranspositionsWrapper<VectorXi> wrapper(dynamic.indices());
    transposition_structured_products<Scalar>(wrapper);
    RowVectorXi row = dynamic.indices().transpose();
    const TranspositionsWrapper<RowVectorXi> rowWrapper(row);
    transposition_structured_products<Scalar>(rowWrapper);
  }
  Transpositions<5, 5, short> fixed;
  for (Index i = 0; i < 5; ++i) fixed.coeffRef(i) = internal::random<short>(0, 4);
  transposition_structured_products<Scalar>(fixed);
}

// A sequence acts as P on the left of its operand and as P^-1 on the right. For a P that is not its own inverse the
// two differ, and a product is not associative across the sequence.
void transposition_side_asymmetry() {
  // S_0 swaps 0 and 1, S_1 swaps 1 and 2: P = S_1 S_0 is a 3-cycle.
  Transpositions<3> tr;
  tr.indices() << 1, 2, 2;
  const PermutationMatrix<3> p(tr), identity = PermutationMatrix<3>(Vector3i(0, 1, 2));
  const Matrix3i P(p);
  VERIFY(P != P.transpose());
  Matrix3i a, b;
  a << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  b << 2, 7, 1, 8, 2, 8, 1, 8, 3;
  VERIFY_IS_EQUAL(Matrix3i(tr * a), P * a);
  VERIFY_IS_EQUAL(Matrix3i(a * tr), a * P.transpose());
  VERIFY(Matrix3i(a * tr) != a * P);
  VERIFY_IS_EQUAL(Matrix3i((a * tr) * b), a * P.transpose() * b);
  VERIFY_IS_EQUAL(Matrix3i(a * (tr * b)), a * P * b);
  VERIFY(Matrix3i((a * tr) * b) != Matrix3i(a * (tr * b)));
  VERIFY_IS_EQUAL(Matrix3i(tr * identity), P);
  VERIFY_IS_EQUAL(Matrix3i(identity * tr), Matrix3i(P.transpose()));
  VERIFY_IS_EQUAL(Matrix3i(tr.transpose() * identity), Matrix3i(P.transpose()));
  VERIFY_IS_EQUAL(Matrix3i(identity * tr.transpose()), P);
}

// tr.transpose() returns a proxy by value, so a product stored past the end of its statement must hold a copy of it.
// Nested by reference, the products below read a dead temporary, which AddressSanitizer reports.
void transposed_sequence_nested_by_value() {
  using Tr = Transpositions<Dynamic>;
  using Proxy = Transpose<TranspositionsBase<Tr>>;
  VERIFY((std::is_same<Product<Proxy, MatrixXd, AliasFreeProduct>::LhsNested, const Proxy>::value));
  Tr tr(4);
  tr.indices() << 1, 2, 3, 3;
  const PermutationMatrix<Dynamic> p(tr);
  const MatrixXd a = MatrixXd::Random(4, 4);
  const MatrixXd lower = a.triangularView<Lower>();
  const auto dense = tr.transpose() * a;
  const auto left = tr.transpose() * a.triangularView<Lower>();
  const auto right = a.triangularView<Lower>() * tr.transpose();
  VERIFY_IS_EQUAL(MatrixXd(dense), MatrixXd(p.inverse() * a));
  VERIFY_IS_EQUAL(MatrixXd(left), MatrixXd(p.inverse() * lower));
  VERIFY_IS_EQUAL(MatrixXd(right), MatrixXd(lower * p));
}

// A Map over the indices of a sequence is often a temporary. Products nest it by value, as does the transpose
// proxy, so an expression stays valid after the statement that built it.
void mapped_sequence_nested_by_value() {
  using Mapped = Map<Transpositions<4>>;
  using Proxy = Transpose<TranspositionsBase<Mapped>>;
  VERIFY((std::is_same<Product<Mapped, Matrix4d, AliasFreeProduct>::LhsNested, const Mapped>::value));
  VERIFY((std::is_same<Product<Proxy, Matrix4d, AliasFreeProduct>::LhsNested, const Proxy>::value));
  const int indices[4] = {1, 2, 3, 3};
  Transpositions<4> tr;
  tr.indices() = Map<const Vector4i>(indices);
  const Matrix4d a = Matrix4d::Random();
  const Matrix4d lower = a.triangularView<Lower>();
  const auto dense = Mapped(indices) * a;
  const auto left = Mapped(indices) * a.triangularView<Lower>();
  const auto right = a.triangularView<Lower>() * Mapped(indices);
  const auto transposedLeft = Mapped(indices).transpose() * a.triangularView<Lower>();
  const auto transposedRight = a.triangularView<Lower>() * Mapped(indices).transpose();
  VERIFY_IS_EQUAL(Matrix4d(dense), Matrix4d(tr * a));
  VERIFY_IS_EQUAL(Matrix4d(left), Matrix4d(tr * lower));
  VERIFY_IS_EQUAL(Matrix4d(right), Matrix4d(lower * tr));
  VERIFY_IS_EQUAL(Matrix4d(transposedLeft), Matrix4d(tr.transpose() * lower));
  VERIFY_IS_EQUAL(Matrix4d(transposedRight), Matrix4d(lower * tr.transpose()));
}

// Generic code that holds the base class of a sequence gets the same products as code that holds the derived type.
template <typename Derived>
void transposition_base_operand(const TranspositionsBase<Derived>& base) {
  using Dense = MatrixXd;
  const Derived& tr = base.derived();
  const Index n = base.size();
  PermutationMatrix<Dynamic> q(n);
  randomPermutationVector(q.indices(), n);
  const VectorXd d = VectorXd::Random(n);
  const Dense a = Dense::Random(n, n);
  const auto scaled = q * d.asDiagonal();
  const auto transposed = base.transpose();
  VERIFY((std::is_same<decltype(base * q), decltype(tr * q)>::value));
  VERIFY((std::is_same<decltype(transposed * q), decltype(tr.transpose() * q)>::value));
  VERIFY_IS_EQUAL(Dense(base * q), Dense(tr * q));
  VERIFY_IS_EQUAL(Dense(q * base), Dense(q * tr));
  VERIFY_IS_EQUAL(Dense(base * q.inverse()), Dense(tr * q.inverse()));
  VERIFY_IS_EQUAL(Dense(q.inverse() * base), Dense(q.inverse() * tr));
  VERIFY_IS_EQUAL(Dense(transposed * q), Dense(tr.transpose() * q));
  VERIFY_IS_EQUAL(Dense(q * transposed), Dense(q * tr.transpose()));
  VERIFY_IS_APPROX(Dense(base * d.asDiagonal()), Dense(tr * d.asDiagonal()));
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * base), Dense(d.asDiagonal() * tr));
  VERIFY_IS_APPROX(Dense(base * scaled), Dense(tr * scaled));
  VERIFY_IS_APPROX(Dense(scaled * base), Dense(scaled * tr));
  VERIFY_IS_APPROX(Dense(base * a.triangularView<Lower>()), Dense(tr * a.triangularView<Lower>()));
  VERIFY_IS_APPROX(Dense(a.triangularView<Upper>() * base), Dense(a.triangularView<Upper>() * tr));
  VERIFY_IS_APPROX(Dense(base * a.selfadjointView<Lower>()), Dense(tr * a.selfadjointView<Lower>()));
  VERIFY_IS_APPROX(Dense(a.selfadjointView<Upper>() * base), Dense(a.selfadjointView<Upper>() * tr));
  VERIFY_IS_APPROX(Dense(transposed * a.triangularView<Lower>()), Dense(tr.transpose() * a.triangularView<Lower>()));
  VERIFY_IS_APPROX(Dense(a.selfadjointView<Upper>() * transposed), Dense(a.selfadjointView<Upper>() * tr.transpose()));
}

// A wrapper over 129 narrow swap partners is a valid sequence, though 129 is not an int8_t index range of size.
void transposition_products_over_narrow_indices() {
  using Dense = MatrixXd;
  const Index n = 129;
  Matrix<std::int8_t, Dynamic, 1> partners = Matrix<std::int8_t, Dynamic, 1>::LinSpaced(n, 0, 127);
  partners(3) = 100;
  partners(128) = 7;
  const TranspositionsWrapper<Matrix<std::int8_t, Dynamic, 1>> tr(partners);
  const Dense identity = Dense::Identity(n, n);
  const Dense left = tr * identity, right = identity * tr;
  PermutationMatrix<Dynamic> q(n);
  randomPermutationVector(q.indices(), n);
  const Dense Q(q);
  const VectorXd d = VectorXd::Random(n);
  const Dense D = d.asDiagonal();
  const auto scaled = q * d.asDiagonal();
  VERIFY_IS_EQUAL(Dense(tr * q), left * Q);
  VERIFY_IS_EQUAL(Dense(q * tr), Q * right);
  VERIFY_IS_EQUAL(Dense(tr.transpose() * q.inverse()), right * Q.transpose());
  VERIFY_IS_EQUAL(Dense(q.inverse() * tr.transpose()), Q.transpose() * left);
  VERIFY_IS_APPROX(Dense(tr * d.asDiagonal()), left * D);
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * tr), D * right);
  VERIFY_IS_APPROX(Dense(tr * scaled), left * Dense(scaled));
  VERIFY_IS_APPROX(Dense(scaled * tr), Dense(scaled) * right);
  VERIFY(sizeof(decltype(tr * q)::StorageIndex) >= sizeof(int));
}

// A fixed bound whose permutation indices would exceed the stack allocation limit gives a dynamic permutation, as
// the dense products use. The bound squared must fit int for the permutation traits.
template <typename StorageIndex>
void transposition_products_over_large_fixed_bound() {
#if EIGEN_STACK_ALLOCATION_LIMIT > 0 && EIGEN_STACK_ALLOCATION_LIMIT < 4 * 46340
  // A narrow index type must also be widened, which a small stack limit alone does not force.
  constexpr int kStackBound = int(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(int)) + 1;
  constexpr std::size_t kWidenedBound =
      sizeof(StorageIndex) < sizeof(int) ? std::size_t(NumTraits<StorageIndex>::highest()) + 2 : 0;
  constexpr int kMaxSize = std::size_t(kStackBound) > kWidenedBound ? kStackBound : int(kWidenedBound);
  using Dense = MatrixXd;
  const Index n = 10;
  Matrix<StorageIndex, Dynamic, 1> partners(n);
  for (Index i = 0; i < n; ++i) partners(i) = internal::random<StorageIndex>(StorageIndex(i), StorageIndex(n - 1));
  const Map<Transpositions<Dynamic, kMaxSize, StorageIndex>> tr(partners.data(), n);
  const Dense identity = Dense::Identity(n, n);
  const Dense left = tr * identity, right = identity * tr;
  PermutationMatrix<Dynamic> q(n);
  randomPermutationVector(q.indices(), n);
  const Dense Q(q);
  const VectorXd d = VectorXd::Random(n);
  VERIFY((std::is_same<decltype(tr * q), PermutationMatrix<Dynamic, Dynamic, int>>::value));
  VERIFY_IS_EQUAL(Dense(tr * q), left * Q);
  VERIFY_IS_EQUAL(Dense(q * tr), Q * right);
  VERIFY_IS_EQUAL(Dense(tr.transpose() * q.inverse()), right * Q.transpose());
  VERIFY_IS_APPROX(Dense(tr * d.asDiagonal()), left * Dense(d.asDiagonal()));
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * tr.transpose()), Dense(d.asDiagonal()) * left);
#endif
}

// A fixed bound whose int indices fit the stack allocation limit can put the double scales of a product with a
// diagonal matrix over it, and the scaled permutation is then dynamic.
void transposition_scaled_products_over_large_fixed_bound() {
#if EIGEN_STACK_ALLOCATION_LIMIT > 0 && EIGEN_STACK_ALLOCATION_LIMIT < 8 * 46340
  constexpr int kMaxSize = int(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double)) + 1;
  using Dense = MatrixXd;
  const Index n = 3;
  const int partners[3] = {2, 1, 2};
  const Map<Transpositions<Dynamic, kMaxSize, int>> tr(partners, n);
  const Dense identity = Dense::Identity(n, n);
  const Dense left = tr * identity, right = identity * tr;
  const VectorXd d = VectorXd::Random(n);
  const Dense D = d.asDiagonal();
  VERIFY((std::is_same<decltype(tr * d.asDiagonal()), ScaledPermutationMatrix<double, Dynamic, Dynamic, int>>::value));
  VERIFY_IS_APPROX(Dense(tr * d.asDiagonal()), left * D);
  VERIFY_IS_APPROX(Dense(d.asDiagonal() * tr), D * right);
  VERIFY_IS_APPROX(Dense(tr.transpose() * d.asDiagonal()), right * D);
#endif
}

EIGEN_DECLARE_TEST(permutationmatrices) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(permutationmatrices(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(permutationmatrices(Matrix3f()));
    CALL_SUBTEST_3(permutationmatrices(Matrix<double, 3, 3, RowMajor>()));
    CALL_SUBTEST_4(permutationmatrices(Matrix4d()));
    CALL_SUBTEST_5(permutationmatrices(Matrix<double, 40, 60>()));
    CALL_SUBTEST_6(permutationmatrices(Matrix<double, Dynamic, Dynamic, RowMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_7(permutationmatrices(
        MatrixXcf(internal::random<int>(1, EIGEN_TEST_MAX_SIZE), internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
  }
  CALL_SUBTEST_8(permutation_inverse_product_temporaries());
  CALL_SUBTEST_8(permutation_size_exceeds_storage_index());
  CALL_SUBTEST_8((permutation_inverse_product<PermutationMatrix<4>>(4)));
  CALL_SUBTEST_8((permutation_inverse_product<PermutationMatrix<Dynamic, 17>>(17)));
  for (Index size : {0, 1, 2, 7, 8, 9, 15, 16, 17}) {
    EIGEN_UNUSED_VARIABLE(size);
    CALL_SUBTEST_8((permutation_inverse_product<PermutationMatrix<Dynamic>>(size)));
    CALL_SUBTEST_8((permutation_inverse_product<PermutationMatrix<Dynamic, Dynamic, std::int8_t>>(size)));
    CALL_SUBTEST_8((permutation_inverse_product<PermutationMatrix<Dynamic, Dynamic, std::uint32_t>>(size)));
    CALL_SUBTEST_8(
        (permutation_inverse_product<PermutationMatrix<Dynamic>, PermutationMatrix<Dynamic, Dynamic, std::int64_t>>(
            size)));
  }
  CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<4>>(4)));
  CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<Dynamic, 17>>(17)));
  for (Index size : {1, 2, 7, 8, 9, 15, 16, 17, 33}) {
    EIGEN_UNUSED_VARIABLE(size);
    CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<Dynamic>>(size)));
    CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<Dynamic, Dynamic, std::int8_t>>(size)));
    CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<Dynamic, Dynamic, std::uint32_t>>(size)));
    CALL_SUBTEST_9((permutation_left_transposition<PermutationMatrix<Dynamic, Dynamic, std::int64_t>>(size)));
  }
  CALL_SUBTEST_5(bug890<double>());
  CALL_SUBTEST_4(test_aliasing());
  CALL_SUBTEST_10(permutation_dense_sum_assignment_regressions());
  CALL_SUBTEST_10((permutation_dense_sums<float, 1>(1)));
  CALL_SUBTEST_10((permutation_dense_sums<double, 3>(3)));
  CALL_SUBTEST_10((permutation_dense_sums<std::complex<double>, 4>(4)));
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_10((permutation_dense_sums<float, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_10((permutation_dense_sums<double, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_10(
        (permutation_dense_sums<std::complex<double>, Dynamic>(internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_12(transposition_structured_product_cases<double>());
    CALL_SUBTEST_12(transposition_structured_product_cases<std::complex<float>>());
  }
  CALL_SUBTEST_11((permutation_dense_compound_assignment<float, 1, ColMajor>(1)));
  CALL_SUBTEST_11((permutation_dense_compound_assignment<double, 3, RowMajor>(3)));
  CALL_SUBTEST_11((permutation_dense_compound_assignment<std::complex<double>, 4, ColMajor>(4)));
  CALL_SUBTEST_11((permutation_dense_compound_assignment<int, 5, ColMajor>(5)));
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_11((permutation_dense_compound_assignment<float, Dynamic, RowMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
    CALL_SUBTEST_11((permutation_dense_compound_assignment<std::complex<float>, Dynamic, ColMajor>(
        internal::random<int>(1, EIGEN_TEST_MAX_SIZE))));
  }
  CALL_SUBTEST_12(transposition_side_asymmetry());
  CALL_SUBTEST_12(transposed_sequence_nested_by_value());
  CALL_SUBTEST_12(mapped_sequence_nested_by_value());
  CALL_SUBTEST_12(transposition_scaled_products_over_large_fixed_bound());
  CALL_SUBTEST_12(transposition_products_over_narrow_indices());
  CALL_SUBTEST_12(transposition_products_over_large_fixed_bound<short>());
  CALL_SUBTEST_12(transposition_products_over_large_fixed_bound<int>());
  {
    const int n = internal::random<int>(1, 12);
    Transpositions<Dynamic> dynamic(n);
    for (int i = 0; i < n; ++i) dynamic.coeffRef(i) = internal::random<int>(0, n - 1);
    CALL_SUBTEST_12(transposition_base_operand(dynamic));
    Transpositions<5, 5, short> fixed;
    for (int i = 0; i < 5; ++i) fixed.coeffRef(i) = internal::random<short>(0, 4);
    CALL_SUBTEST_12(transposition_base_operand(fixed));
  }
}
