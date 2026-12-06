// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Products of a sparse operand with a scaled permutation (sparse result) and with a dense triangular or
// self-adjoint view (dense result), in both operand orders, against dense references.

#include "sparse.h"
#include "NonCommutativeScalar.h"

// Fills a sparse matrix and its dense reference with the same values, with row and column `empty` left empty.
template <typename Scalar, int Order, typename StorageIndex>
void init_sparse_operand(Matrix<Scalar, Dynamic, Dynamic>& reference, SparseMatrix<Scalar, Order, StorageIndex>& sparse,
                         Index empty, bool compressed) {
  initSparse<Scalar>(0.4, reference, sparse);
  if (reference.rows() > 1 && empty < reference.rows()) reference.row(empty).setZero();
  if (reference.cols() > 1 && empty < reference.cols()) reference.col(empty).setZero();
  sparse = reference.sparseView();
  if (compressed) {
    sparse.makeCompressed();
  } else {
    // Reserving room in every inner vector leaves the matrix in uncompressed mode.
    sparse.reserve(Matrix<StorageIndex, Dynamic, 1>::Constant(sparse.outerSize(), StorageIndex(1)));
  }
  VERIFY_IS_EQUAL(sparse.isCompressed(), compressed);
}

template <typename Scalar, typename StorageIndex>
ScaledPermutationMatrix<Scalar, Dynamic, Dynamic, StorageIndex> random_scaled_permutation(Index size) {
  Matrix<StorageIndex, Dynamic, 1> indices(size);
  randomPermutationVector(indices, size);
  const Matrix<Scalar, Dynamic, 1> scales = Matrix<Scalar, Dynamic, 1>::Random(size);
  return ScaledPermutationMatrix<Scalar, Dynamic, Dynamic, StorageIndex>(indices, scales);
}

template <typename Sparse, typename Dense>
void check_sparse_result(const Sparse& result, const Dense& expected) {
  VERIFY_IS_EQUAL(result.rows(), expected.rows());
  VERIFY_IS_EQUAL(result.cols(), expected.cols());
  VERIFY(result.isCompressed());
  VERIFY_IS_EQUAL(result.innerIndicesAreSorted(), result.outerSize());
  VERIFY_IS_APPROX(Dense(result), expected);
}

template <typename Scalar, int Order, typename StorageIndex>
void sparse_scaled_permutation_products(Index rows, Index cols, bool compressed) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using ComplexScalar = std::complex<RealScalar>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic>;
  using SparseType = SparseMatrix<Scalar, Order, StorageIndex>;
  using OtherOrderSparse = SparseMatrix<Scalar, Order == ColMajor ? RowMajor : ColMajor, StorageIndex>;
  using ComplexSparse = SparseMatrix<ComplexScalar, Order, StorageIndex>;
  using ScaledType = ScaledPermutationMatrix<Scalar, Dynamic, Dynamic, StorageIndex>;

  DenseMatrix reference(rows, cols);
  SparseType sparse(rows, cols);
  init_sparse_operand(reference, sparse, internal::random<Index>(0, numext::mini(rows, cols) - 1), compressed);

  const ScaledType right = random_scaled_permutation<Scalar, StorageIndex>(cols);
  const ScaledType left = random_scaled_permutation<Scalar, StorageIndex>(rows);
  const DenseMatrix rightDense = right, leftDense = left;

  // The products are plain sparse matrices of the sparse operand's storage order.
  STATIC_CHECK((std::is_same<decltype(sparse * right), SparseType>::value));
  STATIC_CHECK((std::is_same<decltype(left * sparse), SparseType>::value));
  STATIC_CHECK((std::is_same<decltype(sparse.transpose() * left), OtherOrderSparse>::value));

  check_sparse_result(SparseType(sparse * right), DenseMatrix(reference * rightDense));
  check_sparse_result(SparseType(left * sparse), DenseMatrix(leftDense * reference));
  // The entries are moved and scaled, never dropped or merged.
  VERIFY_IS_EQUAL((sparse * right).nonZeros(), sparse.nonZeros());
  VERIFY_IS_EQUAL((left * sparse).nonZeros(), sparse.nonZeros());

  // Expression operands, and a destination of the other storage order.
  check_sparse_result(OtherOrderSparse(sparse.transpose() * left), DenseMatrix(reference.transpose() * leftDense));
  check_sparse_result(OtherOrderSparse(right * sparse.adjoint()), DenseMatrix(rightDense * reference.adjoint()));
  const Scalar alpha = internal::random<Scalar>();
  check_sparse_result(SparseType((alpha * sparse) * right), DenseMatrix((alpha * reference) * rightDense));
  check_sparse_result(OtherOrderSparse(left * sparse), DenseMatrix(leftDense * reference));

  // Inverse, transpose and a temporary scaled permutation as operands.
  check_sparse_result(SparseType(sparse * right.inverse()), DenseMatrix(reference * rightDense.inverse()));
  check_sparse_result(SparseType(left.transpose() * sparse), DenseMatrix(leftDense.transpose() * reference));
  check_sparse_result(SparseType(sparse * (right.permutation() * right.scales().asDiagonal())),
                      DenseMatrix(reference * rightDense));
  check_sparse_result(SparseType(left * sparse * right), DenseMatrix(leftDense * reference * rightDense));

  // The results nest in further sparse and dense expressions.
  check_sparse_result(OtherOrderSparse((sparse * right).transpose()),
                      DenseMatrix((reference * rightDense).transpose()));
  check_sparse_result(SparseType(alpha * (left * sparse)), DenseMatrix(alpha * (leftDense * reference)));
  check_sparse_result(SparseType(sparse * right + sparse), DenseMatrix(reference * rightDense + reference));
  const DenseMatrix dense = DenseMatrix::Random(cols, 3);
  VERIFY_IS_APPROX(DenseMatrix((sparse * right) * dense), DenseMatrix(reference * rightDense * dense));

  // Sparse vectors.
  const Matrix<Scalar, Dynamic, 1> referenceVector = reference.col(0);
  const SparseVector<Scalar, ColMajor, StorageIndex> vector = referenceVector.sparseView();
  check_sparse_result(SparseType(left * vector), DenseMatrix(leftDense * referenceVector));
  check_sparse_result(SparseType(vector.transpose() * left), DenseMatrix(referenceVector.transpose() * leftDense));

  // Mismatched sizes.
  const ScaledType larger = random_scaled_permutation<Scalar, StorageIndex>(cols + 1);
  VERIFY_RAISES_ASSERT(sparse * larger);
  VERIFY_RAISES_ASSERT(larger * sparse.transpose());

  // Sparse triangular views, such as a Cholesky factor.
  check_sparse_result(SparseType(sparse.template triangularView<Lower>() * right),
                      DenseMatrix(DenseMatrix(reference.template triangularView<Lower>()) * rightDense));
  check_sparse_result(SparseType(left * sparse.template triangularView<UnitUpper>()),
                      DenseMatrix(leftDense * DenseMatrix(reference.template triangularView<UnitUpper>())));

  // Mixed real and complex scalars promote in either position.
  const SparseMatrix<RealScalar, Order, StorageIndex> realSparse = reference.real().sparseView();
  const Matrix<RealScalar, Dynamic, Dynamic> realReference = reference.real();
  const ScaledPermutationMatrix<ComplexScalar, Dynamic, Dynamic, StorageIndex> complexRight =
      random_scaled_permutation<ComplexScalar, StorageIndex>(cols);
  const ScaledPermutationMatrix<RealScalar, Dynamic, Dynamic, StorageIndex> realLeft =
      random_scaled_permutation<RealScalar, StorageIndex>(rows);
  const ComplexSparse complexSparse = reference.template cast<ComplexScalar>().sparseView();
  const ComplexMatrix complexReference = reference.template cast<ComplexScalar>();
  STATIC_CHECK((std::is_same<decltype(realSparse * complexRight), ComplexSparse>::value));
  STATIC_CHECK((std::is_same<decltype(realLeft * complexSparse), ComplexSparse>::value));
  check_sparse_result(ComplexSparse(realSparse * complexRight),
                      ComplexMatrix(realReference * ComplexMatrix(complexRight)));
  check_sparse_result(ComplexSparse(realLeft * complexSparse),
                      ComplexMatrix(Matrix<RealScalar, Dynamic, Dynamic>(realLeft) * complexReference));
  const ScaledPermutationMatrix<RealScalar, Dynamic, Dynamic, StorageIndex> realRight =
      random_scaled_permutation<RealScalar, StorageIndex>(cols);
  check_sparse_result(ComplexSparse(complexSparse * realRight),
                      ComplexMatrix(complexReference * Matrix<RealScalar, Dynamic, Dynamic>(realRight)));
}

// (S Q)(i, k) = S(i, tau(k)) v_k and (Q S)(tau(k), j) = v_k S(k, j): the scale keeps its side.
template <int Order>
void sparse_scaled_permutation_scale_side() {
  using Scalar = noncommutative_scalar::Quaternion;
  const Scalar i(0, 1, 0, 0), j(0, 0, 1, 0), k(0, 0, 0, 1);
  SparseMatrix<Scalar, Order> sparse(3, 3);
  sparse.reserve(VectorXi::Constant(3, 2));
  sparse.insert(0, 1) = i;
  sparse.insert(2, 1) = j;
  sparse.insert(1, 2) = k;
  Vector3i indices(2, 0, 1);
  Matrix<Scalar, 3, 1> scales;
  scales << j, k, i;
  const ScaledPermutationMatrix<Scalar, 3> scaled(indices, scales);

  const SparseMatrix<Scalar, Order> right = sparse * scaled, left = scaled * sparse;
  VERIFY_IS_EQUAL(right.nonZeros(), 3);
  VERIFY_IS_EQUAL(left.nonZeros(), 3);
  // Column c of S Q is column tau(c) of S times v_c.
  VERIFY(right.coeff(1, 0) == k * j);
  VERIFY(right.coeff(0, 2) == i * i);
  VERIFY(right.coeff(2, 2) == j * i);
  // Row tau(r) of Q S is v_r times row r of S.
  VERIFY(left.coeff(2, 1) == j * i);
  VERIFY(left.coeff(1, 1) == i * j);
  VERIFY(left.coeff(0, 2) == k * k);
}

// Dense reference for a view, built without the product kernels.
template <typename View>
typename View::DenseMatrixType dense_view(const View& view) {
  return typename View::DenseMatrixType(view);
}

// S is rows x size and T is size x rows, so both multiply the size x size view.
template <typename SparseType, typename DenseMatrix, typename View>
void check_view_products(const SparseType& S, const SparseType& T, const DenseMatrix& referenceS,
                         const DenseMatrix& referenceT, const View& view) {
  const DenseMatrix viewDense = dense_view(view);
  STATIC_CHECK(
      (std::is_same<typename internal::traits<internal::remove_all_t<decltype(S * view)>>::StorageKind, Dense>::value));
  VERIFY_IS_APPROX(DenseMatrix(S * view), DenseMatrix(referenceS * viewDense));
  VERIFY_IS_APPROX(DenseMatrix(view * T), DenseMatrix(viewDense * referenceT));
  VERIFY_IS_APPROX(DenseMatrix(T.adjoint() * view), DenseMatrix(referenceT.adjoint() * viewDense));
  VERIFY_IS_APPROX(DenseMatrix(view * S.transpose()), DenseMatrix(viewDense * referenceS.transpose()));
}

template <typename Scalar, int Order, typename StorageIndex>
void sparse_dense_view_products(Index rows, Index size, bool compressed) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using ComplexScalar = std::complex<RealScalar>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using ComplexMatrix = Matrix<ComplexScalar, Dynamic, Dynamic>;
  using SparseType = SparseMatrix<Scalar, Order, StorageIndex>;

  DenseMatrix referenceS(rows, size), referenceT(size, rows);
  SparseType S(rows, size), T(size, rows);
  init_sparse_operand(referenceS, S, internal::random<Index>(0, numext::mini(rows, size) - 1), compressed);
  init_sparse_operand(referenceT, T, internal::random<Index>(0, numext::mini(rows, size) - 1), compressed);
  // A real diagonal, as a self-adjoint matrix has: the imaginary part of a stored diagonal is read by the dense
  // assignment of a self-adjoint view and ignored by the dense self-adjoint product kernel.
  DenseMatrix A = DenseMatrix::Random(size, size);
  A.diagonal() = A.diagonal().real().template cast<Scalar>();

  check_view_products(S, T, referenceS, referenceT, A.template triangularView<Upper>());
  check_view_products(S, T, referenceS, referenceT, A.template triangularView<Lower>());
  check_view_products(S, T, referenceS, referenceT, A.template triangularView<UnitLower>());
  check_view_products(S, T, referenceS, referenceT, A.template triangularView<UnitUpper>());
  check_view_products(S, T, referenceS, referenceT, A.template triangularView<StrictlyUpper>());
  check_view_products(S, T, referenceS, referenceT, A.adjoint().template triangularView<Lower>());
  check_view_products(S, T, referenceS, referenceT, A.template selfadjointView<Lower>());
  check_view_products(S, T, referenceS, referenceT, A.template selfadjointView<Upper>());
  check_view_products(S, T, referenceS, referenceT, A.conjugate().template selfadjointView<Lower>());
  check_view_products(S, T, referenceS, referenceT, A.adjoint().template selfadjointView<Upper>());

  // A scalar factor folded into a self-adjoint view scales the whole view, as in the dense products.
  const Scalar alpha = internal::random<Scalar>();
  const DenseMatrix selfadjoint = dense_view(A.template selfadjointView<Lower>());
  VERIFY_IS_APPROX(DenseMatrix(S * (alpha * A).template selfadjointView<Lower>()),
                   DenseMatrix(referenceS * (alpha * selfadjoint)));
  VERIFY_IS_APPROX(DenseMatrix((alpha * A).template selfadjointView<Lower>() * T),
                   DenseMatrix((alpha * selfadjoint) * referenceT));
  VERIFY_IS_APPROX(DenseMatrix(S * (alpha * A).template selfadjointView<Lower>()),
                   DenseMatrix(referenceS * (alpha * A).template selfadjointView<Lower>()));

  // Assignment forms.
  const DenseMatrix upper = dense_view(A.template triangularView<Upper>());
  const DenseMatrix initial = DenseMatrix::Random(rows, size);
  DenseMatrix result = initial;
  result = S * A.template triangularView<Upper>();
  VERIFY_IS_APPROX(result, DenseMatrix(referenceS * upper));
  result = initial;
  result += S * A.template triangularView<Upper>();
  VERIFY_IS_APPROX(result, DenseMatrix(initial + referenceS * upper));
  result = initial;
  result -= S * A.template selfadjointView<Lower>();
  VERIFY_IS_APPROX(result, DenseMatrix(initial - referenceS * selfadjoint));
  result = initial;
  result.noalias() = S * A.template triangularView<Upper>();
  VERIFY_IS_APPROX(result, DenseMatrix(referenceS * upper));
  result = initial;
  result.noalias() += alpha * (S * A.template selfadjointView<Lower>());
  VERIFY_IS_APPROX(result, DenseMatrix(initial + alpha * (referenceS * selfadjoint)));
  result = initial.transpose();
  result.noalias() -= A.template triangularView<Upper>() * T;
  VERIFY_IS_APPROX(result, DenseMatrix(initial.transpose() - upper * referenceT));

  // The destination aliasing the view's matrix.
  DenseMatrix referenceSquare(size, size);
  SparseType square(size, size);
  init_sparse_operand(referenceSquare, square, internal::random<Index>(0, size - 1), compressed);
  result = A;
  result = square * result.template triangularView<Upper>();
  VERIFY_IS_APPROX(result, DenseMatrix(referenceSquare * upper));
  result = A;
  result = result.template selfadjointView<Lower>() * square;
  VERIFY_IS_APPROX(result, DenseMatrix(selfadjoint * referenceSquare));

  // Sparse triangular and self-adjoint views as the sparse operand.
  const DenseMatrix squareUpper = dense_view(referenceSquare.template triangularView<Upper>());
  const DenseMatrix squareSelfadjoint = dense_view(referenceSquare.template selfadjointView<Lower>());
  const DenseMatrix lower = dense_view(A.template triangularView<Lower>());
  VERIFY_IS_APPROX(DenseMatrix(square.template triangularView<Upper>() * A.template triangularView<Lower>()),
                   DenseMatrix(squareUpper * lower));
  VERIFY_IS_APPROX(DenseMatrix(A.template selfadjointView<Lower>() * square.template triangularView<Upper>()),
                   DenseMatrix(selfadjoint * squareUpper));
  VERIFY_IS_APPROX(DenseMatrix(square.template triangularView<Upper>() * A.template selfadjointView<Lower>()),
                   DenseMatrix(squareUpper * selfadjoint));
  VERIFY_IS_APPROX(DenseMatrix(A.template triangularView<Lower>() * square.template triangularView<Upper>()),
                   DenseMatrix(lower * squareUpper));
  VERIFY_IS_APPROX(DenseMatrix(square.template selfadjointView<Lower>() * A.template triangularView<Lower>()),
                   DenseMatrix(squareSelfadjoint * lower));
  VERIFY_IS_APPROX(DenseMatrix(A.template triangularView<Lower>() * square.template selfadjointView<Lower>()),
                   DenseMatrix(lower * squareSelfadjoint));
  VERIFY_IS_APPROX(DenseMatrix(square.template selfadjointView<Lower>() * A.template selfadjointView<Lower>()),
                   DenseMatrix(squareSelfadjoint * selfadjoint));
  VERIFY_IS_APPROX(DenseMatrix(A.template selfadjointView<Lower>() * square.template selfadjointView<Lower>()),
                   DenseMatrix(selfadjoint * squareSelfadjoint));

  // Sparse vectors.
  Matrix<Scalar, Dynamic, 1> referenceVector = referenceSquare.col(0);
  SparseVector<Scalar, ColMajor, StorageIndex> vector = referenceVector.sparseView();
  VERIFY_IS_APPROX((Matrix<Scalar, Dynamic, 1>(A.template triangularView<Upper>() * vector)),
                   (Matrix<Scalar, Dynamic, 1>(upper * referenceVector)));
  VERIFY_IS_APPROX((Matrix<Scalar, 1, Dynamic>(vector.transpose() * A.template selfadjointView<Lower>())),
                   (Matrix<Scalar, 1, Dynamic>(referenceVector.transpose() * selfadjoint)));

  // A single-row view of dynamic width has compile-time depth 1 with a sparse vector: an outer product, whose
  // result is sparse.
  using RowVector = Matrix<Scalar, 1, Dynamic>;
  const RowVector row = RowVector::Random(size);
  const RowVector rowUnitUpper = dense_view(row.template triangularView<UnitUpper>());
  const Matrix<Scalar, Dynamic, 1> columnStrictlyLower =
      dense_view(row.transpose().template triangularView<StrictlyLower>());
  STATIC_CHECK(
      (std::is_same<typename internal::traits<decltype(vector * row.template triangularView<UnitUpper>())>::StorageKind,
                    Sparse>::value));
  VERIFY_IS_APPROX(DenseMatrix(vector * row.template triangularView<UnitUpper>()),
                   DenseMatrix(referenceVector * rowUnitUpper));
  VERIFY_IS_APPROX(SparseType(vector * row.template triangularView<UnitUpper>()).toDense(),
                   DenseMatrix(referenceVector * rowUnitUpper));
  VERIFY_IS_APPROX(DenseMatrix(row.transpose().template triangularView<StrictlyLower>() * vector.transpose()),
                   DenseMatrix(columnStrictlyLower * referenceVector.transpose()));
  // A 1 x 1 self-adjoint view, of compile-time shape 1 x Dynamic or Dynamic x 1.
  const RowVector one = RowVector::Constant(1, Scalar(internal::random<RealScalar>()));
  VERIFY_IS_APPROX(DenseMatrix(vector * one.template selfadjointView<Upper>()), DenseMatrix(referenceVector * one));
  VERIFY_IS_APPROX(DenseMatrix(one.transpose().template selfadjointView<Lower>() * vector.transpose()),
                   DenseMatrix(one.transpose() * referenceVector.transpose()));

  // A real sparse operand with a complex view, and the reverse.
  const SparseMatrix<RealScalar, Order, StorageIndex> realS = referenceS.real().sparseView();
  ComplexMatrix complexA = ComplexMatrix::Random(size, size);
  complexA.diagonal() = complexA.diagonal().real().template cast<ComplexScalar>();
  VERIFY_IS_APPROX(ComplexMatrix(realS * complexA.template selfadjointView<Lower>()),
                   ComplexMatrix(referenceS.real() * dense_view(complexA.template selfadjointView<Lower>())));
  const SparseMatrix<ComplexScalar, Order, StorageIndex> complexT =
      referenceT.template cast<ComplexScalar>().sparseView();
  const Matrix<RealScalar, Dynamic, Dynamic> realA = A.real();
  VERIFY_IS_APPROX(ComplexMatrix(realA.template triangularView<UnitLower>() * complexT),
                   ComplexMatrix(dense_view(realA.template triangularView<UnitLower>()) *
                                 referenceT.template cast<ComplexScalar>()));
}

template <typename Scalar, int Order, typename StorageIndex>
void sparse_structured_products() {
  const Index maxSize = numext::mini<Index>(40, Index(NumTraits<StorageIndex>::highest()));
  for (int compressed = 0; compressed < 2; ++compressed) {
    const Index rows = internal::random<Index>(1, maxSize), cols = internal::random<Index>(1, maxSize);
    sparse_scaled_permutation_products<Scalar, Order, StorageIndex>(rows, cols, compressed != 0);
    sparse_scaled_permutation_products<Scalar, Order, StorageIndex>(1, 1, compressed != 0);
    sparse_dense_view_products<Scalar, Order, StorageIndex>(rows, cols, compressed != 0);
    sparse_dense_view_products<Scalar, Order, StorageIndex>(1, 1, compressed != 0);
  }
}

EIGEN_DECLARE_TEST(sparse_structured_products) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((sparse_structured_products<double, ColMajor, int>()));
    CALL_SUBTEST_1((sparse_structured_products<double, RowMajor, int>()));
    CALL_SUBTEST_2((sparse_structured_products<std::complex<double>, ColMajor, int>()));
    CALL_SUBTEST_2((sparse_structured_products<std::complex<double>, RowMajor, int>()));
    CALL_SUBTEST_3((sparse_structured_products<float, ColMajor, short>()));
    CALL_SUBTEST_3((sparse_structured_products<std::complex<float>, RowMajor, long long>()));
  }
  CALL_SUBTEST_4((sparse_scaled_permutation_scale_side<ColMajor>()));
  CALL_SUBTEST_4((sparse_scaled_permutation_scale_side<RowMajor>()));
}
