// This file is triangularView of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#if defined(EIGEN_TEST_PART_100) || defined(EIGEN_TEST_PART_ALL)
#define EIGEN_NO_DEPRECATED_WARNING
#endif

#define TEST_ENABLE_TEMPORARY_TRACKING

#include "main.h"

template <typename ViewType, typename = void>
struct has_left_scalar_multiply : std::false_type {};

template <typename ViewType>
struct has_left_scalar_multiply<
    ViewType, internal::void_t<decltype(std::declval<typename ViewType::Scalar>() * std::declval<const ViewType&>())>>
    : std::true_type {};

template <typename ViewType, typename = void>
struct has_right_scalar_multiply : std::false_type {};

template <typename ViewType>
struct has_right_scalar_multiply<
    ViewType, internal::void_t<decltype(std::declval<const ViewType&>() * std::declval<typename ViewType::Scalar>())>>
    : std::true_type {};

template <typename ViewType, typename = void>
struct has_structured_sum : std::false_type {};

template <typename ViewType>
struct has_structured_sum<ViewType,
                          internal::void_t<decltype(std::declval<const ViewType&>() + std::declval<const ViewType&>())>>
    : std::true_type {};

template <typename ViewType, typename DiagonalType, typename = void>
struct has_diagonal_sum : std::false_type {};

template <typename ViewType, typename DiagonalType>
struct has_diagonal_sum<
    ViewType, DiagonalType,
    internal::void_t<decltype(std::declval<const ViewType&>() + std::declval<const DiagonalType&>()),
                     decltype(std::declval<const DiagonalType&>() - std::declval<const ViewType&>())>>
    : std::true_type {};

template <unsigned int Mode, typename MatrixType>
void triangular_scalar_multiply(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;

  const Index rows = m.rows();
  const Index cols = m.cols();

  const Scalar s = internal::random<Scalar>();
  const MatrixType triangular = MatrixType::Random(rows, cols);

  VERIFY_IS_APPROX((s * triangular.template triangularView<Mode>()).toDenseMatrix(),
                   (s * triangular).template triangularView<Mode>().toDenseMatrix());
  VERIFY_IS_APPROX((triangular.template triangularView<Mode>() * s).toDenseMatrix(),
                   (triangular * s).template triangularView<Mode>().toDenseMatrix());
}

template <unsigned int Mode, typename MatrixType, bool IsSelfAdjointMode = Mode == Upper || Mode == Lower>
struct selfadjoint_structured_sum_impl {
  using Scalar = typename MatrixType::Scalar;

  static void run(const Scalar&, const MatrixType&, const MatrixType&, MatrixType&, MatrixType&) {}
};

template <unsigned int Mode, typename MatrixType>
struct selfadjoint_structured_sum_impl<Mode, MatrixType, true> {
  using Scalar = typename MatrixType::Scalar;

  static void run(const Scalar& s, const MatrixType& a, const MatrixType& b, MatrixType& result,
                  MatrixType& reference) {
    if (a.rows() != a.cols()) return;
    const MatrixType denseA = a.template selfadjointView<Mode>().toDenseMatrix();
    const MatrixType denseB = b.template selfadjointView<Mode>().toDenseMatrix();

    result.setRandom();
    reference = result;
    result.template selfadjointView<Mode>() =
        s * a.template selfadjointView<Mode>() + b.template selfadjointView<Mode>();
    assign(reference, s * denseA + denseB);
    VERIFY_IS_APPROX(result, reference);

    result.setRandom();
    reference = result;
    result.template selfadjointView<Mode>() =
        a.template selfadjointView<Mode>() - s * b.template selfadjointView<Mode>();
    assign(reference, denseA - s * denseB);
    VERIFY_IS_APPROX(result, reference);
  }

  // With a complex factor the sum is not self-adjoint. It is then a dense expression, and assigning it to a view
  // writes the view's triangle only. A view is assigned to both triangles.
  template <typename Sum>
  static void assign(MatrixType& reference, const Sum& sum) {
    EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::IsComplex) {
      reference.template triangularView<Mode>() = sum;
    } else {
      reference = sum;
    }
  }
};

template <unsigned int Mode, typename MatrixType>
void triangular_structured_sum(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;

  const Index rows = m.rows();
  const Index cols = m.cols();

  const Scalar s = internal::random<Scalar>();
  const MatrixType a = MatrixType::Random(rows, cols);
  const MatrixType b = MatrixType::Random(rows, cols);

  MatrixType result = MatrixType::Random(rows, cols);
  MatrixType reference = result;

  result.template triangularView<Mode>() = s * a.template triangularView<Mode>() + b.template triangularView<Mode>();
  reference.template triangularView<Mode>() = s * a + b;
  VERIFY_IS_APPROX(result, reference);

  result.setRandom();
  reference = result;
  result.template triangularView<Mode>() = a.template triangularView<Mode>() - s * b.template triangularView<Mode>();
  reference.template triangularView<Mode>() = a - s * b;
  VERIFY_IS_APPROX(result, reference);

  selfadjoint_structured_sum_impl<Mode, MatrixType>::run(s, a, b, result, reference);
}

// Permutation times triangular or self-adjoint view, both orders, with P and P^-1. Rows or columns of the
// densified view are only moved, so the products are exact.
template <typename ViewType, typename PermutationType>
void triangular_permutation_products_check(const TriangularBase<ViewType>& view, const PermutationType& perm) {
  using Scalar = typename ViewType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixType = typename ViewType::DenseMatrixType;

  const MatrixType dense = view.derived().toDenseMatrix();
  const MatrixType permDense = perm.toDenseMatrix().template cast<Scalar>();
  const MatrixType inverseDense = perm.inverse().toDenseMatrix().template cast<Scalar>();

  MatrixType result = perm * view.derived();
  VERIFY_IS_EQUAL(result, MatrixType(permDense * dense));
  result = view.derived() * perm;
  VERIFY_IS_EQUAL(result, MatrixType(dense * permDense));
  result = perm.inverse() * view.derived();
  VERIFY_IS_EQUAL(result, MatrixType(inverseDense * dense));
  result = view.derived() * perm.transpose();
  VERIFY_IS_EQUAL(result, MatrixType(dense * inverseDense));
  result = perm * view.derived() * perm.inverse();
  VERIFY_IS_APPROX(result, MatrixType(permDense * dense * inverseDense));

  // alpha cannot fold into P or into a unit diagonal, so alpha * (P * V) and alpha * (UnitTri * P^-1) evaluate the
  // product first and scale it afterwards. A real alpha keeps the scaling exact on every evaluation path.
  const Scalar alpha(internal::random<RealScalar>(1, 2));
  result = alpha * (perm * view.derived());
  VERIFY_IS_EQUAL(result, MatrixType(alpha * MatrixType(permDense * dense)));
  result = alpha * (view.derived() * perm.inverse());
  VERIFY_IS_EQUAL(result, MatrixType(alpha * MatrixType(dense * inverseDense)));
  result.setZero();
  result.noalias() += alpha * (perm.inverse() * view.derived());
  VERIFY_IS_EQUAL(result, MatrixType(alpha * MatrixType(inverseDense * dense)));
}

template <typename MatrixType>
void triangular_permutation_products(const MatrixType& m) {
  PermutationMatrix<MatrixType::RowsAtCompileTime> perm(m.rows());
  randomPermutationVector(perm.indices(), m.rows());
  const MatrixType a = MatrixType::Random(m.rows(), m.cols());

  triangular_permutation_products_check(a.template triangularView<Upper>(), perm);
  triangular_permutation_products_check(a.template triangularView<Lower>(), perm);
  triangular_permutation_products_check(a.template triangularView<UnitLower>(), perm);
  triangular_permutation_products_check(a.template triangularView<StrictlyUpper>(), perm);
  triangular_permutation_products_check(a.template selfadjointView<Lower>(), perm);
  triangular_permutation_products_check(a.template selfadjointView<Upper>(), perm);

  // A complex alpha folded into a self-adjoint view scales the whole view, as in its other products, rather than
  // being conjugated with the mirrored triangle.
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Scalar alpha = internal::random<Scalar>() + Scalar(RealScalar(2));
  const MatrixType lower = a.template selfadjointView<Lower>(), upper = a.template selfadjointView<Upper>();
  const MatrixType permDense = perm.toDenseMatrix().template cast<Scalar>();
  MatrixType result = alpha * (a.template selfadjointView<Lower>() * perm);
  VERIFY_IS_APPROX(result, MatrixType(alpha * MatrixType(lower * permDense)));
  result = a;
  result += alpha * (a.template selfadjointView<Upper>() * perm.inverse());
  VERIFY_IS_APPROX(result, MatrixType(a + alpha * MatrixType(upper * permDense.transpose())));
}

template <typename MatrixType>
void triangular_setters(const MatrixType& m) {
  const Index rows = m.rows();
  const Index cols = m.cols();

  MatrixType result = MatrixType::Random(rows, cols);
  MatrixType reference = result;

  result.template triangularView<Upper>().setIdentity();
  reference.template triangularView<Upper>() = MatrixType::Identity(rows, cols);
  VERIFY_IS_APPROX(result, reference);

  result.setRandom();
  reference = result;
  result.template triangularView<Lower>().setIdentity();
  reference.template triangularView<Lower>() = MatrixType::Identity(rows, cols);
  VERIFY_IS_APPROX(result, reference);

  result.setRandom();
  reference = result;
  result.template triangularView<Upper>().setRandom();
  VERIFY_IS_APPROX(result.template triangularView<StrictlyLower>().toDenseMatrix(),
                   reference.template triangularView<StrictlyLower>().toDenseMatrix());

  result.setRandom();
  reference = result;
  result.template triangularView<StrictlyLower>().setRandom();
  VERIFY_IS_APPROX(result.template triangularView<Upper>().toDenseMatrix(),
                   reference.template triangularView<Upper>().toDenseMatrix());
}

template <typename MatrixType>
void triangular_scalar_multiply_sfinae() {
  using UpperView = decltype(std::declval<MatrixType&>().template triangularView<Upper>());
  using LowerView = decltype(std::declval<MatrixType&>().template triangularView<Lower>());
  using StrictlyLowerView = decltype(std::declval<MatrixType&>().template triangularView<StrictlyLower>());
  using StrictlyUpperView = decltype(std::declval<MatrixType&>().template triangularView<StrictlyUpper>());
  using UnitLowerView = decltype(std::declval<MatrixType&>().template triangularView<UnitLower>());

  STATIC_CHECK((has_left_scalar_multiply<UpperView>::value));
  STATIC_CHECK((has_right_scalar_multiply<UpperView>::value));
  STATIC_CHECK((has_left_scalar_multiply<LowerView>::value));
  STATIC_CHECK((has_right_scalar_multiply<LowerView>::value));
  STATIC_CHECK((has_left_scalar_multiply<StrictlyLowerView>::value));
  STATIC_CHECK((has_right_scalar_multiply<StrictlyLowerView>::value));
  STATIC_CHECK((has_left_scalar_multiply<StrictlyUpperView>::value));
  STATIC_CHECK((has_right_scalar_multiply<StrictlyUpperView>::value));
  STATIC_CHECK((!has_left_scalar_multiply<UnitLowerView>::value));
  STATIC_CHECK((!has_right_scalar_multiply<UnitLowerView>::value));

  STATIC_CHECK((has_structured_sum<UpperView>::value));
  STATIC_CHECK((has_structured_sum<LowerView>::value));
  STATIC_CHECK((has_structured_sum<StrictlyLowerView>::value));
  STATIC_CHECK((has_structured_sum<StrictlyUpperView>::value));
  STATIC_CHECK((!has_structured_sum<UnitLowerView>::value));

  // Sums with a diagonal matrix exist only for modes that store their diagonal.
  using DiagonalType = DiagonalMatrix<typename MatrixType::Scalar, MatrixType::RowsAtCompileTime>;
  using SelfAdjointLowerView = decltype(std::declval<MatrixType&>().template selfadjointView<Lower>());
  STATIC_CHECK((has_diagonal_sum<UpperView, DiagonalType>::value));
  STATIC_CHECK((has_diagonal_sum<LowerView, DiagonalType>::value));
  STATIC_CHECK((has_diagonal_sum<SelfAdjointLowerView, DiagonalType>::value));
  STATIC_CHECK((!has_diagonal_sum<StrictlyLowerView, DiagonalType>::value));
  STATIC_CHECK((!has_diagonal_sum<StrictlyUpperView, DiagonalType>::value));
  STATIC_CHECK((!has_diagonal_sum<UnitLowerView, DiagonalType>::value));
}

// A complex diagonal can break self-adjointness. All other supported sums keep the view's mode.
template <unsigned int Mode, typename DiagonalScalar, typename Sum, typename MatrixType>
void check_diagonal_sum_shape(const TriangularBase<Sum>& sum, const MatrixType& expected) {
  STATIC_CHECK(((Mode & SelfAdjoint) == 0 || !NumTraits<DiagonalScalar>::IsComplex));
  STATIC_CHECK((int(Sum::Mode) == int(Mode)));
  VERIFY_IS_APPROX(sum.toDenseMatrix(), expected);
}

template <unsigned int Mode, typename DiagonalScalar, typename Sum, typename MatrixType>
void check_diagonal_sum_shape(const MatrixBase<Sum>& sum, const MatrixType& expected) {
  STATIC_CHECK(((Mode & SelfAdjoint) != 0 && NumTraits<DiagonalScalar>::IsComplex));
  VERIFY_IS_APPROX(sum, expected);
}

template <unsigned int Mode, typename MatrixType>
void triangular_diagonal_sum(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;

  const Index rows = m.rows();
  const MatrixType a = MatrixType::Random(rows, rows);
  const VectorType d = VectorType::Random(rows);
  const auto view = internal::make_triangular_base_cwise_view<Mode>(a);
  const MatrixType viewDense = view.toDenseMatrix();
  const MatrixType diagDense = d.asDiagonal().toDenseMatrix();

  check_diagonal_sum_shape<Mode, Scalar>(view + d.asDiagonal(), viewDense + diagDense);
  check_diagonal_sum_shape<Mode, Scalar>(d.asDiagonal() - view, diagDense - viewDense);

  MatrixType result = view + d.asDiagonal();
  VERIFY_IS_APPROX(result, viewDense + diagDense);
  result = d.asDiagonal() + view;
  VERIFY_IS_APPROX(result, viewDense + diagDense);
  result = view - d.asDiagonal();
  VERIFY_IS_APPROX(result, viewDense - diagDense);
  result = d.asDiagonal() - view;
  VERIFY_IS_APPROX(result, diagDense - viewDense);
  result = a;
  result = internal::make_triangular_base_cwise_view<Mode>(result) + d.asDiagonal();
  VERIFY_IS_APPROX(result, viewDense + diagDense);

  // The dense operand of the lazy sum is the view's nested expression: its other triangle must not leak.
  const DiagonalMatrix<Scalar, MatrixType::RowsAtCompileTime> dm(d);
  result = view + dm;
  VERIFY_IS_APPROX(result, viewDense + diagDense);
}

template <typename Scalar, typename DiagonalScalar>
void mixed_selfadjoint_diagonal_sum() {
  const Matrix<Scalar, 2, 2> a = Matrix<Scalar, 2, 2>::Random();
  const Matrix<DiagonalScalar, 2, 1> d = Matrix<DiagonalScalar, 2, 1>::Random();
  const auto view = a.template selfadjointView<Lower>();
  const Matrix2cd h = view.toDenseMatrix().template cast<std::complex<double>>();
  const Matrix2cd diag = d.template cast<std::complex<double>>().asDiagonal();
  constexpr unsigned int mode = Lower | SelfAdjoint;
  check_diagonal_sum_shape<mode, DiagonalScalar>(view + d.asDiagonal(), h + diag);
  check_diagonal_sum_shape<mode, DiagonalScalar>(d.asDiagonal() - view, diag - h);
}

// dense +/- view is a lazy dense expression. Its value is the dense sum with the densified view: zero outside a
// triangular view's triangle, the mirrored conjugate for a self-adjoint view, and the implicit unit or zero diagonal.
template <unsigned int Mode, typename MatrixType>
void triangular_dense_sum(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using DynamicMatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using OtherOrderMatrixType = Matrix<Scalar, MatrixType::RowsAtCompileTime, MatrixType::ColsAtCompileTime,
                                      MatrixType::IsRowMajor ? ColMajor : RowMajor>;

  const Index rows = m.rows();
  const Index cols = m.cols();
  const MatrixType a = MatrixType::Random(rows, cols);
  const MatrixType t = MatrixType::Random(rows, cols);
  const auto view = internal::make_triangular_base_cwise_view<Mode>(t);
  const MatrixType viewDense = view.toDenseMatrix();

  MatrixType result(rows, cols);
  VERIFY_EVALUATION_COUNT(result.noalias() = a + view, 0);
  VERIFY_IS_EQUAL(result, MatrixType(a + viewDense));
  VERIFY_EVALUATION_COUNT(result.noalias() = view - a, 0);
  VERIFY_IS_EQUAL(result, MatrixType(viewDense - a));
  result = view + a;
  VERIFY_IS_EQUAL(result, MatrixType(viewDense + a));
  result = a - view;
  VERIFY_IS_EQUAL(result, MatrixType(a - viewDense));

  // The sum is an ordinary dense expression: coefficients, compound assignment, nesting, products.
  const Index i = internal::random<Index>(0, rows - 1);
  const Index j = internal::random<Index>(0, cols - 1);
  VERIFY_IS_EQUAL((a + view)(i, j), a(i, j) + viewDense(i, j));
  MatrixType expected = a;
  result = a;
  result += a + view;
  expected += a + viewDense;
  VERIFY_IS_EQUAL(result, expected);
  result -= view - a;
  expected -= viewDense - a;
  VERIFY_IS_EQUAL(result, expected);
  VERIFY_IS_APPROX(MatrixType(Scalar(2) * (a - view) + view), Scalar(2) * (a - viewDense) + viewDense);
  VERIFY_IS_APPROX((a + view) * a.adjoint(), (a + viewDense) * a.adjoint());
  VERIFY_IS_APPROX((view - a).transpose().eval(), (viewDense - a).transpose());

  // Operands of the other storage order, and a view of an expression.
  const OtherOrderMatrixType otherA = a;
  const OtherOrderMatrixType otherT = t;
  result = a + internal::make_triangular_base_cwise_view<Mode>(otherT);
  VERIFY_IS_EQUAL(result, MatrixType(a + viewDense));
  result = view - otherA;
  VERIFY_IS_EQUAL(result, MatrixType(viewDense - a));
  result = a + internal::make_triangular_base_cwise_view<Mode>(t + t);
  VERIFY_IS_EQUAL(result, MatrixType(a + internal::make_triangular_base_cwise_view<Mode>(t + t).toDenseMatrix()));

  // A block as the destination, and a view of a block.
  DynamicMatrixType big = DynamicMatrixType::Random(rows + 2, cols + 3);
  DynamicMatrixType bigExpected = big;
  big.block(1, 2, rows, cols) = a - view;
  bigExpected.block(1, 2, rows, cols) = a - viewDense;
  VERIFY_IS_EQUAL(big, bigExpected);
  big.block(1, 2, rows, cols) += view + a;
  bigExpected.block(1, 2, rows, cols) += viewDense + a;
  VERIFY_IS_EQUAL(big, bigExpected);
  const DynamicMatrixType padded = DynamicMatrixType::Random(rows + 2, cols + 3);
  const auto blockView = internal::make_triangular_base_cwise_view<Mode>(padded.block(1, 2, rows, cols));
  result = blockView + a;
  VERIFY_IS_EQUAL(result, MatrixType(blockView.toDenseMatrix() + a));

  // The destination may be the dense operand and the nested matrix of the view. A triangular view reads only
  // coefficient (i, j) of it, so the sum is evaluated in place. A self-adjoint view also reads (j, i), which makes
  // the sum evaluate into a temporary first unless noalias() promises there is no alias.
  const MatrixType viewOfA = internal::make_triangular_base_cwise_view<Mode>(a).toDenseMatrix();
  result = a;
  result = result + internal::make_triangular_base_cwise_view<Mode>(result);
  VERIFY_IS_EQUAL(result, MatrixType(a + viewOfA));
  result = a;
  result = internal::make_triangular_base_cwise_view<Mode>(result) - t;
  VERIFY_IS_EQUAL(result, MatrixType(viewOfA - t));
  result = a;
  result = t - internal::make_triangular_base_cwise_view<Mode>(result);
  VERIFY_IS_EQUAL(result, MatrixType(t - viewOfA));
  result = a;
  result += internal::make_triangular_base_cwise_view<Mode>(result) + t;
  VERIFY_IS_EQUAL(result, MatrixType(a + (viewOfA + t)));
  result = a;
  result = Scalar(2) * (internal::make_triangular_base_cwise_view<Mode>(result) - t);
  VERIFY_IS_EQUAL(result, MatrixType(Scalar(2) * (viewOfA - t)));
  result = a;
  result = -((t + internal::make_triangular_base_cwise_view<Mode>(result)) + t);
  VERIFY_IS_EQUAL(result, MatrixType(-((t + viewOfA) + t)));

  // The same holds through select(), the array wrappers and a triangular view of the sum. A triangular view of such
  // a sum, assigned alone, zeroes the opposite triangle while the self-adjoint view still reads it.
  using MaskType = Array<bool, MatrixType::RowsAtCompileTime, MatrixType::ColsAtCompileTime>;
  const MatrixType sumOfA = viewOfA + t;
  const MatrixType upperOfSum = sumOfA.template triangularView<Upper>();
  const MaskType mask = MatrixType::Random(rows, cols).real().array() > typename NumTraits<Scalar>::Real(0);
  result = a;
  result =
      t - internal::make_triangular_base_cwise_view<Upper>(internal::make_triangular_base_cwise_view<Mode>(result) + t);
  VERIFY_IS_EQUAL(result, MatrixType(t - upperOfSum));
  result = a;
  result = mask.select(internal::make_triangular_base_cwise_view<Mode>(result) + t, t);
  VERIFY_IS_EQUAL(result, MatrixType(mask.select(sumOfA, t)));
  result = a;
  result.array() = (internal::make_triangular_base_cwise_view<Mode>(result) + t).array() * Scalar(2);
  VERIFY_IS_EQUAL(result, MatrixType(sumOfA * Scalar(2)));
  result = a;
  result = ((internal::make_triangular_base_cwise_view<Mode>(result) + t).array() * t.array()).matrix();
  VERIFY_IS_APPROX(result, MatrixType(sumOfA.cwiseProduct(t)));
  result = a;
  result = (internal::make_triangular_base_cwise_view<Mode>(result) + t).template triangularView<Upper>();
  VERIFY_IS_EQUAL(result, upperOfSum);
  result = a;
  result = (t - internal::make_triangular_base_cwise_view<Mode>(result)).template triangularView<StrictlyLower>();
  VERIFY_IS_EQUAL(result, MatrixType(MatrixType(t - viewOfA).template triangularView<StrictlyLower>()));

  EIGEN_IF_CONSTEXPR (MatrixType::SizeAtCompileTime == Dynamic) {
    const int temporaries = (Mode & SelfAdjoint) != 0 ? 1 : 0;
    VERIFY_EVALUATION_COUNT(result = a + view, temporaries);
    VERIFY_EVALUATION_COUNT(result = Scalar(2) * (a - view), temporaries);
    VERIFY_EVALUATION_COUNT(result = mask.select(a + view, t), temporaries);
    VERIFY_EVALUATION_COUNT(result = (a + view).template triangularView<Upper>(), temporaries);
  }
}

// A product nested in the view is evaluated once, and before the destination is written. The view is rebuilt by
// each evaluator an enclosing expression makes (one per column of a column-wise reduction), so a view that did not
// ask for evaluation before nesting would redo the product each time, and the Dense + Diagonal assignment would read
// the destination while writing it.
template <unsigned int Mode, typename MatrixType>
void triangular_dense_sum_nested_product(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  const Index n = m.rows();
  const MatrixType x = MatrixType::Random(n, n);
  const MatrixType y = MatrixType::Random(n, n);
  const MatrixType z = MatrixType::Random(n, n);
  const Matrix<Scalar, MatrixType::RowsAtCompileTime, 1> d =
      Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>::Random(n);
  const MatrixType yz = y * z;
  const MatrixType viewDense = internal::make_triangular_base_cwise_view<Mode>(yz).toDenseMatrix();
  const MatrixType denseSum = x + viewDense;

  EIGEN_IF_CONSTEXPR (MatrixType::SizeAtCompileTime == Dynamic) {
    // The product, and the sum that the column-wise reduction nests as a temporary. Not one product per column.
    Matrix<Scalar, 1, Dynamic> sums(n);
    VERIFY_EVALUATION_COUNT(sums = (x + internal::make_triangular_base_cwise_view<Mode>(y * z)).colwise().sum(), 2);
    VERIFY_IS_APPROX(sums, denseSum.colwise().sum());
  }

  // The destination is the left operand of the nested product.
  MatrixType c = y;
  c = (x + internal::make_triangular_base_cwise_view<Mode>(c * z)) + d.asDiagonal();
  VERIFY_IS_APPROX(c, MatrixType(x + internal::make_triangular_base_cwise_view<Mode>(y * z).toDenseMatrix() +
                                 MatrixType(d.asDiagonal())));
  c = z;
  c = (internal::make_triangular_base_cwise_view<Mode>(y * c) - x) - d.asDiagonal();
  VERIFY_IS_APPROX(c, MatrixType(internal::make_triangular_base_cwise_view<Mode>(y * z).toDenseMatrix() - x -
                                 MatrixType(d.asDiagonal())));
}

// A real dense operand with a complex view, and a 1x1 view.
template <int>
void triangular_dense_sum_mixed() {
  const MatrixXd a = MatrixXd::Random(5, 5);
  const MatrixXcd t = MatrixXcd::Random(5, 5);
  MatrixXcd result = a + t.triangularView<UnitUpper>();
  VERIFY_IS_EQUAL(result, MatrixXcd(a + t.triangularView<UnitUpper>().toDenseMatrix()));
  result = t.selfadjointView<Lower>() - a;
  VERIFY_IS_EQUAL(result, MatrixXcd(t.selfadjointView<Lower>().toDenseMatrix() - a));

  const Matrix<float, 1, 1> a1 = Matrix<float, 1, 1>::Random();
  const Matrix<float, 1, 1> t1 = Matrix<float, 1, 1>::Random();
  VERIFY_IS_EQUAL((a1 + t1.triangularView<Upper>()).sum(), a1(0) + t1(0));
  VERIFY_IS_EQUAL((a1 - t1.triangularView<UnitLower>()).sum(), a1(0) - 1.0f);
  VERIFY_IS_EQUAL((t1.triangularView<StrictlyUpper>() - a1).sum(), -a1(0));

  // A self-adjoint view of Random(), which returns a new value on each read, reads each stored coefficient once.
  const MatrixXd symmetric = MatrixXd::Zero(5, 5) + MatrixXd::Random(5, 5).selfadjointView<Upper>();
  VERIFY_IS_EQUAL(symmetric, MatrixXd(symmetric.transpose()));
  const MatrixXcd hermitian = MatrixXcd::Random(5, 5).selfadjointView<Lower>() - MatrixXcd::Zero(5, 5);
  VERIFY_IS_EQUAL(MatrixXcd(hermitian.triangularView<StrictlyUpper>()),
                  MatrixXcd(hermitian.adjoint().triangularView<StrictlyUpper>()));

  // A triangular view of the transposed destination aliases it as a.transpose() does, and debug builds report it.
  const MatrixXd b = MatrixXd::Random(5, 5);
  MatrixXd r = b;
  VERIFY_RAISES_ASSERT(r = r.triangularView<Lower>().transpose() + a);
  VERIFY_RAISES_ASSERT(r = a - r.transpose().triangularView<StrictlyUpper>());
  VERIFY_IS_EQUAL(r, b);
  r = b.triangularView<Lower>().transpose() + a;
  VERIFY_IS_EQUAL(r, MatrixXd(b.triangularView<Lower>().toDenseMatrix().transpose() + a));

  // A vector-shaped view has no linear access; its coefficients are read by (row, column).
  using Vector4 = Matrix<double, 4, 1>;
  using RowVector4 = Matrix<double, 1, 4>;
  const Vector4 av = Vector4::Random();
  const Vector4 tv = Vector4::Random();
  const Vector4 tvDense = tv.triangularView<Upper>().toDenseMatrix();
  VERIFY_IS_EQUAL((av + tv.triangularView<Upper>()).eval(), Vector4(av + tvDense));
  VERIFY_IS_EQUAL((tv.triangularView<Upper>() - av)(2, 0), tvDense(2) - av(2));
  const RowVector4 aw = av.transpose();
  const RowVector4 tw = tv.transpose();
  VERIFY_IS_EQUAL((aw - tw.triangularView<UnitLower>()).eval(),
                  RowVector4(aw - tw.triangularView<UnitLower>().toDenseMatrix()));
}

template <typename MatrixType>
void triangular_deprecated(const MatrixType& m) {
  Index rows = m.rows();
  Index cols = m.cols();
  MatrixType m1, m2, m3, m4;
  m1.setRandom(rows, cols);
  m2.setRandom(rows, cols);
  m3 = m1;
  m4 = m2;
  // deprecated method:
  m1.template triangularView<Eigen::Upper>().swap(m2);
  // use this method instead:
  m3.template triangularView<Eigen::Upper>().swap(m4.template triangularView<Eigen::Upper>());
  VERIFY_IS_APPROX(m1, m3);
  VERIFY_IS_APPROX(m2, m4);
  // deprecated method:
  m1.template triangularView<Eigen::Lower>().swap(m4);
  // use this method instead:
  m3.template triangularView<Eigen::Lower>().swap(m2.template triangularView<Eigen::Lower>());
  VERIFY_IS_APPROX(m1, m3);
  VERIFY_IS_APPROX(m2, m4);
}

template <typename MatrixType>
void triangular_square(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;

  triangular_scalar_multiply_sfinae<MatrixType>();
  triangular_structured_sum<Upper>(m);
  triangular_structured_sum<Lower>(m);
  triangular_structured_sum<StrictlyUpper>(m);
  triangular_structured_sum<StrictlyLower>(m);
  triangular_permutation_products(m);
  triangular_diagonal_sum<Upper>(m);
  triangular_diagonal_sum<Lower>(m);
  triangular_diagonal_sum<Upper | SelfAdjoint>(m);
  triangular_diagonal_sum<Lower | SelfAdjoint>(m);
  triangular_dense_sum<Upper>(m);
  triangular_dense_sum<Lower>(m);
  triangular_dense_sum<StrictlyUpper>(m);
  triangular_dense_sum<StrictlyLower>(m);
  triangular_dense_sum<UnitUpper>(m);
  triangular_dense_sum<UnitLower>(m);
  triangular_dense_sum<Upper | SelfAdjoint>(m);
  triangular_dense_sum<Lower | SelfAdjoint>(m);
  triangular_dense_sum_nested_product<Upper>(m);
  triangular_dense_sum_nested_product<UnitLower>(m);
  triangular_dense_sum_nested_product<Lower | SelfAdjoint>(m);
  triangular_setters(m);

  RealScalar largerEps = 10 * test_precision<RealScalar>();

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols), m3(rows, cols), m4(rows, cols),
             r1(rows, cols), r2(rows, cols);
  VectorType v2 = VectorType::Random(rows);
  VectorType v3 = VectorType::Zero(rows);

  MatrixType m1up = m1.template triangularView<Upper>();
  MatrixType m2up = m2.template triangularView<Upper>();

  if (rows * cols > 1) {
    VERIFY(m1up.isUpperTriangular());
    VERIFY(m2up.transpose().isLowerTriangular());
    VERIFY(!m2.isLowerTriangular());
  }

  //   VERIFY_IS_APPROX(m1up.transpose() * m2, m1.upper().transpose().lower() * m2);

  // test overloaded operator+=
  r1.setZero();
  r2.setZero();
  r1.template triangularView<Upper>() += m1;
  r2 += m1up;
  VERIFY_IS_APPROX(r1, r2);

  // test overloaded operator=
  m1.setZero();
  m1.template triangularView<Upper>() = m2.transpose() + m2;
  m3 = m2.transpose() + m2;
  VERIFY_IS_APPROX(m3.template triangularView<Lower>().transpose().toDenseMatrix(), m1);

  // test overloaded operator=
  m1.setZero();
  m1.template triangularView<Lower>() = m2.transpose() + m2;
  VERIFY_IS_APPROX(m3.template triangularView<Lower>().toDenseMatrix(), m1);

  VERIFY_IS_APPROX(m3.template triangularView<Lower>().conjugate().toDenseMatrix(),
                   m3.conjugate().template triangularView<Lower>().toDenseMatrix());

  m1 = MatrixType::Random(rows, cols);
  for (int i = 0; i < rows; ++i)
    if (numext::abs2(m1(i, i)) < RealScalar(1e-1)) m1(i, i) = Scalar(1);

  Transpose<MatrixType> trm4(m4);
  // test back and forward substitution with a vector as the rhs
  m3 = m1.template triangularView<Upper>();
  v3 = m3.adjoint() * (m1.adjoint().template triangularView<Lower>().solve(v2));
  VERIFY(v2.isApprox(v3, largerEps));
  m3 = m1.template triangularView<Lower>();
  v3 = m3.transpose() * (m1.transpose().template triangularView<Upper>().solve(v2));
  VERIFY(v2.isApprox(v3, largerEps));
  m3 = m1.template triangularView<Upper>();
  v3 = m3 * (m1.template triangularView<Upper>().solve(v2));
  VERIFY(v2.isApprox(v3, largerEps));
  m3 = m1.template triangularView<Lower>();
  v3 = m3.conjugate() * (m1.conjugate().template triangularView<Lower>().solve(v2));
  VERIFY(v2.isApprox(v3, largerEps));

  // test back and forward substitution with a matrix as the rhs
  m3 = m1.template triangularView<Upper>();
  m4 = m3.adjoint() * (m1.adjoint().template triangularView<Lower>().solve(m2));
  VERIFY(m2.isApprox(m4, largerEps));
  m3 = m1.template triangularView<Lower>();
  m4 = m3.transpose() * (m1.transpose().template triangularView<Upper>().solve(m2));
  VERIFY(m2.isApprox(m4, largerEps));
  m3 = m1.template triangularView<Upper>();
  m4 = m3 * (m1.template triangularView<Upper>().solve(m2));
  VERIFY(m2.isApprox(m4, largerEps));
  m3 = m1.template triangularView<Lower>();
  m4 = m3.conjugate() * (m1.conjugate().template triangularView<Lower>().solve(m2));
  VERIFY(m2.isApprox(m4, largerEps));

  // check M * inv(L) using in place API
  m4 = m3;
  m1.transpose().template triangularView<Eigen::Upper>().solveInPlace(trm4);
  VERIFY_IS_APPROX(m4 * m1.template triangularView<Eigen::Lower>(), m3);

  // check M * inv(U) using in place API
  m3 = m1.template triangularView<Upper>();
  m4 = m3;
  m3.transpose().template triangularView<Eigen::Lower>().solveInPlace(trm4);
  VERIFY_IS_APPROX(m4 * m1.template triangularView<Eigen::Upper>(), m3);

  // check solve with unit diagonal
  m3 = m1.template triangularView<UnitUpper>();
  VERIFY(m2.isApprox(m3 * (m1.template triangularView<UnitUpper>().solve(m2)), largerEps));

  //   VERIFY((  m1.template triangularView<Upper>()
  //           * m2.template triangularView<Upper>()).isUpperTriangular());

  // test swap
  m1.setOnes();
  m2.setZero();
  m2.template triangularView<Upper>().swap(m1.template triangularView<Eigen::Upper>());
  m3.setZero();
  m3.template triangularView<Upper>().setOnes();
  VERIFY_IS_APPROX(m2, m3);

  m1.setRandom();
  m3 = m1.template triangularView<Upper>();
  Matrix<Scalar, MatrixType::ColsAtCompileTime, Dynamic> m5(cols, internal::random<int>(1, 20));
  m5.setRandom();
  Matrix<Scalar, Dynamic, MatrixType::RowsAtCompileTime> m6(internal::random<int>(1, 20), rows);
  m6.setRandom();
  VERIFY_IS_APPROX(m1.template triangularView<Upper>() * m5, m3 * m5);
  VERIFY_IS_APPROX(m6 * m1.template triangularView<Upper>(), m6 * m3);
  triangular_scalar_multiply<Upper>(m1);
  triangular_scalar_multiply<Lower>(m1);
  triangular_scalar_multiply<StrictlyUpper>(m1);
  triangular_scalar_multiply<StrictlyLower>(m1);

  m1up = m1.template triangularView<Upper>();
  VERIFY_IS_APPROX(m1.template selfadjointView<Upper>().template triangularView<Upper>().toDenseMatrix(), m1up);
  VERIFY_IS_APPROX(m1up.template selfadjointView<Upper>().template triangularView<Upper>().toDenseMatrix(), m1up);
  VERIFY_IS_APPROX(m1.template selfadjointView<Upper>().template triangularView<Lower>().toDenseMatrix(),
                   m1up.adjoint());
  VERIFY_IS_APPROX(m1up.template selfadjointView<Upper>().template triangularView<Lower>().toDenseMatrix(),
                   m1up.adjoint());

  VERIFY_IS_APPROX(m1.template selfadjointView<Upper>().diagonal(), m1.diagonal());

  m3.setRandom();
  const MatrixType& m3c(m3);
  VERIFY(is_same_type(m3c.template triangularView<Lower>(),
                      m3.template triangularView<Lower>().template conjugateIf<false>()));
  VERIFY(is_same_type(m3c.template triangularView<Lower>().conjugate(),
                      m3.template triangularView<Lower>().template conjugateIf<true>()));
  VERIFY_IS_APPROX(m3.template triangularView<Lower>().template conjugateIf<true>().toDenseMatrix(),
                   m3.conjugate().template triangularView<Lower>().toDenseMatrix());
  VERIFY_IS_APPROX(m3.template triangularView<Lower>().template conjugateIf<false>().toDenseMatrix(),
                   m3.template triangularView<Lower>().toDenseMatrix());

  VERIFY(is_same_type(m3c.template selfadjointView<Lower>(),
                      m3.template selfadjointView<Lower>().template conjugateIf<false>()));
  VERIFY(is_same_type(m3c.template selfadjointView<Lower>().conjugate(),
                      m3.template selfadjointView<Lower>().template conjugateIf<true>()));
  VERIFY_IS_APPROX(m3.template selfadjointView<Lower>().template conjugateIf<true>().toDenseMatrix(),
                   m3.conjugate().template selfadjointView<Lower>().toDenseMatrix());
  VERIFY_IS_APPROX(m3.template selfadjointView<Lower>().template conjugateIf<false>().toDenseMatrix(),
                   m3.template selfadjointView<Lower>().toDenseMatrix());
}

template <typename MatrixType>
void triangular_rect(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  enum { Rows = MatrixType::RowsAtCompileTime, Cols = MatrixType::ColsAtCompileTime };

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols), m3(rows, cols), m4(rows, cols),
             r1(rows, cols), r2(rows, cols);

  MatrixType m1up = m1.template triangularView<Upper>();
  MatrixType m2up = m2.template triangularView<Upper>();

  if (rows > 1 && cols > 1) {
    VERIFY(m1up.isUpperTriangular());
    VERIFY(m2up.transpose().isLowerTriangular());
    VERIFY(!m2.isLowerTriangular());
  }

  // test overloaded operator+=
  r1.setZero();
  r2.setZero();
  r1.template triangularView<Upper>() += m1;
  r2 += m1up;
  VERIFY_IS_APPROX(r1, r2);

  // test overloaded operator=
  m1.setZero();
  m1.template triangularView<Upper>() = 3 * m2;
  m3 = 3 * m2;
  VERIFY_IS_APPROX(m3.template triangularView<Upper>().toDenseMatrix(), m1);

  m1.setZero();
  m1.template triangularView<Lower>() = 3 * m2;
  VERIFY_IS_APPROX(m3.template triangularView<Lower>().toDenseMatrix(), m1);

  m1.setZero();
  m1.template triangularView<StrictlyUpper>() = 3 * m2;
  VERIFY_IS_APPROX(m3.template triangularView<StrictlyUpper>().toDenseMatrix(), m1);

  m1.setZero();
  m1.template triangularView<StrictlyLower>() = 3 * m2;
  VERIFY_IS_APPROX(m3.template triangularView<StrictlyLower>().toDenseMatrix(), m1);
  triangular_scalar_multiply<Upper>(m1);
  triangular_scalar_multiply<Lower>(m1);
  triangular_scalar_multiply<StrictlyUpper>(m1);
  triangular_scalar_multiply<StrictlyLower>(m1);
  triangular_structured_sum<Upper>(m1);
  triangular_structured_sum<Lower>(m1);
  triangular_structured_sum<StrictlyUpper>(m1);
  triangular_structured_sum<StrictlyLower>(m1);
  triangular_dense_sum<Upper>(m1);
  triangular_dense_sum<Lower>(m1);
  triangular_dense_sum<StrictlyUpper>(m1);
  triangular_dense_sum<StrictlyLower>(m1);
  triangular_dense_sum<UnitUpper>(m1);
  triangular_dense_sum<UnitLower>(m1);
  triangular_setters(m1);
  m1.setRandom();
  m2 = m1.template triangularView<Upper>();
  VERIFY(m2.isUpperTriangular());
  VERIFY(!m2.isLowerTriangular());
  m2 = m1.template triangularView<StrictlyUpper>();
  VERIFY(m2.isUpperTriangular());
  VERIFY(m2.diagonal().isMuchSmallerThan(RealScalar(1)));
  m2 = m1.template triangularView<UnitUpper>();
  VERIFY(m2.isUpperTriangular());
  m2.diagonal().array() -= Scalar(1);
  VERIFY(m2.diagonal().isMuchSmallerThan(RealScalar(1)));
  m2 = m1.template triangularView<Lower>();
  VERIFY(m2.isLowerTriangular());
  VERIFY(!m2.isUpperTriangular());
  m2 = m1.template triangularView<StrictlyLower>();
  VERIFY(m2.isLowerTriangular());
  VERIFY(m2.diagonal().isMuchSmallerThan(RealScalar(1)));
  m2 = m1.template triangularView<UnitLower>();
  VERIFY(m2.isLowerTriangular());
  m2.diagonal().array() -= Scalar(1);
  VERIFY(m2.diagonal().isMuchSmallerThan(RealScalar(1)));
  // test swap
  m1.setOnes();
  m2.setZero();
  m2.template triangularView<Upper>().swap(m1.template triangularView<Eigen::Upper>());
  m3.setZero();
  m3.template triangularView<Upper>().setOnes();
  VERIFY_IS_APPROX(m2, m3);
}

// isLowerTriangular() and isUpperTriangular() must inspect every off-diagonal coefficient. In a wide matrix the
// columns past the diagonal block are strictly upper down to their last row, which an off-by-one row bound in
// isLowerTriangular() used to skip.
template <typename MatrixType>
void triangular_predicates(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;

  const Index rows = m.rows();
  const Index cols = m.cols();

  const MatrixType m1 = MatrixType::Random(rows, cols);
  const MatrixType lower = m1.template triangularView<Lower>();
  const MatrixType upper = m1.template triangularView<Upper>();
  VERIFY(lower.isLowerTriangular());
  VERIFY(upper.isUpperTriangular());

  MatrixType diag = MatrixType::Zero(rows, cols);
  diag.diagonal().setConstant(Scalar(1));
  VERIFY(diag.isLowerTriangular());
  VERIFY(diag.isUpperTriangular());

  // A single large coefficient off the diagonal must be caught by exactly one of the two predicates, wherever it sits.
  const Scalar offending = Scalar(100);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) {
      if (i == j) continue;
      MatrixType m2 = diag;
      m2(i, j) = offending;
      if (i < j) {
        VERIFY(!m2.isLowerTriangular());
        VERIFY(m2.isUpperTriangular());
      } else {
        VERIFY(!m2.isUpperTriangular());
        VERIFY(m2.isLowerTriangular());
      }
    }
}

// Test triangular solve and product at sizes that exercise GEBP blocking.
// The standard test caps at maxsize=20, which never triggers the blocked code paths
// in TriangularSolverMatrix.h (requires size >= 48 with EIGEN_DEBUG_SMALL_PRODUCT_BLOCKS).
template <int>
void triangular_at_blocking_boundaries() {
  using Scalar = double;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;

  const int sizes[] = {47, 48, 49, 64, 96, 128};
  for (int si = 0; si < 6; ++si) {
    int n = sizes[si];
    Mat m1 = Mat::Random(n, n);
    // Make well-conditioned: dominant diagonal
    for (int i = 0; i < n; ++i) m1(i, i) += Scalar(n);

    Vec v = Vec::Random(n);
    Mat rhs = Mat::Random(n, 5);

    // Upper triangular solve with vector
    Mat U = m1.triangularView<Upper>();
    Vec x = m1.triangularView<Upper>().solve(v);
    VERIFY_IS_APPROX(U * x, v);

    // Lower triangular solve with vector
    Mat L = m1.triangularView<Lower>();
    x = m1.triangularView<Lower>().solve(v);
    VERIFY_IS_APPROX(L * x, v);

    // Upper triangular solve with matrix rhs
    Mat X = m1.triangularView<Upper>().solve(rhs);
    VERIFY_IS_APPROX(U * X, rhs);

    // Lower triangular solve with matrix rhs
    X = m1.triangularView<Lower>().solve(rhs);
    VERIFY_IS_APPROX(L * X, rhs);

    // Triangular product
    Mat prod = m1.triangularView<Upper>() * rhs;
    VERIFY_IS_APPROX(prod, U * rhs);
    prod = rhs.transpose() * m1.triangularView<Upper>();
    VERIFY_IS_APPROX(prod, rhs.transpose() * U);
  }

  // Also test with float and RowMajor
  {
    using RMat = Matrix<float, Dynamic, Dynamic, RowMajor>;
    using FVec = Matrix<float, Dynamic, 1>;
    for (int si = 0; si < 6; ++si) {
      int n = sizes[si];
      RMat m1 = RMat::Random(n, n);
      for (int i = 0; i < n; ++i) m1(i, i) += float(n);

      FVec v = FVec::Random(n);
      RMat U = m1.triangularView<Upper>();
      FVec x = m1.triangularView<Upper>().solve(v);
      VERIFY_IS_APPROX(U * x, v);

      RMat L = m1.triangularView<Lower>();
      x = m1.triangularView<Lower>().solve(v);
      VERIFY_IS_APPROX(L * x, v);
    }
  }
}

// nestedExpression() on a non-const view keeps the operand's constness: callable for a const operand, writable for a
// mutable one.
template <typename = void>
void triangular_nested_expression() {
  const Matrix3d a = Matrix3d::Identity();
  auto lower = a.triangularView<Lower>();
  VERIFY(&lower.nestedExpression() == &a);
  Matrix3d b = Matrix3d::Zero();
  auto upper = b.triangularView<Upper>();
  upper.nestedExpression()(0, 1) = 1;
  VERIFY_IS_EQUAL(b(0, 1), 1.0);
}

void bug_159() {
  Matrix3d m = Matrix3d::Random().triangularView<Lower>();
  EIGEN_UNUSED_VARIABLE(m);
}

template <int Options>
void triangular_empty_extents() {
  using Mat = Matrix<double, Dynamic, Dynamic, Options>;
  const Index huge = NumTraits<Index>::highest() / 2;
  for (const Index rows : {Index(0), huge}) {
    const Index cols = rows == 0 ? huge : 0;
    Mat src(rows, cols), dst;
    VERIFY(src.isUpperTriangular());
    VERIFY(src.isLowerTriangular());
    dst = src.template triangularView<Upper>();
    VERIFY_IS_EQUAL(dst.rows(), rows);
    VERIFY_IS_EQUAL(dst.cols(), cols);
    dst.template triangularView<Lower>() = src;
    dst.template triangularView<Upper>().setZero();
    dst.template triangularView<Lower>().setConstant(1.0);
  }
}

#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) && !defined(_M_FP_FAST)
template <unsigned int Mode, typename Tri, typename Vec>
void verify_triangular_solve_left_paths(const Tri& tri, const Vec& rhs, const Vec& expected) {
  using Scalar = typename Vec::Scalar;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const auto view = tri.template triangularView<Mode>();

  const Vec v_out = view.solve(rhs);
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): solveInPlace writes through a const reference.
  Vec v_in = rhs;
  view.solveInPlace(v_in);

  const Mat m1_out = view.solve(Mat(rhs));
  Mat m1_in = rhs;
  view.solveInPlace(m1_in);

  const Mat m2_out = view.solve(Mat(rhs.replicate(1, 2)));

  VERIFY_IS_CWISE_EQUAL(m2_out.col(0), expected);
  VERIFY_IS_CWISE_EQUAL(v_out, m2_out.col(0));
  VERIFY_IS_CWISE_EQUAL(v_in, m2_out.col(0));
  VERIFY_IS_CWISE_EQUAL(m1_out.col(0), m2_out.col(0));
  VERIFY_IS_CWISE_EQUAL(m1_in.col(0), m2_out.col(0));
}

template <unsigned int Mode, typename Tri, typename Vec>
void verify_triangular_solve_right_paths(const Tri& tri, const Vec& rhs, const Vec& expected) {
  using Scalar = typename Vec::Scalar;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const auto view = tri.template triangularView<Mode>();

  RowVec rv_in = rhs.transpose();
  view.template solveInPlace<OnTheRight>(rv_in);

  Mat r1_in = rhs.transpose();
  view.template solveInPlace<OnTheRight>(r1_in);

  Mat r2_in = rhs.transpose().replicate(2, 1);
  view.template solveInPlace<OnTheRight>(r2_in);

  VERIFY_IS_CWISE_EQUAL(r2_in.row(0), expected.transpose());
  VERIFY_IS_CWISE_EQUAL(rv_in, r2_in.row(0));
  VERIFY_IS_CWISE_EQUAL(r1_in.row(0), r2_in.row(0));
}

// Non-unit triangular solves must divide zero right-hand sides by 0 or NaN diagonals so that 0/0 and 0/NaN yield NaN
// consistently across vector, 1-column dynamic matrix, multi-column matrix, and fixed-size unrolled paths.
template <unsigned int Mode, typename Tri>
void triangular_solve_singular_zero_rhs_mode(const Tri& tri, bool all_bad, Index bad_index) {
  using Scalar = typename Tri::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const Index n = tri.rows();
  const Scalar nan((std::numeric_limits<RealScalar>::quiet_NaN)());
  const auto make_expected = [&](bool on_right) {
    Vec expected = Vec::Zero(n);
    if ((Mode & UnitDiag) != 0) return expected;
    const bool forward = ((Mode & Lower) == Lower) != on_right;
    for (Index i = 0; i < n; ++i) {
      if (all_bad || (forward ? i >= bad_index : i <= bad_index)) expected(i) = nan;
    }
    return expected;
  };

  const Vec zero = Vec::Zero(n);
  verify_triangular_solve_left_paths<Mode>(tri, zero, make_expected(false));
  verify_triangular_solve_right_paths<Mode>(tri, zero, make_expected(true));
}

// Nonzero right-hand sides that divide to zero against an infinite diagonal or a diagonal above 1 / min must still
// update the remaining entries of the column so off-diagonal NaN/Inf propagate as in the matrix and unrolled solvers.
template <unsigned int Mode, typename Tri>
void triangular_solve_nonzero_rhs_zero_quotient_mode(const Tri& tri, Index diag_index,
                                                     const typename Tri::Scalar& rhs_val) {
  using Scalar = typename Tri::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const Index n = tri.rows();
  const Scalar nan((std::numeric_limits<RealScalar>::quiet_NaN)());
  Vec rhs = Vec::Ones(n);
  rhs(diag_index) = rhs_val;
  Vec expected = Vec::Ones(n);
  expected(diag_index) = Scalar(0);
  if ((Mode & Lower) == Lower)
    expected.tail(n - diag_index - 1).setConstant(nan);
  else
    expected.head(diag_index).setConstant(nan);

  verify_triangular_solve_left_paths<Mode>(tri, rhs, expected);

  // OnTheRight: transpose both the triangle and the mode so the solved system is identical.
  constexpr unsigned int RightMode = ((Mode & Lower) == Lower ? Upper : Lower) | (Mode & UnitDiag);
  const Tri tri_right = tri.transpose();
  verify_triangular_solve_right_paths<RightMode>(tri_right, rhs, expected);
}
#endif

template <typename Scalar, int StorageOrder>
void triangular_solve_singular_zero_rhs() {
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) && !defined(_M_FP_FAST)
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const Scalar nan((std::numeric_limits<RealScalar>::quiet_NaN)());

  for (const Scalar& bad : {Scalar(0), nan}) {
    // n = 2 stays within one panel; n = 10 spans two panels.
    for (Index n : {Index(2), Index(10)}) {
      Tri all_bad = Tri::Zero(n, n);
      all_bad.diagonal().setConstant(bad);
      triangular_solve_singular_zero_rhs_mode<Lower>(all_bad, true, 0);
      triangular_solve_singular_zero_rhs_mode<Upper>(all_bad, true, 0);
      triangular_solve_singular_zero_rhs_mode<UnitLower>(all_bad, true, 0);
      triangular_solve_singular_zero_rhs_mode<UnitUpper>(all_bad, true, 0);

      for (Index k : {Index(0), n - 1}) {
        Tri single_bad = Tri::Identity(n, n);
        single_bad(k, k) = bad;
        triangular_solve_singular_zero_rhs_mode<Lower>(single_bad, false, k);
        triangular_solve_singular_zero_rhs_mode<Upper>(single_bad, false, k);
        triangular_solve_singular_zero_rhs_mode<UnitLower>(single_bad, false, k);
        triangular_solve_singular_zero_rhs_mode<UnitUpper>(single_bad, false, k);
      }
    }

    // Fixed-size 2x2 triangle: 1-column dynamic Matrix RHS must match both fixed-size unrolled Vector and 2-column RHS.
    using FixedTri = Matrix<Scalar, 2, 2, StorageOrder>;
    using FixedVec = Matrix<Scalar, 2, 1>;
    FixedTri fixed_tri = FixedTri::Zero();
    fixed_tri.diagonal().setConstant(bad);
    const FixedVec fixed_zero = FixedVec::Zero();
    const FixedVec fixed_expected = FixedVec::Constant(nan);
    verify_triangular_solve_left_paths<Lower>(fixed_tri, fixed_zero, fixed_expected);
    verify_triangular_solve_left_paths<Upper>(fixed_tri, fixed_zero, fixed_expected);
  }
#endif
}

template <typename Scalar, int StorageOrder>
void triangular_solve_nonzero_rhs_zero_quotient() {
#if !(defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) && !defined(_M_FP_FAST)
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Tri = Matrix<Scalar, Dynamic, Dynamic, StorageOrder>;
  const Scalar nan((std::numeric_limits<RealScalar>::quiet_NaN)());
  const Scalar inf((std::numeric_limits<RealScalar>::infinity)());
  const RealScalar smallest = (std::numeric_limits<RealScalar>::min)();
  const RealScalar huge = (std::numeric_limits<RealScalar>::max)() / RealScalar(2);

  struct Case {
    Scalar diag;
    Scalar rhs;
  };
  const Case cases[] = {{Scalar(huge), Scalar(smallest)}, {inf, Scalar(1)}};

  for (const Case& c : cases) {
    VERIFY(!internal::has_safe_reciprocal(c.diag));
    for (const Scalar& offdiag_val : {nan, inf}) {
      // n = 2 stays within one panel; n = 10 spans two panels (testing both the first and second panels).
      for (Index n : {Index(2), Index(10)}) {
        const Index lower_indices[2] = {Index(0), n - 2};
        const int num_idx = n > 2 ? 2 : 1;
        for (int idx = 0; idx < num_idx; ++idx) {
          const Index k_low = lower_indices[idx];
          Tri lower = Tri::Identity(n, n);
          lower(k_low, k_low) = c.diag;
          lower(k_low + 1, k_low) = offdiag_val;
          triangular_solve_nonzero_rhs_zero_quotient_mode<Lower>(lower, k_low, c.rhs);

          const Index k_up = n - 1 - k_low;
          Tri upper = Tri::Identity(n, n);
          upper(k_up, k_up) = c.diag;
          upper(k_up - 1, k_up) = offdiag_val;
          triangular_solve_nonzero_rhs_zero_quotient_mode<Upper>(upper, k_up, c.rhs);
        }
      }

      // Fixed-size 2x2 triangle: 1-column dynamic Matrix RHS must match fixed-size unrolled Vector and 2-column RHS.
      using FixedTri = Matrix<Scalar, 2, 2, StorageOrder>;
      using FixedVec = Matrix<Scalar, 2, 1>;
      FixedTri fixed_lower = FixedTri::Identity();
      fixed_lower(0, 0) = c.diag;
      fixed_lower(1, 0) = offdiag_val;
      verify_triangular_solve_left_paths<Lower>(fixed_lower, FixedVec(c.rhs, Scalar(1)), FixedVec(Scalar(0), nan));

      FixedTri fixed_upper = FixedTri::Identity();
      fixed_upper(1, 1) = c.diag;
      fixed_upper(0, 1) = offdiag_val;
      verify_triangular_solve_left_paths<Upper>(fixed_upper, FixedVec(Scalar(1), c.rhs), FixedVec(nan, Scalar(0)));
    }
  }
#endif
}

EIGEN_DECLARE_TEST(triangular) {
  int maxsize = (std::min)(EIGEN_TEST_MAX_SIZE, 20);
  for (int i = 0; i < g_repeat; i++) {
    int r = internal::random<int>(2, maxsize);
    TEST_SET_BUT_UNUSED_VARIABLE(r);
    int c = internal::random<int>(2, maxsize);
    TEST_SET_BUT_UNUSED_VARIABLE(c);

    CALL_SUBTEST_1(triangular_square(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(triangular_square(Matrix<float, 2, 2>()));
    CALL_SUBTEST_3(triangular_square(Matrix3d()));
    CALL_SUBTEST_4(triangular_square(Matrix<std::complex<float>, 8, 8>()));
    CALL_SUBTEST_5(triangular_square(MatrixXcd(r, r)));
    CALL_SUBTEST_6(triangular_square(Matrix<float, Dynamic, Dynamic, RowMajor>(r, r)));

    CALL_SUBTEST_7(triangular_rect(Matrix<float, 4, 5>()));
    CALL_SUBTEST_8(triangular_rect(Matrix<double, 6, 2>()));
    CALL_SUBTEST_9(triangular_rect(MatrixXcf(r, c)));
    CALL_SUBTEST_5(triangular_rect(MatrixXcd(r, c)));
    CALL_SUBTEST_6(triangular_rect(Matrix<float, Dynamic, Dynamic, RowMajor>(r, c)));

    CALL_SUBTEST_100(triangular_deprecated(Matrix<float, 5, 7>()));
    CALL_SUBTEST_100(triangular_deprecated(MatrixXd(r, c)));

    // isLowerTriangular()/isUpperTriangular() on wide, tall and square shapes, including the 1xN and Nx1 edges.
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(2, 3)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(3, 2)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(3, 3)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(1, 4)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(4, 1)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXd(1, 1)));
    CALL_SUBTEST_12(triangular_predicates(Matrix<float, 2, 5>()));
    CALL_SUBTEST_12(triangular_predicates(Matrix<double, 5, 2>()));
    CALL_SUBTEST_12(triangular_predicates(Matrix<std::complex<float>, 3, 7>()));
    CALL_SUBTEST_12(triangular_predicates(MatrixXcd(r, c)));
    CALL_SUBTEST_12(triangular_predicates(MatrixXcd(c, r)));
    CALL_SUBTEST_12(triangular_predicates(Matrix<float, Dynamic, Dynamic, RowMajor>(2, 5)));
    CALL_SUBTEST_12(triangular_predicates(Matrix<float, Dynamic, Dynamic, RowMajor>(r, c)));
  }

  CALL_SUBTEST_12(triangular_empty_extents<ColMajor>());
  CALL_SUBTEST_12(triangular_empty_extents<RowMajor>());
  CALL_SUBTEST_1(bug_159());
  CALL_SUBTEST_1(triangular_nested_expression<>());
  CALL_SUBTEST_1(triangular_dense_sum_mixed<0>());
  CALL_SUBTEST_2((triangular_solve_singular_zero_rhs<float, ColMajor>()));
  CALL_SUBTEST_2((triangular_solve_singular_zero_rhs<float, RowMajor>()));
  CALL_SUBTEST_2((triangular_solve_nonzero_rhs_zero_quotient<float, ColMajor>()));
  CALL_SUBTEST_2((triangular_solve_nonzero_rhs_zero_quotient<float, RowMajor>()));
  CALL_SUBTEST_3((triangular_solve_singular_zero_rhs<double, ColMajor>()));
  CALL_SUBTEST_3((triangular_solve_singular_zero_rhs<double, RowMajor>()));
  CALL_SUBTEST_3((triangular_solve_nonzero_rhs_zero_quotient<double, ColMajor>()));
  CALL_SUBTEST_3((triangular_solve_nonzero_rhs_zero_quotient<double, RowMajor>()));
  CALL_SUBTEST_4((mixed_selfadjoint_diagonal_sum<std::complex<double>, double>()));
  CALL_SUBTEST_4((mixed_selfadjoint_diagonal_sum<double, std::complex<double>>()));
  CALL_SUBTEST_4((triangular_solve_singular_zero_rhs<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_4((triangular_solve_singular_zero_rhs<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_4((triangular_solve_nonzero_rhs_zero_quotient<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_4((triangular_solve_nonzero_rhs_zero_quotient<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_5((triangular_solve_singular_zero_rhs<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_5((triangular_solve_singular_zero_rhs<std::complex<double>, RowMajor>()));
  CALL_SUBTEST_5((triangular_solve_nonzero_rhs_zero_quotient<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_5((triangular_solve_nonzero_rhs_zero_quotient<std::complex<double>, RowMajor>()));

  // Triangular solve/product at blocking boundaries (deterministic, outside g_repeat).
  CALL_SUBTEST_11(triangular_at_blocking_boundaries<0>());
}
