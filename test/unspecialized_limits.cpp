// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include <Eigen/Eigenvalues>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SVD>

// A real scalar with double precision but no numeric_limits specialization.
// The default value must be larger than the unit pivots and residuals below.

struct TestReal {
  double x;
  TestReal(double a = 4) : x(a) {}
  explicit operator double() const { return x; }
  TestReal operator+() const { return *this; }
  TestReal operator-() const { return TestReal(-x); }
  friend TestReal abs(TestReal a) { return std::abs(a.x); }
  friend TestReal sqrt(TestReal a) { return std::sqrt(a.x); }
  friend TestReal hypot(TestReal a, TestReal b) { return std::hypot(a.x, b.x); }
  friend TestReal log(TestReal a) { return std::log(a.x); }
  friend TestReal pow(TestReal a, TestReal b) { return std::pow(a.x, b.x); }
  friend TestReal operator+(TestReal a, TestReal b) { return a.x + b.x; }
  TestReal& operator+=(TestReal b) {
    x += b.x;
    return *this;
  }
  friend TestReal operator-(TestReal a, TestReal b) { return a.x - b.x; }
  TestReal& operator-=(TestReal b) {
    x -= b.x;
    return *this;
  }
  friend TestReal operator*(TestReal a, TestReal b) { return a.x * b.x; }
  TestReal& operator*=(TestReal b) {
    x *= b.x;
    return *this;
  }
  friend TestReal operator/(TestReal a, TestReal b) { return a.x / b.x; }
  TestReal& operator/=(TestReal b) {
    x /= b.x;
    return *this;
  }
  friend bool operator<(TestReal a, TestReal b) { return a.x < b.x; }
  friend bool operator>(TestReal a, TestReal b) { return a.x > b.x; }
  friend bool operator<=(TestReal a, TestReal b) { return a.x <= b.x; }
  friend bool operator>=(TestReal a, TestReal b) { return a.x >= b.x; }
  friend bool operator==(TestReal a, TestReal b) { return a.x == b.x; }
  friend bool operator!=(TestReal a, TestReal b) { return a.x != b.x; }
};
namespace Eigen {
template <>
struct NumTraits<TestReal> : NumTraits<double> {
  using Real = TestReal;
  using NonInteger = TestReal;
  using Nested = TestReal;
  static constexpr int RequireInitialization = 1;
  using Literal = TestReal;
  static TestReal highest() { return NumTraits<double>::highest(); }
  static TestReal lowest() { return NumTraits<double>::lowest(); }
  static TestReal epsilon() { return NumTraits<double>::epsilon(); }
  static TestReal dummy_precision() { return NumTraits<double>::dummy_precision(); }
  static TestReal quiet_NaN() { return NumTraits<double>::quiet_NaN(); }
  static TestReal infinity() { return NumTraits<double>::infinity(); }
};
}  // namespace Eigen

static_assert(!std::numeric_limits<TestReal>::is_specialized, "Test requires unspecialized limits");

template <typename Scalar>
void check_gmres_exact_guess() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a = MatrixType::Identity(2, 2);
  a(0, 0) = 8e200;
  VectorX<Scalar> b(2), guess(2);
  b << 8, 0;
  guess << 1e-200, 0;  // The squared norm underflows even though the guess is nonzero.
  GMRES<MatrixType, IdentityPreconditioner> solver(a);
  const VectorX<Scalar> x = solver.solveWithGuess(b, guess);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.iterations(), 0);
  VERIFY_IS_EQUAL(solver.error().x, 0.0);
  VERIFY_IS_EQUAL(x(0).x, guess(0).x);
  VERIFY_IS_EQUAL(x(1).x, guess(1).x);
}

using TestMatrix = Matrix<TestReal, Dynamic, Dynamic>;

template <typename Solver>
void check_identity_solve() {
  using Vector = Matrix<TestReal, Dynamic, 1>;
  const TestMatrix a = TestMatrix::Identity(2, 2);
  Solver solver(a);
  Vector b(2);
  b << 1, 0;
  const Vector x = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(x(0).x, 1.0);
  VERIFY_IS_EQUAL(x(1).x, 0.0);
  b.setZero();
  const Vector zero = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(zero(0).x, 0.0);
  VERIFY_IS_EQUAL(zero(1).x, 0.0);
}

template <typename Scalar>
void check_cg_exact_guess() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  const MatrixType a = MatrixType::Identity(2, 2);
  ConjugateGradient<MatrixType, Lower | Upper, IdentityPreconditioner> solver(a);
  solver.setTolerance(Scalar(0));
  VectorX<Scalar> b(2);
  b << 1, 0;
  const VectorX<Scalar> x = solver.solveWithGuess(b, b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.iterations(), 0);
  VERIFY_IS_EQUAL(x(0).x, 1.0);
  VERIFY_IS_EQUAL(x(1).x, 0.0);
  // A zero residual can also occur after the first step.
  const VectorX<Scalar> from_zero = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(from_zero(0).x, 1.0);
  VERIFY_IS_EQUAL(from_zero(1).x, 0.0);
}

template <typename Scalar>
void check_corner_coupling() {
  using Mat3 = Matrix<Scalar, 3, 3>;
  Mat3 a;
  a << 0, 0, 1, 0, 0, 0, 1, 0, 0;
  SelfAdjointEigenSolver<Mat3> solver(a);
  VERIFY_IS_EQUAL(solver.info(), Success);
  for (Index i = 0; i < 3; ++i) VERIFY_IS_APPROX(solver.eigenvalues()(i).x, double(i - 1));
}

template <typename Scalar>
void check_rotation() {
  JacobiRotation<Scalar> j;
  VERIFY(!j.makeJacobi(Scalar(1), Scalar(0), Scalar(1)));
  VERIFY(j.makeJacobi(Scalar(1), Scalar(1), Scalar(1)));
  VERIFY_IS_APPROX(j.c().x * j.c().x, 0.5);
  VERIFY_IS_APPROX(j.s().x * j.s().x, 0.5);
}

template <typename Scalar>
void check_svd() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  JacobiSVD<MatrixType> svd(MatrixType::Identity(2, 2));
  VERIFY_IS_EQUAL(svd.rank(), 2);
  svd.compute(MatrixType::Ones(2, 2));
  VERIFY_IS_EQUAL(svd.info(), Success);
  VERIFY_IS_APPROX(svd.singularValues()(0).x, 2.0);
  VERIFY_IS_EQUAL(svd.rank(), 1);
  MatrixType upper(2, 2);
  upper << 1, 1, 0, 1;
  svd.compute(upper);
  VERIFY_IS_EQUAL(svd.info(), Success);
  VERIFY_IS_APPROX(svd.singularValues()(0).x, (std::sqrt(5.0) + 1) / 2);
  VERIFY_IS_APPROX(svd.singularValues()(1).x, (std::sqrt(5.0) - 1) / 2);
  svd.compute(MatrixType::Zero(2, 2));
  VERIFY_IS_EQUAL(svd.rank(), 0);
}

template <typename Scalar>
void check_general_eigenvalues() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixType a(2, 2);
  a << 1, 0, 0, 2;
  EigenSolver<MatrixType> solver(a, false);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.eigenvalues().real().minCoeff().x, 1.0);
  VERIFY_IS_EQUAL(solver.eigenvalues().real().maxCoeff().x, 2.0);
  VERIFY_IS_EQUAL(solver.eigenvalues().imag().template cast<double>().norm(), 0.0);
  RealSchur<MatrixType> schur(MatrixType::Zero(2, 2));
  VERIFY_IS_EQUAL(schur.info(), Success);
  VERIFY_IS_EQUAL(schur.matrixT().template cast<double>().norm(), 0.0);
}

template <typename Scalar>
void check_selfadjoint_eigenvalues() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixXd a = MatrixXd::Ones(6, 6);
  a.diagonal() = VectorXd::LinSpaced(6, 1, 6);
  const MatrixType input = a.cast<Scalar>();
  SelfAdjointEigenSolver<MatrixType> solver(input);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(solver.eigenvalues().template cast<double>(), a.selfadjointView<Lower>().eigenvalues());
}

template <typename Scalar>
void check_hessenberg_and_schur() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  MatrixXd a(3, 3);
  a << 1, 2, 3, 3, 1, 2, 2, 3, 1;
  const MatrixType input = a.cast<Scalar>();
  HessenbergDecomposition<MatrixType> hess(input);
  const MatrixType q = hess.matrixQ();
  const MatrixType h = hess.matrixH();
  VERIFY_IS_APPROX((q * h * q.transpose()).template cast<double>(), a);
  RealSchur<MatrixType> schur;
  schur.computeFromHessenberg(h, q, true);
  VERIFY_IS_EQUAL(schur.info(), Success);
  const MatrixXd u = schur.matrixU().template cast<double>();
  VERIFY_IS_APPROX(u * schur.matrixT().template cast<double>() * u.transpose(), a);
}

EIGEN_DECLARE_TEST(unspecialized_limits) {
  CALL_SUBTEST_1((check_identity_solve<GMRES<TestMatrix, IdentityPreconditioner>>()));
  CALL_SUBTEST_1(check_gmres_exact_guess<TestReal>());
  CALL_SUBTEST_2((check_identity_solve<DGMRES<TestMatrix, IdentityPreconditioner>>()));
  CALL_SUBTEST_3((check_identity_solve<ConjugateGradient<TestMatrix, Lower | Upper, IdentityPreconditioner>>()));
  CALL_SUBTEST_3(check_cg_exact_guess<TestReal>());
  CALL_SUBTEST_4(check_corner_coupling<TestReal>());
  CALL_SUBTEST_5(check_rotation<TestReal>());
  CALL_SUBTEST_6(check_svd<TestReal>());
  CALL_SUBTEST_7(check_general_eigenvalues<TestReal>());
  CALL_SUBTEST_8(check_selfadjoint_eigenvalues<TestReal>());
  CALL_SUBTEST_9(check_hessenberg_and_schur<TestReal>());
}
