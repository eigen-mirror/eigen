// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011 Gael Guennebaud <g.gael@free.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "sparse_solver.h"
#include <Eigen/IterativeLinearSolvers>

template <typename T, typename I_>
void test_bicgstab_T() {
  BiCGSTAB<SparseMatrix<T, 0, I_>, DiagonalPreconditioner<T> > bicgstab_colmajor_diag;
  BiCGSTAB<SparseMatrix<T, 0, I_>, IdentityPreconditioner> bicgstab_colmajor_I;
  BiCGSTAB<SparseMatrix<T, 0, I_>, IncompleteLUT<T, I_> > bicgstab_colmajor_ilut;
  // BiCGSTAB<SparseMatrix<T>, SSORPreconditioner<T> >     bicgstab_colmajor_ssor;

  bicgstab_colmajor_diag.setTolerance(NumTraits<T>::epsilon() * 4);
  bicgstab_colmajor_ilut.setTolerance(NumTraits<T>::epsilon() * 4);

  CALL_SUBTEST(check_sparse_square_solving(bicgstab_colmajor_diag));
  //   CALL_SUBTEST( check_sparse_square_solving(bicgstab_colmajor_I)     );
  CALL_SUBTEST(check_sparse_square_solving(bicgstab_colmajor_ilut));
  // CALL_SUBTEST( check_sparse_square_solving(bicgstab_colmajor_ssor)     );

  CALL_SUBTEST(check_sparse_zero_tolerance(bicgstab_colmajor_diag));
  CALL_SUBTEST(check_sparse_zero_tolerance(bicgstab_colmajor_ilut));

  CALL_SUBTEST(check_sparse_default_tolerance(bicgstab_colmajor_diag));
}

// https://gitlab.com/libeigen/eigen/-/issues/2856
void test_2856() {
  Eigen::MatrixXd D = Eigen::MatrixXd::Identity(14, 14);
  D(6, 13) = 1;
  D(13, 12) = 1;
  using CSRMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
  CSRMatrix A = D.sparseView();

  Eigen::VectorXd b = Eigen::VectorXd::Zero(14);
  b(12) = -1001;

  Eigen::BiCGSTAB<CSRMatrix> solver;
  solver.compute(A);
  Eigen::VectorXd x = solver.solve(b);
  Eigen::VectorXd expected = Eigen::VectorXd::Zero(14);
  expected(6) = -1001;
  expected(12) = -1001;
  expected(13) = 1001;
  // The regression is the breakdown handling (a spurious "not converged"), so require an
  // accurate solution, not a bit-exact one: FP contraction makes the iterate differ by a
  // few ulps on some targets (e.g. riscv64).
  VERIFY_IS_APPROX(x, expected);

  Eigen::VectorXd residual = b - A * x;
  VERIFY(residual.isZero());
}

// https://gitlab.com/libeigen/eigen/-/issues/2899
void test_2899() {
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(4, 4);
  A(0, 0) = 1;
  A(1, 0) = -1.0 / 6;
  A(1, 1) = 2.0 / 3;
  A(1, 2) = -1.0 / 6;
  A(1, 3) = -1.0 / 3;
  A(2, 1) = -1.0 / 3;
  A(2, 2) = 1;
  A(2, 3) = -2.0 / 3;
  A(3, 1) = -1.0 / 3;
  A(3, 2) = -1.0 / 3;
  A(3, 3) = 2.0 / 3;
  Eigen::VectorXd b = Eigen::VectorXd::Zero(4);
  b(0) = 0;
  b(1) = 1;
  b(2) = 1;
  b(3) = 1;
  Eigen::BiCGSTAB<Eigen::MatrixXd> solver;
  solver.compute(A);
  Eigen::VectorXd x = solver.solve(b);
  Eigen::VectorXd expected(4);
  expected << 0, 15, 18, 18;
  VERIFY_IS_APPROX(x, expected);
  Eigen::VectorXd residual = b - A * x;
  VERIFY(residual.isZero());
}

// solveWithGuessInPlace() lives on IterativeSolverBase; check it on a second solver.
void test_solve_with_guess_in_place() {
  const Index n = 40;
  MatrixXd M = MatrixXd::Random(n, n);
  SparseMatrix<double> A = (M + double(n) * MatrixXd::Identity(n, n)).sparseView();
  VectorXd b = VectorXd::Random(n), x0 = VectorXd::Random(n);
  BiCGSTAB<SparseMatrix<double> > solver(A);
  solver.setTolerance(1e-10);
  VectorXd x1 = solver.solveWithGuess(b, x0);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VectorXd x2 = x0;
  solver.solveWithGuessInPlace(b, x2);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(x1, x2);
  VERIFY((A * x2 - b).norm() <= 10 * solver.tolerance() * b.norm());
}

// A zero right-hand side is solved by x = 0 without iterating; iterations() used to report the cap.
void test_zero_rhs() {
  SparseMatrix<double> A(4, 4);
  for (Index i = 0; i < 4; ++i) A.insert(i, i) = 2.0;
  BiCGSTAB<SparseMatrix<double> > solver(A);
  VectorXd x = solver.solve(VectorXd::Zero(4));
  VERIFY(x.isZero());
  VERIFY_IS_EQUAL(solver.iterations(), Index(0));
  VERIFY_IS_EQUAL(solver.error(), 0.0);
}

template <typename Scalar>
SparseMatrix<Scalar> bicgstab_tridiag(Index n, Scalar lower, Scalar diag, Scalar upper) {
  std::vector<Triplet<Scalar>> triplets;
  for (Index i = 0; i < n; ++i) {
    triplets.emplace_back(i, i, diag);
    if (i + 1 < n) {
      triplets.emplace_back(i, i + 1, upper);
      triplets.emplace_back(i + 1, i, lower);
    }
  }
  SparseMatrix<Scalar> A(n, n);
  A.setFromTriplets(triplets.begin(), triplets.end());
  return A;
}

// BiCGSTAB stopped on its recurrence residual, which drifts from b - A x after large intermediate residuals. For float
// tridiag(-1, 2, -1), n = 200, b = A x_t and maxIterations() = 10 n, 1.5% of the solves reported Success at the default
// tolerance with a normwise backward error |b - A x| / (|A| |x| + |b|) up to 1.2e3 times the 8 sqrt(n) eps that
// BiCGSTAB::tolerance() accepts. b - A x now confirms convergence: Success for 999 of 1000. For a generic b,
// |A| |x| / |b| reaches cond(A) = 1.6e4, and the default tolerance accepts the backward error rather than requiring
// |b - A x| <= 8 sqrt(n) eps |b|: Success for 1000 of 1000.
template <typename = void>
void test_bicgstab_default_tolerance() {
  using SpMat = SparseMatrix<float>;
  const Index n = 200;
  const SpMat A = bicgstab_tridiag<float>(n, -1, 2, -1);
  const SparseMatrix<double> Ad = A.cast<double>();
  const float eps = NumTraits<float>::epsilon();
  // Twice the backward error accepted at the default tolerance, with |A|_2 < 4.
  const double bound = 2 * 8 * numext::sqrt(double(n)) * double(eps);

  BiCGSTAB<SpMat> solver(A);
  solver.setMaxIterations(10 * n);
  VERIFY_IS_EQUAL(solver.tolerance(), eps);
  for (bool genericRhs : {false, true}) {
    const int solves = genericRhs ? 100 : 400;
    int successes = 0;
    for (int k = 0; k < solves; ++k) {
      const VectorXf b = genericRhs ? VectorXf(VectorXf::Random(n)) : VectorXf(A * VectorXf::Random(n));
      const VectorXf x = solver.solve(b);
      if (solver.info() != Success) continue;
      ++successes;
      const VectorXd bd = b.cast<double>(), xd = x.cast<double>();
      VERIFY_LE((bd - Ad * xd).norm(), bound * (4 * xd.norm() + bd.norm()));
    }
    VERIFY_GE(successes, solves - solves / 40);
  }

  // A right-hand side that is not finite is never accepted.
  VectorXf bnan = VectorXf::Ones(n);
  bnan(0) = NumTraits<float>::quiet_NaN();
  const VectorXf xnan = solver.solve(bnan);
  VERIFY(solver.info() != Success);
}

// A tolerance set by the caller is never relaxed. For the convection-diffusion matrix tridiag(-1.5, 2, -0.5), n = 400,
// in double with a tolerance of 1e-12, 7% of the solves for random b reported Success with |b - A x| / |b| up to 17
// times the tolerance, and error() reported the recurrence residual. The rounding error of b - A x is far below the
// tolerance here.
template <typename = void>
void test_bicgstab_set_tolerance() {
  using SpMat = SparseMatrix<double>;
  const Index n = 400;
  const SpMat A = bicgstab_tridiag<double>(n, -1.5, 2, -0.5);
  const double tol = 1e-12;
  BiCGSTAB<SpMat, IdentityPreconditioner> solver(A);
  solver.setMaxIterations(10 * n);
  solver.setTolerance(tol);
  int successes = 0;
  for (int k = 0; k < 100; ++k) {
    const VectorXd b = VectorXd::Random(n);
    const VectorXd x = solver.solve(b);
    const double res = (b - A * x).norm() / b.norm();
    VERIFY_LE(numext::abs(solver.error() - res), tol / 100);
    if (solver.info() != Success) continue;
    ++successes;
    VERIFY_LE(solver.error(), tol);
    VERIFY_LE(res, 2 * tol);
  }
  VERIFY_GE(successes, 95);
}

// |r| <= tol (|A| |x| + |b|), given |r| / |b|, at the extremes:
// - A = diag(1e160, 1e-160), x = (0, 1e160), b = (1, 1): |A| |x| = 1e320 overflows, the bound 1e305 does not.
// - A = 1e-150 I, b = (1e-120, 0), x = (1e200, 0): |x| / |b| overflows, and the bound 1e35 is below |r| = 1e50.
// - A = 1.25, b = 5 denorm_min, x = 4 denorm_min: |r| = denorm_min / 4 rounds to 0 but misses the bound.
template <typename = void>
void test_backward_error_bound_extremes() {
  const double tol = 1e-15, inf = std::numeric_limits<double>::infinity();
  Matrix2d A = Matrix2d::Zero();
  A(0, 0) = 1e160;
  A(1, 1) = 1e-160;
  Vector2d b(1, 1), x(0, 1e160);
  Vector2d r = b - A * x;
  double opNorm = -1;
  VERIFY(internal::iterative_solver_backward_error_met(r.norm() / b.norm(), tol, A, b, r, b.norm(), x, opNorm));
  VERIFY_IS_EQUAL(opNorm, 1e160);
  VERIFY(internal::iterative_solver_backward_error_met(1e304, tol, A, b, r, b.norm(), x, opNorm));
  VERIFY(!internal::iterative_solver_backward_error_met(1e306, tol, A, b, r, b.norm(), x, opNorm));
  VERIFY(!internal::iterative_solver_backward_error_met(inf, tol, A, b, r, b.norm(), x, opNorm));
  VERIFY(!internal::iterative_solver_backward_error_met(0.5, tol, A, b, r, inf, x, opNorm));
  x(1) = inf;
  VERIFY(!internal::iterative_solver_backward_error_met(0.5, tol, A, b, r, b.norm(), x, opNorm));

  A = 1e-150 * Matrix2d::Identity();
  b << 1e-120, 0;
  x << 1e200, 0;
  r = b - A * x;
  opNorm = -1;
  VERIFY(!internal::iterative_solver_backward_error_met(r.norm() / b.norm(), tol, A, b, r, b.norm(), x, opNorm));
  VERIFY(internal::iterative_solver_backward_error_met(1e154, tol, A, b, r, b.norm(), x, opNorm));

  const double quantum = std::numeric_limits<double>::denorm_min();
  b << 5 * quantum, 0;
  if (b(0) / quantum == 5.0) {  // subnormals are not flushed to 0
    A = 1.25 * Matrix2d::Identity();
    x << 4 * quantum, 0;
    opNorm = 1.25;
    VERIFY_IS_EQUAL(b.stableNorm(), 5 * quantum);
    VERIFY(internal::iterative_solver_backward_error_met(0.0, tol, A, b, r, b.stableNorm(), x, opNorm));
    VERIFY(!internal::iterative_solver_backward_error_met(0.05, tol, A, b, r, b.stableNorm(), x, opNorm));
  }

  // Without overflow: |A| = 4, |x| = 2.5, |b| = 5, so the bound on |r| / |b| is 3 tol.
  b << 3, 4;
  x << 1.5, 2;
  opNorm = 4;
  VERIFY(internal::iterative_solver_backward_error_met(2.99 * tol, tol, A, b, r, b.norm(), x, opNorm));
  VERIFY(!internal::iterative_solver_backward_error_met(3.01 * tol, tol, A, b, r, b.norm(), x, opNorm));
}

// See check_sparse_small_rhs: the solvers returned NoConvergence or an inaccurate x for small |b|.
template <typename = void>
void test_bicgstab_small_rhs() {
  BiCGSTAB<SparseMatrix<double>, DiagonalPreconditioner<double>> solver_double;
  BiCGSTAB<SparseMatrix<float>, DiagonalPreconditioner<float>> solver_float;
  check_sparse_small_rhs(solver_double);
  check_sparse_small_rhs(solver_float);
  check_sparse_tiny_rhs(solver_float);
}

EIGEN_DECLARE_TEST(bicgstab) {
  CALL_SUBTEST_1((test_bicgstab_T<double, int>()));
  CALL_SUBTEST_2((test_bicgstab_T<std::complex<double>, int>()));
  CALL_SUBTEST_3((test_bicgstab_T<double, long int>()));
  CALL_SUBTEST_4(test_2856());
  CALL_SUBTEST_5(test_2899());
  CALL_SUBTEST_6(test_solve_with_guess_in_place());
  CALL_SUBTEST_6(test_zero_rhs());
  CALL_SUBTEST_6(test_bicgstab_default_tolerance<>());
  CALL_SUBTEST_6(test_bicgstab_set_tolerance<>());
  CALL_SUBTEST_3(test_bicgstab_small_rhs<>());
  CALL_SUBTEST_6(test_backward_error_bound_extremes<>());
  CALL_SUBTEST_6((check_unrepresentable_solution<BiCGSTAB<Matrix<double, 1, 1>, IdentityPreconditioner>>()));
  CALL_SUBTEST_6((check_unrepresentable_solution<BiCGSTAB<Matrix<float, 1, 1>, IdentityPreconditioner>>()));
  CALL_SUBTEST_6((check_matrix_free_accessors<BiCGSTAB<MatrixFreeOperator, IdentityPreconditioner>>()));
}
