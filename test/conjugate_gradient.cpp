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
void test_conjugate_gradient_T() {
  using SparseMatrixType = SparseMatrix<T, 0, I_>;
  ConjugateGradient<SparseMatrixType, Lower> cg_colmajor_lower_diag;
  ConjugateGradient<SparseMatrixType, Upper> cg_colmajor_upper_diag;
  ConjugateGradient<SparseMatrixType, Lower | Upper> cg_colmajor_loup_diag;
  ConjugateGradient<SparseMatrixType, Lower, IdentityPreconditioner> cg_colmajor_lower_I;
  ConjugateGradient<SparseMatrixType, Upper, IdentityPreconditioner> cg_colmajor_upper_I;

  CALL_SUBTEST(check_sparse_spd_solving(cg_colmajor_lower_diag));
  CALL_SUBTEST(check_sparse_spd_solving(cg_colmajor_upper_diag));
  CALL_SUBTEST(check_sparse_spd_solving(cg_colmajor_loup_diag));
  CALL_SUBTEST(check_sparse_spd_solving(cg_colmajor_lower_I));
  CALL_SUBTEST(check_sparse_spd_solving(cg_colmajor_upper_I));

  CALL_SUBTEST(check_sparse_zero_tolerance(cg_colmajor_loup_diag));
  CALL_SUBTEST(check_sparse_zero_tolerance(cg_colmajor_lower_I));

  CALL_SUBTEST(check_sparse_default_tolerance(cg_colmajor_loup_diag));
}

// Regression for issue #1704: default-constructing an iterative solver
// templated on a fixed-size MatrixType tripped a resize(0,0) size assertion.
template <typename MatrixType>
void test_default_construct_fixed_size() {
  ConjugateGradient<MatrixType> cg;
  BiCGSTAB<MatrixType> bicg;
  LeastSquaresConjugateGradient<MatrixType> lscg;
}

template <typename = void>
void test_conjugate_gradient_extreme_rhs() {
  const Matrix2d mat = Matrix2d::Identity();
  const Vector2d direction = (Vector2d() << 1, -1).finished();
  ConjugateGradient<Matrix2d, Lower | Upper, IdentityPreconditioner> solver(mat);
  solver.setTolerance(1e-12);

  for (double scale : {1e-200, 1e200}) {
    const Vector2d rhs = scale * direction;
    const Vector2d guess = 0.5 * rhs;
    Vector2d x = solver.solve(rhs);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY(x.allFinite());
    VERIFY_IS_APPROX(x / scale, direction);

    x = solver.solveWithGuess(rhs, guess);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY(x.allFinite());
    VERIFY_IS_APPROX(x / scale, direction);
  }
}

// solveWithGuessInPlace() must agree with solveWithGuess() and report through info().
template <typename = void>
void test_solve_with_guess_in_place() {
  const Index n = 60;
  MatrixXd M = MatrixXd::Random(n, n);
  SparseMatrix<double> A = (M * M.transpose() + double(n) * MatrixXd::Identity(n, n)).sparseView();
  VectorXd b = VectorXd::Random(n), x0 = VectorXd::Random(n);
  ConjugateGradient<SparseMatrix<double>, Lower | Upper> cg(A);
  cg.setTolerance(1e-12);
  VectorXd x1 = cg.solveWithGuess(b, x0);
  VERIFY_IS_EQUAL(cg.info(), Success);
  VectorXd x2 = x0;
  cg.solveWithGuessInPlace(b, x2);
  VERIFY_IS_EQUAL(cg.info(), Success);
  VERIFY(cg.iterations() > 0);
  VERIFY_IS_APPROX(x1, x2);
  // The recursive residual is below tolerance() ||b|| at exit; the true residual differs by
  // the rounding of a few iterations, far below the factor 10.
  VERIFY((A * x2 - b).norm() <= 10 * cg.tolerance() * b.norm());
}

// See check_sparse_small_rhs: the solvers returned NoConvergence or an inaccurate x for small |b|.
template <typename = void>
void test_conjugate_gradient_small_rhs() {
  ConjugateGradient<SparseMatrix<double>, Lower | Upper, DiagonalPreconditioner<double>> solver_double;
  ConjugateGradient<SparseMatrix<float>, Lower | Upper, DiagonalPreconditioner<float>> solver_float;
  check_sparse_small_rhs(solver_double);
  check_sparse_small_rhs(solver_float);
  check_sparse_tiny_rhs(solver_float);
}

// The symmetric positive definite tridiagonal matrix with 4 on the diagonal and -1 next to it.
inline SparseMatrix<double> spd_tridiagonal(Index n) {
  SparseMatrix<double> A(n, n);
  for (Index j = 0; j < n; ++j) {
    A.insert(j, j) = 4.0;
    if (j > 0) {
      A.insert(j - 1, j) = -1.0;
      A.insert(j, j - 1) = -1.0;
    }
  }
  A.makeCompressed();
  return A;
}

#ifdef EIGEN_EXCEPTIONS
// A preconditioner that throws from the next analyzePattern(), factorize() or compute() once armed.
struct ThrowingPreconditioner : DiagonalPreconditioner<double> {
  using Base = DiagonalPreconditioner<double>;
  bool armed = false;

  void maybe_throw() {
    if (armed) throw std::runtime_error("preconditioner failed");
  }
  template <typename MatType>
  ThrowingPreconditioner& analyzePattern(const MatType& mat) {
    maybe_throw();
    Base::analyzePattern(mat);
    return *this;
  }
  template <typename MatType>
  ThrowingPreconditioner& factorize(const MatType& mat) {
    maybe_throw();
    Base::factorize(mat);
    return *this;
  }
  template <typename MatType>
  ThrowingPreconditioner& compute(const MatType& mat) {
    maybe_throw();
    Base::compute(mat);
    return *this;
  }
};

// analyzePattern(), factorize() and compute() ended with the status of the previous call if the preconditioner threw:
// info() reported Success for a solver whose preconditioner and matrix had been replaced only in part.
template <typename = void>
void test_iterative_solver_status_after_preconditioner_throws() {
  using Solver = ConjugateGradient<SparseMatrix<double>, Lower | Upper, ThrowingPreconditioner>;
  const SparseMatrix<double> A = spd_tridiagonal(20);
  const VectorXd x = VectorXd::LinSpaced(A.rows(), 1.0, 2.0), b = A * x;

  const auto throws = [](auto&& f) {
    try {
      f();
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };

  Solver solver;
  for (int call = 0; call < 3; ++call) {
    solver.preconditioner().armed = false;
    solver.compute(A);
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY_IS_APPROX(solver.solve(b), x);

    solver.preconditioner().armed = true;
    if (call == 0) VERIFY(throws([&] { solver.analyzePattern(A); }));
    if (call == 1) VERIFY(throws([&] { solver.factorize(A); }));
    if (call == 2) VERIFY(throws([&] { solver.compute(A); }));
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
    // The setup is half built: solving would run the Krylov loop with it and overwrite the status.
    VERIFY_RAISES_ASSERT(solver.solve(b).eval());
    VERIFY_RAISES_ASSERT(solver.solveWithGuess(b, x));
    VectorXd y = x;
    VERIFY_RAISES_ASSERT(solver.solveWithGuessInPlace(b, y));
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
  }

  // The solver recovers, with the status of its own call.
  solver.preconditioner().armed = false;
  solver.analyzePattern(A);
  solver.factorize(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(solver.solve(b), x);

  // A throw in the first call leaves a solver whose info() can be queried.
  Solver fresh;
  fresh.preconditioner().armed = true;
  VERIFY(throws([&] { fresh.compute(A); }));
  VERIFY_IS_EQUAL(fresh.info(), NumericalIssue);
  VERIFY_RAISES_ASSERT(fresh.solve(b).eval());
  // iterations() and error() have values before the first solve.
  VERIFY_IS_EQUAL(fresh.iterations(), 0);
  VERIFY_IS_EQUAL(fresh.error(), 0.0);

  // analyzePattern() alone completes the setup of a preconditioner that needs no factorization.
  ConjugateGradient<SparseMatrix<double>, Lower | Upper, IdentityPreconditioner> identity;
  identity.analyzePattern(A);
  VERIFY_IS_EQUAL(identity.info(), Success);
  VERIFY_IS_APPROX(identity.solve(b), x);
}
#endif

// A solver derived from an iterative solver whose compute() sets up the preconditioner and the status itself, without
// the base class's analyzePattern(), factorize() or compute(), as code outside Eigen can do.
class OwnSetupConjugateGradient : public ConjugateGradient<SparseMatrix<double>, Lower | Upper> {
 public:
  OwnSetupConjugateGradient& compute(const SparseMatrix<double>& A) {
    grab(A);
    m_preconditioner.compute(matrix());
    m_isInitialized = true;
    m_analysisIsOk = true;
    m_factorizationIsOk = true;
    m_info = m_preconditioner.info();
    return *this;
  }
};

// The check that the last setup call completed must not make such a solver assert in solve().
template <typename = void>
void test_iterative_solver_own_setup() {
  const SparseMatrix<double> A = spd_tridiagonal(20);
  const VectorXd x = VectorXd::LinSpaced(A.rows(), 1.0, 2.0), b = A * x;
  OwnSetupConjugateGradient solver;
  solver.compute(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(solver.solve(b), x);
}

EIGEN_DECLARE_TEST(conjugate_gradient) {
  CALL_SUBTEST_1((test_conjugate_gradient_T<double, int>()));
  CALL_SUBTEST_2((test_conjugate_gradient_T<std::complex<double>, int>()));
  CALL_SUBTEST_3((test_conjugate_gradient_T<double, long int>()));
  CALL_SUBTEST_4(test_default_construct_fixed_size<Matrix3d>());
  CALL_SUBTEST_5(test_conjugate_gradient_extreme_rhs<>());
  CALL_SUBTEST_6(test_solve_with_guess_in_place<>());
  CALL_SUBTEST_5(test_conjugate_gradient_small_rhs<>());
#ifdef EIGEN_EXCEPTIONS
  CALL_SUBTEST_5(test_iterative_solver_status_after_preconditioner_throws<>());
#endif
  CALL_SUBTEST_5(test_iterative_solver_own_setup<>());
  CALL_SUBTEST_6(
      (check_matrix_free_accessors<ConjugateGradient<MatrixFreeOperator, Lower | Upper, IdentityPreconditioner>>()));
}
