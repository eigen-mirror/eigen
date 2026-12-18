// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Without assertions, solve() and factorize() are the only guards of a SimplicialCholesky solver in a state they
// cannot work from: a solve without a completed factorization must return zero without reading the factor, and a
// factorization without a completed analysis must report InvalidInput instead of reading the missing pattern.

#include "main.h"
#include "exception_test_helpers.h"
#include <Eigen/SparseCholesky>

#ifndef EIGEN_NO_DEBUG
#error This test requires EIGEN_NO_DEBUG.
#endif

// A symmetric positive definite tridiagonal matrix of size n.
template <typename SpMat>
SpMat spd_matrix(Index n) {
  SpMat A(n, n);
  for (Index j = 0; j < n; ++j) {
    A.insert(j, j) = 4.0;
    if (j > 0) {
      A.insert(j, j - 1) = -1.0;
      A.insert(j - 1, j) = -1.0;
    }
  }
  A.makeCompressed();
  return A;
}

// Every solve must be refused and return zero, written over a dense destination that held other values.
template <typename Solver>
void verify_solve_refused(const Solver& solver, Index n) {
  const VectorXd b = VectorXd::LinSpaced(n, 1.0, 2.0);
  VectorXd x = VectorXd::Constant(n, 42.0);
  x.noalias() = solver.solve(b);
  VERIFY((x.array() == 0.0).all());

  SparseMatrix<double> B(n, 2);
  B.insert(0, 0) = 1.0;
  B.insert(n - 1, 1) = 1.0;
  SparseMatrix<double> X = B;
  X = solver.solve(B);
  VERIFY_IS_EQUAL(X.nonZeros(), 0);
}

template <typename Solver>
void verify_solves(const Solver& solver, const SparseMatrix<double>& A) {
  const VectorXd b = VectorXd::LinSpaced(A.rows(), 1.0, 2.0);
  const VectorXd x = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  // The backward error is a few n eps |A| |x| for this diagonally dominant matrix.
  VERIFY((A * x - b).norm() <= 16 * double(A.rows()) * NumTraits<double>::epsilon() * A.norm() * x.norm());
}

template <typename Solver>
void test_solve_without_factorization() {
  using SpMat = SparseMatrix<double>;
  const SpMat small = spd_matrix<SpMat>(5);
  const SpMat large = spd_matrix<SpMat>(40);

  // The analysis alone leaves an unwritten factor, and info() reports the Success of the analysis.
  Solver solver;
  solver.analyzePattern(large);
  verify_solve_refused(solver, large.rows());

  // A new analysis ends the previous factorization, whose diagonal has the old size.
  solver.compute(small);
  verify_solves(solver, small);
  solver.analyzePattern(large);
  verify_solve_refused(solver, large.rows());
  solver.factorize(large);
  verify_solves(solver, large);

  // A failed factorization: the first pivot is zero for LLT and LDLT alike.
  SpMat singular = large;
  singular.coeffRef(0, 0) = 0.0;
  solver.compute(singular);
  VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
  verify_solve_refused(solver, large.rows());
}

template <typename Solver>
void test_factorize_without_analysis() {
  using SpMat = SparseMatrix<double>;
  const SpMat A = spd_matrix<SpMat>(40);
  Solver solver;
  solver.factorize(A);
  VERIFY_IS_EQUAL(solver.info(), InvalidInput);
  verify_solve_refused(solver, A.rows());
  solver.compute(A);
  verify_solves(solver, A);
}

// An analysis that throws leaves the permutation and the pattern of the factor half built. The symmetric arrowhead
// with a dense first row and column fills its factor in completely, n (n + 1) / 2 entries, which short cannot count
// for n = 300.
template <template <typename, int, typename> class Solver>
void test_factorize_after_failed_analysis() {
  using SpMat = SparseMatrix<double, ColMajor, short>;
  using SolverType = Solver<SpMat, Lower, NaturalOrdering<short>>;
  const Index n = 300;
  SpMat arrow(n, n);
  for (Index j = 0; j < n; ++j) {
    arrow.insert(j, j) = double(n + 4);
    if (j > 0) {
      arrow.insert(0, j) = 1.0;
      arrow.insert(j, 0) = 1.0;
    }
  }
  arrow.makeCompressed();
  const SpMat small = spd_matrix<SpMat>(40);

  SolverType solver;
  solver.compute(small);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY(throws_bad_alloc([&] { solver.analyzePattern(arrow); }));
  solver.factorize(arrow);
  VERIFY_IS_EQUAL(solver.info(), InvalidInput);
  VectorXd x = VectorXd::Constant(n, 42.0);
  x.noalias() = solver.solve(VectorXd::Ones(n));
  VERIFY((x.array() == 0.0).all());
  // The solver recovers.
  solver.compute(small);
  VERIFY_IS_EQUAL(solver.info(), Success);
}

// The pattern of the factor depends on the mode, so a change of mode ends the analysis: factorize() reports
// InvalidInput instead of factorizing into the pattern of the other mode, and solve() is refused.
void test_set_mode_ends_analysis() {
  using SpMat = SparseMatrix<double>;
  const SpMat A = spd_matrix<SpMat>(40);
  for (const SimplicialCholeskyMode first : {SimplicialCholeskyLDLT, SimplicialCholeskyLLT}) {
    const SimplicialCholeskyMode second =
        first == SimplicialCholeskyLDLT ? SimplicialCholeskyLLT : SimplicialCholeskyLDLT;
    SimplicialCholesky<SpMat> solver;
    solver.setMode(first);
    solver.analyzePattern(A);
    solver.setMode(second);
    solver.factorize(A);
    VERIFY_IS_EQUAL(solver.info(), InvalidInput);
    verify_solve_refused(solver, A.rows());
    solver.compute(A);
    verify_solves(solver, A);

    solver.setMode(first);
    verify_solve_refused(solver, A.rows());
    solver.analyzePattern(A);
    solver.factorize(A);
    verify_solves(solver, A);
  }
}

EIGEN_DECLARE_TEST(simplicial_cholesky_no_debug) {
  using SpMat = SparseMatrix<double>;
  CALL_SUBTEST(test_solve_without_factorization<SimplicialLLT<SpMat>>());
  CALL_SUBTEST(test_solve_without_factorization<SimplicialLDLT<SpMat>>());
  CALL_SUBTEST(test_solve_without_factorization<SimplicialCholesky<SpMat>>());
  CALL_SUBTEST(test_factorize_without_analysis<SimplicialLLT<SpMat>>());
  CALL_SUBTEST(test_factorize_without_analysis<SimplicialLDLT<SpMat>>());
  CALL_SUBTEST(test_factorize_without_analysis<SimplicialCholesky<SpMat>>());
  CALL_SUBTEST(test_factorize_after_failed_analysis<SimplicialLLT>());
  CALL_SUBTEST(test_factorize_after_failed_analysis<SimplicialLDLT>());
  CALL_SUBTEST(test_set_mode_ends_analysis());
}
