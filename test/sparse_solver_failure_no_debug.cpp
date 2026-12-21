// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The guards under test are those for builds with assertions off.
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#ifndef EIGEN_NO_ASSERTION_CHECKING
#define EIGEN_NO_ASSERTION_CHECKING
#endif

// Lets verify_failed_allocation() make a chosen allocation fail: a dense one or a sparse one.
static void on_dense_allocation(long int size, int Size);
static void on_allocation();
#define EIGEN_DENSE_STORAGE_CTOR_PLUGIN \
  { on_dense_allocation(size, Size); }
#define EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN on_allocation();

#include <new>

#include "main.h"
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#ifdef EIGEN_SPQR_SUPPORT
#include <Eigen/SPQRSupport>
#endif

// When nonnegative, the number of counted allocations that succeed before one fails.
static Index allocations_before_failure = -1;
static void on_allocation() {
  if (allocations_before_failure < 0) return;
  const bool fail = allocations_before_failure == 0;
  --allocations_before_failure;
  if (fail) internal::throw_std_bad_alloc();
}
static void on_dense_allocation(long int, int Size) {
  if (Size == Dynamic) on_allocation();
}

using SpMat = SparseMatrix<double>;

// Where assertions are off, solve() without a completed factorization reads none of the factors, which can be
// incomplete or disagree in size, and the solution is zero.
template <typename Solver>
void verify_refused_solve(const Solver& solver, ComputationInfo expected, const VectorXd& b) {
  VERIFY_IS_EQUAL(solver.info(), expected);
  VectorXd x = VectorXd::Constant(solver.cols(), 7.0);
  x = solver.solve(b);
  VERIFY(x.isZero(0));
}

template <typename Solver>
void verify_factorization(const Solver& solver, const SpMat& a, const VectorXd& b) {
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(VectorXd(a * solver.solve(b)), b);
}

// Each counted allocation fails in turn: in compute() on a fresh solver and on one that holds the factorization of a
// matrix of another size, in factorize() and in analyzePattern(). The solver must report failed, refuse to solve, and
// recover on the next call. factorize() after an analysis that failed must report InvalidInput rather than factorize
// with it (#3268). SparseLU absorbs a failure to size its factor storage and retries with a smaller estimate; the
// factorization must then be complete.
template <typename Solver>
void verify_failed_allocation(ComputationInfo failed = NumericalIssue) {
  const Index n = 20;
  SpMat a(n, n);
  for (Index i = 0; i < n; ++i) {
    a.insert(i, i) = 4.0;
    if (i > 0) {
      a.insert(i, i - 1) = -1.0;
      a.insert(i - 1, i) = -1.0;
    }
  }
  SpMat uncompressed = a;
  a.makeCompressed();
  uncompressed.uncompress();
  const SpMat other = (2.0 * MatrixXd::Identity(25, 25)).sparseView();
  const VectorXd b = a * VectorXd::Random(n);

  for (Index k = 0;; ++k) {
    bool anyFailed = false;
    const auto attempt = [&](Solver& solver, const auto& call) {
      bool threw = false;
      allocations_before_failure = k;
      try {
        call(solver);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      // The countdown ran out: allocation k was reached and failed, whether the solver threw or absorbed it.
      anyFailed = anyFailed || allocations_before_failure < 0;
      allocations_before_failure = -1;
      return threw;
    };
    const auto recover = [&](Solver& solver, bool threw) {
      if (threw) {
        verify_refused_solve(solver, failed, b);
        solver.compute(a);
      }
      verify_factorization(solver, a, b);
    };

    Solver fresh;
    recover(fresh, attempt(fresh, [&](Solver& s) { s.compute(a); }));

    Solver reused;
    reused.compute(other);
    recover(reused, attempt(reused, [&](Solver& s) { s.compute(a); }));

    // An uncompressed matrix makes factorize() allocate where the previous factorization did not.
    Solver refactorized;
    refactorized.compute(a);
    if (attempt(refactorized, [&](Solver& s) { s.factorize(uncompressed); })) {
      verify_refused_solve(refactorized, failed, b);
      refactorized.factorize(a);
    }
    verify_factorization(refactorized, a, b);

    Solver reanalyzed;
    reanalyzed.compute(other);
    const bool analysisThrew = attempt(reanalyzed, [&](Solver& s) { s.analyzePattern(a); });
    reanalyzed.factorize(a);
    if (analysisThrew) {
      verify_refused_solve(reanalyzed, InvalidInput, b);
      reanalyzed.compute(a);
    }
    verify_factorization(reanalyzed, a, b);

    if (!anyFailed) {
      VERIFY(k > 0);
      break;
    }
  }
}

// A structurally singular matrix: SparseLU reports NumericalIssue and leaves the row permutation incomplete, which
// solve() and the solves with the transpose and the adjoint used to index.
void test_sparselu_singular() {
  SpMat a(4, 4);
  a.insert(0, 0) = 1.0;
  a.insert(1, 1) = 1.0;
  a.insert(3, 0) = 1.0;
  a.insert(3, 3) = 1.0;
  a.makeCompressed();
  const VectorXd b = VectorXd::Ones(4);
  SparseLU<SpMat> lu(a);
  verify_refused_solve(lu, NumericalIssue, b);
  VectorXd x = VectorXd::Constant(4, 7.0);
  x = lu.transpose().solve(b);
  VERIFY(x.isZero(0));
  x.setConstant(7.0);
  x = lu.adjoint().solve(b);
  VERIFY(x.isZero(0));

  SparseLU<SpMat> unanalyzed;
  unanalyzed.factorize(a);
  VERIFY_IS_EQUAL(unanalyzed.info(), InvalidInput);
}

#ifdef EIGEN_SPQR_SUPPORT
// SPQR has only compute(), which frees the factors before it copies the matrix; solve() and matrixQ() then read them.
void verify_spqr_failed_allocation() {
  using Solver = SPQR<SpMat>;
  const SpMat a = (4.0 * MatrixXd::Identity(20, 20) + MatrixXd::Constant(20, 20, -0.1)).sparseView();
  const SpMat other = (2.0 * MatrixXd::Identity(25, 25)).sparseView();
  const VectorXd b = a * VectorXd::Random(a.cols());
  for (Index k = 0;; ++k) {
    bool anyFailed = false;
    for (bool reuse : {false, true}) {
      Solver solver;
      if (reuse) solver.compute(other);
      bool threw = false;
      allocations_before_failure = k;
      try {
        solver.compute(a);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      anyFailed = anyFailed || allocations_before_failure < 0;
      allocations_before_failure = -1;
      if (threw) {
        verify_refused_solve(solver, NumericalIssue, b);
        solver.compute(a);
      }
      verify_factorization(solver, a, b);
    }
    if (!anyFailed) {
      VERIFY(k > 0);
      break;
    }
  }
}
#endif

EIGEN_DECLARE_TEST(sparse_solver_failure_no_debug) {
  CALL_SUBTEST(test_sparselu_singular());
  CALL_SUBTEST(verify_failed_allocation<SparseLU<SpMat>>());
  CALL_SUBTEST(verify_failed_allocation<IncompleteLUT<double>>());
  CALL_SUBTEST(verify_failed_allocation<IncompleteCholesky<double>>());
  CALL_SUBTEST(verify_failed_allocation<MultifrontalLDLT<SpMat>>(InvalidInput));
#ifdef EIGEN_SPQR_SUPPORT
  CALL_SUBTEST(verify_spqr_failed_allocation());
#endif
}
