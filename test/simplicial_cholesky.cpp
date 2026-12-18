// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011 Gael Guennebaud <g.gael@free.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_RUNTIME_NO_MALLOC
#include "sparse_solver.h"
#include "AnnoyingScalar.h"

template <typename Solver>
void verify_determinant_asserts(const Solver& solver) {
  VERIFY_RAISES_ASSERT(solver.determinant());
  VERIFY_RAISES_ASSERT(solver.absDeterminant());
  VERIFY_RAISES_ASSERT(solver.logAbsDeterminant());
  VERIFY_RAISES_ASSERT(solver.signDeterminant());
}

// factorize_preordered() breaks out of its column loop on a bad pivot but still sets m_factorizationIsOk,
// leaving the tail of D -- and of L's diagonal -- unwritten. The determinant accessors read exactly those,
// so they check info() too, as the dense LLT ones do.
template <typename SparseMatrixType>
void test_simplicial_cholesky_determinant_asserts() {
  using Scalar = typename SparseMatrixType::Scalar;
  const Index n = 6;

  // A zero pivot stops all four classes. A negative one stops the LLT classes for a real scalar; for a complex scalar
  // the non-Hermitian LLT takes a complex square root of it, and only the Hermitian LLT rejects it. The LDLT classes
  // accept it, since D may be indefinite.
  SparseMatrixType zero_pivot(n, n), negative_pivot(n, n);
  for (Index i = 0; i < n; ++i) {
    zero_pivot.insert(i, i) = (i == 0) ? Scalar(0) : Scalar(1);
    negative_pivot.insert(i, i) = (i == n - 1) ? Scalar(-1) : Scalar(1);
  }
  zero_pivot.makeCompressed();
  negative_pivot.makeCompressed();

  SimplicialLLT<SparseMatrixType> llt(zero_pivot);
  VERIFY(llt.info() == NumericalIssue);
  verify_determinant_asserts(llt);

  SimplicialLLT<SparseMatrixType> indefinite_llt(negative_pivot);
  VERIFY(indefinite_llt.info() == NumericalIssue);
  verify_determinant_asserts(indefinite_llt);

  SimplicialLDLT<SparseMatrixType> ldlt(zero_pivot);
  VERIFY(ldlt.info() == NumericalIssue);
  verify_determinant_asserts(ldlt);

  SimplicialNonHermitianLLT<SparseMatrixType> nhllt(zero_pivot);
  VERIFY(nhllt.info() == NumericalIssue);
  verify_determinant_asserts(nhllt);

  SimplicialNonHermitianLDLT<SparseMatrixType> nhldlt(zero_pivot);
  VERIFY(nhldlt.info() == NumericalIssue);
  verify_determinant_asserts(nhldlt);

  SimplicialNonHermitianLLT<SparseMatrixType> nh_indefinite_llt(negative_pivot);
  if (NumTraits<Scalar>::IsComplex) {
    VERIFY(nh_indefinite_llt.info() == Success);
    // L L^T = P A P^T, whichever position the ordering gives the pivot -1.
    using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
    const DenseMatrix L = nh_indefinite_llt.matrixL();
    const DenseMatrix A = DenseMatrix(negative_pivot);
    const DenseMatrix PAPt = nh_indefinite_llt.permutationP() * A * nh_indefinite_llt.permutationP().transpose();
    VERIFY_IS_APPROX(L * L.transpose(), PAPt);
  } else {
    VERIFY(nh_indefinite_llt.info() == NumericalIssue);
    verify_determinant_asserts(nh_indefinite_llt);
  }

  // The deprecated SimplicialCholesky exposes determinant() alone, and reads the same tail.
  SimplicialCholesky<SparseMatrixType> deprecated(zero_pivot);
  VERIFY(deprecated.info() == NumericalIssue);
  VERIFY_RAISES_ASSERT(deprecated.determinant());

  // info() alone would not reject an unfactorized decomposition: it is constructed Success.
  SimplicialLDLT<SparseMatrixType> unfactorized;
  verify_determinant_asserts(unfactorized);
}

template <typename T, typename I_, int flag>
void test_simplicial_cholesky_T() {
  using SparseMatrixType = SparseMatrix<T, flag, I_>;
  SimplicialCholesky<SparseMatrixType, Lower> chol_colmajor_lower_amd;
  SimplicialCholesky<SparseMatrixType, Upper> chol_colmajor_upper_amd;
  SimplicialLLT<SparseMatrixType, Lower> llt_colmajor_lower_amd;
  SimplicialLLT<SparseMatrixType, Upper> llt_colmajor_upper_amd;
  SimplicialLDLT<SparseMatrixType, Lower> ldlt_colmajor_lower_amd;
  SimplicialLDLT<SparseMatrixType, Upper> ldlt_colmajor_upper_amd;
  SimplicialLDLT<SparseMatrixType, Lower, NaturalOrdering<I_> > ldlt_colmajor_lower_nat;
  SimplicialLDLT<SparseMatrixType, Upper, NaturalOrdering<I_> > ldlt_colmajor_upper_nat;
  SimplicialNonHermitianLLT<SparseMatrixType, Lower> nhllt_colmajor_lower_amd;
  SimplicialNonHermitianLLT<SparseMatrixType, Upper> nhllt_colmajor_upper_amd;
  SimplicialNonHermitianLDLT<SparseMatrixType, Lower> nhldlt_colmajor_lower_amd;
  SimplicialNonHermitianLDLT<SparseMatrixType, Upper> nhldlt_colmajor_upper_amd;
  SimplicialNonHermitianLDLT<SparseMatrixType, Lower, NaturalOrdering<I_> > nhldlt_colmajor_lower_nat;
  SimplicialNonHermitianLDLT<SparseMatrixType, Upper, NaturalOrdering<I_> > nhldlt_colmajor_upper_nat;

  check_sparse_spd_solving(chol_colmajor_lower_amd);
  check_sparse_spd_solving(chol_colmajor_upper_amd);
  check_sparse_spd_solving(llt_colmajor_lower_amd);
  check_sparse_spd_solving(llt_colmajor_upper_amd);
  check_sparse_spd_solving(ldlt_colmajor_lower_amd);
  check_sparse_spd_solving(ldlt_colmajor_upper_amd);
  check_sparse_nonhermitian_solving(nhllt_colmajor_lower_amd);
  check_sparse_nonhermitian_solving(nhllt_colmajor_upper_amd);
  check_sparse_nonhermitian_solving(nhldlt_colmajor_lower_amd);
  check_sparse_nonhermitian_solving(nhldlt_colmajor_upper_amd);

  check_sparse_spd_determinant(chol_colmajor_lower_amd);
  check_sparse_spd_determinant(chol_colmajor_upper_amd);
  check_sparse_spd_determinant(llt_colmajor_lower_amd);
  check_sparse_spd_determinant(llt_colmajor_upper_amd);
  check_sparse_spd_determinant(ldlt_colmajor_lower_amd);
  check_sparse_spd_determinant(ldlt_colmajor_upper_amd);
  check_sparse_nonhermitian_determinant(nhllt_colmajor_lower_amd);
  check_sparse_nonhermitian_determinant(nhllt_colmajor_upper_amd);
  check_sparse_nonhermitian_determinant(nhldlt_colmajor_lower_amd);
  check_sparse_nonhermitian_determinant(nhldlt_colmajor_upper_amd);

  check_sparse_spd_log_abs_determinant(llt_colmajor_lower_amd);
  check_sparse_spd_log_abs_determinant(llt_colmajor_upper_amd);
  check_sparse_spd_log_abs_determinant(ldlt_colmajor_lower_amd);
  check_sparse_spd_log_abs_determinant(ldlt_colmajor_upper_amd);
  check_sparse_nonhermitian_log_abs_determinant(nhllt_colmajor_lower_amd);
  check_sparse_nonhermitian_log_abs_determinant(nhllt_colmajor_upper_amd);
  check_sparse_nonhermitian_log_abs_determinant(nhldlt_colmajor_lower_amd);
  check_sparse_nonhermitian_log_abs_determinant(nhldlt_colmajor_upper_amd);

  test_simplicial_cholesky_determinant_asserts<SparseMatrixType>();

  check_sparse_spd_solving(ldlt_colmajor_lower_nat, (std::min)(300, EIGEN_TEST_MAX_SIZE), 1000);
  check_sparse_spd_solving(ldlt_colmajor_upper_nat, (std::min)(300, EIGEN_TEST_MAX_SIZE), 1000);
  check_sparse_nonhermitian_solving(nhldlt_colmajor_lower_nat, (std::min)(300, EIGEN_TEST_MAX_SIZE), 1000);
  check_sparse_nonhermitian_solving(nhldlt_colmajor_upper_nat, (std::min)(300, EIGEN_TEST_MAX_SIZE), 1000);
}

template <typename Scalar>
void test_simplicial_cholesky_scatter(Index bandwidth) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using SparseMatrixType = SparseMatrix<Scalar, ColMajor, long long>;
  const Index n = 67;
  DenseMatrix matrix = DenseMatrix::Zero(n, n);
  for (Index j = 0; j < n; ++j) {
    matrix(j, j) = RealScalar(2 * bandwidth + 1);
    for (Index i = j + 1; i < (std::min)(n, j + bandwidth + 1); ++i) {
      matrix(i, j) = Scalar(0.125) + Scalar(0.0625) * internal::random<Scalar>();
      matrix(j, i) = numext::conj(matrix(i, j));
    }
  }
  SparseMatrixType sparse = matrix.sparseView();
  SimplicialLLT<SparseMatrixType, Lower, NaturalOrdering<long long>> solver;
  SimplicialLDLT<SparseMatrixType, Lower, NaturalOrdering<long long>> ldlt;
  solver.analyzePattern(sparse);
  ldlt.analyzePattern(sparse);
  // Reconstruction error scales with the O(n * epsilon) factorization backward error.
  const RealScalar tolerance = RealScalar(16 * n) * NumTraits<RealScalar>::epsilon();
  DenseMatrix lower;
  for (int repeat = 0; repeat < 2; ++repeat) {
    solver.factorize(sparse);
    VERIFY_IS_EQUAL(solver.info(), Success);
    lower = solver.matrixL();
    VERIFY((lower * lower.adjoint() - matrix).norm() <= tolerance * matrix.norm());
    ldlt.factorize(sparse);
    VERIFY_IS_EQUAL(ldlt.info(), Success);
    lower = ldlt.matrixL();
    VERIFY((lower * ldlt.vectorD().asDiagonal() * lower.adjoint() - matrix).norm() <= tolerance * matrix.norm());
    matrix.diagonal().array() += Scalar(1);
    sparse.diagonal().array() += Scalar(1);
  }
}

// The factor, the permutations and the elimination tree number rows and columns with StorageIndex. A size beyond
// its range used to wrap, so that a 300 x 300 matrix with signed char indices got a 44 x 44 factor.
template <template <typename, int, typename> class Solver, int UpLo>
void test_simplicial_cholesky_narrow_index() {
  using SpMat = SparseMatrix<double, ColMajor, signed char>;
  const Index highest = NumTraits<signed char>::highest();
  // Every stored index fits signed char, also when the size does not.
  const auto diagonal = [=](Index n) {
    SpMat A(n, n);
    for (Index i = 0; i < (std::min)(n, highest); ++i) A.insert(i, i) = double(i + 1);
    A.makeCompressed();
    return A;
  };

  Solver<SpMat, UpLo, NaturalOrdering<signed char>> solver(diagonal(highest));
  VERIFY_IS_EQUAL(solver.info(), Success);
  const VectorXd b = VectorXd::LinSpaced(highest, 1, double(highest));
  VERIFY_IS_APPROX(solver.solve(b), VectorXd::Ones(highest));
#ifdef EIGEN_EXCEPTIONS
  for (Index n : {highest + 1, Index(300)}) {
    VERIFY(throws_bad_alloc([&] { solver.compute(diagonal(n)); }));
    // The solver still holds the factorization of the first matrix.
    VERIFY_IS_EQUAL(solver.rows(), highest);
    VERIFY_IS_APPROX(solver.solve(b), VectorXd::Ones(highest));
  }
#endif
}

// The entry count of the factor is not bounded by the dimension: the symmetric arrowhead matrix with a dense first row
// and column fills the factor in completely in natural order, n (n + 1) / 2 entries of L, and 32767 is the largest
// that short can count. The prefix sum of the column counts wrapped, and the factorization then wrote through a null
// pointer. Independent blocks after the arrowhead adjust the count to the limit: a 1 x 1 block adds one entry of L, a
// 2 x 2 block one entry of the strictly lower factor of an LDLT.
template <template <typename, int, typename> class Solver, int UpLo>
void test_simplicial_cholesky_factor_entry_count(Index arrowSize, Index blockSize) {
  using SpMat = SparseMatrix<double, ColMajor, short>;
  using SolverType = Solver<SpMat, UpLo, NaturalOrdering<short>>;
  const Index fitting = 127;  // blocks that bring the factor to 32767 entries
  const auto matrix = [&](Index arrow, Index blocks) {
    const Index n = arrow + blocks * blockSize;
    std::vector<Triplet<double>> triplets;
    for (Index j = 0; j < arrow; ++j) {
      triplets.emplace_back(j, j, double(arrow + 4));
      if (j > 0) {
        triplets.emplace_back(0, j, 1.0);
        triplets.emplace_back(j, 0, 1.0);
      }
    }
    for (Index b = 0; b < blocks; ++b) {
      for (Index k = 0; k < blockSize; ++k) {
        triplets.emplace_back(arrow + b * blockSize + k, arrow + b * blockSize + k, 4.0);
        if (k > 0) {
          triplets.emplace_back(arrow + b * blockSize + k, arrow + b * blockSize + k - 1, 1.0);
          triplets.emplace_back(arrow + b * blockSize + k - 1, arrow + b * blockSize + k, 1.0);
        }
      }
    }
    SpMat A(n, n);
    A.setFromTriplets(triplets.begin(), triplets.end());
    return A;
  };
  // The backward error of the solve is a few n eps |A| |x| for these diagonally dominant matrices.
  const auto solves = [&](const SolverType& solver, const SpMat& A) {
    const Index n = A.rows();
    const VectorXd b = A * VectorXd::LinSpaced(n, 1.0, 2.0);
    const VectorXd x = solver.solve(b);
    return solver.info() == Success && x.allFinite() &&
           (A * x - b).norm() <= 16 * double(n) * NumTraits<double>::epsilon() * A.norm() * x.norm();
  };

  for (const SpMat& A : {matrix(150, 0), matrix(arrowSize, fitting)}) {
    SolverType solver(A);
    VERIFY(solves(solver, A));
  }
#ifdef EIGEN_EXCEPTIONS
  SolverType solver;
  const SpMat small = matrix(150, 0);
  // A solver whose first computation throws reports that it holds no factorization.
  VERIFY(throws_bad_alloc([&] { solver.compute(matrix(arrowSize, fitting + 1)); }));
  VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
  solver.compute(small);
  VERIFY(solves(solver, small));
  for (const SpMat& A : {matrix(arrowSize, fitting + 1), matrix(300, 0)}) {
    VERIFY(throws_bad_alloc([&] { solver.compute(A); }));
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
    solver.compute(small);
    VERIFY(throws_bad_alloc([&] { solver.analyzePattern(A); }));
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
    // The solver recovers.
    solver.compute(small);
    VERIFY(solves(solver, small));
  }
#endif
}

// In an arrowhead matrix the last unknown is coupled to all the others: the root of the elimination tree has n - 1
// children and L has no fill-in. The analysis must be linear in the number of children of a node. If it is quadratic
// it takes about n^2 / 2 = 5e11 steps here, so a regression shows up as a timeout, not as a failed VERIFY.
// The shared harnesses compare against a dense reference, which does not fit at this size.
template <typename Ordering>
void test_simplicial_cholesky_many_children() {
  using SparseMatrixType = SparseMatrix<double>;
  const int n = 1000000;
  std::vector<Triplet<double>> triplets;
  triplets.reserve(2 * n - 1);
  for (int j = 0; j < n - 1; ++j) {
    triplets.emplace_back(j, j, 2.0);
    triplets.emplace_back(n - 1, j, 1.0);
  }
  triplets.emplace_back(n - 1, n - 1, double(n));
  SparseMatrixType arrowhead(n, n);
  arrowhead.setFromTriplets(triplets.begin(), triplets.end());

  SimplicialLLT<SparseMatrixType, Lower, Ordering> llt(arrowhead);
  VERIFY_IS_EQUAL(llt.info(), Success);
  VERIFY_IS_EQUAL(llt.matrixL().nestedExpression().nonZeros(), arrowhead.nonZeros());
  VectorXd x = VectorXd::Ones(n);
  VectorXd b = arrowhead.selfadjointView<Lower>() * x;
  VERIFY_IS_APPROX(llt.solve(b), x);
}

// The right-hand side of a sparse solve may refer to the destination, and the solution may have fewer columns than it:
// B = solver.solve(B.col(j)) has to read B before B is resized or overwritten.
template <typename Scalar>
void test_simplicial_cholesky_sparse_rhs_aliases_destination() {
  using SparseMatrixType = SparseMatrix<Scalar>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = internal::random<Index>(5, 30);
  const Index rhsCols = internal::random<Index>(40, 100);
  const Index count = internal::random<Index>(2, 6);
  DenseMatrix dA = DenseMatrix::Zero(n, n);
  for (Index j = 0; j < n; ++j) {
    dA(j, j) = Scalar(4);
    if (j > 0) dA(j, j - 1) = dA(j - 1, j) = Scalar(1);
  }
  const SparseMatrixType A = dA.sparseView();
  const DenseMatrix dB = DenseMatrix::Random(n, rhsCols);
  const SparseMatrixType B = dB.sparseView();
  SimplicialLLT<SparseMatrixType> llt(A);
  SimplicialLDLT<SparseMatrixType> ldlt(A);
  VERIFY_IS_EQUAL(llt.info(), Success);
  VERIFY_IS_EQUAL(ldlt.info(), Success);
  // The dense solve does not go through the sparse assignment.
  const DenseMatrix refX = llt.solve(dB);
  SparseMatrixType X;

  X = B;
  X = llt.solve(X);
  VERIFY_IS_APPROX(DenseMatrix(X), refX);

  // Column 0 comes first: a destination that is resized too early has lost its entries, but the first outer indices
  // are still inside its shrunk array, so the solution is wrong without the test relying on an out-of-bounds read.
  for (Index start : {Index(0), internal::random<Index>(1, rhsCols - count)}) {
    X = B;
    X = llt.solve(X.col(start));
    VERIFY_IS_APPROX(DenseMatrix(X), refX.col(start));

    X = B;
    X = llt.solve(X.middleCols(start, count));
    VERIFY_IS_APPROX(DenseMatrix(X), refX.middleCols(start, count));

    X = B;
    X = ldlt.solve(X.middleCols(start, count));
    VERIFY_IS_APPROX(DenseMatrix(X), refX.middleCols(start, count));
  }
}

#ifdef EIGEN_EXCEPTIONS
// The numeric phase rewrites the factor in place, and a throw leaves it half written. AnnoyingScalar throws from the
// pivot computation d = D(k,k) * scale + shift after a countdown. The status must not stay Success from the symbolic
// phase, since solve() checks only the status in a release build.
template <typename Solver>
void test_simplicial_cholesky_numeric_phase_throws() {
  using SpMat = SparseMatrix<AnnoyingScalar>;
  const Index n = 8;
  SpMat A(n, n);
  for (Index j = 0; j < n; ++j) {
    A.insert(j, j) = AnnoyingScalar(4.0);
    if (j > 0) A.insert(j, j - 1) = AnnoyingScalar(-1.0);
  }
  A.makeCompressed();
  const Matrix<AnnoyingScalar, Dynamic, 1> b = Matrix<AnnoyingScalar, Dynamic, 1>::Ones(n);

  const auto throws = [](auto&& f) {
    AnnoyingScalar::dont_throw = false;
    AnnoyingScalar::countdown = 1;
    bool thrown = false;
    try {
      f();
    } catch (const my_exception&) {
      thrown = true;
    }
    AnnoyingScalar::dont_throw = true;
    return thrown;
  };
  AnnoyingScalar::dont_throw = true;

  Solver solver;
  VERIFY(throws([&] { solver.compute(A); }));
  VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
  VERIFY_RAISES_ASSERT(solver.solve(b).eval());

  solver.compute(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  solver.analyzePattern(A);
  VERIFY(throws([&] { solver.factorize(A); }));
  VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
  VERIFY_RAISES_ASSERT(solver.solve(b).eval());
  // The analysis is still held, so the factorization can be redone.
  solver.factorize(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.solve(b).eval().rows(), n);
}

// compute() and analyzePattern() copy the matrix before the ordering, and that allocation can throw too. Forbidding
// heap allocation makes it raise an assertion instead. The solver must not keep reporting Success for the previous
// matrix, whose factor solve() would apply to a right-hand side of the new size.
template <typename Solver>
void test_simplicial_cholesky_first_allocation_throws() {
  using SpMat = typename Solver::MatrixType;
  const auto tridiagonal = [](Index n) {
    SpMat A(n, n);
    for (Index j = 0; j < n; ++j) {
      A.insert(j, j) = 4.0;
      if (j > 0) A.insert(j, j - 1) = -1.0;
    }
    A.makeCompressed();
    return A;
  };
  const SpMat small = tridiagonal(8), large = tridiagonal(16);
  const VectorXd b = VectorXd::Ones(large.rows());

  Solver solver;
  for (int call = 0; call < 2; ++call) {
    solver.compute(small);
    VERIFY_IS_EQUAL(solver.info(), Success);
    internal::set_is_malloc_allowed(false);
    if (call == 0) VERIFY_RAISES_ASSERT(solver.compute(large));
    if (call == 1) VERIFY_RAISES_ASSERT(solver.analyzePattern(large));
    internal::set_is_malloc_allowed(true);
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
    VERIFY_RAISES_ASSERT(solver.solve(b).eval());
  }
  solver.compute(large);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(large.template selfadjointView<Lower>() * solver.solve(b), b);
}
#endif

// The pattern of a SimplicialCholesky factor depends on its mode: an LLT factor stores its diagonal in L, an LDLT
// factor in D. Factorizing in one mode into the pattern of the other wrote past the end of the factor (LLT) or left an
// entry with an unwritten row index in every column (LDLT), and a solve read the factor in the wrong mode. A change of
// mode ends the analysis and the factorization; setting the same mode again keeps them.
template <typename Scalar>
void test_simplicial_cholesky_set_mode() {
  using SpMat = SparseMatrix<Scalar>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  // Tridiagonal, so that a factorization into the pattern of the other mode runs through to the last column.
  const Index n = 40;
  SpMat A(n, n);
  for (Index j = 0; j < n; ++j) {
    A.insert(j, j) = Scalar(4);
    if (j > 0) {
      A.insert(j, j - 1) = Scalar(-1);
      A.insert(j - 1, j) = Scalar(-1);
    }
  }
  A.makeCompressed();
  const Vector b = Vector::LinSpaced(n, Scalar(1), Scalar(2));
  const Scalar det = Matrix<Scalar, Dynamic, Dynamic>(A).determinant();
  // The backward error is a few n eps |A| |x| for this diagonally dominant matrix.
  const auto verify_solves = [&](const SimplicialCholesky<SpMat>& solver, SimplicialCholeskyMode mode) {
    VERIFY_IS_EQUAL(solver.info(), Success);
    VERIFY_IS_EQUAL(solver.vectorD().size(), mode == SimplicialCholeskyLDLT ? n : 0);
    const Vector x = solver.solve(b);
    VERIFY((A * x - b).norm() <= RealScalar(16 * n) * NumTraits<RealScalar>::epsilon() * A.norm() * x.norm());
    VERIFY_IS_APPROX(solver.determinant(), det);
  };

  for (const SimplicialCholeskyMode first : {SimplicialCholeskyLDLT, SimplicialCholeskyLLT}) {
    const SimplicialCholeskyMode second =
        first == SimplicialCholeskyLDLT ? SimplicialCholeskyLLT : SimplicialCholeskyLDLT;
    SimplicialCholesky<SpMat> solver;
    solver.setMode(first);
    solver.analyzePattern(A);
    solver.setMode(second);
    VERIFY_RAISES_ASSERT(solver.factorize(A));
    solver.analyzePattern(A);
    solver.setMode(second);
    solver.factorize(A);
    verify_solves(solver, second);

    solver.setMode(first);
    VERIFY_IS_EQUAL(solver.info(), NumericalIssue);
    VERIFY_RAISES_ASSERT(solver.solve(b).eval());
    VERIFY_RAISES_ASSERT(solver.determinant());
    solver.compute(A);
    verify_solves(solver, first);
  }
}

EIGEN_DECLARE_TEST(simplicial_cholesky) {
  CALL_SUBTEST_31(test_simplicial_cholesky_scatter<float>(3));
  CALL_SUBTEST_31(test_simplicial_cholesky_scatter<float>(37));
  CALL_SUBTEST_32(test_simplicial_cholesky_scatter<std::complex<float>>(3));
  CALL_SUBTEST_32(test_simplicial_cholesky_scatter<std::complex<float>>(37));
  CALL_SUBTEST_31((test_simplicial_cholesky_narrow_index<SimplicialLLT, Lower>()));
  CALL_SUBTEST_31((test_simplicial_cholesky_narrow_index<SimplicialLDLT, Upper>()));
  CALL_SUBTEST_31((test_simplicial_cholesky_factor_entry_count<SimplicialLLT, Lower>(255, 1)));
  CALL_SUBTEST_31((test_simplicial_cholesky_factor_entry_count<SimplicialLDLT, Lower>(256, 2)));
  CALL_SUBTEST_31(test_simplicial_cholesky_set_mode<double>());
  CALL_SUBTEST_32(test_simplicial_cholesky_set_mode<std::complex<float>>());
#ifdef EIGEN_EXCEPTIONS
  CALL_SUBTEST_31((test_simplicial_cholesky_numeric_phase_throws<SimplicialLLT<SparseMatrix<AnnoyingScalar>>>()));
  CALL_SUBTEST_31((test_simplicial_cholesky_numeric_phase_throws<SimplicialLDLT<SparseMatrix<AnnoyingScalar>>>()));
  CALL_SUBTEST_31((test_simplicial_cholesky_first_allocation_throws<SimplicialLLT<SparseMatrix<double>>>()));
  CALL_SUBTEST_31((test_simplicial_cholesky_first_allocation_throws<SimplicialLDLT<SparseMatrix<double>>>()));
#endif
  CALL_SUBTEST_11((test_simplicial_cholesky_T<double, int, ColMajor>()));
  CALL_SUBTEST_11(test_simplicial_cholesky_many_children<AMDOrdering<int>>());
  CALL_SUBTEST_11(test_simplicial_cholesky_many_children<NaturalOrdering<int>>());
  CALL_SUBTEST_12((test_simplicial_cholesky_T<std::complex<double>, int, ColMajor>()));
  CALL_SUBTEST_13((test_simplicial_cholesky_T<double, long int, ColMajor>()));
  CALL_SUBTEST_21((test_simplicial_cholesky_T<double, int, RowMajor>()));
  CALL_SUBTEST_22((test_simplicial_cholesky_T<std::complex<double>, int, RowMajor>()));
  CALL_SUBTEST_23((test_simplicial_cholesky_T<double, long int, RowMajor>()));
  CALL_SUBTEST_11(test_simplicial_cholesky_sparse_rhs_aliases_destination<double>());
  CALL_SUBTEST_12(test_simplicial_cholesky_sparse_rhs_aliases_destination<std::complex<double>>());
}
