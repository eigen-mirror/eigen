// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2012 Desire Nuentsa Wakam <desire.nuentsa_wakam@inria.fr>
// Copyright (C) 2014 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// SPDX-License-Identifier: MPL-2.0

// Lets test_sparseqr_failed_allocation() make a chosen dynamic allocation fail, dense or sparse.
static void on_dense_allocation(long int size, int Size);
static void on_sparse_allocation();
#define EIGEN_DENSE_STORAGE_CTOR_PLUGIN \
  { on_dense_allocation(size, Size); }
#define EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN on_sparse_allocation();

#include "sparse_solver.h"
#include <Eigen/SparseQR>

// When nonnegative, the number of dynamic allocations that succeed before one fails.
static Index allocations_before_failure = -1;
static void on_sparse_allocation() {
  if (allocations_before_failure < 0) return;
  const bool fail = allocations_before_failure == 0;
  --allocations_before_failure;
  if (fail) internal::throw_std_bad_alloc();
}
static void on_dense_allocation(long int, int Size) {
  if (Size == Dynamic) on_sparse_allocation();
}

template <typename MatrixType, typename DenseMat>
int generate_sparse_rectangular_problem(MatrixType& A, DenseMat& dA, int maxRows = 300, int maxCols = 150) {
  eigen_assert(maxRows >= maxCols);
  using Scalar = typename MatrixType::Scalar;
  int rows = internal::random<int>(1, maxRows);
  int cols = internal::random<int>(1, maxCols);
  double density = (std::max)(8. / (rows * cols), 0.01);

  A.resize(rows, cols);
  dA.resize(rows, cols);
  initSparse<Scalar>(density, dA, A, ForceNonZeroDiag);
  A.makeCompressed();
  int nop = internal::random<int>(0, internal::random<double>(0, 1) > 0.5 ? cols / 2 : 0);
  for (int k = 0; k < nop; ++k) {
    int j0 = internal::random<int>(0, cols - 1);
    int j1 = internal::random<int>(0, cols - 1);
    Scalar s = internal::random<Scalar>();
    A.col(j0) = s * A.col(j1);
    dA.col(j0) = s * dA.col(j1);
  }

  //   if(rows<cols) {
  //     A.conservativeResize(cols,cols);
  //     dA.conservativeResize(cols,cols);
  //     dA.bottomRows(cols-rows).setZero();
  //   }

  return rows;
}

template <typename Scalar>
void test_sparseqr_scalar() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using MatrixType = SparseMatrix<Scalar, ColMajor>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVector = Matrix<Scalar, Dynamic, 1>;
  MatrixType A;
  DenseMat dA;
  DenseVector refX, x, b;
  SparseQR<MatrixType, COLAMDOrdering<int> > solver;
  generate_sparse_rectangular_problem(A, dA);

  b = dA * DenseVector::Random(A.cols());
  solver.compute(A);

  // Q should be MxM
  VERIFY_IS_EQUAL(solver.matrixQ().rows(), A.rows());
  VERIFY_IS_EQUAL(solver.matrixQ().cols(), A.rows());

  // R should be MxN
  VERIFY_IS_EQUAL(solver.matrixR().rows(), A.rows());
  VERIFY_IS_EQUAL(solver.matrixR().cols(), A.cols());

  // Q and R can be multiplied
  DenseMat recoveredA = solver.matrixQ() * DenseMat(solver.matrixR().template triangularView<Upper>()) *
                        solver.colsPermutation().transpose();
  VERIFY_IS_EQUAL(recoveredA.rows(), A.rows());
  VERIFY_IS_EQUAL(recoveredA.cols(), A.cols());

  // and in the full rank case the original matrix is recovered
  if (solver.rank() == A.cols()) {
    VERIFY_IS_APPROX(A, recoveredA);
  }

  if (internal::random<float>(0, 1) > 0.5f)
    solver.factorize(A);  // this checks that calling analyzePattern is not needed if the pattern do not change.
  if (solver.info() != Success) {
    std::cerr << "sparse QR factorization failed\n";
    exit(0);
    return;
  }
  x = solver.solve(b);
  if (solver.info() != Success) {
    std::cerr << "sparse QR factorization failed\n";
    exit(0);
    return;
  }

  // Compare with a dense QR solver
  ColPivHouseholderQR<DenseMat> dqr(dA);
  refX = dqr.solve(b);

  bool rank_deficient = A.cols() > A.rows() || dqr.rank() < A.cols();
  if (rank_deficient) {
    // rank deficient problem -> we might have to increase the threshold
    // to get a correct solution.
    RealScalar th = RealScalar(20) * dA.colwise().norm().maxCoeff() * RealScalar(A.rows() + A.cols()) *
                    NumTraits<RealScalar>::epsilon();
    for (Index k = 0; (k < 16) && !test_isApprox(A * x, b); ++k) {
      th *= RealScalar(10);
      solver.setPivotThreshold(th);
      solver.compute(A);
      x = solver.solve(b);
    }
  }

  VERIFY_IS_APPROX(A * x, b);

  // For rank deficient problem, the estimated rank might
  // be slightly off, so let's only raise a warning in such cases.
  if (rank_deficient) ++g_test_level;
  VERIFY_IS_EQUAL(solver.rank(), dqr.rank());
  if (rank_deficient) --g_test_level;

  if (solver.rank() == A.cols())  // full rank
    VERIFY_IS_APPROX(x, refX);
  //   else
  //     VERIFY((dA * refX - b).norm() * 2 > (A * x - b).norm() );

  // Compute explicitly the matrix Q
  MatrixType Q, QtQ, idM;
  Q = solver.matrixQ();
  // Check  ||Q' * Q - I ||
  QtQ = Q * Q.adjoint();
  idM.resize(Q.rows(), Q.rows());
  idM.setIdentity();
  VERIFY(idM.isApprox(QtQ));

  // Q to dense
  DenseMat dQ;
  dQ = solver.matrixQ();
  VERIFY_IS_APPROX(Q, dQ);
}

template <typename = void>
void test_sparseqr_factorize_uncompressed_input() {
  using MatrixType = SparseMatrix<double, ColMajor>;
  using Vector = VectorXd;
  using Solver = SparseQR<MatrixType, NaturalOrdering<int> >;

  MatrixType uncompressed(2, 2);
  VectorXi reserve(2);
  reserve << 2, 3;
  uncompressed.reserve(reserve);
  uncompressed.insert(0, 0) = 1.0;
  uncompressed.insert(0, 1) = 0.5;
  uncompressed.insert(1, 1) = 1.0;

  // Poison inactive capacity so factorize() must ignore unused slots in the
  // uncompressed input instead of treating reserved space as structural nnz.
  uncompressed.innerIndexPtr()[1] = 1;
  uncompressed.valuePtr()[1] = 7.0;

  MatrixType compressed = uncompressed;
  compressed.makeCompressed();

  Vector b(2);
  b << 1.0, 2.0;
  Vector expected(2);
  expected << 0.0, 2.0;

  Solver compressed_solver;
  compressed_solver.compute(compressed);
  VERIFY_IS_EQUAL(compressed_solver.info(), Success);
  VERIFY_IS_APPROX(compressed_solver.solve(b), expected);

  Solver two_step_solver;
  two_step_solver.analyzePattern(compressed);
  two_step_solver.factorize(uncompressed);
  VERIFY_IS_EQUAL(two_step_solver.info(), Success);
  VERIFY_IS_APPROX(two_step_solver.solve(b), expected);
}

template <typename OrderingType, typename DenseMat, typename DenseRhs>
void verify_sparseqr_solves(const DenseMat& denseA, const DenseRhs& b, Index expectedRank) {
  using Scalar = typename DenseMat::Scalar;
  using MatrixType = SparseMatrix<Scalar, ColMajor>;
  using SolutionType = Matrix<Scalar, Dynamic, 1>;

  MatrixType A = denseA.sparseView();
  A.makeCompressed();

  SparseQR<MatrixType, OrderingType> solver(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.rank(), expectedRank);
  VERIFY(!solver.lastPivotLookAheadSkipped());

  SolutionType x = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(denseA * x, b);
}

template <typename = void>
void test_sparseqr_lookahead_rejects_replaceable_weak_pivot() {
  Matrix<double, 4, 5> denseA;
  denseA << 10.875, 0.0, 0.0, 0.0, 0.0, -0.397597, 12.1403, 0.0, 0.0, 0.0317254, -0.851737, -0.0269339, 11.3113,
      0.0130592, 0.0, -0.676106, 0.0, 0.138752, 8.57745, 0.0;
  Matrix<double, 4, 1> b;
  b << 10.3612, -2.27836, -10.3179, -7.49344;

  verify_sparseqr_solves<COLAMDOrdering<int> >(denseA, b, 4);
}

template <typename = void>
void test_sparseqr_tiny_independent_column() {
  Matrix<double, 2, 3> denseA;
  Matrix<double, 2, 1> b;

  denseA << 0.5, 0.0, 0.0, 0.0, 1e12, 0.0;
  b << 0.5, 0.0;
  verify_sparseqr_solves<COLAMDOrdering<int> >(denseA, b, 2);

  denseA << 1e12, 1e12, 0.0, 0.0, 0.5, 0.0;
  b << 0.0, 0.5;
  verify_sparseqr_solves<COLAMDOrdering<int> >(denseA, b, 2);
}

template <typename = void>
void test_sparseqr_lookahead_preserves_needed_weak_direction() {
  Matrix<double, 3, 4> denseA;
  Matrix<double, 3, 1> b;

  denseA << 1.0, 1.0, 0.0, 0.0, 0.0, 5e-13, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0;
  b << 0.0, 5.0, 0.0;
  verify_sparseqr_solves<NaturalOrdering<int> >(denseA, b, 3);

  denseA << 1.0, 1.0, 0.0, 0.0, 0.0, 5e-13, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0;
  b << 0.0, 5.0, 0.0;
  verify_sparseqr_solves<NaturalOrdering<int> >(denseA, b, 3);
}

template <typename = void>
void test_sparseqr_explicit_threshold_disables_lookahead() {
  using MatrixType = SparseMatrix<double, ColMajor>;
  using Solver = SparseQR<MatrixType, NaturalOrdering<int> >;

  Matrix<double, 2, 3> denseA;
  const double weak_pivot = 5e-13;
  denseA << 1.0, 1.0, 0.0, 0.0, weak_pivot, 1.0;

  MatrixType A = denseA.sparseView();
  A.makeCompressed();

  Solver default_solver(A);
  VERIFY_IS_EQUAL(default_solver.info(), Success);
  VERIFY_IS_EQUAL(default_solver.rank(), 2);
  VERIFY(!default_solver.lastPivotLookAheadSkipped());

  const Solver::PermutationType::IndicesType& defaultPerm = default_solver.colsPermutation().indices();
  VERIFY_IS_EQUAL(defaultPerm.size(), 3);
  for (Index j = 0; j < defaultPerm.size(); ++j) {
    VERIFY(defaultPerm(j) >= 0);
    VERIFY(defaultPerm(j) < defaultPerm.size());
    for (Index k = j + 1; k < defaultPerm.size(); ++k) {
      VERIFY_IS_NOT_EQUAL(defaultPerm(j), defaultPerm(k));
    }
  }
  Matrix<double, 2, 1> b;
  b << 1.0, 1.0;
  VectorXd x = default_solver.solve(b);
  VERIFY_IS_EQUAL(default_solver.info(), Success);
  VERIFY_IS_APPROX(denseA * x, b);

  Solver explicit_threshold_solver;
  explicit_threshold_solver.setPivotThreshold(1e-14);
  explicit_threshold_solver.compute(A);
  VERIFY_IS_EQUAL(explicit_threshold_solver.info(), Success);
  VERIFY_IS_EQUAL(explicit_threshold_solver.rank(), 2);
  VERIFY(!explicit_threshold_solver.lastPivotLookAheadSkipped());
  VERIFY_IS_EQUAL(explicit_threshold_solver.colsPermutation().indices()(0), 0);
  VERIFY_IS_EQUAL(explicit_threshold_solver.colsPermutation().indices()(1), 1);
  VERIFY_IS_EQUAL(explicit_threshold_solver.colsPermutation().indices()(2), 2);
}

template <typename Scalar>
void test_sparseqr_16bit_default_threshold(int n, float tol) {
  // Factorize a well-conditioned, full-rank, diagonally dominant tridiagonal
  // (4 on the diagonal, -1 off-diagonal) system with the default pivot
  // threshold. The default threshold 20*(m+n)*max2Norm*epsilon used to be
  // computed entirely in the 16-bit scalar type, where 20*(m+n)*epsilon
  // exceeds 1 for m+n as small as 52 (half) or 7 (bfloat16) -- so every pivot
  // was rejected and the reported rank collapsed to 0 with info()==Success.
  using MatrixType = SparseMatrix<Scalar, ColMajor>;
  using DenseVector = Matrix<Scalar, Dynamic, 1>;

  MatrixType A(n, n);
  A.reserve(VectorXi::Constant(n, 3));
  for (int j = 0; j < n; ++j) {
    if (j > 0) A.insert(j - 1, j) = Scalar(-1);
    A.insert(j, j) = Scalar(4);
    if (j + 1 < n) A.insert(j + 1, j) = Scalar(-1);
  }
  A.makeCompressed();

  SparseQR<MatrixType, COLAMDOrdering<int> > solver(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.rank(), Index(n));

  const DenseVector b = A * DenseVector::Ones(n);
  const DenseVector x = solver.solve(b);
  VERIFY_IS_EQUAL(solver.info(), Success);
  // Check the relative residual in float: 16-bit norms of length-n vectors are
  // unreliable. A is diagonally dominant with cond(A) <= 3, so a small
  // residual also implies an accurate solution.
  const VectorXf residual = (A * x - b).template cast<float>();
  VERIFY(residual.norm() <= tol * b.template cast<float>().norm());
}

// Without columns there is no Householder vector, but factorize() still opened the first column of Q.
template <typename T = double>
void test_sparseqr_empty() {
  for (Index rows : {0, 3}) {
    SparseMatrix<T> A(rows, 0);
    A.makeCompressed();
    SparseQR<SparseMatrix<T>, COLAMDOrdering<int> > qr(A);
    VERIFY_IS_EQUAL(qr.info(), Success);
    VERIFY_IS_EQUAL(qr.rank(), 0);
    Matrix<T, Dynamic, 1> x = qr.solve(Matrix<T, Dynamic, 1>::Ones(rows));
    VERIFY_IS_EQUAL(x.size(), 0);
  }
}

// A matrix with a zero dimension, in particular zero rows and some columns, has rank 0 and an empty Q.
template <typename T = double>
void test_sparseqr_zero_dimension() {
  using SM = SparseMatrix<T>;
  using DenseMat = Matrix<T, Dynamic, Dynamic>;
  const Index shapes[][2] = {{0, 0}, {0, 3}, {0, 1}, {3, 0}};
  for (const auto& shape : shapes) {
    const Index rows = shape[0], cols = shape[1];
    SM A(rows, cols);
    A.makeCompressed();
    for (int natural = 0; natural < 2; ++natural) {
      SparseQR<SM, COLAMDOrdering<int> > colamd;
      SparseQR<SM, NaturalOrdering<int> > natur;
      auto check = [&](auto& qr) {
        qr.compute(A);
        VERIFY_IS_EQUAL(qr.info(), Success);
        VERIFY_IS_EQUAL(qr.rank(), 0);
        VERIFY_IS_EQUAL(qr.rows(), rows);
        VERIFY_IS_EQUAL(qr.cols(), cols);
        VERIFY_IS_EQUAL(qr.matrixR().rows(), rows);
        VERIFY_IS_EQUAL(qr.matrixR().cols(), cols);
        VERIFY_IS_EQUAL(qr.matrixR().nonZeros(), 0);
        VERIFY_IS_EQUAL(qr.colsPermutation().size(), cols);

        const DenseMat B = DenseMat::Ones(rows, 2);
        const DenseMat X = qr.solve(B);
        VERIFY_IS_EQUAL(X.rows(), cols);
        VERIFY_IS_EQUAL(X.cols(), 2);
        VERIFY_IS_EQUAL(X.cwiseAbs().sum(), typename NumTraits<T>::Real(0));

        // Q is rows x rows and, with no reflector, the identity.
        const DenseMat QB = qr.matrixQ() * B;
        VERIFY_IS_EQUAL(QB.rows(), rows);
        VERIFY_IS_EQUAL(QB.cols(), 2);
        VERIFY_IS_EQUAL(QB, B);
        const DenseMat QtB = qr.matrixQ().adjoint() * B;
        VERIFY_IS_EQUAL(QtB, B);
        const DenseMat Q = qr.matrixQ() * DenseMat::Identity(rows, rows);
        VERIFY_IS_EQUAL(Q.rows(), rows);
        VERIFY_IS_EQUAL(Q.cols(), rows);
        VERIFY_IS_EQUAL(Q, DenseMat::Identity(rows, rows));
      };
      if (natural)
        check(natur);
      else
        check(colamd);
    }
  }
}

// solve() works on max(rows, cols) rows, more than a destination with a compile-time bound for the unknowns can hold.
template <typename Scalar>
void test_sparseqr_solve_bounded_destination() {
  using MatrixType = SparseMatrix<Scalar, ColMajor>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = 12, cols = 3;
  const DenseMat dA = DenseMat::Random(rows, cols);
  MatrixType A = dA.sparseView();
  A.makeCompressed();
  const DenseMat b = DenseMat::Random(rows, 2);
  const DenseMat refX = dA.colPivHouseholderQr().solve(b);

  SparseQR<MatrixType, COLAMDOrdering<int> > solver(A);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_EQUAL(solver.rank(), cols);

  check_solve_bounded_destination<3>(solver, b.col(0), refX.col(0));

  const Matrix<Scalar, Dynamic, Dynamic, RowMajor, 4, 2> boundedMatrix = solver.solve(b);
  VERIFY_IS_APPROX(boundedMatrix, refX);
}

// SparseQR numbers rows and columns with StorageIndex. A dimension beyond its range used to wrap, and analyzePattern()
// then wrote in front of the column permutation. Every stored index of these matrices fits signed char.
template <typename T = double>
void test_sparseqr_narrow_index() {
  using SpMat = SparseMatrix<T, ColMajor, signed char>;
  const Index highest = NumTraits<signed char>::highest();
  const Index sizes[][2] = {{4, highest}, {4, highest + 1}, {4, 300}, {300, 4}};
  SparseQR<SpMat, NaturalOrdering<signed char> > qr;
  for (const auto& size : sizes) {
    const Index rows = size[0], cols = size[1];
    SpMat A(rows, cols);
    for (Index i = 0; i < 4; ++i) A.insert(i, cols - 1 - i) = T(i + 1);
    A.makeCompressed();
    if (rows <= highest && cols <= highest) {
      qr.compute(A);
      VERIFY_IS_EQUAL(qr.info(), Success);
      VERIFY_IS_EQUAL(qr.rank(), 4);
      continue;
    }
#ifdef EIGEN_EXCEPTIONS
    VERIFY(throws_bad_alloc([&] { qr.compute(A); }));
    // The solver still holds the factorization of the first matrix.
    VERIFY_IS_EQUAL(qr.cols(), highest);
    VERIFY_IS_EQUAL(qr.rank(), 4);
#endif
  }
}

#ifdef EIGEN_EXCEPTIONS
// A call left through std::bad_alloc leaves info() == NumericalIssue, not an earlier Success, and solve() reads none of
// the factors it left behind (#3268). Each dynamic allocation, dense or sparse, fails in turn: in compute(),
// factorize() and analyzePattern(), on fresh and on factorized solvers. The rejected columns make factorize() change
// the elimination tree, which the next factorize() must rebuild.
template <typename Scalar>
void verify_sparseqr_failed_allocation(Index rows, Index cols) {
  using SpMat = SparseMatrix<Scalar>;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  using Solver = SparseQR<SpMat, COLAMDOrdering<int>>;
  // Every fourth column, and every column past the rows, repeats the one before. The others have a 4 in distinct rows
  // and one entry of modulus <= sqrt(2) elsewhere, so they are strictly diagonally dominant by columns there.
  Dense dense = Dense::Zero(rows, cols);
  Index rank = 0;
  for (Index j = 0; j < cols; ++j) {
    if (j % 4 == 3 || j >= rows) {
      dense.col(j) = dense.col(j - 1);
    } else {
      dense(j, j) = Scalar(4);
      dense(internal::random<Index>(0, rows - 1), j) += internal::random<Scalar>();
      ++rank;
    }
  }
  const SpMat a = dense.sparseView();
  const SpMat other = (Scalar(2) * Dense::Identity(25, 25)).sparseView();
  const Vector b = dense * Vector::Random(cols);
  const auto verify_factorization = [&](const Solver& qr) {
    VERIFY_IS_EQUAL(qr.info(), Success);
    VERIFY_IS_EQUAL(qr.rank(), rank);
    VERIFY_IS_APPROX(dense * qr.solve(b), b);
  };
  const auto verify_failure = [&](const Solver& qr) {
    VERIFY_IS_EQUAL(qr.info(), NumericalIssue);
    VERIFY_RAISES_ASSERT(qr.rank());
    VERIFY_RAISES_ASSERT(qr.solve(b));
    // What solve() evaluates where assertions are off: it reads none of the factors, and the solution is zero.
    Vector x = Vector::Constant(cols, Scalar(7));
    x = Solve<Solver, Vector>(qr, b);
    VERIFY_IS_EQUAL(x.size(), cols);
    VERIFY(x.isZero(0));
    VERIFY_IS_EQUAL(qr.info(), NumericalIssue);
  };

  for (Index k = 0;; ++k) {
    bool anyThrew = false;
    const auto attempt = [&](Solver& qr, const auto& call) {
      allocations_before_failure = k;
      const bool threw = throws_bad_alloc([&] { call(qr); });
      allocations_before_failure = -1;
      if (threw) {
        anyThrew = true;
        verify_failure(qr);
      }
      return threw;
    };
    const auto compute = [&](Solver& qr) { qr.compute(a); };
    const auto factorize = [&](Solver& qr) { qr.factorize(a); };
    const auto analyze = [&](Solver& qr) { qr.analyzePattern(a); };

    // reanalyzed holds a factorization of the same shape, so that only the precondition keeps factorize() out.
    Solver fresh, reused(other), analyzed, refactorized(a), reanalyzed(a);
    analyzed.analyzePattern(a);
    if (attempt(fresh, compute)) fresh.compute(a);
    if (attempt(reused, compute)) reused.compute(a);
    // factorize() keeps the analysis, after analyzePattern() and after a completed factorize() alike.
    if (attempt(analyzed, factorize)) analyzed.factorize(a);
    if (attempt(refactorized, factorize)) refactorized.factorize(a);
    if (attempt(reanalyzed, analyze)) {
      VERIFY_RAISES_ASSERT(reanalyzed.factorize(a));
      reanalyzed.analyzePattern(a);
    }
    reanalyzed.factorize(a);
    for (const Solver* qr : {&fresh, &reused, &analyzed, &refactorized, &reanalyzed}) verify_factorization(*qr);
    if (!anyThrew) {
      VERIFY(k > 0);
      break;
    }
  }
}
#endif

template <typename Scalar>
void test_sparseqr_failed_allocation() {
#ifdef EIGEN_EXCEPTIONS
  verify_sparseqr_failed_allocation<Scalar>(30, 20);
  verify_sparseqr_failed_allocation<Scalar>(12, 30);
#endif
}

template <typename Scalar>
void test_sparseqr_workspace_fill_in() {
  using Sparse = SparseMatrix<Scalar, ColMajor>;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  Dense dense(4, 3);
  dense << 100, 1, 50, 0, 0, 70, 0, 1, 80, 100, 0, 0;
  // Reflector 0 writes row 3 in rejected column 1. Column 2 has no input entry to overwrite it.
  const Sparse a = dense.sparseView();
  SparseQR<Sparse, NaturalOrdering<int>> qr;
  qr.setPivotThreshold(10);
  qr.analyzePattern(a);
  for (int repeat = 0; repeat < 2; ++repeat) {
    qr.factorize(a);
    VERIFY_IS_EQUAL(qr.info(), Success);
    VERIFY_IS_EQUAL(qr.rank(), 2);
    const Dense reconstructed = qr.matrixQ() * Dense(qr.matrixR());
    const Dense permuted = dense * qr.colsPermutation();
    VERIFY_IS_APPROX(reconstructed.leftCols(2), permuted.leftCols(2));
  }
}

// After a rejection, factorize() builds the column elimination tree a position at a time (#3399). Refactorizing A * P,
// whose rejected columns all follow the accepted ones, rejects nothing before rank() and uses the analysis tree. Both
// runs apply the same reflectors in the same order, so Q, the accepted columns of R, and the columns rejected after
// the last accepted one agree to rounding and hold the same entries: a missing link drops a reflector and changes R by
// O(1); an extra one stores an extra entry. Not bitwise: FMA contraction can depend on where the buffers lie.
template <typename SpMat, typename Dense>
void verify_sparseqr_rejected_columns(const Dense& dense, Index expectedRank) {
  using Scalar = typename SpMat::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Solver = SparseQR<SpMat, NaturalOrdering<typename SpMat::StorageIndex>>;
  const Index cols = dense.cols();
  const SpMat a = dense.sparseView();
  const RealScalar threshold = numext::sqrt(NumTraits<RealScalar>::epsilon()) * dense.colwise().norm().maxCoeff();

  Solver qr;
  qr.setPivotThreshold(threshold);
  qr.compute(a);
  VERIFY_IS_EQUAL(qr.info(), Success);
  VERIFY_IS_EQUAL(qr.rank(), expectedRank);
  const Index rank = qr.rank();
  Dense q;
  q = qr.matrixQ();
  const Dense r = qr.matrixR();
  const Dense permuted = dense * qr.colsPermutation();
  VERIFY_IS_APPROX(q * r, permuted);
  // The accepted columns keep their order, and so do the rejected ones after them.
  const auto& order = qr.colsPermutation().indices();
  for (Index k = 1; k < cols; ++k)
    if (k != rank) VERIFY(order(k - 1) < order(k));
  // Both runs reject the columns past the last accepted one at position rank.
  const Index late = rank == 0 ? cols : cols - 1 - Index(order(rank - 1));

  const SpMat permutedSparse = permuted.sparseView();
  Solver reference;
  reference.setPivotThreshold(threshold);
  reference.compute(permutedSparse);
  VERIFY_IS_EQUAL(reference.info(), Success);
  VERIFY_IS_EQUAL(reference.rank(), rank);
  Dense referenceQ;
  referenceQ = reference.matrixQ();
  const Dense referenceR = reference.matrixR();
  VERIFY_IS_APPROX(q, referenceQ);
  VERIFY_IS_APPROX(r.leftCols(rank), referenceR.leftCols(rank));
  if (late > 0) VERIFY_IS_APPROX(r.rightCols(late), referenceR.rightCols(late));
  VERIFY_IS_EQUAL(qr.matrixR().leftCols(rank).nonZeros(), reference.matrixR().leftCols(rank).nonZeros());
  VERIFY_IS_EQUAL(qr.matrixR().rightCols(late).nonZeros(), reference.matrixR().rightCols(late).nonZeros());

  // After a rejection, the next factorize() reruns coletree().
  const Index nonZeros = qr.matrixR().nonZeros();
  qr.factorize(a);
  VERIFY_IS_EQUAL(qr.info(), Success);
  VERIFY_IS_APPROX(Dense(qr.matrixR()), r);
  VERIFY_IS_EQUAL(qr.matrixR().nonZeros(), nonZeros);
}

template <typename SpMat>
void test_sparseqr_rejected_columns() {
  using Scalar = typename SpMat::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const Scalar eps = Scalar(NumTraits<RealScalar>::epsilon());

  // Column 1, the first rejected, is the first to hold row 3; column 3 holds it next. Were row 3 to keep its analysis
  // position 1, position 1 would become a child of column 3's position and add an explicit zero to R.
  Dense firstHolder = Dense::Zero(4, 4);
  firstHolder(0, 0) = Scalar(1);
  firstHolder(3, 1) = eps;
  firstHolder(1, 2) = Scalar(1);
  firstHolder(2, 3) = Scalar(1);
  firstHolder(3, 3) = Scalar(1);
  verify_sparseqr_rejected_columns<SpMat>(firstHolder, 3);

  const Index shapes[][2] = {{1, 120}, {12, 90}, {40, 40}, {60, 30}};
  for (const auto& shape : shapes) {
    const Index rows = shape[0], cols = shape[1];
    // Rejected, with residuals O(epsilon) below the threshold: column j with j % 3 == 2, a combination of two earlier
    // columns, and with j % 5 == 4, a single entry epsilon, often the first in its row. The others get up to three
    // entries of modulus <= sqrt(2), and the first `rows` of them an 8 in distinct rows. With rows reversed, those k
    // columns B are strictly diagonally dominant by columns: ||B^-1||_1 <= 1 / (8 - 3 sqrt(2)), so their pivots are
    // >= sigma_min(B) >= (8 - 3 sqrt(2)) / sqrt(k) > 0.8 for the k <= 21 here. Later such columns lie in their span.
    Dense dense = Dense::Zero(rows, cols);
    Index rank = 0;
    for (Index j = 0; j < cols; ++j) {
      if (j % 3 == 2) {
        dense.col(j) = internal::random<Scalar>() * dense.col(internal::random<Index>(0, j - 1)) +
                       internal::random<Scalar>() * dense.col(internal::random<Index>(0, j - 1));
      } else if (j % 5 == 4) {
        dense(internal::random<Index>(0, rows - 1), j) = eps;
      } else {
        for (int k = 0; k < 3; ++k) dense(internal::random<Index>(0, rows - 1), j) = internal::random<Scalar>();
        if (rank < rows) dense(rows - 1 - rank++, j) = Scalar(8);
      }
    }
    verify_sparseqr_rejected_columns<SpMat>(dense, rank);
  }
}

EIGEN_DECLARE_TEST(sparseqr) {
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST_1(test_sparseqr_scalar<double>());
    CALL_SUBTEST_2(test_sparseqr_scalar<std::complex<double> >());
    CALL_SUBTEST_1(test_sparseqr_rejected_columns<SparseMatrix<double>>());
    CALL_SUBTEST_2(test_sparseqr_rejected_columns<SparseMatrix<std::complex<double>>>());
    CALL_SUBTEST_9((test_sparseqr_rejected_columns<SparseMatrix<double, RowMajor>>()));
    CALL_SUBTEST_9((test_sparseqr_rejected_columns<SparseMatrix<double, ColMajor, short>>()));
  }
  CALL_SUBTEST_3(test_sparseqr_factorize_uncompressed_input<>());
  CALL_SUBTEST_3(test_sparseqr_empty<>());
  CALL_SUBTEST_3(test_sparseqr_zero_dimension<>());
  CALL_SUBTEST_3(test_sparseqr_zero_dimension<std::complex<double> >());
  CALL_SUBTEST_3(test_sparseqr_solve_bounded_destination<double>());
  CALL_SUBTEST_3(test_sparseqr_solve_bounded_destination<std::complex<double> >());
  CALL_SUBTEST_3(test_sparseqr_narrow_index<>());
  CALL_SUBTEST_3(test_sparseqr_failed_allocation<double>());
  CALL_SUBTEST_3(test_sparseqr_failed_allocation<std::complex<double>>());
  CALL_SUBTEST_3(test_sparseqr_workspace_fill_in<std::complex<double>>());
  CALL_SUBTEST_4(test_sparseqr_lookahead_rejects_replaceable_weak_pivot<>());
  CALL_SUBTEST_5(test_sparseqr_tiny_independent_column<>());
  CALL_SUBTEST_6(test_sparseqr_explicit_threshold_disables_lookahead<>());
  CALL_SUBTEST_7(test_sparseqr_lookahead_preserves_needed_weak_direction<>());
  // The relative residual is a small multiple of the scalar's epsilon; bfloat16's coarser mantissa (7 bits vs
  // half's 10) loses more per operation, so it needs the larger factor despite the smaller system.
  CALL_SUBTEST_8(
      test_sparseqr_16bit_default_threshold<Eigen::half>(400, static_cast<float>(NumTraits<Eigen::half>::epsilon())));
  CALL_SUBTEST_8(test_sparseqr_16bit_default_threshold<Eigen::bfloat16>(
      64, 4 * static_cast<float>(NumTraits<Eigen::bfloat16>::epsilon())));
}
