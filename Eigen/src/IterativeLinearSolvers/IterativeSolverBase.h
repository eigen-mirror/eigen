// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011-2014 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ITERATIVE_SOLVER_BASE_H
#define EIGEN_ITERATIVE_SOLVER_BASE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename T>
auto is_ref_compatible_test(T& matrix) -> decltype(Ref<const T>(matrix), std::true_type());
std::false_type is_ref_compatible_test(...);

template <typename MatrixType>
using is_ref_compatible = decltype(is_ref_compatible_test(std::declval<remove_all_t<MatrixType>&>()));

// Returns a \a rows x \a cols matrix whose columns are an orthonormal basis of a random subspace,
// obtained by QR-orthonormalizing a random matrix. The IDR(s)-type solvers use this to build the
// shadow space; the basis only has to be (almost surely) non-degenerate, so any random seed is fine.
template <typename MatrixType>
MatrixType random_orthonormal_basis(Index rows, Index cols) {
  HouseholderQR<MatrixType> qr(MatrixType::Random(rows, cols));
  return qr.householderQ() * MatrixType::Identity(rows, cols);
}

// The more severe of two solver statuses: NumericalIssue, then NoConvergence, then Success. The enumerators are not
// ordered by severity.
inline ComputationInfo most_severe_info(ComputationInfo a, ComputationInfo b) {
  if (a == NumericalIssue || b == NumericalIssue) return NumericalIssue;
  if (a == NoConvergence || b == NoConvergence) return NoConvergence;
  return a == Success ? b : a;
}

template <typename RealScalar>
EIGEN_DEVICE_FUNC RealScalar iterative_solver_scaling_factor(RealScalar norm) {
  // Scale only when forming a quadratic recurrence term from norm, or from the eps norm that a solver can reduce it
  // to, may underflow or overflow. A square below the smallest normal number is subnormal, which loses precision, and
  // is flushed to 0 where subnormals are not supported (float NEON on ARMv7).
  const RealScalar sqrtMin = numext::sqrt((std::numeric_limits<RealScalar>::min)());
  const RealScalar sqrtMax = numext::sqrt((std::numeric_limits<RealScalar>::max)());
  return norm < sqrtMin / NumTraits<RealScalar>::epsilon() || norm > sqrtMax ? norm : RealScalar(1);
}

/** \internal s = 2^floor(log2 v) for a finite v > 0, so that s <= v < 2 s: a binary search over the exponent with the
 * exact squares 2^(+-2^k), in O(log log max(v, 1 / v)) products. A product that underflows to 0 or overflows fails its
 * comparison with v and is rejected. Only comparison and multiplication of RealScalar are used. */
template <typename RealScalar>
RealScalar iterative_solver_power_of_two_at_most(const RealScalar& v) {
  // 2^(+-2^k) for k < 32, which covers the exponents up to 2^32 - 1. For a scalar with a wider range the result is
  // 2^-2^32 or 2^(2^32 - 1) if v is beyond it: still an exact scale, but not within a factor 2 of v.
  RealScalar factors[32];
  int count = 0;
  if (v < RealScalar(1)) {
    for (RealScalar f = RealScalar(0.5); count < 32 && f > v; f = RealScalar(f * f)) factors[count++] = f;
    RealScalar s(1);  // 2^-e with s > v
    for (int k = count - 1; k >= 0; --k) {
      const RealScalar t = RealScalar(s * factors[k]);
      if (t > v) s = t;
    }
    return RealScalar(s * RealScalar(0.5));
  }
  for (RealScalar f = RealScalar(2); count < 32 && f <= v; f = RealScalar(f * f)) factors[count++] = f;
  RealScalar s(1);  // 2^e with s <= v
  for (int k = count - 1; k >= 0; --k) {
    const RealScalar t = RealScalar(s * factors[k]);
    if (t <= v) s = t;
  }
  return s;
}

/** \internal Calls \a solve(b, x) on the scaled problem \a solve(b / s, x / s), and scales x back, when
 * iterative_solver_scaling_factor() of |b| is not 1, with s the largest power of two at most |b|: for a small |b| the
 * products and squares of residual-sized quantities that a Krylov method forms (inner products, squared norms) are
 * subnormal, which loses precision, and are flushed to 0 by float NEON on ARMv7. A x = b is equivalent to
 * A (x / s) = b / s, and the tolerances of the solvers are relative. The problem is left unscaled when b is zero or
 * not finite, or when the scaled guess is not finite. \a solve must accept a dense vector for b and x, and returns the
 * result of the solver.
 *
 * Scaling by s is exact, so the residual that \a solve computed is that of the returned x, unless an entry of
 * s (x / s) underflows or overflows. Then \a relres is set to |b / s - A (x / s)| / |b / s| for the returned x and
 * \a op = A: unscaled, b - A x can overflow for a large |b| and is subnormal for a small one. */
template <typename Operator, typename Rhs, typename Dest, typename Solve>
auto iterative_solver_on_scaled_problem(const Operator& op, const Rhs& b, Dest& x, typename Dest::RealScalar& relres,
                                        Solve solve) -> decltype(solve(b, x)) {
  using RealScalar = typename Dest::RealScalar;
  using VectorType = Matrix<typename Dest::Scalar, Dynamic, 1>;
  const RealScalar normb = b.stableNorm();
  if (normb > RealScalar(0) && (numext::isfinite)(normb) && iterative_solver_scaling_factor(normb) != RealScalar(1)) {
    const RealScalar scale = iterative_solver_power_of_two_at_most(normb);
    VectorType scaledGuess = x / scale;
    if (scaledGuess.allFinite()) {
      const VectorType scaledRhs = b / scale;
      const auto ret = solve(scaledRhs, scaledGuess);
      x = scaledGuess * scale;
      const VectorType returned = x / scale;
      if (returned.cwiseNotEqual(scaledGuess).any()) {
        relres = (scaledRhs - op * returned).stableNorm() / scaledRhs.stableNorm();
      }
      return ret;
    }
  }
  return solve(b, x);
}

// The least residual norm that a stopping rule can ask for. Recurrences that form squares of residual norms underflow
// below it, so a tolerance of 0 ("iterate until the residual vanishes") must stop here, not at the first denormal.
template <typename RealScalar>
EIGEN_DEVICE_FUNC RealScalar iterative_solver_residual_floor() {
  return numext::sqrt((std::numeric_limits<RealScalar>::min)());
}

// The stopping threshold tol |b| for the residual, raised to min(floor, eps |b|). The raise exists only so that a
// tolerance of 0, or below what the recurrences can resolve, stops where the residual underflows instead of dividing by
// zero. It never exceeds eps |b|, which a solver cannot reach anyway, so it leaves every tolerance tol >= eps unchanged
// whatever the size of b, where an absolute floor would exceed tol |b| for small |b| (|b| < 1e-12 in float at the
// default tolerance).
template <typename RealScalar>
EIGEN_DEVICE_FUNC RealScalar iterative_solver_threshold(RealScalar tol, RealScalar norm, RealScalar floor) {
  return numext::maxi(RealScalar(tol * norm), numext::mini(floor, RealScalar(NumTraits<RealScalar>::epsilon() * norm)));
}

// A lower bound on |A|_2: max_k |A v_k| over the unit vectors v_0 = start / |start|, v_{k+1} = A v_k / |A v_k|, k < 3.
// Each |A v_k| is at most |A|_2. 0 if start is zero or not finite.
template <typename Operator, typename Vector>
typename Vector::RealScalar iterative_solver_operator_norm_lower_bound(const Operator& op, const Vector& start) {
  using RealScalar = typename Vector::RealScalar;
  using VectorType = Matrix<typename Vector::Scalar, Dynamic, 1>;
  RealScalar bound(0);
  const RealScalar startNorm = start.stableNorm();
  if (!(startNorm > RealScalar(0)) || !(numext::isfinite)(startNorm)) return bound;
  VectorType v = start / startNorm, w(start.size());
  for (int k = 0; k < 3; ++k) {
    w.noalias() = op * v;
    const RealScalar wNorm = w.stableNorm();
    if (!(wNorm > RealScalar(0)) || !(numext::isfinite)(wNorm)) break;
    bound = numext::maxi(bound, wNorm);
    v = w / wNorm;
  }
  return bound;
}

// relativeResidual = |b - A x| / |b| <= tol (|A| |x| / |b| + 1), i.e. the normwise backward error
// |b - A x| / (|A| |x| + |b|) <= tol (Rigal and Gaches, J. ACM 14(3), 1967), with |A| replaced by the larger of the
// lower bounds iterative_solver_operator_norm_lower_bound() from b and from r = b - A x, which makes the test stricter:
// b alone can lie close to a few singular vectors of A, such as a smooth right-hand side of a discretized PDE, while r
// near its rounding floor carries the rounding errors of b - A x and of x in all of them. A negative opNorm is replaced
// by the bound, which later calls reuse; r is read only for that. Never holds for tol <= 0, or when one of the norms
// is not finite.
template <typename Operator, typename Rhs, typename Residual, typename Dest, typename RealScalar>
bool iterative_solver_backward_error_met(RealScalar relativeResidual, RealScalar tol, const Operator& op, const Rhs& b,
                                         const Residual& r, RealScalar normB, const Dest& x, RealScalar& opNorm) {
  if (!(tol > RealScalar(0))) return false;
  if (opNorm < RealScalar(0)) {
    opNorm = numext::maxi(iterative_solver_operator_norm_lower_bound(op, b),
                          iterative_solver_operator_norm_lower_bound(op, r));
  }
  const RealScalar xNorm = x.stableNorm();
  if (!(numext::isfinite)(relativeResidual) || !(numext::isfinite)(opNorm) || !(numext::isfinite)(xNorm) ||
      !(numext::isfinite)(normB)) {
    return false;
  }
  // |r| / sigma <= tol (|A| (|x| / sigma) + |b| / sigma) with sigma = max(|x|, |b|): |A| |x| / |b| can overflow while
  // the bound is finite, |A| (|x| / sigma) <= |A| cannot. |r| / sigma is formed from |b| / sigma unless that is
  // subnormal, so that it underflows only when |r| / sigma does. For tol <= 1, a left-hand side that overflows exceeds
  // the right-hand side. A right-hand side that underflows to 0 is met by r = 0 only.
  const RealScalar sigma = numext::maxi(xNorm, normB);
  const RealScalar bScaled = normB / sigma;
  const RealScalar residualScaled = bScaled >= (std::numeric_limits<RealScalar>::min)()
                                        ? RealScalar(relativeResidual * bScaled)
                                        : RealScalar(relativeResidual * normB / sigma);
  const RealScalar bound = tol * (opNorm * (xNorm / sigma) + bScaled);
  return residualScaled <= bound && (bound > RealScalar(0) || relativeResidual == RealScalar(0));
}

template <typename MatrixType, bool MatrixFree = !internal::is_ref_compatible<MatrixType>::value>
class generic_matrix_wrapper;

// We have an explicit matrix at hand, compatible with Ref<>
template <typename MatrixType>
class generic_matrix_wrapper<MatrixType, false> {
 public:
  using ActualMatrixType = Ref<const MatrixType>;
  template <int UpLo>
  struct ConstSelfAdjointViewReturnType {
    using Type = typename ActualMatrixType::template ConstSelfAdjointViewReturnType<UpLo>::Type;
  };

  enum { MatrixFree = false };

  // Default-construct: passing (0,0) trips the size assertion for fixed-size MatrixType (#1704).
  generic_matrix_wrapper() : m_dummy(), m_matrix(m_dummy) {}

  template <typename InputType>
  generic_matrix_wrapper(const InputType& mat) : m_matrix(mat) {}

  const ActualMatrixType& matrix() const { return m_matrix; }

  bool hasMatrix() const { return true; }

  template <typename MatrixDerived>
  void grab(const EigenBase<MatrixDerived>& mat) {
    internal::destroy_at(&m_matrix);
    internal::construct_at(&m_matrix, mat.derived());
  }

  void grab(const Ref<const MatrixType>& mat) {
    if (&(mat.derived()) != &m_matrix) {
      internal::destroy_at(&m_matrix);
      internal::construct_at(&m_matrix, mat);
    }
  }

 protected:
  MatrixType m_dummy;  // used to default initialize the Ref<> object
  ActualMatrixType m_matrix;
};

// MatrixType is not compatible with Ref<> -> matrix-free wrapper
template <typename MatrixType>
class generic_matrix_wrapper<MatrixType, true> {
 public:
  using ActualMatrixType = MatrixType;
  template <int UpLo>
  struct ConstSelfAdjointViewReturnType {
    using Type = ActualMatrixType;
  };

  enum { MatrixFree = true };

  generic_matrix_wrapper() = default;

  generic_matrix_wrapper(const MatrixType& mat) : mp_matrix(&mat) {}

  const ActualMatrixType& matrix() const { return *mp_matrix; }

  // False until compute(): a matrix-free operator has nothing to dereference before it is attached.
  bool hasMatrix() const { return mp_matrix != nullptr; }

  void grab(const MatrixType& mat) { mp_matrix = &mat; }

 protected:
  const ActualMatrixType* mp_matrix = nullptr;
};

}  // namespace internal

/** \ingroup IterativeLinearSolvers_Module
 * \brief Base class for linear iterative solvers
 *
 * \sa class SimplicialCholesky, DiagonalPreconditioner, IdentityPreconditioner
 */
template <typename Derived>
class IterativeSolverBase : public SparseSolverBase<Derived> {
 protected:
  using Base = SparseSolverBase<Derived>;
  using Base::m_isInitialized;

 public:
  using MatrixType = typename internal::traits<Derived>::MatrixType;
  using Preconditioner = typename internal::traits<Derived>::Preconditioner;
  using Scalar = typename MatrixType::Scalar;
  using StorageIndex = typename MatrixType::StorageIndex;
  using RealScalar = typename MatrixType::RealScalar;

  enum { ColsAtCompileTime = MatrixType::ColsAtCompileTime, MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime };

 public:
  using Base::derived;

  /** Default constructor. */
  IterativeSolverBase() { init(); }

  /** Initialize the solver with matrix \a A for further \c Ax=b solving.
   *
   * This constructor is a shortcut for the default constructor followed
   * by a call to compute().
   *
   * \warning this class stores a reference to the matrix A as well as some
   * precomputed values that depend on it. Therefore, if \a A is changed
   * this class becomes invalid. Call compute() to update it with the new
   * matrix A, or modify a copy of A.
   */
  template <typename MatrixDerived>
  explicit IterativeSolverBase(const EigenBase<MatrixDerived>& A) : m_matrixWrapper(A.derived()) {
    init();
    compute(matrix());
  }

  IterativeSolverBase(IterativeSolverBase&&) = default;

  /** Initializes the iterative solver for the sparsity pattern of the matrix \a A for further solving \c Ax=b problems.
   *
   * Currently, this function mostly calls analyzePattern on the preconditioner. In the future
   * we might, for instance, implement column reordering for faster matrix vector products.
   */
  template <typename MatrixDerived>
  Derived& analyzePattern(const EigenBase<MatrixDerived>& A) {
    // The matrix and the preconditioner are about to change and the preconditioner may throw, so the previous analysis
    // and factorization end here. info() reports NumericalIssue until the preconditioner has returned.
    invalidate();
    m_setupFailed = true;
    m_isInitialized = true;
    grab(A.derived());
    m_preconditioner.analyzePattern(matrix());
    m_analysisIsOk = true;
    m_setupFailed = false;
    m_info = m_preconditioner.info();
    return derived();
  }

  /** Initializes the iterative solver with the numerical values of the matrix \a A for further solving \c Ax=b
   * problems.
   *
   * Currently, this function mostly calls factorize on the preconditioner.
   *
   * \warning this class stores a reference to the matrix A as well as some
   * precomputed values that depend on it. Therefore, if \a A is changed
   * this class becomes invalid. Call compute() to update it with the new
   * matrix A, or modify a copy of A.
   */
  template <typename MatrixDerived>
  Derived& factorize(const EigenBase<MatrixDerived>& A) {
    eigen_assert(m_analysisIsOk && "You must first call analyzePattern()");
    // As in analyzePattern(), but the analysis stays: only the factorization is rebuilt.
    m_factorizationIsOk = false;
    m_setupFailed = true;
    m_info = NumericalIssue;
    grab(A.derived());
    m_preconditioner.factorize(matrix());
    m_factorizationIsOk = true;
    m_setupFailed = false;
    m_info = m_preconditioner.info();
    return derived();
  }

  /** Initializes the iterative solver with the matrix \a A for further solving \c Ax=b problems.
   *
   * Currently, this function mostly initializes/computes the preconditioner. In the future
   * we might, for instance, implement column reordering for faster matrix vector products.
   *
   * \warning this class stores a reference to the matrix A as well as some
   * precomputed values that depend on it. Therefore, if \a A is changed
   * this class becomes invalid. Call compute() to update it with the new
   * matrix A, or modify a copy of A.
   */
  template <typename MatrixDerived>
  Derived& compute(const EigenBase<MatrixDerived>& A) {
    // As in analyzePattern().
    invalidate();
    m_setupFailed = true;
    m_isInitialized = true;
    grab(A.derived());
    m_preconditioner.compute(matrix());
    m_analysisIsOk = true;
    m_factorizationIsOk = true;
    m_setupFailed = false;
    m_info = m_preconditioner.info();
    return derived();
  }

  /** \internal */
  constexpr Index rows() const noexcept { return matrix().rows(); }

  /** \internal */
  constexpr Index cols() const noexcept { return matrix().cols(); }

  /** \returns the tolerance threshold used by the stopping criteria.
   * \sa setTolerance()
   */
  RealScalar tolerance() const { return m_tolerance; }

  /** Sets the tolerance threshold used by the stopping criteria.
   *
   * This value is used as an upper bound to the relative residual error: |Ax-b|/|b|, or to the measure the solver
   * documents instead; LeastSquaresConjugateGradient bounds the normal-equation residual |A'(Ax-b)|/|A'b|, and
   * LSMR bounds |A'(Ax-b)|/(|A| |Ax-b|).
   * The default value is the machine precision given by NumTraits<Scalar>::epsilon(), unless the solver documents
   * another; with this default, BiCGSTAB, IDRS and MINRES also report Success when the normwise backward error
   * \f$ \| b - A x \| / (\|A\| \|x\| + \|b\|) \f$ is at most \f$ 8 \sqrt{n}\, \epsilon \f$ for an n x n matrix, see
   * MINRES::tolerance().
   * A tolerance of 0 asks for iterating until the residual vanishes or maxIterations() is reached. The solvers stop
   * earlier when it underflows or the Krylov space is exhausted, and return a finite solution.
   */
  Derived& setTolerance(const RealScalar& tolerance) {
    m_tolerance = tolerance;
    return derived();
  }

  /** \returns a read-write reference to the preconditioner for custom configuration. */
  Preconditioner& preconditioner() { return m_preconditioner; }

  /** \returns a read-only reference to the preconditioner. */
  const Preconditioner& preconditioner() const { return m_preconditioner; }

  /** \returns the max number of iterations.
   * It is either the value set by setMaxIterations or, by default,
   * twice the number of columns of the matrix, which is 0 for a matrix-free operator not yet attached by compute().
   */
  Index maxIterations() const { return (m_maxIterations < 0) ? 2 * attachedCols() : m_maxIterations; }

  /** Sets the max number of iterations.
   * Default is twice the number of columns of the matrix.
   */
  Derived& setMaxIterations(Index maxIters) {
    m_maxIterations = maxIters;
    return derived();
  }

  /** \returns the number of iterations performed during the last solve */
  Index iterations() const {
    eigen_assert(m_isInitialized && "IterativeSolverBase is not initialized.");
    return m_iterations;
  }

  /** \returns the tolerance error reached during the last solve.
   * It is a close approximation of the true relative residual error |Ax-b|/|b|, unless the solver documents a
   * different measure: LeastSquaresConjugateGradient reports the normal-equation residual |A'(Ax-b)|/|A'b|, and
   * LSMR reports the normal-equation residual estimate |A'(Ax-b)|/(|A| |Ax-b|).
   */
  RealScalar error() const {
    eigen_assert(m_isInitialized && "IterativeSolverBase is not initialized.");
    return m_error;
  }

  /** \returns the solution x of \f$ A x = b \f$ using the current decomposition of A
   * and \a x0 as an initial solution.
   *
   * \sa solve(), compute()
   */
  template <typename Rhs, typename Guess>
  inline const SolveWithGuess<Derived, Rhs, Guess> solveWithGuess(const MatrixBase<Rhs>& b, const Guess& x0) const {
    eigen_assert(m_isInitialized && "Solver is not initialized.");
    eigen_assert(!m_setupFailed && "The last analyzePattern(), factorize() or compute() did not complete.");
    EIGEN_INTERNAL_ASSERT_SOLVER_RHS_MSG(derived(), b, false,
                                         "solve(): invalid number of rows of the right hand side matrix b");
    return SolveWithGuess<Derived, Rhs, Guess>(derived(), b.derived(), x0);
  }

  /** Solves \f$ A x = b \f$ in place: \a x holds the initial guess on entry and the solution on
   * exit, and info(), iterations() and error() report on the run.
   *
   * solve() and solveWithGuess() return expressions and therefore require Eigen dense or sparse
   * operands. This entry point accepts any single-column right-hand side and solution types that
   * provide the vector operations the algorithm uses, for instance the device-resident vectors of
   * the GPU module (\c contrib/Eigen/GPU) together with a matrix-free matrix type.
   *
   * \sa solve(), solveWithGuess()
   */
  template <typename Rhs, typename Dest>
  void solveWithGuessInPlace(const Rhs& b, Dest& x) const {
    eigen_assert(m_isInitialized && "Solver is not initialized.");
    eigen_assert(!m_setupFailed && "The last analyzePattern(), factorize() or compute() did not complete.");
    EIGEN_INTERNAL_ASSERT_SOLVER_RHS_MSG(derived(), b, false,
                                         "solveWithGuessInPlace(): invalid number of rows of the right hand side b");
    derived()._solve_vector_with_guess_impl(b, x);
  }

  /** \returns Success if the iterations converged, NumericalIssue if the solver broke down, and NoConvergence
   * otherwise. With several right-hand sides, it is the most severe status over the columns: NumericalIssue if any
   * column broke down, else NoConvergence if any did not converge, else Success. iterations() and error() then
   * describe the last column.
   *
   * After analyzePattern(), factorize() or compute() was left through an exception, such as one from the
   * preconditioner, info() reports \c NumericalIssue until a call completes. */
  ComputationInfo info() const {
    eigen_assert(m_isInitialized && "IterativeSolverBase is not initialized.");
    return m_info;
  }

  /** \internal */
  template <typename Rhs, typename DestDerived>
  void _solve_with_guess_impl(const Rhs& b, SparseMatrixBase<DestDerived>& aDest) const {
    EIGEN_INTERNAL_ASSERT_SOLVER_RHS(derived(), b, false);

    Index rhsCols = b.cols();
    Index size = b.rows();
    DestDerived& dest(aDest.derived());
    using DestScalar = typename DestDerived::Scalar;
    Eigen::Matrix<DestScalar, Dynamic, 1> tb(size);
    Eigen::Matrix<DestScalar, Dynamic, 1> tx(cols());
    // We do not directly fill dest because sparse expressions have to be free of aliasing issue.
    // For non square least-square problems, b and dest might not have the same size whereas they might alias
    // each-other.
    typename DestDerived::PlainObject tmp(cols(), rhsCols);
    ComputationInfo global_info = Success;
    for (Index k = 0; k < rhsCols; ++k) {
      tb = b.col(k);
      tx = dest.col(k);
      derived()._solve_vector_with_guess_impl(tb, tx);
      tmp.col(k) = tx.sparseView(0);

      // The call to _solve_vector_with_guess_impl updates m_info, so keep the most severe status over the columns.
      global_info = internal::most_severe_info(global_info, m_info);
    }
    m_info = global_info;
    dest.swap(tmp);
  }

  template <typename Rhs, typename DestDerived>
  std::enable_if_t<Rhs::ColsAtCompileTime != 1 && DestDerived::ColsAtCompileTime != 1> _solve_with_guess_impl(
      const Rhs& b, MatrixBase<DestDerived>& aDest) const {
    EIGEN_INTERNAL_ASSERT_SOLVER_RHS(derived(), b, false);

    Index rhsCols = b.cols();
    DestDerived& dest(aDest.derived());
    ComputationInfo global_info = Success;
    for (Index k = 0; k < rhsCols; ++k) {
      typename DestDerived::ColXpr xk(dest, k);
      typename Rhs::ConstColXpr bk(b, k);
      derived()._solve_vector_with_guess_impl(bk, xk);

      // The call to _solve_vector_with_guess_impl updates m_info, so keep the most severe status over the columns.
      global_info = internal::most_severe_info(global_info, m_info);
    }
    m_info = global_info;
  }

  template <typename Rhs, typename DestDerived>
  std::enable_if_t<Rhs::ColsAtCompileTime == 1 || DestDerived::ColsAtCompileTime == 1> _solve_with_guess_impl(
      const Rhs& b, MatrixBase<DestDerived>& dest) const {
    derived()._solve_vector_with_guess_impl(b, dest.derived());
  }

  /** \internal default initial guess = 0 */
  template <typename Rhs, typename Dest>
  void _solve_impl(const Rhs& b, Dest& x) const {
    eigen_assert(!m_setupFailed && "The last analyzePattern(), factorize() or compute() did not complete.");
    x.setZero();
    derived()._solve_with_guess_impl(b, x);
  }

 protected:
  void init() {
    m_isInitialized = false;
    invalidate();
    m_setupFailed = false;
    m_maxIterations = -1;
    m_tolerance = NumTraits<Scalar>::epsilon();
    m_iterations = 0;
    m_error = RealScalar(0);
  }

  /** \internal Ends the analysis and the factorization: info() reports NumericalIssue until a call that sets the
   * status completes, also if the call is left through an exception. */
  void invalidate() {
    m_analysisIsOk = false;
    m_factorizationIsOk = false;
    m_info = NumericalIssue;
  }

  using MatrixWrapper = internal::generic_matrix_wrapper<MatrixType>;
  using ActualMatrixType = typename MatrixWrapper::ActualMatrixType;

  const ActualMatrixType& matrix() const { return m_matrixWrapper.matrix(); }

  /** \internal The number of columns of the matrix, or 0 while a matrix-free operator is not attached yet. */
  Index attachedCols() const { return m_matrixWrapper.hasMatrix() ? matrix().cols() : Index(0); }

  /** \internal 8 sqrt(max(n, 1)) eps with n = attachedCols(): the normwise backward error up to which BiCGSTAB, IDRS
   * and MINRES report Success at their default tolerance, see infoAtDefaultOrSetTolerance(). */
  RealScalar sizeScaledTolerance() const {
    return RealScalar(8) * numext::sqrt(RealScalar(numext::maxi(attachedCols(), Index(1)))) *
           NumTraits<RealScalar>::epsilon();
  }

  /** \internal The tolerance of a solver whose default is selected by a negative stored tolerance: the stored one, or
   * eps by default. The solver sets m_tolerance = -1 in its constructors. */
  RealScalar toleranceOrEps() const {
    return m_tolerance >= RealScalar(0) ? m_tolerance : NumTraits<RealScalar>::epsilon();
  }

  /** \internal The normwise backward error that ends the iteration at a failed confirmation of convergence with
   * b - A x: sizeScaledTolerance() at the default tolerance, where infoAtDefaultOrSetTolerance() accepts it, and 0
   * (never) for a tolerance set by setTolerance(). */
  RealScalar backwardErrorStopTolerance() const {
    return m_tolerance >= RealScalar(0) ? RealScalar(0) : sizeScaledTolerance();
  }

  /** \internal The status of a solve of A x = b that ended with the computed relative residual \a error =
   * |b - A x| / |b|, for the tolerance toleranceOrEps(); \a op applies A. A tolerance set by setTolerance()
   * is never relaxed. The rounding error of b - A x is of order eps (|A| |x| + |b|), which exceeds the default
   * tolerance eps |b| by the factor 1 + |A| |x| / |b|, up to cond(A) for a generic b. So at the default tolerance
   * only, Success also covers a normwise backward error of at most sizeScaledTolerance(), see
   * internal::iterative_solver_backward_error_met(). \a opNorm is the solver's lower bound on |A| for that test, or
   * negative to compute one here, in seven products with A. */
  template <typename Operator, typename Rhs, typename Dest>
  ComputationInfo infoAtDefaultOrSetTolerance(RealScalar error, const Operator& op, const Rhs& b, const Dest& x,
                                              RealScalar opNorm = RealScalar(-1)) const {
    if (error <= toleranceOrEps()) return Success;
    if (m_tolerance >= RealScalar(0) || !(numext::isfinite)(error)) return NoConvergence;
    const RealScalar bound = sizeScaledTolerance();
    if (error <= bound) return Success;
    Matrix<typename Rhs::Scalar, Dynamic, 1> r;
    if (opNorm < RealScalar(0)) r = b - op * x;
    return internal::iterative_solver_backward_error_met(error, bound, op, b, r, RealScalar(b.stableNorm()), x, opNorm)
               ? Success
               : NoConvergence;
  }

  template <typename InputType>
  void grab(const InputType& A) {
    m_matrixWrapper.grab(A);
  }

  MatrixWrapper m_matrixWrapper;
  Preconditioner m_preconditioner;

  Index m_maxIterations;
  RealScalar m_tolerance;

  mutable RealScalar m_error;
  mutable Index m_iterations;
  mutable ComputationInfo m_info;
  mutable bool m_analysisIsOk, m_factorizationIsOk;
  // True from the start of analyzePattern(), factorize() or compute() until it returns: after an exception from the
  // preconditioner the solver has no usable setup. analyzePattern() alone is a complete setup for a preconditioner
  // that needs no factorization, such as IdentityPreconditioner, so m_factorizationIsOk cannot be the test. A derived
  // solver whose own compute() sets up the preconditioner without these functions leaves it false and still solves.
  bool m_setupFailed;
};

}  // end namespace Eigen

#endif  // EIGEN_ITERATIVE_SOLVER_BASE_H
