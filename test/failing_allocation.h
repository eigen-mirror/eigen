// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Makes a chosen allocation of a sparse solver fail. Include this before every other header, in a test that consists of
// one translation unit: it sets the storage plugins of Eigen and replaces the global operator new, which the standard
// containers use.

#ifndef EIGEN_TEST_FAILING_ALLOCATION_H
#define EIGEN_TEST_FAILING_ALLOCATION_H

static void on_allocation();
#define EIGEN_DENSE_STORAGE_CTOR_PLUGIN \
  { on_dense_allocation(size, Size); }
#define EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN on_allocation();

// Only a constructor that allocates may throw: the move constructors run the plugin too, with size 0.
static inline void on_dense_allocation(long long size, int sizeAtCompileTime) {
  if (sizeAtCompileTime == -1 && size > 0) on_allocation();
}

#include "sparse_solver.h"

#include <cstdlib>
#include <new>

// When nonnegative, the number of allocations that succeed before one fails.
static Index allocations_before_failure = -1;

static void on_allocation() {
  if (allocations_before_failure < 0) return;
  if (allocations_before_failure-- == 0) internal::throw_std_bad_alloc();
}

#ifdef EIGEN_EXCEPTIONS

EIGEN_DONT_INLINE void* operator new(std::size_t size) {
  on_allocation();
  void* ptr = std::malloc(size > 0 ? size : 1);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}
EIGEN_DONT_INLINE void operator delete(void* ptr) noexcept { std::free(ptr); }
EIGEN_DONT_INLINE void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

// Runs f() with its allocation number k failing, and returns whether that made it throw.
template <typename F>
bool throws_at_allocation(Index k, F&& f) {
  allocations_before_failure = k;
  const bool threw = throws_bad_alloc(f);
  allocations_before_failure = -1;
  return threw;
}

// A call left through std::bad_alloc leaves info() == failed, not an earlier Success, and solve() asserts. Each
// allocation fails in turn: in compute(), factorize() and analyzePattern(), on fresh and on factorized solvers. The
// solver then recovers. other has a different size than a.
template <typename Solver, typename SpMat>
void verify_status_after_failed_allocation(const SpMat& a, const SpMat& other, ComputationInfo failed) {
  using Vector = Matrix<typename SpMat::Scalar, Dynamic, 1>;
  const Vector b = Vector::Ones(a.rows());
  const Vector x = Solver(a).solve(b);

  bool anyThrew = true;
  for (Index k = 0; anyThrew; ++k) {
    anyThrew = false;
    const auto attempt = [&](Solver& solver, const auto& call) {
      const bool threw = throws_at_allocation(k, [&] { call(solver); });
      if (threw) {
        anyThrew = true;
        VERIFY_IS_EQUAL(solver.info(), failed);
        VERIFY_RAISES_ASSERT(solver.solve(b).eval());
      }
      return threw;
    };
    const auto compute = [&](Solver& solver) { solver.compute(a); };
    const auto factorize = [&](Solver& solver) { solver.factorize(a); };
    const auto analyze = [&](Solver& solver) { solver.analyzePattern(a); };

    // reanalyzed holds a factorization of the same shape, so that only the precondition keeps factorize() out.
    Solver fresh, reused(other), analyzed, refactorized(a), reanalyzed(a);
    analyzed.analyzePattern(a);
    if (attempt(reused, compute)) reused.compute(a);
    if (attempt(fresh, compute)) fresh.compute(a);
    // factorize() keeps the analysis, after analyzePattern() and after a completed factorize() alike.
    if (attempt(analyzed, factorize)) analyzed.factorize(a);
    if (attempt(refactorized, factorize)) refactorized.factorize(a);
    if (attempt(reanalyzed, analyze)) {
      VERIFY_RAISES_ASSERT(reanalyzed.factorize(a));
      reanalyzed.analyzePattern(a);
    }
    reanalyzed.factorize(a);
    for (const Solver* solver : {&fresh, &reused, &analyzed, &refactorized, &reanalyzed}) {
      VERIFY_IS_EQUAL(solver->info(), Success);
      VERIFY_IS_APPROX(Vector(solver->solve(b)), x);
    }
    VERIFY(k > 0 || anyThrew);
  }
}

// The n x n matrix with 5 on the diagonal and -1 at distance 1 and 5 from it: symmetric and strictly diagonally
// dominant, so positive definite.
template <typename SpMat>
SpMat banded_spd_matrix(Index n) {
  using Scalar = typename SpMat::Scalar;
  std::vector<Triplet<Scalar>> triplets;
  for (Index j = 0; j < n; ++j) {
    triplets.emplace_back(j, j, Scalar(5));
    for (Index distance : {1, 5}) {
      if (j < distance) continue;
      triplets.emplace_back(j, j - distance, Scalar(-1));
      triplets.emplace_back(j - distance, j, Scalar(-1));
    }
  }
  SpMat a(n, n);
  a.setFromTriplets(triplets.begin(), triplets.end());
  return a;
}

#endif  // EIGEN_EXCEPTIONS

#endif  // EIGEN_TEST_FAILING_ALLOCATION_H
