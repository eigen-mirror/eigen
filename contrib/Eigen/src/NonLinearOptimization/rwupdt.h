// IWYU pragma: private
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_NONLINEAROPTIMIZATION_RWUPDT_H
#define EIGEN_NONLINEAROPTIMIZATION_RWUPDT_H

#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename Scalar>
void rwupdt(Matrix<Scalar, Dynamic, Dynamic> &r, const Matrix<Scalar, Dynamic, 1> &w, Matrix<Scalar, Dynamic, 1> &b,
            Scalar alpha) {
  using Index = DenseIndex;

  const Index n = r.cols();
  eigen_assert(r.rows() >= n);
  std::vector<JacobiRotation<Scalar> > givens(static_cast<std::size_t>(n));

  /* Local variables */
  Scalar temp, rowj;

  /* Function Body */
  for (Index j = 0; j < n; ++j) {
    rowj = w[j];

    /* apply the previous transformations to */
    /* r(i,j), i=0,1,...,j-1, and to w(j). */
    for (Index i = 0; i < j; ++i) {
      const auto &previous = givens[static_cast<std::size_t>(i)];
      temp = previous.c() * r(i, j) + previous.s() * rowj;
      rowj = -previous.s() * r(i, j) + previous.c() * rowj;
      r(i, j) = temp;
    }

    /* determine a givens rotation which eliminates w(j). */
    auto &current = givens[static_cast<std::size_t>(j)];
    current.makeGivens(-r(j, j), rowj);

    if (rowj == 0.) continue;  // current is identity

    /* apply the current transformation to r(j,j), b(j), and alpha. */
    r(j, j) = current.c() * r(j, j) + current.s() * rowj;
    temp = current.c() * b[j] + current.s() * alpha;
    alpha = -current.s() * b[j] + current.c() * alpha;
    b[j] = temp;
  }
}

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_NONLINEAROPTIMIZATION_RWUPDT_H
