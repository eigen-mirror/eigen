// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/SparseCore"

// A boolean difference is rejected, as for dst - product: dst -= lhs * rhs must not compile for bool.
int main() {
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  using Scalar = bool;
#else
  using Scalar = int;
#endif
  Eigen::SparseMatrix<Scalar> a(2, 2), b(2, 2), c(2, 2);
  a.insert(0, 0) = 1;
  b.insert(0, 1) = 1;
  c -= a * b;
  return c.coeff(0, 1) == Scalar(-1) ? 0 : 1;
}
