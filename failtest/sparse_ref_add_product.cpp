// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/SparseCore"

// A writable sparse Ref has no assignment that writes through it, so dst += lhs * rhs must not compile for one: the
// product kernel's final assignment would rebind the Ref to its result, which is then freed.
int main() {
  Eigen::SparseMatrix<double> a(2, 2), b(2, 2), c(2, 2);
  a.insert(0, 0) = 1;
  b.insert(0, 1) = 2;
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  Eigen::Ref<Eigen::SparseMatrix<double>> dst(c);
#else
  Eigen::SparseMatrix<double>& dst = c;
#endif
  dst += a * b;
  return c.coeff(0, 1) == 2 ? 0 : 1;
}
