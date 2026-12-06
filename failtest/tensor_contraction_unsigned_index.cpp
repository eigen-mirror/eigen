// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <contrib/Eigen/Tensor>

int main() {
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  using Index = unsigned int;
#else
  using Index = int;
#endif
  Eigen::Tensor<float, 2, Eigen::ColMajor, Index> matrix(3, 5), rhs(5, 1);
  matrix.setConstant(2);
  rhs.setConstant(1);
  Eigen::array<Eigen::IndexPair<int>, 1> axes{{{1, 0}}};
  Eigen::Tensor<float, 2, Eigen::ColMajor, Index> result = matrix.contract(rhs, axes);
  return result(0, 0) != 10;
}
