// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <Eigen/Core>
#include <vector>

int main() {
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  using Scalar = Eigen::VectorXd;
#else
  using Scalar = double;
#endif
  Eigen::Matrix<Scalar, 1, 1> matrix;
  matrix(0, 0) = Scalar();
  std::vector<uint8_t> buffer(Eigen::serialize_size(matrix));
  auto* end = buffer.data() + buffer.size();
  return Eigen::serialize(buffer.data(), end, matrix) == end ? 0 : 1;
}
