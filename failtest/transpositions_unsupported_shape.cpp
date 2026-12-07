// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_NO_STATIC_ASSERT
#include "../Eigen/Core"

// An operand of a shape that no transposition product is implemented for.
struct UnsupportedShape {};
struct UnsupportedOperand;

namespace Eigen {
namespace internal {
template <>
struct traits<UnsupportedOperand> : traits<Matrix2d> {};
template <>
struct evaluator_traits<UnsupportedOperand> {
  using Shape = UnsupportedShape;
};
}  // namespace internal
}  // namespace Eigen

struct UnsupportedOperand : Eigen::EigenBase<UnsupportedOperand> {
  Eigen::Index rows() const { return 2; }
  Eigen::Index cols() const { return 2; }
};

int main() {
  Eigen::Transpositions<2> transpositions;
  transpositions.setIdentity();
  Eigen::Matrix2d matrix = Eigen::Matrix2d::Identity();
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  UnsupportedOperand operand;
#else
  auto operand = matrix.triangularView<Eigen::Lower>();
#endif
  Eigen::Matrix2d result = Eigen::Matrix2d::Constant(42);
  result.noalias() = Eigen::Product<decltype(transpositions), decltype(operand)>(transpositions, operand);
  return result.isIdentity() ? 0 : 1;
}
