// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/Core"

// A fixed-offset view scales the strides of its argument by sizeof(argument scalar) / sizeof(view scalar), which must
// be an integer: 8 / 3 is not.
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
constexpr int kViewSize = 3;
#else
constexpr int kViewSize = 4;
#endif

struct Part {
  char bytes[kViewSize];
};

struct part_op {
  using IsFixedOffsetView = std::true_type;
  Part& operator()(std::complex<float>& c) const { return *reinterpret_cast<Part*>(&c); }
};

namespace Eigen {
template <>
struct NumTraits<Part> : NumTraits<char> {};
}  // namespace Eigen

int main() {
  Eigen::Matrix<std::complex<float>, Eigen::Dynamic, 1> a(8);
  a.setZero();
  return a.unaryViewExpr(part_op()).innerStride() == 2 ? 0 : 1;
}
