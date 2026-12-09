// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#ifndef EIGEN_NO_DEBUG
#error This test requires EIGEN_NO_DEBUG.
#endif

template <typename Operation>
void verify_size_overflow(Operation operation) {
  try {
    operation();
  } catch (const std::bad_alloc&) {
    return;
  }
  VERIFY(false && "dimension product overflow was not rejected");
}

EIGEN_DECLARE_TEST(dense_resize_overflow_no_debug) {
  using MatrixType = Matrix<double, 4, Dynamic, ColMajor>;
  MatrixType m = MatrixType::Ones(4, 1);
  const Index cols = NumTraits<Index>::highest() / 2 + 3;
  const auto source = MatrixType::NullaryExpr(4, cols, []() {
    VERIFY(false && "overflowing source was evaluated");
    return 0.0;
  });
  verify_size_overflow([&] { m.conservativeResizeLike(source); });
  verify_size_overflow([&] { m.conservativeResize(4, cols); });
  verify_size_overflow([&] { m.resizeLike(source); });
  verify_size_overflow([&] { m.resize(4, cols); });
  verify_size_overflow([&] { m = source; });
  verify_size_overflow([&] { MatrixXd copy(source); });
  verify_size_overflow([&] { MatrixXd sized(4, cols); });
  VERIFY_IS_EQUAL(m, MatrixType::Ones(4, 1));

  MatrixXd empty;
  empty.resize(0, NumTraits<Index>::highest());
  VERIFY_IS_EQUAL(empty.cols(), NumTraits<Index>::highest());
  empty.resize(NumTraits<Index>::highest(), 0);
  VERIFY_IS_EQUAL(empty.rows(), NumTraits<Index>::highest());
}
