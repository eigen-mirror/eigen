// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <Eigen/Core>
#include <utility>

template <typename PlainObject>
EIGEN_DONT_INLINE typename PlainObject::Scalar storage_sum(const PlainObject& value) {
  return value.sum();
}

// Keep the size unknown and the unused tail unwritten. GCC can warn both in memcpy and in the final reduction.
template <typename PlainObject>
typename PlainObject::Scalar copy_and_swap(int rows, int cols) {
  PlainObject a(rows, cols);
  a.setConstant(1);
  PlainObject b(a);
  PlainObject d;
  d = b;
  PlainObject e(std::move(d));
  e.swap(a);
  return storage_sum(a) + storage_sum(e) + b.sum();
}

template double copy_and_swap<Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 16, 1>>(int, int);
template double copy_and_swap<Eigen::Matrix<double, 1, Eigen::Dynamic, Eigen::RowMajor, 1, 4>>(int, int);
template int copy_and_swap<Eigen::Array<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, 4, 4>>(int, int);
