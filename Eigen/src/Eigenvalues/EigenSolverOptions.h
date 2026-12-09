// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_EIGENSOLVEROPTIONS_H
#define EIGEN_EIGENSOLVEROPTIONS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

template <typename Option>
using enable_if_eigensolver_option_t = std::enable_if_t<std::is_same<Option, DecompositionOptions>::value, int>;

inline bool requests_eigenvectors(DecompositionOptions option) {
  eigen_assert(option == EigenvaluesOnly || option == ComputeEigenvectors);
  // Preserve the bool overload's conversion for unsupported options when assertions are disabled.
  return option != EigenvaluesOnly && static_cast<bool>(option);
}

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_EIGENSOLVEROPTIONS_H
