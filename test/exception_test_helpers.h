// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_EXCEPTION_TEST_HELPERS_H
#define EIGEN_TEST_EXCEPTION_TEST_HELPERS_H

#include <new>

#ifdef EIGEN_EXCEPTIONS
namespace Eigen {

// Whether f() throws std::bad_alloc. Any other exception propagates.
template <typename F>
bool throws_bad_alloc(F&& f) {
  try {
    f();
  } catch (const std::bad_alloc&) {
    return true;
  }
  return false;
}

}  // namespace Eigen
#endif

#endif  // EIGEN_TEST_EXCEPTION_TEST_HELPERS_H
