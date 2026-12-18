// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_OVERALIGNED_SCALAR_H
#define EIGEN_TEST_OVERALIGNED_SCALAR_H

#include <cstdint>

// A scalar that needs more alignment than malloc or Eigen's default storage alignment provides. With
// Constructed = true it also has a constructor, a copy constructor and a destructor that count the objects they see
// at an address that violates alignof, for a storage type that constructs its elements.
template <int Alignment, bool Constructed>
struct OverAlignedScalar;

inline int& overaligned_scalar_misplaced_objects() {
  static int count = 0;
  return count;
}

template <int Alignment>
struct alignas(Alignment) OverAlignedScalar<Alignment, false> {
  float value;
  OverAlignedScalar() = default;
  explicit OverAlignedScalar(int v) : value(float(v)) {}
};

template <int Alignment>
struct alignas(Alignment) OverAlignedScalar<Alignment, true> {
  float value;
  OverAlignedScalar() : value(0) { check(); }
  explicit OverAlignedScalar(int v) : value(float(v)) { check(); }
  OverAlignedScalar(const OverAlignedScalar& other) : value(other.value) { check(); }
  OverAlignedScalar& operator=(const OverAlignedScalar& other) {
    check();
    value = other.value;
    return *this;
  }
  ~OverAlignedScalar() { check(); }

 private:
  void check() const {
    if (std::uintptr_t(this) % Alignment != 0) ++overaligned_scalar_misplaced_objects();
  }
};

namespace Eigen {
template <int Alignment, bool Constructed>
struct NumTraits<OverAlignedScalar<Alignment, Constructed>> : NumTraits<float> {
  static constexpr int RequireInitialization = Constructed ? 1 : 0;
  using Real = OverAlignedScalar<Alignment, Constructed>;
  using Nested = Real;
  using Literal = Real;
  using NonInteger = Real;
};
}  // namespace Eigen

#endif  // EIGEN_TEST_OVERALIGNED_SCALAR_H
