// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GEOMETRY_ARCH_AVX512_GEOMETRY_H
#define EIGEN_GEOMETRY_ARCH_AVX512_GEOMETRY_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"

// Kernels on AVX512 packets. They specialize transform_store_columns of ../../Transform.h.

namespace Eigen {

namespace internal {

// Not with clang, where products of float transforms were measured not to pay.
#if EIGEN_COMP_GNUC_STRICT
template <>
struct transform_store_columns<float, Packet4f, Packet16f> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(float* dst, const Packet4f& c0, const Packet4f& c1, const Packet4f& c2,
                                      const Packet4f& c3) {
    Packet16f m = _mm512_castps128_ps512(c0);
    m = _mm512_insertf32x4(m, c1, 1);
    m = _mm512_insertf32x4(m, c2, 2);
    m = _mm512_insertf32x4(m, c3, 3);
    pstoret<float, Packet16f, Alignment>(dst, m);
  }
};
#endif

template <>
struct transform_store_columns<double, Packet4d, Packet8d> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(double* dst, const Packet4d& c0, const Packet4d& c1, const Packet4d& c2,
                                      const Packet4d& c3) {
    pstoret<double, Packet8d, Alignment>(dst, _mm512_insertf64x4(_mm512_castpd256_pd512(c0), c1, 1));
    pstoret<double, Packet8d, Alignment>(dst + 8, _mm512_insertf64x4(_mm512_castpd256_pd512(c2), c3, 1));
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_GEOMETRY_ARCH_AVX512_GEOMETRY_H
