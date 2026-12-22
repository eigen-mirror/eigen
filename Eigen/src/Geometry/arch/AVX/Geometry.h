// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GEOMETRY_ARCH_AVX_GEOMETRY_H
#define EIGEN_GEOMETRY_ARCH_AVX_GEOMETRY_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"

// Kernels on AVX packets. They specialize the templates that ../Default/Geometry.h selects by packet, and
// transform_store_columns of ../../Transform.h.

namespace Eigen {

namespace internal {

#if EIGEN_COMP_GNUC_STRICT
template <class Derived, class OtherDerived>
struct quat_product_double<Derived, OtherDerived, Packet4d> {
  static constexpr int ResAlignment = traits<Quaternion<double>>::Alignment;

  static inline Quaternion<double> run(const QuaternionBase<Derived>& _a, const QuaternionBase<OtherDerived>& _b) {
    Quaternion<double> res;
    // The sums of the Packet2d kernel on one Packet4d, with their signs and swaps moved to the coefficients of b (in
    // brackets; the factors outside are coefficients of a):
    //   res = w*[x y z w] + y*[z w -x -y] + z*[-y x w -z] + x*[w -z y -x]
    // One Packet4d store, because GCC leaves the result in memory, where two Packet2d stores do not forward to a
    // Packet4d load. The loads are those of the Packet2d kernel, so they forward from the same stores as before.
    const double neg_zero = numext::bit_cast<double>(0x8000000000000000ull);
    const double* a = _a.coeffs().data();
    const double* b = _b.coeffs().data();
    const Packet4d b_xyxy = _mm256_broadcast_pd(reinterpret_cast<const __m128d*>(static_cast<const void*>(b)));
    const Packet4d b_zwzw = _mm256_broadcast_pd(reinterpret_cast<const __m128d*>(static_cast<const void*>(b + 2)));
    const Packet4d b_xyzw = _mm256_blend_pd(b_xyxy, b_zwzw, 0xC);
    const Packet4d b_zwxy = _mm256_blend_pd(b_zwzw, b_xyxy, 0xC);
    const Packet4d b_yxwz = _mm256_permute_pd(b_xyzw, 5);
    const Packet4d b_wzyx = _mm256_permute_pd(b_zwxy, 5);
    const Packet4d t1 = pmadd(pset1<Packet4d>(a[3]), b_xyzw,
                              pmul(pset1<Packet4d>(a[1]), pxor(b_zwxy, _mm256_setr_pd(0.0, 0.0, neg_zero, neg_zero))));
    const Packet4d t2 = pmadd(pset1<Packet4d>(a[2]), pxor(b_yxwz, _mm256_setr_pd(neg_zero, 0.0, 0.0, neg_zero)),
                              pmul(pset1<Packet4d>(a[0]), pxor(b_wzyx, _mm256_setr_pd(0.0, neg_zero, 0.0, neg_zero))));
    pstoret<double, Packet4d, ResAlignment>(&res.x(), padd(t1, t2));
    return res;
  }
};
#endif

template <class Derived>
struct quat_conj_double<Derived, Packet4d> {
  static constexpr int ResAlignment = traits<Quaternion<double>>::Alignment;
  static inline Quaternion<double> run(const QuaternionBase<Derived>& q) {
    evaluator<typename Derived::Coefficients> qe(q.coeffs());
    Quaternion<double> res;
    const double neg_zero = numext::bit_cast<double>(0x8000000000000000ull);
    // Keep the conjugate in one packet. This reduces instructions, and downstream functions like inverse() benefit from
    // having everything in one register.
    const double arr[4] = {neg_zero, neg_zero, neg_zero, 0.0};
    const Packet4d mask = ploadu<Packet4d>(arr);
    pstoret<double, Packet4d, ResAlignment>(&res.x(),
                                            pxor(mask, qe.template packet<traits<Derived>::Alignment, Packet4d>(0)));
    return res;
  }
};

template <>
struct transform_store_columns<float, Packet4f, Packet8f> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(float* dst, const Packet4f& c0, const Packet4f& c1, const Packet4f& c2,
                                      const Packet4f& c3) {
    pstoret<float, Packet8f, Alignment>(dst, _mm256_insertf128_ps(_mm256_castps128_ps256(c0), c1, 1));
    pstoret<float, Packet8f, Alignment>(dst + 8, _mm256_insertf128_ps(_mm256_castps128_ps256(c2), c3, 1));
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_GEOMETRY_ARCH_AVX_GEOMETRY_H
