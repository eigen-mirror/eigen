// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Eugene Brevdo <ebrevdo@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TERNARY_FUNCTORS_H
#define EIGEN_TERNARY_FUNCTORS_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

//---------- associative ternary functors ----------

template <typename ThenScalar, typename ElseScalar, typename ConditionScalar>
struct scalar_boolean_select_op {
  static constexpr bool ThenElseAreSame =
      std::is_same<std::remove_const_t<ThenScalar>, std::remove_const_t<ElseScalar>>::value;
  EIGEN_STATIC_ASSERT(ThenElseAreSame, THEN AND ELSE MUST BE SAME TYPE)
  using Scalar = ThenScalar;
  using result_type = Scalar;
  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar operator()(const ThenScalar& a, const ElseScalar& b,
                                                                    const ConditionScalar& cond) const {
    return cond == ConditionScalar(false) ? b : a;
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a, const Packet& b, const Packet& cond) const {
    return pselect(pcmp_eq(cond, pzero(cond)), b, a);
  }
};

template <typename ThenScalar, typename ElseScalar, typename ConditionScalar>
struct functor_traits<scalar_boolean_select_op<ThenScalar, ElseScalar, ConditionScalar>> {
  using Scalar = ThenScalar;
  enum {
    Cost = 1,
    PacketAccess = std::is_same<ThenScalar, ElseScalar>::value && std::is_same<ConditionScalar, Scalar>::value &&
                   packet_traits<Scalar>::HasCmp
  };
};

// a * b + c for one coefficient, rounded as pmadd rounds a packet: the result must not depend on whether a packet or a
// scalar loop computes the coefficient. pmadd<Scalar> alone does not ensure this, because EIGEN_VECTORIZE_FMA and
// EIGEN_SCALAR_MADD_USE_FMA, which it follows, need not agree with the packet.
template <typename Scalar, typename Packet = typename packet_traits<Scalar>::type, typename EnableIf = void>
struct scalar_madd_impl {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar run(const Scalar& a, const Scalar& b, const Scalar& c) {
    return internal::pmadd<Scalar>(a, b, c);
  }
};

// is_fused_madd<Packet> on half marks native half arithmetic. Other packets compute in float, as pmadd<half> does.
template <typename Scalar, typename Packet>
struct scalar_madd_impl<Scalar, Packet,
                        std::enable_if_t<is_fused_madd<Packet>::value && (std::is_floating_point<Scalar>::value ||
                                                                          std::is_same<Scalar, half>::value)>> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar run(const Scalar& a, const Scalar& b, const Scalar& c) {
    return numext::fma(a, b, c);
  }
};

template <typename Scalar, typename Packet>
struct scalar_madd_impl<Scalar, Packet,
                        std::enable_if_t<!is_fused_madd<Packet>::value && packet_traits<Scalar>::Vectorizable &&
                                         std::is_floating_point<Scalar>::value>> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar run(const Scalar& a, const Scalar& b, const Scalar& c) {
    return padd(pmul(a, b), c);
  }
};

// Packets of bfloat16 multiply and add in float.
template <typename Packet>
struct scalar_madd_impl<bfloat16, Packet, void> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bfloat16 run(const bfloat16& a, const bfloat16& b, const bfloat16& c) {
    return bfloat16(scalar_madd_impl<float>::run(float(a), float(b), float(c)));
  }
};

/** \internal
 * \brief Template functor to compute the multiply-add \c a * b + c.
 */
template <typename Scalar>
struct scalar_madd_op {
  using result_type = std::remove_const_t<Scalar>;
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE result_type operator()(const Scalar& a, const Scalar& b,
                                                               const Scalar& c) const {
    return scalar_madd_impl<result_type>::run(a, b, c);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a, const Packet& b, const Packet& c) const {
    return internal::pmadd(a, b, c);
  }
};

template <typename Scalar>
struct functor_traits<scalar_madd_op<Scalar>> {
  using Scalar_ = std::remove_const_t<Scalar>;
  static constexpr int Cost = int(NumTraits<Scalar_>::MulCost) + int(NumTraits<Scalar_>::AddCost);
  static constexpr bool PacketAccess = packet_traits<Scalar_>::HasMul && packet_traits<Scalar_>::HasAdd;
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_TERNARY_FUNCTORS_H
