// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2016 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GENERAL_MATRIX_VECTOR_H
#define EIGEN_GENERAL_MATRIX_VECTOR_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

// C4804: unsafe use of type 'bool' in operation. Unavoidable in generic code
// instantiated with bool scalars (e.g. += and * on bool).
#if EIGEN_COMP_MSVC
#pragma warning(push)
#pragma warning(disable : 4804)
#endif

namespace Eigen {

namespace internal {

template <typename Scalar, typename NativePacket, typename ResultPacket, bool Mixed>
struct gemv_operand_packet {
  using type = NativePacket;
};

template <typename Scalar, typename NativePacket, typename ResultPacket>
struct gemv_operand_packet<Scalar, NativePacket, ResultPacket, true> {
  using type = std::conditional_t<std::is_same<Scalar, typename unpacket_traits<ResultPacket>::type>::value,
                                  ResultPacket, typename unpacket_traits<ResultPacket>::as_real>;
};

template <typename LhsScalar, typename RhsScalar, int PacketSize_ = GEBPPacketFull, bool EnableMixedPackets = true>
class gemv_traits {
  using ResScalar = typename ScalarBinaryOpTraits<LhsScalar, RhsScalar>::ReturnType;
  using RealScalar = typename NumTraits<ResScalar>::Real;

#define PACKET_DECL_COND_POSTFIX(postfix, name, packet_size)                               \
  using name##Packet##postfix =                                                            \
      typename packet_conditional<packet_size, typename packet_traits<name##Scalar>::type, \
                                  typename packet_traits<name##Scalar>::half,              \
                                  typename unpacket_traits<typename packet_traits<name##Scalar>::half>::half>::type

  PACKET_DECL_COND_POSTFIX(_, Lhs, PacketSize_);
  PACKET_DECL_COND_POSTFIX(_, Rhs, PacketSize_);
  PACKET_DECL_COND_POSTFIX(_, Res, PacketSize_);
#undef PACKET_DECL_COND_POSTFIX

 public:
  static constexpr bool MixedRealComplex =
      EnableMixedPackets && (std::is_same<RealScalar, float>::value || std::is_same<RealScalar, double>::value) &&
      std::is_same<ResScalar, std::complex<RealScalar>>::value &&
      ((std::is_same<LhsScalar, ResScalar>::value && std::is_same<RhsScalar, RealScalar>::value) ||
       (std::is_same<LhsScalar, RealScalar>::value && std::is_same<RhsScalar, ResScalar>::value)) &&
      unpacket_traits<ResPacket_>::vectorizable;
  enum {
    Vectorizable =
        MixedRealComplex || (unpacket_traits<LhsPacket_>::vectorizable && unpacket_traits<RhsPacket_>::vectorizable &&
                             int(unpacket_traits<LhsPacket_>::size) == int(unpacket_traits<RhsPacket_>::size)),
    // Real component packets duplicate each coefficient, so both operands advance by the complex packet size.
    LhsPacketSize = Vectorizable ? (MixedRealComplex ? int(unpacket_traits<ResPacket_>::size)
                                                     : int(unpacket_traits<LhsPacket_>::size))
                                 : 1,
    RhsPacketSize = Vectorizable ? (MixedRealComplex ? int(unpacket_traits<ResPacket_>::size)
                                                     : int(unpacket_traits<RhsPacket_>::size))
                                 : 1,
    ResPacketSize = Vectorizable ? unpacket_traits<ResPacket_>::size : 1
  };

  using LhsPacket = std::conditional_t<
      Vectorizable, typename gemv_operand_packet<LhsScalar, LhsPacket_, ResPacket_, MixedRealComplex>::type, LhsScalar>;
  using RhsPacket = std::conditional_t<
      Vectorizable, typename gemv_operand_packet<RhsScalar, RhsPacket_, ResPacket_, MixedRealComplex>::type, RhsScalar>;
  using ResPacket = std::conditional_t<Vectorizable, ResPacket_, ResScalar>;
};

// Whether a mapper's coefficients are addressable and consecutive along the given storage order: the BLAS mappers
// with unit inner stride. Other mappers (e.g. the Tensor contraction input mappers) return coefficients by value.
template <typename Mapper, int Order>
struct gemv_mapper_is_contiguous : std::false_type {};
template <typename Scalar, typename Index, int Order, int Alignment>
struct gemv_mapper_is_contiguous<blas_data_mapper<Scalar, Index, Order, Alignment, 1>, Order> : std::true_type {};
template <typename Scalar, typename Index, int Order>
struct gemv_mapper_is_contiguous<const_blas_data_mapper<Scalar, Index, Order>, Order> : std::true_type {};

template <typename Packet, typename OtherPacket, int Order, int Alignment,
          bool Duplicate = (std::is_same<typename unpacket_traits<Packet>::type, float>::value ||
                            std::is_same<typename unpacket_traits<Packet>::type, double>::value) &&
                           std::is_same<typename unpacket_traits<OtherPacket>::type,
                                        std::complex<typename unpacket_traits<Packet>::type>>::value &&
                           (unpacket_traits<Packet>::size == 2 * unpacket_traits<OtherPacket>::size)>
struct gemv_packet_loader {
  template <typename Mapper, typename Index, typename ColIndex>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE Packet run(const Mapper& mapper, Index i, ColIndex j) {
    return mapper.template load<Packet, Alignment>(i, j);
  }
};

template <typename Packet, typename OtherPacket, int Order, int Alignment>
struct gemv_packet_loader<Packet, OtherPacket, Order, Alignment, true> {
  template <typename Mapper, typename Index, typename ColIndex>
  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Packet run(const Mapper& mapper, Index i, ColIndex j) {
    return run(mapper, i, j, gemv_mapper_is_contiguous<Mapper, Order>());
  }

 private:
  template <typename Mapper, typename Index, typename ColIndex>
  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Packet run(const Mapper& mapper, Index i, ColIndex j, std::true_type) {
    return ploaddup<Packet>(&mapper(i, j));
  }

  template <typename Mapper, typename Index, typename ColIndex>
  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Packet run(const Mapper& mapper, Index i, ColIndex j, std::false_type) {
    typename unpacket_traits<Packet>::type values[unpacket_traits<Packet>::size];
    for (Index k = 0; k < unpacket_traits<OtherPacket>::size; ++k) {
      values[2 * k] = values[2 * k + 1] = mapper(i + (Order == ColMajor ? k : 0), j + (Order == RowMajor ? k : 0));
    }
    return ploadu<Packet>(values);
  }
};

// Whether the GEMV kernels finish a partial packet with masked segment loads. Segment loads zero the lanes outside
// the segment, which the row-major kernel relies on before its horizontal reduction.
template <typename LhsPacket, typename RhsPacket, typename ResPacket>
using gemv_use_packet_segment =
    bool_constant<has_packet_segment<ResPacket>::value && std::is_same<LhsPacket, ResPacket>::value &&
                  std::is_same<RhsPacket, ResPacket>::value>;

// Loads count < packet-size consecutive coefficients starting at (i, j), along Order. Only contiguous mappers take
// the masked load; the kernels never select segments for other mappers, whose branch merely has to compile.
template <typename Packet, int Order, typename Mapper,
          bool Contiguous = gemv_mapper_is_contiguous<Mapper, Order>::value>
struct gemv_segment_loader {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Mapper&, Index, Index, Index) {
    eigen_internal_assert(false && "segment load from a non-contiguous mapper");
    return pzero(Packet{});
  }
};
template <typename Packet, int Order, typename Mapper>
struct gemv_segment_loader<Packet, Order, Mapper, true> {
  // i and j keep the kernel's index type, which is the mapper's.
  template <typename RowIndex, typename ColIndex>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Mapper& m, RowIndex i, ColIndex j, Index count) {
    return ploaduSegment<Packet>(&m(i, j), 0, count);
  }
};

// Stores (overwrite) or accumulates (!overwrite) one scalar GEMV output alpha * c into dst.
// Non-integer overwrites add ResScalar(0) to clear -0 so overwriting matches accumulating onto zero.
template <typename ResScalar, typename Alpha, typename Acc>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalar_impl(std::false_type /*CanOverwrite*/, bool,
                                                                  ResScalar& dst, const Alpha& alpha, const Acc& c) {
  dst += internal::mul(alpha, c);
}
template <typename ResScalar, typename Alpha, typename Acc,
          std::enable_if_t<std::is_same<Alpha, ResScalar>::value && std::is_same<Acc, ResScalar>::value &&
                               std::is_floating_point<ResScalar>::value,
                           int> = 0>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalar_impl(std::true_type /*CanOverwrite*/, bool overwrite,
                                                                  ResScalar& dst, const Alpha& alpha, const Acc& c) {
  if (overwrite) {
    dst = ResScalar(0) + alpha * c;
  } else {
    dst += alpha * c;
  }
}
template <typename Alpha, typename Acc>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalar_impl(std::true_type /*CanOverwrite*/, bool overwrite,
                                                                  bool& dst, const Alpha& alpha, const Acc& c) {
  const bool prod = static_cast<bool>(alpha) && static_cast<bool>(c);
  dst = overwrite ? prod : (dst || prod);
}
template <typename ResScalar, typename Alpha, typename Acc,
          std::enable_if_t<!std::is_same<ResScalar, bool>::value &&
                               !(std::is_same<Alpha, ResScalar>::value && std::is_same<Acc, ResScalar>::value &&
                                 std::is_floating_point<ResScalar>::value),
                           int> = 0>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalar_impl(std::true_type /*CanOverwrite*/, bool overwrite,
                                                                  ResScalar& dst, const Alpha& alpha, const Acc& c) {
  const ResScalar prod = static_cast<ResScalar>(internal::mul(alpha, c));
  if (overwrite) {
    dst = static_cast<ResScalar>(ResScalar(0) + prod);
  } else {
    dst = static_cast<ResScalar>(dst + prod);
  }
}
template <bool CanOverwrite, typename ResScalar, typename Alpha, typename Acc>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalar(bool overwrite, ResScalar& dst, const Alpha& alpha,
                                                             const Acc& c) {
  gemv_store_scalar_impl(bool_constant<CanOverwrite>(), overwrite, dst, alpha, c);
}
template <bool CanOverwrite, typename ResScalar, typename Index, typename Alpha, typename... Accs, std::size_t... K>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalars_impl(std::index_sequence<K...>, bool overwrite,
                                                                   ResScalar* res, Index resIncr, Index i,
                                                                   const Alpha& alpha, const Accs&... accs) {
  int unused[] = {0, (gemv_store_scalar<CanOverwrite>(overwrite, res[(i + Index(K)) * resIncr], alpha, accs), 0)...};
  EIGEN_UNUSED_VARIABLE(unused);
}
template <bool CanOverwrite, typename ResScalar, typename Index, typename Alpha, typename... Accs>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void gemv_store_scalars(bool overwrite, ResScalar* res, Index resIncr, Index i,
                                                              const Alpha& alpha, const Accs&... accs) {
  if (overwrite) {
    gemv_store_scalars_impl<CanOverwrite>(std::index_sequence_for<Accs...>{}, true, res, resIncr, i, alpha, accs...);
  } else {
    gemv_store_scalars_impl<CanOverwrite>(std::index_sequence_for<Accs...>{}, false, res, resIncr, i, alpha, accs...);
  }
}

/* Optimized col-major matrix * vector product:
 * This algorithm processes the matrix per vertical panels,
 * which are then processed horizontally per chunk of 8*PacketSize x 1 vertical segments.
 *
 * Mixing type logic: C += alpha * A * B
 *  |  A  |  B  |alpha| comments
 *  |real |cplx |cplx | real coefficients are duplicated into component packets
 *  |real |cplx |real | alpha is converted to a cplx when calling the run function
 *  |cplx |real |cplx | invalid, the caller has to do tmp: = A * B; C += alpha*tmp
 *  |cplx |real |real | optimal case, vectorization possible via real-cplx mul
 *
 * The same reasoning applies for the transposed case.
 */
template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
struct general_matrix_vector_product<Index, LhsScalar, LhsMapper, ColMajor, ConjugateLhs, RhsScalar, RhsMapper,
                                     ConjugateRhs, Version> {
  using Traits = gemv_traits<LhsScalar, RhsScalar>;
  using HalfTraits = gemv_traits<LhsScalar, RhsScalar, GEBPPacketHalf>;
  using QuarterTraits = gemv_traits<LhsScalar, RhsScalar, GEBPPacketQuarter>;

  using ResScalar = typename ScalarBinaryOpTraits<LhsScalar, RhsScalar>::ReturnType;

  using LhsPacket = typename Traits::LhsPacket;
  using RhsPacket = typename Traits::RhsPacket;
  using ResPacket = typename Traits::ResPacket;

  using LhsPacketHalf = typename HalfTraits::LhsPacket;
  using RhsPacketHalf = typename HalfTraits::RhsPacket;
  using ResPacketHalf = typename HalfTraits::ResPacket;

  using LhsPacketQuarter = typename QuarterTraits::LhsPacket;
  using RhsPacketQuarter = typename QuarterTraits::RhsPacket;
  using ResPacketQuarter = typename QuarterTraits::ResPacket;

  static constexpr bool CanOverwrite = gebp_overwritable_scalar<ResScalar>::value;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE static void run(Index rows, Index cols, const LhsMapper& lhs,
                                                        const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                        RhsScalar alpha) {
    run_impl(rows, cols, lhs, rhs, res, resIncr, alpha, false);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE static void run_overwrite(Index rows, Index cols, const LhsMapper& lhs,
                                                                  const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                                  RhsScalar alpha) {
    run_impl(rows, cols, lhs, rhs, res, resIncr, alpha, true);
  }

  // Processes N full packets of rows starting at row i and, if Segment, the next count < ResPacketSize rows as one
  // masked packet, all in a single pass over the columns [j2, jend).
  template <int N, bool Segment = false>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void process_rows(
      Index i, Index j2, Index jend, const LhsMapper& lhs, const RhsMapper& rhs, ResScalar* res,
      const ResPacket& palpha, conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs>& pcj, bool overwrite,
      Index count = 0);

  // Finishes the rows from i on, full_packets < 10 full packets followed by 0 < count < ResPacketSize rows, in one
  // process_rows pass. Out of line: it runs at most once per column block, and only when rows is not a multiple of
  // the packet size. lhs is taken by value: a reference would make run() keep its copy in memory, which clang fills
  // with a load that cannot be forwarded from the caller's stores.
  EIGEN_DEVICE_FUNC static EIGEN_DONT_INLINE void process_segment_tail(
      std::true_type, Index full_packets, Index i, Index j2, Index jend, LhsMapper lhs, const RhsMapper& rhs,
      ResScalar* res, const ResPacket& palpha, conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs>& pcj,
      bool overwrite, Index count);
  EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE void process_segment_tail(
      std::false_type, Index, Index, Index, Index, const LhsMapper&, const RhsMapper&, ResScalar*, const ResPacket&,
      conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs>&, bool, Index) {}

 private:
  EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE EIGEN_GEMM_NO_CLONE static void run_impl(Index rows, Index cols,
                                                                             const LhsMapper& lhs,
                                                                             const RhsMapper& rhs, ResScalar* res,
                                                                             Index resIncr, RhsScalar alpha,
                                                                             bool overwrite);
};

// Apple AArch64 cores have four FMA pipes of latency four: the col-major kernel's eight accumulator chains sustain half
// their rate, so real products there also take 16-packet row blocks. Other AArch64 cores are unmeasured.
#if EIGEN_ARCH_ARM64 && defined(EIGEN_VECTORIZE_NEON) && EIGEN_OS_MAC
static constexpr bool kGemvColMajorSixteenPackets = true;
#else
static constexpr bool kGemvColMajorSixteenPackets = false;
#endif

// Integer-sequence helper for col-major GEMV full-packet row blocks.
template <int N>
struct gemv_colmajor_unroller {
  template <typename Packet, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void init_zero_impl(std::integer_sequence<int, K...>, Packet* c) {
    int unused[] = {0, ((c[K] = pzero(Packet{})), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename Packet>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void init_zero(Packet* c) {
    init_zero_impl(std::make_integer_sequence<int, N>{}, c);
  }

  template <typename LhsPacket, int LhsStride, int Alignment, typename AccPacket, typename RhsPacket,
            typename ConjHelper, typename LhsMapper, typename Index, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void madd_impl(std::integer_sequence<int, K...>, AccPacket* c,
                                                              const LhsMapper& lhs, Index i, Index j,
                                                              const RhsPacket& b0, ConjHelper& pcj) {
    int unused[] = {
        0,
        ((c[K] = pcj.pmadd(
              gemv_packet_loader<LhsPacket, RhsPacket, ColMajor, Alignment>::run(lhs, i + LhsStride * K, j), b0, c[K])),
         0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename LhsPacket, int LhsStride, int Alignment, typename AccPacket, typename RhsPacket,
            typename ConjHelper, typename LhsMapper, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void madd(AccPacket* c, const LhsMapper& lhs, Index i, Index j,
                                                         const RhsPacket& b0, ConjHelper& pcj) {
    madd_impl<LhsPacket, LhsStride, Alignment>(std::make_integer_sequence<int, N>{}, c, lhs, i, j, b0, pcj);
  }

  template <int K, typename ResPacket, int ResStride, typename ResScalar, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void store_one(const ResPacket* c, ResScalar* res, Index i,
                                                              const ResPacket& palpha, bool overwrite) {
    ResScalar* r = res + i + ResStride * K;
    pstoreu(r, pmadd(c[K], palpha, overwrite ? pzero(ResPacket{}) : ploadu<ResPacket>(r)));
  }

  template <typename ResPacket, int ResStride, typename ResScalar, typename Index, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void store_impl(std::integer_sequence<int, K...>, const ResPacket* c,
                                                               ResScalar* res, Index i, const ResPacket& palpha,
                                                               bool overwrite) {
    int unused[] = {0, (store_one<K, ResPacket, ResStride>(c, res, i, palpha, overwrite), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename ResPacket, int ResStride, typename ResScalar, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void store(const ResPacket* c, ResScalar* res, Index i,
                                                          const ResPacket& palpha, bool overwrite) {
    if (overwrite) {
      store_impl<ResPacket, ResStride>(std::make_integer_sequence<int, N>{}, c, res, i, palpha, true);
    } else {
      store_impl<ResPacket, ResStride>(std::make_integer_sequence<int, N>{}, c, res, i, palpha, false);
    }
  }
};

// No full packets: the final pass may hold only the masked partial packet.
template <>
struct gemv_colmajor_unroller<0> {
  template <typename Packet>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void init_zero(Packet*) {}

  template <typename LhsPacket, int LhsStride, int Alignment, typename AccPacket, typename RhsPacket,
            typename ConjHelper, typename LhsMapper, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void madd(AccPacket*, const LhsMapper&, Index, Index, const RhsPacket&,
                                                         ConjHelper&) {}

  template <typename ResPacket, int ResStride, typename ResScalar, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void store(const ResPacket*, ResScalar*, Index, const ResPacket&, bool) {
  }
};

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
template <int N, bool Segment>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void
general_matrix_vector_product<Index, LhsScalar, LhsMapper, ColMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
                              Version>::process_rows(Index i, Index j2, Index jend, const LhsMapper& lhs,
                                                     const RhsMapper& rhs, ResScalar* res, const ResPacket& palpha,
                                                     conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs>& pcj,
                                                     bool overwrite, Index count) {
  enum { LhsAlignment = Unaligned, LhsPacketSize = Traits::LhsPacketSize, ResPacketSize = Traits::ResPacketSize };
  using Unroller = gemv_colmajor_unroller<N>;
  const Index iseg = i + N * ResPacketSize;

  // c_seg accumulates the masked partial packet when Segment is set. It is not part of c: a wider array increases
  // stack-frame pressure on run_impl() and hurts register allocation.
  ResPacket c[N > 0 ? N : 1];
  Unroller::init_zero(c);
  ResPacket c_seg = pzero(ResPacket{});
  // j2 < jend holds because cols > 0 and block_cols >= 1; do-while avoids a zero-trip guard whose exit PHIs spill
  // complex accumulators in the inner loop.
  eigen_internal_assert(j2 < jend);
  Index j = j2;
  do {
    RhsPacket b0 = pset1<RhsPacket>(rhs(j, 0));
    Unroller::template madd<LhsPacket, LhsPacketSize, LhsAlignment>(c, lhs, i, j, b0, pcj);
    EIGEN_IF_CONSTEXPR (Segment) {
      c_seg = pcj.pmadd(gemv_segment_loader<LhsPacket, ColMajor, LhsMapper>::run(lhs, iseg, j, count), b0, c_seg);
    }
  } while (++j < jend);
  Unroller::template store<ResPacket, ResPacketSize>(c, res, i, palpha, overwrite);
  EIGEN_IF_CONSTEXPR (Segment) {
    pstoreuSegment(
        res + iseg,
        pmadd(c_seg, palpha, overwrite ? pzero(ResPacket{}) : ploaduSegment<ResPacket>(res + iseg, 0, count)), 0,
        count);
  }
}

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE void general_matrix_vector_product<
    Index, LhsScalar, LhsMapper, ColMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
    Version>::process_segment_tail(std::true_type, Index full_packets, Index i, Index j2, Index jend, LhsMapper lhs,
                                   const RhsMapper& rhs, ResScalar* res, const ResPacket& palpha,
                                   conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs>& pcj, bool overwrite,
                                   Index count) {
#define EIGEN_GEMV_PROCESS_ROW(n)                                                     \
  case n:                                                                             \
    process_rows<n, true>(i, j2, jend, lhs, rhs, res, palpha, pcj, overwrite, count); \
    break
  switch (full_packets) {
    EIGEN_GEMV_PROCESS_ROW(0);
    EIGEN_GEMV_PROCESS_ROW(1);
    EIGEN_GEMV_PROCESS_ROW(2);
    EIGEN_GEMV_PROCESS_ROW(3);
    EIGEN_GEMV_PROCESS_ROW(4);
    EIGEN_GEMV_PROCESS_ROW(5);
    EIGEN_GEMV_PROCESS_ROW(6);
    EIGEN_GEMV_PROCESS_ROW(7);
    EIGEN_GEMV_PROCESS_ROW(8);
    EIGEN_GEMV_PROCESS_ROW(9);
    default:
      eigen_internal_assert(false);
      break;
  }
#undef EIGEN_GEMV_PROCESS_ROW
}

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE EIGEN_GEMM_NO_CLONE void
general_matrix_vector_product<Index, LhsScalar, LhsMapper, ColMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
                              Version>::run_impl(Index rows, Index cols, const LhsMapper& alhs, const RhsMapper& rhs,
                                                 ResScalar* res, Index resIncr, RhsScalar alpha, bool overwrite) {
  EIGEN_UNUSED_VARIABLE(resIncr);
  eigen_internal_assert(resIncr == 1);

  if (rows <= 0) return;
  // BLAS contract: if alpha == 0, the result is unchanged (or zeroed when overwriting) and lhs/rhs need not be read.
  if (cols <= 0 || is_identically_zero(alpha)) {
    if (overwrite) gemv_zero_result(res, rows, Index(1));
    return;
  }
  EIGEN_IF_CONSTEXPR (!CanOverwrite) {
    if (overwrite) {
      gemv_zero_result(res, rows, Index(1));
      overwrite = false;
    }
  }

  // The following copy tells the compiler that lhs's attributes are not modified outside this function
  // This helps GCC to generate proper code.
  LhsMapper lhs(alhs);

  conj_helper<LhsScalar, RhsScalar, ConjugateLhs, ConjugateRhs> cj;
  conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs> pcj;
  conj_helper<LhsPacketHalf, RhsPacketHalf, ConjugateLhs, ConjugateRhs> pcj_half;
  conj_helper<LhsPacketQuarter, RhsPacketQuarter, ConjugateLhs, ConjugateRhs> pcj_quarter;

  const Index lhsStride = lhs.stride();
  // LhsAlignment stays Unaligned; enabling aligned reads would require
  // propagating the Mapper's Alignment through the run() template, and on
  // modern x86 aligned/unaligned packet loads are equivalent anyway.
  enum {
    LhsAlignment = Unaligned,
    ResPacketSize = Traits::ResPacketSize,
    ResPacketSizeHalf = HalfTraits::ResPacketSize,
    ResPacketSizeQuarter = QuarterTraits::ResPacketSize,
    LhsPacketSize = Traits::LhsPacketSize,
    HasHalf = (int)ResPacketSizeHalf < (int)ResPacketSize,
    HasQuarter = (int)ResPacketSizeQuarter < (int)ResPacketSizeHalf,
    UseSegment = gemv_use_packet_segment<LhsPacket, RhsPacket, ResPacket>::value &&
                 gemv_mapper_is_contiguous<LhsMapper, ColMajor>::value
  };

  using UnsignedIndex = std::make_unsigned_t<Index>;
  // With segments, the count trailing rows of a partial packet take one masked pass together with the full packets
  // before them. The 8-packet blocks then stop while at least 2 full packets remain, so that pass is never a lone
  // packet whose accumulator chain is bound by the FMA latency. Exact multiples of the packet size keep the 4, 3, 2
  // and 1-packet passes.
  const Index count = UseSegment ? Index(UnsignedIndex(rows) % ResPacketSize) : Index(0);
  // The FMA-pipe model and the measurements cover float and double packets only.
  constexpr bool Sixteen = kGemvColMajorSixteenPackets && bool(Traits::Vectorizable) &&
                           (std::is_same<ResScalar, float>::value || std::is_same<ResScalar, double>::value) &&
                           std::is_same<LhsPacket, ResPacket>::value && std::is_same<RhsPacket, ResPacket>::value;
  const Index n16 = Sixteen ? rows - (count > 0 ? 18 : 16) * ResPacketSize + 1 : Index(0);
  const Index n8 = rows - (count > 0 ? 10 : 8) * ResPacketSize + 1;
  const Index n4 = rows - 4 * ResPacketSize + 1;
  const Index n3 = rows - 3 * ResPacketSize + 1;
  const Index n2 = rows - 2 * ResPacketSize + 1;
  const Index n1 = rows - 1 * ResPacketSize + 1;
  const Index n_half = rows - 1 * ResPacketSizeHalf + 1;
  const Index n_quarter = rows - 1 * ResPacketSizeQuarter + 1;

  // Choose block_cols so that one column slice of the LHS roughly fits in L1.
  // When it does not, fall back to a smaller batch to keep cache pressure down.
  std::ptrdiff_t l1, l2, l3;
  manage_caching_sizes(GetAction, &l1, &l2, &l3);
  const Index block_cols =
      cols < 128 ? cols : (lhsStride * Index(sizeof(LhsScalar)) < Index(l1) ? Index(16) : Index(4));
  ResPacket palpha = pset1<ResPacket>(alpha);
  ResPacketHalf palpha_half = pset1<ResPacketHalf>(alpha);
  ResPacketQuarter palpha_quarter = pset1<ResPacketQuarter>(alpha);

  for (Index j2 = 0; j2 < cols; j2 += block_cols) {
    Index jend = numext::mini(j2 + block_cols, cols);
    const bool overwrite_pass = CanOverwrite && overwrite && (j2 == 0);
    Index i = 0;
    EIGEN_IF_CONSTEXPR (Sixteen) {
      // A batch of more than 16 columns spanning over l2 / 4 bytes of A runs about 12% slower in 16-packet passes.
      if (jend - j2 <= 16 ||
          (l2 > 0 && static_cast<std::size_t>(rows) * static_cast<std::size_t>(jend - j2) * sizeof(LhsScalar) <=
                         static_cast<std::size_t>(l2) / 4))
        for (; i < n16; i += ResPacketSize * 16)
          process_rows<16>(i, j2, jend, lhs, rhs, res, palpha, pcj, overwrite_pass);
    }
    for (; i < n8; i += ResPacketSize * 8) process_rows<8>(i, j2, jend, lhs, rhs, res, palpha, pcj, overwrite_pass);
    if (count > 0) {
      process_segment_tail(bool_constant<UseSegment>(), Index(UnsignedIndex(rows - i) / ResPacketSize), i, j2, jend,
                           lhs, rhs, res, palpha, pcj, overwrite_pass, count);
    } else {
#define EIGEN_GEMV_PROCESS_ROW(k)                                             \
  if (i < n##k) {                                                             \
    process_rows<k>(i, j2, jend, lhs, rhs, res, palpha, pcj, overwrite_pass); \
    i += ResPacketSize * (k);                                                 \
  }                                                                           \
  static_assert(true, "Trailing semicolon required")
      EIGEN_GEMV_PROCESS_ROW(4);
      EIGEN_GEMV_PROCESS_ROW(3);
      EIGEN_GEMV_PROCESS_ROW(2);
      EIGEN_GEMV_PROCESS_ROW(1);
#undef EIGEN_GEMV_PROCESS_ROW
      EIGEN_IF_CONSTEXPR (HasHalf) {
        if (i < n_half) {
          ResPacketHalf c0 = pzero(ResPacketHalf{});
          for (Index j = j2; j < jend; j += 1) {
            RhsPacketHalf b0 = pset1<RhsPacketHalf>(rhs(j, 0));
            c0 = pcj_half.pmadd(
                gemv_packet_loader<LhsPacketHalf, RhsPacketHalf, ColMajor, LhsAlignment>::run(lhs, i + 0, j), b0, c0);
          }
          ResScalar* r = res + i;
          pstoreu(r, pmadd(c0, palpha_half, overwrite_pass ? pzero(ResPacketHalf{}) : ploadu<ResPacketHalf>(r)));
          i += ResPacketSizeHalf;
        }
      }
      EIGEN_IF_CONSTEXPR (HasQuarter) {
        if (i < n_quarter) {
          ResPacketQuarter c0 = pzero(ResPacketQuarter{});
          for (Index j = j2; j < jend; j += 1) {
            RhsPacketQuarter b0 = pset1<RhsPacketQuarter>(rhs(j, 0));
            c0 = pcj_quarter.pmadd(
                gemv_packet_loader<LhsPacketQuarter, RhsPacketQuarter, ColMajor, LhsAlignment>::run(lhs, i + 0, j), b0,
                c0);
          }
          ResScalar* r = res + i;
          pstoreu(r,
                  pmadd(c0, palpha_quarter, overwrite_pass ? pzero(ResPacketQuarter{}) : ploadu<ResPacketQuarter>(r)));
          i += ResPacketSizeQuarter;
        }
      }
      for (; i < rows; ++i) {
        ResScalar c0(0);
        for (Index j = j2; j < jend; j += 1) c0 += cj.pmul(lhs(i, j), rhs(j, 0));
        gemv_store_scalar<CanOverwrite>(overwrite_pass, res[i], alpha, c0);
      }
    }
  }
}

/* Optimized row-major matrix * vector product:
 * This algorithm processes 4 rows at once that allows to both reduce
 * the number of load/stores of the result by a factor 4 and to reduce
 * the instruction dependency. Moreover, we know that all bands have the
 * same alignment pattern.
 *
 * Mixing type logic:
 *  - alpha is always a complex (or converted to a complex)
 *  - mixed operands use matching complex/component packets
 */
template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
struct general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, ConjugateLhs, RhsScalar, RhsMapper,
                                     ConjugateRhs, Version> {
  using Traits = gemv_traits<LhsScalar, RhsScalar>;
  using HalfTraits = gemv_traits<LhsScalar, RhsScalar, GEBPPacketHalf>;
  using QuarterTraits = gemv_traits<LhsScalar, RhsScalar, GEBPPacketQuarter>;

  using ResScalar = typename ScalarBinaryOpTraits<LhsScalar, RhsScalar>::ReturnType;

  using LhsPacket = typename Traits::LhsPacket;
  using RhsPacket = typename Traits::RhsPacket;
  using ResPacket = typename Traits::ResPacket;

  using LhsPacketHalf = typename HalfTraits::LhsPacket;
  using RhsPacketHalf = typename HalfTraits::RhsPacket;
  using ResPacketHalf = typename HalfTraits::ResPacket;

  using LhsPacketQuarter = typename QuarterTraits::LhsPacket;
  using RhsPacketQuarter = typename QuarterTraits::RhsPacket;
  using ResPacketQuarter = typename QuarterTraits::ResPacket;

  static constexpr bool CanOverwrite = gebp_overwritable_scalar<ResScalar>::value;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE static void run(Index rows, Index cols, const LhsMapper& lhs,
                                                        const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                        ResScalar alpha) {
    run_impl(rows, cols, lhs, rhs, res, resIncr, alpha, false);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE static void run_overwrite(Index rows, Index cols, const LhsMapper& lhs,
                                                                  const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                                  ResScalar alpha) {
    run_impl(rows, cols, lhs, rhs, res, resIncr, alpha, true);
  }

  // Specialized path for when cols < full packet size.
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE static void run_small_cols(Index rows, Index cols, const LhsMapper& lhs,
                                                                   const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                                   ResScalar alpha, bool overwrite);

  // Templated helper that processes N rows in run_small_cols. N is a compile-time
  // constant; row-dimension unrolling is done inside flat helper loops.
  template <int N>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void process_rows_small_cols(Index i, Index cols, const LhsMapper& lhs,
                                                                            const RhsMapper& rhs, ResScalar* res,
                                                                            Index resIncr, ResScalar alpha,
                                                                            Index halfColBlockEnd,
                                                                            Index quarterColBlockEnd, bool overwrite);

 private:
  EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE EIGEN_GEMM_NO_CLONE static void run_impl(Index rows, Index cols,
                                                                             const LhsMapper& lhs,
                                                                             const RhsMapper& rhs, ResScalar* res,
                                                                             Index resIncr, ResScalar alpha,
                                                                             bool overwrite);
};

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE EIGEN_GEMM_NO_CLONE void
general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
                              Version>::run_impl(Index rows, Index cols, const LhsMapper& alhs, const RhsMapper& rhs,
                                                 ResScalar* res, Index resIncr, ResScalar alpha, bool overwrite) {
  if (rows <= 0) return;
  // BLAS contract: if alpha == 0, the result is unchanged (or zeroed when overwriting) and lhs/rhs need not be read.
  if (cols <= 0 || is_identically_zero(alpha)) {
    if (overwrite) gemv_zero_result(res, rows, resIncr);
    return;
  }
  EIGEN_IF_CONSTEXPR (!CanOverwrite) {
    if (overwrite) {
      gemv_zero_result(res, rows, resIncr);
      overwrite = false;
    }
  }

  // When cols < full packet size, the main vectorized loops are empty.
  // Use the sub-packet helper only when half or quarter packets can do useful work;
  // otherwise it would just duplicate the scalar cleanup.
  enum {
    LhsPacketSize_ = Traits::LhsPacketSize,
    MinUsefulCols_ =
        ((int)QuarterTraits::LhsPacketSize < (int)HalfTraits::LhsPacketSize)
            ? (int)QuarterTraits::LhsPacketSize
            : (((int)HalfTraits::LhsPacketSize < (int)Traits::LhsPacketSize) ? (int)HalfTraits::LhsPacketSize
                                                                             : (int)Traits::LhsPacketSize),
    HasSubPackets_ = (int)MinUsefulCols_ < (int)LhsPacketSize_,
    UseSegment_ = gemv_use_packet_segment<LhsPacket, RhsPacket, ResPacket>::value &&
                  gemv_mapper_is_contiguous<LhsMapper, RowMajor>::value &&
                  gemv_mapper_is_contiguous<RhsMapper, ColMajor>::value,
    // With segments, one masked full packet per row beats a half packet followed by two or more scalar columns.
    SmallColsEnd_ = UseSegment_ ? (int)HalfTraits::LhsPacketSize + 2 : (int)LhsPacketSize_
  };
  EIGEN_IF_CONSTEXPR (HasSubPackets_) {
    if (cols >= MinUsefulCols_) {
      if (cols < SmallColsEnd_ && cols < LhsPacketSize_) {
        run_small_cols(rows, cols, alhs, rhs, res, resIncr, alpha, overwrite);
        return;
      }
    }
  }

  // The following copy tells the compiler that lhs's attributes are not modified outside this function
  // This helps GCC to generate proper code.
  LhsMapper lhs(alhs);

  eigen_internal_assert(rhs.stride() == 1);
  conj_helper<LhsScalar, RhsScalar, ConjugateLhs, ConjugateRhs> cj;
  conj_helper<LhsPacket, RhsPacket, ConjugateLhs, ConjugateRhs> pcj;
  conj_helper<LhsPacketHalf, RhsPacketHalf, ConjugateLhs, ConjugateRhs> pcj_half;
  conj_helper<LhsPacketQuarter, RhsPacketQuarter, ConjugateLhs, ConjugateRhs> pcj_quarter;

  // Disable the 8-row inner unroll once a single column slice no longer fits in L1; with very
  // large LHS strides each unrolled iteration evicts the previously-loaded rows from cache.
  std::ptrdiff_t l1, l2, l3;
  manage_caching_sizes(GetAction, &l1, &l2, &l3);
  const Index n8 = lhs.stride() * Index(sizeof(LhsScalar)) > Index(l1) ? 0 : rows - 7;
  const Index n4 = rows - 3;
  const Index n2 = rows - 1;

  // LhsAlignment stays Unaligned; enabling aligned reads would require
  // propagating the Mapper's Alignment through the run() template, and on
  // modern x86 aligned/unaligned packet loads are equivalent anyway.
  enum {
    LhsAlignment = Unaligned,
    ResPacketSize = Traits::ResPacketSize,
    ResPacketSizeHalf = HalfTraits::ResPacketSize,
    ResPacketSizeQuarter = QuarterTraits::ResPacketSize,
    LhsPacketSize = Traits::LhsPacketSize,
    LhsPacketSizeHalf = HalfTraits::LhsPacketSize,
    LhsPacketSizeQuarter = QuarterTraits::LhsPacketSize,
    HasHalf = (int)ResPacketSizeHalf < (int)ResPacketSize,
    HasQuarter = (int)ResPacketSizeQuarter < (int)ResPacketSizeHalf,
    UseSegment = UseSegment_
  };

  using UnsignedIndex = std::make_unsigned_t<Index>;
  const Index fullColBlockEnd = LhsPacketSize * (UnsignedIndex(cols) / LhsPacketSize);
  const Index halfColBlockEnd = LhsPacketSizeHalf * (UnsignedIndex(cols) / LhsPacketSizeHalf);
  const Index quarterColBlockEnd = LhsPacketSizeQuarter * (UnsignedIndex(cols) / LhsPacketSizeQuarter);
  // With segments, the last cols - fullColBlockEnd < LhsPacketSize columns take one masked packet per row and the
  // scalar column loops below are empty.
  const Index segmentCount = cols - fullColBlockEnd;
  const Index scalarColStart = UseSegment ? cols : fullColBlockEnd;
  using LhsSegmentLoader = gemv_segment_loader<LhsPacket, RowMajor, LhsMapper>;
  using RhsSegmentLoader = gemv_segment_loader<RhsPacket, ColMajor, RhsMapper>;

  Index i = 0;
  for (; i < n8; i += 8) {
    ResPacket c0 = pzero(ResPacket{}), c1 = pzero(ResPacket{}), c2 = pzero(ResPacket{}), c3 = pzero(ResPacket{}),
              c4 = pzero(ResPacket{}), c5 = pzero(ResPacket{}), c6 = pzero(ResPacket{}), c7 = pzero(ResPacket{});

    for (Index j = 0; j < fullColBlockEnd; j += LhsPacketSize) {
      RhsPacket b0 = gemv_packet_loader<RhsPacket, LhsPacket, ColMajor, Unaligned>::run(rhs, j, 0);

      c0 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 0, j), b0, c0);
      c1 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 1, j), b0, c1);
      c2 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 2, j), b0, c2);
      c3 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 3, j), b0, c3);
      c4 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 4, j), b0, c4);
      c5 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 5, j), b0, c5);
      c6 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 6, j), b0, c6);
      c7 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 7, j), b0, c7);
    }
    if (UseSegment && segmentCount > 0) {
      RhsPacket b0 = RhsSegmentLoader::run(rhs, fullColBlockEnd, 0, segmentCount);
      c0 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 0, fullColBlockEnd, segmentCount), b0, c0);
      c1 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 1, fullColBlockEnd, segmentCount), b0, c1);
      c2 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 2, fullColBlockEnd, segmentCount), b0, c2);
      c3 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 3, fullColBlockEnd, segmentCount), b0, c3);
      c4 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 4, fullColBlockEnd, segmentCount), b0, c4);
      c5 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 5, fullColBlockEnd, segmentCount), b0, c5);
      c6 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 6, fullColBlockEnd, segmentCount), b0, c6);
      c7 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 7, fullColBlockEnd, segmentCount), b0, c7);
    }
    ResScalar cc0 = predux(c0);
    ResScalar cc1 = predux(c1);
    ResScalar cc2 = predux(c2);
    ResScalar cc3 = predux(c3);
    ResScalar cc4 = predux(c4);
    ResScalar cc5 = predux(c5);
    ResScalar cc6 = predux(c6);
    ResScalar cc7 = predux(c7);

    for (Index j = scalarColStart; j < cols; ++j) {
      RhsScalar b0 = rhs(j, 0);

      cc0 += cj.pmul(lhs(i + 0, j), b0);
      cc1 += cj.pmul(lhs(i + 1, j), b0);
      cc2 += cj.pmul(lhs(i + 2, j), b0);
      cc3 += cj.pmul(lhs(i + 3, j), b0);
      cc4 += cj.pmul(lhs(i + 4, j), b0);
      cc5 += cj.pmul(lhs(i + 5, j), b0);
      cc6 += cj.pmul(lhs(i + 6, j), b0);
      cc7 += cj.pmul(lhs(i + 7, j), b0);
    }
    gemv_store_scalars<CanOverwrite>(overwrite, res, resIncr, i, alpha, cc0, cc1, cc2, cc3, cc4, cc5, cc6, cc7);
  }
  for (; i < n4; i += 4) {
    ResPacket c0 = pzero(ResPacket{}), c1 = pzero(ResPacket{}), c2 = pzero(ResPacket{}), c3 = pzero(ResPacket{});

    for (Index j = 0; j < fullColBlockEnd; j += LhsPacketSize) {
      RhsPacket b0 = gemv_packet_loader<RhsPacket, LhsPacket, ColMajor, Unaligned>::run(rhs, j, 0);

      c0 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 0, j), b0, c0);
      c1 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 1, j), b0, c1);
      c2 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 2, j), b0, c2);
      c3 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 3, j), b0, c3);
    }
    if (UseSegment && segmentCount > 0) {
      RhsPacket b0 = RhsSegmentLoader::run(rhs, fullColBlockEnd, 0, segmentCount);
      c0 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 0, fullColBlockEnd, segmentCount), b0, c0);
      c1 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 1, fullColBlockEnd, segmentCount), b0, c1);
      c2 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 2, fullColBlockEnd, segmentCount), b0, c2);
      c3 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 3, fullColBlockEnd, segmentCount), b0, c3);
    }
    ResScalar cc0 = predux(c0);
    ResScalar cc1 = predux(c1);
    ResScalar cc2 = predux(c2);
    ResScalar cc3 = predux(c3);

    for (Index j = scalarColStart; j < cols; ++j) {
      RhsScalar b0 = rhs(j, 0);

      cc0 += cj.pmul(lhs(i + 0, j), b0);
      cc1 += cj.pmul(lhs(i + 1, j), b0);
      cc2 += cj.pmul(lhs(i + 2, j), b0);
      cc3 += cj.pmul(lhs(i + 3, j), b0);
    }
    gemv_store_scalars<CanOverwrite>(overwrite, res, resIncr, i, alpha, cc0, cc1, cc2, cc3);
  }
  for (; i < n2; i += 2) {
    ResPacket c0 = pzero(ResPacket{}), c1 = pzero(ResPacket{});

    for (Index j = 0; j < fullColBlockEnd; j += LhsPacketSize) {
      RhsPacket b0 = gemv_packet_loader<RhsPacket, LhsPacket, ColMajor, Unaligned>::run(rhs, j, 0);

      c0 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 0, j), b0, c0);
      c1 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i + 1, j), b0, c1);
    }
    if (UseSegment && segmentCount > 0) {
      RhsPacket b0 = RhsSegmentLoader::run(rhs, fullColBlockEnd, 0, segmentCount);
      c0 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 0, fullColBlockEnd, segmentCount), b0, c0);
      c1 = pcj.pmadd(LhsSegmentLoader::run(lhs, i + 1, fullColBlockEnd, segmentCount), b0, c1);
    }
    ResScalar cc0 = predux(c0);
    ResScalar cc1 = predux(c1);

    for (Index j = scalarColStart; j < cols; ++j) {
      RhsScalar b0 = rhs(j, 0);

      cc0 += cj.pmul(lhs(i + 0, j), b0);
      cc1 += cj.pmul(lhs(i + 1, j), b0);
    }
    gemv_store_scalars<CanOverwrite>(overwrite, res, resIncr, i, alpha, cc0, cc1);
  }
  for (; i < rows; ++i) {
    ResPacket c0 = pzero(ResPacket{});
    ResPacketHalf c0_h = pzero(ResPacketHalf{});
    ResPacketQuarter c0_q = pzero(ResPacketQuarter{});

    for (Index j = 0; j < fullColBlockEnd; j += LhsPacketSize) {
      RhsPacket b0 = gemv_packet_loader<RhsPacket, LhsPacket, ColMajor, Unaligned>::run(rhs, j, 0);
      c0 = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsPacket, RowMajor, LhsAlignment>::run(lhs, i, j), b0, c0);
    }
    if (UseSegment && segmentCount > 0) {
      RhsPacket b0 = RhsSegmentLoader::run(rhs, fullColBlockEnd, 0, segmentCount);
      c0 = pcj.pmadd(LhsSegmentLoader::run(lhs, i, fullColBlockEnd, segmentCount), b0, c0);
    }
    ResScalar cc0 = predux(c0);
    EIGEN_IF_CONSTEXPR (HasHalf && !UseSegment) {
      for (Index j = fullColBlockEnd; j < halfColBlockEnd; j += LhsPacketSizeHalf) {
        RhsPacketHalf b0 = gemv_packet_loader<RhsPacketHalf, LhsPacketHalf, ColMajor, Unaligned>::run(rhs, j, 0);
        c0_h = pcj_half.pmadd(gemv_packet_loader<LhsPacketHalf, RhsPacketHalf, RowMajor, LhsAlignment>::run(lhs, i, j),
                              b0, c0_h);
      }
      cc0 += predux(c0_h);
    }
    EIGEN_IF_CONSTEXPR (HasQuarter && !UseSegment) {
      for (Index j = halfColBlockEnd; j < quarterColBlockEnd; j += LhsPacketSizeQuarter) {
        RhsPacketQuarter b0 =
            gemv_packet_loader<RhsPacketQuarter, LhsPacketQuarter, ColMajor, Unaligned>::run(rhs, j, 0);
        c0_q = pcj_quarter.pmadd(
            gemv_packet_loader<LhsPacketQuarter, RhsPacketQuarter, RowMajor, LhsAlignment>::run(lhs, i, j), b0, c0_q);
      }
      cc0 += predux(c0_q);
    }
    for (Index j = UseSegment ? cols : quarterColBlockEnd; j < cols; ++j) {
      cc0 += cj.pmul(lhs(i, j), rhs(j, 0));
    }
    gemv_store_scalar<CanOverwrite>(overwrite, res[i * resIncr], alpha, cc0);
  }
}

// Integer-sequence helper for process_rows_small_cols.
template <int N>
struct gemv_small_cols_unroller {
  template <typename LhsPacket, typename AccPacket, int Alignment, typename RhsType, typename ConjHelper,
            typename LhsMapper, typename Index, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void madd_impl(std::integer_sequence<int, K...>, AccPacket* acc,
                                                              const LhsMapper& lhs, Index i, Index j, const RhsType& b0,
                                                              ConjHelper& pcj) {
    int unused[] = {
        0, ((acc[K] = pcj.pmadd(gemv_packet_loader<LhsPacket, RhsType, RowMajor, Alignment>::run(lhs, i + K, j), b0,
                                acc[K])),
            0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename LhsPacket, typename AccPacket, int Alignment, typename RhsType, typename ConjHelper,
            typename LhsMapper, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void madd(AccPacket* acc, const LhsMapper& lhs, Index i, Index j,
                                                         const RhsType& b0, ConjHelper& pcj) {
    madd_impl<LhsPacket, AccPacket, Alignment>(std::make_integer_sequence<int, N>{}, acc, lhs, i, j, b0, pcj);
  }

  template <typename ResScalar, typename RhsScalar, typename ConjHelper, typename LhsMapper, typename Index, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void scalar_madd_impl(std::integer_sequence<int, K...>, ResScalar* cc,
                                                                     const LhsMapper& lhs, Index i, Index j,
                                                                     const RhsScalar& b0, ConjHelper& cj) {
    int unused[] = {0, ((cc[K] += cj.pmul(lhs(i + K, j), b0)), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename ResScalar, typename RhsScalar, typename ConjHelper, typename LhsMapper, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void scalar_madd(ResScalar* cc, const LhsMapper& lhs, Index i, Index j,
                                                                const RhsScalar& b0, ConjHelper& cj) {
    scalar_madd_impl(std::make_integer_sequence<int, N>{}, cc, lhs, i, j, b0, cj);
  }

  template <typename Scalar, typename Packet, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void predux_accum_impl(std::integer_sequence<int, K...>, Scalar* cc,
                                                                      const Packet* acc) {
    int unused[] = {0, ((cc[K] += predux(acc[K])), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename Scalar, typename Packet>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void predux_accum(Scalar* cc, const Packet* acc) {
    predux_accum_impl(std::make_integer_sequence<int, N>{}, cc, acc);
  }

  template <typename Packet, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void init_zero_impl(std::integer_sequence<int, K...>, Packet* acc) {
    int unused[] = {0, ((acc[K] = pzero(Packet{})), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <typename Packet>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void init_zero(Packet* acc) {
    init_zero_impl(std::make_integer_sequence<int, N>{}, acc);
  }

  template <bool CanOverwrite, typename Scalar, typename Index, int... K>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void write_result_impl(std::integer_sequence<int, K...>, Scalar* res,
                                                                      Index resIncr, Index i, Scalar alpha,
                                                                      const Scalar* cc, bool overwrite) {
    int unused[] = {0, (gemv_store_scalar<CanOverwrite>(overwrite, res[(i + K) * resIncr], alpha, cc[K]), 0)...};
    EIGEN_UNUSED_VARIABLE(unused);
  }

  template <bool CanOverwrite, typename Scalar, typename Index>
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE void write_result(Scalar* res, Index resIncr, Index i, Scalar alpha,
                                                                 const Scalar* cc, bool overwrite) {
    if (overwrite) {
      write_result_impl<CanOverwrite>(std::make_integer_sequence<int, N>{}, res, resIncr, i, alpha, cc, true);
    } else {
      write_result_impl<CanOverwrite>(std::make_integer_sequence<int, N>{}, res, resIncr, i, alpha, cc, false);
    }
  }
};

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
template <int N>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void
general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
                              Version>::process_rows_small_cols(Index i, Index cols, const LhsMapper& lhs,
                                                                const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                                ResScalar alpha, Index halfColBlockEnd,
                                                                Index quarterColBlockEnd, bool overwrite) {
  conj_helper<LhsScalar, RhsScalar, ConjugateLhs, ConjugateRhs> cj;
  conj_helper<LhsPacketHalf, RhsPacketHalf, ConjugateLhs, ConjugateRhs> pcj_half;
  conj_helper<LhsPacketQuarter, RhsPacketQuarter, ConjugateLhs, ConjugateRhs> pcj_quarter;

  enum {
    LhsAlignment = Unaligned,
    ResPacketSizeHalf = HalfTraits::ResPacketSize,
    ResPacketSizeQuarter = QuarterTraits::ResPacketSize,
    LhsPacketSizeHalf = HalfTraits::LhsPacketSize,
    LhsPacketSizeQuarter = QuarterTraits::LhsPacketSize,
    HasHalf = (int)ResPacketSizeHalf < (int)Traits::ResPacketSize,
    HasQuarter = (int)ResPacketSizeQuarter < (int)ResPacketSizeHalf
  };

  using Unroll = gemv_small_cols_unroller<N>;

  ResScalar cc[N] = {};
  EIGEN_IF_CONSTEXPR (HasHalf) {
    ResPacketHalf h[N];
    Unroll::init_zero(h);
    for (Index j = 0; j < halfColBlockEnd; j += LhsPacketSizeHalf) {
      RhsPacketHalf b0 = gemv_packet_loader<RhsPacketHalf, LhsPacketHalf, ColMajor, Unaligned>::run(rhs, j, 0);
      Unroll::template madd<LhsPacketHalf, ResPacketHalf, LhsAlignment>(h, lhs, i, j, b0, pcj_half);
    }
    Unroll::predux_accum(cc, h);
  }
  EIGEN_IF_CONSTEXPR (HasQuarter) {
    ResPacketQuarter q[N];
    Unroll::init_zero(q);
    for (Index j = halfColBlockEnd; j < quarterColBlockEnd; j += LhsPacketSizeQuarter) {
      RhsPacketQuarter b0 = gemv_packet_loader<RhsPacketQuarter, LhsPacketQuarter, ColMajor, Unaligned>::run(rhs, j, 0);
      Unroll::template madd<LhsPacketQuarter, ResPacketQuarter, LhsAlignment>(q, lhs, i, j, b0, pcj_quarter);
    }
    Unroll::predux_accum(cc, q);
  }
  for (Index j = quarterColBlockEnd; j < cols; ++j) {
    RhsScalar b0 = rhs(j, 0);
    Unroll::scalar_madd(cc, lhs, i, j, b0, cj);
  }
  Unroll::template write_result<CanOverwrite>(res, resIncr, i, alpha, cc, overwrite);
}

template <typename Index, typename LhsScalar, typename LhsMapper, bool ConjugateLhs, typename RhsScalar,
          typename RhsMapper, bool ConjugateRhs, int Version>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void
general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, ConjugateLhs, RhsScalar, RhsMapper, ConjugateRhs,
                              Version>::run_small_cols(Index rows, Index cols, const LhsMapper& alhs,
                                                       const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                       ResScalar alpha, bool overwrite) {
  LhsMapper lhs(alhs);
  eigen_internal_assert(rhs.stride() == 1);

  enum {
    LhsPacketSizeHalf = HalfTraits::LhsPacketSize,
    LhsPacketSizeQuarter = QuarterTraits::LhsPacketSize,
  };

  using UnsignedIndex = std::make_unsigned_t<Index>;
  const Index halfColBlockEnd = LhsPacketSizeHalf * (UnsignedIndex(cols) / LhsPacketSizeHalf);
  const Index quarterColBlockEnd = LhsPacketSizeQuarter * (UnsignedIndex(cols) / LhsPacketSizeQuarter);

  // Disable the 8-row inner unroll once a single column slice no longer fits in L1; with very
  // large LHS strides each unrolled iteration evicts the previously-loaded rows from cache.
  std::ptrdiff_t l1, l2, l3;
  manage_caching_sizes(GetAction, &l1, &l2, &l3);
  const Index n8 = lhs.stride() * Index(sizeof(LhsScalar)) > Index(l1) ? 0 : rows - 7;
  const Index n4 = rows - 3;
  const Index n2 = rows - 1;

  Index i = 0;
  for (; i < n8; i += 8) {
    process_rows_small_cols<8>(i, cols, lhs, rhs, res, resIncr, alpha, halfColBlockEnd, quarterColBlockEnd, overwrite);
  }
  // Process remaining groups of 4 rows in case n8 was 0.
  for (; i < n4; i += 4) {
    process_rows_small_cols<4>(i, cols, lhs, rhs, res, resIncr, alpha, halfColBlockEnd, quarterColBlockEnd, overwrite);
  }
  if (i < n2) {
    process_rows_small_cols<2>(i, cols, lhs, rhs, res, resIncr, alpha, halfColBlockEnd, quarterColBlockEnd, overwrite);
    i += 2;
  }
  if (i < rows) {
    process_rows_small_cols<1>(i, cols, lhs, rhs, res, resIncr, alpha, halfColBlockEnd, quarterColBlockEnd, overwrite);
  }
}

}  // end namespace internal

}  // end namespace Eigen

#if EIGEN_COMP_MSVC
#pragma warning(pop)
#endif

#endif  // EIGEN_GENERAL_MATRIX_VECTOR_H
