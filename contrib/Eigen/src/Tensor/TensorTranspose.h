// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_TENSOR_TRANSPOSE_H
#define EIGEN_TENSOR_TENSOR_TRANSPOSE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Host-CPU device gate for the raw-buffer TensorShufflingOp fast path.
template <typename Device>
struct is_cpu_shuffle_device : std::false_type {};

template <>
struct is_cpu_shuffle_device<DefaultDevice> : std::true_type {};

#if !defined(EIGEN_GPU_COMPILE_PHASE) && !defined(__SYCL_DEVICE_ONLY__)

inline bool transpose_buffers_overlap(const void* a, const void* b, size_t bytes) {
  if (bytes == 0) return false;
  const char* pa = static_cast<const char*>(a);
  const char* pb = static_cast<const char*>(b);
  std::less<const char*> ptr_lt;
  return ptr_lt(pa, pb + bytes) && ptr_lt(pb, pa + bytes);
}

template <typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_copy_contiguous(Scalar* dst, const Scalar* src, Index count) {
  EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
    if (count > 0) {
      std::memcpy(static_cast<void*>(dst), static_cast<const void*>(src), static_cast<size_t>(count) * sizeof(Scalar));
    }
  } else {
    for (Index i = 0; i < count; ++i) {
      dst[i] = src[i];
    }
  }
}

// Canonicalized representation of an N-D tensor permutation in RowMajor order.
// Size-1 dimensions are dropped and adjacent dimensions with consecutive
// permutation indices are coalesced into single dimensions. Any remaining
// non-trivial permutation reduces to a 2D transpose over (dst_cols, src_cols)
// blocks of `word_elems` contiguous scalars inside optional outer loops.
template <int NumDims, typename Index>
struct TensorTransposePlan {
  static constexpr int kMaxDims = NumDims > 0 ? NumDims : 1;

  enum class Kind { kEmpty, kScalar, kContiguous1D, kTranspose2D };

  struct OuterAxis {
    Index dim = 1;
    Index in_stride = 0;
    Index out_stride = 0;
  };

  Kind kind = Kind::kEmpty;
  Index total_size = 0;

  // For kTranspose2D: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
  // where each element is `word_elems` contiguous scalars.
  Index word_elems = 1;
  Index dst_cols = 0;
  Index src_cols = 0;
  Index src_row_stride = 0;
  Index dst_row_stride = 0;

  // Output axes strictly outer to src_cols's output axis (contiguous output slabs).
  int num_above_b = 0;
  Index total_above_b = 1;
  array<OuterAxis, kMaxDims> above_b;

  // Output axes between src_cols's output axis and the innermost output axis.
  int num_below_b = 0;
  Index total_below_b = 1;
  array<OuterAxis, kMaxDims> below_b;

  template <typename InDimensions>
  void build(const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout) {
    buildImpl(in_dims, shuffle, layout, bool_constant<(NumDims > 0)>());
  }

 private:
  template <typename InDimensions>
  void buildImpl(const InDimensions&, const array<int, NumDims>&, int, std::false_type) {
    kind = Kind::kScalar;
    total_size = 1;
  }

  template <typename InDimensions>
  void buildImpl(const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout, std::true_type) {
    // Normalize to RowMajor dimension/permutation order.
    array<Index, kMaxDims> rm_dims;
    array<int, kMaxDims> rm_perm;
    for (int i = 0; i < NumDims; ++i) {
      if (layout == static_cast<int>(RowMajor)) {
        rm_dims[i] = in_dims[i];
        rm_perm[i] = shuffle[i];
      } else {
        rm_dims[i] = in_dims[kMaxDims - 1 - i];
        rm_perm[i] = (kMaxDims - 1) - shuffle[kMaxDims - 1 - i];
      }
      if (rm_dims[i] == 0) {
        kind = Kind::kEmpty;
        total_size = 0;
        return;
      }
    }

    // Drop size-1 dimensions while preserving relative input axis order.
    array<int, kMaxDims> in_remap;
    in_remap.fill(-1);
    array<Index, kMaxDims> compact_dims;
    int num_compact = 0;
    for (int i = 0; i < kMaxDims; ++i) {
      if (rm_dims[i] > 1) {
        in_remap[i] = num_compact;
        compact_dims[num_compact++] = rm_dims[i];
      }
    }
    if (num_compact == 0) {
      kind = Kind::kScalar;
      total_size = 1;
      return;
    }

    array<int, kMaxDims> compact_perm;
    int p_idx = 0;
    for (int i = 0; i < kMaxDims; ++i) {
      const int mapped = in_remap[rm_perm[i]];
      if (mapped >= 0) {
        compact_perm[p_idx++] = mapped;
      }
    }

    // Coalesce adjacent output axes whose input axes are consecutive.
    array<Index, kMaxDims> group_dims;
    array<int, kMaxDims> group_in_start;
    int rank = 0;
    group_in_start[0] = compact_perm[0];
    group_dims[0] = compact_dims[compact_perm[0]];
    for (int i = 1; i < num_compact; ++i) {
      if (compact_perm[i] == compact_perm[i - 1] + 1) {
        group_dims[rank] *= compact_dims[compact_perm[i]];
      } else {
        ++rank;
        group_in_start[rank] = compact_perm[i];
        group_dims[rank] = compact_dims[compact_perm[i]];
      }
    }
    ++rank;

    if (rank == 1) {
      kind = Kind::kContiguous1D;
      total_size = group_dims[0];
      return;
    }

    // Re-index coalesced groups into dense input order [0 .. rank - 1].
    array<int, kMaxDims> sorted_pos;
    for (int i = 0; i < rank; ++i) sorted_pos[i] = i;
    for (int i = 1; i < rank; ++i) {
      int key = sorted_pos[i];
      int j = i - 1;
      while (j >= 0 && group_in_start[sorted_pos[j]] > group_in_start[key]) {
        sorted_pos[j + 1] = sorted_pos[j];
        --j;
      }
      sorted_pos[j + 1] = key;
    }

    array<Index, kMaxDims> dims;
    array<int, kMaxDims> perm;
    for (int in_ax = 0; in_ax < rank; ++in_ax) {
      const int out_ax = sorted_pos[in_ax];
      dims[in_ax] = group_dims[out_ax];
      perm[out_ax] = in_ax;
    }

    array<Index, kMaxDims> in_strides;
    array<Index, kMaxDims> out_strides;
    in_strides[rank - 1] = 1;
    out_strides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i) {
      in_strides[i] = in_strides[i + 1] * dims[i + 1];
      out_strides[i] = out_strides[i + 1] * dims[perm[i + 1]];
    }
    total_size = in_strides[0] * dims[0];

    // If the innermost coalesced dimension is unshuffled, treat it as an atomic
    // word of `word_elems` contiguous scalars and transpose the remaining dims.
    int eff_rank = rank;
    word_elems = 1;
    if (perm[rank - 1] == rank - 1) {
      word_elems = dims[rank - 1];
      eff_rank = rank - 1;
    }

    kind = Kind::kTranspose2D;
    const int a_in_axis = perm[eff_rank - 1];
    dst_cols = dims[a_in_axis];
    src_row_stride = in_strides[a_in_axis];

    int b_out_axis = -1;
    for (int i = 0; i < eff_rank - 1; ++i) {
      if (perm[i] == eff_rank - 1) {
        b_out_axis = i;
        break;
      }
    }
    src_cols = dims[eff_rank - 1];
    dst_row_stride = out_strides[b_out_axis];

    num_above_b = 0;
    total_above_b = 1;
    for (int i = 0; i < b_out_axis; ++i) {
      above_b[num_above_b].dim = dims[perm[i]];
      above_b[num_above_b].in_stride = in_strides[perm[i]];
      above_b[num_above_b].out_stride = out_strides[i];
      total_above_b *= above_b[num_above_b].dim;
      ++num_above_b;
    }

    num_below_b = 0;
    total_below_b = 1;
    for (int i = b_out_axis + 1; i < eff_rank - 1; ++i) {
      below_b[num_below_b].dim = dims[perm[i]];
      below_b[num_below_b].in_stride = in_strides[perm[i]];
      below_b[num_below_b].out_stride = out_strides[i];
      total_below_b *= below_b[num_below_b].dim;
      ++num_below_b;
    }
  }
};

// Small-channel interleave: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
// for fixed small `K = dst_cols` in {2, 3, 4}.
template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_interleave_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                   Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index src_cols) {
  if (dst_row_stride == K) {
    const Scalar* r0 = src;
    const Scalar* r1 = src + src_row_stride;
    const Scalar* r2 = (K >= 3) ? src + 2 * src_row_stride : nullptr;
    const Scalar* r3 = (K >= 4) ? src + 3 * src_row_stride : nullptr;
    for (Index c = 0; c < src_cols; ++c) {
      dst[K * c + 0] = r0[c];
      dst[K * c + 1] = r1[c];
      EIGEN_IF_CONSTEXPR (K >= 3) dst[K * c + 2] = r2[c];
      EIGEN_IF_CONSTEXPR (K >= 4) dst[K * c + 3] = r3[c];
    }
  } else {
    const Scalar* r0 = src;
    const Scalar* r1 = src + src_row_stride;
    const Scalar* r2 = (K >= 3) ? src + 2 * src_row_stride : nullptr;
    const Scalar* r3 = (K >= 4) ? src + 3 * src_row_stride : nullptr;
    for (Index c = 0; c < src_cols; ++c) {
      Scalar* out = dst + c * dst_row_stride;
      out[0] = r0[c];
      out[1] = r1[c];
      EIGEN_IF_CONSTEXPR (K >= 3) out[2] = r2[c];
      EIGEN_IF_CONSTEXPR (K >= 4) out[3] = r3[c];
    }
  }
}

// Small-channel deinterleave: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
// for fixed small `K = src_cols` in {2, 3, 4}.
template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_deinterleave_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                     Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index dst_cols) {
  Scalar* d0 = dst;
  Scalar* d1 = dst + dst_row_stride;
  Scalar* d2 = (K >= 3) ? dst + 2 * dst_row_stride : nullptr;
  Scalar* d3 = (K >= 4) ? dst + 3 * dst_row_stride : nullptr;
  if (src_row_stride == K) {
    for (Index r = 0; r < dst_cols; ++r) {
      const Scalar* in = src + r * K;
      d0[r] = in[0];
      d1[r] = in[1];
      EIGEN_IF_CONSTEXPR (K >= 3) d2[r] = in[2];
      EIGEN_IF_CONSTEXPR (K >= 4) d3[r] = in[3];
    }
  } else {
    for (Index r = 0; r < dst_cols; ++r) {
      const Scalar* in = src + r * src_row_stride;
      d0[r] = in[0];
      d1[r] = in[1];
      EIGEN_IF_CONSTEXPR (K >= 3) d2[r] = in[2];
      EIGEN_IF_CONSTEXPR (K >= 4) d3[r] = in[3];
    }
  }
}

// Blocked scalar transpose fallback for non-trivially-copyable or unusual-size scalars.
template <typename Scalar, typename Index>
void transpose_2d_blocked_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                                 Index dst_row_stride, Index dst_cols, Index src_cols) {
  constexpr int kTile = 8;
  for (Index r0 = 0; r0 < dst_cols; r0 += kTile) {
    const Index r1 = numext::mini(r0 + kTile, dst_cols);
    for (Index c0 = 0; c0 < src_cols; c0 += kTile) {
      const Index c1 = numext::mini(c0 + kTile, src_cols);
      for (Index r = r0; r < r1; ++r) {
        const Scalar* srow = src + r * src_row_stride;
        for (Index c = c0; c < c1; ++c) {
          dst[c * dst_row_stride + r] = srow[c];
        }
      }
    }
  }
}

template <typename Index>
EIGEN_STRONG_INLINE int transpose_rows_per_cache_set(Index stride_bytes, int num_rows, size_t set_period) {
  if (stride_bytes < 64) return 1;
  const size_t u = static_cast<size_t>(stride_bytes);
  size_t pow2 = u & (~u + 1);
  if (pow2 > set_period) pow2 = set_period;
  if (pow2 < 64) return 1;
  const int distinct_sets = static_cast<int>(set_period / pow2);
  return (num_rows + distinct_sets - 1) / distinct_sets;
}

template <typename Index>
EIGEN_STRONG_INLINE int transpose_rows_per_l1_set(Index stride_bytes, int num_rows) {
  return transpose_rows_per_cache_set(stride_bytes, num_rows, 4096);
}

template <int ElemBytes, typename Index>
void transpose_2d_bytes_scalar(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst, Index d_stride,
                               Index R, Index C) {
  for (Index r = 0; r < R; ++r) {
    const char* srow = src + r * s_stride;
    for (Index c = 0; c < C; ++c) {
      std::memcpy(dst + c * d_stride + r * ElemBytes, srow + c * ElemBytes, static_cast<size_t>(ElemBytes));
    }
  }
}

template <int ElemBytes, typename Index>
EIGEN_STRONG_INLINE void transpose_2d_8x8_staged(const char* EIGEN_RESTRICT src, Index s_stride,
                                                 char* EIGEN_RESTRICT dst, Index d_stride) {
  alignas(16) char tile[8][8][ElemBytes];
  for (int r = 0; r < 8; ++r) {
    const char* srow = src + r * s_stride;
    for (int c = 0; c < 8; ++c) std::memcpy(tile[c][r], srow + c * ElemBytes, static_cast<size_t>(ElemBytes));
  }
  for (int c = 0; c < 8; ++c) {
    char* drow = dst + c * d_stride;
    for (int r = 0; r < 8; ++r) std::memcpy(drow + r * ElemBytes, tile[c][r], static_cast<size_t>(ElemBytes));
  }
}

template <int ElemBytes, typename Index>
EIGEN_STRONG_INLINE void transpose_16b_4x4(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst,
                                           Index d_stride) {
  alignas(16) char v[4][4][ElemBytes];
  for (int r = 0; r < 4; ++r) {
    const char* srow = src + r * s_stride;
    for (int c = 0; c < 4; ++c) std::memcpy(v[c][r], srow + c * ElemBytes, static_cast<size_t>(ElemBytes));
  }
  for (int c = 0; c < 4; ++c) {
    char* drow = dst + c * d_stride;
    for (int r = 0; r < 4; ++r) std::memcpy(drow + r * ElemBytes, v[c][r], static_cast<size_t>(ElemBytes));
  }
}

#if !defined(EIGEN_DONT_VECTORIZE)

// Width-erased PacketBlock microkernel using Eigen PacketMath::ptranspose.
template <typename Packet, typename Index>
EIGEN_STRONG_INLINE void transpose_packet_block(const char* EIGEN_RESTRICT src, Index s_stride,
                                                char* EIGEN_RESTRICT dst, Index d_stride) {
  constexpr int N = unpacket_traits<Packet>::size;
  using PktScalar = typename unpacket_traits<Packet>::type;
  PacketBlock<Packet, N> pb;
  for (int i = 0; i < N; ++i) {
    pb.packet[i] = ploadu<Packet>(static_cast<const PktScalar*>(static_cast<const void*>(src + i * s_stride)));
  }
  ptranspose(pb);
  for (int i = 0; i < N; ++i) {
    pstoreu(static_cast<PktScalar*>(static_cast<void*>(dst + i * d_stride)), pb.packet[i]);
  }
}

#if defined(EIGEN_VECTORIZE_SSE2)
template <typename Index>
EIGEN_STRONG_INLINE void transpose_1b_8x8_sse2(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst,
                                               Index d_stride) {
  __m128i r[8];
  for (int i = 0; i < 8; ++i) r[i] = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i * s_stride));
  __m128i u[4];
  for (int i = 0; i < 4; ++i) u[i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
  __m128i q[4] = {_mm_unpacklo_epi16(u[0], u[1]), _mm_unpackhi_epi16(u[0], u[1]), _mm_unpacklo_epi16(u[2], u[3]),
                  _mm_unpackhi_epi16(u[2], u[3])};
  for (int i = 0; i < 2; ++i) {
    __m128i lo = _mm_unpacklo_epi32(q[i], q[i + 2]);
    __m128i hi = _mm_unpackhi_epi32(q[i], q[i + 2]);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (4 * i + 0) * d_stride), lo);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (4 * i + 1) * d_stride), _mm_unpackhi_epi64(lo, lo));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (4 * i + 2) * d_stride), hi);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (4 * i + 3) * d_stride), _mm_unpackhi_epi64(hi, hi));
  }
}

#if !defined(EIGEN_VECTORIZE_AVX)
template <typename Index>
EIGEN_STRONG_INLINE void transpose_2b_8x8_sse2(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst,
                                               Index d_stride) {
  __m128i r[8];
  for (int i = 0; i < 8; ++i) r[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * s_stride));
  __m128i t[8];
  for (int i = 0; i < 4; ++i) {
    t[2 * i] = _mm_unpacklo_epi16(r[2 * i], r[2 * i + 1]);
    t[2 * i + 1] = _mm_unpackhi_epi16(r[2 * i], r[2 * i + 1]);
  }
  __m128i u[8];
  for (int i = 0; i < 2; ++i) {
    for (int h = 0; h < 2; ++h) {
      u[4 * h + 2 * i] = _mm_unpacklo_epi32(t[4 * i + h], t[4 * i + 2 + h]);
      u[4 * h + 2 * i + 1] = _mm_unpackhi_epi32(t[4 * i + h], t[4 * i + 2 + h]);
    }
  }
  for (int i = 0; i < 4; ++i) {
    const int k = (i & 1) + 4 * (i >> 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (2 * i + 0) * d_stride), _mm_unpacklo_epi64(u[k], u[k + 2]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (2 * i + 1) * d_stride), _mm_unpackhi_epi64(u[k], u[k + 2]));
  }
}
#endif  // !EIGEN_VECTORIZE_AVX
#endif  // EIGEN_VECTORIZE_SSE2

#if defined(EIGEN_VECTORIZE_AVX2)
template <typename Index>
EIGEN_STRONG_INLINE void transpose_1b_8x32_avx2(const char* EIGEN_RESTRICT src, Index s_stride,
                                                char* EIGEN_RESTRICT dst, Index d_stride) {
  __m256i r[8];
  for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * s_stride));
  for (int half = 0; half < 2; ++half) {
    __m256i u[4];
    for (int i = 0; i < 4; ++i) {
      u[i] = half ? _mm256_unpackhi_epi8(r[2 * i], r[2 * i + 1]) : _mm256_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
    }
    __m256i q[4] = {_mm256_unpacklo_epi16(u[0], u[1]), _mm256_unpackhi_epi16(u[0], u[1]),
                    _mm256_unpacklo_epi16(u[2], u[3]), _mm256_unpackhi_epi16(u[2], u[3])};
    const Index c_base = half * 8;
    for (int i = 0; i < 4; ++i) {
      const __m256i d = (i & 1) ? _mm256_unpackhi_epi32(q[i >> 1], q[(i >> 1) + 2])
                                : _mm256_unpacklo_epi32(q[i >> 1], q[(i >> 1) + 2]);
      const __m128i lo = _mm256_castsi256_si128(d);
      const __m128i hi = _mm256_extracti128_si256(d, 1);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (c_base + 2 * i + 0) * d_stride), lo);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (c_base + 2 * i + 1) * d_stride), _mm_unpackhi_epi64(lo, lo));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (c_base + 16 + 2 * i + 0) * d_stride), hi);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + (c_base + 16 + 2 * i + 1) * d_stride),
                       _mm_unpackhi_epi64(hi, hi));
    }
  }
}

EIGEN_STRONG_INLINE void transpose_2b_8x8_lanes_avx2(__m256i r[8]) {
  __m256i t[8];
  for (int i = 0; i < 4; ++i) {
    t[2 * i] = _mm256_unpacklo_epi16(r[2 * i], r[2 * i + 1]);
    t[2 * i + 1] = _mm256_unpackhi_epi16(r[2 * i], r[2 * i + 1]);
  }
  __m256i u[8];
  for (int i = 0; i < 2; ++i) {
    for (int h = 0; h < 2; ++h) {
      u[4 * h + 2 * i] = _mm256_unpacklo_epi32(t[4 * i + h], t[4 * i + 2 + h]);
      u[4 * h + 2 * i + 1] = _mm256_unpackhi_epi32(t[4 * i + h], t[4 * i + 2 + h]);
    }
  }
  for (int i = 0; i < 4; ++i) {
    const int k = (i & 1) + 4 * (i >> 1);
    r[2 * i] = _mm256_unpacklo_epi64(u[k], u[k + 2]);
    r[2 * i + 1] = _mm256_unpackhi_epi64(u[k], u[k + 2]);
  }
}

template <typename Index>
EIGEN_STRONG_INLINE void transpose_2b_8x16_avx2(const char* EIGEN_RESTRICT src, Index s_stride,
                                                char* EIGEN_RESTRICT dst, Index d_stride) {
  __m256i r[8];
  for (int i = 0; i < 8; ++i) r[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i * s_stride));
  transpose_2b_8x8_lanes_avx2(r);
  for (int k = 0; k < 8; ++k) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k * d_stride), _mm256_castsi256_si128(r[k]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (k + 8) * d_stride), _mm256_extracti128_si256(r[k], 1));
  }
}

template <typename Index>
EIGEN_STRONG_INLINE void transpose_2b_16x8_avx2(const char* EIGEN_RESTRICT src, Index s_stride,
                                                char* EIGEN_RESTRICT dst, Index d_stride) {
  __m256i r[8];
  for (int i = 0; i < 8; ++i) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * s_stride));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (i + 8) * s_stride));
    r[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
  }
  transpose_2b_8x8_lanes_avx2(r);
  for (int k = 0; k < 8; ++k) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k * d_stride), r[k]);
}
#endif  // EIGEN_VECTORIZE_AVX2

#endif  // !EIGEN_DONT_VECTORIZE

// Cache-line macro-blocked 2D driver parameterized by microkernel dimensions (KR, KC).
template <int ElemBytes, Index KR, Index KC, typename Index, typename MicroKernel, typename TailFn>
void transpose_2d_bytes_tiled(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst, Index d_stride,
                              Index R, Index C, MicroKernel micro, TailFn tail) {
  const Index kCacheElems = numext::maxi<Index>(Index(1), static_cast<Index>(64 / ElemBytes));
  const Index mr_base = numext::maxi<Index>(KR, numext::div_ceil<Index>(kCacheElems, KR) * KR);
  const Index mc_base = numext::maxi<Index>(KC, numext::div_ceil<Index>(kCacheElems, KC) * KC);
  const Index r_full = (R / KR) * KR;
  const Index c_full = (C / KC) * KC;
  const bool src_l2_conflict = transpose_rows_per_cache_set(s_stride, static_cast<int>(mr_base), 32768) > 4;
  const bool dst_l2_conflict = transpose_rows_per_cache_set(d_stride, static_cast<int>(mc_base), 32768) > 4;

  auto run_tile = [&](Index r, Index c) {
    micro(src + r * s_stride + c * ElemBytes, s_stride, dst + c * d_stride + r * ElemBytes, d_stride);
  };

  if (s_stride >= d_stride && src_l2_conflict && !dst_l2_conflict) {
    const Index c_l2 =
        numext::maxi<Index>(KC, (static_cast<Index>(131072) / numext::maxi<Index>(Index(1), d_stride) / KC) * KC);
    for (Index c_blk = 0; c_blk < c_full; c_blk += c_l2) {
      const Index c_end = numext::mini(c_blk + c_l2, c_full);
      for (Index r = 0; r < r_full; r += KR)
        for (Index c = c_blk; c < c_end; c += KC) run_tile(r, c);
    }
  } else if (d_stride > s_stride && dst_l2_conflict && !src_l2_conflict) {
    const Index r_l2 =
        numext::maxi<Index>(KR, (static_cast<Index>(131072) / numext::maxi<Index>(Index(1), s_stride) / KR) * KR);
    for (Index r_blk = 0; r_blk < r_full; r_blk += r_l2) {
      const Index r_end = numext::mini(r_blk + r_l2, r_full);
      for (Index c = 0; c < c_full; c += KC)
        for (Index r = r_blk; r < r_end; r += KR) run_tile(r, c);
    }
  } else {
    const Index mr_blk = src_l2_conflict ? KR : mr_base;
    const Index mc_blk = dst_l2_conflict ? KC : mc_base;
    if (s_stride >= d_stride) {
      for (Index r0 = 0; r0 < r_full; r0 += mr_blk) {
        const Index r_end = numext::mini(r0 + mr_blk, r_full);
        for (Index c0 = 0; c0 < c_full; c0 += mc_blk) {
          const Index c_end = numext::mini(c0 + mc_blk, c_full);
          for (Index r = r0; r < r_end; r += KR)
            for (Index c = c0; c < c_end; c += KC) run_tile(r, c);
        }
      }
    } else {
      for (Index c0 = 0; c0 < c_full; c0 += mc_blk) {
        const Index c_end = numext::mini(c0 + mc_blk, c_full);
        for (Index r0 = 0; r0 < r_full; r0 += mr_blk) {
          const Index r_end = numext::mini(r0 + mr_blk, r_full);
          for (Index c = c0; c < c_end; c += KC)
            for (Index r = r0; r < r_end; r += KR) run_tile(r, c);
        }
      }
    }
  }

  if (c_full < C && r_full > 0)
    tail(src + c_full * ElemBytes, s_stride, dst + c_full * d_stride, d_stride, r_full, C - c_full);
  if (r_full < R && C > 0) tail(src + r_full * s_stride, s_stride, dst + r_full * ElemBytes, d_stride, R - r_full, C);
}

template <int ElemBytes, Index KR, Index KC, typename Index, typename MicroKernel, typename TailFn>
EIGEN_STRONG_INLINE bool try_tiled_2d(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst,
                                      Index d_stride, Index R, Index C, bool check_src_l1, bool check_dst_l1,
                                      MicroKernel micro, TailFn tail) {
  if (R < KR || C < KC) return false;
  if (check_src_l1 && transpose_rows_per_l1_set(s_stride, static_cast<int>(KR)) > 8) return false;
  if (check_dst_l1 && transpose_rows_per_l1_set(d_stride, static_cast<int>(KC)) > 8) return false;
  transpose_2d_bytes_tiled<ElemBytes, KR, KC>(src, s_stride, dst, d_stride, R, C, micro, tail);
  return true;
}

template <int ElemBytes, typename Index>
struct Transpose2DBytes {
  static void run_scalar(const char* EIGEN_RESTRICT s, Index ss, char* EIGEN_RESTRICT d, Index ds, Index r, Index c) {
    transpose_2d_bytes_scalar<ElemBytes>(s, ss, d, ds, r, c);
  }

  static void run(const char* EIGEN_RESTRICT src, Index s_stride, char* EIGEN_RESTRICT dst, Index d_stride, Index R,
                  Index C) {
#if !defined(EIGEN_DONT_VECTORIZE)
    EIGEN_IF_CONSTEXPR (ElemBytes == 1) {
#if defined(EIGEN_VECTORIZE_NEON)
      auto run_8x8 = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
        if (!try_tiled_2d<1, 8, 8>(s, ss, d, ds, r, c, false, false, transpose_packet_block<Packet8uc, Index>,
                                   run_scalar))
          run_scalar(s, ss, d, ds, r, c);
      };
      if (try_tiled_2d<1, 16, 16>(src, s_stride, dst, d_stride, R, C, true, true,
                                  transpose_packet_block<Packet16uc, Index>, run_8x8))
        return;
      run_8x8(src, s_stride, dst, d_stride, R, C);
      return;
#elif defined(EIGEN_VECTORIZE_SSE2)
      auto run_small = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
        if (!try_tiled_2d<1, 16, 16>(s, ss, d, ds, r, c, true, true, transpose_packet_block<Packet16b, Index>,
                                     [](const char* s2, Index ss2, char* d2, Index ds2, Index r2, Index c2) {
                                       if (!try_tiled_2d<1, 8, 8>(s2, ss2, d2, ds2, r2, c2, false, false,
                                                                  transpose_1b_8x8_sse2<Index>, run_scalar))
                                         run_scalar(s2, ss2, d2, ds2, r2, c2);
                                     })) {
          if (!try_tiled_2d<1, 8, 8>(s, ss, d, ds, r, c, false, false, transpose_1b_8x8_sse2<Index>, run_scalar))
            run_scalar(s, ss, d, ds, r, c);
        }
      };
#if defined(EIGEN_VECTORIZE_AVX2)
      if (try_tiled_2d<1, 8, 32>(src, s_stride, dst, d_stride, R, C, false, true, transpose_1b_8x32_avx2<Index>,
                                 run_small))
        return;
#endif
      run_small(src, s_stride, dst, d_stride, R, C);
      return;
#endif
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 2) {
#if defined(EIGEN_VECTORIZE_NEON)
      auto run_small = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
        if (!try_tiled_2d<2, 4, 4>(s, ss, d, ds, r, c, false, false, transpose_packet_block<Packet4us, Index>,
                                   run_scalar))
          run_scalar(s, ss, d, ds, r, c);
      };
      if (try_tiled_2d<2, 8, 8>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet8us, Index>, run_small))
        return;
      run_small(src, s_stride, dst, d_stride, R, C);
      return;
#elif defined(EIGEN_VECTORIZE_SSE2)
      auto run_8x8 = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
#if defined(EIGEN_VECTORIZE_AVX)
        auto micro_8x8 = transpose_packet_block<Packet8h, Index>;
#else
        auto micro_8x8 = transpose_2b_8x8_sse2<Index>;
#endif
        if (!try_tiled_2d<2, 8, 8>(s, ss, d, ds, r, c, false, false, micro_8x8, run_scalar))
          run_scalar(s, ss, d, ds, r, c);
      };
#if defined(EIGEN_VECTORIZE_AVX512)
      if (try_tiled_2d<2, 16, 16>(src, s_stride, dst, d_stride, R, C, true, true,
                                  transpose_packet_block<Packet16h, Index>, run_8x8))
        return;
#endif
#if defined(EIGEN_VECTORIZE_AVX2)
      if (s_stride >= d_stride && try_tiled_2d<2, 8, 16>(src, s_stride, dst, d_stride, R, C, false, true,
                                                         transpose_2b_8x16_avx2<Index>, run_8x8))
        return;
      if (d_stride > s_stride && try_tiled_2d<2, 16, 8>(src, s_stride, dst, d_stride, R, C, true, false,
                                                        transpose_2b_16x8_avx2<Index>, run_8x8))
        return;
#endif
      run_8x8(src, s_stride, dst, d_stride, R, C);
      return;
#endif
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 4) {
#if defined(EIGEN_VECTORIZE_NEON)
      if (try_tiled_2d<4, 4, 4>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet4ui, Index>, run_scalar))
        return;
#elif defined(EIGEN_VECTORIZE_SSE2)
      auto run_4x4 = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
        if (!try_tiled_2d<4, 4, 4>(s, ss, d, ds, r, c, false, false, transpose_packet_block<Packet4i, Index>,
                                   run_scalar))
          run_scalar(s, ss, d, ds, r, c);
      };
#if defined(EIGEN_VECTORIZE_AVX512)
      if (try_tiled_2d<4, 16, 16>(src, s_stride, dst, d_stride, R, C, true, true,
                                  transpose_packet_block<Packet16i, Index>, run_4x4))
        return;
#endif
#if defined(EIGEN_VECTORIZE_AVX)
      if (try_tiled_2d<4, 8, 8>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet8i, Index>, run_4x4))
        return;
#endif
      run_4x4(src, s_stride, dst, d_stride, R, C);
      return;
#endif
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 8) {
#if defined(EIGEN_VECTORIZE_NEON)
      if (try_tiled_2d<8, 2, 2>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet2ul, Index>, run_scalar))
        return;
#elif defined(EIGEN_VECTORIZE_SSE2)
      auto run_2x2 = [](const char* s, Index ss, char* d, Index ds, Index r, Index c) {
        if (!try_tiled_2d<8, 2, 2>(s, ss, d, ds, r, c, false, false, transpose_packet_block<Packet2l, Index>,
                                   run_scalar))
          run_scalar(s, ss, d, ds, r, c);
      };
#if defined(EIGEN_VECTORIZE_AVX512)
      if (try_tiled_2d<8, 8, 8>(src, s_stride, dst, d_stride, R, C, true, true, transpose_packet_block<Packet8l, Index>,
                                run_2x2))
        return;
#endif
#if defined(EIGEN_VECTORIZE_AVX2)
      if (try_tiled_2d<8, 4, 4>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet4l, Index>, run_2x2))
        return;
#elif defined(EIGEN_VECTORIZE_AVX)
      if (try_tiled_2d<8, 4, 4>(src, s_stride, dst, d_stride, R, C, false, false,
                                transpose_packet_block<Packet4d, Index>, run_2x2))
        return;
#endif
      run_2x2(src, s_stride, dst, d_stride, R, C);
      return;
#endif
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 16) {
      if (try_tiled_2d<16, 4, 4>(src, s_stride, dst, d_stride, R, C, false, false, transpose_16b_4x4<16, Index>,
                                 run_scalar))
        return;
    }
#endif  // !EIGEN_DONT_VECTORIZE
    if (!try_tiled_2d<ElemBytes, 8, 8>(src, s_stride, dst, d_stride, R, C, false, false,
                                       transpose_2d_8x8_staged<ElemBytes, Index>, run_scalar)) {
      run_scalar(src, s_stride, dst, d_stride, R, C);
    }
  }
};

template <int K, int ElemBytes, typename Index>
void transpose_interleave_bytes_scalar(const char* EIGEN_RESTRICT src, Index src_row_bytes, char* EIGEN_RESTRICT dst,
                                       Index n, Index start_c) {
  for (Index c = start_c; c < n; ++c) {
    for (int r = 0; r < K; ++r) {
      std::memcpy(dst + (K * c + r) * ElemBytes, src + r * src_row_bytes + c * ElemBytes,
                  static_cast<size_t>(ElemBytes));
    }
  }
}

template <int K, int ElemBytes, typename Index>
void transpose_deinterleave_bytes_scalar(const char* EIGEN_RESTRICT src, char* EIGEN_RESTRICT dst, Index dst_row_bytes,
                                         Index n, Index start_r) {
  for (Index r = start_r; r < n; ++r) {
    for (int c = 0; c < K; ++c) {
      std::memcpy(dst + c * dst_row_bytes + r * ElemBytes, src + (K * r + c) * ElemBytes,
                  static_cast<size_t>(ElemBytes));
    }
  }
}

template <int K, int ElemBytes, typename Index, bool Enable = true>
struct TransposeInterleaveBytes {
  static void run(const char* EIGEN_RESTRICT src, Index src_row_bytes, char* EIGEN_RESTRICT dst, Index n) {
    transpose_interleave_bytes_scalar<K, ElemBytes>(src, src_row_bytes, dst, n, Index(0));
  }
};

template <int K, int ElemBytes, typename Index, bool Enable = true>
struct TransposeDeinterleaveBytes {
  static void run(const char* EIGEN_RESTRICT src, char* EIGEN_RESTRICT dst, Index dst_row_bytes, Index n) {
    transpose_deinterleave_bytes_scalar<K, ElemBytes>(src, dst, dst_row_bytes, n, Index(0));
  }
};

#if !defined(EIGEN_DONT_VECTORIZE)

#if defined(EIGEN_VECTORIZE_SSE2)
template <int ElemBytes>
EIGEN_STRONG_INLINE __m128i make_deint2_mask() {
  char m[16];
  const int step = ElemBytes > 0 ? ElemBytes : 1;
  for (int b = 0; b < 8; ++b) {
    m[b] = static_cast<char>(2 * (b / step) * step + (b % step));
    m[b + 8] = static_cast<char>((2 * (b / step) + 1) * step + (b % step));
  }
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(m));
}

template <int ElemBytes>
EIGEN_STRONG_INLINE __m128i make_k3_interleave_mask(int out_chunk, int src_ch) {
  char m[16];
  const int step = ElemBytes > 0 ? ElemBytes : 1;
  for (int b = 0; b < 16; ++b) {
    const int g = out_chunk * 16 + b;
    const int e = g / step;
    m[b] = (e % 3 == src_ch) ? static_cast<char>((e / 3) * step + (g % step)) : static_cast<char>(-1);
  }
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(m));
}

template <int ElemBytes>
EIGEN_STRONG_INLINE __m128i make_k3_deinterleave_mask(int dst_ch, int in_chunk) {
  char m[16];
  const int step = ElemBytes > 0 ? ElemBytes : 1;
  for (int b = 0; b < 16; ++b) {
    const int g = ((b / step) * 3 + dst_ch) * step + (b % step);
    m[b] = (g / 16 == in_chunk) ? static_cast<char>(g % 16) : static_cast<char>(-1);
  }
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(m));
}

template <typename Vec>
struct TransposeVecOps;

template <>
struct TransposeVecOps<__m128i> {
  static constexpr int kBytes = 16;
  static EIGEN_STRONG_INLINE __m128i loadu(const char* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  }
  static EIGEN_STRONG_INLINE void storeu(char* p, __m128i v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
  template <typename Index>
  static EIGEN_STRONG_INLINE void store_pair(char* dst, Index off, __m128i lo, __m128i hi) {
    storeu(dst + off, lo);
    storeu(dst + off + 16, hi);
  }
  template <typename Index>
  static EIGEN_STRONG_INLINE void store_quad(char* dst, Index off, __m128i q0, __m128i q1, __m128i q2, __m128i q3) {
    store_pair(dst, off, q0, q1);
    store_pair(dst, off + 32, q2, q3);
  }
  template <int Bytes>
  static EIGEN_STRONG_INLINE __m128i unpacklo(__m128i a, __m128i b) {
    EIGEN_IF_CONSTEXPR (Bytes == 1) return _mm_unpacklo_epi8(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 2) return _mm_unpacklo_epi16(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 4) return _mm_unpacklo_epi32(a, b);
    return _mm_unpacklo_epi64(a, b);
  }
  template <int Bytes>
  static EIGEN_STRONG_INLINE __m128i unpackhi(__m128i a, __m128i b) {
    EIGEN_IF_CONSTEXPR (Bytes == 1) return _mm_unpackhi_epi8(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 2) return _mm_unpackhi_epi16(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 4) return _mm_unpackhi_epi32(a, b);
    return _mm_unpackhi_epi64(a, b);
  }
  template <int ElemBytes>
  static EIGEN_STRONG_INLINE void deint2(__m128i v0, __m128i v1, __m128i& even, __m128i& odd) {
    EIGEN_IF_CONSTEXPR (ElemBytes == 8) {
      even = _mm_unpacklo_epi64(v0, v1);
      odd = _mm_unpackhi_epi64(v0, v1);
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 4) {
      even = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1), 0x88));
      odd = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(v0), _mm_castsi128_ps(v1), 0xDD));
    } else {
#if defined(EIGEN_VECTORIZE_SSSE3)
      const __m128i mask = make_deint2_mask<ElemBytes>();
      __m128i s0 = _mm_shuffle_epi8(v0, mask);
      __m128i s1 = _mm_shuffle_epi8(v1, mask);
      even = _mm_unpacklo_epi64(s0, s1);
      odd = _mm_unpackhi_epi64(s0, s1);
#else
      EIGEN_IF_CONSTEXPR (ElemBytes == 1) {
        even = _mm_packus_epi16(_mm_and_si128(v0, _mm_set1_epi16(0x00FF)), _mm_and_si128(v1, _mm_set1_epi16(0x00FF)));
        odd = _mm_packus_epi16(_mm_srli_epi16(v0, 8), _mm_srli_epi16(v1, 8));
      } else {
        even = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(v0, 16), 16), _mm_srai_epi32(_mm_slli_epi32(v1, 16), 16));
        odd = _mm_packs_epi32(_mm_srai_epi32(v0, 16), _mm_srai_epi32(v1, 16));
      }
#endif
    }
  }
};
#endif  // EIGEN_VECTORIZE_SSE2

#if defined(EIGEN_VECTORIZE_AVX2)
template <>
struct TransposeVecOps<__m256i> {
  static constexpr int kBytes = 32;
  static EIGEN_STRONG_INLINE __m256i loadu(const char* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  }
  static EIGEN_STRONG_INLINE void storeu(char* p, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
  template <typename Index>
  static EIGEN_STRONG_INLINE void store_pair(char* dst, Index off, __m256i lo, __m256i hi) {
    storeu(dst + off, _mm256_permute2x128_si256(lo, hi, 0x20));
    storeu(dst + off + 32, _mm256_permute2x128_si256(lo, hi, 0x31));
  }
  template <typename Index>
  static EIGEN_STRONG_INLINE void store_quad(char* dst, Index off, __m256i q0, __m256i q1, __m256i q2, __m256i q3) {
    storeu(dst + off + 0, _mm256_permute2x128_si256(q0, q1, 0x20));
    storeu(dst + off + 32, _mm256_permute2x128_si256(q2, q3, 0x20));
    storeu(dst + off + 64, _mm256_permute2x128_si256(q0, q1, 0x31));
    storeu(dst + off + 96, _mm256_permute2x128_si256(q2, q3, 0x31));
  }
  template <int Bytes>
  static EIGEN_STRONG_INLINE __m256i unpacklo(__m256i a, __m256i b) {
    EIGEN_IF_CONSTEXPR (Bytes == 1) return _mm256_unpacklo_epi8(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 2) return _mm256_unpacklo_epi16(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 4) return _mm256_unpacklo_epi32(a, b);
    return _mm256_unpacklo_epi64(a, b);
  }
  template <int Bytes>
  static EIGEN_STRONG_INLINE __m256i unpackhi(__m256i a, __m256i b) {
    EIGEN_IF_CONSTEXPR (Bytes == 1) return _mm256_unpackhi_epi8(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 2) return _mm256_unpackhi_epi16(a, b);
    EIGEN_IF_CONSTEXPR (Bytes == 4) return _mm256_unpackhi_epi32(a, b);
    return _mm256_unpackhi_epi64(a, b);
  }
  template <int ElemBytes>
  static EIGEN_STRONG_INLINE void deint2(__m256i v0, __m256i v1, __m256i& even, __m256i& odd) {
    EIGEN_IF_CONSTEXPR (ElemBytes == 8) {
      even = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(v0, v1), 0xD8);
      odd = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(v0, v1), 0xD8);
    } else EIGEN_IF_CONSTEXPR (ElemBytes == 4) {
      __m256 a = _mm256_castsi256_ps(v0), b = _mm256_castsi256_ps(v1);
      even = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), 0xD8);
      odd = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8);
    } else {
      const __m256i mask = _mm256_broadcastsi128_si256(make_deint2_mask<ElemBytes>());
      __m256i s0 = _mm256_shuffle_epi8(v0, mask);
      __m256i s1 = _mm256_shuffle_epi8(v1, mask);
      even = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(s0, s1), 0xD8);
      odd = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(s0, s1), 0xD8);
    }
  }
};

EIGEN_STRONG_INLINE void transpose_3way_perm_out(__m256i t0, __m256i t1, __m256i t2, char* dst) {
  TransposeVecOps<__m256i>::storeu(dst + 0, _mm256_permute2x128_si256(t0, t1, 0x20));
  TransposeVecOps<__m256i>::storeu(dst + 32, _mm256_permute2x128_si256(t2, t0, 0x30));
  TransposeVecOps<__m256i>::storeu(dst + 64, _mm256_permute2x128_si256(t1, t2, 0x31));
}

EIGEN_STRONG_INLINE void transpose_3way_perm_in(const char* src, __m256i& t0, __m256i& t1, __m256i& t2) {
  __m256i y0 = TransposeVecOps<__m256i>::loadu(src + 0);
  __m256i y1 = TransposeVecOps<__m256i>::loadu(src + 32);
  __m256i y2 = TransposeVecOps<__m256i>::loadu(src + 64);
  t0 = _mm256_permute2x128_si256(y0, y1, 0x30);
  t1 = _mm256_permute2x128_si256(y0, y2, 0x21);
  t2 = _mm256_permute2x128_si256(y1, y2, 0x30);
}
#endif  // EIGEN_VECTORIZE_AVX2

#if defined(EIGEN_VECTORIZE_SSE2)
template <int K, int ElemBytes, typename Vec, typename Index>
EIGEN_STRONG_INLINE void transpose_interleave_x86(const char* EIGEN_RESTRICT src, Index src_row_bytes,
                                                  char* EIGEN_RESTRICT dst, Index n, Index& c) {
  using Ops = TransposeVecOps<Vec>;
  constexpr Index kStep = Ops::kBytes / ElemBytes;
  for (; c + kStep <= n; c += kStep) {
    Vec a[4];
    for (int i = 0; i < K; ++i) a[i] = Ops::loadu(src + i * src_row_bytes + c * ElemBytes);
    EIGEN_IF_CONSTEXPR (K == 2) {
      Ops::store_pair(dst, 2 * c * ElemBytes, Ops::template unpacklo<ElemBytes>(a[0], a[1]),
                      Ops::template unpackhi<ElemBytes>(a[0], a[1]));
    } else {
      Vec t0 = Ops::template unpacklo<ElemBytes>(a[0], a[1]);
      Vec t1 = Ops::template unpackhi<ElemBytes>(a[0], a[1]);
      Vec t2 = Ops::template unpacklo<ElemBytes>(a[2], a[3]);
      Vec t3 = Ops::template unpackhi<ElemBytes>(a[2], a[3]);
      EIGEN_IF_CONSTEXPR (ElemBytes == 8) {
        Ops::store_quad(dst, 4 * c * ElemBytes, t0, t2, t1, t3);
      } else {
        Ops::store_quad(dst, 4 * c * ElemBytes, Ops::template unpacklo<ElemBytes * 2>(t0, t2),
                        Ops::template unpackhi<ElemBytes * 2>(t0, t2), Ops::template unpacklo<ElemBytes * 2>(t1, t3),
                        Ops::template unpackhi<ElemBytes * 2>(t1, t3));
      }
    }
  }
}

template <int K, int ElemBytes, typename Vec, typename Index>
EIGEN_STRONG_INLINE void transpose_deinterleave_x86(const char* EIGEN_RESTRICT src, char* EIGEN_RESTRICT dst,
                                                    Index dst_row_bytes, Index n, Index& r) {
  using Ops = TransposeVecOps<Vec>;
  constexpr Index kStep = Ops::kBytes / ElemBytes;
  for (; r + kStep <= n; r += kStep) {
    Vec v[4];
    for (int i = 0; i < K; ++i) v[i] = Ops::loadu(src + K * r * ElemBytes + i * Ops::kBytes);
    EIGEN_IF_CONSTEXPR (K == 2) {
      Vec e, o;
      Ops::template deint2<ElemBytes>(v[0], v[1], e, o);
      Ops::storeu(dst + r * ElemBytes, e);
      Ops::storeu(dst + dst_row_bytes + r * ElemBytes, o);
    } else {
      Vec e01, o01, e23, o23, c[4];
      Ops::template deint2<ElemBytes>(v[0], v[1], e01, o01);
      Ops::template deint2<ElemBytes>(v[2], v[3], e23, o23);
      Ops::template deint2<ElemBytes>(e01, e23, c[0], c[2]);
      Ops::template deint2<ElemBytes>(o01, o23, c[1], c[3]);
      for (int i = 0; i < 4; ++i) Ops::storeu(dst + i * dst_row_bytes + r * ElemBytes, c[i]);
    }
  }
}
#endif  // EIGEN_VECTORIZE_SSE2

// K in {2, 4} interleave / deinterleave specializations.
template <int K, int ElemBytes, typename Index>
struct TransposeInterleave24 {
  static EIGEN_DONT_INLINE void run(const char* EIGEN_RESTRICT src, Index src_row_bytes, char* EIGEN_RESTRICT dst,
                                    Index n) {
    Index c = 0;
#if defined(EIGEN_VECTORIZE_NEON)
    const char* r[4] = {src, src + src_row_bytes, src + 2 * src_row_bytes, src + 3 * src_row_bytes};
    EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 1) {
      for (; c + 16 <= n; c += 16) {
        uint8x16x2_t p = {{vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + c)),
                           vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + c))}};
        vst2q_u8(reinterpret_cast<uint8_t*>(dst + 2 * c), p);
      }
    } else EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 2) {
      for (; c + 8 <= n; c += 8) {
        uint16x8x2_t z = vzipq_u16(vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 2 * c))),
                                   vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 2 * c))));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 4 * c + 0), vreinterpretq_u8_u16(z.val[0]));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 4 * c + 16), vreinterpretq_u8_u16(z.val[1]));
      }
    } else EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 4) {
      for (; c + 4 <= n; c += 4) {
        uint32x4x2_t z = vzipq_u32(vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 4 * c))),
                                   vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 4 * c))));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 8 * c + 0), vreinterpretq_u8_u32(z.val[0]));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 8 * c + 16), vreinterpretq_u8_u32(z.val[1]));
      }
#if EIGEN_ARCH_ARM64
    } else EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 8) {
      for (; c + 2 <= n; c += 2) {
        uint64x2_t a = vreinterpretq_u64_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 8 * c)));
        uint64x2_t b = vreinterpretq_u64_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 8 * c)));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 16 * c + 0), vreinterpretq_u8_u64(vzip1q_u64(a, b)));
        vst1q_u8(reinterpret_cast<uint8_t*>(dst + 16 * c + 16), vreinterpretq_u8_u64(vzip2q_u64(a, b)));
      }
#endif
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 1) {
      for (; c + 16 <= n; c += 16) {
        uint8x16x4_t p = {{vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + c)),
                           vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + c)),
                           vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + c)),
                           vld1q_u8(reinterpret_cast<const uint8_t*>(r[3] + c))}};
        vst4q_u8(reinterpret_cast<uint8_t*>(dst + 4 * c), p);
      }
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 2) {
      for (; c + 8 <= n; c += 8) {
        uint16x8x4_t p = {{vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 2 * c))),
                           vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 2 * c))),
                           vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + 2 * c))),
                           vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[3] + 2 * c)))}};
        alignas(16) uint16_t tmp[32];
        vst4q_u16(tmp, p);
        std::memcpy(dst + 8 * c, tmp, sizeof(tmp));
      }
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 4) {
      for (; c + 4 <= n; c += 4) {
        uint32x4x4_t p = {{vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 4 * c))),
                           vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 4 * c))),
                           vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + 4 * c))),
                           vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[3] + 4 * c)))}};
        alignas(16) uint32_t tmp[16];
        vst4q_u32(tmp, p);
        std::memcpy(dst + 16 * c, tmp, sizeof(tmp));
      }
    }
    (void)r;
#elif defined(EIGEN_VECTORIZE_SSE2)
#if defined(EIGEN_VECTORIZE_AVX2)
    transpose_interleave_x86<K, ElemBytes, __m256i>(src, src_row_bytes, dst, n, c);
#endif
    transpose_interleave_x86<K, ElemBytes, __m128i>(src, src_row_bytes, dst, n, c);
#endif
    transpose_interleave_bytes_scalar<K, ElemBytes>(src, src_row_bytes, dst, n, c);
  }
};

template <int K, int ElemBytes, typename Index>
struct TransposeDeinterleave24 {
  static EIGEN_DONT_INLINE void run(const char* EIGEN_RESTRICT src, char* EIGEN_RESTRICT dst, Index dst_row_bytes,
                                    Index n) {
    Index r = 0;
#if defined(EIGEN_VECTORIZE_NEON)
    char* d[4] = {dst, dst + dst_row_bytes, dst + 2 * dst_row_bytes, dst + 3 * dst_row_bytes};
    EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 1) {
      for (; r + 16 <= n; r += 16) {
        uint8x16x2_t p = vld2q_u8(reinterpret_cast<const uint8_t*>(src + 2 * r));
        vst1q_u8(reinterpret_cast<uint8_t*>(d[0] + r), p.val[0]);
        vst1q_u8(reinterpret_cast<uint8_t*>(d[1] + r), p.val[1]);
      }
    } else EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 2) {
      for (; r + 8 <= n; r += 8) {
        uint16x8x2_t p = vuzpq_u16(vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(src + 4 * r + 0))),
                                   vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(src + 4 * r + 16))));
        vst1q_u8(reinterpret_cast<uint8_t*>(d[0] + 2 * r), vreinterpretq_u8_u16(p.val[0]));
        vst1q_u8(reinterpret_cast<uint8_t*>(d[1] + 2 * r), vreinterpretq_u8_u16(p.val[1]));
      }
    } else EIGEN_IF_CONSTEXPR (K == 2 && ElemBytes == 4) {
      for (; r + 4 <= n; r += 4) {
        uint32x4x2_t p = vuzpq_u32(vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(src + 8 * r + 0))),
                                   vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(src + 8 * r + 16))));
        vst1q_u8(reinterpret_cast<uint8_t*>(d[0] + 4 * r), vreinterpretq_u8_u32(p.val[0]));
        vst1q_u8(reinterpret_cast<uint8_t*>(d[1] + 4 * r), vreinterpretq_u8_u32(p.val[1]));
      }
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 1) {
      for (; r + 16 <= n; r += 16) {
        uint8x16x4_t p = vld4q_u8(reinterpret_cast<const uint8_t*>(src + 4 * r));
        for (int i = 0; i < 4; ++i) vst1q_u8(reinterpret_cast<uint8_t*>(d[i] + r), p.val[i]);
      }
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 2) {
      for (; r + 8 <= n; r += 8) {
        alignas(16) uint16_t tmp[32];
        std::memcpy(tmp, src + 8 * r, sizeof(tmp));
        uint16x8x4_t p = vld4q_u16(tmp);
        for (int i = 0; i < 4; ++i) vst1q_u8(reinterpret_cast<uint8_t*>(d[i] + 2 * r), vreinterpretq_u8_u16(p.val[i]));
      }
    } else EIGEN_IF_CONSTEXPR (K == 4 && ElemBytes == 4) {
      for (; r + 4 <= n; r += 4) {
        alignas(16) uint32_t tmp[16];
        std::memcpy(tmp, src + 16 * r, sizeof(tmp));
        uint32x4x4_t p = vld4q_u32(tmp);
        for (int i = 0; i < 4; ++i) vst1q_u8(reinterpret_cast<uint8_t*>(d[i] + 4 * r), vreinterpretq_u8_u32(p.val[i]));
      }
    }
    (void)d;
#elif defined(EIGEN_VECTORIZE_SSE2)
#if defined(EIGEN_VECTORIZE_AVX2)
    transpose_deinterleave_x86<K, ElemBytes, __m256i>(src, dst, dst_row_bytes, n, r);
#endif
    transpose_deinterleave_x86<K, ElemBytes, __m128i>(src, dst, dst_row_bytes, n, r);
#endif
    transpose_deinterleave_bytes_scalar<K, ElemBytes>(src, dst, dst_row_bytes, n, r);
  }
};

template <int ElemBytes, typename Index>
struct TransposeInterleaveBytes<2, ElemBytes, Index, true> : TransposeInterleave24<2, ElemBytes, Index> {};
template <int ElemBytes, typename Index>
struct TransposeDeinterleaveBytes<2, ElemBytes, Index, true> : TransposeDeinterleave24<2, ElemBytes, Index> {};
template <int ElemBytes, typename Index>
struct TransposeInterleaveBytes<4, ElemBytes, Index, true> : TransposeInterleave24<4, ElemBytes, Index> {};
template <int ElemBytes, typename Index>
struct TransposeDeinterleaveBytes<4, ElemBytes, Index, true> : TransposeDeinterleave24<4, ElemBytes, Index> {};

// K = 3 interleave / deinterleave specializations (1B, 2B, 4B).
template <int ElemBytes, typename Index>
struct TransposeInterleaveBytes<3, ElemBytes, Index, true> {
  static EIGEN_DONT_INLINE void run(const char* EIGEN_RESTRICT src, Index src_row_bytes, char* EIGEN_RESTRICT dst,
                                    Index n) {
    EIGEN_IF_CONSTEXPR (ElemBytes != 1 && ElemBytes != 2 && ElemBytes != 4) {
      transpose_interleave_bytes_scalar<3, ElemBytes>(src, src_row_bytes, dst, n, Index(0));
      return;
    }
    const char* r[3] = {src, src + src_row_bytes, src + 2 * src_row_bytes};
    Index c = 0;
    constexpr Index kStep = 16 / ElemBytes;
#if defined(EIGEN_VECTORIZE_NEON)
    for (; c + kStep <= n; c += kStep) {
      EIGEN_IF_CONSTEXPR (ElemBytes == 1) {
        uint8x16x3_t p = {
            { vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + c)),
              vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + c)),
              vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + c)) }};
        vst3q_u8(reinterpret_cast<uint8_t*>(dst + 3 * c), p);
      } else EIGEN_IF_CONSTEXPR (ElemBytes == 2) {
        uint16x8x3_t p = {
            { vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 2 * c))),
              vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 2 * c))),
              vreinterpretq_u16_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + 2 * c))) }};
        alignas(16) uint16_t tmp[24];
        vst3q_u16(tmp, p);
        std::memcpy(dst + 6 * c, tmp, sizeof(tmp));
      } else {
        uint32x4x3_t p = {
            { vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[0] + 4 * c))),
              vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[1] + 4 * c))),
              vreinterpretq_u32_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(r[2] + 4 * c))) }};
        alignas(16) uint32_t tmp[12];
        vst3q_u32(tmp, p);
        std::memcpy(dst + 12 * c, tmp, sizeof(tmp));
      }
    }
#elif defined(EIGEN_VECTORIZE_AVX2)
    __m256i m[3][3];
    for (int oc = 0; oc < 3; ++oc)
      for (int ch = 0; ch < 3; ++ch)
        m[oc][ch] = _mm256_broadcastsi128_si256(make_k3_interleave_mask<ElemBytes>(oc, ch));
    for (; c + 2 * kStep <= n; c += 2 * kStep) {
      __m256i a[3], t[3];
      for (int ch = 0; ch < 3; ++ch) a[ch] = TransposeVecOps<__m256i>::loadu(r[ch] + c * ElemBytes);
      for (int oc = 0; oc < 3; ++oc) {
        t[oc] =
            _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(a[0], m[oc][0]), _mm256_shuffle_epi8(a[1], m[oc][1])),
                            _mm256_shuffle_epi8(a[2], m[oc][2]));
      }
      transpose_3way_perm_out(t[0], t[1], t[2], dst + 3 * c * ElemBytes);
    }
#elif defined(EIGEN_VECTORIZE_SSSE3)
    __m128i m[3][3];
    for (int oc = 0; oc < 3; ++oc)
      for (int ch = 0; ch < 3; ++ch) m[oc][ch] = make_k3_interleave_mask<ElemBytes>(oc, ch);
    for (; c + kStep <= n; c += kStep) {
      __m128i a[3];
      for (int ch = 0; ch < 3; ++ch) a[ch] = TransposeVecOps<__m128i>::loadu(r[ch] + c * ElemBytes);
      for (int oc = 0; oc < 3; ++oc) {
        TransposeVecOps<__m128i>::storeu(
            dst + 3 * c * ElemBytes + oc * 16,
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a[0], m[oc][0]), _mm_shuffle_epi8(a[1], m[oc][1])),
                         _mm_shuffle_epi8(a[2], m[oc][2])));
      }
    }
#endif
    (void)r;
    (void)kStep;
    transpose_interleave_bytes_scalar<3, ElemBytes>(src, src_row_bytes, dst, n, c);
  }
};

template <int ElemBytes, typename Index>
struct TransposeDeinterleaveBytes<3, ElemBytes, Index, true> {
  static EIGEN_DONT_INLINE void run(const char* EIGEN_RESTRICT src, char* EIGEN_RESTRICT dst, Index dst_row_bytes,
                                    Index n) {
    EIGEN_IF_CONSTEXPR (ElemBytes != 1 && ElemBytes != 2 && ElemBytes != 4) {
      transpose_deinterleave_bytes_scalar<3, ElemBytes>(src, dst, dst_row_bytes, n, Index(0));
      return;
    }
    char* d[3] = {dst, dst + dst_row_bytes, dst + 2 * dst_row_bytes};
    Index r = 0;
    constexpr Index kStep = 16 / ElemBytes;
#if defined(EIGEN_VECTORIZE_NEON)
    for (; r + kStep <= n; r += kStep) {
      EIGEN_IF_CONSTEXPR (ElemBytes == 1) {
        uint8x16x3_t p = vld3q_u8(reinterpret_cast<const uint8_t*>(src + 3 * r));
        for (int ch = 0; ch < 3; ++ch) vst1q_u8(reinterpret_cast<uint8_t*>(d[ch] + r), p.val[ch]);
      } else EIGEN_IF_CONSTEXPR (ElemBytes == 2) {
        alignas(16) uint16_t tmp[24];
        std::memcpy(tmp, src + 6 * r, sizeof(tmp));
        uint16x8x3_t p = vld3q_u16(tmp);
        for (int ch = 0; ch < 3; ++ch)
          vst1q_u8(reinterpret_cast<uint8_t*>(d[ch] + 2 * r), vreinterpretq_u8_u16(p.val[ch]));
      } else {
        alignas(16) uint32_t tmp[12];
        std::memcpy(tmp, src + 12 * r, sizeof(tmp));
        uint32x4x3_t p = vld3q_u32(tmp);
        for (int ch = 0; ch < 3; ++ch)
          vst1q_u8(reinterpret_cast<uint8_t*>(d[ch] + 4 * r), vreinterpretq_u8_u32(p.val[ch]));
      }
    }
#elif defined(EIGEN_VECTORIZE_AVX2)
    __m256i m[3][3];
    for (int ch = 0; ch < 3; ++ch)
      for (int ic = 0; ic < 3; ++ic)
        m[ch][ic] = _mm256_broadcastsi128_si256(make_k3_deinterleave_mask<ElemBytes>(ch, ic));
    for (; r + 2 * kStep <= n; r += 2 * kStep) {
      __m256i t[3];
      transpose_3way_perm_in(src + 3 * r * ElemBytes, t[0], t[1], t[2]);
      for (int ch = 0; ch < 3; ++ch) {
        TransposeVecOps<__m256i>::storeu(
            d[ch] + r * ElemBytes,
            _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(t[0], m[ch][0]), _mm256_shuffle_epi8(t[1], m[ch][1])),
                            _mm256_shuffle_epi8(t[2], m[ch][2])));
      }
    }
#elif defined(EIGEN_VECTORIZE_SSSE3)
    __m128i m[3][3];
    for (int ch = 0; ch < 3; ++ch)
      for (int ic = 0; ic < 3; ++ic) m[ch][ic] = make_k3_deinterleave_mask<ElemBytes>(ch, ic);
    for (; r + kStep <= n; r += kStep) {
      __m128i t[3];
      for (int ic = 0; ic < 3; ++ic) t[ic] = TransposeVecOps<__m128i>::loadu(src + 3 * r * ElemBytes + ic * 16);
      for (int ch = 0; ch < 3; ++ch) {
        TransposeVecOps<__m128i>::storeu(
            d[ch] + r * ElemBytes,
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(t[0], m[ch][0]), _mm_shuffle_epi8(t[1], m[ch][1])),
                         _mm_shuffle_epi8(t[2], m[ch][2])));
      }
    }
#else
    EIGEN_IF_CONSTEXPR (ElemBytes == 1) {
      for (; r + 4 <= n; r += 4) {
        const char* in = src + 3 * r;
        char b[3][4] = {{in[0], in[3], in[6], in[9]}, {in[1], in[4], in[7], in[10]}, {in[2], in[5], in[8], in[11]}};
        for (int ch = 0; ch < 3; ++ch) std::memcpy(d[ch] + r, b[ch], 4);
      }
    }
#endif
    (void)d;
    (void)kStep;
    transpose_deinterleave_bytes_scalar<3, ElemBytes>(src, dst, dst_row_bytes, n, r);
  }
};

#endif  // !EIGEN_DONT_VECTORIZE

template <int K, size_t ElemBytes, typename Scalar, typename Index,
          bool UseSimd = std::is_trivially_copyable<Scalar>::value &&
                         (ElemBytes == 1 || ElemBytes == 2 || ElemBytes == 4 || ElemBytes == 8)>
struct TransposeSmallChannelDispatch {
  static void interleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                         Index dst_row_stride, Index src_cols) {
    transpose_interleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, src_cols);
  }
  static void deinterleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                           Index dst_row_stride, Index dst_cols) {
    transpose_deinterleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, dst_cols);
  }
};

template <int K, size_t ElemBytes, typename Scalar, typename Index>
struct TransposeSmallChannelDispatch<K, ElemBytes, Scalar, Index, true> {
  static void interleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                         Index dst_row_stride, Index src_cols) {
    if (dst_row_stride == K) {
      const Index elem_bytes = static_cast<Index>(ElemBytes);
      TransposeInterleaveBytes<K, static_cast<int>(ElemBytes), Index>::run(
          static_cast<const char*>(static_cast<const void*>(src)), src_row_stride * elem_bytes,
          static_cast<char*>(static_cast<void*>(dst)), src_cols);
      return;
    }
    transpose_interleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, src_cols);
  }
  static void deinterleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                           Index dst_row_stride, Index dst_cols) {
    if (src_row_stride == K) {
      const Index elem_bytes = static_cast<Index>(ElemBytes);
      TransposeDeinterleaveBytes<K, static_cast<int>(ElemBytes), Index>::run(
          static_cast<const char*>(static_cast<const void*>(src)), static_cast<char*>(static_cast<void*>(dst)),
          dst_row_stride * elem_bytes, dst_cols);
      return;
    }
    transpose_deinterleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, dst_cols);
  }
};

template <size_t ElemBytes, typename Scalar, typename Index,
          bool Supported = std::is_trivially_copyable<Scalar>::value &&
                           (ElemBytes == 1 || ElemBytes == 2 || ElemBytes == 4 || ElemBytes == 8 || ElemBytes == 16)>
struct Transpose2DKernelBytesDispatch {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols) {
    transpose_2d_blocked_scalar(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols);
  }
};

template <size_t ElemBytes, typename Scalar, typename Index>
struct Transpose2DKernelBytesDispatch<ElemBytes, Scalar, Index, true> {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols) {
    const Index elem_bytes = static_cast<Index>(ElemBytes);
    Transpose2DBytes<static_cast<int>(ElemBytes), Index>::run(
        static_cast<const char*>(static_cast<const void*>(src)), src_row_stride * elem_bytes,
        static_cast<char*>(static_cast<void*>(dst)), dst_row_stride * elem_bytes, dst_cols, src_cols);
  }
};

template <typename Scalar, typename Index>
struct Transpose2DKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols) {
    if (src_cols >= 8) {
      if (dst_cols == 2) {
        TransposeSmallChannelDispatch<2, sizeof(Scalar), Scalar, Index>::interleave(src, src_row_stride, dst,
                                                                                    dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 3) {
        TransposeSmallChannelDispatch<3, sizeof(Scalar), Scalar, Index>::interleave(src, src_row_stride, dst,
                                                                                    dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 4) {
        TransposeSmallChannelDispatch<4, sizeof(Scalar), Scalar, Index>::interleave(src, src_row_stride, dst,
                                                                                    dst_row_stride, src_cols);
        return;
      }
    }
    if (dst_cols >= 8) {
      if (src_cols == 2) {
        TransposeSmallChannelDispatch<2, sizeof(Scalar), Scalar, Index>::deinterleave(src, src_row_stride, dst,
                                                                                      dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 3) {
        TransposeSmallChannelDispatch<3, sizeof(Scalar), Scalar, Index>::deinterleave(src, src_row_stride, dst,
                                                                                      dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 4) {
        TransposeSmallChannelDispatch<4, sizeof(Scalar), Scalar, Index>::deinterleave(src, src_row_stride, dst,
                                                                                      dst_row_stride, dst_cols);
        return;
      }
    }
    Transpose2DKernelBytesDispatch<sizeof(Scalar), Scalar, Index>::run(src, src_row_stride, dst, dst_row_stride,
                                                                       dst_cols, src_cols);
  }
};

template <int K, typename Index>
EIGEN_STRONG_INLINE bool transpose_words_small_channel_dispatch(bool is_interleave, const char* EIGEN_RESTRICT src,
                                                                Index src_row_bytes, char* EIGEN_RESTRICT dst,
                                                                Index dst_row_bytes, Index n, Index word_bytes) {
  auto run_width = [&](int w) {
    if (w == 2) {
      is_interleave ? TransposeInterleaveBytes<K, 2, Index>::run(src, src_row_bytes, dst, n)
                    : TransposeDeinterleaveBytes<K, 2, Index>::run(src, dst, dst_row_bytes, n);
    } else if (w == 4) {
      is_interleave ? TransposeInterleaveBytes<K, 4, Index>::run(src, src_row_bytes, dst, n)
                    : TransposeDeinterleaveBytes<K, 4, Index>::run(src, dst, dst_row_bytes, n);
    } else {
      is_interleave ? TransposeInterleaveBytes<K, 8, Index>::run(src, src_row_bytes, dst, n)
                    : TransposeDeinterleaveBytes<K, 8, Index>::run(src, dst, dst_row_bytes, n);
    }
  };
  if (word_bytes == 2 || word_bytes == 4 || word_bytes == 8) {
    run_width(static_cast<int>(word_bytes));
    return true;
  }
  return false;
}

// 2D blocked copy where each logical element is `word_elems` contiguous scalars.
template <typename Scalar, typename Index>
struct Transpose2DWordsKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols, Index word_elems) {
    EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
      const Index s_bytes = src_row_stride * static_cast<Index>(sizeof(Scalar));
      const Index d_bytes = dst_row_stride * static_cast<Index>(sizeof(Scalar));
      const Index word_bytes = word_elems * static_cast<Index>(sizeof(Scalar));
      const char* s_ptr = static_cast<const char*>(static_cast<const void*>(src));
      char* d_ptr = static_cast<char*>(static_cast<void*>(dst));
      if (src_cols >= 8 && dst_row_stride == dst_cols * word_elems) {
        if (dst_cols == 2 &&
            transpose_words_small_channel_dispatch<2>(true, s_ptr, s_bytes, d_ptr, d_bytes, src_cols, word_bytes))
          return;
        if (dst_cols == 3 &&
            transpose_words_small_channel_dispatch<3>(true, s_ptr, s_bytes, d_ptr, d_bytes, src_cols, word_bytes))
          return;
        if (dst_cols == 4 &&
            transpose_words_small_channel_dispatch<4>(true, s_ptr, s_bytes, d_ptr, d_bytes, src_cols, word_bytes))
          return;
      }
      if (dst_cols >= 8 && src_row_stride == src_cols * word_elems) {
        if (src_cols == 2 &&
            transpose_words_small_channel_dispatch<2>(false, s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, word_bytes))
          return;
        if (src_cols == 3 &&
            transpose_words_small_channel_dispatch<3>(false, s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, word_bytes))
          return;
        if (src_cols == 4 &&
            transpose_words_small_channel_dispatch<4>(false, s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, word_bytes))
          return;
      }
      switch (word_bytes) {
        case 2:
          Transpose2DBytes<2, Index>::run(s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, src_cols);
          return;
        case 4:
          Transpose2DBytes<4, Index>::run(s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, src_cols);
          return;
        case 8:
          Transpose2DBytes<8, Index>::run(s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, src_cols);
          return;
        case 16:
          Transpose2DBytes<16, Index>::run(s_ptr, s_bytes, d_ptr, d_bytes, dst_cols, src_cols);
          return;
        default:
          break;
      }
    }
    constexpr Index kTile = 8;
    for (Index r0 = 0; r0 < dst_cols; r0 += kTile) {
      const Index r1 = numext::mini(r0 + kTile, dst_cols);
      for (Index c0 = 0; c0 < src_cols; c0 += kTile) {
        const Index c1 = numext::mini(c0 + kTile, src_cols);
        for (Index r = r0; r < r1; ++r) {
          const Scalar* srow = src + r * src_row_stride;
          for (Index c = c0; c < c1; ++c) {
            transpose_copy_contiguous(dst + c * dst_row_stride + r * word_elems, srow + c * word_elems, word_elems);
          }
        }
      }
    }
  }
};

template <typename Scalar, int NumDims, typename Index>
EIGEN_STRONG_INLINE void execute_transpose_2d_subrange(const TensorTransposePlan<NumDims, Index>& plan,
                                                       const Scalar* src, Scalar* dst, Index above_idx, Index r_begin,
                                                       Index r_end, Index c_begin, Index c_end) {
  Index src_above = 0;
  Index dst_above = 0;
  Index rem_a = above_idx;
  for (int i = plan.num_above_b - 1; i >= 0; --i) {
    const Index coord = rem_a % plan.above_b[i].dim;
    rem_a /= plan.above_b[i].dim;
    src_above += coord * plan.above_b[i].in_stride;
    dst_above += coord * plan.above_b[i].out_stride;
  }

  const Index r_count = r_end - r_begin;
  const Index c_count = c_end - c_begin;
  const Scalar* s_base = src + src_above + r_begin * plan.src_row_stride + c_begin * plan.word_elems;
  Scalar* d_base = dst + dst_above + c_begin * plan.dst_row_stride + r_begin * plan.word_elems;

  for (Index below_idx = 0; below_idx < plan.total_below_b; ++below_idx) {
    Index src_below = 0;
    Index dst_below = 0;
    Index rem_b = below_idx;
    for (int i = plan.num_below_b - 1; i >= 0; --i) {
      const Index coord = rem_b % plan.below_b[i].dim;
      rem_b /= plan.below_b[i].dim;
      src_below += coord * plan.below_b[i].in_stride;
      dst_below += coord * plan.below_b[i].out_stride;
    }
    if (plan.word_elems == 1) {
      Transpose2DKernel<Scalar, Index>::run(s_base + src_below, plan.src_row_stride, d_base + dst_below,
                                            plan.dst_row_stride, r_count, c_count);
    } else {
      Transpose2DWordsKernel<Scalar, Index>::run(s_base + src_below, plan.src_row_stride, d_base + dst_below,
                                                 plan.dst_row_stride, r_count, c_count, plan.word_elems);
    }
  }
}

template <typename Scalar, int NumDims, typename Index>
void execute_transpose_plan_single_thread(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src,
                                          Scalar* dst) {
  using Kind = typename TensorTransposePlan<NumDims, Index>::Kind;
  switch (plan.kind) {
    case Kind::kEmpty:
      return;
    case Kind::kScalar:
      *dst = *src;
      return;
    case Kind::kContiguous1D:
      transpose_copy_contiguous(dst, src, plan.total_size);
      return;
    case Kind::kTranspose2D:
      for (Index a = 0; a < plan.total_above_b; ++a) {
        execute_transpose_2d_subrange(plan, src, dst, a, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      }
      return;
  }
}

template <typename Scalar, int NumDims, typename Index, typename Device>
struct TensorTransposeExecutor {
  template <typename InDimensions>
  static void run(const Device&, const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout,
                  const Scalar* src, Scalar* dst) {
    TensorTransposePlan<NumDims, Index> plan;
    plan.build(in_dims, shuffle, layout);
    execute_transpose_plan_single_thread(plan, src, dst);
  }
};

#endif  // !EIGEN_GPU_COMPILE_PHASE && !__SYCL_DEVICE_ONLY__

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRANSPOSE_H

// Separate guard so a second inclusion of contrib/Eigen/Tensor with
// EIGEN_USE_THREADS defined activates the ThreadPoolDevice specialization.
#if defined(EIGEN_USE_THREADS) && !defined(EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H)
#define EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H

namespace Eigen {
namespace internal {

template <>
struct is_cpu_shuffle_device<ThreadPoolDevice> : std::true_type {};

#if !defined(EIGEN_GPU_COMPILE_PHASE) && !defined(__SYCL_DEVICE_ONLY__)

template <int NumDims, typename Index>
struct TransposeTaskPartition {
  enum class Mode { kSerial, kAboveB, kCStrips, kRStrips };

  Mode mode = Mode::kSerial;
  int num_tasks = 1;
  Index strip_size = 0;
  Index num_strips = 1;
  Index total_units = 1;

  bool initStrips(Mode m, Index dim, Index unit_bytes, Index total_above_b, int target_threads) {
    // Align strip count multiples to 64-byte output cache lines to avoid false sharing.
    const Index min_for_cacheline = numext::div_ceil<Index>(64, numext::maxi<Index>(1, unit_bytes));
    const Index step = numext::div_ceil<Index>(min_for_cacheline, 8) * 8;
    const Index max_strips = dim / step;
    if (max_strips < 2 || total_above_b * max_strips < 2) return false;
    mode = m;
    num_tasks = static_cast<int>(numext::mini<Index>(target_threads, total_above_b * max_strips));
    num_strips = numext::maxi<Index>(1, numext::div_ceil<Index>(num_tasks, total_above_b));
    strip_size = numext::div_ceil<Index>(numext::div_ceil<Index>(dim, num_strips), step) * step;
    num_strips = numext::div_ceil<Index>(dim, strip_size);
    total_units = total_above_b * num_strips;
    num_tasks = static_cast<int>(numext::mini<Index>(num_tasks, total_units));
    return true;
  }

  template <typename Scalar>
  void init(const TensorTransposePlan<NumDims, Index>& plan, int max_threads) {
    constexpr size_t kMinBytesPerThread = size_t(1) << 20;
    const size_t total_bytes = static_cast<size_t>(plan.total_size) * sizeof(Scalar);
    if (max_threads <= 1 || total_bytes < 2 * kMinBytesPerThread) return;
    const int target_threads =
        static_cast<int>(numext::mini<size_t>(static_cast<size_t>(max_threads), total_bytes / kMinBytesPerThread));
    if (target_threads <= 1) return;

    if (plan.total_above_b >= target_threads) {
      mode = Mode::kAboveB;
      total_units = plan.total_above_b;
      num_tasks = target_threads;
      return;
    }

    const Index dst_row_bytes = plan.dst_row_stride * static_cast<Index>(sizeof(Scalar));
    if (initStrips(Mode::kCStrips, plan.src_cols, dst_row_bytes, plan.total_above_b, target_threads)) return;

    if (plan.total_below_b == 1) {
      const Index elem_bytes = plan.word_elems * static_cast<Index>(sizeof(Scalar));
      initStrips(Mode::kRStrips, plan.dst_cols, elem_bytes, plan.total_above_b, target_threads);
    }
  }

  template <typename Scalar>
  void run_task(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src, Scalar* dst, int task_id) const {
    const Index unit_begin = (total_units * task_id) / num_tasks;
    const Index unit_end = (total_units * (task_id + 1)) / num_tasks;
    if (mode == Mode::kAboveB) {
      for (Index a = unit_begin; a < unit_end; ++a) {
        execute_transpose_2d_subrange(plan, src, dst, a, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      }
      return;
    }
    const bool c_strips = (mode == Mode::kCStrips);
    const Index limit = c_strips ? plan.src_cols : plan.dst_cols;
    for (Index u = unit_begin; u < unit_end; ++u) {
      const Index a = u / num_strips;
      const Index s = u % num_strips;
      const Index lo = s * strip_size;
      const Index hi = numext::mini(lo + strip_size, limit);
      if (c_strips) {
        execute_transpose_2d_subrange(plan, src, dst, a, Index(0), plan.dst_cols, lo, hi);
      } else {
        execute_transpose_2d_subrange(plan, src, dst, a, lo, hi, Index(0), plan.src_cols);
      }
    }
  }
};

template <typename Scalar, int NumDims, typename Index>
struct TensorTransposeExecutor<Scalar, NumDims, Index, ThreadPoolDevice> {
  using Plan = TensorTransposePlan<NumDims, Index>;
  using Partition = TransposeTaskPartition<NumDims, Index>;

  template <typename InDimensions>
  static bool prepareAndTrySerial(const ThreadPoolDevice& device, const InDimensions& in_dims,
                                  const array<int, NumDims>& shuffle, int layout, const Scalar* src, Scalar* dst,
                                  Plan& plan, Partition& part) {
    plan.build(in_dims, shuffle, layout);
    if (plan.kind == Plan::Kind::kContiguous1D) {
      EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
        device.memcpy(static_cast<void*>(dst), static_cast<const void*>(src),
                      static_cast<size_t>(plan.total_size) * sizeof(Scalar));
        return true;
      }
    }
    if (plan.kind != Plan::Kind::kTranspose2D) {
      execute_transpose_plan_single_thread(plan, src, dst);
      return true;
    }
    part.template init<Scalar>(plan, device.numThreads());
    if (part.num_tasks <= 1) {
      execute_transpose_plan_single_thread(plan, src, dst);
      return true;
    }
    return false;
  }

  template <typename InDimensions>
  static void run(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                  int layout, const Scalar* src, Scalar* dst) {
    Plan plan;
    Partition part;
    if (prepareAndTrySerial(device, in_dims, shuffle, layout, src, dst, plan, part)) return;

    Barrier barrier(static_cast<unsigned int>(part.num_tasks - 1));
    for (int t = 1; t < part.num_tasks; ++t) {
      device.getPool()->Schedule([&plan, &part, src, dst, t, &barrier]() {
        part.run_task(plan, src, dst, t);
        barrier.Notify();
      });
    }
    part.run_task(plan, src, dst, 0);
    barrier.Wait();
  }

  template <typename InDimensions, typename DoneCallback>
  static void runAsync(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                       int layout, const Scalar* src, Scalar* dst, DoneCallback done) {
    Plan plan;
    Partition part;
    if (prepareAndTrySerial(device, in_dims, shuffle, layout, src, dst, plan, part)) {
      done();
      return;
    }

    struct AsyncContext {
      AsyncContext(const Plan& p, const Partition& pt, const Scalar* s, Scalar* d, DoneCallback cb)
          : plan(p), part(pt), src(s), dst(d), done(std::move(cb)), remaining(pt.num_tasks) {}

      Plan plan;
      Partition part;
      const Scalar* src;
      Scalar* dst;
      DoneCallback done;
      std::atomic<int> remaining;
    };

    auto finish_task = [](AsyncContext* ctx, int t) {
      ctx->part.run_task(ctx->plan, ctx->src, ctx->dst, t);
      if (ctx->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        DoneCallback local_done = std::move(ctx->done);
        delete ctx;
        local_done();
      }
    };

    AsyncContext* ctx = new AsyncContext(plan, part, src, dst, std::move(done));
    const int ntasks = part.num_tasks;
    for (int t = 1; t < ntasks; ++t) {
      device.getPool()->Schedule([ctx, t, finish_task]() { finish_task(ctx, t); });
    }
    finish_task(ctx, 0);
  }
};

#endif  // !EIGEN_GPU_COMPILE_PHASE && !__SYCL_DEVICE_ONLY__

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H
