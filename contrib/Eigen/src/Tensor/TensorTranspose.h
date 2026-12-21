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
    Index in_span = 0;
    Index out_span = 0;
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
    array<Index, kMaxDims> compact_dims;
    int num_compact = 0;
    for (int i = 0; i < kMaxDims; ++i) {
      if (rm_dims[i] > 1) {
        in_remap[i] = num_compact;
        compact_dims[num_compact++] = rm_dims[i];
      } else {
        in_remap[i] = -1;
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
      eigen_assert(rm_perm[i] >= 0 && rm_perm[i] < kMaxDims && "shuffle must be a permutation");
      const int mapped = in_remap[rm_perm[i]];
      if (mapped >= 0) {
        compact_perm[p_idx++] = mapped;
      }
    }
    eigen_assert(p_idx == num_compact && "shuffle must be a permutation");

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
    eigen_assert(b_out_axis >= 0 && "shuffle must be a permutation");
    dst_row_stride = out_strides[b_out_axis];

    num_above_b = 0;
    total_above_b = 1;
    for (int i = 0; i < b_out_axis; ++i) {
      OuterAxis& ax = above_b[num_above_b];
      ax.dim = dims[perm[i]];
      ax.in_stride = in_strides[perm[i]];
      ax.out_stride = out_strides[i];
      ax.in_span = ax.in_stride * (ax.dim - 1);
      ax.out_span = ax.out_stride * (ax.dim - 1);
      total_above_b *= ax.dim;
      ++num_above_b;
    }

    num_below_b = 0;
    total_below_b = 1;
    for (int i = b_out_axis + 1; i < eff_rank - 1; ++i) {
      OuterAxis& ax = below_b[num_below_b];
      ax.dim = dims[perm[i]];
      ax.in_stride = in_strides[perm[i]];
      ax.out_stride = out_strides[i];
      ax.in_span = ax.in_stride * (ax.dim - 1);
      ax.out_span = ax.out_stride * (ax.dim - 1);
      total_below_b *= ax.dim;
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

// Restrict in-register ptranspose tiles to scalar types for which every
// vectorized Eigen backend specializes ptranspose(PacketBlock<Packet, N>&)
// (the generic fallback in GenericPacketMath.h is a no-op).
template <typename Scalar>
struct has_packet_transpose {
  static constexpr int kSize = packet_traits<Scalar>::size;
  static constexpr bool value = (std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value ||
                                 std::is_same<Scalar, numext::int32_t>::value) &&
                                bool(packet_traits<Scalar>::Vectorizable) && (kSize >= 2) && (kSize <= 16);
};

// 2D blocked scalar transpose tile kernel:
//   TileKind == 0: direct 8x8 tile (non-trivial or non-default-constructible scalars).
//   TileKind == 1: stack-staged 8x8 tile (avoids L1D thrashing for small trivially copyable scalars).
//   TileKind == 2: in-register SIMD PacketBlock transpose via internal::ptranspose.
template <typename Scalar, typename Index,
          int TileKind = has_packet_transpose<Scalar>::value
                             ? 2
                             : ((std::is_trivially_copyable<Scalar>::value &&
                                 std::is_default_constructible<Scalar>::value && (sizeof(Scalar) <= 16))
                                    ? 1
                                    : 0)>
struct Transpose2DBlockedScalar {
  static constexpr int kTile = 8;
  static constexpr bool kOuterCols = false;

  static void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                       Index dst_row_stride) {
    for (int r = 0; r < kTile; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (int c = 0; c < kTile; ++c) {
        dst[c * dst_row_stride + r] = srow[c];
      }
    }
  }
};

template <typename Scalar, typename Index>
struct Transpose2DBlockedScalar<Scalar, Index, 1> {
  static constexpr int kTile = 8;
  static constexpr bool kOuterCols = false;

  static void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                       Index dst_row_stride) {
    Scalar tile[kTile][kTile];
    for (int r = 0; r < kTile; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (int c = 0; c < kTile; ++c) {
        tile[c][r] = srow[c];
      }
    }
    for (int c = 0; c < kTile; ++c) {
      Scalar* drow = dst + c * dst_row_stride;
      for (int r = 0; r < kTile; ++r) {
        drow[r] = tile[c][r];
      }
    }
  }
};

template <typename Scalar, typename Index>
struct Transpose2DBlockedScalar<Scalar, Index, 2> {
  using Packet = typename packet_traits<Scalar>::type;
  static constexpr int kPacketSize = packet_traits<Scalar>::size;
  // Widen narrow 64-bit-element SIMD tiles (e.g. Packet2d/Packet4d) to 8x8 so each
  // 64-byte source cache line is consumed before sweeping across rows, staging
  // kPacketSize transposed destination rows (kTile packets) at a time so each
  // destination cache line is written contiguously.
  // Keep 32-bit-element tiles at their native packet width so 5..7-element strips stay
  // vectorized and tile alignment matches EIGEN_MAX_ALIGN_BYTES (e.g. 16 bytes on SSE2).
  static constexpr int kTile = (sizeof(Scalar) >= 8 && kPacketSize < 8 && (8 % kPacketSize) == 0) ? 8 : kPacketSize;
  static constexpr int kStrips = kTile / kPacketSize;
  static constexpr bool kOuterCols = true;

  static EIGEN_STRONG_INLINE void run_packet_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                  Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    PacketBlock<Packet, kPacketSize> block;
    EIGEN_UNROLL_LOOP
    for (int r = 0; r < kPacketSize; ++r) {
      block.packet[r] = ploadu<Packet>(src + r * src_row_stride);
    }
    ptranspose(block);
    EIGEN_UNROLL_LOOP
    for (int c = 0; c < kPacketSize; ++c) {
      pstoreu<Scalar>(dst + c * dst_row_stride, block.packet[c]);
    }
  }

  static EIGEN_STRONG_INLINE void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                           Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    EIGEN_IF_CONSTEXPR (kStrips == 1) {
      run_packet_tile(src, src_row_stride, dst, dst_row_stride);
    } else {
      for (int c = 0; c < kTile; c += kPacketSize) {
        Packet cols[kPacketSize][kStrips];
        for (int b = 0; b < kStrips; ++b) {
          PacketBlock<Packet, kPacketSize> block;
          for (int r = 0; r < kPacketSize; ++r) {
            block.packet[r] = ploadu<Packet>(src + (b * kPacketSize + r) * src_row_stride + c);
          }
          ptranspose(block);
          for (int j = 0; j < kPacketSize; ++j) {
            cols[j][b] = block.packet[j];
          }
        }
        for (int j = 0; j < kPacketSize; ++j) {
          Scalar* drow = dst + (c + j) * dst_row_stride;
          for (int b = 0; b < kStrips; ++b) {
            pstoreu<Scalar>(drow + b * kPacketSize, cols[j][b]);
          }
        }
      }
    }
  }
};

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed_impl(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                    Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, std::true_type) {
  Transpose2DBlockedScalar<Scalar, Index, 2>::run_packet_tile(src, src_row_stride, dst, dst_row_stride);
}

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed_impl(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                    Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, std::false_type) {
  EIGEN_UNROLL_LOOP
  for (int c = 0; c < C; ++c) {
    Scalar* drow = dst + c * dst_row_stride;
    EIGEN_UNROLL_LOOP
    for (int r = 0; r < R; ++r) {
      drow[r] = src[r * src_row_stride + c];
    }
  }
}

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                               Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
  transpose_small_fixed_impl<R, C>(
      src, src_row_stride, dst, dst_row_stride,
      bool_constant<(R == C && has_packet_transpose<Scalar>::value && packet_traits<Scalar>::size == R)>());
}

template <typename Scalar, typename Index>
void transpose_2d_blocked_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                                 Index dst_row_stride, Index dst_cols, Index src_cols) {
  using Tile = Transpose2DBlockedScalar<Scalar, Index>;
  constexpr int kTile = Tile::kTile;
  Index r_full = (dst_cols / kTile) * kTile;
  Index c_full = (src_cols / kTile) * kTile;

  auto run_partial_rect = [&](Index r0, Index r1, Index c0, Index c1) {
    for (Index r = r0; r < r1; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (Index c = c0; c < c1; ++c) {
        dst[c * dst_row_stride + r] = srow[c];
      }
    }
  };

  // Strip width for partial peels and tails (up to 32 elements, at least one
  // 64-byte cache line): bounds active source rows in SIMD column peels/tails
  // and active destination rows in the scalar/staged row tail.
  const Index kTailStrip = numext::mini<Index>(32, numext::maxi<Index>(kTile, static_cast<Index>(64 / sizeof(Scalar))));

  EIGEN_IF_CONSTEXPR (Tile::kOuterCols) {
    // Process short-row strips in kTile-wide row-outer chunks (contiguous source reads,
    // at most kTile active destination rows) and tall-column strips in r_strip-tall
    // column-outer chunks (contiguous destination writes, at most r_strip active source rows).
    auto run_partial_c = [&](Index r_lo, Index r_hi, Index c_lo, Index c_hi) {
      Index c0 = c_lo;
      for (; c_hi - c0 >= kTile; c0 += kTile) {
        run_partial_rect(r_lo, r_hi, c0, c0 + kTile);
      }
      if (c0 < c_hi) run_partial_rect(r_lo, r_hi, c0, c_hi);
    };
    // Widen the column-strip height when source rows are narrow (still well within
    // L1d without set-associativity conflicts) so sub-tile column peels and tails
    // (e.g. 5..7-element double strips) write longer contiguous destination runs.
    const size_t src_row_bytes = static_cast<size_t>(src_row_stride) * sizeof(Scalar);
    const size_t dst_row_bytes = static_cast<size_t>(dst_row_stride) * sizeof(Scalar);
    const Index r_strip = (src_row_bytes <= 64)
                              ? numext::maxi<Index>(kTailStrip, Index(128))
                              : ((src_row_bytes <= 512) ? numext::maxi<Index>(kTailStrip, Index(64)) : kTailStrip);
    auto run_partial_r = [&](Index r_lo, Index r_hi, Index c_lo, Index c_hi) {
      for (Index r0 = r_lo; r0 < r_hi;) {
        const Index r_end = (r_hi - r0 > r_strip) ? (r0 + r_strip) : r_hi;
        for (Index c = c_lo; c < c_hi; ++c) {
          Scalar* drow = dst + c * dst_row_stride;
          for (Index r = r0; r < r_end; ++r) {
            drow[r] = src[r * src_row_stride + c];
          }
        }
        r0 = r_end;
      }
    };

    // Peel a leading strip when an axis spans at least 512 bytes (8 cache lines)
    // and its row stride preserves kAlignBytes alignment (e.g. 16- or 32-byte-aligned
    // double allocations under SSE2/AVX2) so tiles do not straddle cache lines.
    constexpr int kAlignBytes = (kTile * sizeof(Scalar) < 64) ? int(kTile * sizeof(Scalar)) : 64;
    constexpr Index kAlignElems = Index(kAlignBytes / sizeof(Scalar));
    constexpr size_t kPeelMinBytes = 512;
    Index c_lead = 0;
    if (static_cast<size_t>(src_cols) * sizeof(Scalar) >= kPeelMinBytes && dst_cols >= kTile &&
        (src_row_bytes % kAlignBytes) == 0) {
      const Index lead = first_aligned<kAlignBytes>(src, kAlignElems);
      if (lead < kAlignElems) c_lead = lead;
    }
    Index r_lead = 0;
    if (static_cast<size_t>(dst_cols) * sizeof(Scalar) >= kPeelMinBytes && src_cols >= kTile &&
        (dst_row_bytes % kAlignBytes) == 0) {
      const Index lead = first_aligned<kAlignBytes>(dst, kAlignElems);
      if (lead < kAlignElems) r_lead = lead;
    }
    if (c_lead > 0 || r_lead > 0) {
      if (c_lead > 0) run_partial_r(Index(0), dst_cols, Index(0), c_lead);
      if (r_lead > 0) run_partial_c(Index(0), r_lead, c_lead, src_cols);
      src += r_lead * src_row_stride + c_lead;
      dst += c_lead * dst_row_stride + r_lead;
      dst_cols -= r_lead;
      src_cols -= c_lead;
      r_full = (dst_cols / kTile) * kTile;
      c_full = (src_cols / kTile) * kTile;
    }

    // Default to column-outer order to stream kTile contiguous destination rows
    // per column strip. When source rows are at least one 4 KiB page apart, switch
    // to row-outer order if the source stride dominates or c_full fits in one
    // 64-byte cache line so partial source lines are not evicted before reuse, and
    // group tiles into 64x64 macro-blocks whenever both axes exceed one strip.
    if (r_full > 0 && c_full > 0) {
      constexpr Index kBlock = (kTile < 64) ? Index((64 / kTile) * kTile) : Index(kTile);
      const bool r_outer = (src_row_bytes >= 4096) &&
                           (src_row_bytes > dst_row_bytes || static_cast<size_t>(c_full) * sizeof(Scalar) <= 64);
      const Index outer_len = r_outer ? r_full : c_full;
      const Index inner_len = r_outer ? c_full : r_full;
      const bool block_2d = (src_row_bytes >= 4096) && (outer_len > kTile) && (inner_len > kBlock);
      const Index step_outer = block_2d ? kBlock : outer_len;
      const Index step_inner = block_2d ? kBlock : inner_len;
      auto run_tiled = [&](auto run_tile_at) {
        for (Index ob = 0; ob < outer_len;) {
          const Index o_end = (outer_len - ob > step_outer) ? (ob + step_outer) : outer_len;
          for (Index ib = 0; ib < inner_len;) {
            const Index i_end = (inner_len - ib > step_inner) ? (ib + step_inner) : inner_len;
            for (Index o0 = ob; o0 < o_end; o0 += kTile) {
              for (Index i0 = ib; i0 < i_end; i0 += kTile) {
                run_tile_at(o0, i0);
              }
            }
            ib = i_end;
          }
          ob = o_end;
        }
      };
      if (r_outer) {
        run_tiled([&](Index r0, Index c0) {
          Tile::run_tile(src + r0 * src_row_stride + c0, src_row_stride, dst + c0 * dst_row_stride + r0,
                         dst_row_stride);
        });
      } else {
        run_tiled([&](Index c0, Index r0) {
          Tile::run_tile(src + r0 * src_row_stride + c0, src_row_stride, dst + c0 * dst_row_stride + r0,
                         dst_row_stride);
        });
      }
    }
    if (r_full < dst_cols) run_partial_c(r_full, dst_cols, Index(0), c_full);
    if (c_full < src_cols) run_partial_r(Index(0), dst_cols, c_full, src_cols);
  } else {
    // Scalar/staged 8x8 tiles keep r outer to read kTile contiguous source rows sequentially.
    for (Index r0 = 0; r0 < r_full; r0 += kTile) {
      for (Index c0 = 0; c0 < c_full; c0 += kTile) {
        Tile::run_tile(src + r0 * src_row_stride + c0, src_row_stride, dst + c0 * dst_row_stride + r0, dst_row_stride);
      }
      if (c_full < src_cols) {
        run_partial_rect(r0, r0 + kTile, c_full, src_cols);
      }
    }
    if (r_full < dst_cols) {
      for (Index c0 = 0; c0 < src_cols; c0 += kTailStrip) {
        run_partial_rect(r_full, dst_cols, c0, numext::mini(c0 + kTailStrip, src_cols));
      }
    }
  }
}

template <typename Scalar, typename Index>
struct Transpose2DKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols) {
    if (src_cols >= 8) {
      if (dst_cols == 2) {
        transpose_interleave_scalar<2>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 3) {
        transpose_interleave_scalar<3>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 4) {
        transpose_interleave_scalar<4>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
    }
    if (dst_cols >= 8) {
      if (src_cols == 2) {
        transpose_deinterleave_scalar<2>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 3) {
        transpose_deinterleave_scalar<3>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 4) {
        transpose_deinterleave_scalar<4>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
    }
    transpose_2d_blocked_scalar(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols);
  }
};

// 2D blocked copy where each logical element is `word_elems` contiguous scalars.
template <typename Scalar, typename Index>
struct Transpose2DWordsKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols, Index word_elems) {
    constexpr Index kTile = 8;
    if (static_cast<size_t>(word_elems) * sizeof(Scalar) < 64 && dst_row_stride > src_row_stride) {
      // Write consecutive sub-cache-line words sequentially along destination rows.
      for (Index c0 = 0; c0 < src_cols; c0 += kTile) {
        const Index c1 = numext::mini(c0 + kTile, src_cols);
        for (Index r0 = 0; r0 < dst_cols; r0 += kTile) {
          const Index r1 = numext::mini(r0 + kTile, dst_cols);
          for (Index c = c0; c < c1; ++c) {
            Scalar* drow = dst + c * dst_row_stride;
            for (Index r = r0; r < r1; ++r) {
              transpose_copy_contiguous(drow + r * word_elems, src + r * src_row_stride + c * word_elems, word_elems);
            }
          }
        }
      }
      return;
    }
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

template <typename OuterAxis, size_t kMaxDims, typename Index>
EIGEN_STRONG_INLINE void decode_outer_offsets(const array<OuterAxis, kMaxDims>& axes, int num_axes, Index idx,
                                              array<Index, kMaxDims>& coords, Index& src_off, Index& dst_off) {
  src_off = 0;
  dst_off = 0;
  for (int i = num_axes - 1; i >= 0; --i) {
    const Index coord = idx % axes[i].dim;
    idx /= axes[i].dim;
    coords[i] = coord;
    src_off += coord * axes[i].in_stride;
    dst_off += coord * axes[i].out_stride;
  }
}

template <typename OuterAxis, size_t kMaxDims, typename Index>
EIGEN_STRONG_INLINE void step_outer_offsets(const array<OuterAxis, kMaxDims>& axes, int num_axes,
                                            array<Index, kMaxDims>& coords, Index& src_off, Index& dst_off) {
  for (int i = num_axes - 1; i >= 0; --i) {
    if (++coords[i] < axes[i].dim) {
      src_off += axes[i].in_stride;
      dst_off += axes[i].out_stride;
      return;
    }
    coords[i] = 0;
    src_off -= axes[i].in_span;
    dst_off -= axes[i].out_span;
  }
}

// Invokes fn(src_off, dst_off) across [idx_begin, idx_end) without per-step division.
template <typename OuterAxis, size_t kMaxDims, typename Index, typename Fn>
EIGEN_STRONG_INLINE void for_each_outer_offset(const array<OuterAxis, kMaxDims>& axes, int num_axes, Index idx_begin,
                                               Index idx_end, Fn&& fn) {
  const Index count = idx_end - idx_begin;
  if (count <= 0) return;
  if (num_axes == 0) {
    fn(Index(0), Index(0));
    return;
  }
  if (num_axes == 1) {
    const Index in_s = axes[0].in_stride;
    const Index out_s = axes[0].out_stride;
    for (Index i = idx_begin; i < idx_end; ++i) {
      fn(i * in_s, i * out_s);
    }
    return;
  }
  array<Index, kMaxDims> coords;
  Index src_off = 0;
  Index dst_off = 0;
  decode_outer_offsets(axes, num_axes, idx_begin, coords, src_off, dst_off);
  for (Index i = 0;;) {
    fn(src_off, dst_off);
    if (++i == count) break;
    step_outer_offsets(axes, num_axes, coords, src_off, dst_off);
  }
}

template <typename Scalar, int NumDims, typename Index, typename KernelFn>
EIGEN_STRONG_INLINE void dispatch_over_slabs(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* s_base,
                                             Scalar* d_base, Index a_begin, Index a_end, Index b_begin, Index b_end,
                                             KernelFn&& kernel) {
  for_each_outer_offset(plan.above_b, plan.num_above_b, a_begin, a_end, [&](Index src_a, Index dst_a) {
    const Scalar* sa = s_base + src_a;
    Scalar* da = d_base + dst_a;
    for_each_outer_offset(plan.below_b, plan.num_below_b, b_begin, b_end,
                          [&](Index src_b, Index dst_b) { kernel(sa + src_b, da + dst_b); });
  });
}

template <int K, typename Scalar, int NumDims, typename Index>
EIGEN_STRONG_INLINE void dispatch_small_square(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* s_base,
                                               Scalar* d_base, Index a_begin, Index a_end, Index b_begin, Index b_end) {
  const Index src_rs = plan.src_row_stride;
  const Index dst_rs = plan.dst_row_stride;
  if (src_rs == K && dst_rs == K) {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end,
                        [&](const Scalar* s, Scalar* d) { transpose_small_fixed<K, K>(s, Index(K), d, Index(K)); });
  } else {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end,
                        [&](const Scalar* s, Scalar* d) { transpose_small_fixed<K, K>(s, src_rs, d, dst_rs); });
  }
}

// Page-strided source rows that pack several innermost middle-axis slices into
// one 64-byte line are transposed in strips over both the row and the middle
// axis. Returns the strip length along the middle axis (256 source bytes), or 0
// when the plan has no such layout.
template <typename Scalar, int NumDims, typename Index>
Index transpose_middle_axis_strip(const TensorTransposePlan<NumDims, Index>& plan) {
  if (plan.word_elems != 1 || plan.num_below_b == 0) return 0;
  if (static_cast<size_t>(plan.src_row_stride) * sizeof(Scalar) < 4096) return 0;
  const size_t b_stride_bytes =
      static_cast<size_t>(plan.below_b[static_cast<size_t>(plan.num_below_b - 1)].in_stride) * sizeof(Scalar);
  if (b_stride_bytes >= 64) return 0;
  return static_cast<Index>(numext::div_ceil<size_t>(256, b_stride_bytes));
}

template <typename Scalar, int NumDims, typename Index>
void execute_transpose_2d_range(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src, Scalar* dst,
                                Index a_begin, Index a_end, Index b_begin, Index b_end, Index r_begin, Index r_end,
                                Index c_begin, Index c_end) {
  const Index r_count = r_end - r_begin;
  const Index c_count = c_end - c_begin;
  const Index src_rs = plan.src_row_stride;
  const Index dst_rs = plan.dst_row_stride;
  const Scalar* s_base = src + r_begin * src_rs + c_begin * plan.word_elems;
  Scalar* d_base = dst + c_begin * dst_rs + r_begin * plan.word_elems;

  if (plan.word_elems != 1) {
    const Index word_elems = plan.word_elems;
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
      Transpose2DWordsKernel<Scalar, Index>::run(s, src_rs, d, dst_rs, r_count, c_count, word_elems);
    });
    return;
  }

  // Hoist kernel selection out of the outer/middle slab loops to avoid per-slice
  // dispatch overhead on batches of small matrices and deep reversals.
  if (r_count == c_count && r_count <= 4) {
    if (r_count == 2) {
      dispatch_small_square<2>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
    if (r_count == 3) {
      dispatch_small_square<3>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
    if (r_count == 4) {
      dispatch_small_square<4>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
  }
  constexpr Index kTile = Transpose2DBlockedScalar<Scalar, Index>::kTile;
  if (r_count < kTile && c_count < kTile) {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
      for (Index r = 0; r < r_count; ++r) {
        const Scalar* srow = s + r * src_rs;
        for (Index c = 0; c < c_count; ++c) {
          d[c * dst_rs + r] = srow[c];
        }
      }
    });
    return;
  }

  // Tile the row and middle axes into 256-byte strips (peeling dst to 64-byte
  // alignment when strides preserve it) to reuse source lines without 4 KiB TLB
  // scatter or split cache-line writes on 16- or 32-byte-aligned tensors.
  constexpr size_t kLineBytes = 64;
  constexpr size_t kStripBytes = 256;
  constexpr Index kLineElems = static_cast<Index>(kLineBytes / sizeof(Scalar));
  constexpr Index kLineDiv = (kLineElems > 0) ? kLineElems : Index(1);
  const Index r_strip = numext::maxi<Index>(kTile, (static_cast<Index>(kStripBytes / sizeof(Scalar)) / kTile) * kTile);
  const Index b_strip = transpose_middle_axis_strip<Scalar>(plan);
  if (b_strip > 0 && (b_end - b_begin) > 1 && r_count > r_strip) {
    bool can_peel = (kLineElems > 1) && (kLineBytes % sizeof(Scalar)) == 0 && (r_strip % kLineDiv) == 0 &&
                    (static_cast<size_t>(dst_rs) * sizeof(Scalar)) % kLineBytes == 0;
    for (int i = 0; can_peel && i < plan.num_below_b; ++i) {
      can_peel =
          (static_cast<size_t>(plan.below_b[static_cast<size_t>(i)].out_stride) * sizeof(Scalar)) % kLineBytes == 0;
    }
    for_each_outer_offset(plan.above_b, plan.num_above_b, a_begin, a_end, [&](Index src_a, Index dst_a) {
      const Scalar* sa = s_base + src_a;
      Scalar* da = d_base + dst_a;
      Index lead = 0;
      if (can_peel) {
        const Index aligned = first_aligned<static_cast<int>(kLineBytes)>(da, kLineElems);
        if (aligned > 0 && aligned < kLineElems) lead = aligned;
      }
      for (Index b0 = b_begin; b0 < b_end;) {
        const Index b1 = (b_end - b0 > b_strip) ? (b0 + b_strip) : b_end;
        for (Index r0 = 0; r0 < r_count;) {
          const Index step = (r0 == 0 && lead > 0) ? lead : r_strip;
          const Index r_len = (r_count - r0 > step) ? step : (r_count - r0);
          const Scalar* sr = sa + r0 * src_rs;
          Scalar* dr = da + r0;
          for_each_outer_offset(plan.below_b, plan.num_below_b, b0, b1, [&](Index src_b, Index dst_b) {
            Transpose2DKernel<Scalar, Index>::run(sr + src_b, src_rs, dr + dst_b, dst_rs, r_len, c_count);
          });
          r0 += r_len;
        }
        b0 = b1;
      }
    });
    return;
  }

  dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
    Transpose2DKernel<Scalar, Index>::run(s, src_rs, d, dst_rs, r_count, c_count);
  });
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
      execute_transpose_2d_range(plan, src, dst, Index(0), plan.total_above_b, Index(0), plan.total_below_b, Index(0),
                                 plan.dst_cols, Index(0), plan.src_cols);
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
  enum class Mode { kSerial, kAboveB, kCStrips, kRStrips, kBelowB, kWords };

  Mode mode = Mode::kSerial;
  Index strip_size = 0;
  Index num_strips = 1;
  Index total_units = 1;

  static size_t alignedStep(size_t unit_bytes, size_t align) {
    const size_t min_for_cacheline = numext::div_ceil<size_t>(64, numext::maxi<size_t>(1, unit_bytes));
    return numext::div_ceil<size_t>(min_for_cacheline, align) * align;
  }

  void recordIfBetter(Mode m, Index s_size, Index n_strips, Index units) {
    if (units > total_units) {
      mode = m;
      strip_size = s_size;
      num_strips = n_strips;
      total_units = units;
    }
  }

  bool tryStrips(Mode m, Index dim, size_t unit_bytes, size_t align, Index total_above_b, size_t want_units) {
    const size_t step = alignedStep(unit_bytes, align);
    const size_t dim_u = static_cast<size_t>(dim);
    const size_t nstrips_u = numext::div_ceil<size_t>(dim_u, step);
    if (nstrips_u < 2) return false;
    // Since nstrips_u >= 2, step < dim <= total_size and total_above_b * nstrips_u <= total_size.
    const Index s_size = static_cast<Index>(step);
    const Index n_strips = static_cast<Index>(nstrips_u);
    const Index units = total_above_b * n_strips;
    recordIfBetter(m, s_size, n_strips, units);
    return static_cast<size_t>(units) >= want_units;
  }

  // Units are page-sized strips of words in destination order: fine enough for
  // parallelFor to cut equal blocks at any thread count, and contiguous in dst.
  bool tryWords(const TensorTransposePlan<NumDims, Index>& plan, size_t scalar_bytes, size_t elem_bytes,
                size_t want_units) {
    if (plan.word_elems <= 1 || elem_bytes < 64) return false;
    constexpr size_t kStripBytes = 4096;
    const Index total_words = plan.total_above_b * plan.src_cols * plan.total_below_b * plan.dst_cols;
    const size_t line_elems = alignedStep(scalar_bytes, 1);
    const size_t word_u = static_cast<size_t>(plan.word_elems);
    const size_t s_u = numext::mini<size_t>(
        word_u, numext::div_ceil<size_t>(numext::div_ceil<size_t>(kStripBytes, scalar_bytes), line_elems) * line_elems);
    const size_t n_strips_u = numext::div_ceil<size_t>(word_u, s_u);
    // n_strips_u <= word_elems, so units <= total_size.
    const Index units = total_words * static_cast<Index>(n_strips_u);
    if (units < 2) return false;
    recordIfBetter(Mode::kWords, static_cast<Index>(s_u), static_cast<Index>(n_strips_u), units);
    return static_cast<size_t>(units) >= want_units;
  }

  template <typename Scalar>
  void init(const TensorTransposePlan<NumDims, Index>& plan, int max_threads) {
    if (max_threads <= 1) return;
    const size_t want_threads = static_cast<size_t>(max_threads);
    const size_t scalar_bytes = sizeof(Scalar);
    const size_t elem_bytes = static_cast<size_t>(plan.word_elems) * scalar_bytes;
    const size_t dst_row_bytes = static_cast<size_t>(plan.dst_row_stride) * scalar_bytes;
    const size_t below_row_bytes = static_cast<size_t>(plan.dst_cols) * elem_bytes;
    // Align scalar-transpose strips to the tile width; multi-scalar words are already contiguous runs.
    const size_t tile_align =
        (plan.word_elems == 1) ? static_cast<size_t>(Transpose2DBlockedScalar<Scalar, Index>::kTile) : size_t(1);

    // Large contiguous words (e.g. swapping small batch/time axes) are plain copies.
    if (elem_bytes >= 4096 && tryWords(plan, scalar_bytes, elem_bytes, want_threads * 4)) return;

    if (plan.total_above_b >= 2) {
      recordIfBetter(Mode::kAboveB, Index(1), Index(1), plan.total_above_b);
      // Require enough slabs for parallelFor to balance across threads while
      // keeping large batches of small matrices in single-call slab ranges.
      if (static_cast<size_t>(plan.total_above_b) >= want_threads * 32) return;
    }

    // With middle-axis strips, split across whole strips of that axis: each task
    // writes whole, contiguous output rows and keeps the full row range, which
    // the strip kernel needs.
    const Index b_strip = transpose_middle_axis_strip<Scalar>(plan);
    if (b_strip > 0 && tryStrips(Mode::kBelowB, plan.total_below_b, below_row_bytes, static_cast<size_t>(b_strip),
                                 plan.total_above_b, want_threads)) {
      return;
    }

    if (tryStrips(Mode::kCStrips, plan.src_cols, dst_row_bytes, tile_align, plan.total_above_b, want_threads * 2)) {
      return;
    }

    // Row strips write disjoint output elements even when middle axes are present.
    if (tryStrips(Mode::kRStrips, plan.dst_cols, elem_bytes, tile_align, plan.total_above_b, want_threads)) return;

    if (plan.total_below_b >= 2) {
      if (tryStrips(Mode::kBelowB, plan.total_below_b, below_row_bytes, 1, plan.total_above_b, want_threads)) return;
    }

    tryWords(plan, scalar_bytes, elem_bytes, want_threads * 4);
  }

  template <typename Scalar>
  void run_range(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src, Scalar* dst, Eigen::Index first,
                 Eigen::Index last) const {
    if (mode == Mode::kAboveB) {
      execute_transpose_2d_range(plan, src, dst, static_cast<Index>(first), static_cast<Index>(last), Index(0),
                                 plan.total_below_b, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      return;
    }

    if (mode == Mode::kWords) {
      array<Index, TensorTransposePlan<NumDims, Index>::kMaxDims> coords;
      Eigen::Index u = first;
      while (u < last) {
        const Index ws_begin = static_cast<Index>(u % num_strips);
        const Eigen::Index rem_in_word = static_cast<Eigen::Index>(num_strips - ws_begin);
        const Eigen::Index take = numext::mini<Eigen::Index>(last - u, rem_in_word);
        const Index w_lo = ws_begin * strip_size;
        const Index w_span = (take == rem_in_word) ? (plan.word_elems - w_lo) : static_cast<Index>(take) * strip_size;

        Index word_idx = static_cast<Index>(u / num_strips);
        const Index r = word_idx % plan.dst_cols;
        word_idx /= plan.dst_cols;
        const Index b = word_idx % plan.total_below_b;
        word_idx /= plan.total_below_b;
        const Index c = word_idx % plan.src_cols;
        const Index a = word_idx / plan.src_cols;

        Index src_a = 0, dst_a = 0, src_b = 0, dst_b = 0;
        if (plan.num_above_b > 0) decode_outer_offsets(plan.above_b, plan.num_above_b, a, coords, src_a, dst_a);
        if (plan.num_below_b > 0) decode_outer_offsets(plan.below_b, plan.num_below_b, b, coords, src_b, dst_b);
        const Index src_off = src_a + src_b + r * plan.src_row_stride + c * plan.word_elems + w_lo;
        const Index dst_off = dst_a + dst_b + c * plan.dst_row_stride + r * plan.word_elems + w_lo;
        transpose_copy_contiguous(dst + dst_off, src + src_off, w_span);
        u += take;
      }
      return;
    }

    const Index limit =
        (mode == Mode::kCStrips) ? plan.src_cols : ((mode == Mode::kRStrips) ? plan.dst_cols : plan.total_below_b);
    Eigen::Index u = first;
    while (u < last) {
      const Index a = static_cast<Index>(u / num_strips);
      const Index s_begin = static_cast<Index>(u % num_strips);
      const Eigen::Index rem_in_a = static_cast<Eigen::Index>(num_strips - s_begin);
      const Eigen::Index take = numext::mini<Eigen::Index>(last - u, rem_in_a);
      const Index lo = s_begin * strip_size;
      const Index hi = lo + ((take == rem_in_a) ? (limit - lo) : static_cast<Index>(take) * strip_size);
      if (mode == Mode::kCStrips) {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, Index(0), plan.total_below_b, Index(0), plan.dst_cols, lo,
                                   hi);
      } else if (mode == Mode::kRStrips) {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, Index(0), plan.total_below_b, lo, hi, Index(0),
                                   plan.src_cols);
      } else {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, lo, hi, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      }
      u += take;
    }
  }
};

template <typename Scalar, int NumDims, typename Index>
struct TensorTransposeExecutor<Scalar, NumDims, Index, ThreadPoolDevice> {
  using Plan = TensorTransposePlan<NumDims, Index>;
  using Partition = TransposeTaskPartition<NumDims, Index>;

  static TensorOpCost coeffCost(bool is_contiguous_or_word) {
    const double eb = static_cast<double>(sizeof(Scalar));
    const bool memory_bound =
        std::is_trivially_copyable<Scalar>::value && (is_contiguous_or_word || has_packet_transpose<Scalar>::value);
    return TensorOpCost(eb, eb, memory_bound ? 0.0 : 1.0);
  }

  static bool buildParallelPlan(const ThreadPoolDevice& device, const Plan& plan, Partition& part,
                                TensorOpCost& unit_cost) {
    const int max_threads = device.numThreads();
    if (max_threads <= 1) return false;
    const TensorOpCost cost = coeffCost(plan.word_elems > 1);
    if (TensorCostModel<ThreadPoolDevice>::numThreads(static_cast<double>(plan.total_size), cost, max_threads) <= 1) {
      return false;
    }
    part.template init<Scalar>(plan, max_threads);
    if (part.total_units <= 1) return false;
    unit_cost = cost * (static_cast<double>(plan.total_size) / static_cast<double>(part.total_units));
    return true;
  }

  static std::function<Eigen::Index(Eigen::Index)> contiguousAligner(Eigen::Index total) {
    return [total](Eigen::Index size) {
      constexpr Eigen::Index kAlign = static_cast<Eigen::Index>((64 + sizeof(Scalar) - 1) / sizeof(Scalar));
      return (total - size >= kAlign) ? (numext::div_ceil<Eigen::Index>(size, kAlign) * kAlign) : total;
    };
  }

  template <typename InDimensions>
  static void run(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                  int layout, const Scalar* src, Scalar* dst) {
    Plan plan;
    plan.build(in_dims, shuffle, layout);
    if (plan.kind == Plan::Kind::kContiguous1D) {
      EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
        device.memcpy(static_cast<void*>(dst), static_cast<const void*>(src),
                      static_cast<size_t>(plan.total_size) * sizeof(Scalar));
        return;
      }
      const Eigen::Index total = static_cast<Eigen::Index>(plan.total_size);
      device.parallelFor(total, coeffCost(true), contiguousAligner(total),
                         [src, dst](Eigen::Index first, Eigen::Index last) {
                           transpose_copy_contiguous(dst + first, src + first, static_cast<Index>(last - first));
                         });
      return;
    }
    Partition part;
    TensorOpCost unit_cost;
    if (plan.kind != Plan::Kind::kTranspose2D || !buildParallelPlan(device, plan, part, unit_cost)) {
      execute_transpose_plan_single_thread(plan, src, dst);
      return;
    }
    device.parallelFor(static_cast<Eigen::Index>(part.total_units), unit_cost,
                       [&plan, &part, src, dst](Eigen::Index first, Eigen::Index last) {
                         part.run_range(plan, src, dst, first, last);
                       });
  }

  template <typename InDimensions, typename DoneCallback>
  static void runAsync(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                       int layout, const Scalar* src, Scalar* dst, DoneCallback done) {
    Plan plan;
    plan.build(in_dims, shuffle, layout);
    if (plan.kind == Plan::Kind::kContiguous1D) {
      const Eigen::Index total = static_cast<Eigen::Index>(plan.total_size);
      device.parallelForAsync(
          total, coeffCost(true), contiguousAligner(total),
          [src, dst](Eigen::Index first, Eigen::Index last) {
            transpose_copy_contiguous(dst + first, src + first, static_cast<Index>(last - first));
          },
          std::move(done));
      return;
    }
    Partition part;
    TensorOpCost unit_cost;
    if (plan.kind != Plan::Kind::kTranspose2D || !buildParallelPlan(device, plan, part, unit_cost)) {
      execute_transpose_plan_single_thread(plan, src, dst);
      done();
      return;
    }
    const Eigen::Index total_units = static_cast<Eigen::Index>(part.total_units);
    device.parallelForAsync(
        total_units, unit_cost,
        [plan, part, src, dst](Eigen::Index first, Eigen::Index last) { part.run_range(plan, src, dst, first, last); },
        std::move(done));
  }
};

#endif  // !EIGEN_GPU_COMPILE_PHASE && !__SYCL_DEVICE_ONLY__

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H
