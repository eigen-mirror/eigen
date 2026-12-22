// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2014 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#include <Eigen/Tensor>

using Eigen::array;
using Eigen::Tensor;

template <int DataLayout>
static void test_simple_shuffling() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();
  array<ptrdiff_t, 4> shuffles;
  shuffles[0] = 0;
  shuffles[1] = 1;
  shuffles[2] = 2;
  shuffles[3] = 3;

  Tensor<float, 4, DataLayout> no_shuffle;
  no_shuffle = tensor.shuffle(shuffles);

  VERIFY_IS_EQUAL(no_shuffle.dimension(0), 2);
  VERIFY_IS_EQUAL(no_shuffle.dimension(1), 3);
  VERIFY_IS_EQUAL(no_shuffle.dimension(2), 5);
  VERIFY_IS_EQUAL(no_shuffle.dimension(3), 7);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 5; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), no_shuffle(i, j, k, l));
        }
      }
    }
  }

  shuffles[0] = 2;
  shuffles[1] = 3;
  shuffles[2] = 1;
  shuffles[3] = 0;
  Tensor<float, 4, DataLayout> shuffle;
  shuffle = tensor.shuffle(shuffles);

  VERIFY_IS_EQUAL(shuffle.dimension(0), 5);
  VERIFY_IS_EQUAL(shuffle.dimension(1), 7);
  VERIFY_IS_EQUAL(shuffle.dimension(2), 3);
  VERIFY_IS_EQUAL(shuffle.dimension(3), 2);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 5; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), shuffle(k, l, j, i));
        }
      }
    }
  }
}

template <int DataLayout>
static void test_expr_shuffling() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();

  array<ptrdiff_t, 4> shuffles;
  shuffles[0] = 2;
  shuffles[1] = 3;
  shuffles[2] = 1;
  shuffles[3] = 0;
  Tensor<float, 4, DataLayout> expected;
  expected = tensor.shuffle(shuffles);

  Tensor<float, 4, DataLayout> result(5, 7, 3, 2);

  array<ptrdiff_t, 4> src_slice_dim{{2, 3, 1, 7}};
  array<ptrdiff_t, 4> src_slice_start{{0, 0, 0, 0}};
  array<ptrdiff_t, 4> dst_slice_dim{{1, 7, 3, 2}};
  array<ptrdiff_t, 4> dst_slice_start{{0, 0, 0, 0}};

  for (int i = 0; i < 5; ++i) {
    result.slice(dst_slice_start, dst_slice_dim) = tensor.slice(src_slice_start, src_slice_dim).shuffle(shuffles);
    src_slice_start[2] += 1;
    dst_slice_start[0] += 1;
  }

  VERIFY_IS_EQUAL(result.dimension(0), 5);
  VERIFY_IS_EQUAL(result.dimension(1), 7);
  VERIFY_IS_EQUAL(result.dimension(2), 3);
  VERIFY_IS_EQUAL(result.dimension(3), 2);

  for (int i = 0; i < expected.dimension(0); ++i) {
    for (int j = 0; j < expected.dimension(1); ++j) {
      for (int k = 0; k < expected.dimension(2); ++k) {
        for (int l = 0; l < expected.dimension(3); ++l) {
          VERIFY_IS_EQUAL(result(i, j, k, l), expected(i, j, k, l));
        }
      }
    }
  }

  dst_slice_start[0] = 0;
  result.setRandom();
  for (int i = 0; i < 5; ++i) {
    result.slice(dst_slice_start, dst_slice_dim) = tensor.shuffle(shuffles).slice(dst_slice_start, dst_slice_dim);
    dst_slice_start[0] += 1;
  }

  for (int i = 0; i < expected.dimension(0); ++i) {
    for (int j = 0; j < expected.dimension(1); ++j) {
      for (int k = 0; k < expected.dimension(2); ++k) {
        for (int l = 0; l < expected.dimension(3); ++l) {
          VERIFY_IS_EQUAL(result(i, j, k, l), expected(i, j, k, l));
        }
      }
    }
  }
}

template <int DataLayout>
static void test_shuffling_as_value() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();
  array<ptrdiff_t, 4> shuffles;
  shuffles[2] = 0;
  shuffles[3] = 1;
  shuffles[1] = 2;
  shuffles[0] = 3;
  Tensor<float, 4, DataLayout> shuffle(5, 7, 3, 2);
  shuffle.shuffle(shuffles) = tensor;

  VERIFY_IS_EQUAL(shuffle.dimension(0), 5);
  VERIFY_IS_EQUAL(shuffle.dimension(1), 7);
  VERIFY_IS_EQUAL(shuffle.dimension(2), 3);
  VERIFY_IS_EQUAL(shuffle.dimension(3), 2);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 5; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), shuffle(k, l, j, i));
        }
      }
    }
  }

  array<ptrdiff_t, 4> no_shuffle;
  no_shuffle[0] = 0;
  no_shuffle[1] = 1;
  no_shuffle[2] = 2;
  no_shuffle[3] = 3;
  Tensor<float, 4, DataLayout> shuffle2(5, 7, 3, 2);
  shuffle2.shuffle(shuffles) = tensor.shuffle(no_shuffle);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 7; ++j) {
      for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 2; ++l) {
          VERIFY_IS_EQUAL(shuffle2(i, j, k, l), shuffle(i, j, k, l));
        }
      }
    }
  }
}

template <int DataLayout>
static void test_shuffle_unshuffle() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();

  // Choose a random permutation.
  array<ptrdiff_t, 4> shuffles;
  for (int i = 0; i < 4; ++i) {
    shuffles[static_cast<std::size_t>(i)] = i;
  }
  array<ptrdiff_t, 4> shuffles_inverse;
  for (int i = 0; i < 4; ++i) {
    const ptrdiff_t index = internal::random<ptrdiff_t>(i, 3);
    shuffles_inverse[static_cast<std::size_t>(shuffles[static_cast<std::size_t>(index)])] = i;
    std::swap(shuffles[static_cast<std::size_t>(i)], shuffles[static_cast<std::size_t>(index)]);
  }

  Tensor<float, 4, DataLayout> shuffle;
  shuffle = tensor.shuffle(shuffles).shuffle(shuffles_inverse);

  VERIFY_IS_EQUAL(shuffle.dimension(0), 2);
  VERIFY_IS_EQUAL(shuffle.dimension(1), 3);
  VERIFY_IS_EQUAL(shuffle.dimension(2), 5);
  VERIFY_IS_EQUAL(shuffle.dimension(3), 7);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 5; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), shuffle(i, j, k, l));
        }
      }
    }
  }
}

template <int DataLayout>
static void test_empty_shuffling() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 0, 7);
  tensor.setRandom();
  array<ptrdiff_t, 4> shuffles;
  shuffles[0] = 0;
  shuffles[1] = 1;
  shuffles[2] = 2;
  shuffles[3] = 3;

  Tensor<float, 4, DataLayout> no_shuffle;
  no_shuffle = tensor.shuffle(shuffles);

  VERIFY_IS_EQUAL(no_shuffle.dimension(0), 2);
  VERIFY_IS_EQUAL(no_shuffle.dimension(1), 3);
  VERIFY_IS_EQUAL(no_shuffle.dimension(2), 0);
  VERIFY_IS_EQUAL(no_shuffle.dimension(3), 7);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 0; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), no_shuffle(i, j, k, l));
        }
      }
    }
  }

  shuffles[0] = 2;
  shuffles[1] = 3;
  shuffles[2] = 1;
  shuffles[3] = 0;
  Tensor<float, 4, DataLayout> shuffle;
  shuffle = tensor.shuffle(shuffles);

  VERIFY_IS_EQUAL(shuffle.dimension(0), 0);
  VERIFY_IS_EQUAL(shuffle.dimension(1), 7);
  VERIFY_IS_EQUAL(shuffle.dimension(2), 3);
  VERIFY_IS_EQUAL(shuffle.dimension(3), 2);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 0; ++k) {
        for (int l = 0; l < 7; ++l) {
          VERIFY_IS_EQUAL(tensor(i, j, k, l), shuffle(k, l, j, i));
        }
      }
    }
  }
}

// Regression: a scalar-changing consumer (here `.cast<double>()`) sits above
// shuffle in the assign. Before TensorConversionOp::block dropped the
// forwarded destination on a non-degenerate cast, shuffle's prepareStorage
// would reuse a double-sized buffer as int storage (assert in debug,
// corruption in release). Mirrors test_concatenation_through_cast.
template <int DataLayout>
static void test_shuffling_through_cast() {
  Tensor<int, 2, DataLayout> src(2, 3);
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 2; ++i) src(i, j) = i + 1 + 10 * j;
  }
  array<ptrdiff_t, 2> shuffles{1, 0};
  Tensor<double, 2, DataLayout> out(3, 2);
  out = src.shuffle(shuffles).template cast<double>();
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 2; ++i) {
      VERIFY_IS_APPROX(out(j, i), static_cast<double>(src(i, j)));
    }
  }
}

template <typename T, int DataLayout>
static void test_shuffling_packet_paths() {
  // Sizes with partial-packet tails; expression-sourced reads so the packet
  // path (not the block path) is exercised, sweeping permutations that
  // preserve and that shuffle the inner dimension.
  Tensor<T, 3, DataLayout> tensor(17, 5, 7);
  tensor.setRandom();

  const ptrdiff_t perms[][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {2, 1, 0}, {1, 2, 0}, {2, 0, 1}};
  for (const auto& p : perms) {
    array<ptrdiff_t, 3> shuffle{{p[0], p[1], p[2]}};

    // Expression-sourced: the argument has no raw buffer, so the shuffle
    // cannot use its block path and must serve packets.
    Tensor<T, 3, DataLayout> result = (tensor * tensor.constant(T(2))).shuffle(shuffle);
    for (Index i = 0; i < result.dimension(0); ++i) {
      for (Index j = 0; j < result.dimension(1); ++j) {
        for (Index k = 0; k < result.dimension(2); ++k) {
          array<Index, 3> out_idx{{i, j, k}};
          array<Index, 3> in_idx;
          in_idx[static_cast<std::size_t>(p[0])] = i;
          in_idx[static_cast<std::size_t>(p[1])] = j;
          in_idx[static_cast<std::size_t>(p[2])] = k;
          VERIFY_IS_EQUAL(result(out_idx), T(2) * tensor(in_idx[0], in_idx[1], in_idx[2]));
        }
      }
    }

    // Lvalue: writePacket through the shuffled destination.
    Tensor<T, 3, DataLayout> dst(17, 5, 7);
    dst.setZero();
    array<Index, 3> dst_dims{{17, 5, 7}};
    Tensor<T, 3, DataLayout> src(dst_dims[static_cast<std::size_t>(p[0])], dst_dims[static_cast<std::size_t>(p[1])],
                                 dst_dims[static_cast<std::size_t>(p[2])]);
    src.setRandom();
    array<Index, 3> no_strides{{1, 1, 1}};
    // Unit striding keeps packet access but disables block evaluation.
    dst.shuffle(shuffle) = src.stride(no_strides);
    for (Index i = 0; i < src.dimension(0); ++i) {
      for (Index j = 0; j < src.dimension(1); ++j) {
        for (Index k = 0; k < src.dimension(2); ++k) {
          array<Index, 3> in_idx;
          in_idx[static_cast<std::size_t>(p[0])] = i;
          in_idx[static_cast<std::size_t>(p[1])] = j;
          in_idx[static_cast<std::size_t>(p[2])] = k;
          VERIFY_IS_EQUAL(src(i, j, k), dst(in_idx[0], in_idx[1], in_idx[2]));
        }
      }
    }
  }
}

template <typename T, int DataLayout>
static void test_identity_shuffling_without_impl_packet_access() {
  Tensor<T, 3, DataLayout> tensor(17, 5, 7);
  tensor.setRandom();
  const Eigen::TensorRef<const Tensor<T, 3, DataLayout>> ref(tensor);
  array<ptrdiff_t, 3> identity{{0, 1, 2}};

  // Adding zero passes a null destination pointer to the shuffle evaluator so the
  // raw-buffer fast path does not bypass PacketLoader<..., false>.
  Tensor<T, 3, DataLayout> result = ref.shuffle(identity) + tensor.constant(T(0));
  for (Index i = 0; i < result.size(); ++i) {
    VERIFY_IS_EQUAL(result.coeff(i), tensor.coeff(i));
  }
}

struct NonDefaultTrivialScalar {
  int v;
  explicit NonDefaultTrivialScalar(int x) : v(x) {}
  bool operator==(const NonDefaultTrivialScalar& other) const { return v == other.v; }
};

inline std::ostream& operator<<(std::ostream& os, const NonDefaultTrivialScalar& s) { return os << s.v; }

template <typename T>
static T make_test_val(Index i) {
  return static_cast<T>((i * 37 + 11) % 251);
}

template <>
std::complex<double> make_test_val<std::complex<double>>(Index i) {
  return std::complex<double>(static_cast<double>((i * 13 + 3) % 97), static_cast<double>((i * 29 + 5) % 89));
}

template <>
std::string make_test_val<std::string>(Index i) {
  return "v" + std::to_string(i);
}

template <typename T, int N, int DataLayout>
static void check_raw_shuffle(const DSizes<Index, N>& dims, const array<int, N>& perm) {
  DSizes<Index, N> out_dims;
  for (int i = 0; i < N; ++i) out_dims[i] = dims[perm[i]];

  const Index total = dims.TotalSize();
  const T kGuard = make_test_val<T>(999);
  std::vector<T> in_buf(static_cast<size_t>(total + 4), kGuard);
  std::vector<T> out_buf(static_cast<size_t>(total + 4), kGuard);
  for (Index i = 0; i < total; ++i) in_buf[static_cast<size_t>(i + 1)] = make_test_val<T>(i);

  Eigen::TensorMap<Eigen::Tensor<const T, N, DataLayout>> in_map(in_buf.data() + 1, dims);
  Eigen::TensorMap<Eigen::Tensor<T, N, DataLayout>> out_map(out_buf.data() + 1, out_dims);
  out_map = in_map.shuffle(perm);

  array<Index, N> in_strides, out_strides;
  const bool rm = (DataLayout == RowMajor);
  in_strides[rm ? N - 1 : 0] = 1;
  out_strides[rm ? N - 1 : 0] = 1;
  for (int k = 1; k < N; ++k) {
    const int d = rm ? (N - 1 - k) : k;
    const int prev = rm ? (d + 1) : (d - 1);
    in_strides[d] = in_strides[prev] * dims[prev];
    out_strides[d] = out_strides[prev] * out_dims[prev];
  }
  for (Index o = 0; o < total; ++o) {
    Index rem = o, s = 0;
    for (int k = 0; k < N; ++k) {
      const int d = rm ? k : (N - 1 - k);
      const Index coord = rem / out_strides[d];
      rem -= coord * out_strides[d];
      s += coord * in_strides[perm[d]];
    }
    VERIFY_IS_EQUAL(out_buf[static_cast<size_t>(o + 1)], in_buf[static_cast<size_t>(s + 1)]);
  }
  VERIFY_IS_EQUAL(out_buf[0], kGuard);
  VERIFY_IS_EQUAL(out_buf[static_cast<size_t>(total + 1)], kGuard);
}

template <typename T, int DataLayout>
static void check_2d_and_4d_raw() {
  check_raw_shuffle<T, 2, DataLayout>(DSizes<Index, 2>(19, 23), array<int, 2>{1, 0});
  for (int c = 2; c <= 5; ++c) {
    check_raw_shuffle<T, 4, DataLayout>(DSizes<Index, 4>(2, c, 9, 11), array<int, 4>{0, 2, 3, 1});
    check_raw_shuffle<T, 4, DataLayout>(DSizes<Index, 4>(2, 9, 11, c), array<int, 4>{0, 3, 1, 2});
  }
}

template <int DataLayout>
static void test_shuffling_raw_fast_path() {
  check_raw_shuffle<uint16_t, 1, DataLayout>(DSizes<Index, 1>(19), array<int, 1>{0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(1, 1, 1), array<int, 3>{2, 0, 1});
  check_2d_and_4d_raw<uint8_t, DataLayout>();
  check_2d_and_4d_raw<uint16_t, DataLayout>();
  check_2d_and_4d_raw<numext::int32_t, DataLayout>();
  check_2d_and_4d_raw<float, DataLayout>();
  check_2d_and_4d_raw<double, DataLayout>();
  check_raw_shuffle<std::complex<double>, 2, DataLayout>(DSizes<Index, 2>(9, 11), array<int, 2>{1, 0});
  check_raw_shuffle<std::string, 2, DataLayout>(DSizes<Index, 2>(9, 11), array<int, 2>{1, 0});

  // Trivially copyable scalar without a default constructor must bypass staged stack tiles.
  {
    const DSizes<Index, 2> dims(9, 11);
    const DSizes<Index, 2> out_dims(11, 9);
    std::vector<NonDefaultTrivialScalar> in_buf;
    std::vector<NonDefaultTrivialScalar> out_buf(static_cast<size_t>(dims.TotalSize()), NonDefaultTrivialScalar(-1));
    in_buf.reserve(static_cast<size_t>(dims.TotalSize()));
    for (int i = 0; i < static_cast<int>(dims.TotalSize()); ++i) in_buf.emplace_back(i * 7 + 3);
    Eigen::TensorMap<Eigen::Tensor<const NonDefaultTrivialScalar, 2, DataLayout>> in_map(in_buf.data(), dims);
    Eigen::TensorMap<Eigen::Tensor<NonDefaultTrivialScalar, 2, DataLayout>> out_map(out_buf.data(), out_dims);
    out_map = in_map.shuffle(array<int, 2>{1, 0});
    for (Index i = 0; i < 9; ++i)
      for (Index j = 0; j < 11; ++j) VERIFY_IS_EQUAL(out_map(j, i), in_map(i, j));
  }

  for (int k = 2; k <= 4; ++k) {
    check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(17, k, k), array<int, 3>{0, 2, 1});
    check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(k, k, 17), array<int, 3>{1, 0, 2});
    check_raw_shuffle<double, 3, DataLayout>(DSizes<Index, 3>(17, k, k), array<int, 3>{0, 2, 1});
  }

  // Cover sub-tile (5..7) strips, alignment peeling (offset +1 with 64-byte-multiple
  // strides), page-strided 64x64 macro-blocks, and both combined (including single-axis
  // peels and sizes that stay above 64 rows after peeling for 16-wide float tiles).
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(7, 73), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(73, 7), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(6, 137), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(137, 6), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(5, 128), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(64, 137), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(137, 64), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(7, 73), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(73, 7), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(6, 137), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(72, 128), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(72, 129), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(72, 512), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(144, 528), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(528, 144), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(145, 528), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(528, 145), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(144, 529), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(529, 144), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(73, 521), array<int, 2>{1, 0});
  check_raw_shuffle<double, 2, DataLayout>(DSizes<Index, 2>(521, 73), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(72, 128), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(144, 1040), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(1040, 144), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(81, 1031), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(1031, 81), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(32, 1088), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(1088, 32), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(33, 1089), array<int, 2>{1, 0});
  check_raw_shuffle<float, 2, DataLayout>(DSizes<Index, 2>(1089, 33), array<int, 2>{1, 0});

  // Page-strided transposes whose fastest-varying middle axis shares a 64-byte
  // cache line, covering peeled and unpeeled strips across both layouts
  // (including outer axes and multi-axis middle loops).
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(128, 129, 8), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(8, 129, 128), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(131, 130, 9), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(9, 130, 131), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(131, 260, 4), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(4, 260, 131), array<int, 3>{2, 1, 0});
  check_raw_shuffle<float, 5, DataLayout>(DSizes<Index, 5>(2, 2, 80, 129, 8), array<int, 5>{0, 4, 1, 3, 2});
  check_raw_shuffle<float, 5, DataLayout>(DSizes<Index, 5>(8, 129, 80, 2, 2), array<int, 5>{2, 1, 3, 0, 4});
  check_raw_shuffle<float, 5, DataLayout>(DSizes<Index, 5>(2, 2, 88, 130, 8), array<int, 5>{0, 4, 1, 3, 2});
  check_raw_shuffle<float, 5, DataLayout>(DSizes<Index, 5>(8, 130, 88, 2, 2), array<int, 5>{2, 1, 3, 0, 4});
  check_raw_shuffle<double, 3, DataLayout>(DSizes<Index, 3>(64, 130, 4), array<int, 3>{2, 1, 0});
  check_raw_shuffle<double, 3, DataLayout>(DSizes<Index, 3>(4, 130, 64), array<int, 3>{2, 1, 0});
  check_raw_shuffle<double, 3, DataLayout>(DSizes<Index, 3>(67, 130, 5), array<int, 3>{2, 1, 0});
  check_raw_shuffle<double, 3, DataLayout>(DSizes<Index, 3>(5, 130, 67), array<int, 3>{2, 1, 0});

  check_raw_shuffle<float, 4, DataLayout>(DSizes<Index, 4>(1, 7, 1, 13), array<int, 4>{3, 1, 0, 2});
  check_raw_shuffle<uint16_t, 5, DataLayout>(DSizes<Index, 5>(2, 3, 4, 5, 6), array<int, 5>{3, 0, 4, 1, 2});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(5, 11, 7), array<int, 3>{0, 2, 1});
  check_raw_shuffle<float, 3, DataLayout>(DSizes<Index, 3>(5, 11, 7), array<int, 3>{1, 0, 2});

  // Identity shuffle in-place and overlapping .eval() fallback.
  Eigen::Tensor<int, 2, DataLayout> self(4, 6);
  for (Index i = 0; i < self.size(); ++i) self.data()[i] = static_cast<int>(i);
  self = self.shuffle(array<int, 2>{0, 1});
  for (Index i = 0; i < self.size(); ++i) VERIFY_IS_EQUAL(self.data()[i], static_cast<int>(i));

  std::vector<int> shared(64);
  for (int i = 0; i < 64; ++i) shared[static_cast<size_t>(i)] = i;
  Eigen::TensorMap<Eigen::Tensor<int, 2, DataLayout>> src_view(shared.data(), 4, 6);
  Eigen::TensorMap<Eigen::Tensor<int, 2, DataLayout>> dst_view(shared.data() + 12, 6, 4);
  Eigen::Tensor<int, 2, DataLayout> src_copy = src_view;
  dst_view = src_view.shuffle(array<int, 2>{1, 0}).eval();
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 6; ++j) VERIFY_IS_EQUAL(dst_view(j, i), src_copy(i, j));

  // Non-identity singleton permutation over identical storage hits the overlap fallback directly.
  Eigen::TensorMap<Eigen::Tensor<int, 4, DataLayout>> ov_src(shared.data(), 1, 4, 1, 6);
  Eigen::TensorMap<Eigen::Tensor<int, 4, DataLayout>> ov_dst(shared.data(), 1, 1, 4, 6);
  Eigen::Tensor<int, 4, DataLayout> ov_expected = ov_src;
  ov_dst = ov_src.shuffle(array<int, 4>{0, 2, 1, 3});
  for (Index i = 0; i < ov_dst.size(); ++i) VERIFY_IS_EQUAL(ov_dst.data()[i], ov_expected.data()[i]);
}

EIGEN_DECLARE_TEST(tensor_shuffling) {
  CALL_SUBTEST(test_simple_shuffling<ColMajor>());
  CALL_SUBTEST(test_simple_shuffling<RowMajor>());
  CALL_SUBTEST(test_expr_shuffling<ColMajor>());
  CALL_SUBTEST(test_expr_shuffling<RowMajor>());
  CALL_SUBTEST(test_shuffling_as_value<ColMajor>());
  CALL_SUBTEST(test_shuffling_as_value<RowMajor>());
  CALL_SUBTEST(test_shuffle_unshuffle<ColMajor>());
  CALL_SUBTEST(test_shuffle_unshuffle<RowMajor>());
  CALL_SUBTEST(test_empty_shuffling<ColMajor>());
  CALL_SUBTEST(test_empty_shuffling<RowMajor>());
  CALL_SUBTEST(test_shuffling_through_cast<ColMajor>());
  CALL_SUBTEST(test_shuffling_through_cast<RowMajor>());
  CALL_SUBTEST((test_shuffling_packet_paths<float, ColMajor>()));
  CALL_SUBTEST((test_shuffling_packet_paths<float, RowMajor>()));
  CALL_SUBTEST((test_shuffling_packet_paths<double, ColMajor>()));
  CALL_SUBTEST((test_shuffling_packet_paths<double, RowMajor>()));
  CALL_SUBTEST((test_identity_shuffling_without_impl_packet_access<float, ColMajor>()));
  CALL_SUBTEST((test_identity_shuffling_without_impl_packet_access<float, RowMajor>()));
  CALL_SUBTEST(test_shuffling_raw_fast_path<ColMajor>());
  CALL_SUBTEST(test_shuffling_raw_fast_path<RowMajor>());
}
