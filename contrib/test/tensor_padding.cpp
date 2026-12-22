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
#include "tensor_overflow_test_helpers.h"

#include <Eigen/Tensor>

using Eigen::Tensor;

template <int DataLayout>
static void test_simple_padding() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();

  array<std::pair<ptrdiff_t, ptrdiff_t>, 4> paddings;
  paddings[0] = std::make_pair(0, 0);
  paddings[1] = std::make_pair(2, 1);
  paddings[2] = std::make_pair(3, 4);
  paddings[3] = std::make_pair(0, 0);

  Tensor<float, 4, DataLayout> padded;
  padded = tensor.pad(paddings);

  VERIFY_IS_EQUAL(padded.dimension(0), 2 + 0);
  VERIFY_IS_EQUAL(padded.dimension(1), 3 + 3);
  VERIFY_IS_EQUAL(padded.dimension(2), 5 + 7);
  VERIFY_IS_EQUAL(padded.dimension(3), 7 + 0);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 6; ++j) {
      for (int k = 0; k < 12; ++k) {
        for (int l = 0; l < 7; ++l) {
          if (j >= 2 && j < 5 && k >= 3 && k < 8) {
            VERIFY_IS_EQUAL(padded(i, j, k, l), tensor(i, j - 2, k - 3, l));
          } else {
            VERIFY_IS_EQUAL(padded(i, j, k, l), 0.0f);
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_padded_expr() {
  Tensor<float, 4, DataLayout> tensor(2, 3, 5, 7);
  tensor.setRandom();

  array<std::pair<ptrdiff_t, ptrdiff_t>, 4> paddings;
  paddings[0] = std::make_pair(0, 0);
  paddings[1] = std::make_pair(2, 1);
  paddings[2] = std::make_pair(3, 4);
  paddings[3] = std::make_pair(0, 0);

  Eigen::DSizes<ptrdiff_t, 2> reshape_dims;
  reshape_dims[0] = 12;
  reshape_dims[1] = 84;

  Tensor<float, 2, DataLayout> result;
  result = tensor.pad(paddings).reshape(reshape_dims);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 6; ++j) {
      for (int k = 0; k < 12; ++k) {
        for (int l = 0; l < 7; ++l) {
          const float result_value =
              DataLayout == ColMajor ? result(i + 2 * j, k + 12 * l) : result(j + 6 * i, l + 7 * k);
          if (j >= 2 && j < 5 && k >= 3 && k < 8) {
            VERIFY_IS_EQUAL(result_value, tensor(i, j - 2, k - 3, l));
          } else {
            VERIFY_IS_EQUAL(result_value, 0.0f);
          }
        }
      }
    }
  }
}

// Regression: a scalar-changing consumer (here `.cast<double>()`) sits above
// pad in the assign. Before TensorConversionOp::block dropped the forwarded
// destination on a non-degenerate cast, pad's prepareStorage would reuse a
// double-sized buffer as int storage (assert in debug, corruption in
// release). Mirrors test_concatenation_through_cast.
template <int DataLayout>
static void test_padding_through_cast() {
  Tensor<int, 2, DataLayout> src(2, 3);
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 2; ++i) src(i, j) = i + 1 + 10 * j;
  }
  array<std::pair<ptrdiff_t, ptrdiff_t>, 2> paddings;
  paddings[0] = std::make_pair(1, 1);
  paddings[1] = std::make_pair(0, 0);
  Tensor<double, 2, DataLayout> out(4, 3);
  out = src.pad(paddings).template cast<double>();
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 4; ++i) {
      const double expected = (i >= 1 && i < 3) ? static_cast<double>(src(i - 1, j)) : 0.0;
      VERIFY_IS_APPROX(out(i, j), expected);
    }
  }
}

// Negative amounts crop. Checks every coefficient against out(i, j) = in(i - before_0, j - before_1), or the padding
// value where that lies outside the input, through the block path (the input has raw access), the packet path (a
// product with 1 has none) and a reduction.
template <int DataLayout>
static void test_padding_crops() {
  constexpr int kRows = 6, kCols = 9;
  Tensor<float, 2, DataLayout> input(kRows, kCols);
  for (int j = 0; j < kCols; ++j) {
    for (int i = 0; i < kRows; ++i) input(i, j) = float(1 + i + kRows * j);
  }
  const float pad_value = -1.0f;
  using Padding = array<std::pair<int, int>, 2>;
  const auto check = [&](const Padding& padding) {
    const int rows = kRows + padding[0].first + padding[0].second;
    const int cols = kCols + padding[1].first + padding[1].second;
    const Tensor<float, 2, DataLayout> blocked = input.pad(padding, pad_value);
    const Tensor<float, 2, DataLayout> packets = (input * 1.0f).pad(padding, pad_value);
    const Tensor<float, 0, DataLayout> sum = input.pad(padding, pad_value).sum();
    VERIFY_IS_EQUAL(blocked.dimension(0), rows);
    VERIFY_IS_EQUAL(blocked.dimension(1), cols);
    VERIFY_IS_EQUAL(packets.dimension(0), rows);
    VERIFY_IS_EQUAL(packets.dimension(1), cols);
    float expected_sum = 0.0f;  // integers below 2^24, so every partial sum is exact
    for (int j = 0; j < cols; ++j) {
      for (int i = 0; i < rows; ++i) {
        const int in_i = i - padding[0].first, in_j = j - padding[1].first;
        const bool inside = in_i >= 0 && in_i < kRows && in_j >= 0 && in_j < kCols;
        const float expected = inside ? input(in_i, in_j) : pad_value;
        VERIFY_IS_EQUAL(blocked(i, j), expected);
        VERIFY_IS_EQUAL(packets(i, j), expected);
        expected_sum += expected;
      }
    }
    VERIFY_IS_EQUAL(sum(), expected_sum);
  };
  check(Padding{{{-1, 1}, {0, 0}}});  // same extents, shifted
  check(Padding{{{0, 0}, {-1, 1}}});
  check(Padding{{{0, -1}, {0, 0}}});
  check(Padding{{{0, 0}, {0, -1}}});
  check(Padding{{{-2, 0}, {0, -3}}});
  check(Padding{{{-2, -1}, {-1, -2}}});
  check(Padding{{{2, -3}, {-3, 2}}});  // a crop at one end, padding at the other
  check(Padding{{{-3, 3}, {4, -4}}});
  check(Padding{{{-6, 2}, {0, 0}}});  // every input row cropped away
}

template <int DataLayout>
static void test_padding_extent_overflow() {
#ifdef EIGEN_EXCEPTIONS
  using IntTensor = Tensor<float, 2, DataLayout, int>;
  constexpr int kMax = (std::numeric_limits<int>::max)();
  float dummy = 0.0f;  // Only the evaluator's constructor runs; nothing is read.
  const auto rejected = [](const auto& input, const array<std::pair<long long, long long>, 2>& padding) {
    return evaluator_rejects_extents(input.pad(padding));
  };
  const IntTensor tensor(2, 2);
  VERIFY(!rejected(tensor, {{{1, 1}, {1, 1}}}));
  VERIFY(!rejected(tensor, {{{-1, 1}, {1 << 29, -1}}}));         // a negative amount crops
  VERIFY(rejected(tensor, {{{1 << 30, 1 << 30}, {0, 0}}}));      // one output extent overflows
  VERIFY(rejected(tensor, {{{0, 1LL << 40}, {0, 0}}}));          // the amount itself does not fit
  VERIFY(rejected(tensor, {{{32767, 32767}, {32767, 32767}}}));  // both extents fit, their product does not
  const TensorMap<IntTensor> map(&dummy, 1, 1);
  VERIFY(!rejected(map, {{{0, kMax - 1}, {0, 0}}}));  // 1 + (kMax - 1) is the largest extent
  VERIFY(rejected(map, {{{1, kMax - 1}, {0, 0}}}));

  // The two amounts of a dimension may have different types.
  using MixedPadding = array<std::pair<int, long long>, 2>;
  VERIFY(!evaluator_rejects_extents(tensor.pad(MixedPadding{{{-1, 1}, {1 << 29, -1}}})));
  VERIFY(!evaluator_rejects_extents(tensor.pad(MixedPadding{{{1, -1}, {1, 1}}})));
  VERIFY(evaluator_rejects_extents(tensor.pad(MixedPadding{{{1, 1LL << 40}, {0, 0}}})));
  VERIFY(evaluator_rejects_extents(tensor.pad(MixedPadding{{{1 << 30, 1 << 30}, {0, 0}}})));

  // Only extent + first + second has to be an extent. A partial sum may exceed kMax or be negative, and a signed
  // amount is never converted to the unsigned type of the other one.
  float pair[2] = {};
  const TensorMap<Tensor<float, 1, DataLayout, int>> vector(pair, 2);
  const auto padded_extent = [&](const auto& padding) { return evaluator_extent(vector.pad(padding), 0); };
  const auto rejects = [&](const auto& padding) { return evaluator_rejects_extents(vector.pad(padding)); };
  using Signed = array<std::pair<int, int>, 1>;
  VERIFY_IS_EQUAL(padded_extent(Signed{{{-1, kMax - 1}}}), kMax);  // 2 + (kMax - 1) does not fit
  VERIFY_IS_EQUAL(padded_extent(Signed{{{kMax - 1, -1}}}), kMax);
  VERIFY_IS_EQUAL(padded_extent(Signed{{{-3, 3}}}), 2);  // 2 - 3 is negative
  VERIFY_IS_EQUAL(padded_extent(Signed{{{3, -3}}}), 2);
  VERIFY(rejects(Signed{{{-1, kMax}}}));  // kMax + 1
  VERIFY(rejects(Signed{{{-3, 0}}}));
  using SignedUnsigned = array<std::pair<int, unsigned>, 1>;
  using UnsignedSigned = array<std::pair<unsigned, int>, 1>;
  VERIFY_IS_EQUAL(padded_extent(SignedUnsigned{{{-3, 3u}}}), 2);
  VERIFY_IS_EQUAL(padded_extent(UnsignedSigned{{{3u, -3}}}), 2);
  VERIFY_IS_EQUAL(padded_extent(SignedUnsigned{{{-2, static_cast<unsigned>(kMax)}}}), kMax);
  VERIFY(rejects(SignedUnsigned{{{-1, static_cast<unsigned>(kMax)}}}));  // kMax + 1
  VERIFY(rejects(UnsignedSigned{{{2u, -5}}}));                           // -1
  VERIFY(rejects(SignedUnsigned{{{0, ~0u}}}));
  // Amounts whose magnitudes add up to 2^63 and more.
  using Wide = array<std::pair<long long, unsigned long long>, 1>;
  constexpr long long kLowest = (std::numeric_limits<long long>::min)();
  VERIFY_IS_EQUAL(padded_extent(Wide{{{kLowest, (1ULL << 63) + 5}}}), 7);  // 2 - 2^63 + (2^63 + 5)
  VERIFY(rejects(Wide{{{-1, ~0ULL}}}));                                    // 2^64
  VERIFY(rejects(array<std::pair<long long, long long>, 1>{{{kLowest, kLowest}}}));
#endif
}

EIGEN_DECLARE_TEST(tensor_padding) {
  CALL_SUBTEST(test_padding_extent_overflow<ColMajor>());
  CALL_SUBTEST(test_padding_extent_overflow<RowMajor>());
  CALL_SUBTEST(test_simple_padding<ColMajor>());
  CALL_SUBTEST(test_simple_padding<RowMajor>());
  CALL_SUBTEST(test_padded_expr<ColMajor>());
  CALL_SUBTEST(test_padded_expr<RowMajor>());
  CALL_SUBTEST(test_padding_through_cast<ColMajor>());
  CALL_SUBTEST(test_padding_through_cast<RowMajor>());
  CALL_SUBTEST(test_padding_crops<ColMajor>());
  CALL_SUBTEST(test_padding_crops<RowMajor>());
}
