// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "exception_test_helpers.h"

#include <Eigen/Tensor>

#ifndef EIGEN_NO_DEBUG
#error This test requires EIGEN_NO_DEBUG.
#endif

EIGEN_DECLARE_TEST(tensor_size_overflow_no_debug) {
#ifdef EIGEN_EXCEPTIONS
  using TensorType = Tensor<float, 2, ColMajor, unsigned>;
  // Unchecked unsigned multiplication would wrap to two coefficients.
  const unsigned extent = (std::numeric_limits<unsigned>::max)() / 2 + 2;
  VERIFY(throws_bad_alloc([&] { TensorType tensor(extent, 2); }));
  TensorType tensor(1, 1);
  VERIFY(throws_bad_alloc([&] { tensor.resize(extent, 2); }));

  // A wider unsigned index still cannot represent a negative dimension.
  VERIFY(throws_bad_alloc([] { Tensor<float, 2, ColMajor, unsigned long long> t(0, -1); }));

  // Narrowing the dimension first would leave a valid product of three.
  using NarrowDims = DSizes<short, 2>;
  Tensor<float, 2, ColMajor, short> narrow(1, 1);
  const Sizes<1, 65539> sizes;
  const auto list = make_index_list(type2index<1>(), Index(65539));
  using NarrowVector = Tensor<float, 1, ColMajor, short>;
  NarrowVector vector(1);
  VERIFY(throws_bad_alloc([] { NarrowVector t(65539); }));
  VERIFY(throws_bad_alloc([&] { vector.resize(65539); }));
  VERIFY_IS_EQUAL(vector.size(), 1);
  VERIFY(throws_bad_alloc([] { Tensor<float, 2, ColMajor, short> t(65539, 1); }));
  VERIFY(throws_bad_alloc([&] { narrow.resize(65539, 1); }));
  VERIFY(throws_bad_alloc([] { Tensor<float, 2, ColMajor, short> t(1, 65539); }));
  VERIFY(throws_bad_alloc([&] { narrow.resize(1, 65539); }));
  VERIFY(throws_bad_alloc([] { DSizes<short, 1> dims(65539); }));
  VERIFY(throws_bad_alloc([] { NarrowDims dims(65539, 1); }));
  VERIFY(throws_bad_alloc([] { NarrowDims dims(1, 65539); }));
  VERIFY(throws_bad_alloc([] { DSizes<short, 3> dims(1, 1, 65539); }));
  const array<unsigned short, 2> unsigned_dims{{1, (std::numeric_limits<unsigned short>::max)()}};
  VERIFY(throws_bad_alloc([&] { NarrowDims dims(unsigned_dims); }));
  VERIFY(throws_bad_alloc([] { NarrowDims(256, 256).TotalSize(); }));
  VERIFY(throws_bad_alloc([&] { NarrowDims dims(sizes); }));
  VERIFY(throws_bad_alloc([&] { NarrowDims dims(list); }));
  VERIFY(throws_bad_alloc([&] { narrow.resize(sizes); }));
  VERIFY(throws_bad_alloc([&] { narrow.resize(list); }));
  // IndexList access through Eigen::Index would turn the unsigned maximum into -1.
  const auto largest = (std::numeric_limits<unsigned long long>::max)();
  auto wide_list = make_index_list(0, largest);
  const auto& const_list = wide_list;
  VERIFY(throws_bad_alloc([&] { DSizes<Index, 2> dims(wide_list); }));
  Tensor<float, 2, ColMajor, unsigned long long> empty;
  empty.resize(wide_list);
  VERIFY_IS_EQUAL(empty.dimension(1), largest);
  empty.resize(const_list);
  VERIFY_IS_EQUAL(empty.dimension(1), largest);

  array<unsigned, 2> custom{{1, 65539}};
  VERIFY(throws_bad_alloc([&] { narrow.resize(custom); }));
  VERIFY_IS_EQUAL(narrow.size(), 1);

  // A wide tensor index can hold a count that would wrap to one element at the allocator boundary.
  if (sizeof(std::size_t) < sizeof(long long)) {
    using WideTensor = Tensor<float, 2, ColMajor, long long>;
    const long long rows = (1LL << 32) + 1;
    VERIFY(throws_bad_alloc([&] { WideTensor wide(rows, 1); }));
    const array<long long, 2> dimensions{{rows, 1}};
    VERIFY(throws_bad_alloc([&] { WideTensor wide(dimensions); }));
    WideTensor wide(1, 1);
    VERIFY(throws_bad_alloc([&] { wide.resize(dimensions); }));
  }

  VERIFY(throws_bad_alloc([] {
    Tensor<float, 2, ColMajor, int> input(1, 1);
    const array<long long, 2> factors{{1LL << 32, 1}};
    const auto expr = input.broadcast(factors);
    DefaultDevice device;
    TensorEvaluator<const decltype(expr), DefaultDevice> evaluator(expr, device);
    EIGEN_UNUSED_VARIABLE(evaluator);
  }));
#endif
}
