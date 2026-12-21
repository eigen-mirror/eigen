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

using Eigen::DefaultDevice;
using Eigen::Tensor;

template <int DataLayout>
static void test_evals() {
  Tensor<float, 2, DataLayout> input(3, 3);
  Tensor<float, 1, DataLayout> kernel(2);

  input.setRandom();
  kernel.setRandom();

  Tensor<float, 2, DataLayout> result(2, 3);
  result.setZero();
  Eigen::array<Tensor<float, 2>::Index, 1> dims3;
  dims3[0] = 0;

  using Evaluator = TensorEvaluator<decltype(input.convolve(kernel, dims3)), DefaultDevice>;
  Evaluator eval(input.convolve(kernel, dims3), DefaultDevice());
  eval.evalTo(result.data());
  EIGEN_STATIC_ASSERT(Evaluator::NumDims == 2ul, YOU_MADE_A_PROGRAMMING_MISTAKE);
  VERIFY_IS_EQUAL(eval.dimensions()[0], 2);
  VERIFY_IS_EQUAL(eval.dimensions()[1], 3);

  VERIFY_IS_APPROX(result(0, 0), input(0, 0) * kernel(0) + input(1, 0) * kernel(1));  // index 0
  VERIFY_IS_APPROX(result(0, 1), input(0, 1) * kernel(0) + input(1, 1) * kernel(1));  // index 2
  VERIFY_IS_APPROX(result(0, 2), input(0, 2) * kernel(0) + input(1, 2) * kernel(1));  // index 4
  VERIFY_IS_APPROX(result(1, 0), input(1, 0) * kernel(0) + input(2, 0) * kernel(1));  // index 1
  VERIFY_IS_APPROX(result(1, 1), input(1, 1) * kernel(0) + input(2, 1) * kernel(1));  // index 3
  VERIFY_IS_APPROX(result(1, 2), input(1, 2) * kernel(0) + input(2, 2) * kernel(1));  // index 5
}

template <int DataLayout>
static void test_expr() {
  Tensor<float, 2, DataLayout> input(3, 3);
  Tensor<float, 2, DataLayout> kernel(2, 2);
  input.setRandom();
  kernel.setRandom();

  Tensor<float, 2, DataLayout> result(2, 2);
  Eigen::array<ptrdiff_t, 2> dims;
  dims[0] = 0;
  dims[1] = 1;
  result = input.convolve(kernel, dims);

  VERIFY_IS_APPROX(result(0, 0), input(0, 0) * kernel(0, 0) + input(0, 1) * kernel(0, 1) + input(1, 0) * kernel(1, 0) +
                                     input(1, 1) * kernel(1, 1));
  VERIFY_IS_APPROX(result(0, 1), input(0, 1) * kernel(0, 0) + input(0, 2) * kernel(0, 1) + input(1, 1) * kernel(1, 0) +
                                     input(1, 2) * kernel(1, 1));
  VERIFY_IS_APPROX(result(1, 0), input(1, 0) * kernel(0, 0) + input(1, 1) * kernel(0, 1) + input(2, 0) * kernel(1, 0) +
                                     input(2, 1) * kernel(1, 1));
  VERIFY_IS_APPROX(result(1, 1), input(1, 1) * kernel(0, 0) + input(1, 2) * kernel(0, 1) + input(2, 1) * kernel(1, 0) +
                                     input(2, 2) * kernel(1, 1));
}

template <int DataLayout>
static void test_modes() {
  Tensor<float, 1, DataLayout> input(3);
  Tensor<float, 1, DataLayout> kernel(3);
  input(0) = 1.0f;
  input(1) = 2.0f;
  input(2) = 3.0f;
  kernel(0) = 0.5f;
  kernel(1) = 1.0f;
  kernel(2) = 0.0f;

  Eigen::array<ptrdiff_t, 1> dims;
  dims[0] = 0;
  Eigen::array<std::pair<ptrdiff_t, ptrdiff_t>, 1> padding;

  // Emulate VALID mode (as defined in
  // http://docs.scipy.org/doc/numpy/reference/generated/numpy.convolve.html).
  padding[0] = std::make_pair(0, 0);
  Tensor<float, 1, DataLayout> valid(1);
  valid = input.pad(padding).convolve(kernel, dims);
  VERIFY_IS_EQUAL(valid.dimension(0), 1);
  VERIFY_IS_APPROX(valid(0), 2.5f);

  // Emulate SAME mode (as defined in
  // http://docs.scipy.org/doc/numpy/reference/generated/numpy.convolve.html).
  padding[0] = std::make_pair(1, 1);
  Tensor<float, 1, DataLayout> same(3);
  same = input.pad(padding).convolve(kernel, dims);
  VERIFY_IS_EQUAL(same.dimension(0), 3);
  VERIFY_IS_APPROX(same(0), 1.0f);
  VERIFY_IS_APPROX(same(1), 2.5f);
  VERIFY_IS_APPROX(same(2), 4.0f);

  // Emulate FULL mode (as defined in
  // http://docs.scipy.org/doc/numpy/reference/generated/numpy.convolve.html).
  padding[0] = std::make_pair(2, 2);
  Tensor<float, 1, DataLayout> full(5);
  full = input.pad(padding).convolve(kernel, dims);
  VERIFY_IS_EQUAL(full.dimension(0), 5);
  VERIFY_IS_APPROX(full(0), 0.0f);
  VERIFY_IS_APPROX(full(1), 1.0f);
  VERIFY_IS_APPROX(full(2), 2.5f);
  VERIFY_IS_APPROX(full(3), 4.0f);
  VERIFY_IS_APPROX(full(4), 1.5f);
}

template <int DataLayout>
static void test_strides() {
  Tensor<float, 1, DataLayout> input(13);
  Tensor<float, 1, DataLayout> kernel(3);
  input.setRandom();
  kernel.setRandom();

  Eigen::array<ptrdiff_t, 1> dims;
  dims[0] = 0;
  Eigen::array<ptrdiff_t, 1> stride_of_3;
  stride_of_3[0] = 3;
  Eigen::array<ptrdiff_t, 1> stride_of_2;
  stride_of_2[0] = 2;

  Tensor<float, 1, DataLayout> result;
  result = input.stride(stride_of_3).convolve(kernel, dims).stride(stride_of_2);

  VERIFY_IS_EQUAL(result.dimension(0), 2);
  VERIFY_IS_APPROX(result(0), (input(0) * kernel(0) + input(3) * kernel(1) + input(6) * kernel(2)));
  VERIFY_IS_APPROX(result(1), (input(6) * kernel(0) + input(9) * kernel(1) + input(12) * kernel(2)));
}

template <int DataLayout>
static void test_rank0_kernel() {
  // A rank-0 kernel convolves no dimension: it scales the input and keeps its shape.
  Tensor<float, 0, DataLayout> kernel;
  kernel.setRandom();
  Eigen::array<ptrdiff_t, 0> dims;

  // 35 coefficients: whole packets and a scalar tail.
  Tensor<float, 2, DataLayout> input(5, 7);
  input.setRandom();
  Tensor<float, 2, DataLayout> result = input.convolve(kernel, dims);
  VERIFY_IS_EQUAL(result.dimension(0), 5);
  VERIFY_IS_EQUAL(result.dimension(1), 7);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 7; ++j) {
      VERIFY_IS_APPROX(result(i, j), input(i, j) * kernel());
    }
  }

  // A rank-0 input has no strides either.
  Tensor<float, 0, DataLayout> scalar;
  scalar.setRandom();
  Tensor<float, 0, DataLayout> scaled = scalar.convolve(kernel, dims);
  VERIFY_IS_APPROX(scaled(), scalar() * kernel());
}

// Checks that input.convolve(kernel, dims) has the extents `expected`, one of them 0, and reads nothing: assigned to
// a tensor, and reduced, where no consumer resizes anything.
template <typename Input, typename Kernel, std::size_t NumKernelDims, std::size_t Rank>
static void check_empty_convolution(const Input& input, const Kernel& kernel,
                                    const Eigen::array<ptrdiff_t, NumKernelDims>& dims,
                                    const Eigen::array<ptrdiff_t, Rank>& expected) {
  constexpr int Layout = internal::traits<Input>::Layout;
  const Tensor<float, static_cast<int>(Rank), Layout> result = input.convolve(kernel, dims);
  for (std::size_t d = 0; d < Rank; ++d) VERIFY_IS_EQUAL(result.dimension(d), expected[d]);
  VERIFY_IS_EQUAL(result.size(), ptrdiff_t(0));
  const Tensor<float, 0, Layout> sum = input.convolve(kernel, dims).sum();
  VERIFY_IS_EQUAL(sum(), 0.0f);
}

// A kernel longer than the input along a convolved dimension has no position there, so the result is empty.
template <int DataLayout>
static void test_kernel_larger_than_input() {
  // The inputs map the middle of a buffer of ones, and the kernels hold ones: a read past an input adds a nonzero
  // term without leaving the buffer.
  std::vector<float> buffer(512, 1.0f);
  float* const data = buffer.data() + 128;
  using Dims1 = Eigen::array<ptrdiff_t, 1>;
  using Dims2 = Eigen::array<ptrdiff_t, 2>;
  using Dims3 = Eigen::array<ptrdiff_t, 3>;
  const auto ones = [](auto kernel) {
    kernel.setConstant(1.0f);
    return kernel;
  };

  const TensorMap<Tensor<float, 1, DataLayout>> vector(data, 2);
  check_empty_convolution(vector, ones(Tensor<float, 1, DataLayout>(3)), Dims1{{0}}, Dims1{{0}});

  const TensorMap<Tensor<float, 2, DataLayout>> matrix(data, 2, 5);
  check_empty_convolution(matrix, ones(Tensor<float, 1, DataLayout>(3)), Dims1{{0}}, Dims2{{0, 5}});
  check_empty_convolution(matrix, ones(Tensor<float, 1, DataLayout>(6)), Dims1{{1}}, Dims2{{2, 0}});
  check_empty_convolution(matrix, ones(Tensor<float, 2, DataLayout>(3, 6)), Dims2{{0, 1}}, Dims2{{0, 0}});
  // Longer along one of the two convolved dimensions only.
  check_empty_convolution(matrix, ones(Tensor<float, 2, DataLayout>(2, 6)), Dims2{{0, 1}}, Dims2{{1, 0}});
  check_empty_convolution(matrix, ones(Tensor<float, 2, DataLayout>(3, 4)), Dims2{{0, 1}}, Dims2{{0, 2}});

  const TensorMap<Tensor<float, 2, DataLayout>> single(data, 1, 1);
  check_empty_convolution(single, ones(Tensor<float, 2, DataLayout>(3, 3)), Dims2{{0, 1}}, Dims2{{0, 0}});

  const TensorMap<Tensor<float, 3, DataLayout>> cube(data, 4, 2, 3);
  check_empty_convolution(cube, ones(Tensor<float, 2, DataLayout>(2, 5)), Dims2{{0, 1}}, Dims3{{3, 0, 3}});
  check_empty_convolution(cube, ones(Tensor<float, 2, DataLayout>(5, 4)), Dims2{{0, 2}}, Dims3{{0, 2, 0}});
  check_empty_convolution(cube, ones(Tensor<float, 3, DataLayout>(5, 3, 4)), Dims3{{0, 1, 2}}, Dims3{{0, 0, 0}});

  // Reducing the empty dimension away leaves a tensor of empty sums.
  const Tensor<float, 1, DataLayout> column_sums =
      matrix.convolve(ones(Tensor<float, 1, DataLayout>(3)), Dims1{{0}}).sum(Dims1{{0}});
  VERIFY_IS_EQUAL(column_sums.dimension(0), 5);
  for (int j = 0; j < 5; ++j) VERIFY_IS_EQUAL(column_sums(j), 0.0f);

  // A kernel as long as the input has one position.
  const Tensor<float, 2, DataLayout> full = matrix.convolve(ones(Tensor<float, 2, DataLayout>(2, 5)), Dims2{{0, 1}});
  VERIFY_IS_EQUAL(full.dimension(0), 1);
  VERIFY_IS_EQUAL(full.dimension(1), 1);
  VERIFY_IS_EQUAL(full(0, 0), 10.0f);

#ifdef EIGEN_EXCEPTIONS
  // An empty kernel gives input + 1 positions, whose product has to fit the index type like any other extents.
  using IntTensor = Tensor<float, 2, DataLayout, int>;
  const IntTensor empty_kernel(0, 0);
  const Eigen::array<int, 2> both{{0, 1}};
  VERIFY(!evaluator_rejects_extents(TensorMap<IntTensor>(data, 46339, 46339).convolve(empty_kernel, both)));
  VERIFY(evaluator_rejects_extents(TensorMap<IntTensor>(data, 46340, 46340).convolve(empty_kernel, both)));
#endif
}

EIGEN_DECLARE_TEST(tensor_convolution) {
  CALL_SUBTEST(test_evals<ColMajor>());
  CALL_SUBTEST(test_evals<RowMajor>());
  CALL_SUBTEST(test_expr<ColMajor>());
  CALL_SUBTEST(test_expr<RowMajor>());
  CALL_SUBTEST(test_modes<ColMajor>());
  CALL_SUBTEST(test_modes<RowMajor>());
  CALL_SUBTEST(test_strides<ColMajor>());
  CALL_SUBTEST(test_strides<RowMajor>());
  CALL_SUBTEST(test_rank0_kernel<ColMajor>());
  CALL_SUBTEST(test_rank0_kernel<RowMajor>());
  CALL_SUBTEST(test_kernel_larger_than_input<ColMajor>());
  CALL_SUBTEST(test_kernel_larger_than_input<RowMajor>());
}
