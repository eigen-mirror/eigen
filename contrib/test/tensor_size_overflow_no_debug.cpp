// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "exception_test_helpers.h"

#include <Eigen/Tensor>

#include "tensor_overflow_test_helpers.h"

#ifndef EIGEN_NO_DEBUG
#error This test requires EIGEN_NO_DEBUG.
#endif

#ifdef EIGEN_EXCEPTIONS
template <typename Expression>
static void check_workspace_overflow(const Expression& expression) {
  DefaultDevice device;
  TensorEvaluator<const Expression, DefaultDevice> evaluator(expression, device);
  VERIFY(throws_bad_alloc([&] { evaluator.evalSubExprsIfNeeded(nullptr); }));
}

static void check_tensor_workspace_sizes() {
  const auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
  const auto too_many = static_cast<std::ptrdiff_t>(limit / sizeof(float) + 1);
  TensorMap<Tensor<float, 1, ColMajor, std::ptrdiff_t>> large(nullptr, too_many);
  check_workspace_overflow(large.eval());

  // A reshape can describe more coefficients than the evaluator's index type. Its evaluator's constructor rejects
  // that, before the forced evaluation sizes a workspace.
  Tensor<float, 1, ColMajor, int> small(1);
  const array<long long, 2> shape{{65536, 65536}};
  VERIFY(evaluator_rejects_extents(small.reshape(shape).eval()));

  const array<int, 1> axis{{0}};
  // The real input fits, but its complex workspace does not.
  TensorMap<Tensor<float, 1, ColMajor, std::ptrdiff_t>> real(
      nullptr, static_cast<std::ptrdiff_t>(limit / sizeof(std::complex<float>) + 1));
  check_workspace_overflow(real.fft<BothParts, FFT_FORWARD>(axis));
  // The complex input fits, but the padded Bluestein workspace does not.
  const auto length = static_cast<std::ptrdiff_t>(limit / (2 * sizeof(std::complex<float>)) + 2);
  TensorMap<Tensor<float, 1, ColMajor, std::ptrdiff_t>> padded(nullptr, length);
  check_workspace_overflow(padded.fft<BothParts, FFT_FORWARD>(axis));
  // The next power of two covering 2*n-1 does not fit in the FFT index.
  TensorMap<Tensor<float, 1, ColMajor, int>> odd(nullptr, NumTraits<int>::highest() / 4 + 3);
  check_workspace_overflow(odd.fft<BothParts, FFT_FORWARD>(axis));

  using Allocator = internal::TensorContractionBlockMemAllocator<float, float>;
  // Check that the size guard fires before either the reduction/FFT or block allocator reaches the device.
  struct NoAllocationDevice : DefaultDevice {
    void* allocate_temp(std::size_t) const {
      VERIFY(false);
      return nullptr;
    }
    void* allocate(std::size_t) const {
      VERIFY(false);
      return nullptr;
    }
  } device;
  VERIFY(throws_bad_alloc([&] { internal::allocate_tensor_result<float>(device, too_many); }));
#if EIGEN_HAS_BUILTIN_INT128
  const __uint128_t wide_count = __uint128_t((std::numeric_limits<std::size_t>::max)()) + 1;
  VERIFY(throws_bad_alloc([&] { internal::allocate_tensor_result<float>(device, wide_count); }));
#endif
  float *lhs = nullptr, *rhs = nullptr;
  const Index maxIndex = NumTraits<Index>::highest();
  VERIFY(throws_bad_alloc([&] { Allocator::allocate(device, maxIndex, 2, 1, &lhs, &rhs); }));
  // Each panel fits separately but the pair exceeds the pointer difference limit.
  if (sizeof(Index) >= sizeof(std::ptrdiff_t)) {
    const Index panel = static_cast<Index>(limit / (2 * sizeof(float)) + 1);
    VERIFY(throws_bad_alloc([&] { Allocator::allocate(device, panel, 1, panel, &lhs, &rhs); }));
  }
  std::vector<float*> left, right;
  VERIFY(throws_bad_alloc([&] { Allocator::allocateSlices(device, 2, 2, 2, maxIndex, 1, maxIndex, &left, &right); }));
}
#endif

EIGEN_DECLARE_TEST(tensor_size_overflow_no_debug) {
#ifdef EIGEN_EXCEPTIONS
  CALL_SUBTEST(check_tensor_workspace_sizes());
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

  // These evaluators used to check their output extents with eigen_assert only, or not at all.
  using IntTensor = Tensor<float, 2, ColMajor, int>;
  const IntTensor padded(2, 2);
  const array<std::pair<int, int>, 2> paddings{{{1 << 30, 1 << 30}, {0, 0}}};
  VERIFY(evaluator_rejects_extents(padded.pad(paddings)));
  using IntImage = Tensor<float, 4, ColMajor, int>;
  const IntImage image(1, 3, 3, 1);
  VERIFY(evaluator_rejects_extents(
      image.extract_image_patches(1, 1, 1, 1, 1, 1, 1, 1, 1 << 29, 1 << 29, 1 << 29, 1 << 29, 0.0f)));
  VERIFY(evaluator_rejects_extents(image.reshape(array<int, 4>{{1, 1 << 16, 1 << 16, 1}})));

  // A crop larger than the extent would wrap to a huge extent instead of going negative.
  using UnsignedVector = Tensor<float, 1, ColMajor, unsigned>;
  using Crop = array<std::pair<int, int>, 1>;
  const UnsignedVector unsigned_vector(2);
  VERIFY(evaluator_rejects_extents(unsigned_vector.pad(Crop{{{-5, 0}}})));
  VERIFY(evaluator_rejects_extents(unsigned_vector.pad(Crop{{{0, -5}}})));
  VERIFY(evaluator_rejects_extents(unsigned_vector.pad(Crop{{{-4, 1}}})));
  VERIFY(!evaluator_rejects_extents(unsigned_vector.pad(Crop{{{-2, 0}}})));
  VERIFY(!evaluator_rejects_extents(unsigned_vector.pad(Crop{{{-1, 1}}})));
#endif
}
