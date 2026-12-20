// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// EIGEN_SUFFIXES;1;2;3

// Verify DSizes and TensorMap construction from unsigned std::size_t extents (and checked dimension helpers) under
// -fno-exceptions and EIGEN_NO_DEBUG on host and simulated SPIR-V / SYCL device compilation passes.
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif

#if defined(EIGEN_TEST_PART_2)
#ifndef __SPIRV__
#define __SPIRV__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#elif defined(EIGEN_TEST_PART_3)
#ifndef __SYCL_DEVICE_ONLY__
#define __SYCL_DEVICE_ONLY__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#endif

#include <Eigen/Tensor>

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

#if (defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)) && defined(EIGEN_EXCEPTIONS)
#error Device compilation must disable EIGEN_EXCEPTIONS
#endif

static void fail_new_handler() { std::abort(); }

template <typename T>
static T opaque_value(T value) {
  const volatile T copy = value;
  return copy;
}

int main() {
  using Eigen::ColMajor;
  using Eigen::DSizes;
  using Eigen::Index;
  using Eigen::Tensor;
  using Eigen::TensorMap;
  using SignedDims = DSizes<std::ptrdiff_t, 2>;
  using SignedTensor = Tensor<float, 2, ColMajor, std::ptrdiff_t>;

  std::set_new_handler(fail_new_handler);

  float data[6] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
  const std::size_t rows = opaque_value<std::size_t>(2);
  const std::size_t cols = opaque_value<std::size_t>(3);
  const Eigen::array<std::size_t, 2> extents{{rows, cols}};

  DSizes<Index, 1> d1(rows * cols);
  DSizes<Index, 2> d2(rows, cols);
  SignedDims d2_arr(extents);
  if (d1[0] != Index(6) || d2[0] != Index(2) || d2[1] != Index(3)) return 1;
  if (d2_arr[0] != std::ptrdiff_t(2) || d2_arr[1] != std::ptrdiff_t(3)) return 2;

  TensorMap<Tensor<float, 2>> map_var(data, rows, cols);
  TensorMap<const SignedTensor> map_arr(data, extents);
  map_var(1, 2) = 7.f;
  if (map_var.size() != Index(6) || map_arr.size() != std::ptrdiff_t(6)) return 3;
  if (map_arr(1, 2) != 7.f) return 4;

  if (Eigen::internal::checked_tensor_dimension<Index>(rows) != Index(2)) return 5;
  if (Eigen::internal::checked_extent_product<Index>(rows, cols) != Index(6)) return 6;
  if (Eigen::internal::checked_array_prod(Eigen::array<Index, 2>{{Index(2), Index(3)}}) != Index(6)) return 7;

#if defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)
  // On simulated SPIR-V / SYCL device compilation, overflow paths must avoid ::operator new and std::abort(), and
  // return zero instead of wrapped, negative, or signed-overflowed values.
  const std::size_t huge = opaque_value<std::size_t>(static_cast<std::size_t>(-1));
  const std::ptrdiff_t negative = opaque_value<std::ptrdiff_t>(-1);
  const std::ptrdiff_t max_signed = opaque_value<std::ptrdiff_t>((std::numeric_limits<std::ptrdiff_t>::max)());
  const Eigen::array<std::size_t, 2> huge_extents{{huge, cols}};
  const Eigen::array<std::size_t, 2> huge_prod{{huge, std::size_t(2)}};
  const Eigen::array<std::size_t, 3> huge_prod3{{huge, std::size_t(2), std::size_t(3)}};
  const Eigen::array<std::ptrdiff_t, 2> max_sprod{{max_signed, std::ptrdiff_t(2)}};
  const Eigen::array<std::ptrdiff_t, 2> neg_prod{{negative, std::ptrdiff_t(2)}};
  const Eigen::array<std::ptrdiff_t, 2> zero_neg_prod{{std::ptrdiff_t(0), negative}};

  DSizes<std::ptrdiff_t, 1> bad_d1(huge);
  SignedDims bad_d2(huge, cols);
  SignedDims bad_d2_arr(huge_extents);
  TensorMap<SignedTensor> bad_map_var(data, huge, cols);
  TensorMap<const SignedTensor> bad_map_arr(data, huge_extents);
  if (bad_d1[0] != std::ptrdiff_t(0) || bad_d1.TotalSize() != std::ptrdiff_t(0)) return 8;
  if (bad_d2[0] != std::ptrdiff_t(0) || bad_d2[1] != std::ptrdiff_t(3) || bad_d2.TotalSize() != std::ptrdiff_t(0)) {
    return 9;
  }
  if (bad_d2_arr[0] != std::ptrdiff_t(0) || bad_d2_arr[1] != std::ptrdiff_t(3) ||
      bad_d2_arr.TotalSize() != std::ptrdiff_t(0)) {
    return 10;
  }
  if (bad_map_var.dimension(0) != std::ptrdiff_t(0) || bad_map_var.dimension(1) != std::ptrdiff_t(3) ||
      bad_map_var.size() != std::ptrdiff_t(0)) {
    return 11;
  }
  if (bad_map_arr.dimension(0) != std::ptrdiff_t(0) || bad_map_arr.dimension(1) != std::ptrdiff_t(3) ||
      bad_map_arr.size() != std::ptrdiff_t(0)) {
    return 12;
  }
  if (Eigen::internal::checked_tensor_dimension<std::ptrdiff_t>(huge) != std::ptrdiff_t(0)) return 13;
  if (Eigen::internal::checked_tensor_dimension<std::size_t>(negative) != std::size_t(0)) return 14;
  if (Eigen::internal::checked_extent_product<std::size_t>(huge, std::size_t(2)) != std::size_t(0)) return 15;
  if (Eigen::internal::checked_extent_product<std::ptrdiff_t>(max_signed, std::ptrdiff_t(2)) != std::ptrdiff_t(0)) {
    return 16;
  }
  if (Eigen::internal::checked_extent_product<std::ptrdiff_t>(negative, std::ptrdiff_t(2)) != std::ptrdiff_t(0)) {
    return 17;
  }
  if (Eigen::internal::checked_array_prod(huge_prod) != std::size_t(0)) return 18;
  if (Eigen::internal::checked_array_prod(huge_prod3) != std::size_t(0)) return 19;
  if (Eigen::internal::checked_array_prod(max_sprod) != std::ptrdiff_t(0)) return 20;
  if (Eigen::internal::checked_array_prod(neg_prod) != std::ptrdiff_t(0)) return 21;
  if (Eigen::internal::checked_array_prod(zero_neg_prod) != std::ptrdiff_t(0)) return 22;
#endif

  return 0;
}
