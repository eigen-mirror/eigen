// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// EIGEN_SUFFIXES;1;2;3;4;5;6;7

// Verify that throw_std_bad_alloc() and EIGEN_THROW_X avoid ::operator new and std::abort() during simulated SYCL and
// SPIR/SPIR-V device compilation, that checked_matrix_size() returns zero on overflow instead of wrapping or
// overflowing signed Index (covering both the __builtin_mul_overflow and fallback branches), that host-phase
// std::abort() expansion is preserved under -fno-exceptions, and that CUDA/HIP host passes carrying
// __SPIR__/__SPIRV__ offload macros stay on the host path.
#if defined(EIGEN_TEST_PART_1)
#ifndef __SYCL_DEVICE_ONLY__
#define __SYCL_DEVICE_ONLY__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#elif defined(EIGEN_TEST_PART_2)
#ifndef __SPIRV__
#define __SPIRV__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#elif defined(EIGEN_TEST_PART_3)
#ifndef __SPIR__
#define __SPIR__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_4)
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_5)
#ifndef __HIP__
#define __HIP__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's HIP host pass.
#endif
#ifndef __SPIRV__
#define __SPIRV__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#elif defined(EIGEN_TEST_PART_6)
#ifndef __HIP__
#define __HIP__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's HIP host pass.
#endif
#ifndef __SPIRV__
#define __SPIRV__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_7)
#ifndef __CUDA__
#define __CUDA__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's CUDA host pass.
#endif
#ifndef __SPIR__
#define __SPIR__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#endif

#include <Eigen/Core>
#include "exception_test_helpers.h"

#include <cstdlib>
#include <cstring>
#include <new>

#if defined(EIGEN_TEST_PART_1) && !defined(EIGEN_NO_DEBUG)
#error SYCL device compilation must enable EIGEN_NO_DEBUG
#endif

#if defined(EIGEN_TEST_PART_1) || defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)
#ifdef EIGEN_EXCEPTIONS
#error Device compilation must disable EIGEN_EXCEPTIONS
#endif
#if !EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected device compilation phase to be active
#endif
static void fail_new_handler() { std::abort(); }
static Eigen::Index opaque_index(Eigen::Index value) {
  const volatile Eigen::Index copy = value;
  return copy;
}
#elif defined(EIGEN_TEST_PART_4) || defined(EIGEN_TEST_PART_6)
#if EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected host compilation phase
#endif
#elif defined(EIGEN_TEST_PART_5) || defined(EIGEN_TEST_PART_7)
#if EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected host compilation phase
#endif
#if (defined(_CPPUNWIND) || defined(__EXCEPTIONS)) && !defined(EIGEN_USE_SYCL) && !defined(EIGEN_EXCEPTIONS)
#error Host compilation pass with offload target macro must keep EIGEN_EXCEPTIONS
#endif
#endif

int main() {
#if defined(EIGEN_TEST_PART_1) || defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "((void)0)") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "((void)0)") != 0) return 2;
  std::set_new_handler(fail_new_handler);
  Eigen::internal::throw_std_bad_alloc();
  EIGEN_THROW_X(std::bad_alloc());
  EIGEN_THROW;
  const Eigen::Index highest = Eigen::NumTraits<Eigen::Index>::highest();
  const Eigen::Index max_index = opaque_index(highest);
  const Eigen::Index zero = opaque_index(Eigen::Index(0));
  const Eigen::Index one = opaque_index(Eigen::Index(1));
  const Eigen::Index two = opaque_index(Eigen::Index(2));
  const Eigen::Index four = opaque_index(Eigen::Index(4));
  const Eigen::Index wrap_pos = opaque_index(highest / Eigen::Index(2) + Eigen::Index(3));
  if (Eigen::internal::checked_matrix_size(two, four) != Eigen::Index(8)) return 3;
  if (Eigen::internal::checked_matrix_size(zero, max_index) != Eigen::Index(0)) return 4;
  if (Eigen::internal::checked_matrix_size(max_index, zero) != Eigen::Index(0)) return 5;
  if (Eigen::internal::checked_matrix_size(one, max_index) != max_index) return 6;
  if (Eigen::internal::checked_matrix_size(max_index, two) != Eigen::Index(0)) return 7;
  if (Eigen::internal::checked_matrix_size(two, max_index) != Eigen::Index(0)) return 8;
  if (Eigen::internal::checked_matrix_size(four, wrap_pos) != Eigen::Index(0)) return 9;
  if (Eigen::internal::checked_matrix_size(wrap_pos, four) != Eigen::Index(0)) return 10;
  return 0;
#elif defined(EIGEN_TEST_PART_4) || defined(EIGEN_TEST_PART_6)
#ifndef EIGEN_EXCEPTIONS
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "std::abort()") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "std::abort()") != 0) return 2;
#endif
  return 0;
#elif defined(EIGEN_TEST_PART_5) || defined(EIGEN_TEST_PART_7)
#ifdef EIGEN_EXCEPTIONS
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "throw") != 0) return 1;
  if (!Eigen::throws_bad_alloc([] { Eigen::internal::throw_std_bad_alloc(); })) return 2;
#else
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "std::abort()") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "std::abort()") != 0) return 2;
#endif
  return 0;
#else
  return 0;
#endif
}
