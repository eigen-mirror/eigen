// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Built with -fno-exceptions and optimization: internal::throw_std_bad_alloc() must then end the program through an
// allocation that fails, and must not return to a caller that goes on with the size it rejected.

#include "main.h"

#include <csignal>
#include <cstdlib>
#include <exception>
#include <new>

#ifdef EIGEN_EXCEPTIONS
#error This test requires exceptions to be disabled.
#endif

// ASan, HWASan, MSan and TSan abort on an allocation of this size before the allocator can fail.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_HWADDRESS__) || defined(__SANITIZE_THREAD__) ||          \
    __has_feature(address_sanitizer) || __has_feature(hwaddress_sanitizer) || __has_feature(memory_sanitizer) || \
    __has_feature(thread_sanitizer)
#define EIGEN_TEST_ALLOCATION_CAN_FAIL 0
#else
#define EIGEN_TEST_ALLOCATION_CAN_FAIL 1
#endif

#if EIGEN_TEST_ALLOCATION_CAN_FAIL
// operator new calls the new handler when its allocation fails, and std::terminate() if there is none and the
// std::bad_alloc it throws meets no handler. An allocator such as TCMalloc calls neither and aborts. In each case the
// allocation was attempted: the test passes.
static void allocation_failed() { std::_Exit(EXIT_SUCCESS); }
extern "C" void allocation_aborted(int) { std::_Exit(EXIT_SUCCESS); }
#endif

EIGEN_DONT_INLINE Index checked_size(Index size) {
  if (size < 0) internal::throw_std_bad_alloc();
  return size;
}

EIGEN_DECLARE_TEST(bad_alloc_no_exceptions) {
  VERIFY_IS_EQUAL(checked_size(3), Index(3));
#if EIGEN_TEST_ALLOCATION_CAN_FAIL
  const std::new_handler previous_new_handler = std::set_new_handler(allocation_failed);
  const std::terminate_handler previous_terminate_handler = std::set_terminate(allocation_failed);
  void (*const previous_abort_handler)(int) = std::signal(SIGABRT, allocation_aborted);
  checked_size(-1);
  std::set_new_handler(previous_new_handler);
  std::set_terminate(previous_terminate_handler);
  std::signal(SIGABRT, previous_abort_handler);
  VERIFY(false && "throw_std_bad_alloc() returned");
#endif
}
