// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2023 Charlie Schlosser <cs.schlosser@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS 1

#include "main.h"
#include <Eigen/ThreadPool>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <stdexcept>
#include <thread>

#if (defined(__unix__) || defined(__APPLE__)) && defined(EIGEN_EXCEPTIONS)
#include <sys/wait.h>
#include <unistd.h>
#define EIGEN_TEST_CAN_FORK 1
#endif

namespace Eigen {
namespace internal {
// conveniently control vectorization logic
template <typename Scalar, bool Vectorize>
struct scalar_dummy_op {
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar operator()(const Scalar& a) const { return a; }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet packetOp(const Packet& a) const {
    return a;
  }
};
template <typename Scalar, bool Vectorize>
struct functor_traits<scalar_dummy_op<Scalar, Vectorize> > {
  enum { Cost = 1'000'000, PacketAccess = Vectorize && packet_traits<Scalar>::Vectorizable };
};
}  // namespace internal
}  // namespace Eigen

template <typename PlainObject>
void test_threaded_assignment(const PlainObject&, Index rows = PlainObject::RowsAtCompileTime,
                              Index cols = PlainObject::ColsAtCompileTime) {
  using Scalar = typename PlainObject::Scalar;
  using VectorizationOff = internal::scalar_dummy_op<Scalar, false>;
  using VectorizationOn = internal::scalar_dummy_op<Scalar, true>;

  int threads = 4;
  ThreadPool pool(threads);
  CoreThreadPoolDevice threadPoolDevice(pool);

  PlainObject dst(rows, cols), ref(rows, cols), rhs(rows, cols);
  rhs.setRandom();
  const auto rhs_xpr = rhs + rhs;

  // linear access
  dst.setRandom();
  ref.setRandom();
  ref = rhs_xpr.unaryExpr(VectorizationOff());
  dst.device(threadPoolDevice) = rhs_xpr.unaryExpr(VectorizationOff());
  VERIFY_IS_CWISE_EQUAL(ref, dst);

  ref = rhs_xpr.unaryExpr(VectorizationOn());
  dst.device(threadPoolDevice) = rhs_xpr.unaryExpr(VectorizationOn());
  VERIFY_IS_CWISE_EQUAL(ref, dst);

  EIGEN_IF_CONSTEXPR (PlainObject::SizeAtCompileTime == Dynamic) {
    using RealScalar = typename NumTraits<Scalar>::Real;
    Matrix<RealScalar, Dynamic, 1> raw_buf(2 * rows * cols + 2);
    Map<PlainObject, Unaligned> unaligned_dst(reinterpret_cast<Scalar*>(raw_buf.data() + 1), rows, cols);
    unaligned_dst.setZero();
    unaligned_dst.device(threadPoolDevice) = rhs_xpr.unaryExpr(VectorizationOn());
    VERIFY_IS_CWISE_EQUAL(ref, unaligned_dst);
  }

  // outer-inner access
  Index blockRows = numext::maxi(Index(1), rows - 1);
  Index blockCols = numext::maxi(Index(1), cols - 1);
  dst.setRandom();
  ref.setRandom();
  ref.bottomRightCorner(blockRows, blockCols) =
      rhs_xpr.bottomRightCorner(blockRows, blockCols).unaryExpr(VectorizationOff());
  dst.bottomRightCorner(blockRows, blockCols).device(threadPoolDevice) =
      rhs_xpr.bottomRightCorner(blockRows, blockCols).unaryExpr(VectorizationOff());
  VERIFY_IS_CWISE_EQUAL(ref.bottomRightCorner(blockRows, blockCols), dst.bottomRightCorner(blockRows, blockCols));

  ref.setZero();
  dst.setZero();
  ref.bottomRightCorner(blockRows, blockCols) =
      rhs_xpr.bottomRightCorner(blockRows, blockCols).unaryExpr(VectorizationOn());
  dst.bottomRightCorner(blockRows, blockCols).device(threadPoolDevice) =
      rhs_xpr.bottomRightCorner(blockRows, blockCols).unaryExpr(VectorizationOn());
  VERIFY_IS_CWISE_EQUAL(ref.bottomRightCorner(blockRows, blockCols), dst.bottomRightCorner(blockRows, blockCols));
}

// A destination that is less aligned than its packets: the packet loop starts at its first aligned coefficient, where
// the narrower source of a cast() is aligned on fewer bytes. square() reads the source packet twice, which keeps
// optimizers from folding its load.
void test_threaded_cast_underaligned_dst() {
  ThreadPool pool(4);
  CoreThreadPoolDevice threadPoolDevice(pool);

  constexpr Index Size = 1003;
  constexpr Index MaxOffset = 64 / Index(sizeof(double));
  EIGEN_ALIGN_TO_BOUNDARY(64) float srcData[Size];
  EIGEN_ALIGN_TO_BOUNDARY(64) double dstData[MaxOffset + Size];
  Map<ArrayXf, Aligned16> src(srcData, Size);
  src.setRandom();
  const ArrayXd ref = src.square().cast<double>();
  for (Index offset = 0; offset <= MaxOffset; offset += Aligned16 / Index(sizeof(double))) {
    Map<ArrayXd, Aligned16> dst(dstData + offset, Size);
    dst.setZero();
    dst.device(threadPoolDevice) = src.square().cast<double>();
    VERIFY_IS_CWISE_EQUAL(ref, dst);
  }
}

// An assignment started from a worker of the device's own pool must not block that worker on halves only the pool
// can run. Both workers enter an assignment before either schedules its halves, so a device that splits and waits
// leaves no thread to run them. A watchdog turns that hang into a failure.
void test_threaded_assignment_from_pool_worker() {
  using VectorizationOn = internal::scalar_dummy_op<float, true>;
  constexpr int kThreads = 2;
  constexpr Index kSize = 4096;
  ThreadPool pool(kThreads);
  CoreThreadPoolDevice device(pool);

  std::atomic<int> entered(0);
  std::atomic<int> correct(0);
  std::promise<void> finished;
  std::future<void> finished_future = finished.get_future();
  Barrier done_barrier(kThreads);
  std::vector<ArrayXf> src(kThreads, ArrayXf::Constant(kSize, 3.0f));
  std::vector<ArrayXf> dst(kThreads, ArrayXf::Zero(kSize));
  for (int t = 0; t < kThreads; ++t) {
    pool.Schedule([&, t]() {
      entered++;
      while (entered.load() < kThreads) std::this_thread::yield();
      dst[t].device(device) = src[t].unaryExpr(VectorizationOn());
      if ((dst[t] == 3.0f).all()) correct++;
      done_barrier.Notify();
    });
  }
  std::thread waiter([&]() {
    done_barrier.Wait();
    finished.set_value();
  });
  if (finished_future.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
    std::fprintf(stderr, "CoreThreadPoolDevice deadlocked when used from a worker of its own pool\n");
    std::_Exit(EXIT_FAILURE);
  }
  waiter.join();
  VERIFY_IS_EQUAL(correct.load(), kThreads);

  // From a thread outside the pool the assignment is still split and the result is correct.
  ArrayXf out = ArrayXf::Zero(kSize);
  out.device(device) = src[0].unaryExpr(VectorizationOn());
  VERIFY((out == 3.0f).all());
}

#ifdef EIGEN_TEST_CAN_FORK
static constexpr int kTerminated = 42;
static constexpr int kReturned = 1;
static constexpr int kThrew = 2;

// The block at index 0 throws when the calling thread runs it. When parallelFor() splits, it has scheduled the other
// blocks, which use its barrier and functor, so the throw must terminate. When it does not, the throw must propagate.
template <bool Binary>
static void throw_from_calling_thread(bool split) {
  ThreadPool pool(4);
  CoreThreadPoolDevice device(pool);
  const std::thread::id caller = std::this_thread::get_id();
  const auto check = [caller](Index i) {
    if (i == 0 && std::this_thread::get_id() == caller) throw std::runtime_error("block on the calling thread");
  };
  // This cost spreads 4 coefficients over the 4 threads; a zero cost keeps them on the calling thread.
  const float cost = split ? 1e6f : 0.0f;
  if (Binary) {
    auto f = [&](Index outer, Index) { check(outer); };
    device.parallelFor<decltype(f), 1>(0, 4, 0, 1, f, cost);
  } else {
    auto f = [&](Index i) { check(i); };
    device.parallelFor<decltype(f), 1>(0, 4, f, cost);
  }
}

// Returns the exit status of a child that ran the scenario, or -1 if it did not exit.
template <bool Binary>
static int run_in_child(bool split) {
  const pid_t pid = fork();
  if (pid == 0) {
    alarm(60);
    std::set_terminate([]() { _exit(kTerminated); });
    try {
      throw_from_calling_thread<Binary>(split);
    } catch (const std::runtime_error&) {
      _exit(kThrew);
    }
    _exit(kReturned);
  }
  int status = 0;
  if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return -1;
  return WEXITSTATUS(status);
}

static void test_throw_from_calling_thread() {
  VERIFY_IS_EQUAL(run_in_child<false>(true), kTerminated);
  VERIFY_IS_EQUAL(run_in_child<true>(true), kTerminated);
  VERIFY_IS_EQUAL(run_in_child<false>(false), kThrew);
  VERIFY_IS_EQUAL(run_in_child<true>(false), kThrew);
}
#endif

EIGEN_DECLARE_TEST(assignment_threaded) {
#ifdef EIGEN_TEST_CAN_FORK
  // Forked while this process has no threads of its own.
  CALL_SUBTEST(test_throw_from_calling_thread());
#endif
  CALL_SUBTEST(test_threaded_cast_underaligned_dst());
  CALL_SUBTEST(test_threaded_assignment_from_pool_worker());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST(test_threaded_assignment(MatrixXd(), 123, 123));
    CALL_SUBTEST(test_threaded_assignment(MatrixXcf(), 123, 123));
    CALL_SUBTEST(test_threaded_assignment(MatrixXcd(), 123, 123));
    CALL_SUBTEST(test_threaded_assignment(Matrix<float, 16, 16>()));
  }
}
