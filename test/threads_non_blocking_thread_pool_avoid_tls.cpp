// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// The thread pool without thread-local storage, where all threads that are not workers share one per-thread record.
#define EIGEN_AVOID_THREAD_LOCAL
#define EIGEN_USE_THREADS
#include "main.h"
#include "Eigen/ThreadPool"

// Closures scheduled from several free-standing threads at once all run. Under ThreadSanitizer this also checks that
// the choice of a queue does not write state shared by those threads.
static void test_concurrent_schedule() {
  constexpr int kCallers = 3, kPerCaller = 2000;
  std::atomic<int> ran(0);
  {
    ThreadPool tp(3);
    std::vector<std::thread> callers;
    for (int c = 0; c < kCallers; ++c)
      callers.emplace_back([&] {
        for (int i = 0; i < kPerCaller; ++i) tp.Schedule([&] { ++ran; });
      });
    for (std::thread& t : callers) t.join();
  }  // The destructor runs the closures that are still queued.
  VERIFY_IS_EQUAL(ran.load(), kCallers * kPerCaller);
}

template <typename Cond>
static bool spin_wait(Cond cond, int timeout_seconds = 60) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
  while (!cond()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

static constexpr int kFillers = 1024 + 76;  // More than a worker's queue holds.

// On a full queue, a task from a free-standing thread runs in place on its caller, and so do the tasks that it
// schedules. Those threads share one per-thread record, where the pool must not keep the nesting of a thread's
// in-place runs. Under ThreadSanitizer this also checks that it does not write the record.
static void test_concurrent_schedule_on_full_queue() {
  static constexpr int kCallers = 3, kPerCaller = 2000, kNested = 4;
  std::atomic<bool> started(false), release(false);
  std::atomic<int> ran(0);
  std::function<void(int)> nest;
  ThreadPool tp(1);
  nest = [&](int levels) {
    ++ran;
    if (levels > 0) tp.Schedule([&nest, levels] { nest(levels - 1); });
  };
  tp.Schedule([&] {
    started = true;
    spin_wait([&] { return release.load(); });
  });
  VERIFY(spin_wait([&] { return started.load(); }));
  for (int i = 0; i < kFillers; ++i) tp.Schedule([] {});
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c)
    callers.emplace_back([&] {
      for (int i = 0; i < kPerCaller; ++i) tp.Schedule([&nest] { nest(kNested); });
    });
  for (std::thread& t : callers) t.join();
  // The worker is still held, so every task ran on the thread that scheduled it.
  VERIFY_IS_EQUAL(ran.load(), kCallers * kPerCaller * (kNested + 1));
  release = true;
}

// A worker has a per-thread record of its own, so the limit on nested in-place runs (kMaxInlineDepth) holds for a
// chain of tasks that each schedule their successor from a worker whose queue is full.
static void test_inline_chain_from_worker() {
  constexpr int kLinks = 20000, kInlineLimit = 128;
  std::atomic<int> links(0), depth(0), max_depth(0), fillers(0);
  std::atomic<bool> done(false);
  std::function<void()> link;
  ThreadPool tp(1);
  link = [&] {
    const int d = ++depth;
    int seen = max_depth.load();
    while (d > seen && !max_depth.compare_exchange_weak(seen, d)) {
    }
    if (++links < kLinks) tp.Schedule(link);
    --depth;
  };
  tp.Schedule([&] {
    for (int i = 0; i < kFillers; ++i) tp.Schedule([&] { ++fillers; });
    tp.Schedule(link);
    done = true;
  });
  VERIFY(spin_wait([&] { return done.load() && fillers.load() == kFillers; }));
  VERIFY(spin_wait([&] { return depth.load() == 0 && links.load() == kLinks; }));
  VERIFY_LE(max_depth.load(), kInlineLimit + 1);
}

EIGEN_DECLARE_TEST(threads_non_blocking_thread_pool_avoid_tls) {
#ifdef EIGEN_THREAD_LOCAL
  VERIFY(false);  // EIGEN_AVOID_THREAD_LOCAL did not take effect.
#endif
  CALL_SUBTEST(test_concurrent_schedule());
  CALL_SUBTEST(test_concurrent_schedule_on_full_queue());
  CALL_SUBTEST(test_inline_chain_from_worker());
}
