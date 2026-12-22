// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 Weiwei Kong <weiweikong@google.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS
#include "main.h"
#include "Eigen/ThreadPool"

#include <chrono>
#include <cstdlib>
#include <functional>
#include <future>
#include <mutex>
#include <set>
#include <thread>

struct TestData {
  std::unique_ptr<ThreadPool> tp;
  std::vector<uint64_t> data;
};

TestData make_test_data(int num_threads, std::size_t num_shards) {
  return {std::make_unique<ThreadPool>(num_threads), std::vector<uint64_t>(num_shards, 1)};
}

static void test_parallel_for(int granularity) {
  // Test correctness.
  const int kNumTasks = 100000;
  TestData test_data = make_test_data(/*num_threads=*/4, kNumTasks);
  std::atomic<uint64_t> sum(0);
  std::function<void(Index, Index)> binary_do_fn = [&](Index i, Index j) {
    for (Index k = i; k < j; ++k) sum.fetch_add(test_data.data[static_cast<std::size_t>(k)]);
  };
  ForkJoinScheduler::ParallelFor(0, kNumTasks, granularity, std::move(binary_do_fn), test_data.tp.get());
  VERIFY_IS_EQUAL(sum.load(), kNumTasks);
}

static void test_async_parallel_for() {
  // Test correctness.
  // NOTE: Granularity and type of `do_func` are checked in the synchronous tests.
  const int kNumThreads = 4;
  const int kNumTasks = 100;
  const int kNumAsyncCalls = kNumThreads * 4;
  TestData test_data = make_test_data(kNumThreads, kNumTasks);
  std::atomic<uint64_t> sum(0);
  std::function<void(Index, Index)> binary_do_fn = [&](Index i, Index j) {
    for (Index k = i; k < j; ++k) sum.fetch_add(test_data.data[static_cast<std::size_t>(k)]);
  };
  Barrier barrier(kNumAsyncCalls);
  std::function<void()> done = [&]() { barrier.Notify(); };
  for (int k = 0; k < kNumAsyncCalls; ++k) {
    test_data.tp->Schedule([&]() {
      ForkJoinScheduler::ParallelForAsync(0, kNumTasks, /*granularity=*/1, binary_do_fn, done, test_data.tp.get());
    });
  }
  barrier.Wait();
  VERIFY_IS_EQUAL(sum.load(), kNumTasks * kNumAsyncCalls);
}

// Pools too small to run both halves of a split at once: a thread that finds its right half unclaimed must run it.
static void test_parallel_for_small_pools() {
  for (int num_threads : {1, 2}) {
    constexpr int kNumTasks = 10000;
    std::atomic<int> visits[kNumTasks]{};
    ThreadPool tp(num_threads);
    ForkJoinScheduler::ParallelFor(
        0, kNumTasks, /*granularity=*/1,
        [&](Index i, Index j) {
          for (Index k = i; k < j; ++k) ++visits[k];
        },
        &tp);
    for (const auto& count : visits) VERIFY_IS_EQUAL(count.load(), 1);
  }
}

// Loops started from the body of a loop on the same pool.
static void test_nested_parallel_for() {
  TestData test_data = make_test_data(/*num_threads=*/4, /*num_shards=*/1);
  std::atomic<uint64_t> sum(0);
  ThreadPool* tp = test_data.tp.get();
  ForkJoinScheduler::ParallelFor(
      0, 2, /*granularity=*/1,
      [&](Index, Index) {
        ForkJoinScheduler::ParallelFor(
            0, 1000, 1, [&](Index i, Index j) { sum += static_cast<uint64_t>(j - i); }, tp);
      },
      tp);
  VERIFY_IS_EQUAL(sum.load(), 2000);
}

// Runs `f` on a thread of its own and ends the test program if it does not return.
static void run_with_watchdog(const char* what, const std::function<void()>& f) {
  std::future<void> finished = std::async(std::launch::async, f);
  if (finished.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
    std::fprintf(stderr, "%s hung\n", what);
    std::_Exit(EXIT_FAILURE);
  }
  finished.get();
}

// One nested loop on two workers: the other worker waits for the half that made it, so no worker is free to start it.
static void test_nested_parallel_for_without_free_worker() {
  std::atomic<bool> right_started(false);
  std::atomic<int> sum(0);
  ThreadPool tp(2);
  run_with_watchdog("One nested ParallelFor", [&]() {
    ForkJoinScheduler::ParallelFor(
        0, 2, /*granularity=*/1,
        [&](Index i, Index) {
          if (i == 0) {
            while (!right_started) std::this_thread::yield();
            return;
          }
          right_started = true;
          ForkJoinScheduler::ParallelFor(
              0, 100, 1, [&](Index a, Index b) { sum += static_cast<int>(b - a); }, &tp);
        },
        &tp);
  });
  VERIFY_IS_EQUAL(sum.load(), 100);
}

// Every iteration makes a nested loop, so all workers can be inside one. A worker that waits in a nested loop must not
// run another iteration of the outer one: the body may hold a lock across the nested call.
static thread_local bool in_nested_loop = false;

static void test_nested_parallel_for_in_every_iteration(int num_threads) {
  constexpr int kOuter = 512, kInner = 32;
  std::atomic<int> visits[kOuter][kInner]{};
  std::atomic<bool> reentered(false);
  ThreadPool tp(num_threads);
  run_with_watchdog("ParallelFor nested in every iteration", [&]() {
    ForkJoinScheduler::ParallelFor(
        0, kOuter, /*granularity=*/1,
        [&](Index start, Index end) {
          for (Index outer = start; outer < end; ++outer) {
            if (in_nested_loop) reentered = true;
            in_nested_loop = true;
            ForkJoinScheduler::ParallelFor(
                0, kInner, 1,
                [&, outer](Index i, Index j) {
                  for (Index k = i; k < j; ++k) {
                    ++visits[outer][k];
                    std::this_thread::yield();
                  }
                },
                &tp);
            in_nested_loop = false;
          }
        },
        &tp);
  });
  VERIFY(!reentered.load());
  for (const auto& inner : visits) {
    for (const auto& count : inner) VERIFY_IS_EQUAL(count.load(), 1);
  }
}

// The inner loops outnumber the workers. Check each loop when its callback runs and again after queued offers drain.
static void test_nested_parallel_for_async() {
  constexpr int kOuter = 16, kInner = 100;
  std::atomic<int> visits[kOuter][kInner]{};
  std::atomic<int> completions[kOuter]{};
  std::atomic<bool> incomplete(false);
  Barrier barrier(kOuter + 1);
  {
    ThreadPool tp(4);
    ForkJoinScheduler::ParallelForAsync(
        0, kOuter, /*granularity=*/1,
        [&](Index start, Index end) {
          for (Index outer = start; outer < end; ++outer) {
            ForkJoinScheduler::ParallelForAsync(
                0, kInner, /*granularity=*/1,
                [&, outer](Index i, Index j) {
                  for (Index k = i; k < j; ++k) ++visits[outer][k];
                },
                [&, outer]() {
                  for (const auto& count : visits[outer]) {
                    if (count.load() != 1) incomplete = true;
                  }
                  if (++completions[outer] == 1) barrier.Notify();
                },
                &tp);
          }
        },
        [&]() { barrier.Notify(); }, &tp);
    barrier.Wait();
  }
  VERIFY(!incomplete.load());
  for (int outer = 0; outer < kOuter; ++outer) {
    VERIFY_IS_EQUAL(completions[outer].load(), 1);
    for (const auto& count : visits[outer]) VERIFY_IS_EQUAL(count.load(), 1);
  }
}

// A pool task that waits for a loop to finish must not be run by a thread that is inside that loop: the loop could
// then never complete. The second worker is kept busy, so no other thread can run the loop's right half or the
// waiting task, and the thread running the loop would reach the waiting task in its queue.
static void test_pool_task_waits_for_loop() {
  // The pool is declared last, so its destructor joins the workers before the state their tasks use is destroyed.
  std::atomic<bool> blocker_started(false), release_blocker(false);
  std::atomic<bool> loop_done(false), waiter_finished(false);
  std::atomic<int> covered(0);
  std::promise<void> finished;
  std::future<void> finished_future = finished.get_future();
  ThreadPool tp(2);
  tp.Schedule([&]() {
    blocker_started = true;
    while (!release_blocker) std::this_thread::yield();
  });
  while (!blocker_started) std::this_thread::yield();
  ForkJoinScheduler::ParallelForAsync(
      0, 2, /*granularity=*/1,
      [&](Index i, Index j) {
        covered += static_cast<int>(j - i);
        if (i == 0) {
          // Runs on the thread that evaluates the left half, so the task lands in that thread's own queue.
          tp.Schedule([&]() {
            while (!loop_done) std::this_thread::yield();
            waiter_finished = true;
            finished.set_value();
          });
        }
      },
      [&]() { loop_done = true; }, &tp);
  if (finished_future.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
    std::fprintf(stderr, "ParallelForAsync hung: a pool task waiting for the loop ran inside the loop\n");
    std::_Exit(EXIT_FAILURE);
  }
  release_blocker = true;
  VERIFY(waiter_finished.load());
  VERIFY_IS_EQUAL(covered.load(), 2);
}

// With one worker, the first loop leaves its offer queued and the next loop reuses the same fork record.
// Running the old task while the new right half is unclaimed must leave that half for the new loop.
static void test_stale_offer_cannot_claim_new_generation() {
  ThreadPool tp(1);
  ThreadPool::Task stale;
  Notification ready;
  ForkJoinScheduler::ParallelForAsync(
      0, 2, 1, [](Index, Index) {},
      [&]() {
        tp.MaybeGetTask(&stale);
        ready.Notify();
      },
      &tp);
  ready.Wait();
  VERIFY(bool(stale.f));

  int right_runs = 0;
  int runs_after_stale = -1;
  ForkJoinScheduler::ParallelFor(
      0, 2, 1,
      [&](Index i, Index) {
        if (i == 0) {
          stale.f();
          runs_after_stale = right_runs;
        } else {
          ++right_runs;
        }
      },
      &tp);
  VERIFY_IS_EQUAL(runs_after_stale, 0);
  VERIFY_IS_EQUAL(right_runs, 1);
}

// Forks that the owner claims itself leave no-op offers in its queue. They must not fill it: a task that a loop body
// schedules would then run in place, inside the loop, and one that waits for the loop would deadlock it. The pool has
// one worker, so nothing else drains the queue while the loop runs.
static thread_local bool in_schedule_call = false;

static void test_stale_offers_do_not_displace_tasks() {
  const Index kLeaves = 20000;  // More forks than the 1024 slots of a queue.
  const int kEvery = 1000;
  std::atomic<int> scheduled(0), ran_in_place(0), ran(0);
  ThreadPool tp(1);
  ForkJoinScheduler::ParallelFor(
      0, kLeaves, /*granularity=*/1,
      [&](Index i, Index j) {
        for (Index k = i; k < j; ++k) {
          if (k % kEvery != 0) continue;
          ++scheduled;
          in_schedule_call = true;
          tp.Schedule([&]() {
            if (in_schedule_call) ++ran_in_place;
            ++ran;
          });
          in_schedule_call = false;
        }
      },
      &tp);
  // The pool's destructor would run the queued tasks after the counters are gone, so wait for them here.
  while (ran.load() < scheduled.load()) std::this_thread::yield();
  VERIFY_IS_EQUAL(scheduled.load(), static_cast<int>(kLeaves / kEvery));
  VERIFY_IS_EQUAL(ran_in_place.load(), 0);
}

// A loop on a worker whose queue is full, so each offer runs in place: the worker claims its own right half, before it
// runs the left one. `depth` more in-place runs lie around the loop, so that near the limit on them offers are parked.
static void test_parallel_for_on_worker_with_full_queue(int depth) {
  constexpr int kNumTasks = 1024;
  std::atomic<int> visits[kNumTasks]{};
  std::atomic<Index> first(-1);
  Barrier barrier(1);
  ThreadPool tp(1);
  std::function<void(int)> run_at_depth = [&](int d) {
    if (d > 0) {
      tp.Schedule([&, d]() { run_at_depth(d - 1); });
      return;
    }
    ForkJoinScheduler::ParallelForAsync(
        0, kNumTasks, /*granularity=*/1,
        [&](Index i, Index j) {
          Index none = -1;
          first.compare_exchange_strong(none, i);
          for (Index k = i; k < j; ++k) ++visits[k];
        },
        [&]() { barrier.Notify(); }, &tp);
  };
  tp.Schedule([&]() {
    for (int i = 0; i < 1024; ++i) tp.Schedule([]() {});  // The capacity of a queue.
    run_at_depth(depth);
  });
  barrier.Wait();
  if (depth == 0) VERIFY_IS_EQUAL(first.load(), Index(kNumTasks - 1));
  for (const auto& count : visits) VERIFY_IS_EQUAL(count.load(), 1);
}

// A thread waiting for a right half that another thread claimed helps with the offers made inside that half. The
// iterations from `heavy_start` on, all in the right half, each wait a while for a second thread to start one, which
// happens on two workers only if the waiting thread claims an offer inside the half. The first iteration waits until
// one of them has started, so the worker that runs it cannot have claimed the right half itself.
static void test_waiter_helps_inside_claimed_half(Index size, Index heavy_start) {
  std::mutex mutex;
  std::set<std::thread::id> heavy_threads;
  std::atomic<bool> heavy_started(false);
  auto wait_until = [](std::chrono::milliseconds timeout, const std::function<bool()>& ready) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!ready() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  };
  ThreadPool tp(2);
  ForkJoinScheduler::ParallelFor(
      0, size, /*granularity=*/1,
      [&](Index i, Index j) {
        for (Index k = i; k < j; ++k) {
          if (k == 0) wait_until(std::chrono::seconds(10), [&]() { return heavy_started.load(); });
          if (k < heavy_start) continue;
          {
            std::lock_guard<std::mutex> lock(mutex);
            heavy_threads.insert(std::this_thread::get_id());
          }
          heavy_started = true;
          // A bounded wait: a claimer past kMaxOutstandingForks offers only at the forks it makes once a thread
          // waits for it, hence after this iteration.
          wait_until(std::chrono::milliseconds(50), [&]() {
            std::lock_guard<std::mutex> lock(mutex);
            return heavy_threads.size() >= 2;
          });
        }
      },
      &tp);
  VERIFY_IS_EQUAL(heavy_threads.size(), 2u);
}

// Three workers and [0, 16), which splits at 9, 13, 15 and 14. The first iterations of [0, 9) and [9, 13) wait until 13
// has started, so three threads run [0, 9), [9, 13) and [13, 14), and the first then waits for a half whose claimer
// has no unclaimed offer: 14 and 15 are offered by the third. They, and 13, wait for each other.
static void test_waiter_helps_outside_claimed_half() {
  std::atomic<bool> heavy_started(false);
  std::atomic<int> heavy(0), max_heavy(0);
  auto wait_until = [](const std::function<bool()>& ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  };
  ThreadPool tp(3);
  ForkJoinScheduler::ParallelFor(
      0, 16, /*granularity=*/1,
      [&](Index i, Index j) {
        for (Index k = i; k < j; ++k) {
          if (k == 0 || k == 9) wait_until([&]() { return heavy_started.load(); });
          if (k < 13) continue;
          if (++heavy == 3) max_heavy = 3;
          heavy_started = true;
          wait_until([&]() { return max_heavy.load() == 3; });
          --heavy;
        }
      },
      &tp);
  VERIFY_IS_EQUAL(max_heavy.load(), 3);
}

EIGEN_DECLARE_TEST(fork_join) {
  // A granularity below 1 is treated as 1.
  CALL_SUBTEST(test_parallel_for(0));
  CALL_SUBTEST(test_parallel_for(-3));
  CALL_SUBTEST(test_parallel_for(1));
  CALL_SUBTEST(test_parallel_for(2));
  CALL_SUBTEST(test_async_parallel_for());
  CALL_SUBTEST(test_parallel_for_small_pools());
  CALL_SUBTEST(test_nested_parallel_for());
  CALL_SUBTEST(test_nested_parallel_for_without_free_worker());
  for (int num_threads : {1, 2, 4}) CALL_SUBTEST(test_nested_parallel_for_in_every_iteration(num_threads));
  CALL_SUBTEST(test_nested_parallel_for_async());
  CALL_SUBTEST(test_pool_task_waits_for_loop());
  CALL_SUBTEST(test_stale_offer_cannot_claim_new_generation());
  CALL_SUBTEST(test_stale_offers_do_not_displace_tasks());
  // [0, 64) splits at 36 at granularity 1: the whole right half is heavy.
  CALL_SUBTEST(test_waiter_helps_inside_claimed_half(64, 36));
  // [0, 512) splits at 288, and [288, 512) at 414. The claimer of the right half forks 125 times in [288, 414) before
  // it reaches the heavy part, which is more than the offers it may leave in its queue.
  CALL_SUBTEST(test_waiter_helps_inside_claimed_half(512, 414));
  CALL_SUBTEST(test_waiter_helps_outside_claimed_half());
  // In-place runs nest at most 128 deep on a thread.
  for (int depth : {0, 100, 126, 127, 128}) CALL_SUBTEST(test_parallel_for_on_worker_with_full_queue(depth));
}
