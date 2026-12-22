// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 Weiwei Kong <weiweikong@google.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_FORKJOIN_H
#define EIGEN_THREADPOOL_FORKJOIN_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

// ForkJoinScheduler provides implementations of various non-blocking ParallelFor algorithms for unary
// and binary parallel tasks. More specifically, the implementations follow the binary tree-based
// algorithm from the following paper:
//
//   Lea, D. (2000, June). A java fork/join framework. *In Proceedings of the
//   ACM 2000 conference on Java Grande* (pp. 36-43).
//
// For a given binary task function `f(i,j)` and integers `num_threads`, `granularity`, `start`, and `end`,
// the implemented parallel for algorithm schedules and executes at most `num_threads` of the functions
// from the following set in parallel (either synchronously or asynchronously):
//
//   f(start,start+s_1), f(start+s_1,start+s_2), ..., f(start+s_n,end)
//
// where `s_{j+1} - s_{j}` and `end - s_n` are roughly within a factor of two of `granularity`. For a unary
// task function `g(k)`, the same operation is applied with
//
//   f(i,j) = [&](){ for(Index k = i; k < j; ++k) g(k); };
//
// Note that the parameter `granularity` should be tuned by the user based on the trade-off of running the
// given task function sequentially vs. scheduling individual tasks in parallel. A `granularity` below 1, such as
// 0 from a computed `size / num_threads` on a short range, is treated as 1. An example of a partially
// tuned `granularity` is in `Eigen::CoreThreadPoolDevice::parallelFor(...)` where the template
// parameter `PacketSize` and float input `cost` are used to indirectly compute a granularity level for a
// given task function.
//
// Example usage #1 (synchronous):
// ```
// ThreadPool thread_pool(num_threads);
// ForkJoinScheduler::ParallelFor(0, num_tasks, granularity, std::move(parallel_task), &thread_pool);
// ```
//
// Example usage #2 (executing multiple tasks asynchronously, each one parallelized with ParallelFor):
// ```
// ThreadPool thread_pool(num_threads);
// Barrier barrier(num_async_calls);
// auto done = [&](){ barrier.Notify(); };
// for (Index k=0; k<num_async_calls; ++k) {
//   ForkJoinScheduler::ParallelForAsync(task_start[k], task_end[k], granularity[k], parallel_task[k], done,
//   &thread_pool);
// }
// barrier.Wait();
// ```
class ForkJoinScheduler {
 public:
  // Runs `do_func` asynchronously for the range [start, end) with a specified
  // granularity. `do_func` should be of type `std::function<void(Index,
  // Index)>`. `done()` is called exactly once after all tasks have been executed.
  //
  // Does not block the caller, so it may be called from a task of `thread_pool`.
  //
  // `do_func` must not wait for other tasks of `thread_pool`, such as one that it schedules itself, or the blocks of a
  // Tensor expression that it evaluates on a `ThreadPoolDevice` over `thread_pool`, which schedules nothing visibly but
  // waits for them. A thread that has finished its part of the loop waits for the threads still running the rest, and
  // runs no pool task meanwhile except parts of the loop (one that waits for the loop to finish could never be
  // released). If every other worker is busy, a task that `do_func` waits for may therefore never run. `do_func` may
  // call `ParallelFor` on `thread_pool`, which then waits only for threads that already run parts of the inner loop.
  template <typename DoFnType, typename DoneFnType, typename ThreadPoolEnv>
  static void ParallelForAsync(Index start, Index end, Index granularity, DoFnType&& do_func, DoneFnType&& done,
                               ThreadPoolTempl<ThreadPoolEnv>* thread_pool) {
    if (start >= end) {
      done();
      return;
    }
    granularity = numext::maxi<Index>(granularity, 1);
    thread_pool->Schedule([start, end, granularity, thread_pool, do_func = std::forward<DoFnType>(do_func),
                           done = std::forward<DoneFnType>(done)]() {
      RunLoop(start, end, granularity, do_func, thread_pool);
      done();
    });
  }

  // Synchronous variant of ParallelForAsync. The same restriction applies to `do_func`: it must not wait for other
  // tasks of `thread_pool`. Calls may nest: on a worker of `thread_pool`, the loop starts on the calling thread, so
  // it finishes even if no other worker is free.
  template <typename DoFnType, typename ThreadPoolEnv>
  static void ParallelFor(Index start, Index end, Index granularity, DoFnType&& do_func,
                          ThreadPoolTempl<ThreadPoolEnv>* thread_pool) {
    if (start >= end) return;
    if (thread_pool->CurrentThreadId() != -1) {
      RunLoop(start, end, numext::maxi<Index>(granularity, 1), do_func, thread_pool);
      return;
    }
    std::atomic<bool> finished(false);
    Barrier barrier(1);
    auto done = [&finished, &barrier]() {
      finished.store(true, std::memory_order_release);
      barrier.Notify();
    };
    const std::size_t parked = thread_pool->NumParkedTasks();
    ParallelForAsync(start, end, granularity, std::forward<DoFnType>(do_func), done, thread_pool);
    // At the limit on nested in-place runs, with every queue full, Schedule() parks the root on this thread's stack,
    // where no other thread can run it. The pool then has one more task parked here and the root has not finished. A
    // root that ran in place has finished, whatever it left parked.
    if (thread_pool->NumParkedTasks() > parked && !finished.load(std::memory_order_acquire)) {
      thread_pool->PopParkedTask().f();
    }
    barrier.Wait();
  }

 private:
  // Runs `left_thunk` and `right_thunk`, possibly in parallel. `right_thunk` is offered to the pool; after
  // `left_thunk` the caller runs it unless another thread has claimed it, and then waits for that thread, running
  // meanwhile the offers that thread makes inside the half, or else any offer of the loop that `loop` identifies. It
  // never runs unrelated pool tasks: one that blocks until this call returns could never be released. Nor does it run
  // offers of a loop around this one: the body that made this loop may hold a lock that they take.
  //
  // No pool size deadlocks, provided the loop body waits for no other pool task: if the innermost call F of a thread
  // waits for a half S, and the innermost call F' of the thread that claimed S waits too, then
  // start(F) < claim(S) < start(F'), so such waits cannot form a cycle.
  //
  // A worker whose queue holds kMaxOutstandingForks offers that have not started schedules no more, so no-op
  // offers cannot fill the queue and make later Schedule() calls run in place. It then runs both halves itself, unless
  // a thread is waiting for a half that it runs: that thread finds the offer on the worker's stack, without a task. A
  // scheduled task can outlive this call in a queue, so it names a pool-owned record and a generation, and touches this
  // frame only after winning the claim.
  template <typename LeftType, typename RightType, typename ThreadPoolEnv>
  static void ForkJoin(LeftType&& left_thunk, RightType&& right_thunk, const void* loop,
                       ThreadPoolTempl<ThreadPoolEnv>* thread_pool) {
    using Pool = ThreadPoolTempl<ThreadPoolEnv>;
    typename Pool::ForkStack* stack = nullptr;
    bool schedule = false;
    typename Pool::ForkRecord* record = thread_pool->EnterFork(&stack, &schedule);
    if (record == nullptr) {
      // EnterFork() lists the cases. A non-worker gets here only when a full queue ran the enclosing task in place.
      std::forward<LeftType>(left_thunk)();
      std::forward<RightType>(right_thunk)();
      return;
    }
    struct Right {
      RightType* thunk;
      std::atomic<bool> done;
    } right{&right_thunk, {false}};
    const uint64_t generation = (record->state.load(std::memory_order_relaxed) >> 1) + 1;
    record->claimer.store(nullptr, std::memory_order_relaxed);
    record->loop.store(loop, std::memory_order_relaxed);
    record->ctx = &right;
    record->run = [](void* ctx) {
      Right* r = static_cast<Right*>(ctx);
      std::forward<RightType> (*r->thunk)();
      r->done.store(true, std::memory_order_release);
    };
    record->state.store(generation << 1, std::memory_order_release);
    if (schedule) thread_pool->Schedule(ForkTask<Pool>{record, generation});

    std::forward<LeftType>(left_thunk)();

    uint64_t unclaimed = generation << 1;
    if (record->state.compare_exchange_strong(unclaimed, (generation << 1) | 1, std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
      std::forward<RightType>(right_thunk)();
    } else {
      typename Pool::ForkStack* watched = nullptr;
      for (int spins = 0; !right.done.load(std::memory_order_acquire);) {
        if (watched == nullptr) watched = Pool::WatchClaimer(record);
        typename Pool::ForkRecord* offer = Pool::ClaimOfferInside(record, right.done);
        // Scanning every worker's stack costs their forks cache misses, so do it only when the wait is not short.
        if (offer == nullptr && spins == kSpinsBeforeYield) offer = thread_pool->ClaimOfferOfLoop(stack, loop);
        if (offer != nullptr) {
          offer->run(offer->ctx);
          spins = 0;
        } else if (spins < kSpinsBeforeYield) {
          ++spins;
        } else {
          EIGEN_THREAD_YIELD();
        }
      }
      if (watched != nullptr) Pool::UnwatchClaimer(watched);
    }
    thread_pool->ExitFork(stack);
  }

  static constexpr int kSpinsBeforeYield = 64;

  // The task that offers the right half of a fork to the pool. It is two words, so std::function stores it in place.
  template <typename Pool>
  struct ForkTask {
    typename Pool::ForkRecord* record;
    uint64_t generation;
    void operator()() const {
      Pool::StartForkTask(record);
      if (Pool::ClaimFork(record, generation)) record->run(record->ctx);
    }
  };

  static Index ComputeMidpoint(Index start, Index end, Index granularity) {
    // Typical workloads choose initial values of `{start, end, granularity}` such that `end - start` and
    // `granularity` are powers of two. Since modern processors usually implement (2^x)-way
    // set-associative caches, we minimize the number of cache misses by choosing midpoints that are not
    // powers of two (to avoid having two addresses in the main memory pointing to the same point in the
    // cache). More specifically, we choose the midpoint at (roughly) the 9/16 mark.
    const Index size = end - start;
    const Index offset = numext::round_down(9 * (size + 1) / 16, granularity);
    return start + offset;
  }

  // Runs a whole loop, starting on the calling thread.
  template <typename DoFnType, typename ThreadPoolEnv>
  static void RunLoop(Index start, Index end, Index granularity, DoFnType&& do_func,
                      ThreadPoolTempl<ThreadPoolEnv>* thread_pool) {
    // Its address identifies the loop while it runs. That of `do_func` would not: loops can share one.
    char loop = 0;
    RunParallelFor(start, end, granularity, do_func, &loop, thread_pool);
  }

  template <typename DoFnType, typename ThreadPoolEnv>
  static void RunParallelFor(Index start, Index end, Index granularity, DoFnType&& do_func, const void* loop,
                             ThreadPoolTempl<ThreadPoolEnv>* thread_pool) {
    Index mid = ComputeMidpoint(start, end, granularity);
    if ((end - start) < granularity || mid == start || mid == end) {
      do_func(start, end);
      return;
    }
    ForkJoin([start, mid, granularity, &do_func, loop,
              thread_pool]() { RunParallelFor(start, mid, granularity, do_func, loop, thread_pool); },
             [mid, end, granularity, &do_func, loop, thread_pool]() {
               RunParallelFor(mid, end, granularity, do_func, loop, thread_pool);
             },
             loop, thread_pool);
  }
};

}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_FORKJOIN_H
