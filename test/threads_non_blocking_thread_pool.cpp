// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Dmitry Vyukov <dvyukov@google.com>
// Copyright (C) 2016 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS
#include "main.h"
#include "Eigen/ThreadPool"

// Spin-wait with yielding until the condition is met, or fail after a timeout.
// Returns true if the condition was met before the deadline.
template <typename Cond>
static bool spin_wait(Cond cond, int timeout_seconds = 60) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
  while (!cond()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

static void test_create_destroy_empty_pool() {
  // Just create and destroy the pool. This will wind up and tear down worker
  // threads. Ensure there are no issues in that logic.
  for (int i = 0; i < 16; ++i) {
    ThreadPool tp(i);
  }
}

static thread_local bool delaying_environment_worker = false;

struct DelayingThreadEnvironment {
  using EnvThread = StlThreadEnvironment::EnvThread;

  struct Task {
    std::function<void()> f;
    Task() = default;
    Task(Task&&) = default;
    Task& operator=(Task&& other) {
      f = std::move(other.f);
      // Widen the interval between taking a task and retiring the worker's spinner.
      if (f && delaying_environment_worker) std::this_thread::sleep_for(std::chrono::microseconds(100));
      return *this;
    }
  };

  EnvThread* CreateThread(std::function<void()> f) {
    return new EnvThread([f = std::move(f)]() {
      delaying_environment_worker = true;
      f();
    });
  }
  Task CreateTask(std::function<void()> f) {
    Task task;
    task.f = std::move(f);
    return task;
  }
  void ExecuteTask(const Task& task) { task.f(); }
};

template <typename Environment = StlThreadEnvironment>
static void test_parallelism(bool allow_spinning, int kThreads = 16) {
  // Test we never-ever fail to match available tasks with idle threads.
  // The phases below require a multiple of four threads.
  ThreadPoolTempl<Environment> tp(kThreads, allow_spinning);
  VERIFY_IS_EQUAL(tp.NumThreads(), kThreads);
  VERIFY_IS_EQUAL(tp.CurrentThreadId(), -1);
  for (int iter = 0; iter < 100; ++iter) {
    std::atomic<int> running(0);
    std::atomic<int> done(0);
    std::atomic<int> phase(0);
    // Schedule kThreads tasks and ensure that they all are running.
    for (int i = 0; i < kThreads; ++i) {
      tp.Schedule([&]() {
        const int thread_id = tp.CurrentThreadId();
        VERIFY_GE(thread_id, 0);
        VERIFY_LE(thread_id, kThreads - 1);
        running++;
        while (phase < 1) {
          std::this_thread::yield();
        }
        done++;
      });
    }
    VERIFY(spin_wait([&] { return running == kThreads; }));
    running = 0;
    phase = 1;
    // Now, while the previous tasks exit, schedule another kThreads tasks and
    // ensure that they are running.
    for (int i = 0; i < kThreads; ++i) {
      tp.Schedule([&, i]() {
        running++;
        while (phase < 2) {
          std::this_thread::yield();
        }
        // When all tasks are running, half of tasks exit, quarter of tasks
        // continue running and quarter of tasks schedule another 2 tasks each.
        // Concurrently main thread schedules another quarter of tasks.
        // This gives us another kThreads tasks and we ensure that they all
        // are running.
        if (i < kThreads / 2) {
        } else if (i < 3 * kThreads / 4) {
          running++;
          while (phase < 3) {
            std::this_thread::yield();
          }
          done++;
        } else {
          for (int j = 0; j < 2; ++j) {
            tp.Schedule([&]() {
              running++;
              while (phase < 3) {
                std::this_thread::yield();
              }
              done++;
            });
          }
        }
        done++;
      });
    }
    VERIFY(spin_wait([&] { return running == kThreads; }));
    running = 0;
    phase = 2;
    for (int i = 0; i < kThreads / 4; ++i) {
      tp.Schedule([&]() {
        running++;
        while (phase < 3) {
          std::this_thread::yield();
        }
        done++;
      });
    }
    VERIFY(spin_wait([&] { return running == kThreads; }));
    phase = 3;
    VERIFY(spin_wait([&] { return done == 3 * kThreads; }));
  }
}

// The destructor runs all scheduled work, including work that a running task schedules and waits for, so no worker
// may exit while another one runs a task. The race in WaitForWork() that broke this is too narrow to hit without a
// delay inside it, so this checks the contract rather than the interleaving.
static void test_destroy_with_nested_work(bool allow_spinning) {
  for (int iter = 0; iter < 100; ++iter) {
    std::atomic<int> done(0);
    {
      ThreadPool tp(2, allow_spinning);
      tp.Schedule([&]() {
        // One worker waits here, the other one has to run the subtask.
        std::atomic<bool> subtask_done(false);
        tp.Schedule([&]() {
          done++;
          subtask_done = true;
        });
        VERIFY(spin_wait([&] { return subtask_done.load(); }));
        done++;
      });
    }
    VERIFY_IS_EQUAL(done.load(), 2);
  }
}

static void test_cancel() {
  ThreadPool tp(2);

  // Schedule a large number of closure that each sleeps for one second. This
  // will keep the thread pool busy for much longer than the default test timeout.
  for (int i = 0; i < 1000; ++i) {
    tp.Schedule([]() { std::this_thread::sleep_for(std::chrono::milliseconds(2000)); });
  }

  // Cancel the processing of all the closures that are still pending.
  tp.Cancel();
}

// A closure that is still running when Cancel() is called, and then schedules another one, leaves that closure in
// its worker's queue. The destructor must discard it only after the workers have exited: ~RunQueue asserts that the
// queue is empty, and the queues' owner-only operations must not run beside the workers.
static void test_cancel_while_task_schedules() {
  for (int threads : {1, 2, 4}) {
    std::atomic<bool> started(false), cancelled(false);
    {
      ThreadPool tp(threads);
      tp.Schedule([&] {
        started = true;
        while (!cancelled) std::this_thread::yield();
        // By now the destructor is waiting to join this worker; the closures scheduled below must still be discarded.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (int i = 0; i < 4; ++i) tp.Schedule([] {});
      });
      VERIFY(spin_wait([&] { return started.load(); }));
      tp.Cancel();
      cancelled = true;
    }
  }
}

// A closure that is running at Cancel() may wait for something that a queued closure owns. Cancel() discards queued
// closures without running them, so destroying them must not wait for the running one to return: it is destroyed
// before the workers are joined. The pool is destroyed in a thread, so that a hang fails the test instead of
// stopping it.
static void test_cancel_destroys_queued_closures_before_join() {
  struct State {
    std::atomic<bool> finished{false}, released{false};
  };
  for (int threads : {1, 2, 4}) {
    auto state = std::make_shared<State>();
    std::thread driver([state, threads] {
      {
        ThreadPool tp(threads);
        // The owner of a queued closure: its destruction releases the waiting closure.
        std::shared_ptr<void> owner(nullptr, [state](void*) { state->released = true; });
        std::atomic<int> running(0);
        // Occupy every worker, so that the closure scheduled below stays queued.
        for (int i = 0; i < threads; ++i) {
          tp.Schedule([state, &running] {
            ++running;
            while (!state->released) std::this_thread::yield();
          });
        }
        while (running < threads) std::this_thread::yield();
        tp.Schedule([owner] {});
        owner.reset();
        tp.Cancel();
      }
      state->finished = true;
    });
    const bool done = spin_wait([&] { return state->finished.load(); }, 30);
    if (!done) std::cerr << "~ThreadPool did not return after Cancel(), " << threads << " threads\n";
    VERIFY(done);
    if (!done) {
      driver.detach();
      return;
    }
    driver.join();
  }
}

// A worker that passed the cancellation check of its loop may reach WaitForWork() after Cancel() has notified the
// waiters. It must see the cancellation after Prewait(): the other workers leave without blocking, so nothing would
// wake it again, and the destructor would wait for it forever. The window is narrow, so run many short lifetimes with
// a Cancel() at a random point, in a thread that a hang cannot take the test down with: the test fails when the
// lifetimes stop completing.
static void test_cancel_races_with_idle_workers() {
  std::atomic<bool> finished(false);
  std::atomic<int> completed(0);
  std::thread driver([&] {
    for (int iter = 0; iter < 3000; ++iter) {
      {
        ThreadPool tp(2 + iter % 3);
        const int tasks = internal::random<int>(0, 4);
        for (int i = 0; i < tasks; ++i) {
          const int micros = internal::random<int>(0, 50);
          tp.Schedule([micros] {
            const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(micros);
            while (std::chrono::steady_clock::now() < end) {
            }
          });
        }
        for (int i = internal::random<int>(0, 100); i > 0; --i) std::this_thread::yield();
        tp.Cancel();
      }  // The destructor returns only when every worker has exited.
      completed = iter + 1;
    }
    finished = true;
  });
  int seen = 0;
  while (!finished) {
    const bool progress = spin_wait([&] { return finished.load() || completed.load() > seen; }, 30);
    if (!progress) std::cerr << "no pool was destroyed after iteration " << seen << "\n";
    VERIFY(progress);
    seen = completed.load();
  }
  driver.join();
}

static void test_pool_partitions() {
  const int kThreads = 2;

  std::atomic<int> running(0);
  std::atomic<int> done(0);
  std::atomic<int> phase(0);

  {
    ThreadPool tp(kThreads);

    // Assign each thread to its own partition, so that stealing other work only
    // occurs globally when a thread is idle.
    std::vector<std::pair<unsigned, unsigned>> steal_partitions(kThreads);
    for (unsigned i = 0; i < kThreads; ++i) {
      steal_partitions[i] = std::make_pair(i, i + 1);
    }
    tp.SetStealPartitions(steal_partitions);

    // Schedule kThreads tasks and ensure that they all are running.
    for (int i = 0; i < kThreads; ++i) {
      tp.Schedule([&]() {
        const int thread_id = tp.CurrentThreadId();
        VERIFY_GE(thread_id, 0);
        VERIFY_LE(thread_id, kThreads - 1);
        ++running;
        while (phase < 1) {
          std::this_thread::yield();
        }
        ++done;
      });
    }
    VERIFY(spin_wait([&] { return running == kThreads; }));
    // Schedule each closure to only run on thread 'i' and verify that it does.
    for (int i = 0; i < kThreads; ++i) {
      tp.ScheduleWithHint(
          [&, i]() {
            ++running;
            const int thread_id = tp.CurrentThreadId();
            VERIFY_IS_EQUAL(thread_id, i);
            while (phase < 2) {
              std::this_thread::yield();
            }
            ++done;
          },
          i, i + 1);
    }
    running = 0;
    phase = 1;
    VERIFY(spin_wait([&] { return running == kThreads; }));
    running = 0;
    phase = 2;
  }
}

// A worker of another pool gets no work from this pool's queues.
static void test_maybe_get_task_from_other_pool() {
  std::atomic<int> taken(0);
  Barrier busy(1), release(1), done(4);
  // Declared last, so both pools are joined before the barriers their tasks use are destroyed.
  ThreadPool a(4), b(1);
  b.Schedule([&]() {
    busy.Notify();
    release.Wait();
  });
  busy.Wait();
  b.Schedule([]() {});
  for (int i = 0; i < 4; ++i) {
    a.Schedule([&]() {
      ThreadPool::Task t;
      b.MaybeGetTask(&t);
      if (t.f) ++taken;
      done.Notify();
    });
  }
  done.Wait();
  release.Notify();
  VERIFY_IS_EQUAL(taken.load(), 0);
}

// A pool that overrides only ScheduleWithHint() sees the tasks given to Schedule() as well.
struct HintCountingPool : ThreadPool {
  explicit HintCountingPool(int num_threads) : ThreadPool(num_threads) {}
  void ScheduleWithHint(std::function<void()> fn, int start, int limit) override {
    ++hinted;
    ThreadPool::ScheduleWithHint(std::move(fn), start, limit);
  }
  std::atomic<int> hinted{0};
};

static void test_schedule_goes_through_schedule_with_hint() {
  std::atomic<int> ran(0);
  {
    HintCountingPool tp(2);
    tp.Schedule([&]() { ++ran; });
    static_cast<ThreadPoolInterface&>(tp).Schedule([&]() { ++ran; });
    VERIFY_IS_EQUAL(tp.hinted.load(), 2);
    tp.ScheduleWithHint([&]() { ++ran; }, 0, 1);
    VERIFY_IS_EQUAL(tp.hinted.load(), 3);
  }
  VERIFY_IS_EQUAL(ran.load(), 3);
}

// Creates no threads, so that a missing assertion does not start kMaxWaiters + 1 of them.
struct NoThreadEnvironment : StlThreadEnvironment {
  struct EnvThread {
    void OnCancel() {}
  };
  EnvThread* CreateThread(const std::function<void()>&) { return new EnvThread; }
};

// The pool's EventCount cannot wake a parked worker whose index is kMaxWaiters or more.
static void test_thread_count_limit() {
  VERIFY_RAISES_ASSERT(ThreadPoolTempl<NoThreadEnvironment>(EventCount::kMaxWaiters + 1));
}

// A chain of tasks that each schedule their successor must not recurse once per link when the queue is full and
// the tasks therefore run in place. Without a bound on the nesting, 200000 links overflow the stack.
static constexpr int kQueueSize = 1024;  // Capacity of a worker's queue.
static constexpr int kFillers = kQueueSize + 76;
static constexpr int kLinks = 200000;
// Nesting of in-place runs per thread beyond which the pool pushes a task elsewhere (kMaxInlineDepth).
static constexpr int kInlineLimit = 128;

// The pool is declared after the chains it runs and the flags its tasks use, so that the workers are joined before
// those go away.
struct InPlaceChain {
  InPlaceChain() {
    link = [this]() {
      const int d = ++depth;
      int seen = max_depth.load();
      while (d > seen && !max_depth.compare_exchange_weak(seen, d)) {
      }
      if (++links < kLinks) tp->Schedule(link);
      --depth;
    };
  }

  // Fills the calling thread's target queue, then starts the chain with the queue still full.
  void Run() {
    for (int i = 0; i < kFillers; ++i) tp->Schedule([this]() { ++fillers; });
    tp->Schedule(link);
  }

  ThreadPool* tp = nullptr;
  std::function<void()> link;
  std::atomic<int> links{0}, depth{0}, max_depth{0}, fillers{0};
};

static void test_inline_chain_from_worker() {
  InPlaceChain chain;
  std::atomic<bool> done(false);
  ThreadPool tp(1);
  chain.tp = &tp;
  tp.Schedule([&]() {
    chain.Run();
    done = true;
  });
  VERIFY(spin_wait([&] { return done.load(); }));
  VERIFY(spin_wait([&] { return chain.fillers.load() == kFillers; }));
  VERIFY(spin_wait([&] { return chain.depth.load() == 0 && chain.links.load() == kLinks; }));
  VERIFY_LE(chain.max_depth.load(), kInlineLimit + 1);
}

// Beyond the nesting limit a task goes to another queue with room, not to the parking list, so a caller that blocks
// on it is not stranded. The second worker is held busy, so its queue keeps what is pushed to it.
static void test_inline_chain_overflows_to_other_queue() {
  InPlaceChain chain;
  std::atomic<bool> started(false), release(false), done(false);
  std::atomic<int> links_at_return(-1);
  ThreadPool tp(2);
  chain.tp = &tp;
  tp.Schedule([&]() {
    started = true;
    spin_wait([&] { return release.load(); });
  });
  VERIFY(spin_wait([&] { return started.load(); }));
  tp.Schedule([&]() {
    chain.Run();
    // Read before this task returns: afterwards the first worker drains its queue, steals the next link and goes on.
    // Parking would have run the whole chain before this point.
    links_at_return = chain.links.load();
    done = true;
  });
  VERIFY(spin_wait([&] { return done.load(); }));
  VERIFY_LE(links_at_return.load(), kInlineLimit + 1);
  release = true;
  VERIFY(spin_wait([&] { return chain.links.load() == kLinks; }));
  VERIFY(spin_wait([&] { return chain.fillers.load() == kFillers; }));
  VERIFY(spin_wait([&] { return chain.depth.load() == 0; }));
  VERIFY_LE(chain.max_depth.load(), kInlineLimit + 1);
}

#ifdef EIGEN_THREAD_LOCAL
// The same from a thread that is not a worker, whose push goes to a queue held full by a busy worker.
static void test_inline_chain_from_external_thread() {
  InPlaceChain chain;
  std::atomic<bool> started(false), release(false);
  ThreadPool tp(1);
  chain.tp = &tp;
  tp.Schedule([&]() {
    started = true;
    spin_wait([&] { return release.load(); });
  });
  VERIFY(spin_wait([&] { return started.load(); }));
  chain.Run();
  VERIFY_IS_EQUAL(chain.links.load(), kLinks);
  VERIFY_IS_EQUAL(chain.depth.load(), 0);
  VERIFY_LE(chain.max_depth.load(), kInlineLimit + 1);
  release = true;
  VERIFY(spin_wait([&] { return chain.fillers.load() == kFillers; }));
}
#endif

// A one-worker pool whose worker is held busy and whose queue is full, so that every Schedule() from another thread
// runs its task in place.
struct FullPool {
  FullPool() : tp(1) {
    tp.Schedule([this]() {
      started = true;
      spin_wait([this] { return release.load(); });
    });
    VERIFY(spin_wait([&] { return started.load(); }));
    for (int i = 0; i < kFillers; ++i) tp.Schedule([]() {});
  }
  ~FullPool() { release = true; }

  std::atomic<bool> started{false}, release{false};
  ThreadPool tp;
};

// Runs `body` on a thread of its own, so that a hang fails the test instead of blocking it.
template <typename Body>
static void run_with_watchdog(Body body) {
  std::atomic<bool> finished(false);
  std::thread th([&]() {
    body();
    finished = true;
  });
  const bool ok = spin_wait([&] { return finished.load(); }, 30);
  if (!ok) {
    // The body is stuck and holds references to this frame: abandoning it would be a use after free.
    std::cerr << "watchdog: a nested wait never finished\n";
    std::abort();
  }
  th.join();
}

// A task that waits for a child it scheduled must finish, however deep in place it runs below the limit.
static void test_wait_for_child_at_depth(int depth) {
  FullPool pool;
  std::atomic<bool> child_done(false), waited(false);
  std::function<void(int)> level = [&](int n) {
    if (n > 0) {
      pool.tp.Schedule([&, n]() { level(n - 1); });
    } else {
      pool.tp.Schedule([&]() { child_done = true; });
      waited = spin_wait([&] { return child_done.load(); }, 10);
    }
  };
  run_with_watchdog([&]() { level(depth); });
  VERIFY(waited.load());
}

// Waits for `done` while running what MaybeGetTask() hands out, as ForkJoin does.
static void help_until(ThreadPool* tp, const std::atomic<bool>& done) {
  ThreadPool::Task task;
  while (!done.load(std::memory_order_acquire)) {
    tp->MaybeGetTask(&task);
    if (task.f) task.f();
  }
}

// Fork-join recursion: each level schedules the rest of the recursion, which runs in place on a full queue, and
// waits for it by helping. Beyond the nesting limit the scheduled task is parked, and the waiter must get it from
// MaybeGetTask().
static void fork_join_recursion(ThreadPool* spawn, ThreadPool* help, int n, std::atomic<int>* leaves) {
  if (n == 0) {
    ++*leaves;
    return;
  }
  std::atomic<bool> right_done(false);
  spawn->Schedule([=, &right_done]() {
    fork_join_recursion(help, spawn, n - 1, leaves);
    right_done.store(true, std::memory_order_release);
  });
  help_until(help, right_done);
}

static void test_fork_join_recursion_beyond_inline_limit() {
  for (int n : {kInlineLimit - 1, kInlineLimit, kInlineLimit + 1, 3 * kInlineLimit}) {
    FullPool pool;
    std::atomic<int> leaves(0);
    run_with_watchdog([&]() { fork_join_recursion(&pool.tp, &pool.tp, n, &leaves); });
    VERIFY_IS_EQUAL(leaves.load(), 1);
  }
}

#ifdef EIGEN_THREAD_LOCAL
// The nesting of in-place runs is a property of the thread, so it is shared by the pools of one environment type.
// Each pool parks its tasks in a frame of its own, and a waiter gets a parked task from MaybeGetTask() of either pool.
static void test_fork_join_recursion_across_pools() {
  FullPool a, b;
  std::atomic<int> leaves(0);
  run_with_watchdog([&]() { fork_join_recursion(&a.tp, &b.tp, 3 * kInlineLimit, &leaves); });
  VERIFY_IS_EQUAL(leaves.load(), 1);
}

// A pool has run every task it accepted by the time it is destroyed, also the tasks it parked on a thread that is
// nested beyond the limit in the in-place runs of another pool. The first task runs in place, as the inner pool's
// outermost in-place run on the thread, and the second is parked for that run.
static void test_parked_tasks_do_not_outlive_their_pool() {
  FullPool outer;
  std::atomic<int> ran(0), ran_late(0);
  std::atomic<bool> alive(false);
  int ran_at_return = -1;
  std::function<void(int)> deep = [&](int levels) {
    if (levels > 0) {
      outer.tp.Schedule([&, levels]() { deep(levels - 1); });
      return;
    }
    {
      FullPool inner;
      alive = true;
      ThreadPool* tp = &inner.tp;
      // A task that runs late must not touch the pool, which is gone by then.
      tp->Schedule([&, tp]() {
        if (!alive.load()) {
          ++ran_late;
          return;
        }
        ++ran;
        tp->Schedule([&]() { ++(alive.load() ? ran : ran_late); });
      });
      ran_at_return = ran.load();
      alive = false;
    }
  };
  run_with_watchdog([&]() { deep(kInlineLimit); });
  VERIFY_IS_EQUAL(ran_at_return, 2);
  VERIFY_IS_EQUAL(ran.load(), 2);
  VERIFY_IS_EQUAL(ran_late.load(), 0);
}
#endif

// ParallelFor over a large range, from a thread outside the pool, nests the right halves 20 deep in place.
static void test_parallel_for_on_full_queue() {
  FullPool pool;
  const Index n = Index(1) << 20;
  std::atomic<Index> sum(0);
  run_with_watchdog([&]() {
    ForkJoinScheduler::ParallelFor(
        0, n, 1, [&](Index start, Index end) { sum += end - start; }, &pool.tp);
  });
  VERIFY_IS_EQUAL(sum.load(), n);
}

// ParallelFor started `nesting` in-place runs deep. From one level below the nesting limit on, the right half of every
// fork is parked. A waiter must get back the task that it parked: when it gets an older one, a larger part of the
// range, each wait stacks another part of the loop on top of it and the stack grows with the number of iterations
// instead of their logarithm. At a multiple of the limit the root of the loop is parked too, and ParallelFor must run
// it before it blocks.
static void test_parallel_for_at_inline_limit(int nesting) {
  FullPool pool;
  const Index n = 1024;
  std::atomic<Index> sum(0);
  std::atomic<std::uintptr_t> lowest(std::numeric_limits<std::uintptr_t>::max()), highest(0);
  std::function<void(int)> deep = [&](int levels) {
    if (levels > 0) {
      pool.tp.Schedule([&, levels]() { deep(levels - 1); });
      return;
    }
    ForkJoinScheduler::ParallelFor(
        0, n, 1,
        [&](Index start, Index end) {
          const std::uintptr_t here = reinterpret_cast<std::uintptr_t>(&start);
          lowest = numext::mini(lowest.load(), here);
          highest = numext::maxi(highest.load(), here);
          sum += end - start;
        },
        &pool.tp);
  };
  run_with_watchdog([&]() { deep(nesting); });
  VERIFY_IS_EQUAL(sum.load(), n);
  // Depth first, the frames of the loop take a few KiB; oldest first they took about 200 bytes per iteration.
  // AddressSanitizer's stack-use-after-return detection moves `start` to a fake stack, off the call stack.
#if !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
  VERIFY_LE(highest.load() - lowest.load(), std::uintptr_t(64) << 10);
#endif
}

#ifdef EIGEN_THREAD_LOCAL
// ParallelFor takes back only its own root. An older task that the calling thread has parked stays parked while the
// loop runs on a worker, and runs when the nesting unwinds.
static void test_parallel_for_leaves_older_parked_task() {
  const Index n = 1024;
  std::atomic<bool> release_one(false), release_all(false), claimed(false);
  std::atomic<int> started(0), fillers(0), parked_runs(0), parked_runs_after_loop(-1);
  std::atomic<Index> sum(0);
  ThreadPool tp(2);
  for (int i = 0; i < 2; ++i) {
    tp.Schedule([&]() {
      ++started;
      spin_wait([&] { return release_one.load(); });
      if (claimed.exchange(true)) spin_wait([&] { return release_all.load(); });
    });
  }
  VERIFY(spin_wait([&] { return started.load() == 2; }));
  for (int queue = 0; queue < 2; ++queue) {
    for (int i = 0; i < kFillers; ++i) tp.ScheduleWithHint([&]() { ++fillers; }, queue, queue + 1);
  }
  std::function<void(int)> deep = [&](int levels) {
    if (levels > 0) {
      tp.Schedule([&, levels]() { deep(levels - 1); });
      return;
    }
    tp.Schedule([&]() { ++parked_runs; });  // Nested at the limit with both queues full: parked.
    // One worker goes on to empty both queues, so the root of the loop finds room in one.
    release_one = true;
    spin_wait([&] { return fillers.load() == 2 * kFillers; });
    ForkJoinScheduler::ParallelFor(
        0, n, 1, [&](Index start, Index end) { sum += end - start; }, &tp);
    parked_runs_after_loop = parked_runs.load();
  };
  run_with_watchdog([&]() { deep(kInlineLimit); });
  release_all = true;
  VERIFY_IS_EQUAL(fillers.load(), 2 * kFillers);
  VERIFY_IS_EQUAL(sum.load(), n);
  VERIFY_IS_EQUAL(parked_runs_after_loop.load(), 0);
  VERIFY_IS_EQUAL(parked_runs.load(), 1);
}

// A closure that signals from its destructor signals as soon as it has run, not when the chain that it started ends.
// The parked task waits for that signal. libc++ keeps a closure of up to two words inside the std::function and moves
// it by copying, so every moved-from std::function and task on the way to the outermost run holds a copy;
// `in_place_closure` selects such a closure, otherwise a larger one that libc++ allocates.
static void test_closure_destroyed_before_parked_tasks_run(bool in_place_closure) {
  FullPool pool;
  std::atomic<bool> destroyed(false), ran(false), signaled(false);
  std::function<void(int)> deep = [&](int n) {
    if (n > 0) {
      pool.tp.Schedule([&, n]() { deep(n - 1); });
    } else {
      // Nested beyond the limit on a full queue: parked, and run after the outermost task.
      pool.tp.Schedule([&]() {
        signaled = spin_wait([&] { return destroyed.load(); }, 10);
        ran = true;
      });
    }
  };
  struct Signal {
    Signal(std::function<void(int)>* d, std::atomic<bool>* f) : deep(d), flag(f) {}
    ~Signal() { *flag = true; }
    std::function<void(int)>* deep;
    std::atomic<bool>* flag;
  };
  auto guard = std::make_shared<Signal>(&deep, &destroyed);
  run_with_watchdog([&]() {
    if (in_place_closure) {
      pool.tp.Schedule([guard = std::move(guard)]() { (*guard->deep)(kInlineLimit + 2); });
    } else {
      pool.tp.Schedule([guard = std::move(guard), padding = std::array<void*, 2>{}]() {
        (void)padding;
        (*guard->deep)(kInlineLimit + 2);
      });
    }
  });
  VERIFY(ran.load());
  VERIFY(signaled.load());
}

// A thread that is not a worker gets its parked tasks from MaybeGetTask(), then nothing: a waiter that reuses its task
// variable, as ForkJoin's does, must not run the last parked task again.
static void test_maybe_get_task_empty_after_parked_tasks() {
  FullPool pool;
  std::atomic<int> runs(0);
  bool emptied = false;
  std::function<void(int)> deep = [&](int n) {
    if (n > 0) {
      pool.tp.Schedule([&, n]() { deep(n - 1); });
      return;
    }
    pool.tp.Schedule([&]() { ++runs; });  // Nested at the limit on a full queue: parked.
    ThreadPool::Task task;
    pool.tp.MaybeGetTask(&task);
    if (task.f) task.f();
    pool.tp.MaybeGetTask(&task);
    emptied = !task.f;
  };
  run_with_watchdog([&]() { deep(kInlineLimit); });
  VERIFY_IS_EQUAL(runs.load(), 1);
  VERIFY(emptied);
}
#endif

EIGEN_DECLARE_TEST(threads_non_blocking_thread_pool) {
  CALL_SUBTEST(test_parallelism<DelayingThreadEnvironment>(true, 4));
  CALL_SUBTEST(test_create_destroy_empty_pool());
  CALL_SUBTEST(test_parallelism(true));
  CALL_SUBTEST(test_parallelism(false));
  CALL_SUBTEST(test_destroy_with_nested_work(true));
  CALL_SUBTEST(test_destroy_with_nested_work(false));
  CALL_SUBTEST(test_cancel());
  CALL_SUBTEST(test_cancel_while_task_schedules());
  CALL_SUBTEST(test_cancel_destroys_queued_closures_before_join());
  CALL_SUBTEST(test_cancel_races_with_idle_workers());
  CALL_SUBTEST(test_pool_partitions());
  CALL_SUBTEST(test_maybe_get_task_from_other_pool());
  CALL_SUBTEST(test_schedule_goes_through_schedule_with_hint());
  CALL_SUBTEST(test_thread_count_limit());
  CALL_SUBTEST(test_inline_chain_from_worker());
  CALL_SUBTEST(test_inline_chain_overflows_to_other_queue());
#ifdef EIGEN_THREAD_LOCAL
  CALL_SUBTEST(test_inline_chain_from_external_thread());
#endif
  CALL_SUBTEST(test_wait_for_child_at_depth(4));
  CALL_SUBTEST(test_wait_for_child_at_depth(16));
  CALL_SUBTEST(test_wait_for_child_at_depth(kInlineLimit - 1));
  CALL_SUBTEST(test_fork_join_recursion_beyond_inline_limit());
  CALL_SUBTEST(test_parallel_for_on_full_queue());
  for (int nesting : {kInlineLimit - 1, kInlineLimit, kInlineLimit + 1, 2 * kInlineLimit}) {
    CALL_SUBTEST(test_parallel_for_at_inline_limit(nesting));
  }
#ifdef EIGEN_THREAD_LOCAL
  CALL_SUBTEST(test_parallel_for_leaves_older_parked_task());
  CALL_SUBTEST(test_fork_join_recursion_across_pools());
  CALL_SUBTEST(test_parked_tasks_do_not_outlive_their_pool());
  CALL_SUBTEST(test_closure_destroyed_before_parked_tasks_run(true));
  CALL_SUBTEST(test_closure_destroyed_before_parked_tasks_run(false));
  CALL_SUBTEST(test_maybe_get_task_empty_after_parked_tasks());
#endif
}
