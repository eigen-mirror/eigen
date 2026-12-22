// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2016 Dmitry Vyukov <dvyukov@google.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_THREADPOOL_NONBLOCKING_THREAD_POOL_H
#define EIGEN_THREADPOOL_NONBLOCKING_THREAD_POOL_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

class ForkJoinScheduler;

template <typename Environment>
class ThreadPoolTempl : public Eigen::ThreadPoolInterface {
 public:
  using Thread = typename Environment::EnvThread;
  using Task = typename Environment::Task;
  using Queue = RunQueue<Task, 1024>;

  // The tasks that one pool has parked on a thread's stack, most recent first. A frame belongs to the pool's outermost
  // in-place run on that thread, which runs what is left when its own task returns, so a pool has no parked task on a
  // thread that is not inside one of its Schedule() calls. Frames of different pools nest; `prev` is the one below.
  // Most recent first keeps a recursion that waits by helping depth-first: the task that a waiter gets back is the
  // one it parked. Used by one thread only.
  struct DeferredTasks {
    DeferredTasks(const ThreadPoolTempl* owner, DeferredTasks* below) : pool(owner), prev(below) {}
    bool Empty() const { return tasks_.empty(); }
    std::size_t Size() const { return tasks_.size(); }
    void Push(Task&& t) { tasks_.push_back(std::move(t)); }
    Task Pop() {
      Task t = std::move(tasks_.back());
      tasks_.pop_back();  // A moved-from Task can still own its closure; see RunQueue::PopFront().
      return t;
    }

    const ThreadPoolTempl* const pool;
    DeferredTasks* const prev;

   private:
    std::vector<Task> tasks_;
  };

  // Shared by every pool of this environment type: a thread's nesting is a property of its stack, not of one pool.
  struct PerThread {
    ThreadPoolTempl* pool = nullptr;  // Parent pool, or null for normal threads.
    uint64_t rand = 0;                // Random generator state.
    int thread_id = -1;               // Worker thread index in pool.
    // Tasks that ScheduleWithHint() runs in place because a queue was full, nested on this thread's stack.
    int inline_depth = 0;
    // The innermost of the frames where pools park tasks beyond kMaxInlineDepth, or null when inline_depth == 0.
    DeferredTasks* deferred = nullptr;
  };

  struct ThreadData {
    constexpr ThreadData() = default;
    std::unique_ptr<Thread> thread;
    std::atomic<unsigned> steal_partition{0};
    Queue queue;
  };

  ThreadPoolTempl(int num_threads, Environment env = Environment()) : ThreadPoolTempl(num_threads, true, env) {}

  ThreadPoolTempl(int num_threads, bool allow_spinning, Environment env = Environment())
      : env_(env),
        num_threads_(CheckedNumThreads(num_threads)),
        allow_spinning_(allow_spinning),
        spin_count_(
            // TODO(dvyukov,rmlarsen): The time spent in NonEmptyQueueIndex() is proportional to num_threads_ and
            // we assume that new work is scheduled at a constant rate, so we divide `kSpinCount` by number of
            // threads and number of spinning threads. The constant was picked based on a fair dice roll, tune it.
            allow_spinning && num_threads_ > 0 ? kSpinCount / kMaxSpinningThreads / num_threads_ : 0),
        thread_data_(static_cast<std::size_t>(num_threads_)),
        fork_stacks_(static_cast<std::size_t>(num_threads_)),
        all_coprimes_(static_cast<std::size_t>(num_threads_)),
        waiters_(static_cast<std::size_t>(num_threads_)),
        global_steal_partition_(EncodePartition(0, static_cast<unsigned>(num_threads_))),
        spinning_state_(0),
        blocked_(0),
        done_(false),
        cancelled_(false),
        ec_(waiters_) {
    waiters_.resize(static_cast<std::size_t>(num_threads_));
    fork_stacks_.resize(static_cast<std::size_t>(num_threads_));
    for (int i = 0; i < num_threads_; ++i) fork_stacks_[static_cast<std::size_t>(i)].pool = this;
    // Calculate coprimes of all numbers [1, num_threads].
    // Coprimes are used for random walks over all threads in Steal
    // and NonEmptyQueueIndex. Iteration is based on the fact that if we take
    // a random starting thread index t and calculate num_threads - 1 subsequent
    // indices as (t + coprime) % num_threads, we will cover all threads without
    // repetitions (effectively getting a pseudo-random permutation of thread
    // indices).
    eigen_plain_assert(num_threads_ < kMaxThreads);
    for (unsigned i = 1; i <= static_cast<unsigned>(num_threads_); ++i) {
      all_coprimes_.emplace_back(i);
      ComputeCoprimes(i, &all_coprimes_.back());
    }
#ifndef EIGEN_THREAD_LOCAL
    init_barrier_ = std::make_unique<Barrier>(static_cast<unsigned>(num_threads_));
#endif
    thread_data_.resize(static_cast<std::size_t>(num_threads_));
    for (int i = 0; i < num_threads_; i++) {
      SetStealPartition(static_cast<std::size_t>(i), global_steal_partition_);
      thread_data_[static_cast<std::size_t>(i)].thread.reset(env_.CreateThread([this, i]() { WorkerLoop(i); }));
    }
#ifndef EIGEN_THREAD_LOCAL
    // Wait for workers to initialize per_thread_map_. Otherwise we might race
    // with them in Schedule or CurrentThreadId.
    init_barrier_->Wait();
#endif
  }

  ~ThreadPoolTempl() {
    done_ = true;

    // Now if all threads block without work, they will start exiting.
    // But note that threads can continue to work arbitrary long,
    // block, submit new work, unblock and otherwise live full life.
    if (!cancelled_) {
      ec_.Notify(true);
    } else {
      // Queued closures will never run. Destroy them before joining: a running closure may wait on something one of
      // them owns (a promise, say). PopBack() locks and pops the end that is not the owner's, so it is safe beside a
      // running worker; Flush() is not.
      for (size_t i = 0; i < thread_data_.size(); i++) {
        while (!thread_data_[i].queue.Empty()) thread_data_[i].queue.PopBack();
      }
    }
    // Join threads explicitly (by destroying) to avoid destruction order within
    // this class.
    for (size_t i = 0; i < thread_data_.size(); ++i) thread_data_[i].thread.reset();
    if (cancelled_) {
      // Closures that were still running at Cancel() may have scheduled more after the drain above. Empty the queues
      // to prevent their destructor from asserting. This must wait until the workers have exited: Flush() pops from
      // the owner's end of the queues, and a running worker may push to it.
      for (size_t i = 0; i < thread_data_.size(); i++) {
        thread_data_[i].queue.Flush();
      }
    }
  }

  void SetStealPartitions(const std::vector<std::pair<unsigned, unsigned>>& partitions) {
    eigen_plain_assert(partitions.size() == thread_data_.size());

    // Pass this information to each thread queue.
    for (std::size_t i = 0; i < thread_data_.size(); ++i) {
      const auto& pair = partitions[i];
      unsigned start = pair.first, end = pair.second;
      AssertBounds(start, end);
      unsigned val = EncodePartition(start, end);
      SetStealPartition(i, val);
    }
  }

  // Goes through the virtual ScheduleWithHint(), so that a derived pool that overrides only that function sees every
  // task. std::exchange() empties `fn`, which a move alone might not; see ScheduleImpl().
  void Schedule(std::function<void()> fn) EIGEN_OVERRIDE {
    ScheduleWithHint(std::exchange(fn, nullptr), 0, num_threads_);
  }

  void ScheduleWithHint(std::function<void()> fn, int start, int limit) override { ScheduleImpl(fn, start, limit); }

 private:
  // Takes `fn` by reference to empty it. A moved-from std::function can keep a copy of its closure (libc++ moves a
  // small one by copying), and an outermost in-place run must have destroyed its closure before it runs the parked
  // tasks.
  void ScheduleImpl(std::function<void()>& fn, int start, int limit) {
    Task t = env_.CreateTask(std::move(fn));
    fn = nullptr;
    PerThread* pt = GetPerThread();
    if (pt->pool == this) {
      // Worker thread of this pool, push onto the thread's queue.
      Queue& q = thread_data_[static_cast<std::size_t>(pt->thread_id)].queue;
      t = q.PushFront(std::move(t));
    } else {
      // A free-standing thread (or worker of another pool), push onto a random
      // queue.
      eigen_plain_assert(start < limit);
      eigen_plain_assert(limit <= num_threads_);
      const unsigned num_queues = static_cast<unsigned>(limit - start);
#ifdef EIGEN_THREAD_LOCAL
      const unsigned rnd = Rand(&pt->rand) % num_queues;
#else
      // Without thread-local storage all non-workers share one PerThread, so draw from a shared atomic state.
      const unsigned rnd = SharedRand() % num_queues;
#endif
      const unsigned queue = static_cast<unsigned>(start) + rnd;
      eigen_plain_assert(queue < static_cast<unsigned>(limit));
      Queue& q = thread_data_[queue].queue;
      t = q.PushBack(std::move(t));
    }
    // Note: below we touch this after making t available to worker threads.
    // Strictly speaking, this can lead to a racy-use-after-free. Consider that
    // Schedule is called from a thread that is neither main thread nor a worker
    // thread of this pool. Then, execution of t directly or indirectly
    // completes overall computations, which in turn leads to destruction of
    // this. We expect that such scenario is prevented by program, that is,
    // this is kept alive while any threads can potentially be in Schedule.
    if (!t.f) {
      if (IsNotifyParkedThreadRequired()) {
        ec_.Notify(false);
      }
    } else {
      ExecuteWhenQueueFull(pt, t);
    }
  }

 public:
  // Tries to assign work to the current task. A task parked on this thread's stack comes first: only this thread can
  // run it, and a caller that helps while it waits may be waiting for it. This pool's parked tasks come before those
  // of the other pools.
  void MaybeGetTask(Task* t) {
    PerThread* pt = GetPerThread();
    if (EIGEN_PREDICT_FALSE(pt->deferred != nullptr)) {
      DeferredTasks* frame = FindDeferred(pt);
      if (frame == nullptr || frame->Empty()) {
        frame = pt->deferred;
        while (frame != nullptr && frame->Empty()) frame = frame->prev;
      }
      if (frame != nullptr) {
        *t = frame->Pop();
        return;
      }
    }
    const int thread_id = pt->thread_id;
    // If we are not a worker thread of this pool, we can't get any work. Clear `*t`, which may still hold a parked task
    // from the previous call.
    if (pt->pool != this) {
      *t = Task();
      return;
    }
    Queue& q = thread_data_[static_cast<std::size_t>(thread_id)].queue;
    *t = q.PopFront();
    if (t->f) return;
    if (num_threads_ == 1) {
      // For num_threads_ == 1 there is no point in going through the expensive
      // steal loop. Moreover, since NonEmptyQueueIndex() calls PopBack() on the
      // victim queues it might reverse the order in which ops are executed
      // compared to the order in which they are scheduled, which tends to be
      // counter-productive for the types of I/O workloads single thread pools
      // tend to be used for.
      for (int i = 0; i < spin_count_ && !t->f; ++i) *t = q.PopFront();
    } else {
      if (EIGEN_PREDICT_FALSE(!t->f)) *t = LocalSteal();
      if (EIGEN_PREDICT_FALSE(!t->f)) *t = GlobalSteal();
      if (EIGEN_PREDICT_FALSE(!t->f)) {
        if (allow_spinning_ && StartSpinning()) {
          for (int i = 0; i < spin_count_ && !t->f; ++i) *t = GlobalSteal();
          // Notify `spinning_state_` that we are no longer spinning.
          bool has_no_notify_task = StopSpinning();
          // A suppressed notification can belong to a different task than the
          // one we just stole. Pass it on before executing a potentially blocking task.
          if (has_no_notify_task) {
            if (t->f) {
              if (NonEmptyQueueIndex() != thread_data_.size()) ec_.Notify(false);
            } else {
              *t = GlobalSteal();
            }
          }
        }
      }
    }
  }

  void Cancel() EIGEN_OVERRIDE {
    cancelled_ = true;
    done_ = true;

    // Let each thread know it's been cancelled.
#ifdef EIGEN_THREAD_ENV_SUPPORTS_CANCELLATION
    for (size_t i = 0; i < thread_data_.size(); i++) {
      thread_data_[i].thread->OnCancel();
    }
#endif

    // Wake up the threads without work to let them exit on their own.
    ec_.Notify(true);
  }

  int NumThreads() const EIGEN_FINAL { return num_threads_; }

  int CurrentThreadId() const EIGEN_FINAL {
    const PerThread* pt = const_cast<ThreadPoolTempl*>(this)->GetPerThread();
    if (pt->pool == this) {
      return pt->thread_id;
    } else {
      return -1;
    }
  }

 private:
  // Create a single atomic<int> that encodes start and limit information for
  // each thread.
  // We expect num_threads_ < 65536, so we can store them in a single
  // std::atomic<unsigned>.
  // Exposed publicly as static functions so that external callers can reuse
  // this encode/decode logic for maintaining their own thread-safe copies of
  // scheduling and steal domain(s).
  static constexpr int kMaxPartitionBits = 16;
  static constexpr int kMaxThreads = 1 << kMaxPartitionBits;

  inline unsigned EncodePartition(unsigned start, unsigned limit) { return (start << kMaxPartitionBits) | limit; }

  inline void DecodePartition(unsigned val, unsigned* start, unsigned* limit) {
    *limit = val & (kMaxThreads - 1);
    val >>= kMaxPartitionBits;
    *start = val;
  }

  void AssertBounds(unsigned start, unsigned end) {
    eigen_plain_assert(start < end);  // non-zero sized partition
    eigen_plain_assert(end <= static_cast<unsigned>(num_threads_));
    (void)start;
    (void)end;
  }

  inline void SetStealPartition(size_t i, unsigned val) {
    thread_data_[i].steal_partition.store(val, std::memory_order_relaxed);
  }

  inline unsigned GetStealPartition(int i) {
    return thread_data_[static_cast<std::size_t>(i)].steal_partition.load(std::memory_order_relaxed);
  }

  void ComputeCoprimes(unsigned N, MaxSizeVector<unsigned>* coprimes) {
    for (unsigned i = 1; i <= N; i++) {
      unsigned a = i;
      unsigned b = N;
      // If GCD(a, b) == 1, then a and b are coprimes.
      while (b != 0) {
        unsigned tmp = a;
        a = b;
        b = tmp % b;
      }
      if (a == 1) {
        coprimes->push_back(i);
      }
    }
  }

  // Maximum number of threads that can spin in steal loop.
  static constexpr int kMaxSpinningThreads = 1;

  // The number of steal loop spin iterations before parking (this number is
  // divided by the number of threads, to get spin count for each thread).
  static constexpr int kSpinCount = 5000;

  // If there are enough active threads with empty pending-task queues, a thread
  // that runs out of work can just be parked without spinning, because these
  // active threads will go into a steal loop after finishing their current
  // tasks.
  //
  // In the worst case when all active threads are executing long/expensive
  // tasks, the next Schedule() will have to wait until one of the parked
  // threads will be unparked, however this should be very rare in practice.
  static constexpr int kMinActiveThreadsToStartSpinning = 4;

  struct SpinningState {
    // Spinning state layout:
    //
    // - Low 32 bits encode the number of threads that are spinning in steal
    //   loop.
    //
    // - High 32 bits encode the number of tasks that were submitted to the pool
    //   without a call to `ec_.Notify()`. This number can't be larger than
    //   the number of spinning threads. Each spinning thread, when it exits the
    //   spin loop must check if this number is greater than zero, and maybe
    //   make another attempt to steal a task and decrement it by one.
    static constexpr uint64_t kNumSpinningMask = 0x00000000FFFFFFFF;
    static constexpr uint64_t kNumNoNotifyMask = 0xFFFFFFFF00000000;
    static constexpr uint64_t kNumNoNotifyShift = 32;

    uint64_t num_spinning;         // number of spinning threads
    uint64_t num_no_notification;  // number of tasks submitted without
                                   // notifying waiting threads

    // Decodes `spinning_state_` value.
    static SpinningState Decode(uint64_t state) {
      uint64_t num_spinning = (state & kNumSpinningMask);
      uint64_t num_no_notification = (state & kNumNoNotifyMask) >> kNumNoNotifyShift;

      eigen_plain_assert(num_no_notification <= num_spinning);
      return {num_spinning, num_no_notification};
    }

    // Encodes as `spinning_state_` value.
    uint64_t Encode() const {
      eigen_plain_assert(num_no_notification <= num_spinning);
      return (num_no_notification << kNumNoNotifyShift) | num_spinning;
    }
  };

  // ec_ cannot check this itself, because waiters_ was still empty when ec_ was constructed. Beyond kMaxWaiters, ec_
  // loses the wakeups of parked workers. This runs while num_threads_ is initialized, so that the assertion precedes
  // the allocation of the per-worker queues.
  static int CheckedNumThreads(int num_threads) {
    eigen_assert(num_threads >= 0 && num_threads <= EventCount::kMaxWaiters);
    return num_threads;
  }

  // A task whose push found the queue full runs in place, since a worker cannot wait for its own queue. Chained tasks
  // would recurse once per link, so nesting is limited per thread: a deeper task goes to another queue of the pool, or
  // is parked for the pool's outermost in-place run if every queue is full. MaybeGetTask() hands a thread its parked
  // tasks, so a waiter that helps runs them; one that blocks can wait forever. A level takes 0.7 to 1.1 KiB of stack
  // for a trivial task, which keeps the limit well inside the 512 KiB of the smallest default thread stacks.
  static constexpr int kMaxInlineDepth = 128;

  struct InlineDepthGuard {
    explicit InlineDepthGuard(PerThread* pt) : pt_(pt) { ++pt_->inline_depth; }
    ~InlineDepthGuard() { --pt_->inline_depth; }
    PerThread* pt_;
  };

  // Pushes `*t` to the back of some queue, starting at a random one as an external Schedule does. Returns false, with
  // `*t` intact, if every queue is full.
  bool TryPushToAnyQueue(PerThread* pt, Task* t) {
    unsigned victim = Rand(&pt->rand) % static_cast<unsigned>(num_threads_);
    for (int i = 0; i < num_threads_; ++i) {
      *t = thread_data_[victim].queue.PushBack(std::move(*t));
      if (!t->f) {
        if (IsNotifyParkedThreadRequired()) ec_.Notify(false);
        return true;
      }
      if (++victim == static_cast<unsigned>(num_threads_)) victim = 0;
    }
    return false;
  }

  // Out of line: inlined, this cold path enlarges ScheduleImpl()'s frame and slows every successful push. Takes the
  // caller's `t` by reference, so that resetting it destroys the closure, as moving from it might not.
  EIGEN_DONT_INLINE void ExecuteWhenQueueFull(PerThread* pt, Task& t) {
#ifndef EIGEN_THREAD_LOCAL
    // Threads that are not workers of a pool share one PerThread, which cannot hold per-thread state.
    if (pt->pool != this) {
      env_.ExecuteTask(t);
      return;
    }
#endif
    DeferredTasks* own = FindDeferred(pt);
    if (pt->inline_depth >= kMaxInlineDepth) {
      if (TryPushToAnyQueue(pt, &t)) return;
      if (own != nullptr) {
        own->Push(std::move(t));
        return;
      }
    }
    if (own != nullptr) {
      InlineDepthGuard guard(pt);
      env_.ExecuteTask(t);
      return;
    }
    // This pool's outermost in-place run on the thread: also runs the tasks that the pool parks beyond the depth
    // limit, before Schedule() returns, so none of them outlives the pool or runs under another pool's environment.
    // They run one at a time on this frame, so the stack does not grow with the length of a chain. It runs in place
    // even beyond the limit, which the nesting therefore exceeds by at most one level per pool with a full queue.
    DeferredTasks deferred(this, pt->deferred);
    pt->deferred = &deferred;
    struct Reset {
      PerThread* pt;
      ~Reset() { pt->deferred = pt->deferred->prev; }
    } reset{pt};
    InlineDepthGuard guard(pt);
    env_.ExecuteTask(t);
    // Destroy each closure as soon as it has run: its destructor may signal a task that runs later.
    t = Task();
    while (!deferred.Empty()) {
      Task next = deferred.Pop();
      env_.ExecuteTask(next);
    }
  }

  // The frame of this pool's parked tasks on the calling thread, or null.
  DeferredTasks* FindDeferred(PerThread* pt) const {
    DeferredTasks* frame = pt->deferred;
    while (frame != nullptr && frame->pool != this) frame = frame->prev;
    return frame;
  }

  // For ForkJoinScheduler::ParallelFor(), which, called from outside the pool, schedules a task and then blocks until
  // it has run. If Schedule() parked the task, no other thread can run it; this pool then has one more task parked on
  // the calling thread's stack, and PopParkedTask() returns that task.
  std::size_t NumParkedTasks() {
    const DeferredTasks* frame = FindDeferred(GetPerThread());
    return frame != nullptr ? frame->Size() : 0;
  }
  // Requires NumParkedTasks() > 0.
  Task PopParkedTask() { return FindDeferred(GetPerThread())->Pop(); }

  // Hooks for ForkJoinScheduler. A fork offers its right half to the pool through a task that names a ForkRecord and a
  // generation. The record belongs to the pool and outlives the task: if the forking thread runs the half itself,
  // and returns, the task still sitting in a queue finds a newer generation and does nothing. Each worker keeps a
  // stack of records, one per fork that is active on its thread.
  friend class ForkJoinScheduler;

  struct ForkStack;

  struct ForkRecord {
    // (generation << 1) | claimed. The generation grows by one with each fork that uses the record. A record that no
    // fork uses is claimed.
    std::atomic<uint64_t> state{1};
    ForkStack* stack = nullptr;  // The stack that owns this record.
    // The stack of the worker running the claimed right half, and that stack's depth when it claimed it: the offers it
    // made since lie inside the half. Null until the claimer has published it, and for a claimer that is not a worker.
    std::atomic<ForkStack*> claimer{nullptr};
    std::atomic<size_t> claimer_depth{0};
    // Identifies the loop that made the offer. Written before `state` is published, but read before the claim.
    std::atomic<const void*> loop{nullptr};
    // Written before `state` is published, read only after winning the claim.
    void* ctx = nullptr;
    void (*run)(void*) = nullptr;
  };

  struct ForkStack {
    // Fixed, so that other threads can scan the records while the owner forks. A deeper fork runs both halves itself.
    static constexpr size_t kMaxDepth = 128;
    ForkStack() {
      for (ForkRecord& r : records) r.stack = this;
    }
    ThreadPoolTempl* pool = nullptr;
    ForkRecord records[kMaxDepth];
    // Records in use. Written only by the owner, which also writes `outstanding` at every fork. The alignment puts
    // both, and `watchers`, on a cache line apart from `pool` and the records, which other threads read, and from the
    // next worker's stack.
    EIGEN_ALIGN_TO_AVOID_FALSE_SHARING std::atomic<size_t> depth{0};
    // Offers scheduled from this worker whose task has not started yet, claimed or not. A worker that forks faster
    // than it pops leaves claimed offers in its own queue as no-ops. Unbounded, they fill the queue, and every later
    // Schedule() from the worker, a user's included, then runs its task in place.
    std::atomic<int> outstanding{0};
    // Threads that wait for a right half this worker claimed, and scan this stack for offers meanwhile.
    std::atomic<int> watchers{0};
  };

  // Bound on ForkStack::outstanding, well below the queue capacity. See EnterFork() for a fork past it.
  static constexpr int kMaxOutstandingForks = 64;

  // Returns the next free record of the calling worker's stack, or null if the caller should not offer the right half
  // of a fork: it is not a worker of this pool, its stack is full, or it already has kMaxOutstandingForks offers that
  // have not started and no thread is scanning its stack. Each non-null result must be paired with ExitFork() on the
  // same thread. If `*schedule` is true, it must also be paired with one task that calls StartForkTask() when it
  // starts. Otherwise the offer stays on the stack, where only the threads scanning it find it.
  ForkRecord* EnterFork(ForkStack** stack, bool* schedule) {
    PerThread* pt = GetPerThread();
    if (pt->pool != this) return nullptr;
    ForkStack* st = &fork_stacks_[static_cast<std::size_t>(pt->thread_id)];
    const size_t depth = st->depth.load(std::memory_order_relaxed);
    if (depth == ForkStack::kMaxDepth) return nullptr;
    *schedule = st->outstanding.load(std::memory_order_relaxed) < kMaxOutstandingForks;
    if (*schedule) {
      st->outstanding.fetch_add(1, std::memory_order_relaxed);
    } else if (st->watchers.load(std::memory_order_relaxed) == 0) {
      return nullptr;
    }
    st->depth.store(depth + 1, std::memory_order_relaxed);
    *stack = st;
    return &st->records[depth];
  }

  static void StartForkTask(ForkRecord* record) { record->stack->outstanding.fetch_sub(1, std::memory_order_relaxed); }

  void ExitFork(ForkStack* stack) {
    stack->depth.store(stack->depth.load(std::memory_order_relaxed) - 1, std::memory_order_relaxed);
  }

  // Claims the right half that `record` offers in `generation` for a queued task or a waiting thread, and publishes the
  // claimer for the forker's wait. On success, the caller must run the half.
  static bool ClaimFork(ForkRecord* record, uint64_t generation) {
    uint64_t unclaimed = generation << 1;
    if (!record->state.compare_exchange_strong(unclaimed, unclaimed | 1, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
      return false;
    }
    ThreadPoolTempl* pool = record->stack->pool;
    PerThread* pt = pool->GetPerThread();
    if (pt->pool == pool) {
      ForkStack* st = &pool->fork_stacks_[static_cast<std::size_t>(pt->thread_id)];
      record->claimer_depth.store(st->depth.load(std::memory_order_relaxed), std::memory_order_relaxed);
      record->claimer.store(st, std::memory_order_release);
    }
    return true;
  }

  // For the forker of `record`, waiting for its claimed right half: returns the claimer's stack once the claimer has
  // published it, after registering the caller as a thread that scans it, and null before. The caller must pass a
  // non-null result to UnwatchClaimer() when it stops waiting.
  static ForkStack* WatchClaimer(ForkRecord* record) {
    ForkStack* st = record->claimer.load(std::memory_order_acquire);
    if (st != nullptr) st->watchers.fetch_add(1, std::memory_order_relaxed);
    return st;
  }

  static void UnwatchClaimer(ForkStack* stack) { stack->watchers.fetch_sub(1, std::memory_order_relaxed); }

  // For the forker of `record`, waiting for its claimed right half: claims an unclaimed offer on the claimer's stack
  // above the depth at which the claimer took the half, which the caller must run, or returns null. Until the half
  // sets `done`, those offers lie inside it. An offer runs only the right half of a loop, never another kind of task.
  static ForkRecord* ClaimOfferInside(ForkRecord* record, const std::atomic<bool>& done) {
    ForkStack* st = record->claimer.load(std::memory_order_acquire);
    if (st == nullptr) return nullptr;
    const size_t end = st->depth.load(std::memory_order_relaxed);
    for (size_t d = record->claimer_depth.load(std::memory_order_relaxed); d < end; ++d) {
      ForkRecord* offer = &st->records[d];
      const uint64_t state = offer->state.load(std::memory_order_acquire);
      if ((state & 1) != 0) continue;
      // An offer the claimer publishes after the half belongs to another loop. It stores `done` first, so the acquire
      // load of `state` that read such an offer makes this load return true.
      if (done.load(std::memory_order_acquire)) return nullptr;
      if (ClaimFork(offer, state >> 1)) return offer;
    }
    return nullptr;
  }

  // Claims the half that `offer` offers if it is unclaimed and belongs to the running loop `loop`.
  static bool ClaimIfOfLoop(ForkRecord* offer, const void* loop) {
    const uint64_t state = offer->state.load(std::memory_order_acquire);
    if ((state & 1) != 0 || offer->loop.load(std::memory_order_relaxed) != loop) return false;
    // The tag just read can be that of a later generation, but then this claim fails.
    return ClaimFork(offer, state >> 1);
  }

  // For a waiting worker, whose stack is `own`: claims an unclaimed offer of the running loop `loop` on any stack,
  // which the caller must run, or returns null. Like the queues, it takes the worker's own newest offer first, which
  // nests the least work on its stack, and another worker's oldest, which is the largest.
  ForkRecord* ClaimOfferOfLoop(ForkStack* own, const void* loop) {
    for (size_t d = own->depth.load(std::memory_order_relaxed); d > 0; --d) {
      ForkRecord* offer = &own->records[d - 1];
      if (ClaimIfOfLoop(offer, loop)) return offer;
    }
    const std::size_t size = fork_stacks_.size();
    std::size_t victim = static_cast<std::size_t>(own - fork_stacks_.data());
    for (std::size_t i = 1; i < size; ++i) {
      if (++victim == size) victim = 0;
      ForkStack* st = &fork_stacks_[victim];
      const size_t end = st->depth.load(std::memory_order_relaxed);
      for (size_t d = 0; d < end; ++d) {
        ForkRecord* offer = &st->records[d];
        if (ClaimIfOfLoop(offer, loop)) return offer;
      }
    }
    return nullptr;
  }

  Environment env_;
  const int num_threads_;
  const bool allow_spinning_;
  const int spin_count_;
  MaxSizeVector<ThreadData> thread_data_;
  MaxSizeVector<ForkStack> fork_stacks_;
  MaxSizeVector<MaxSizeVector<unsigned>> all_coprimes_;
  MaxSizeVector<EventCount::Waiter> waiters_;
  unsigned global_steal_partition_;
  std::atomic<uint64_t> spinning_state_;
  std::atomic<unsigned> blocked_;
  std::atomic<bool> done_;
  std::atomic<bool> cancelled_;
  EventCount ec_;
#ifndef EIGEN_THREAD_LOCAL
  std::unique_ptr<Barrier> init_barrier_;
  EIGEN_MUTEX per_thread_map_mutex_;  // Protects per_thread_map_.
  std::unordered_map<uint64_t, std::unique_ptr<PerThread>> per_thread_map_;
#endif

  unsigned NumActiveThreads() const { return static_cast<unsigned>(num_threads_) - blocked_.load(); }

  // Main worker thread loop.
  void WorkerLoop(int thread_id) {
#ifndef EIGEN_THREAD_LOCAL
    auto new_pt = std::make_unique<PerThread>();
    per_thread_map_mutex_.lock();
    bool insertOK = per_thread_map_.emplace(GlobalThreadIdHash(), std::move(new_pt)).second;
    eigen_plain_assert(insertOK);
    EIGEN_UNUSED_VARIABLE(insertOK);
    per_thread_map_mutex_.unlock();
    init_barrier_->Notify();
    init_barrier_->Wait();
#endif
    PerThread* pt = GetPerThread();
    pt->pool = this;
    pt->rand = GlobalThreadIdHash();
    pt->thread_id = thread_id;
    Task t;
    while (!cancelled_.load(std::memory_order_relaxed)) {
      MaybeGetTask(&t);
      // If we still don't have a task, wait for one. Return if thread pool is
      // in cancelled state.
      if (EIGEN_PREDICT_FALSE(!t.f)) {
        EventCount::Waiter* waiter = &waiters_[static_cast<std::size_t>(pt->thread_id)];
        if (!WaitForWork(waiter, &t)) return;
      }
      if (EIGEN_PREDICT_TRUE(t.f)) env_.ExecuteTask(t);
    }
  }

  // Steal tries to steal work from other worker threads in the range [start,
  // limit) in best-effort manner.
  Task Steal(unsigned start, unsigned limit) {
    PerThread* pt = GetPerThread();
    const unsigned size = limit - start;
    unsigned r = Rand(&pt->rand);
    // Reduce r into [0, size) range, this utilizes trick from
    // https://lemire.me/blog/2016/06/27/a-fast-alternative-to-the-modulo-reduction/
    eigen_plain_assert(all_coprimes_[size - 1].size() < (1 << 30));
    unsigned victim = ((uint64_t)r * (uint64_t)size) >> 32;
    unsigned index = ((uint64_t)all_coprimes_[size - 1].size() * (uint64_t)r) >> 32;
    unsigned inc = all_coprimes_[size - 1][index];

    for (unsigned i = 0; i < size; i++) {
      eigen_plain_assert(start + victim < limit);
      Task t = thread_data_[start + victim].queue.PopBack();
      if (t.f) {
        return t;
      }
      victim += inc;
      if (victim >= size) {
        victim -= size;
      }
    }
    return Task();
  }

  // Steals work within threads belonging to the partition.
  Task LocalSteal() {
    PerThread* pt = GetPerThread();
    unsigned partition = GetStealPartition(pt->thread_id);
    // If thread steal partition is the same as global partition, there is no
    // need to go through the steal loop twice.
    if (global_steal_partition_ == partition) return Task();
    unsigned start, limit;
    DecodePartition(partition, &start, &limit);
    AssertBounds(start, limit);

    return Steal(start, limit);
  }

  // Steals work from any other thread in the pool.
  Task GlobalSteal() { return Steal(0, static_cast<unsigned>(num_threads_)); }

  // WaitForWork blocks until new work is available (returns true), or if it is
  // time to exit (returns false). Can optionally return a task to execute in t
  // (in such case t.f != nullptr on return).
  bool WaitForWork(EventCount::Waiter* waiter, Task* t) {
    eigen_plain_assert(!t->f);
    // We already did best-effort emptiness check in Steal, so prepare for
    // blocking.
    ec_.Prewait();
    // Cancel() sets cancelled_ and then notifies, so this check, which follows Prewait(), either sees it or is
    // observed by that Notify(). Without it a worker that passed the check in WorkerLoop() before Cancel() and
    // reaches here after its Notify() blocks for good once the other workers have left without blocking: the
    // destructor does not notify a cancelled pool, and blocked_ never reaches num_threads_.
    if (cancelled_) {
      ec_.CancelWait();
      return false;
    }
    // Now do a reliable emptiness check.
    const std::size_t victim = NonEmptyQueueIndex();
    if (victim != thread_data_.size()) {
      ec_.CancelWait();
      if (cancelled_) {
        return false;
      } else {
        *t = thread_data_[victim].queue.PopBack();
        return true;
      }
    }
    // Number of blocked threads is used as termination condition.
    // If we are shutting down and all worker threads blocked without work,
    // that's we are done.
    blocked_++;
    // TODO: is blocked_ required to be unsigned?
    if (done_ && blocked_ == static_cast<unsigned>(num_threads_)) {
      ec_.CancelWait();
      // Almost done, but need to re-check queues.
      // Consider that all queues are empty and all worker threads are preempted
      // right after incrementing blocked_ above. Now a free-standing thread
      // submits work and calls destructor (which sets done_). If we don't
      // re-check queues, we will exit leaving the work unexecuted.
      if (NonEmptyQueueIndex() != thread_data_.size()) {
        // Note: we must not pop from queues before we decrement blocked_,
        // otherwise the following scenario is possible. Consider that instead
        // of checking for emptiness we popped the only element from queues.
        // Now other worker threads can start exiting, which is bad if the
        // work item submits other work. So we just check emptiness here,
        // which ensures that all worker threads exit at the same time.
        blocked_--;
        return true;
      }
      // A peer that also saw blocked_ == num_threads_ may have found the last task in its re-check, decremented
      // blocked_ and popped it; that task can schedule more work. A worker counted in blocked_ neither holds nor runs
      // a task, so empty queues with blocked_ still at num_threads_ mean that no task is queued or running.
      if (blocked_ != static_cast<unsigned>(num_threads_)) {
        blocked_--;
        return true;
      }
      // Reached stable termination state.
      ec_.Notify(true);
      return false;
    }
    ec_.CommitWait(waiter);
    blocked_--;
    return true;
  }

  // Return thread_data_.size() if no queue has work.
  std::size_t NonEmptyQueueIndex() {
    PerThread* pt = GetPerThread();
    // We intentionally design NonEmptyQueueIndex to steal work from
    // anywhere in the queue so threads don't block in WaitForWork() forever
    // when all threads in their partition go to sleep. Steal is still local.
    const unsigned size = static_cast<unsigned>(num_threads_);
    unsigned r = Rand(&pt->rand);
    unsigned inc = all_coprimes_[size - 1][r % all_coprimes_[size - 1].size()];
    unsigned victim = r % size;
    for (unsigned i = 0; i < size; i++) {
      if (!thread_data_[victim].queue.Empty()) {
        return victim;
      }
      victim += inc;
      if (victim >= size) {
        victim -= size;
      }
    }
    return thread_data_.size();
  }

  // StartSpinning() checks if the number of threads in the spin loop is less
  // than the allowed maximum. If so, increments the number of spinning threads
  // by one and returns true (caller must enter the spin loop). Otherwise
  // returns false, and the caller must not enter the spin loop.
  bool StartSpinning() {
    if (NumActiveThreads() > kMinActiveThreadsToStartSpinning) return false;

    uint64_t spinning = spinning_state_.load(std::memory_order_relaxed);
    for (;;) {
      SpinningState state = SpinningState::Decode(spinning);

      if ((state.num_spinning - state.num_no_notification) >= kMaxSpinningThreads) {
        return false;
      }

      // Increment the number of spinning threads.
      ++state.num_spinning;

      if (spinning_state_.compare_exchange_weak(spinning, state.Encode(), std::memory_order_relaxed)) {
        return true;
      }
    }
  }

  // StopSpinning() decrements the number of spinning threads by one. It also
  // checks if there were any tasks submitted into the pool without notifying
  // parked threads, and decrements the count by one. Returns true if the number
  // of tasks submitted without notification was decremented. In this case,
  // caller must either steal again or notify another worker.
  bool StopSpinning() {
    uint64_t spinning = spinning_state_.load(std::memory_order_relaxed);
    for (;;) {
      SpinningState state = SpinningState::Decode(spinning);

      // Decrement the number of spinning threads.
      --state.num_spinning;

      // Maybe decrement the number of tasks submitted without notification.
      bool has_no_notify_task = state.num_no_notification > 0;
      if (has_no_notify_task) --state.num_no_notification;

      // Acquire the queue publication paired with the suppressed notification.
      if (spinning_state_.compare_exchange_weak(spinning, state.Encode(), std::memory_order_acquire)) {
        return has_no_notify_task;
      }
    }
  }

  // IsNotifyParkedThreadRequired() returns true if parked thread must be
  // notified about new added task. If there are threads spinning in the steal
  // loop, there is no need to unpark any of the waiting threads, the task will
  // be picked up by one of the spinning threads.
  bool IsNotifyParkedThreadRequired() {
    uint64_t spinning = spinning_state_.load(std::memory_order_relaxed);
    for (;;) {
      SpinningState state = SpinningState::Decode(spinning);

      // If the number of tasks submitted without notifying parked threads is
      // equal to the number of spinning threads, we must wake up one of the
      // parked threads.
      if (state.num_no_notification == state.num_spinning) return true;

      // Increment the number of tasks submitted without notification.
      ++state.num_no_notification;

      // Publish the queued task to the spinner that consumes this notification.
      if (spinning_state_.compare_exchange_weak(spinning, state.Encode(), std::memory_order_release,
                                                std::memory_order_relaxed)) {
        return false;
      }
    }
  }

  static EIGEN_STRONG_INLINE uint64_t GlobalThreadIdHash() {
    return std::hash<std::thread::id>()(std::this_thread::get_id());
  }

  EIGEN_STRONG_INLINE PerThread* GetPerThread() {
#ifndef EIGEN_THREAD_LOCAL
    static PerThread dummy;
    auto it = per_thread_map_.find(GlobalThreadIdHash());
    if (it == per_thread_map_.end()) {
      return &dummy;
    } else {
      return it->second.get();
    }
#else
    EIGEN_THREAD_LOCAL PerThread per_thread_;
    PerThread* pt = &per_thread_;
    return pt;
#endif
  }

#ifndef EIGEN_THREAD_LOCAL
  // Rand() on a state that every concurrent caller advances by a fixed odd stride.
  static unsigned SharedRand() {
    static std::atomic<uint64_t> shared_state(0);
    uint64_t state = shared_state.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed);
    return Rand(&state);
  }
#endif

  static EIGEN_STRONG_INLINE unsigned Rand(uint64_t* state) {
    uint64_t current = *state;
    // Update the internal state
    *state = current * 6364136223846793005ULL + 0xda3e39cb94b95bdbULL;
    // Generate the random output (using the PCG-XSH-RS scheme)
    return static_cast<unsigned>((current ^ (current >> 22)) >> (22 + (current >> 61)));
  }
};

using ThreadPool = ThreadPoolTempl<StlThreadEnvironment>;

}  // namespace Eigen

#endif  // EIGEN_THREADPOOL_NONBLOCKING_THREAD_POOL_H
