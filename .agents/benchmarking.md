# Benchmarking

Use this guide for performance-sensitive changes and benchmark reviews. Back a performance claim with a benchmark that
ships in the same merge request. Correctness tests still ship separately from the benchmark. Run them before timing.

## Performance Hypothesis

Performance-critical changes should start from an explicit hypothesis about what limits performance and how the
proposed change reduces that cost. Ground the hypothesis in a cost model appropriate to the operation, considering
the relevant computer architecture and compiler code generation. Where useful, use roofline or speed-of-light
analysis to estimate the available improvement.

A lightweight model is often sufficient:

> "This loop is bandwidth-bound; eliminating this temporary removes one write and one read per coefficient."

For this example, assembly analysis can check whether those accesses disappear, while benchmarks test whether the
reduction improves performance at the relevant sizes. Check the model's assumptions, including whether bandwidth
limits the operation, whether the compiler already eliminates the temporary, and how the working set fits in cache.
Scale the analysis to the change; a formal model is not required for every contribution.

## Postconditions And Invariants

A postcondition holds when an operation finishes. An invariant holds after every step of it. An invariant costs work
at every step, so it pays only when something reads the intermediate state.

- Before you speed up a structure that maintains an invariant, name the reader that needs the invariant before the
  operation ends. When no such reader exists, treat the property as a postcondition and establish it once, at the end.
- When the output must be sorted only at the end, do not keep it sorted while it accumulates. A structure that stays
  sorted through every insertion is an insertion sort, and has that sort's quadratic worst case.
- When the keys are integers in a known range, prefer to partition before you sort. Write each entry to a bucket chosen
  by a monotone function of its key, then sort each bucket separately. The buckets are already in order relative to one
  another, so each one is an independent problem that fits in cache.
- Choose the method for a bucket after you see its contents: nothing when it arrived in order, insertion when it is
  small, a further split on its own range when it is overfull.
- Handle the overfull bucket explicitly, and test it. Keys that cluster make the buckets uneven, and the bound below
  assumes even buckets.

For N entries in b even buckets, placing costs O(N + b), and sorting costs

    b · (N/b) · log(N/b) = N · log(N/b).

With b = 1 this is an ordinary sort, O(N log N). With b proportional to N the bucket size is a constant, and the total
is O(N).

This section exists because the failure happened here. The sorted sparse product in
[`ConservativeSparseSparseProduct.h`](../Eigen/src/SparseCore/ConservativeSparseSparseProduct.h) first summed each
result vector in a hash table that stayed sorted. A vector of clustered indices then took up to ten times as long as
in the kernel it replaced. Several proposals made the insertion cheaper; none questioned the invariant. Appending the
products to buckets and sorting the buckets afterwards removed the regression.

## Projects and Builds

The supported and contrib benchmark trees are separate, standalone CMake projects. They are not part of Eigen's
main test build and both require Google Benchmark:

```bash
cmake -G Ninja -S benchmarks -B build-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --target <benchmark-target>

cmake -G Ninja -S contrib/benchmarks -B build-contrib-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-contrib-bench --target <benchmark-target>
```

When CMake finds `CUDAToolkit`, the contrib benchmark project automatically adds its `GPU` subdirectory. That
subdirectory also needs a working CUDA compiler and a selected CUDA architecture. On a host with only a partial toolkit
installation, configure CPU-only contrib benchmarks with `-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE` or report the
GPU configuration as unavailable.

Consult [`benchmarks/CMakeLists.txt`](../benchmarks/CMakeLists.txt) and
[`contrib/benchmarks/CMakeLists.txt`](../contrib/benchmarks/CMakeLists.txt) for current targets and compile
settings. CUDA benchmarks also have a standalone project and instructions in
[`contrib/benchmarks/GPU/CMakeLists.txt`](../contrib/benchmarks/GPU/CMakeLists.txt). No CI job builds or runs
benchmarks, so CI checks neither that a benchmark compiles nor that a performance claim holds. Build and run the
benchmark locally. Report the measurement conditions this guide requires.

### GPU kernel benchmarks

`benchmarks/GPU/` times the kernels Eigen generates for `GpuDevice` (elementwise expressions, launch overhead,
reductions, contractions and allocation) against hand-written kernels and vendor baselines. It is part of the supported
benchmark project but builds only when the `EIGEN_BENCH_CUDA` option is on, so a default configuration builds only the
CPU benchmarks:

```bash
cmake -G Ninja -S benchmarks -B build-bench-gpu -DCMAKE_BUILD_TYPE=Release -DEIGEN_BENCH_CUDA=ON \
      -DEIGEN_BENCH_CPU=OFF -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-bench-gpu
./build-bench-gpu/GPU/bench_gpu_elementwise --benchmark_repetitions=10 --benchmark_report_aggregates_only=true
```

The subtree holds `bench_gpu_elementwise`, `bench_gpu_launch`, `bench_gpu_reduction` (against CUB),
`bench_gpu_contraction` (against cuBLAS) and `bench_gpu_alloc`.

`CMAKE_CUDA_ARCHITECTURES=native` needs CMake 3.24. With older CMake, name the architecture instead, for example
`89`.

The benchmarks measure device time with CUDA events around a batch of launches (`eigen_bench::timeLaunches`)
and report the time per launch through `UseManualTime()`. Allocation benchmarks use `UseRealTime()` to measure the
cost of the host API. The `host_us_per_launch` counter is the host-side cost of enqueueing a launch. The
`bytes_per_second` counter counts every operand as read once and the result as written once. The benchmarks check
their results against a reference outside the timed loop.

With every number you report, quote the `GPU:` line the binary prints (it is also in the JSON context). Say whether
the clocks were locked; a laptop under WSL2 cannot lock them.

## Adding A Benchmark

Put each benchmark family in its own translation unit, `bench_<topic>.cpp` in the module directory
(`benchmarks/LU/bench_lu.cpp`). Register it in the `CMakeLists.txt` beside it with
`eigen_add_benchmark(<target> <source> [LIBRARIES ...] [DEFINITIONS ...])`, which links `benchmark_main`, compiles at
`-O3` with `NDEBUG`, and takes the include path from the tree. Do not merge families into one file: combining them
changes the code layout, and that alone has shifted timings of unchanged kernels by tens of percent.

For a multi-threaded benchmark, call `UseRealTime()` on the registration to measure elapsed time. The default CPU
timer measures only the main thread and misses the worker threads. When total CPU consumption is also needed, add
`MeasureProcessCPUTime()`, which includes those workers. See Google Benchmark's
[CPU timers](https://google.github.io/benchmark/user_guide.html#cpu-timers).

## Benchmark Design

- Benchmark the user-visible operation affected by the change, with representative scalar types, sizes, shapes,
  storage layouts, sparsity, and thread counts. Include transition sizes where a kernel or blocking strategy changes.
- Confirm that the registered arguments actually reach the changed code. A size that misses the fast path, or a grid
  with no case for the affected configuration, measures something else while the results still look fine. Check
  hand-written `bytes_per_second` and items multipliers against the operation. A wrong count silently rescales every
  reported rate.
- Check the result against a reference, outside the timed region. A faster incorrect kernel is not a useful result.
- Compare the change against the relevant baseline with identical compiler, optimization, ISA, dependency, and
  benchmark arguments. Record the commit, hardware, compiler, flags, and command needed to reproduce the result.

## Argument Grids

Express static grids declaratively on the registration:

- `Args({a, b})` for individual points.
- `Range`, `DenseRange`, or `Ranges` for swept dimensions.
- `ArgsProduct({{...}, {...}})` for Cartesian products.

Do not use `Apply()`. Its callback takes a `benchmark::internal::Benchmark*`, a library-internal name that benchmark
sources must not reference. A grid that seems to need `Apply()` can be written by listing its points with
`ArgsProduct` or `Args`, or by registering several benchmarks.

## Running Measurements

For two Google Benchmark binaries, prefer the [paired runner](#automating-paired-comparisons) for steps 3–5.
For other harnesses, apply the same rule to the timings from each pair.

1. Check `uptime` and stop or finish competing builds and compute-heavy work. Run only one benchmark process at a
   time; concurrent benchmarks invalidate both measurements.
2. Keep the machine, CPU affinity, power/governor policy, thermal state, compiler, flags, ISA, and dependencies as
   constant as practical. Disclose anything that could not be controlled.
3. Use multiple repetitions. For CPU microbenchmarks, start the trial with ten repetitions of at least 10 ms each
   (`--benchmark_repetitions=10 --benchmark_min_time=0.01s` in Google Benchmark). If timings vary widely within an
   invocation, try longer repetitions before choosing m from the trial CV in [Paired Comparisons](#paired-comparisons).
   Retain the raw results. Compare medians plus a dispersion measure such as MAD, IQR, or standard deviation.
   Do not select the best run.
4. Alternate which binary runs first in each pair (`A, B` then `B, A`) to expose thermal or background-load drift.
   Use the same benchmark filter and arguments for each pair.
5. Decide each before/after case by the rule in [Paired Comparisons](#paired-comparisons). Do not call a difference a
   win or a regression unless that rule gives the verdict.

When you cannot make the machine quiet enough to resolve the effect, use deterministic counters, which stay honest on a
noisy machine: Callgrind instruction counts or allocation counts (e.g. `-Wl,--wrap=malloc`). Confirm that both
variants produce identical result checksums. Report the counts as counter measurements that name the tool, not as
timings. A counter measurement together with a statement that wall-clock timing was inconclusive is a complete
performance claim; an unqualified ratio from a loaded host is not.

Never infer a general speedup from one convenient size or one warm run. State the tested domain. Include regressions
as well as improvements. Keep numerical accuracy results separate from performance measurements.

### Paired Comparisons

Use this rule to decide whether a change made a benchmark case faster or slower. "Within noise" is not a verdict: a
noisy enough measurement contains a speedup of 1 for any change. A case is one benchmark with one set of arguments on
one machine. For a fixed amount of work, S = t(baseline) / t(candidate) is the candidate's throughput relative to
the baseline. The margin δ is a fractional loss in throughput. At S = 1 − δ, runtime increases by δ/(1 − δ).
For example, a 3.5% throughput loss corresponds to a 3.63% runtime increase. If the task allows a fractional
runtime increase r, use δ = r/(1 + r).

1. Fix δ, the number of pairs n, and the number of repetitions m before you measure. Take δ from the task or from the
   merge request under review. When neither states a margin, use δ = 3.5%. Use n = 6. When the machine sometimes
   produces a run that is much slower than the rest, use n = 9.
2. Measure n pairs. A pair is one invocation of the baseline binary and one of the candidate binary, back to back.
   Alternate which binary runs first.
3. Measure the baseline again in every pair. Do not compare against stored times. A stored baseline saw another state
   of the machine, and that difference is a bias that more candidate runs do not remove.
4. Take the median of the repetitions as the time t of a run. Choose m such that cv/√m ≤ δ/7, where cv is the `_cv`
   aggregate of a trial run: m ≥ (7 · cv/δ)². For δ = 3.5%, `--benchmark_repetitions=10` is enough for cv ≤ 1.5%.
   More repetitions do not replace pairs, because they do not sample the variation between invocations.
5. For each case, sort the pair speedups in ascending order, S(1) ≤ … ≤ S(n). Use [L, U] = [S(1), S(6)] for
   n = 6 and [S(2), S(8)] for n = 9.
6. Read the verdict of the case from the table below.
7. If the first verdict is inconclusive, measure 24 fresh pairs once, alternating which binary runs first.
   Use only those 24 speedups for the median and the interval [S(6), S(19)] after sorting.
   If the verdict remains inconclusive, report it as inconclusive.

| Interval | Verdict |
|---|---|
| L > 1 | Faster. Report the median of S with [L, U] |
| 1 − δ ≤ L ≤ 1 ≤ U | No regression: none is visible, and one larger than δ is ruled out |
| 1 − δ ≤ L and U < 1 | Small regression, below δ. Report it; the reviewer decides |
| L < 1 − δ ≤ U | Inconclusive |
| U < 1 − δ | Regression |

[L, U] is a distribution-free confidence interval for the median θ of S. For independent pairs from the same
continuous distribution, the coverage of each round is

    P(S(k) ≤ θ ≤ S(n+1−k)) = 1 − 2 · P(Bin(n, ½) ≤ k − 1),

which is 96.9% for (n, k) = (6, 1), 96.1% for (9, 2) and 99.34% for (24, 6). Five pairs reach only 93.8%.

At θ = 1 − δ, the probability that L ≥ 1 − δ in the first round is p = 1/64 for six pairs or 10/512 for nine.
Only an inconclusive first round triggers the retry, with probability 1 − 2p. Across both rounds the probability
of ruling out a regression at the margin is p + (1 − 2p) · P(Bin(24, ½) ≤ 5). This is 1.88% or 2.27% respectively.
The rule is designed to keep this probability at or below 2.5% per case, the one-sided error of a 95% interval.

- Do not drop a pair because it looks like an outlier. A choice made after seeing the data lets real regressions pass.
- Do not add pairs until the verdict changes. Stopping at the first good result also lets real regressions pass.
- Do not use the U test of Google Benchmark's `compare.py` to show that nothing got slower. With few runs, a test of
  "different or not" finds no difference even when there is one.
- Do not decide from a mean over cases, such as a geometric mean of the speedups. It hides the cases that got slower.
- For planning, consider an unchanged case with independent, normally distributed log S of mean zero.
  At δ = 3.5%, the first round rules out a loss larger than δ about 96.8% of the time with six pairs and
  sd(log S) = 1.4%, or 98.6% with nine pairs and sd(log S) = 1.75%. These estimates depend on the noise distribution.
  When most cases are inconclusive, make the machine quieter or use n = 9. Raise m only when cv/√m exceeds δ/7.
- When a benchmark has many cases, expect about one unchanged case in 50 to read "small regression" by chance.
  Check each small regression once with the initial pair count. Report both verdicts separately, including any disagreement.
- Before attributing a "faster" or "regression" verdict to the change, check
  [Code Placement](#code-placement).
- Report δ, n, m, and the number of cases with each verdict. For every case that is not "no regression", report L, the
  median of S, and U.

### Automating Paired Comparisons

[`benchmarks/paired.py`](../benchmarks/paired.py) uses only the Python 3 standard library. Give each comparison
a new output directory. Set CPU affinity on the runner where available so both binaries inherit it.

```bash
python3 benchmarks/paired.py run before/Core/bench_vecadd after/Core/bench_vecadd results --filter '^BM_VecAdd/'
python3 benchmarks/paired.py report results
```

The defaults are `--pairs 6 --margin 0.035 --min-time 0.01`. Pass the throughput loss as a fraction and the minimum time
in seconds per repetition. Use `--pairs 9` for occasional slow runs. The runner uses CPU time except for
`/real_time` and `/manual_time` cases.

The runner fixes m per case from the larger CV of the two ten-repetition pilots, with a minimum of ten.
It excludes the pilots from the pairs. Cases with the same m run in batches so large filters fit the regex engine.
To limit cost, pass `--max-repetitions 100`, for example. If any case needs more, the runner stops after the pilots.
Try a longer `--min-time` or a quieter host before starting again.

Keep the output directory. It contains the commands, settings, raw JSON, paired ratios and `report.md`.
The `report` command regenerates the Markdown from the settings and raw JSON without running either binary.
The verdict counts include the 24-pair decisions where applicable. The report shows small-regression checks separately.

When you suspect measurement bias, pass the same executable twice as an A/A control. If the control shows a
difference, investigate the measurement conditions before attributing a similar difference to the code.

### Code Placement

A before/after difference can come from where the hot loop lands in memory. An edit to the function that holds the
loop moves it, even when the loop's instructions stay the same. When a difference exceeds the run-to-run variation,
check that it survives a change of layout before you report it:

1. Diff the hot function's assembly between the variants. When the instructions differ, for example because an
   inlining decision changed, investigate that instead: it is not placement, and alignment does not control it.
2. Build both variants with `-falign-functions=64 -falign-loops=16`. On Skylake-derived Intel cores, also pass
   `-Wa,-mbranches-within-32B-boundaries` to GCC or `-mbranches-within-32B-boundaries` to Clang (the JCC erratum).
3. Rebuild both variants with `-falign-loops=64` and measure again.
4. Treat a difference that follows the alignment as placement.

Report the default build's numbers, with the aligned builds' numbers beside them as the diagnosis. Function alignment
alone is not enough: it fixes where a function starts, not where the loop sits inside it. Do not add these flags to a
comparison against another library, which reports what a default build gets.

## Supporting Performance Evidence

A good merge request connects the hypothesis, the code change, and supporting evidence. Benchmark measurements
establish the observed performance effect. Callgrind counts, assembly analysis, or both help test whether the change
achieves the cost reduction the hypothesis predicted. For performance-critical changes, strongly prefer this
complementary evidence even when timings are stable. Choose the tools that test the hypothesis; neither Callgrind nor
assembly analysis is mandatory for every contribution.

- **Callgrind:** Compare before/after instruction counts (`Ir`) for the affected operation using identical inputs,
  compiler flags, ISA, and a fixed number of iterations. Isolate the operation from startup, unrelated allocation, input
  generation, and benchmark calibration. Pausing the benchmark timer does not pause Callgrind collection. Report
  counts per operation, and name the region you measured. Do not compare whole-process totals from runs that did
  different amounts of work. Use optimized builds with debug information, so counts can be attributed to source.
  Retain the commands, tool version, and relevant `callgrind_annotate` output. See the
  [Callgrind manual](https://valgrind.org/docs/manual/cl-manual.html) for collection controls. Label optional cache
  and branch simulation results as simulated events.
- **Assembly:** Compare the generated code for the same representative instantiation before and after the change, using
  the benchmark's compiler, optimization flags, and target ISA. Inspect the hot loop in the benchmark binary or a small
  reproducer that evaluates the same Eigen expression and keeps its result observable. Include a short annotated excerpt
  or diff showing the relevant change, such as removed loads, stores, shuffles, branches, spills or calls, a change in
  vectorization, or changed loop dependencies. Record the build and disassembly commands. Explain how the inspected
  code relates to the benchmark case. Inspect only Eigen's code. Measure a proprietary library that the benchmark links
  from outside, and never disassemble it; see [`provenance.md`](provenance.md).

Connect this evidence to the measured results in the contribution's performance summary. Instruction counts and
assembly explain mechanisms. Fewer instructions alone do not establish a speedup on a particular CPU. Investigate
results that contradict the hypothesis or disagree with timings. Report unresolved uncertainty. State the
workloads and configurations over which the evidence supports the claim.

If the tools cannot analyze the relevant ISA or backend, say so and use the evidence that does apply. Do not silently
switch to a different target and present its results as if they came from the original configuration.
