// Benchmarks for vectorized casts between integer and floating-point arrays.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <random>
#include <type_traits>

using namespace Eigen;

// 64-bit integers of every magnitude; about one in six is at least 2^53, where double cannot hold it exactly.
template <typename Src>
static void BM_CastToFloat(benchmark::State& state) {
  const Index size = state.range(0);
  Array<Src, Dynamic, 1> input(size);
  std::mt19937_64 rng(42);
  for (Index i = 0; i < size; ++i) {
    const uint64_t bits = rng() >> (rng() % 64);
    input(i) = static_cast<Src>(std::is_signed<Src>::value && (rng() & 1) ? uint64_t(0) - (bits >> 1) : bits);
  }
  ArrayXf output = input.template cast<float>();
  for (Index i = 0; i < size; ++i) {
    // Within an ulp: a conversion that rounds twice through double is off by at most one ulp.
    const float expected = static_cast<float>(static_cast<double>(input(i)));
    if (!(std::abs(output(i) - expected) <= std::abs(expected) * NumTraits<float>::epsilon())) {
      state.SkipWithError("cast failed reference validation");
      return;
    }
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(input.data());
    output = input.template cast<float>();
    benchmark::DoNotOptimize(output.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * size);
}

BENCHMARK_TEMPLATE(BM_CastToFloat, int64_t)->Arg(64)->Arg(4096)->Arg(262144);
BENCHMARK_TEMPLATE(BM_CastToFloat, uint64_t)->Arg(64)->Arg(4096)->Arg(262144);

static void BM_CastBfloat16ToFloat(benchmark::State& state) {
  const Index size = state.range(0);
  Array<bfloat16, Dynamic, 1> input(size);
  std::mt19937 rng(42);
  for (Index i = 0; i < size; ++i) {
    uint16_t bits;
    switch (i % 5) {
      case 0:
        bits = uint16_t((i % 2 ? 0x8000u : 0x0000u) | 0x3f80u | (rng() & 0x7fu));
        break;
      case 1:
        bits = uint16_t((i % 2 ? 0x8000u : 0x0000u) | (1u + (rng() & 0x7eu)));  // subnormals
        break;
      case 2:
        bits = uint16_t((i % 2 ? 0x8000u : 0x0000u));  // +/-0
        break;
      case 3:
        bits = uint16_t((i % 2 ? 0x8000u : 0x0000u) | 0x7f80u);  // +/-inf
        break;
      default:
        bits = uint16_t(rng() & 0xffffu);
        if ((bits & 0x7f80u) == 0x7f80u && (bits & 0x007fu) != 0) bits &= 0x7f80u;  // avoid NaN payloads
        break;
    }
    input(i) = numext::bit_cast<bfloat16>(bits);
  }
  ArrayXf output = input.template cast<float>();
  for (Index i = 0; i < size; ++i) {
    const uint32_t expected_bits = static_cast<uint32_t>(numext::bit_cast<uint16_t>(input(i))) << 16;
    if (numext::bit_cast<uint32_t>(output(i)) != expected_bits) {
      state.SkipWithError("bfloat16 cast failed bit-exact reference validation");
      return;
    }
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(input.data());
    output = input.template cast<float>();
    benchmark::DoNotOptimize(output.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * size);
}

BENCHMARK(BM_CastBfloat16ToFloat)->Arg(64)->Arg(4096)->Arg(262144);
