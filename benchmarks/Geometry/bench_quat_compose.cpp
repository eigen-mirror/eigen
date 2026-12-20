// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// A quaternion product followed by (BM_QuatProductThen, BM_QuatProductThenChain) or preceded by (BM_QuatThenProduct) a
// whole-quaternion operation, a product with an operand that was just assembled (BM_QuatBuiltProduct), and products
// whose right operand is the previous product (BM_QuatRightChain, BM_QuatNestedProduct). The chains read the previous
// result in each operation (latency); the others are independent operations (throughput).

#include <cmath>

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

constexpr int kBatch = 64;

struct ProductOnly {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q;
  }
};
struct ThenNormalized {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.normalized();
  }
};
struct ThenConjugate {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.conjugate();
  }
};
struct ThenInverse {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.inverse();
  }
};

// The reference product, from the scalar formula.
template <typename Quat>
static Quat product(const Quat& a, const Quat& b) {
  return Quat(a.w() * b.w() - a.x() * b.x() - a.y() * b.y() - a.z() * b.z(),
              a.w() * b.x() + a.x() * b.w() + a.y() * b.z() - a.z() * b.y(),
              a.w() * b.y() + a.y() * b.w() + a.z() * b.x() - a.x() * b.z(),
              a.w() * b.z() + a.z() * b.w() + a.x() * b.y() - a.y() * b.x());
}

template <typename Quat>
static void check(benchmark::State& state, const Quat& actual, const Quat& expected) {
  using Scalar = typename Quat::Scalar;
  if (!((actual.coeffs() - expected.coeffs()).norm() <= Scalar(64) * NumTraits<Scalar>::epsilon())) {
    state.SkipWithError("result does not match the scalar reference");
  }
}

template <typename Quat, typename Op>
static void BM_QuatProductThen(benchmark::State& state) {
  Quat a[kBatch], b[kBatch], out[kBatch];
  for (int i = 0; i < kBatch; ++i) {
    a[i] = Quat::UnitRandom();
    b[i] = Quat::UnitRandom();
  }
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = Op::run(a[i] * b[i]);
    benchmark::DoNotOptimize(out[0].coeffs().data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i], Op::run(product(a[i], b[i])));
  state.SetItemsProcessed(state.iterations() * kBatch);
}

template <typename Quat, typename Op>
static void BM_QuatThenProduct(benchmark::State& state) {
  Quat a[kBatch], b[kBatch], out[kBatch];
  for (int i = 0; i < kBatch; ++i) {
    a[i] = Quat::UnitRandom();
    b[i] = Quat::UnitRandom();
  }
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = Op::run(a[i]) * b[i];
    benchmark::DoNotOptimize(out[0].coeffs().data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i], product(Op::run(a[i]), b[i]));
  state.SetItemsProcessed(state.iterations() * kBatch);
}

// Out of line, so that the quaternion reaches the product through memory, as two stores.
template <typename Quat>
EIGEN_DONT_INLINE Quat buildQuat(typename Quat::Scalar w, const Matrix<typename Quat::Scalar, 3, 1>& vec) {
  Quat q;
  q.w() = w;
  q.vec() = vec;
  return q;
}

// A product with one operand assembled just before it from a scalar and a vector, as the conversion from an angle and
// an axis writes it. A kernel that loads that operand whole reads across the two stores.
template <typename Quat, bool BuiltLeft>
static void BM_QuatBuiltProduct(benchmark::State& state) {
  using Scalar = typename Quat::Scalar;
  using Vector3 = Matrix<Scalar, 3, 1>;
  Quat b[kBatch], out[kBatch];
  Vector3 axis[kBatch];
  Scalar c[kBatch], s[kBatch];
  for (int i = 0; i < kBatch; ++i) {
    b[i] = Quat::UnitRandom();
    axis[i] = Vector3::Random().normalized();
    const Scalar half_angle = internal::random<Scalar>(Scalar(-1), Scalar(1));
    c[i] = std::cos(half_angle);
    s[i] = std::sin(half_angle);
  }
  auto build = [&](int i) { return buildQuat<Quat>(c[i], s[i] * axis[i]); };
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = BuiltLeft ? build(i) * b[i] : b[i] * build(i);
    benchmark::DoNotOptimize(out[0].coeffs().data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i], BuiltLeft ? product(build(i), b[i]) : product(b[i], build(i)));
  state.SetItemsProcessed(state.iterations() * kBatch);
}

template <typename Quat, typename Op>
static void BM_QuatProductThenChain(benchmark::State& state) {
  Quat b[kBatch];
  for (int i = 0; i < kBatch; ++i) b[i] = Quat::UnitRandom();
  Quat q = b[0], expected = b[0];
  for (int i = 0; i < kBatch; ++i) {
    q = Op::run(q * b[i]);
    expected = Op::run(product(expected, b[i]));
  }
  check(state, q, expected);
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) q = Op::run(q * b[i]);
    benchmark::DoNotOptimize(q.coeffs().data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

// q = b * q: the previous result is the right operand.
template <typename Quat>
static void BM_QuatRightChain(benchmark::State& state) {
  Quat b[kBatch];
  for (int i = 0; i < kBatch; ++i) b[i] = Quat::UnitRandom();
  Quat q = b[0], expected = b[0];
  for (int i = 0; i < kBatch; ++i) {
    q = b[i] * q;
    expected = product(b[i], expected);
  }
  check(state, q, expected);
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) q = b[i] * q;
    benchmark::DoNotOptimize(q.coeffs().data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

// a * (b * c): two products per item, the second with a right operand that was just computed.
template <typename Quat>
static void BM_QuatNestedProduct(benchmark::State& state) {
  Quat a[kBatch], b[kBatch], c[kBatch], out[kBatch];
  for (int i = 0; i < kBatch; ++i) {
    a[i] = Quat::UnitRandom();
    b[i] = Quat::UnitRandom();
    c[i] = Quat::UnitRandom();
  }
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = a[i] * (b[i] * c[i]);
    benchmark::DoNotOptimize(out[0].coeffs().data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i], product(a[i], product(b[i], c[i])));
  state.SetItemsProcessed(state.iterations() * kBatch);
}

BENCHMARK(BM_QuatProductThen<Quaternionf, ProductOnly>);
BENCHMARK(BM_QuatProductThen<Quaternionf, ThenNormalized>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ProductOnly>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenNormalized>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenConjugate>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenInverse>);
BENCHMARK(BM_QuatThenProduct<Quaterniond, ThenConjugate>);
BENCHMARK(BM_QuatThenProduct<Quaterniond, ThenInverse>);
BENCHMARK(BM_QuatThenProduct<Quaterniond, ThenNormalized>);
BENCHMARK(BM_QuatBuiltProduct<Quaterniond, true>);
BENCHMARK(BM_QuatBuiltProduct<Quaterniond, false>);
BENCHMARK(BM_QuatProductThenChain<Quaternionf, ProductOnly>);
BENCHMARK(BM_QuatProductThenChain<Quaternionf, ThenNormalized>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ProductOnly>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenNormalized>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenConjugate>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenInverse>);
BENCHMARK(BM_QuatRightChain<Quaternionf>);
BENCHMARK(BM_QuatRightChain<Quaterniond>);
BENCHMARK(BM_QuatNestedProduct<Quaternionf>);
BENCHMARK(BM_QuatNestedProduct<Quaterniond>);
