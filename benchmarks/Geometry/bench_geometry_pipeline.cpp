// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Geometry expressions in which an object of one type feeds an operation on another: a transform or a quaternion that
// was just computed is applied to a 3-vector. Each runs in two forms: independent operations on stored operands, and a
// chain in which every result is the next operand.

#include <benchmark/benchmark.h>
#include <cstdlib>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

namespace {

constexpr int kBatch = 64;

template <typename Scalar>
using Isometry3 = Transform<Scalar, 3, Isometry>;

template <typename Scalar>
struct Operands {
  Vector3<Scalar> a[kBatch], b[kBatch];
  Quaternion<Scalar> q[kBatch], p[kBatch];
  Isometry3<Scalar> T[kBatch], U[kBatch];

  Operands() {
    std::srand(42);
    for (int i = 0; i < kBatch; ++i) {
      a[i] = Vector3<Scalar>::Random();
      // Short translations keep every chain bounded.
      b[i] = Vector3<Scalar>::Random() / Scalar(8);
      q[i] = Quaternion<Scalar>::UnitRandom();
      p[i] = Quaternion<Scalar>::UnitRandom();
      T[i].setIdentity();
      T[i].linear() = q[i].toRotationMatrix();
      T[i].translation() = b[i];
      U[i].setIdentity();
      U[i].linear() = p[i].toRotationMatrix();
      U[i].translation() = Vector3<Scalar>::Random() / Scalar(8);
    }
  }

  template <typename Other>
  explicit Operands(const Operands<Other>& other) {
    for (int i = 0; i < kBatch; ++i) {
      a[i] = other.a[i].template cast<Scalar>();
      b[i] = other.b[i].template cast<Scalar>();
      q[i] = other.q[i].template cast<Scalar>();
      p[i] = other.p[i].template cast<Scalar>();
      T[i] = other.T[i].template cast<Scalar>();
      U[i] = other.U[i].template cast<Scalar>();
    }
  }
};

// A stored transform applied to a point.
struct TransformPoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.T[i] * x;
  }
};

// The product of two transforms applied to a point.
struct ProductThenPoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return (in.T[i] * in.U[i]) * x;
  }
};

// Three links of a kinematic chain, then a point.
struct ThreeLinksThenPoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    const Isometry3<Scalar> t = in.T[i] * in.U[i] * in.T[(i + 1) % kBatch];
    return t * x;
  }
};

// The inverse of a stored isometry applied to a point.
struct InversePoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.T[i].inverse(Isometry) * x;
  }
};

// A transform assembled from a quaternion and a translation, then applied.
struct QuatToTransformPoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    Isometry3<Scalar> t;
    t.setIdentity();
    t.linear() = in.q[i].toRotationMatrix();
    t.translation() = in.b[i];
    return t * x;
  }
};

// The same transform through the Translation * Quaternion product.
struct TranslationQuatPoint {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    const Isometry3<Scalar> t = Translation<Scalar, 3>(in.b[i]) * in.q[i];
    return t * x;
  }
};

// The product of two quaternions rotating a vector.
struct QuatProductRotate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return (in.q[i] * in.p[i]) * x;
  }
};

// The normalized product of two quaternions rotating a vector.
struct QuatProductNormalizedRotate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return (in.q[i] * in.p[i]).normalized() * x;
  }
};

// The rotation matrix of a quaternion product times a vector.
struct QuatProductMatrixTimes {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return (in.q[i] * in.p[i]).toRotationMatrix() * x;
  }
};

// The rotation part of a transform product, as a quaternion, rotating a vector.
struct ProductToQuatRotate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    const Isometry3<Scalar> t = in.T[i] * in.U[i];
    const Quaternion<Scalar> r(t.linear());
    return r * x;
  }
};

// A rigid motion with the quaternion and the translation kept apart.
struct QuatRotateTranslate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.q[i] * x + in.b[i];
  }
};

// A point taken into the frame of a pose.
struct QuatInverseRotate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.q[i].conjugate() * (x - in.b[i]);
  }
};

// Compares one application per operand set with the same expression on long double, which has no packets. The bound
// allows for the rounding of three chained transforms.
template <typename Op, typename Scalar>
bool matchesReference(const Operands<Scalar>& in) {
  const Operands<long double> reference(in);
  const Scalar tolerance = Scalar(64) * NumTraits<Scalar>::epsilon();
  for (int i = 0; i < kBatch; ++i) {
    const Vector3<Scalar> y = Op::run(in, i, in.a[i]);
    const Vector3<Scalar> expected = Op::run(reference, i, reference.a[i]).template cast<Scalar>();
    if (!((y - expected).cwiseAbs().maxCoeff() <= tolerance * (Scalar(1) + expected.cwiseAbs().maxCoeff())))
      return false;
  }
  return true;
}

template <typename Op, typename Scalar>
void BM_Independent(benchmark::State& state) {
  const Operands<Scalar> in;
  if (!matchesReference<Op, Scalar>(in)) {
    state.SkipWithError("result differs from the long double reference");
    return;
  }
  Vector3<Scalar> out[kBatch];
  for (auto _ : state) {
    benchmark::DoNotOptimize(in.a[0].data());
    for (int i = 0; i < kBatch; ++i) {
      out[i] = Op::run(in, i, in.a[i]);
      // Keeps the compiler from vectorizing across the batch, which would replace the per-operation code under test.
      benchmark::ClobberMemory();
    }
    benchmark::DoNotOptimize(out[0].data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

template <typename Op, typename Scalar>
void BM_Chain(benchmark::State& state) {
  const Operands<Scalar> in;
  if (!matchesReference<Op, Scalar>(in)) {
    state.SkipWithError("result differs from the long double reference");
    return;
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(in.a[0].data());
    Vector3<Scalar> x = in.a[0];
    for (int i = 0; i < kBatch; ++i) x = Op::run(in, i, x);
    benchmark::DoNotOptimize(x.data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

#define EIGEN_BENCH_PIPELINE(OP)                  \
  BENCHMARK_TEMPLATE(BM_Independent, OP, double); \
  BENCHMARK_TEMPLATE(BM_Independent, OP, float);  \
  BENCHMARK_TEMPLATE(BM_Chain, OP, double);       \
  BENCHMARK_TEMPLATE(BM_Chain, OP, float)

#ifndef EIGEN_BENCH_PIPELINE_OP
#error "Define EIGEN_BENCH_PIPELINE_OP to the name of one of the expressions above."
#endif
EIGEN_BENCH_PIPELINE(EIGEN_BENCH_PIPELINE_OP);

}  // namespace
