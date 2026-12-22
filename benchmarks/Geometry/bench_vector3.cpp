// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Expressions on fixed 3-vectors as they occur in geometry code. Each runs in two forms: independent operations on
// stored operands, and a chain in which every result is the next operand, which exposes what a store-to-load
// forwarding failure between two operations costs.

#include <benchmark/benchmark.h>
#include <cstdlib>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

namespace {

constexpr int kBatch = 64;

template <typename Scalar>
struct Operands {
  Vector3<Scalar> a[kBatch], b[kBatch], c[kBatch];
  Quaternion<Scalar> q[kBatch];
  Matrix3<Scalar> R[kBatch];

  Operands() {
    std::srand(42);
    for (int i = 0; i < kBatch; ++i) {
      a[i] = Vector3<Scalar>::Random();
      // Unit b and c keep every chain bounded and away from the subnormal range.
      b[i] = Vector3<Scalar>::Random().normalized();
      c[i] = Vector3<Scalar>::Random().normalized();
      q[i] = Quaternion<Scalar>::UnitRandom();
      R[i] = q[i].toRotationMatrix();
    }
  }
};

// The references are written in scalars on plain arrays, so no Eigen traversal is involved.
template <typename Scalar>
void crossRef(const Scalar* u, const Scalar* v, Scalar* w) {
  w[0] = u[1] * v[2] - u[2] * v[1];
  w[1] = u[2] * v[0] - u[0] * v[2];
  w[2] = u[0] * v[1] - u[1] * v[0];
}

template <typename Scalar>
void matVecRef(const Matrix3<Scalar>& R, bool transposed, const Scalar* v, Scalar* w) {
  for (int i = 0; i < 3; ++i) {
    w[i] = 0;
    for (int j = 0; j < 3; ++j) w[i] += (transposed ? R.coeff(j, i) : R.coeff(i, j)) * v[j];
  }
}

struct CrossAdd {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.b[i].cross(x) + in.c[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    crossRef(in.b[i].data(), x, y);
    for (int k = 0; k < 3; ++k) y[k] += in.c[i].coeff(k);
  }
};

struct Rotate {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.q[i] * x;
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    matVecRef(in.R[i], false, x, y);
  }
};

struct RotateAdd {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.q[i] * x + in.b[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    matVecRef(in.R[i], false, x, y);
    for (int k = 0; k < 3; ++k) y[k] += in.b[i].coeff(k);
  }
};

struct RotationMatrixTimes {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.q[i].toRotationMatrix() * x;
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    matVecRef(in.R[i], false, x, y);
  }
};

struct MatVecAdd {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.R[i] * x + in.b[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    matVecRef(in.R[i], false, x, y);
    for (int k = 0; k < 3; ++k) y[k] += in.b[i].coeff(k);
  }
};

struct MatTransposeVecSub {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.R[i].transpose() * (x - in.b[i]);
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    Scalar d[3];
    for (int k = 0; k < 3; ++k) d[k] = x[k] - in.b[i].coeff(k);
    matVecRef(in.R[i], true, d, y);
  }
};

struct ScaledSum {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return x + Scalar(0.5) * in.b[i] - in.c[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    for (int k = 0; k < 3; ++k) y[k] = x[k] + Scalar(0.5) * in.b[i].coeff(k) - in.c[i].coeff(k);
  }
};

struct DotScale {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.b[i] * x.dot(in.c[i]);
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    Scalar d = 0;
    for (int k = 0; k < 3; ++k) d += x[k] * in.c[i].coeff(k);
    for (int k = 0; k < 3; ++k) y[k] = in.b[i].coeff(k) * d;
  }
};

// Compares one application per operand set with the scalar reference. The bound allows for the different operation
// orders of q * v and R * v, with cancellation in the differences.
template <typename Op, typename Scalar>
bool matchesReference(const Operands<Scalar>& in) {
  const Scalar tolerance = Scalar(64) * NumTraits<Scalar>::epsilon();
  for (int i = 0; i < kBatch; ++i) {
    const Vector3<Scalar> y = Op::run(in, i, in.a[i]);
    Vector3<Scalar> expected;
    Op::reference(in, i, in.a[i].data(), expected.data());
    if (!((y - expected).cwiseAbs().maxCoeff() <= tolerance * (Scalar(1) + expected.cwiseAbs().maxCoeff())))
      return false;
  }
  return true;
}

template <typename Op, typename Scalar>
void BM_Independent(benchmark::State& state) {
  const Operands<Scalar> in;
  if (!matchesReference<Op, Scalar>(in)) {
    state.SkipWithError("result differs from the scalar reference");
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
    state.SkipWithError("result differs from the scalar reference");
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

#define EIGEN_BENCH_VECTOR3(OP)                   \
  BENCHMARK_TEMPLATE(BM_Independent, OP, double); \
  BENCHMARK_TEMPLATE(BM_Independent, OP, float);  \
  BENCHMARK_TEMPLATE(BM_Chain, OP, double);       \
  BENCHMARK_TEMPLATE(BM_Chain, OP, float)

EIGEN_BENCH_VECTOR3(CrossAdd);
EIGEN_BENCH_VECTOR3(Rotate);
EIGEN_BENCH_VECTOR3(RotateAdd);
EIGEN_BENCH_VECTOR3(RotationMatrixTimes);
EIGEN_BENCH_VECTOR3(MatVecAdd);
EIGEN_BENCH_VECTOR3(MatTransposeVecSub);
EIGEN_BENCH_VECTOR3(ScaledSum);
EIGEN_BENCH_VECTOR3(DotScale);

}  // namespace
