// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Products of 3D Affine and Isometry transforms, as independent operations (throughput) and as chains in which
// each product reads the result of the previous one (latency).

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

constexpr int kBatch = 64;

template <typename TransformType>
static void fillRigid(TransformType* transforms) {
  using Scalar = typename TransformType::Scalar;
  for (int i = 0; i < kBatch; ++i) {
    transforms[i].setIdentity();
    transforms[i].linear() = Quaternion<Scalar>::UnitRandom().toRotationMatrix();
    transforms[i].translation().setRandom();
  }
}

template <typename Derived, typename OtherDerived>
static void check(benchmark::State& state, const MatrixBase<Derived>& actual,
                  const MatrixBase<OtherDerived>& expected) {
  using RealScalar = typename Derived::RealScalar;
  if (!((actual - expected).norm() <= RealScalar(64) * NumTraits<RealScalar>::epsilon() * expected.norm())) {
    state.SkipWithError("result does not match the matrix reference");
  }
}

template <typename Scalar, int Mode>
static void BM_Product(benchmark::State& state) {
  using TransformType = Transform<Scalar, 3, Mode>;
  TransformType a[kBatch], b[kBatch], out[kBatch];
  fillRigid(a);
  fillRigid(b);
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = a[i] * b[i];
    benchmark::DoNotOptimize(out[0].data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i].matrix(), a[i].matrix() * b[i].matrix());
  state.SetItemsProcessed(state.iterations() * kBatch);
}

template <typename Scalar, int Mode>
static void BM_ProductChain(benchmark::State& state) {
  using TransformType = Transform<Scalar, 3, Mode>;
  TransformType b[kBatch];
  fillRigid(b);
  TransformType t = b[0];
  Matrix<Scalar, 4, 4> expected = t.matrix();
  for (int i = 0; i < kBatch; ++i) {
    t = t * b[i];
    expected = expected * b[i].matrix();
  }
  check(state, t.matrix(), expected);
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) t = t * b[i];
    benchmark::DoNotOptimize(t.data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

constexpr bool kLeft = true;
constexpr bool kRight = false;

// A transform whose linear part and translation were just assigned, then multiplied as the left or the right
// operand. The assignments write each column in pieces, so this case shows whether the product's loads forward
// from them.
template <typename Scalar, int Mode, bool AssignedOnLeft>
static void BM_AssignPartsProduct(benchmark::State& state) {
  using TransformType = Transform<Scalar, 3, Mode>;
  TransformType b[kBatch], out[kBatch];
  Matrix<Scalar, 3, 3> linear[kBatch];
  Matrix<Scalar, 3, 1> translation[kBatch];
  fillRigid(b);
  for (int i = 0; i < kBatch; ++i) {
    linear[i] = Quaternion<Scalar>::UnitRandom().toRotationMatrix();
    translation[i].setRandom();
  }
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) {
      TransformType t;
      t.linear() = linear[i];
      t.translation() = translation[i];
      if (AssignedOnLeft) {
        out[i] = t * b[i];
      } else {
        out[i] = b[i] * t;
      }
    }
    benchmark::DoNotOptimize(out[0].data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) {
    Matrix<Scalar, 4, 4> expected = Matrix<Scalar, 4, 4>::Identity();
    expected.template topLeftCorner<3, 3>() = linear[i];
    expected.template topRightCorner<3, 1>() = translation[i];
    if (AssignedOnLeft) {
      check(state, out[i].matrix(), expected * b[i].matrix());
    } else {
      check(state, out[i].matrix(), b[i].matrix() * expected);
    }
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

// A transform assembled by translate, rotate and scale, then multiplied.
template <typename Scalar>
static void BM_ComposeProduct(benchmark::State& state) {
  using TransformType = Transform<Scalar, 3, Affine>;
  using Vector = Matrix<Scalar, 3, 1>;
  TransformType b[kBatch], out[kBatch];
  Quaternion<Scalar> q[kBatch];
  Vector p[kBatch];
  fillRigid(b);
  for (int i = 0; i < kBatch; ++i) {
    q[i] = Quaternion<Scalar>::UnitRandom();
    p[i].setRandom();
  }
  const Vector s(Scalar(1.5), Scalar(0.5), Scalar(2));
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) {
      TransformType t = TransformType::Identity();
      t.translate(p[i]);
      t.rotate(q[i]);
      t.scale(s);
      out[i] = t * b[i];
    }
    benchmark::DoNotOptimize(out[0].data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) {
    Matrix<Scalar, 4, 4> expected = Matrix<Scalar, 4, 4>::Identity();
    expected.template topLeftCorner<3, 3>() = q[i].toRotationMatrix() * s.asDiagonal();
    expected.template topRightCorner<3, 1>() = p[i];
    check(state, out[i].matrix(), expected * b[i].matrix());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

BENCHMARK(BM_Product<float, Isometry>);
BENCHMARK(BM_Product<float, Affine>);
BENCHMARK(BM_Product<double, Isometry>);
BENCHMARK(BM_Product<double, Affine>);
BENCHMARK(BM_ProductChain<float, Isometry>);
BENCHMARK(BM_ProductChain<float, Affine>);
BENCHMARK(BM_ProductChain<double, Isometry>);
BENCHMARK(BM_ProductChain<double, Affine>);
BENCHMARK(BM_AssignPartsProduct<float, Isometry, kLeft>);
BENCHMARK(BM_AssignPartsProduct<float, Isometry, kRight>);
BENCHMARK(BM_AssignPartsProduct<float, Affine, kLeft>);
BENCHMARK(BM_AssignPartsProduct<float, Affine, kRight>);
BENCHMARK(BM_AssignPartsProduct<double, Isometry, kLeft>);
BENCHMARK(BM_AssignPartsProduct<double, Isometry, kRight>);
BENCHMARK(BM_AssignPartsProduct<double, Affine, kLeft>);
BENCHMARK(BM_AssignPartsProduct<double, Affine, kRight>);
BENCHMARK(BM_ComposeProduct<float>);
BENCHMARK(BM_ComposeProduct<double>);
