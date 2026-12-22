// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Expressions on fixed 3-vectors of std::complex<float>, which vectorize as one 2-lane packet and one scalar like a
// Vector3d. As in bench_vector3, each runs on stored operands and as a chain in which every result is the next operand.

#include <benchmark/benchmark.h>
#include <complex>
#include <cstdlib>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

namespace {

constexpr int kBatch = 64;

template <typename Scalar>
struct Operands {
  using Vector = Matrix<Scalar, 3, 1>;
  Vector a[kBatch], b[kBatch], c[kBatch];
  Matrix<Scalar, 3, 3> R[kBatch];
  Scalar s[kBatch];

  // Unit b, c and s and unitary R keep every chain bounded and away from the subnormal range.
  Operands() {
    std::srand(42);
    for (int i = 0; i < kBatch; ++i) {
      a[i] = Vector::Random();
      b[i] = Vector::Random().normalized();
      c[i] = Vector::Random().normalized();
      const Vector phases = Vector::Random().cwiseSign();
      R[i] = Quaternionf::UnitRandom().toRotationMatrix().template cast<Scalar>() * phases.asDiagonal();
      s[i] = phases[0];
    }
  }
};

// The references are written in scalars on plain arrays, so no Eigen traversal is involved.
struct Scale {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.s[i] * x;
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    for (int k = 0; k < 3; ++k) y[k] = in.s[i] * x[k];
  }
};

struct ScaledSum {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return x + in.s[i] * in.b[i] - in.c[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    for (int k = 0; k < 3; ++k) y[k] = x[k] + in.s[i] * in.b[i].coeff(k) - in.c[i].coeff(k);
  }
};

struct CrossAdd {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.b[i].cross(x) + in.c[i];
  }
  // cross() conjugates its result, so that it is orthogonal to both operands.
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    const Scalar* b = in.b[i].data();
    for (int k = 0; k < 3; ++k) {
      const int m = (k + 1) % 3, n = (k + 2) % 3;
      y[k] = numext::conj(Scalar(b[m] * x[n] - b[n] * x[m])) + in.c[i].coeff(k);
    }
  }
};

struct MatVecAdd {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.R[i] * x + in.b[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    for (int k = 0; k < 3; ++k) {
      y[k] = in.b[i].coeff(k);
      for (int j = 0; j < 3; ++j) y[k] += in.R[i].coeff(k, j) * x[j];
    }
  }
};

struct MatAdjointVecSub {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.R[i].adjoint() * (x - in.b[i]);
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    for (int k = 0; k < 3; ++k) {
      y[k] = Scalar(0);
      for (int j = 0; j < 3; ++j) y[k] += numext::conj(in.R[i].coeff(j, k)) * (x[j] - in.b[i].coeff(j));
    }
  }
};

struct DotScale {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE Vector3<Scalar> run(const Operands<Scalar>& in, int i, const Vector3<Scalar>& x) {
    return in.b[i] * in.c[i].dot(x) + in.c[i];
  }
  template <typename Scalar>
  static void reference(const Operands<Scalar>& in, int i, const Scalar* x, Scalar* y) {
    Scalar d(0);
    for (int k = 0; k < 3; ++k) d += numext::conj(in.c[i].coeff(k)) * x[k];
    for (int k = 0; k < 3; ++k) y[k] = in.b[i].coeff(k) * d + in.c[i].coeff(k);
  }
};

template <typename Op, typename Scalar>
bool matchesReference(const Operands<Scalar>& in) {
  using Real = typename NumTraits<Scalar>::Real;
  const Real tolerance = Real(64) * NumTraits<Real>::epsilon();
  for (int i = 0; i < kBatch; ++i) {
    const Vector3<Scalar> y = Op::run(in, i, in.a[i]);
    Vector3<Scalar> expected;
    Op::reference(in, i, in.a[i].data(), expected.data());
    if (!((y - expected).cwiseAbs().maxCoeff() <= tolerance * (Real(1) + expected.cwiseAbs().maxCoeff()))) return false;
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

#define EIGEN_BENCH_VECTOR3_COMPLEX(OP)                        \
  BENCHMARK_TEMPLATE(BM_Independent, OP, std::complex<float>); \
  BENCHMARK_TEMPLATE(BM_Chain, OP, std::complex<float>)

EIGEN_BENCH_VECTOR3_COMPLEX(Scale);
EIGEN_BENCH_VECTOR3_COMPLEX(ScaledSum);
EIGEN_BENCH_VECTOR3_COMPLEX(CrossAdd);
EIGEN_BENCH_VECTOR3_COMPLEX(MatVecAdd);
EIGEN_BENCH_VECTOR3_COMPLEX(MatAdjointVecSub);
EIGEN_BENCH_VECTOR3_COMPLEX(DotScale);

}  // namespace
