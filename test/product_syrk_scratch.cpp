// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The rank-update kernel (tribb_kernel) evaluates each diagonal block into a scratch buffer, of which it initializes
// only the part it reads back: it zeroes that part for a product kernel that accumulates, and leaves it to one that
// assigns its result. With the buffer starting as NaN, a coefficient read without having been written is a NaN in the
// first block of a call and the previous block's value in the later ones.
#define EIGEN_INITIALIZE_MATRICES_BY_NAN
#include "main.h"
#include "product_test_helpers.h"

template <typename Scalar, int UpLo>
void rank_update_scratch(Index n, Index k) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  constexpr int kOther = UpLo == Lower ? StrictlyUpper : StrictlyLower;
  const Mat a = Mat::Random(n, k), b = Mat::Random(n, k), c0 = Mat::Random(n, n);
  const Mat untouched = c0.template triangularView<kOther>();

  // The references are coefficient-based products, which do not go through the blocked kernels.
  {
    const Scalar alpha = internal::random<Scalar>();
    Mat c = c0;
    c.template triangularView<UpLo>() += alpha * a * b.adjoint();
    Mat expected = c0;
    expected.template triangularView<UpLo>() =
        Mat(c0 + alpha * a.lazyProduct(b.adjoint())).template triangularView<UpLo>();
    VERIFY(verifyProductUpdateCoeffwise(c, expected, alpha, a, b.adjoint(), c0));
    VERIFY(bitwise_equal(Mat(c.template triangularView<kOther>()), untouched));
  }
  {
    const Scalar alpha = Scalar(internal::random<RealScalar>());
    Mat c = c0;
    c.template selfadjointView<UpLo>().rankUpdate(a, alpha);
    Mat expected = c0;
    expected.template triangularView<UpLo>() =
        Mat(c0 + alpha * a.lazyProduct(a.adjoint())).template triangularView<UpLo>();
    VERIFY(verifyProductUpdateCoeffwise(c, expected, alpha, a, a.adjoint(), c0));
    VERIFY(bitwise_equal(Mat(c.template triangularView<kOther>()), untouched));
  }
}

// half's product kernel only accumulates, on every backend, so that this reaches the zeroed-buffer branch where the
// kernels of the built-in types assign. Integer operands keep every partial sum below 2048, where half is exact.
template <int UpLo>
void rank_update_scratch_accumulating(Index n, Index k) {
  using Mat = Matrix<half, Dynamic, Dynamic>;
  constexpr int kOther = UpLo == Lower ? StrictlyUpper : StrictlyLower;
  const auto small_integer = []() { return half(float(internal::random<int>(-2, 2))); };
  const Mat a = Mat::NullaryExpr(n, k, small_integer), b = Mat::NullaryExpr(n, k, small_integer),
            c0 = Mat::NullaryExpr(n, n, small_integer);
  Mat expected = c0;
  expected.template triangularView<UpLo>() = Mat(c0 + a.lazyProduct(b.transpose())).template triangularView<UpLo>();
  Mat c = c0;
  c.template triangularView<UpLo>() += a * b.transpose();
  VERIFY_IS_CWISE_EQUAL(c, expected);
  VERIFY(bitwise_equal(Mat(c.template triangularView<kOther>()), Mat(c0.template triangularView<kOther>())));
}

// Sizes below, at and above the scratch buffer's dimension, with and without a remainder; that dimension was at most
// 48 (float with AVX-512) for the NEON, SME, AVX2 and AVX-512 kernels. Depths with and without a remainder of the
// kernels' unrolled depth loops.
template <typename Update>
void rank_update_scratch_sizes(Update update) {
  for (Index k : {1, 7, 34}) {
    for (Index n = 1; n <= 50; ++n) update(n, k);
    for (Index n : {63, 64, 65, 95, 96, 97, 100}) update(n, k);
  }
}

template <typename Scalar>
void rank_update_scratch_sizes() {
  rank_update_scratch_sizes([](Index n, Index k) {
    rank_update_scratch<Scalar, Lower>(n, k);
    rank_update_scratch<Scalar, Upper>(n, k);
  });
}

EIGEN_DECLARE_TEST(product_syrk_scratch) {
  CALL_SUBTEST(rank_update_scratch_sizes<float>());
  CALL_SUBTEST(rank_update_scratch_sizes<double>());
  CALL_SUBTEST(rank_update_scratch_sizes<std::complex<float>>());
  CALL_SUBTEST(rank_update_scratch_sizes<std::complex<double>>());

  STATIC_CHECK(internal::gebp_overwritable_scalar<float>::value);
  STATIC_CHECK(!internal::gebp_overwritable_scalar<half>::value);
  CALL_SUBTEST(rank_update_scratch_sizes([](Index n, Index k) {
    rank_update_scratch_accumulating<Lower>(n, k);
    rank_update_scratch_accumulating<Upper>(n, k);
  }));
}
