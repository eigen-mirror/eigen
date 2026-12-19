// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// With a 32-bit Index, kernels form offsets i * stride in Index, and size() and outerStride() are Index products. A
// strided view must therefore be rejected when the offset of its last coefficient, its size, or a stride (the derived
// outer stride included) is not an Index, instead of wrapping below the buffer. The views below point into small
// buffers and are never dereferenced: only the construction is under test. The checks exist only where Index is
// narrower than std::ptrdiff_t.

#undef EIGEN_DEFAULT_DENSE_INDEX_TYPE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#include "main.h"
#include "exception_test_helpers.h"

#include <complex>

static_assert(std::is_same<Index, int>::value, "this test needs a 32-bit Index");

// The storage order is spelled out, since EIGEN_DEFAULT_TO_ROW_MAJOR changes what MatrixXf means.
using ColMajorMatrixXf = Matrix<float, Dynamic, Dynamic, ColMajor>;
using ColMajorMatrixXcf = Matrix<std::complex<float>, Dynamic, Dynamic, ColMajor>;

template <typename F>
void verify_rejected(F f) {
  VERIFY(throws_bad_alloc(f) && "an unrepresentable stride offset was accepted");
}

template <typename F>
void verify_accepted(F f) {
  VERIFY(!throws_bad_alloc(f) && "a representable stride offset was rejected");
}

void test_map() {
  float buffer[16] = {};
  float* p = buffer;
  const Index kMax = NumTraits<Index>::highest();

  // The last coefficient of a vector sits at (n - 1) * stride, and its derived outer stride is n * stride.
  using StridedVector = Map<VectorXf, 0, InnerStride<>>;
  verify_rejected([&] { StridedVector v(p, 4, InnerStride<>(Index(1) << 30)); });
  verify_rejected([&] { StridedVector v(p, 4, InnerStride<>(-(Index(1) << 30))); });
  verify_rejected([&] { StridedVector v(p, 3, InnerStride<>(Index(1) << 30)); });
  // The offset 2^30 is an Index, but the derived outer stride 2^31 is not.
  verify_rejected([&] { StridedVector v(p, 2, InnerStride<>(Index(1) << 30)); });
  verify_accepted([&] { StridedVector v(p, 2, InnerStride<>(kMax / 2)); });
  verify_rejected([&] { StridedVector v(p, 2, InnerStride<>(kMax / 2 + 1)); });
  verify_accepted([&] { StridedVector v(p, 1, InnerStride<>(kMax)); });
  verify_accepted([&] { StridedVector v(p, 0, InnerStride<>(kMax)); });

  // Outer strides, both storage orders: (rows - 1) * rowStride + (cols - 1) * colStride.
  using ColMajorOuter = Map<ColMajorMatrixXf, 0, OuterStride<>>;
  using RowMajorOuter = Map<Matrix<float, Dynamic, Dynamic, RowMajor>, 0, OuterStride<>>;
  verify_rejected([&] { ColMajorOuter m(p, 2, 3, OuterStride<>(Index(1) << 30)); });
  verify_rejected([&] { RowMajorOuter m(p, 3, 2, OuterStride<>(Index(1) << 30)); });
  verify_accepted([&] { ColMajorOuter m(p, 2, 3, OuterStride<>((Index(1) << 30) - 1)); });
  verify_accepted([&] { RowMajorOuter m(p, 3, 2, OuterStride<>((Index(1) << 30) - 1)); });
  verify_rejected([&] { ColMajorOuter m(p, 2, 3, OuterStride<>((Index(1) << 30) + 1)); });
  verify_rejected([&] { ColMajorOuter m(p, 2, 2, OuterStride<>(kMax)); });
  verify_accepted([&] { ColMajorOuter m(p, 1, 2, OuterStride<>(kMax)); });
  verify_accepted([&] { ColMajorOuter m(p, 2, 1, OuterStride<>(kMax)); });

  // Both strides at once.
  using Both = Map<ColMajorMatrixXf, 0, Stride<Dynamic, Dynamic>>;
  verify_rejected([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(Index(1) << 30, Index(1) << 30)); });
  verify_accepted([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(Index(1) << 29, Index(1) << 29)); });

  // Strides of opposite signs: the offsets i * inner + j * outer range over [(cols - 1) * outer, (rows - 1) * inner]
  // for outer < 0 < inner, so the two spans are bounded separately and not through their sum.
  verify_accepted([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(-1000000000, 1500000000)); });
  verify_accepted([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(1500000000, -1000000000)); });
  verify_accepted([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(-kMax, kMax)); });
  verify_rejected([&] { Both m(p, 3, 2, Stride<Dynamic, Dynamic>(-(Index(1) << 30), Index(1) << 30)); });
  verify_rejected([&] { Both m(p, 2, 3, Stride<Dynamic, Dynamic>(-(Index(1) << 30), Index(1) << 30)); });
  Both mixed(p, 2, 2, Stride<Dynamic, Dynamic>(-1000000000, 1500000000));
  VERIFY_IS_EQUAL(mixed.innerStride(), Index(1500000000));
  VERIFY_IS_EQUAL(mixed.outerStride(), Index(-1000000000));
  VERIFY_IS_EQUAL(mixed.diagonal().innerStride(), Index(500000000));

  // A Map with only an inner stride has the derived outer stride rows * innerStride, which outerStride() returns
  // and every evaluation reads, even when the Map has a single column.
  using InnerOnly = Map<ColMajorMatrixXf, 0, InnerStride<>>;
  verify_rejected([&] { InnerOnly m(p, 2, 2, InnerStride<>(Index(1) << 30)); });
  verify_accepted([&] { InnerOnly m(p, 2, 2, InnerStride<>(Index(1) << 29)); });
  verify_rejected([&] { InnerOnly m(p, 2, 1, InnerStride<>(kMax)); });
  verify_accepted([&] { InnerOnly m(p, 1, 1, InnerStride<>(kMax)); });
  // The check itself must not overflow: the derived outer stride is 2^40 and the offset would be 2^65 - 2^40.
  verify_rejected([&] { InnerOnly m(p, Index(1) << 20, Index(1) << 25, InnerStride<>(Index(1) << 20)); });

  // Fixed sizes take the strides from the Stride argument.
  using Fixed = Map<Matrix<float, 2, 2, ColMajor>, 0, OuterStride<>>;
  verify_rejected([&] { Fixed m(p, OuterStride<>(kMax)); });
  verify_accepted([&] { Fixed m(p, OuterStride<>(kMax - 1)); });

  // The number of coefficients is an Index, even though every offset is. Without strides, rows * cols is the
  // largest offset plus one.
  verify_rejected([&] { Map<ColMajorMatrixXf> m(p, Index(1) << 16, Index(1) << 15); });
  verify_accepted([&] { Map<ColMajorMatrixXf> m(p, Index(1) << 16, (Index(1) << 15) - 1); });
  verify_rejected([&] { Map<Matrix<float, Dynamic, Dynamic, RowMajor>> m(p, Index(1) << 15, Index(1) << 16); });

  // The accepted views address what they promise.
  StridedVector v(p, 2, InnerStride<>(kMax / 2));
  VERIFY_IS_EQUAL(v.innerStride(), kMax / 2);
  VERIFY_IS_EQUAL(v.outerStride(), kMax - 1);
  VERIFY_IS_EQUAL(v.size(), 2);
  Map<ColMajorMatrixXf, 0, OuterStride<>> m(p, 2, 3, OuterStride<>((Index(1) << 30) - 1));
  VERIFY_IS_EQUAL(std::uintptr_t(&m.coeffRef(1, 2)) - std::uintptr_t(p),
                  std::uintptr_t(1 + 2 * ((std::uintptr_t(1) << 30) - 1)) * sizeof(float));
}

void test_derived_views() {
  float buffer[16] = {};
  float* p = buffer;

  // A reshape of a strided Map has outer stride rows * innerStride.
  Map<VectorXf, 0, InnerStride<>> v(p, 4, InnerStride<>(Index(1) << 28));
  auto reshaped = v.reshaped(2, 2);
  VERIFY_IS_EQUAL(reshaped.outerStride(), Index(1) << 29);
  VERIFY_IS_EQUAL(std::uintptr_t(&reshaped.coeffRef(0, 1)) - std::uintptr_t(p),
                  (std::uintptr_t(1) << 29) * sizeof(float));
  // Four coefficients at stride 2^30 would reshape to an outer stride of 2^31, and their last offset is 3 * 2^30. The
  // Map is rejected when it is constructed, so no reshape of it exists.
  verify_rejected([&] { Map<VectorXf, 0, InnerStride<>> w(p, 4, InnerStride<>(Index(1) << 30)); });

  // The diagonal and the blocks of a valid Map stay within its extent.
  Map<ColMajorMatrixXf, 0, OuterStride<>> m(p, 2, 2, OuterStride<>((Index(1) << 30) - 1));
  VERIFY_IS_EQUAL(m.diagonal().innerStride(), Index(1) << 30);
  VERIFY_IS_EQUAL(std::uintptr_t(&m.col(1).coeffRef(1)) - std::uintptr_t(p), (std::uintptr_t(1) << 30) * sizeof(float));

  // The stride of a diagonal is the sum of the two strides. With a single diagonal coefficient no offset of the Map
  // bounds that sum.
  const Index kMax = NumTraits<Index>::highest();
  using Strided = Stride<Dynamic, Dynamic>;
  Map<ColMajorMatrixXf, 0, Strided> single(p, 1, 1, Strided(kMax, 1));
  Map<ColMajorMatrixXf, 0, Strided> singleFits(p, 1, 1, Strided(kMax - 1, 1));
  verify_rejected([&] {
    auto d = single.diagonal();
    EIGEN_UNUSED_VARIABLE(d);
  });
  verify_rejected([&] {
    auto d = single.diagonal(0);
    EIGEN_UNUSED_VARIABLE(d);
  });
  VERIFY_IS_EQUAL(singleFits.diagonal().innerStride(), kMax);

  // Likewise the outer stride of a reshape to a single inner vector, rows * innerStride, which the evaluator reads,
  // and the stride of an indexed view with a single index, increment * stride.
  Map<VectorXf, 0, Strided> spaced(p, 4, Strided(1, Index(1) << 29));
  verify_rejected([&] {
    auto r = spaced.reshaped(4, 1);
    EIGEN_UNUSED_VARIABLE(r);
  });
  VERIFY_IS_EQUAL(spaced.reshaped(2, 2).outerStride(), Index(1) << 30);
  Map<VectorXf, 0, InnerStride<>> fourApart(p, 2, InnerStride<>(4));
  verify_rejected([&] {
    auto x = fourApart(seqN(0, 1, Index(1) << 30));
    EIGEN_UNUSED_VARIABLE(x);
  });
  VERIFY_IS_EQUAL(fourApart(seqN(0, 1, Index(1) << 28)).innerStride(), Index(1) << 30);
}

void test_ref() {
  float buffer[16] = {};
  float* p = buffer;
  const Index kMax = NumTraits<Index>::highest();
  using Strided = Stride<Dynamic, Dynamic>;
  using StridedMap = Map<ColMajorMatrixXf, 0, Strided>;

  // A Ref of a single inner vector derives its outer stride, size * innerStride. Here the last offset, 3 * 2^29, is
  // an Index, but the derived stride 3 * 2^30 is not: formed in Index it wraps to -2^30 and passes for a stride.
  const Index wide = 3 * (Index(1) << 29);
  StridedMap column(p, 2, 1, Strided(1, wide));
  verify_rejected([&] { Ref<ColMajorMatrixXf, 0, Strided> r(column); });
  verify_rejected([&] { Ref<const ColMajorMatrixXf, 0, Strided> r(column); });
  StridedMap columnFits(p, 2, 1, Strided(1, kMax / 2));
  Ref<ColMajorMatrixXf, 0, Strided> fits(columnFits);
  VERIFY_IS_EQUAL(fits.innerStride(), kMax / 2);
  VERIFY_IS_EQUAL(fits.outerStride(), kMax - 1);

  // A Ref with a default outer stride binds only where the outer stride is rows * innerStride. That product is
  // 3 * 2^30 here and must not wrap to the -2^30 the Map has.
  StridedMap wrapped(p, 2, 2, Strided(-(Index(1) << 30), wide));
  VERIFY_RAISES_ASSERT((Ref<ColMajorMatrixXf, 0, InnerStride<>>(wrapped)));
}

void test_complex_views() {
  std::complex<float> buffer[4] = {};
  std::complex<float>* p = buffer;
  using StridedComplex = Map<VectorXcf, 0, InnerStride<>>;

  // real() and imag() address floats, so their strides are twice the complex strides. The accessors must form
  // them without an intermediate product of the stride and the size of a complex coefficient: 2^28 * 8 overflows.
  StridedComplex ok(p, 2, InnerStride<>(Index(1) << 28));
  VERIFY_IS_EQUAL(ok.real().innerStride(), Index(1) << 29);
  VERIFY_IS_EQUAL(ok.imag().innerStride(), Index(1) << 29);
  VERIFY_IS_EQUAL(ok.real().outerStride(), Index(1) << 30);
  std::complex<double> doubleBuffer[4] = {};
  Map<Matrix<std::complex<double>, Dynamic, 1>, 0, InnerStride<>> okDouble(doubleBuffer, 2,
                                                                           InnerStride<>(Index(1) << 27));
  VERIFY_IS_EQUAL(okDouble.real().innerStride(), Index(1) << 28);
  VERIFY_IS_EQUAL(okDouble.imag().outerStride(), Index(1) << 29);
  // The derived outer stride of real() is 2^31 here, although the inner stride and the last offset are 2^30.
  StridedComplex wideOuter(p, 2, InnerStride<>(Index(1) << 29));
  verify_rejected([&] {
    auto r = wideOuter.real();
    EIGEN_UNUSED_VARIABLE(r);
  });
  StridedComplex big(p, 3, InnerStride<>((Index(1) << 29) + 1));
  verify_rejected([&] {
    auto r = big.real();
    EIGEN_UNUSED_VARIABLE(r);
  });
  verify_rejected([&] {
    auto r = big.imag();
    EIGEN_UNUSED_VARIABLE(r);
  });
  // With 2^30 complex coefficients the last imaginary part is at offset 2 * (2^30 - 1) + 1 = 2^31 - 1, the largest
  // Index. One more coefficient is out of range.
  const Index maxSize = Index(1) << 30;
  const Index tooBig = maxSize + 1;
  // The const real() and imag() are evaluated by a gather of m_data[2 * index + part].
  const Map<const VectorXcf> fine(p, maxSize);
  const Map<const VectorXcf> large(p, tooBig);
  // The types are named here because MSVC 14.29 crashes (C1001) on decltype(fine.real()) as a template argument
  // inside the lambdas.
  using ConstRealXpr = decltype(fine.real());
  using ConstImagXpr = decltype(fine.imag());
  verify_accepted([&] { internal::evaluator<ConstRealXpr> e(fine.real()); });
  verify_accepted([&] { internal::evaluator<ConstImagXpr> e(fine.imag()); });
  verify_rejected([&] { internal::evaluator<ConstRealXpr> e(large.real()); });
  verify_rejected([&] { internal::evaluator<ConstImagXpr> e(large.imag()); });

  // A view of a member whose size does not divide the size of the coefficient: the stride is still exact where it
  // is whole, and it is formed without the product 2^29 * 3.
  struct Pair {
    char first, second;
  };
  struct Pixel {
    Pair pair;
    char extra;
  };
  static_assert(sizeof(Pixel) == 3 && sizeof(Pair) == 2, "this case needs a size ratio of 3 / 2");
  Pixel pixelBuffer[2] = {};
  using PixelVector = Matrix<Pixel, Dynamic, 1>;
  Map<PixelVector, 0, InnerStride<>> pixels(pixelBuffer, 2, InnerStride<>(Index(1) << 29));
  auto pairs = pixels.unaryViewExpr([](Pixel& pixel) -> Pair& { return pixel.pair; });
  VERIFY_IS_EQUAL(pairs.innerStride(), 3 * (Index(1) << 28));
  // (2^31 - 1) * 3 / 2 is not an Index.
  Map<PixelVector, 0, InnerStride<>> widePixels(pixelBuffer, 1, InnerStride<>(NumTraits<Index>::highest()));
  verify_rejected([&] {
    auto r = widePixels.unaryViewExpr([](Pixel& pixel) -> Pair& { return pixel.pair; });
    EIGEN_UNUSED_VARIABLE(r);
  });

  // realView() doubles the inner dimension, and 2^31 does not fit.
  Map<VectorXcf> fineMutable(p, maxSize - 1);
  Map<VectorXcf> largeMutable(p, maxSize);
  verify_accepted([&] {
    auto r = fineMutable.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
  verify_rejected([&] {
    auto r = largeMutable.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });

  // The largest offset of a realView() of a matrix is an Index, but its size 2^31 is not.
  Map<ColMajorMatrixXcf> squareMatrix(p, Index(1) << 15, Index(1) << 15);
  Map<ColMajorMatrixXcf> almostSquare(p, Index(1) << 15, (Index(1) << 15) - 1);
  verify_rejected([&] {
    auto r = squareMatrix.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
  verify_accepted([&] {
    auto r = almostSquare.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });

  // The same without direct access, which a realView() of a Map with a runtime inner stride does not have. Zero
  // strides repeat one coefficient, so 2^30 coefficients are a valid Map.
  using Strided = Stride<Dynamic, Dynamic>;
  using StridedComplexMatrix = Map<ColMajorMatrixXcf, 0, Strided>;
  StridedComplexMatrix repeated(p, Index(1) << 15, Index(1) << 15, Strided(0, 0));
  StridedComplexMatrix repeatedFits(p, Index(1) << 15, (Index(1) << 15) - 1, Strided(0, 0));
  verify_rejected([&] {
    auto r = repeated.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
  VERIFY_IS_EQUAL(repeatedFits.realView().size(), NumTraits<Index>::highest() - (Index(1) << 16) + 1);
  // outerStride() doubles the outer stride there too, although nothing addresses coefficients with it.
  StridedComplexMatrix wideOuterStride(p, 1, 1, Strided(Index(1) << 30, 2));
  StridedComplexMatrix fitsOuterStride(p, 1, 3, Strided((Index(1) << 30) - 1, 2));
  verify_rejected([&] {
    auto r = wideOuterStride.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
  VERIFY_IS_EQUAL(fitsOuterStride.realView().outerStride(), NumTraits<Index>::highest() - 1);
}

EIGEN_DECLARE_TEST(stride_extent_overflow) {
  // Where Index is as wide as std::ptrdiff_t, as on 32-bit targets, the checks compile away.
  if (!internal::index_narrower_than_ptrdiff) return;
  CALL_SUBTEST_1(test_map());
  CALL_SUBTEST_2(test_derived_views());
  CALL_SUBTEST_3(test_complex_views());
  CALL_SUBTEST_4(test_ref());
}
