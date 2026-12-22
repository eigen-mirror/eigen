// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "guard_page_buffer.h"

#if defined(__GNUC__) && __GNUC__ >= 6
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif

// ploadquad reads ceil(Size / 4) scalars.
template <typename Scalar, typename Packet, int Size = internal::unpacket_traits<Packet>::size>
void loadquad_boundary() {
  constexpr int Count = (Size + 3) / 4;
  const test::GuardPageBuffer buffer(Count * sizeof(Scalar));
  Scalar* const data = buffer.place_at_end<Scalar>(Count);
  for (Index i = 0; i < Count; ++i) data[i] = Scalar(i + 1);
  Scalar actual[Size];
  internal::pstoreu(actual, internal::ploadquad<Packet>(data));
  for (Index i = 0; i < Size; ++i) {
    const Index source = i / 4;
    VERIFY_IS_EQUAL(actual[i], Scalar(source + 1));
  }
}

template <typename Scalar, typename Packet = typename internal::packet_traits<Scalar>::type,
          int Size = internal::unpacket_traits<Packet>::size>
void loaddup_boundary() {
  constexpr int Count = (Size + 1) / 2;
  const test::GuardPageBuffer buffer(Count * sizeof(Scalar));
  Scalar* const data = buffer.place_at_end<Scalar>(Count);
  for (Index i = 0; i < Count; ++i) data[i] = Scalar(i + 1);
  Scalar actual[Size];
  internal::pstoreu(actual, internal::ploaddup<Packet>(data));
  for (Index i = 0; i < Size; ++i) {
    const Index source = i / 2;
    VERIFY_IS_EQUAL(actual[i], Scalar(source + 1));
  }
}

template <typename Scalar, typename Packet>
void loaddup_loadquad_boundary() {
  loaddup_boundary<Scalar, Packet>();
  loadquad_boundary<Scalar, Packet>();
}

template <typename Packet, int Stride, int Count>
void complex_float_access_at(std::complex<float>* data) {
  using Scalar = std::complex<float>;
  constexpr int Size = internal::unpacket_traits<Packet>::size;
  for (int i = 0; i < Count; ++i) data[i] = Scalar(float(i + 1), float(-2 * (i + 1)));

  Scalar actual[Size];
  internal::pstoreu(actual, internal::ploaddup<Packet>(data));
  for (int i = 0; i < Size; ++i) VERIFY_IS_EQUAL(actual[i], data[i / 2]);
  internal::pstoreu(actual, internal::ploadquad<Packet>(data));
  for (int i = 0; i < Size; ++i) VERIFY_IS_EQUAL(actual[i], data[i / 4]);
  const Index strides[] = {Stride, -Stride};
  for (const Index stride : strides) {
    const Index first = stride > 0 ? 0 : Count - 1;
    internal::pstoreu(actual, internal::pgather<Scalar, Packet>(data + first, stride));
    for (int i = 0; i < Size; ++i) VERIFY_IS_EQUAL(actual[i], data[first + i * stride]);
  }

  Scalar values[Size];
  for (int i = 0; i < Size; ++i) values[i] = Scalar(float(-i - 1), float(3 * (i + 1)));
  for (const Index stride : strides) {
    const Index first = stride > 0 ? 0 : Count - 1;
    for (int i = 0; i < Count; ++i) data[i] = Scalar(0);
    internal::pscatter<Scalar, Packet>(data + first, internal::ploadu<Packet>(values), stride);
    for (Index i = 0; i < Count; ++i) {
      VERIFY_IS_EQUAL(data[i], (i - first) % stride == 0 ? values[(i - first) / stride] : Scalar(0));
    }
  }
}

// std::complex<float> needs only 4-byte alignment, so its packet loads, gathers and scatters must not assume 8.
template <typename Packet>
void complex_float_access() {
  constexpr int Stride = 3;
  constexpr int Count = Stride * (internal::unpacket_traits<Packet>::size - 1) + 1;
  struct alignas(16) Storage {
    float pad;
    std::complex<float> data[Count];
  } misaligned;
  VERIFY_IS_EQUAL(reinterpret_cast<std::uintptr_t>(misaligned.data) % 8, std::uintptr_t(4));
  complex_float_access_at<Packet, Stride, Count>(misaligned.data);
  EIGEN_ALIGN_MAX std::complex<float> aligned[Count];
  complex_float_access_at<Packet, Stride, Count>(aligned);
}

template <typename Scalar>
void loaddup_packet_boundaries() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  using Half = typename internal::unpacket_traits<Packet>::half;
  using Quarter = typename internal::unpacket_traits<Half>::half;
  loaddup_boundary<Scalar, Packet>();
  EIGEN_IF_CONSTEXPR ((!internal::is_same<Packet, Half>::value)) {
    loaddup_boundary<Scalar, Half>();
  }
  EIGEN_IF_CONSTEXPR ((!internal::is_same<Half, Quarter>::value)) {
    loaddup_boundary<Scalar, Quarter>();
  }
}

template <typename Real, int Rows, int Cols, int Order>
void mixed_product_loaddup_boundary() {
  using Complex = std::complex<Real>;
  using MatrixType = Matrix<Real, Rows, Cols, Order>;
  const test::GuardPageBuffer buffer(Rows * Cols * sizeof(Real));
  Map<MatrixType, Unaligned> lhs(buffer.place_at_end<Real>(Rows * Cols));
  for (Index j = 0; j < Cols; ++j)
    for (Index i = 0; i < Rows; ++i) lhs(i, j) = Real(i + j + 1);
  Matrix<Complex, Cols, 1> rhs;
  for (Index j = 0; j < Cols; ++j) rhs(j) = Complex(Real(j + 1), Real(1 - j));
  const Matrix<Complex, Rows, 1> actual = lhs * rhs;
  const Matrix<Complex, Rows, 1> lazy = lhs.lazyProduct(rhs);
  for (Index i = 0; i < Rows; ++i) {
    Complex expected(0);
    for (Index j = 0; j < Cols; ++j) expected += lhs(i, j) * rhs(j);
    VERIFY_IS_APPROX(actual(i), expected);
    VERIFY_IS_APPROX(lazy(i), expected);
  }
}

template <typename Real>
void mixed_product_loaddup_boundaries() {
  mixed_product_loaddup_boundary<Real, 2, 2, ColMajor>();
  mixed_product_loaddup_boundary<Real, 2, 2, RowMajor>();
  mixed_product_loaddup_boundary<Real, 8, 17, ColMajor>();
  mixed_product_loaddup_boundary<Real, 8, 17, RowMajor>();
}

EIGEN_DECLARE_TEST(packetmath_loaddup) {
  CALL_SUBTEST_1(loaddup_packet_boundaries<float>());
  CALL_SUBTEST_2(loaddup_packet_boundaries<double>());
  CALL_SUBTEST_3(loaddup_packet_boundaries<int>());
  CALL_SUBTEST_1(mixed_product_loaddup_boundaries<float>());
  CALL_SUBTEST_2(mixed_product_loaddup_boundaries<double>());
#if defined(EIGEN_VECTORIZE_ZVECTOR)
  CALL_SUBTEST_1(loaddup_boundary<std::complex<float>>());
#endif
#if defined(EIGEN_VECTORIZE_LSX) || defined(EIGEN_VECTORIZE_ALTIVEC)
  CALL_SUBTEST_3(loaddup_boundary<numext::int8_t>());
  CALL_SUBTEST_3(loaddup_boundary<numext::uint8_t>());
  CALL_SUBTEST_3(loaddup_boundary<numext::int16_t>());
  CALL_SUBTEST_3(loaddup_boundary<numext::uint16_t>());
#if defined(EIGEN_VECTORIZE_LSX)
  CALL_SUBTEST_3(loaddup_boundary<numext::uint32_t>());
#endif
#if defined(EIGEN_VECTORIZE_ALTIVEC)
  CALL_SUBTEST_3(loaddup_boundary<bfloat16>());
#endif
#endif
#if defined(EIGEN_VECTORIZE_RVV10)
  // Explicit LMULs cover half packets even when the default packet uses a larger register group.
#define EIGEN_TEST_RVV_DUP(Scalar, Packet) loaddup_loadquad_boundary<Scalar, internal::Packet>()
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(float, Packet1Xf)));
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(float, Packet2Xf)));
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(float, Packet4Xf)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(double, Packet1Xd)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(double, Packet2Xd)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(double, Packet4Xd)));
#if EIGEN_RISCV64_DEFAULT_LMUL == 1  // the RVV complex packets exist only for the LMUL 1 default
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(std::complex<float>, Packet1Xcf)));
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(std::complex<float>, Packet2Xcf)));
  CALL_SUBTEST_1((EIGEN_TEST_RVV_DUP(std::complex<float>, Packet4Xcf)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(std::complex<double>, Packet1Xcd)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(std::complex<double>, Packet2Xcd)));
  CALL_SUBTEST_2((EIGEN_TEST_RVV_DUP(std::complex<double>, Packet4Xcd)));
  CALL_SUBTEST_1((complex_float_access<internal::Packet1Xcf>()));
  CALL_SUBTEST_1((complex_float_access<internal::Packet2Xcf>()));
  CALL_SUBTEST_1((complex_float_access<internal::Packet4Xcf>()));
#endif
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int32_t, Packet1Xi)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int32_t, Packet2Xi)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int32_t, Packet4Xi)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int64_t, Packet1Xl)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int64_t, Packet2Xl)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int64_t, Packet4Xl)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int16_t, Packet1Xs)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(numext::int16_t, Packet2Xs)));
#if defined(EIGEN_VECTORIZE_RVV10FP16)
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(half, Packet1Xh)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(half, Packet2Xh)));
#endif
#if defined(EIGEN_VECTORIZE_RVV10BF16)
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(bfloat16, Packet1Xbf)));
  CALL_SUBTEST_3((EIGEN_TEST_RVV_DUP(bfloat16, Packet2Xbf)));
#endif
#undef EIGEN_TEST_RVV_DUP
#endif
}
