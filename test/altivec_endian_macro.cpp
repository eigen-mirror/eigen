// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// BSD system headers define _BIG_ENDIAN for both byte orders, as a value to compare _BYTE_ORDER with. Define it the
// same way where no header does, so that the AltiVec backend is tested not to read it as the target's byte order.
#if defined(__powerpc__) && !defined(_BIG_ENDIAN)
#define _BIG_ENDIAN 4321  // NOLINT(bugprone-reserved-identifier): as BSD system headers define it.
#endif
#include "main.h"

// All values are small integers, so every result below is exact, in bfloat16 too.
template <typename Scalar>
Scalar small_value(Index i, std::false_type) {
  return Scalar(float(i % 3));
}

template <typename Scalar>
Scalar small_value(Index i, std::true_type) {
  using Real = typename NumTraits<Scalar>::Real;
  return Scalar(Real(i % 3), Real(i % 2) - Real(1));
}

template <typename Scalar>
Scalar small_value(Index i) {
  return small_value<Scalar>(i, internal::bool_constant<NumTraits<Scalar>::IsComplex != 0>());
}

// The AltiVec backend shifts by the offset only when it targets POWER9 or newer.
template <typename Scalar>
void partial_load_store() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  constexpr int Size = internal::packet_traits<Scalar>::size;
  EIGEN_ALIGN_MAX Scalar in[Size];
  EIGEN_ALIGN_MAX Scalar out[Size];
  for (Index i = 0; i < Size; ++i) in[i] = small_value<Scalar>(i + 1);
  for (Index offset = 0; offset < Size; ++offset) {
    for (Index n = 1; n + offset <= Size; ++n) {
      internal::pstore(out, internal::ploadu_partial<Packet>(in, n, offset));
      for (Index i = 0; i < n; ++i) VERIFY_IS_EQUAL(out[offset + i], in[i]);
      internal::pstore(out, internal::pload_partial<Packet>(in, n, offset));
      for (Index i = 0; i < n; ++i) VERIFY_IS_EQUAL(out[offset + i], in[i]);
      internal::pstoreu_partial(out, internal::pload<Packet>(in), n, offset);
      for (Index i = 0; i < n; ++i) VERIFY_IS_EQUAL(out[i], in[offset + i]);
      internal::pstore_partial(out, internal::pload<Packet>(in), n, offset);
      for (Index i = 0; i < n; ++i) VERIFY_IS_EQUAL(out[i], in[offset + i]);
    }
  }
}

template <typename Scalar>
void linear_set() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  constexpr int Size = internal::packet_traits<Scalar>::size;
  EIGEN_ALIGN_MAX Scalar out[Size];
  internal::pstore(out, internal::plset<Packet>(Scalar(1)));
  for (Index i = 0; i < Size; ++i) VERIFY_IS_EQUAL(out[i], Scalar(1 + i));
}

template <typename Scalar>
void conjugate() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  constexpr int Size = internal::packet_traits<Scalar>::size;
  EIGEN_ALIGN_MAX Scalar in[Size];
  EIGEN_ALIGN_MAX Scalar out[Size];
  for (Index i = 0; i < Size; ++i) in[i] = small_value<Scalar>(i + 1);
  internal::pstore(out, internal::pconj(internal::pload<Packet>(in)));
  for (Index i = 0; i < Size; ++i) VERIFY_IS_EQUAL(out[i], numext::conj(in[i]));
}

void bfloat16_casts() {
  for (Index size = 1; size <= 17; ++size) {
    Array<bfloat16, Dynamic, 1> narrow(size);
    ArrayXf wide(size);
    for (Index i = 0; i < size; ++i) {
      narrow(i) = bfloat16(float(i + 1));
      wide(i) = float(i + 1);
    }
    const ArrayXf widened = narrow.cast<float>();
    const Array<bfloat16, Dynamic, 1> narrowed = wide.cast<bfloat16>();
    for (Index i = 0; i < size; ++i) {
      VERIFY_IS_EQUAL(widened(i), wide(i));
      VERIFY_IS_EQUAL(narrowed(i), narrow(i));
    }
  }
}

// One rhs column makes the product a GEMV, more columns a GEMM.
template <typename Scalar, int Order>
void products() {
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic, Order>;
  const Index depth = 9;
  for (Index rows = 1; rows <= 17; ++rows) {
    MatrixType lhs(rows, depth);
    for (Index i = 0; i < rows; ++i)
      for (Index k = 0; k < depth; ++k) lhs(i, k) = small_value<Scalar>(i + 2 * k);
    for (Index cols = 1; cols <= 17; cols += 4) {
      MatrixType rhs(depth, cols);
      for (Index k = 0; k < depth; ++k)
        for (Index j = 0; j < cols; ++j) rhs(k, j) = small_value<Scalar>(2 * k + j + 1);
      const MatrixType actual = lhs * rhs;
      const MatrixType conjugated = lhs.conjugate() * rhs;
      for (Index i = 0; i < rows; ++i) {
        for (Index j = 0; j < cols; ++j) {
          Scalar expected(0), expected_conjugated(0);
          for (Index k = 0; k < depth; ++k) {
            expected += lhs(i, k) * rhs(k, j);
            expected_conjugated += numext::conj(lhs(i, k)) * rhs(k, j);
          }
          VERIFY_IS_EQUAL(actual(i, j), expected);
          VERIFY_IS_EQUAL(conjugated(i, j), expected_conjugated);
        }
      }
    }
  }
}

EIGEN_DECLARE_TEST(altivec_endian_macro) {
  partial_load_store<float>();
  partial_load_store<double>();
  linear_set<double>();
  conjugate<std::complex<double> >();
  bfloat16_casts();
  products<std::complex<float>, ColMajor>();
  products<std::complex<float>, RowMajor>();
  products<std::complex<double>, ColMajor>();
  products<std::complex<double>, RowMajor>();
  products<bfloat16, ColMajor>();
  products<bfloat16, RowMajor>();
}
