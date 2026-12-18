// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

template <typename MatrixType>
void replicate(const MatrixType& m) {
  /* this test covers the following files:
     Replicate.cpp
  */
  using Scalar = typename MatrixType::Scalar;
  using VectorType = Matrix<Scalar, MatrixType::RowsAtCompileTime, 1>;
  using MatrixX = Matrix<Scalar, Dynamic, Dynamic>;
  using VectorX = Matrix<Scalar, Dynamic, 1>;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols);

  VectorType v1 = VectorType::Random(rows);

  MatrixX x1, x2;
  VectorX vx1;

  int f1 = internal::random<int>(1, 10), f2 = internal::random<int>(1, 10);

  x1.resize(rows * f1, cols * f2);
  for (int j = 0; j < f2; j++)
    for (int i = 0; i < f1; i++) x1.block(i * rows, j * cols, rows, cols) = m1;
  VERIFY_IS_APPROX(x1, m1.replicate(f1, f2));

  x2.resize(2 * rows, 3 * cols);
  x2 << m2, m2, m2, m2, m2, m2;
  VERIFY_IS_APPROX(x2, (m2.template replicate<2, 3>()));

  x2.resize(rows, 3 * cols);
  x2 << m2, m2, m2;
  VERIFY_IS_APPROX(x2, (m2.template replicate<1, 3>()));

  vx1.resize(3 * rows, cols);
  vx1 << m2, m2, m2;
  VERIFY_IS_APPROX(vx1 + vx1, vx1 + (m2.template replicate<3, 1>()));

  vx1 = m2 + (m2.colwise().replicate(1));

  if (m2.cols() == 1) VERIFY_IS_APPROX(m2.coeff(0), (m2.template replicate<3, 1>().coeff(m2.rows())));

  x2.resize(rows, f1);
  for (int j = 0; j < f1; ++j) x2.col(j) = v1;
  VERIFY_IS_APPROX(x2, v1.rowwise().replicate(f1));

  vx1.resize(rows * f2);
  for (int j = 0; j < f2; ++j) vx1.segment(j * rows, rows) = v1;
  VERIFY_IS_APPROX(vx1, v1.colwise().replicate(f2));
}

template <typename ExpressionType>
void vectorwise_replicate_indexers(ExpressionType& m) {
  using Scalar = typename ExpressionType::Scalar;
  Matrix<Scalar, Dynamic, Dynamic> vertical(3 * m.rows(), m.cols());
  Matrix<Scalar, Dynamic, Dynamic> horizontal(m.rows(), 3 * m.cols());
  for (Index j = 0; j < vertical.cols(); ++j)
    for (Index i = 0; i < vertical.rows(); ++i) vertical(i, j) = m(i % m.rows(), j);
  for (Index j = 0; j < horizontal.cols(); ++j)
    for (Index i = 0; i < horizontal.rows(); ++i) horizontal(i, j) = m(i, j % m.cols());

  VERIFY_IS_EQUAL(m.colwise().replicate(fix<3>).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<3>(3)).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<Dynamic>(2)).matrix(), vertical.topRows(2 * m.rows()));
  VERIFY_IS_EQUAL(m.colwise().replicate(3).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(Index(3)).matrix(), vertical);
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<1>).matrix(), m.matrix());
  VERIFY_IS_EQUAL(m.colwise().replicate(fix<0>).rows(), 0);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<3>).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<3>(3)).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<Dynamic>(2)).matrix(), horizontal.leftCols(2 * m.cols()));
  VERIFY_IS_EQUAL(m.rowwise().replicate(3).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(Index(3)).matrix(), horizontal);
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<1>).matrix(), m.matrix());
  VERIFY_IS_EQUAL(m.rowwise().replicate(fix<0>).cols(), 0);

  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(fix<3>)), const Replicate<ExpressionType, 3, 1>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.colwise().replicate(fix<3>(3))), const Replicate<ExpressionType, 3, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(fix<Dynamic>(2))),
                             const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.colwise().replicate(3)), const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.colwise().replicate(Index(3))), const Replicate<ExpressionType, Dynamic, 1>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(fix<3>)), const Replicate<ExpressionType, 1, 3>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.rowwise().replicate(fix<3>(3))), const Replicate<ExpressionType, 1, 3>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(fix<Dynamic>(2))),
                             const Replicate<ExpressionType, 1, Dynamic>>::value));
  STATIC_CHECK((std::is_same<decltype(m.rowwise().replicate(3)), const Replicate<ExpressionType, 1, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<decltype(m.rowwise().replicate(Index(3))), const Replicate<ExpressionType, 1, Dynamic>>::value));
}

void vectorwise_replicate_flexible_indexers() {
  Matrix<int, 2, 3, ColMajor> m;
  m << 1, 2, 3, 4, 5, 6;
  vectorwise_replicate_indexers(m);
  const auto& const_m = m;
  vectorwise_replicate_indexers(const_m);
  Matrix<double, Dynamic, Dynamic, RowMajor> d = m.cast<double>();
  vectorwise_replicate_indexers(d);
  Array<float, 2, 3, RowMajor> a = m.cast<float>().array();
  vectorwise_replicate_indexers(a);
  auto block = m.block<2, 2>(0, 1);
  vectorwise_replicate_indexers(block);
  const auto sum = m + m;
  vectorwise_replicate_indexers(sum);
}

void replicate_flexible_indexers() {
  using Mat = Matrix<int, 2, 2>;
  Mat m;
  m << 1, 2, 3, 4;
  const Matrix<int, 4, 6> ref = m.replicate<2, 3>();

  VERIFY_IS_EQUAL(m.replicate(fix<2>, fix<3>), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<2>, 3), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<Dynamic>(2), fix<3>), ref);
  VERIFY_IS_EQUAL(m.replicate(fix<2>(2), fix<3>(3)), ref);
  VERIFY_IS_EQUAL(m.replicate(2, 3), ref);
  VERIFY_IS_EQUAL(m.replicate(Index(2), Index(3)), ref);
  STATIC_CHECK((std::is_same<std::decay_t<decltype(m.replicate(fix<2>, 3))>, Replicate<Mat, 2, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<std::decay_t<decltype(m.replicate(fix<Dynamic>(2), fix<3>))>, Replicate<Mat, Dynamic, 3>>::value));
  STATIC_CHECK((std::is_same<std::decay_t<decltype(m.replicate(2, 3))>, Replicate<Mat, Dynamic, Dynamic>>::value));
  STATIC_CHECK(
      (std::is_same<std::decay_t<decltype(m.replicate(Index(2), Index(3)))>, Replicate<Mat, Dynamic, Dynamic>>::value));
}

// Replicate preserves the argument's packet and alignment flags when the inner direction is not
// replicated, and serves unaligned broadcast, slice, or wrap-around packets when it is replicated
// for vectorizable scalars with unit inner size or a matching-order packetized argument.
template <typename Scalar>
void check_replicate_evaluator_flags() {
  // Storage orders are pinned so the checks keep their meaning under EIGEN_DEFAULT_TO_ROW_MAJOR.
  using Mat = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  using RowMat = Matrix<Scalar, Dynamic, Dynamic, RowMajor>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;
  typedef Matrix<Scalar, Dynamic, Dynamic, ColMajor> Mat;
  typedef Matrix<Scalar, Dynamic, Dynamic, RowMajor> RowMat;
  typedef Matrix<Scalar, Dynamic, 1> Vec;
  typedef Matrix<Scalar, 1, Dynamic> RowVec;
  using StridedMat = Map<Mat, Unaligned, InnerStride<2>>;
  enum { BasePacket = int(internal::evaluator<Mat>::Flags) & PacketAccessBit };

  // Inner direction not replicated: packets serve from a single copy of the argument. The first
  // two are the shapes colwise (col-major) and rowwise (row-major) operations expand to.
  STATIC_CHECK((int(internal::evaluator<Replicate<Vec, 1, Dynamic> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<RowVec, Dynamic, 1> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<Mat, 1, 3> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<RowMat, 3, 1> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK(int(internal::evaluator<Replicate<Vec, 1, Dynamic> >::Alignment) ==
               int(internal::evaluator<Vec>::Alignment));

  // Replicated inner direction: packets are served via broadcast or wrap-around unaligned slicing.
  STATIC_CHECK((int(internal::evaluator<Replicate<Mat, 3, 1> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<RowMat, 1, 3> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<Vec, Dynamic, 1> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<Mat, Dynamic, Dynamic> >::Flags) & PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<Matrix<Scalar, 1, 1>, 1, 17> >::Flags) & PacketAccessBit) ==
               int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<Diagonal<Matrix<Scalar, 1, 1> >, 17, 1> >::Flags) &
                PacketAccessBit) == int(BasePacket));
  STATIC_CHECK((int(internal::evaluator<Replicate<StridedMat, 3, 1> >::Flags) & PacketAccessBit) == 0);
  STATIC_CHECK(int(internal::evaluator<Replicate<Mat, 3, 1> >::Alignment) == int(Unaligned));
  STATIC_CHECK(int(internal::evaluator<Replicate<Vec, Dynamic, 1> >::Alignment) == int(Unaligned));
  STATIC_CHECK(int(internal::evaluator<Replicate<Mat, Dynamic, Dynamic> >::Alignment) == int(Unaligned));
}

// Exercise the (possibly vectorized) broadcast kernels with sizes that have partial-packet tails.
template <typename Scalar>
void replicate_broadcasts(Index rows, Index cols) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  using RowVec = Matrix<Scalar, 1, Dynamic>;

  Mat m = Mat::Random(rows, cols);
  Vec v = Vec::Random(rows);
  RowVec rv = RowVec::Random(cols);

  Mat c = m;
  c.colwise() += v;
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(c(i, j), Scalar(m(i, j) + v(i)));

  Mat r = m;
  r.rowwise() += rv;
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(r(i, j), Scalar(m(i, j) + rv(j)));

  Mat h = m.template replicate<1, 3>();
  for (Index j = 0; j < 3 * cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(h(i, j), m(i, j % cols));

  Mat ver = m.template replicate<3, 1>();
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < 3 * rows; ++i) VERIFY_IS_EQUAL(ver(i, j), m(i % rows, j));

  // A replicate nested inside a larger coefficient-wise expression.
  Mat sum = m + v.rowwise().replicate(cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) VERIFY_IS_EQUAL(sum(i, j), Scalar(m(i, j) + v(i)));
}

template <typename Scalar>
void check_signed_zero_nan_replicate(std::false_type) {}

template <typename Scalar>
void check_signed_zero_nan_replicate(std::true_type) {
  Array<Scalar, Dynamic, 1> vals(3);
  vals(0) = Scalar(-0.0);
  vals(1) = Scalar(0.0);
  vals(2) = std::numeric_limits<Scalar>::quiet_NaN();
  Array<Scalar, Dynamic, 1> rep = vals.replicate(11, 1);
  for (Index i = 0; i < rep.size(); ++i) {
    const Index src = i % 3;
    if (src == 2) {
      VERIFY((numext::isnan)(rep(i)));
    } else {
      VERIFY_IS_EQUAL(rep(i), Scalar(0));
      VERIFY_IS_EQUAL(bool((numext::signbit)(rep(i))), bool((numext::signbit)(vals(src))));
    }
  }
}

template <typename Scalar>
void replicate_inner_axis() {
  constexpr Index PacketSize = internal::packet_traits<Scalar>::size > 0 ? internal::packet_traits<Scalar>::size : 1;
  for (Index inner : {Index(1), Index(2), Index(3), Index(7), Index(17)}) {
    const Index outer = 5;
    const Index fixed_factor = 3;
    const Index dyn_factor = (std::max<Index>)(3, (2 * PacketSize + inner - 1) / inner);

    Array<Scalar, Dynamic, Dynamic, ColMajor> cm = Array<Scalar, Dynamic, Dynamic, ColMajor>::Random(inner, outer);
    Array<Scalar, Dynamic, Dynamic, ColMajor> cm_rep = cm.template replicate<fixed_factor, 1>();
    for (Index j = 0; j < outer; ++j)
      for (Index i = 0; i < inner * fixed_factor; ++i) VERIFY_IS_EQUAL(cm_rep(i, j), cm(i % inner, j));

    // Unaligned destination offset and runtime factor spanning at least two packets.
    Array<Scalar, Dynamic, Dynamic, ColMajor> cm_padded(inner * dyn_factor + 2, outer);
    cm_padded.setZero();
    cm_padded.block(1, 0, inner * dyn_factor, outer) = cm.replicate(dyn_factor, 1);
    for (Index j = 0; j < outer; ++j) {
      VERIFY_IS_EQUAL(cm_padded(0, j), Scalar(0));
      VERIFY_IS_EQUAL(cm_padded(inner * dyn_factor + 1, j), Scalar(0));
      for (Index i = 0; i < inner * dyn_factor; ++i) VERIFY_IS_EQUAL(cm_padded(i + 1, j), cm(i % inner, j));
    }

    Array<Scalar, Dynamic, Dynamic, RowMajor> rm = Array<Scalar, Dynamic, Dynamic, RowMajor>::Random(outer, inner);
    Array<Scalar, Dynamic, Dynamic, RowMajor> rm_rep = rm.template replicate<1, fixed_factor>();
    for (Index i = 0; i < outer; ++i)
      for (Index j = 0; j < inner * fixed_factor; ++j) VERIFY_IS_EQUAL(rm_rep(i, j), rm(i, j % inner));

    Array<Scalar, Dynamic, Dynamic, RowMajor> rm_padded(outer, inner * dyn_factor + 2);
    rm_padded.setZero();
    rm_padded.block(0, 1, outer, inner * dyn_factor) = rm.replicate(1, dyn_factor);
    for (Index i = 0; i < outer; ++i) {
      VERIFY_IS_EQUAL(rm_padded(i, 0), Scalar(0));
      VERIFY_IS_EQUAL(rm_padded(i, inner * dyn_factor + 1), Scalar(0));
      for (Index j = 0; j < inner * dyn_factor; ++j) VERIFY_IS_EQUAL(rm_padded(i, j + 1), rm(i, j % inner));
    }

    // Dynamic 1D vectors (exercises UsePacketSegment wrap-around tails).
    Array<Scalar, Dynamic, 1> col_dyn = Array<Scalar, Dynamic, 1>::Random(inner);
    Array<Scalar, Dynamic, 1> col_dyn_rep = col_dyn.colwise().replicate(dyn_factor);
    for (Index i = 0; i < inner * dyn_factor; ++i) VERIFY_IS_EQUAL(col_dyn_rep(i), col_dyn(i % inner));

    Array<Scalar, 1, Dynamic> row_dyn = Array<Scalar, 1, Dynamic>::Random(inner);
    Array<Scalar, 1, Dynamic> row_dyn_rep = row_dyn.rowwise().replicate(dyn_factor);
    for (Index j = 0; j < inner * dyn_factor; ++j) VERIFY_IS_EQUAL(row_dyn_rep(j), row_dyn(j % inner));
  }

  // Dynamic-row ColMajor channel broadcast (runtime inner_size == 1) and 1x1 compile-time unit inner size.
  {
    Array<Scalar, Dynamic, 8, ColMajor> iv = Array<Scalar, Dynamic, 8, ColMajor>::Random(1, 8);
    Array<Scalar, 19, 8, ColMajor> fv = Array<Scalar, 19, 8, ColMajor>::Random();
    Array<Scalar, 19, 8, ColMajor> out = fv * iv.template replicate<19, 1>();
    for (Index j = 0; j < 8; ++j)
      for (Index i = 0; i < 19; ++i) VERIFY_IS_APPROX(out(i, j), Scalar(fv(i, j) * iv(0, j)));

    Array<Scalar, 1, 1> s11 = Array<Scalar, 1, 1>::Random();
    Array<Scalar, 17, 4> rep_2d = s11.template replicate<17, 4>();
    Array<Scalar, 17, 1> rep_col = s11.template replicate<17, 1>();
    Array<Scalar, 1, 17> rep_row = s11.template replicate<1, 17>();
    for (Index i = 0; i < 17; ++i) {
      VERIFY_IS_EQUAL(rep_col(i), s11(0, 0));
      VERIFY_IS_EQUAL(rep_row(i), s11(0, 0));
      for (Index j = 0; j < 4; ++j) VERIFY_IS_EQUAL(rep_2d(i, j), s11(0, 0));
    }
  }

  // Non-packetized unit-inner expressions (guards C++14 tag dispatch).
  {
    Matrix<Scalar, 1, 1> m11 = Matrix<Scalar, 1, 1>::Random();
    VERIFY_IS_APPROX((m11.diagonal().template replicate<17, 1>().sum()), Scalar(17) * m11(0, 0));
    VERIFY_IS_APPROX((m11.diagonal().template replicate<1, 17>().sum()), Scalar(17) * m11(0, 0));
    Matrix<Scalar, 17, 1> id_rep = Matrix<Scalar, 1, 1>::Identity(1, 1).template replicate<17, 1>();
    for (Index i = 0; i < 17; ++i) VERIFY_IS_EQUAL(id_rep(i), Scalar(1));
  }

  // Reverse wrapping inner-replicated PartialRedux (negative packetSegment base coordinate guard).
  {
    Matrix<Scalar, 1, Dynamic, RowMajor> src = Matrix<Scalar, 1, Dynamic, RowMajor>::Random(1, 5);
    Matrix<Scalar, 1, Dynamic, RowMajor> rev = src.colwise().sum().template replicate<1, 3>().reverse();
    for (Index j = 0; j < 15; ++j) VERIFY_IS_EQUAL(rev(0, j), src(0, (14 - j) % 5));
  }

  // Zero-size input, runtime zero factor, and empty packetSegment(count == 0).
  {
    Array<Scalar, Dynamic, Dynamic, ColMajor> empty_cm(0, 5);
    const auto empty_xpr_2d = empty_cm.replicate(3, 1);
    Array<Scalar, Dynamic, Dynamic, ColMajor> empty_rep = empty_xpr_2d;
    VERIFY_IS_EQUAL(empty_rep.size(), Index(0));
    Array<Scalar, Dynamic, Dynamic, ColMajor> zero_rep =
        Array<Scalar, Dynamic, Dynamic, ColMajor>::Zero(3, 5).replicate(0, 1);
    VERIFY_IS_EQUAL(zero_rep.size(), Index(0));

    Array<Scalar, Dynamic, 1> empty_vec(0);
    const auto empty_xpr_1d = empty_vec.colwise().replicate(3);
    using Packet = typename internal::packet_traits<Scalar>::type;
    internal::evaluator<decltype(empty_xpr_2d)> eval_2d(empty_xpr_2d);
    internal::evaluator<decltype(empty_xpr_1d)> eval_1d(empty_xpr_1d);
    VERIFY_IS_EQUAL(internal::pfirst(eval_2d.template packetSegment<Unaligned, Packet>(0, 0, 0, 0)), Scalar(0));
    VERIFY_IS_EQUAL(internal::pfirst(eval_1d.template packetSegment<Unaligned, Packet>(0, 0, 0)), Scalar(0));
  }

  check_signed_zero_nan_replicate<Scalar>(
      internal::bool_constant<!NumTraits<Scalar>::IsInteger && !NumTraits<Scalar>::IsComplex>());
}

EIGEN_DECLARE_TEST(array_replicate) {
  CALL_SUBTEST_1(replicate_flexible_indexers());
  CALL_SUBTEST_1(vectorwise_replicate_flexible_indexers());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(replicate(Matrix<float, 1, 1>()));
    CALL_SUBTEST_2(replicate(Vector2f()));
    CALL_SUBTEST_3(replicate(Vector3d()));
    CALL_SUBTEST_4(replicate(Vector4f()));
    CALL_SUBTEST_5(replicate(VectorXf(16)));
    CALL_SUBTEST_6(replicate(VectorXcd(10)));
    CALL_SUBTEST_7(check_replicate_evaluator_flags<float>());
    CALL_SUBTEST_7(replicate_broadcasts<float>(internal::random<Index>(1, 64), internal::random<Index>(1, 64)));
    CALL_SUBTEST_7(replicate_broadcasts<float>(17, 19));
    CALL_SUBTEST_7(replicate_inner_axis<float>());
    CALL_SUBTEST_7(replicate_inner_axis<Eigen::half>());
    CALL_SUBTEST_7(replicate_inner_axis<Eigen::bfloat16>());
    CALL_SUBTEST_8(check_replicate_evaluator_flags<double>());
    CALL_SUBTEST_8(replicate_broadcasts<double>(internal::random<Index>(1, 64), internal::random<Index>(1, 64)));
    CALL_SUBTEST_8(replicate_broadcasts<std::complex<float> >(9, 5));
    CALL_SUBTEST_8(replicate_inner_axis<double>());
    CALL_SUBTEST_8(replicate_inner_axis<std::complex<float>>());
  }
}
