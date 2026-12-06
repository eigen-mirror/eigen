// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#include <Eigen/Cholesky>

using internal::is_same_dense;

// A transposed view and a leading block have the data pointer and the inner and outer strides of the matrix they
// view, but hold coefficient (i, j) at another address or have another size.
template <int StorageOrder>
void different_layouts_of_one_buffer() {
  using Mat = Matrix<double, Dynamic, Dynamic, StorageOrder>;
  Mat square = Mat::Random(7, 7);
  Mat wide = Mat::Random(4, 9);
  VectorXd v = VectorXd::Random(8);

  VERIFY(!is_same_dense(square, square.transpose()));
  VERIFY(!is_same_dense(square.transpose(), square));
  VERIFY(!is_same_dense(wide, wide.transpose()));
  VERIFY(!is_same_dense(v, v.transpose()));
  VERIFY(is_same_dense(square.transpose(), square.transpose()));
  VERIFY(is_same_dense(square, square.transpose().transpose()));

  VERIFY(!is_same_dense(square, square.topRows(3)));
  VERIFY(!is_same_dense(square, square.leftCols(3)));
  VERIFY(!is_same_dense(square, square.topLeftCorner(3, 3)));
  VERIFY(!is_same_dense(v, v.head(3)));
  VERIFY(is_same_dense(square.topLeftCorner(3, 3), square.block(0, 0, 3, 3)));

  // A map of the other storage order whose strides put every coefficient where the matrix has it.
  using OtherMat = Matrix<double, Dynamic, Dynamic, StorageOrder == ColMajor ? RowMajor : ColMajor>;
  Map<OtherMat, 0, Stride<Dynamic, Dynamic> > same(wide.data(), wide.rows(), wide.cols(),
                                                   Stride<Dynamic, Dynamic>(wide.innerStride(), wide.outerStride()));
  VERIFY_IS_EQUAL(Mat(same), wide);
  VERIFY(is_same_dense(wide, same));
  // The same buffer read in the other storage order is the transposed layout.
  Map<OtherMat> other(square.data(), square.rows(), square.cols());
  VERIFY(!is_same_dense(square, other));

  // The stride of a dimension of length <= 1 does not move any coefficient address.
  VERIFY(is_same_dense(v.head(3), Ref<VectorXd>(v.head(3))));
  VERIFY(is_same_dense(v.head(3), Map<VectorXd>(v.data(), 3)));
  VERIFY(!is_same_dense(v.head(3), Map<VectorXd, 0, InnerStride<2> >(v.data(), 3)));
  VERIFY(is_same_dense(square.row(1), Ref<RowVectorXd, 0, InnerStride<> >(square.row(1))));
  VERIFY(is_same_dense(square.col(1), Ref<VectorXd, 0, InnerStride<> >(square.col(1))));
  VERIFY(is_same_dense(square.diagonal(), Ref<VectorXd, 0, InnerStride<> >(square.diagonal())));
  VERIFY(is_same_dense(square.topLeftCorner(1, 1), square.topLeftCorner(1, 1).transpose()));
  Mat empty(0, 0);
  VERIFY(is_same_dense(empty, empty.transpose()));
  VERIFY(is_same_dense(Map<Mat>(square.data(), 0, 3), Map<OtherMat>(square.data(), 0, 3)));
  VERIFY(!is_same_dense(Map<Mat>(square.data(), 0, 3), Map<Mat>(square.data(), 3, 0)));
}

// Callers skip the copy of an operand that is the destination itself. A transposed view of the destination is
// another matrix: it is copied, and the assignment reports the aliasing.
void aliased_transpose_is_reported() {
  const Index n = 6;
  const MatrixXd x0 = MatrixXd::Random(n, n);
  MatrixXd a = MatrixXd::Random(n, n);
  a = a * a.transpose();
  a.diagonal().array() += double(n);
  MatrixXd x = x0;

  Transpositions<Dynamic> tr(n);
  for (Index i = 0; i < n; ++i) tr.coeffRef(i) = int(n - 1 - i / 2);
  VERIFY_RAISES_ASSERT(x = tr * x.transpose());
  x = x0;
  VERIFY_RAISES_ASSERT(x = a.triangularView<Lower>().solve(x.transpose()));
  x = x0;
  const LDLT<MatrixXd> ldlt(a);
  VERIFY_RAISES_ASSERT(x = ldlt.solve(x.transpose()));

  // The destination itself is still handled in place.
  x = x0;
  x = tr * x;
  VERIFY_IS_EQUAL(x, MatrixXd(tr * x0));
  x = x0;
  x = ldlt.solve(x);
  VERIFY_IS_APPROX(a * x, x0);
}

EIGEN_DECLARE_TEST(is_same_dense) {
  using ColMatrixXd = Matrix<double, Dynamic, Dynamic, ColMajor>;
  using ColMatrixXcd = Matrix<std::complex<double>, Dynamic, Dynamic, ColMajor>;
  ColMatrixXd m1(10, 10);
  ColMatrixXcd m2(10, 10);
  Ref<ColMatrixXd> ref_m1(m1);
  Ref<ColMatrixXd, 0, Stride<Dynamic, Dynamic> > ref_m2_real(m2.real());
  Ref<const ColMatrixXd> const_ref_m1(m1);

  VERIFY(is_same_dense(m1, m1));
  VERIFY(is_same_dense(m1, ref_m1));
  VERIFY(is_same_dense(const_ref_m1, m1));
  VERIFY(is_same_dense(const_ref_m1, ref_m1));

  VERIFY(is_same_dense(m1.block(0, 0, m1.rows(), m1.cols()), m1));
  VERIFY(!is_same_dense(m1.row(0), m1.col(0)));

  Ref<const ColMatrixXd> const_ref_m1_row(m1.row(1));
  VERIFY(!is_same_dense(m1.row(1), const_ref_m1_row));

  Ref<const ColMatrixXd> const_ref_m1_col(m1.col(1));
  VERIFY(is_same_dense(m1.col(1), const_ref_m1_col));

  VERIFY(!is_same_dense(m1, ref_m2_real));
  VERIFY(!is_same_dense(m2, ref_m2_real));

  CALL_SUBTEST(different_layouts_of_one_buffer<ColMajor>());
  CALL_SUBTEST(different_layouts_of_one_buffer<RowMajor>());
  CALL_SUBTEST(aliased_transpose_is_reported());
}
