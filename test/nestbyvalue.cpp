// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2019 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define TEST_ENABLE_TEMPORARY_TRACKING

#include "main.h"

using CpyMatrixXd = NestByValue<MatrixXd>;
using XprType = CwiseBinaryOp<internal::scalar_sum_op<double, double>, const CpyMatrixXd, const CpyMatrixXd>;

XprType get_xpr_with_temps(const MatrixXd& a) {
  MatrixXd t1 = a.rowwise().reverse();
  MatrixXd t2 = a + a;
  return t1.nestByValue() + t2.nestByValue();
}

void check_owned_matrix_kernels() {
  const MatrixXd a = MatrixXd::Random(48, 48);
  const VectorXd x = VectorXd::Random(a.cols());
  VectorXd y(a.rows());
  RowVectorXd z(a.cols());
  // A bounded number of temporaries is fine; copying the owned matrix for each column is not.
  nb_temporaries = 0;
  y.noalias() = a.nestByValue() * x;
  VERIFY(nb_temporaries <= 8);
  VERIFY_IS_APPROX(y, a * x);
  nb_temporaries = 0;
  z.noalias() = x.transpose() * a.nestByValue();
  VERIFY(nb_temporaries <= 8);
  VERIFY_IS_APPROX(z, x.transpose() * a);
  nb_temporaries = 0;
  const double norm = a.nestByValue().stableNorm();
  VERIFY(nb_temporaries <= 8);
  VERIFY_IS_APPROX(norm, a.norm());
}

EIGEN_DECLARE_TEST(nestbyvalue) {
  STATIC_CHECK(!internal::has_direct_access<CpyMatrixXd>::value);
  STATIC_CHECK(!internal::is_lvalue<CpyMatrixXd>::value);
  STATIC_CHECK(!internal::is_lvalue<CpyMatrixXd::ColXpr>::value);
  check_owned_matrix_kernels();
  for (int i = 0; i < g_repeat; i++) {
    Index rows = internal::random<Index>(1, EIGEN_TEST_MAX_SIZE);
    Index cols = internal::random<Index>(1, EIGEN_TEST_MAX_SIZE);
    MatrixXd a = MatrixXd::Random(rows, cols);
    nb_temporaries = 0;
    XprType x = get_xpr_with_temps(a);
    VERIFY_IS_EQUAL(nb_temporaries, 6);
    MatrixXd b = x;
    VERIFY_IS_EQUAL(nb_temporaries, 6 + 1);
    VERIFY_IS_APPROX(b, a.rowwise().reverse().eval() + (a + a).eval());
    // Block expressions work with dense NestByValue.
    VERIFY_IS_APPROX(b, a.nestByValue().rowwise().reverse().eval() + (a.nestByValue() + a.nestByValue()).eval());
    const auto column = a.nestByValue().col(0);
    VERIFY_IS_APPROX(column, a.col(0));
    Ref<const VectorXd> ref(column);
    VERIFY_IS_APPROX(ref, a.col(0));
    const auto owned = a.nestByValue();
    VERIFY_IS_EQUAL(owned.rowStride(), a.rowStride());
    VERIFY_IS_EQUAL(owned.colStride(), a.colStride());
    VERIFY_IS_EQUAL(owned.stride(), a.stride());
    // Expressions without direct access can be nested by value too.
    VERIFY_IS_APPROX(MatrixXd((a + a).nestByValue()), (a + a).eval());
    // select() on a comparison evaluates a rewritten expression, which holds its own copy of these operands.
    ArrayXXd c = a.array();
    ArrayXXd d = ArrayXXd::Random(rows, cols);
    ArrayXXd cwise_min = (c.min)(d);
    VERIFY_IS_CWISE_EQUAL(ArrayXXd((c < d).select(c.nestByValue(), d)), cwise_min);
    VERIFY_IS_CWISE_EQUAL(ArrayXXd((c < d).select(c, d.nestByValue())), cwise_min);
    VERIFY_IS_CWISE_EQUAL(ArrayXXd((c.nestByValue() < d).select(c, d)), cwise_min);
    VERIFY_IS_CWISE_EQUAL(ArrayXXd((c < d.nestByValue()).select(c, d)), cwise_min);
    VERIFY_IS_CWISE_EQUAL(ArrayXXd((c < d).select(c.nestByValue(), 0.0)), ArrayXXd((c < d).select(c, 0.0)));
    Array44f e = Array44f::Random();
    Array44f f = Array44f::Random();
    VERIFY_IS_CWISE_EQUAL(Array44f((e < f).select(e.nestByValue(), f.nestByValue())), (e.min)(f).eval());
  }
}
