// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H
#define EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H

#include "exception_test_helpers.h"

#include <Eigen/Tensor>

namespace Eigen {

// Extent `dim` of the evaluator of `expr`. Only the constructor runs, as in evaluator_rejects_extents().
template <typename Expr>
typename Expr::Index evaluator_extent(const Expr& expr, int dim) {
  return TensorEvaluator<const Expr, DefaultDevice>(expr, DefaultDevice()).dimensions()[dim];
}

#ifdef EIGEN_EXCEPTIONS
// Whether constructing the evaluator of `expr` throws std::bad_alloc, as it must when an output extent or the
// number of output coefficients does not fit the index type. Only the constructor runs: no coefficient is read, so
// the operands may be TensorMaps over a single dummy coefficient.
template <typename Expr>
bool evaluator_rejects_extents(const Expr& expr) {
  return throws_bad_alloc([&] {
    TensorEvaluator<const Expr, DefaultDevice> evaluator(expr, DefaultDevice());
    EIGEN_UNUSED_VARIABLE(evaluator);
  });
}

#endif

}  // namespace Eigen

#endif  // EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H
