// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Output kernels and device-independent test bodies shared by tensor_contraction.cpp (DefaultDevice) and
// tensor_thread_pool.cpp (ThreadPoolDevice, synchronous and asynchronous). Each body takes `assign`, a callable
// `assign(dst, expr)` that evaluates `dst = expr` on the device under test.

#ifndef EIGEN_TENSOR_CONTRACTION_TEST_HELPERS_H
#define EIGEN_TENSOR_CONTRACTION_TEST_HELPERS_H

#include <cmath>
#include <cstddef>
#include <vector>

#include <contrib/Eigen/Tensor>

namespace tensor_test {

using Eigen::Index;
using Eigen::Tensor;
using DimPair = Tensor<float, 1>::DimensionPair;

// Apply Sqrt to all output elements.
struct SqrtOutputKernel {
  template <typename Index, typename Scalar>
  EIGEN_ALWAYS_INLINE void operator()(
      const Eigen::internal::blas_data_mapper<Scalar, Index, Eigen::ColMajor>& output_mapper,
      const Eigen::TensorContractionParams&, Index, Index, Index num_rows, Index num_cols) const {
    for (int i = 0; i < num_rows; ++i) {
      for (int j = 0; j < num_cols; ++j) {
        output_mapper(i, j) = std::sqrt(output_mapper(i, j));
      }
    }
  }
};

template <typename Scalar>
struct AddBiasOutputKernel {
  Scalar bias;
  explicit AddBiasOutputKernel(Scalar b) : bias(b) {}

  template <typename Index, typename ResScalar>
  EIGEN_ALWAYS_INLINE void operator()(
      const Eigen::internal::blas_data_mapper<ResScalar, Index, Eigen::ColMajor>& output_mapper,
      const Eigen::TensorContractionParams&, Index, Index, Index num_rows, Index num_cols) const {
    for (Index i = 0; i < num_rows; ++i) {
      for (Index j = 0; j < num_cols; ++j) {
        output_mapper(i, j) += bias;
      }
    }
  }
};

template <int DataLayout, typename Assign>
void test_large_contraction_with_output_kernel(const Assign& assign) {
  Tensor<float, 4, DataLayout> t_left(30, 50, 8, 31);
  Tensor<float, 5, DataLayout> t_right(8, 31, 7, 20, 10);
  Tensor<float, 5, DataLayout> t_result(30, 50, 7, 20, 10);

  t_left.setRandom();
  t_right.setRandom();
  // Put trash in mat4 to verify contraction clears output memory.
  t_result.setRandom();

  // Add a little offset so that the results won't be close to zero.
  t_left += t_left.constant(1.0f);
  t_right += t_right.constant(1.0f);

  using MapXf = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, DataLayout>>;
  MapXf m_left(t_left.data(), 1500, 248);
  MapXf m_right(t_right.data(), 248, 1400);
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, DataLayout> m_result(1500, 1400);

  // this contraction should be equivalent to a single matrix multiplication
  Eigen::array<DimPair, 2> dims{{DimPair(2, 0), DimPair(3, 1)}};

  // compute results by separate methods
  assign(t_result, t_left.contract(t_right, dims, SqrtOutputKernel()));

  m_result = m_left * m_right;

  for (std::ptrdiff_t i = 0; i < t_result.dimensions().TotalSize(); i++) {
    VERIFY(&t_result.data()[i] != &m_result.data()[i]);
    VERIFY_IS_APPROX(t_result.data()[i], std::sqrt(m_result.data()[i]));
  }
}

// {10, 0} * {0, 20} -> {10, 20} and {64, 0} * {0, 64} -> {64, 64}. The second has max(m, n) >= 48, which previously
// triggered a SIGFPE (division by zero) in computeProductBlockingSizes.
template <int DataLayout, typename Scalar, typename Assign>
void test_zero_dim_contraction_matrices(const Assign& assign) {
  // Pre-fill the destination with non-zero values to verify that the contraction actively zeroes output memory.
  const Scalar non_zero = Scalar(123);
  Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};
  const Index shapes[][2] = {{10, 20}, {64, 64}};
  for (const auto& shape : shapes) {
    const Index m = shape[0];
    const Index n = shape[1];
    Tensor<Scalar, 2, DataLayout> t_left(m, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, n);
    Tensor<Scalar, 2, DataLayout> t_result(m, n);
    t_result.setConstant(non_zero);

    assign(t_result, t_left.contract(t_right, dims));

    VERIFY_IS_EQUAL(t_result.dimension(0), m);
    VERIFY_IS_EQUAL(t_result.dimension(1), n);
    VERIFY_IS_EQUAL(t_result.size(), m * n);
    for (Index i = 0; i < t_result.size(); ++i) {
      VERIFY_IS_EQUAL(t_result.data()[i], Scalar(0));
    }
  }
}

template <int DataLayout, typename Scalar, typename Assign>
void test_zero_dim_contraction_multidims(const Assign& assign) {
  // Test {5, 0, 4} * {0, 3, 4} with contraction dims {1, 0} and {2, 2} -> {5, 3}
  Tensor<Scalar, 3, DataLayout> t_left(5, 0, 4);
  Tensor<Scalar, 3, DataLayout> t_right(0, 3, 4);

  const Scalar non_zero = Scalar(123);
  Tensor<Scalar, 2, DataLayout> t_result(5, 3);
  t_result.setConstant(non_zero);

  Eigen::array<DimPair, 2> dims = {{DimPair(1, 0), DimPair(2, 2)}};
  assign(t_result, t_left.contract(t_right, dims));

  VERIFY_IS_EQUAL(t_result.dimension(0), 5);
  VERIFY_IS_EQUAL(t_result.dimension(1), 3);
  VERIFY_IS_EQUAL(t_result.size(), 15);

  for (Index i = 0; i < t_result.dimension(0); ++i) {
    for (Index j = 0; j < t_result.dimension(1); ++j) {
      VERIFY_IS_EQUAL(t_result(i, j), Scalar(0));
    }
  }

  // 4D contractions: {2, 5, 0, 3} * {0, 4, 3, 2} with contraction dims {2, 0} and {3, 2} -> {2, 5, 4, 2}
  Tensor<Scalar, 4, DataLayout> t_left4(2, 5, 0, 3);
  Tensor<Scalar, 4, DataLayout> t_right4(0, 4, 3, 2);
  Tensor<Scalar, 4, DataLayout> t_result4(2, 5, 4, 2);
  t_result4.setConstant(non_zero);

  Eigen::array<DimPair, 2> dims4 = {{DimPair(2, 0), DimPair(3, 2)}};
  assign(t_result4, t_left4.contract(t_right4, dims4));

  VERIFY_IS_EQUAL(t_result4.dimension(0), 2);
  VERIFY_IS_EQUAL(t_result4.dimension(1), 5);
  VERIFY_IS_EQUAL(t_result4.dimension(2), 4);
  VERIFY_IS_EQUAL(t_result4.dimension(3), 2);
  VERIFY_IS_EQUAL(t_result4.size(), 80);

  for (Index i = 0; i < t_result4.size(); ++i) {
    VERIFY_IS_EQUAL(t_result4.data()[i], Scalar(0));
  }
}

template <int DataLayout, typename Scalar, typename Assign>
void test_zero_dim_contraction_outer_zeros(const Assign& assign) {
  Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};

  // Outer zero on LHS: {0, 5} * {5, 10} -> {0, 10}
  {
    Tensor<Scalar, 2, DataLayout> t_left(0, 5);
    Tensor<Scalar, 2, DataLayout> t_right(5, 10);
    t_right.setRandom();
    Tensor<Scalar, 2, DataLayout> t_result(0, 10);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 0);
    VERIFY_IS_EQUAL(t_result.dimension(1), 10);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Outer zero on RHS: {10, 5} * {5, 0} -> {10, 0}
  {
    Tensor<Scalar, 2, DataLayout> t_left(10, 5);
    Tensor<Scalar, 2, DataLayout> t_right(5, 0);
    t_left.setRandom();
    Tensor<Scalar, 2, DataLayout> t_result(10, 0);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 10);
    VERIFY_IS_EQUAL(t_result.dimension(1), 0);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Outer zero on both LHS and RHS: {0, 5} * {5, 0} -> {0, 0}
  {
    Tensor<Scalar, 2, DataLayout> t_left(0, 5);
    Tensor<Scalar, 2, DataLayout> t_right(5, 0);
    Tensor<Scalar, 2, DataLayout> t_result(0, 0);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 0);
    VERIFY_IS_EQUAL(t_result.dimension(1), 0);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Both outer and inner zero: {0, 0} * {0, 10} -> {0, 10}
  {
    Tensor<Scalar, 2, DataLayout> t_left(0, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 10);
    Tensor<Scalar, 2, DataLayout> t_result(0, 10);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 0);
    VERIFY_IS_EQUAL(t_result.dimension(1), 10);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Both outer and inner zero: {10, 0} * {0, 0} -> {10, 0}
  {
    Tensor<Scalar, 2, DataLayout> t_left(10, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 0);
    Tensor<Scalar, 2, DataLayout> t_result(10, 0);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 10);
    VERIFY_IS_EQUAL(t_result.dimension(1), 0);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Both outer and inner zero: {0, 0} * {0, 0} -> {0, 0}
  {
    Tensor<Scalar, 2, DataLayout> t_left(0, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 0);
    Tensor<Scalar, 2, DataLayout> t_result(0, 0);
    assign(t_result, t_left.contract(t_right, dims));
    VERIFY_IS_EQUAL(t_result.dimension(0), 0);
    VERIFY_IS_EQUAL(t_result.dimension(1), 0);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }

  // Multidimensional with outer zero: {0, 3, 4} * {3, 2, 4} with contraction dims {1, 0} and {2, 2} -> {0, 2}
  {
    Tensor<Scalar, 3, DataLayout> t_left(0, 3, 4);
    Tensor<Scalar, 3, DataLayout> t_right(3, 2, 4);
    t_right.setRandom();
    Eigen::array<DimPair, 2> dims_md = {{DimPair(1, 0), DimPair(2, 2)}};
    Tensor<Scalar, 2, DataLayout> t_result(0, 2);
    assign(t_result, t_left.contract(t_right, dims_md));
    VERIFY_IS_EQUAL(t_result.dimension(0), 0);
    VERIFY_IS_EQUAL(t_result.dimension(1), 2);
    VERIFY_IS_EQUAL(t_result.size(), 0);
  }
}

template <int DataLayout, typename Scalar, typename Assign>
void test_zero_dim_contraction_output_kernel(const Assign& assign) {
  const Scalar non_zero = Scalar(123);
  const Scalar bias = Scalar(42);

  // 2D contraction with bias addition on zero-sized contraction dimension:
  // {10, 0} * {0, 20} -> {10, 20}
  // The contraction sum is 0, so output kernel adds bias to produce `bias` everywhere.
  {
    Tensor<Scalar, 2, DataLayout> t_left(10, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 20);
    Tensor<Scalar, 2, DataLayout> t_result(10, 20);
    t_result.setConstant(non_zero);

    Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};
    assign(t_result, t_left.contract(t_right, dims, AddBiasOutputKernel<Scalar>(bias)));

    VERIFY_IS_EQUAL(t_result.dimension(0), 10);
    VERIFY_IS_EQUAL(t_result.dimension(1), 20);
    for (Index i = 0; i < t_result.dimension(0); ++i) {
      for (Index j = 0; j < t_result.dimension(1); ++j) {
        VERIFY_IS_EQUAL(t_result(i, j), bias);
      }
    }
  }

  // 2D contraction with SqrtOutputKernel on zero-sized contraction dimension:
  // sqrt(0) == 0
  {
    Tensor<Scalar, 2, DataLayout> t_left(10, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 20);
    Tensor<Scalar, 2, DataLayout> t_result(10, 20);
    t_result.setConstant(non_zero);

    Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};
    assign(t_result, t_left.contract(t_right, dims, SqrtOutputKernel()));

    VERIFY_IS_EQUAL(t_result.dimension(0), 10);
    VERIFY_IS_EQUAL(t_result.dimension(1), 20);
    for (Index i = 0; i < t_result.size(); ++i) {
      VERIFY_IS_EQUAL(t_result.data()[i], Scalar(0));
    }
  }

  // Large contraction with bias addition on zero-sized contraction dimension:
  // {64, 0} * {0, 64} -> {64, 64}
  {
    Tensor<Scalar, 2, DataLayout> t_left_large(64, 0);
    Tensor<Scalar, 2, DataLayout> t_right_large(0, 64);
    Tensor<Scalar, 2, DataLayout> t_result_large(64, 64);
    t_result_large.setConstant(non_zero);

    Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};
    assign(t_result_large, t_left_large.contract(t_right_large, dims, AddBiasOutputKernel<Scalar>(bias)));

    VERIFY_IS_EQUAL(t_result_large.dimension(0), 64);
    VERIFY_IS_EQUAL(t_result_large.dimension(1), 64);
    for (Index i = 0; i < t_result_large.size(); ++i) {
      VERIFY_IS_EQUAL(t_result_large.data()[i], bias);
    }
  }

  // Multidimensional contraction with bias: {5, 0, 4} * {0, 3, 4} -> {5, 3}
  {
    Tensor<Scalar, 3, DataLayout> t_left(5, 0, 4);
    Tensor<Scalar, 3, DataLayout> t_right(0, 3, 4);
    Tensor<Scalar, 2, DataLayout> t_result(5, 3);
    t_result.setConstant(non_zero);

    Eigen::array<DimPair, 2> dims = {{DimPair(1, 0), DimPair(2, 2)}};
    assign(t_result, t_left.contract(t_right, dims, AddBiasOutputKernel<Scalar>(bias)));

    VERIFY_IS_EQUAL(t_result.dimension(0), 5);
    VERIFY_IS_EQUAL(t_result.dimension(1), 3);
    for (Index i = 0; i < t_result.dimension(0); ++i) {
      for (Index j = 0; j < t_result.dimension(1); ++j) {
        VERIFY_IS_EQUAL(t_result(i, j), bias);
      }
    }
  }

  // GEMV-shape contraction with bias (e.g. 1 column in RHS): {10, 0} * {0, 1} -> {10, 1}
  {
    Tensor<Scalar, 2, DataLayout> t_left(10, 0);
    Tensor<Scalar, 2, DataLayout> t_right(0, 1);
    Tensor<Scalar, 2, DataLayout> t_result(10, 1);
    t_result.setConstant(non_zero);

    Eigen::array<DimPair, 1> dims = {{DimPair(1, 0)}};
    assign(t_result, t_left.contract(t_right, dims, AddBiasOutputKernel<Scalar>(bias)));

    VERIFY_IS_EQUAL(t_result.dimension(0), 10);
    VERIFY_IS_EQUAL(t_result.dimension(1), 1);
    for (Index i = 0; i < t_result.size(); ++i) {
      VERIFY_IS_EQUAL(t_result.data()[i], bias);
    }
  }
}

// A rank-0 operand contributes no dimensions: scalar x vector, vector x scalar and scalar x scalar products.
template <int DataLayout, typename Assign>
void test_rank0_operand_contraction(const Assign& assign) {
  Tensor<float, 0, DataLayout> scalar1;
  Tensor<float, 0, DataLayout> scalar2;
  scalar1() = 3.0f;
  scalar2() = -2.0f;
  Tensor<float, 1, DataLayout> vector(5);
  vector.setRandom();
  const Eigen::array<DimPair, 0> no_dims;

  Tensor<float, 1, DataLayout> scalar_vector(5);
  assign(scalar_vector, scalar1.contract(vector, no_dims));
  Tensor<float, 1, DataLayout> vector_scalar(5);
  assign(vector_scalar, vector.contract(scalar2, no_dims));
  for (Index i = 0; i < vector.size(); ++i) {
    VERIFY_IS_APPROX(scalar_vector(i), 3.0f * vector(i));
    VERIFY_IS_APPROX(vector_scalar(i), -2.0f * vector(i));
  }

  Tensor<float, 0, DataLayout> scalar_scalar;
  assign(scalar_scalar, scalar1.contract(scalar2, no_dims));
  VERIFY_IS_APPROX(scalar_scalar(), -6.0f);
}

// Channel-indexed output kernel that validates output coordinates against the
// contraction's (m_i_size, m_j_size) contract and adds a per-channel bias.
template <typename Scalar>
struct ChannelBiasOutputKernel {
  const Scalar* bias;
  Index expected_i_size;
  Index expected_j_size;
  bool expected_swapped;

  template <typename StorageIndex, typename ResScalar>
  EIGEN_ALWAYS_INLINE void operator()(
      const Eigen::internal::blas_data_mapper<ResScalar, StorageIndex, Eigen::ColMajor>& output_mapper,
      const Eigen::TensorContractionParams& params, StorageIndex i, StorageIndex j, StorageIndex num_rows,
      StorageIndex num_cols) const {
    VERIFY_IS_EQUAL(params.swapped_arguments, expected_swapped);
    VERIFY(i >= 0 && j >= 0 && num_rows >= 0 && num_cols >= 0);
    VERIFY(i + num_rows <= expected_i_size && j + num_cols <= expected_j_size);
    for (StorageIndex c = 0; c < num_cols; ++c) {
      for (StorageIndex r = 0; r < num_rows; ++r) {
        output_mapper(r, c) += bias[i + r] + Scalar(j + c) * Scalar(0.125);
      }
    }
  }
};

template <int DataLayout, typename Scalar, typename Assign>
void test_gemv_const_and_output_kernel(const Assign& assign) {
  struct Shape {
    Index m;
    Index k;
    Index n;
  };
  const Shape shapes[] = {
      {1, 1, 1},     {1, 3, 16},  {1, 33, 1},  {1, 33, 65},  {1, 65, 129},
      {1, 257, 513}, {16, 3, 1},  {33, 65, 1}, {65, 129, 1}, {513, 257, 1},
  };
  const DimPair axes[] = {DimPair(1, 0), DimPair(1, 1), DimPair(0, 0), DimPair(0, 1)};

  for (const auto& s : shapes) {
    for (const auto& ax : axes) {
      const bool trans_a = (ax.first == 0);
      const bool trans_b = (ax.second == 1);
      const Index a_rows = trans_a ? s.k : s.m;
      const Index a_cols = trans_a ? s.m : s.k;
      const Index b_rows = trans_b ? s.n : s.k;
      const Index b_cols = trans_b ? s.k : s.n;

      Tensor<Scalar, 2, DataLayout> lhs(a_rows, a_cols);
      Tensor<Scalar, 2, DataLayout> rhs(b_rows, b_cols);
      lhs.setRandom();
      rhs.setRandom();

      Eigen::TensorMap<Tensor<const Scalar, 2, DataLayout>> const_lhs(lhs.data(), a_rows, a_cols);
      Eigen::TensorMap<Tensor<const Scalar, 2, DataLayout>> const_rhs(rhs.data(), b_rows, b_cols);

      using MapMat = Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, DataLayout>>;
      MapMat m_lhs(lhs.data(), a_rows, a_cols);
      MapMat m_rhs(rhs.data(), b_rows, b_cols);
      Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, DataLayout> m_ref(s.m, s.n);
      if (!trans_a && !trans_b) m_ref = m_lhs * m_rhs;
      if (!trans_a && trans_b) m_ref = m_lhs * m_rhs.transpose();
      if (trans_a && !trans_b) m_ref = m_lhs.transpose() * m_rhs;
      if (trans_a && trans_b) m_ref = m_lhs.transpose() * m_rhs.transpose();

      const Eigen::array<DimPair, 1> dims{{ax}};
      const Index expected_i_size = (DataLayout == Eigen::ColMajor) ? s.m : s.n;
      const Index expected_j_size = (DataLayout == Eigen::ColMajor) ? s.n : s.m;
      std::vector<Scalar> bias(static_cast<std::size_t>(expected_i_size));
      for (Index idx = 0; idx < expected_i_size; ++idx) {
        bias[static_cast<std::size_t>(idx)] = Scalar(1.0 + 0.25 * static_cast<double>(idx));
      }
      ChannelBiasOutputKernel<Scalar> output_kernel{bias.data(), expected_i_size, expected_j_size,
                                                    DataLayout == Eigen::RowMajor};

      Tensor<Scalar, 2, DataLayout> out(s.m, s.n);
      using Real = typename Eigen::NumTraits<Scalar>::Real;
      const Real tol = Real(Eigen::numext::maxi<Index>(32, s.k)) * Eigen::NumTraits<Scalar>::epsilon();

      const auto verify_out = [&](Scalar scale, bool with_bias) {
        for (Index r = 0; r < s.m; ++r) {
          for (Index c = 0; c < s.n; ++c) {
            Scalar expected = scale * m_ref(r, c);
            if (with_bias) {
              const Index i_idx = (DataLayout == Eigen::ColMajor) ? r : c;
              const Index j_idx = (DataLayout == Eigen::ColMajor) ? c : r;
              expected += bias[static_cast<std::size_t>(i_idx)] + Scalar(j_idx) * Scalar(0.125);
            }
            VERIFY(Eigen::internal::isApprox(out(r, c), expected, tol));
          }
        }
      };

      const auto run_case = [&](const auto& expr, Scalar scale, bool with_bias, bool forbid_malloc) {
        out.setConstant(Eigen::NumTraits<Scalar>::quiet_NaN());
        assign(out, expr, forbid_malloc);
        verify_out(scale, with_bias);
      };
      run_case(lhs.contract(rhs, dims), Scalar(1), false, true);
      run_case(const_lhs.contract(const_rhs, dims), Scalar(1), false, true);
      run_case(lhs.contract(rhs, dims, output_kernel), Scalar(1), true, true);
      run_case(const_lhs.contract(const_rhs, dims, output_kernel), Scalar(1), true, true);
      if (s.m <= 33 && s.k <= 65 && s.n <= 65) {
        // Non-direct operand expressions force evalGemv / evalGemm fallback with output kernel.
        run_case((lhs + lhs).contract(rhs, dims, output_kernel), Scalar(2), true, false);
        run_case(lhs.contract(rhs + rhs, dims, output_kernel), Scalar(2), true, false);
        // Mixed const and non-const direct inputs remain allocation-free.
        run_case(const_lhs.contract(rhs, dims, output_kernel), Scalar(1), true, true);
        run_case(lhs.contract(const_rhs, dims, output_kernel), Scalar(1), true, true);
      }
    }
  }
}

}  // namespace tensor_test

#endif  // EIGEN_TENSOR_CONTRACTION_TEST_HELPERS_H
