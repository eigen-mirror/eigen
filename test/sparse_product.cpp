// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2011 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

static long int nb_temporaries;

inline void on_temporary_creation() {
  // here's a great place to set a breakpoint when debugging failures in this test!
  nb_temporaries++;
}

#define EIGEN_SPARSE_CREATE_TEMPORARY_PLUGIN \
  { on_temporary_creation(); }

static long int nb_dense_temporaries;

inline void on_dense_temporary_creation(long int size, int) {
  if (size != 0) nb_dense_temporaries++;
}

#define EIGEN_DENSE_STORAGE_CTOR_PLUGIN \
  { on_dense_temporary_creation(size, Size); }

static long long max_sparse_reallocation;

#define EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN \
  if (static_cast<long long>(size) > max_sparse_reallocation) max_sparse_reallocation = static_cast<long long>(size);

#include "sparse.h"
#include "sparse_test_helpers.h"
#include <map>
#include <set>
#include <functional>

#define EIGEN_TEST_ANNOYING_SCALAR_DONT_THROW
#include "AnnoyingScalar.h"
#include "NonCommutativeScalar.h"

#define VERIFY_EVALUATION_COUNT(XPR, N)                                                   \
  {                                                                                       \
    nb_temporaries = 0;                                                                   \
    CALL_SUBTEST(XPR);                                                                    \
    if (nb_temporaries != N) std::cerr << "nb_temporaries == " << nb_temporaries << "\n"; \
    VERIFY((#XPR) && nb_temporaries == N);                                                \
  }

template <typename Lhs, typename Rhs, typename = void>
struct has_product : std::false_type {};

template <typename Lhs, typename Rhs>
struct has_product<Lhs, Rhs, internal::void_t<decltype(std::declval<const Lhs&>() * std::declval<const Rhs&>())>>
    : std::true_type {};

template <typename SparseMatrixType>
void sparse_structured_view_product_sfinae() {
  using Scalar = typename SparseMatrixType::Scalar;
  using DenseMatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVectorType = Matrix<Scalar, Dynamic, 1>;
  using TriangularViewType = decltype(std::declval<SparseMatrixType&>().template triangularView<Lower>());
  using SelfAdjointViewType = decltype(std::declval<SparseMatrixType&>().template selfadjointView<Lower>());
  using DiagonalType = decltype(std::declval<const DenseVectorType&>().asDiagonal());

  STATIC_CHECK((has_product<TriangularViewType, SparseMatrixType>::value));
  STATIC_CHECK((has_product<SparseMatrixType, TriangularViewType>::value));
  STATIC_CHECK((has_product<TriangularViewType, DenseMatrixType>::value));
  STATIC_CHECK((has_product<DenseMatrixType, TriangularViewType>::value));
  STATIC_CHECK((has_product<TriangularViewType, DiagonalType>::value));
  STATIC_CHECK((has_product<DiagonalType, TriangularViewType>::value));

  STATIC_CHECK((has_product<SelfAdjointViewType, SparseMatrixType>::value));
  STATIC_CHECK((has_product<SparseMatrixType, SelfAdjointViewType>::value));
  STATIC_CHECK((has_product<SelfAdjointViewType, DenseMatrixType>::value));
  STATIC_CHECK((has_product<DenseMatrixType, SelfAdjointViewType>::value));
  STATIC_CHECK((has_product<SelfAdjointViewType, DiagonalType>::value));
  STATIC_CHECK((has_product<DiagonalType, SelfAdjointViewType>::value));
}

template <typename StorageIndex>
void sparse_product_with_storage_order_traits() {
  using ColMat = SparseMatrix<double, ColMajor, StorageIndex>;
  using RowMat = SparseMatrix<double, RowMajor, StorageIndex>;
  using ColVec = SparseVector<double, ColMajor, StorageIndex>;
  using RowVec = SparseVector<double, RowMajor, StorageIndex>;
  using TransposedCol = Transpose<const ColMat>;
  using TransposedRow = Transpose<const RowMat>;
  using CrossOrderIndex = std::conditional_t<(sizeof(StorageIndex) < sizeof(int)), Index, StorageIndex>;

  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<ColMat, ColMajor>::type,
                             SparseMatrix<double, ColMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<ColMat, RowMajor>::type,
                             SparseMatrix<double, RowMajor, CrossOrderIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<RowMat, RowMajor>::type,
                             SparseMatrix<double, RowMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<RowMat, ColMajor>::type,
                             SparseMatrix<double, ColMajor, CrossOrderIndex>>::value));

  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<ColVec, ColMajor>::type,
                             SparseMatrix<double, ColMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<ColVec, RowMajor>::type,
                             SparseMatrix<double, RowMajor, CrossOrderIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<RowVec, RowMajor>::type,
                             SparseMatrix<double, RowMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<RowVec, ColMajor>::type,
                             SparseMatrix<double, ColMajor, CrossOrderIndex>>::value));

  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<TransposedCol, RowMajor>::type,
                             SparseMatrix<double, RowMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<TransposedCol, ColMajor>::type,
                             SparseMatrix<double, ColMajor, CrossOrderIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<TransposedRow, ColMajor>::type,
                             SparseMatrix<double, ColMajor, StorageIndex>>::value));
  STATIC_CHECK((std::is_same<typename internal::sparse_product_with_storage_order<TransposedRow, RowMajor>::type,
                             SparseMatrix<double, RowMajor, CrossOrderIndex>>::value));
}

// sparse ?= sparse * sparse on random operands, with the destination as an addend of the product. Kept out of
// sparse_product(), whose parts compile together (see EigenTestPartGroups.cmake).
template <typename SparseMatrixType>
void sparse_product_add_assign_random() {
  Index n = 100;
  const Index rows = internal::random<Index>(1, n);
  const Index cols = internal::random<Index>(1, n);
  const Index depth = internal::random<Index>(1, n);
  using Scalar = typename SparseMatrixType::Scalar;
  using StorageIndex = typename SparseMatrixType::StorageIndex;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  double density = (std::max)(8. / (rows * cols), 0.2);
  Scalar s1 = internal::random<Scalar>();
  Scalar s2 = internal::random<Scalar>();
  DenseMatrix refMat2 = DenseMatrix::Zero(rows, depth), refMat2t = DenseMatrix::Zero(depth, rows);
  DenseMatrix refMat3 = DenseMatrix::Zero(depth, cols), refMat3t = DenseMatrix::Zero(cols, depth);
  DenseMatrix refMat4 = DenseMatrix::Zero(rows, cols), refMat6 = DenseMatrix::Zero(rows, rows);
  SparseMatrixType m2(rows, depth), m2t(depth, rows), m3(depth, cols), m3t(cols, depth), m4(rows, cols), m6(rows, rows);
  initSparse(density, refMat2, m2);
  initSparse(density, refMat2t, m2t);
  initSparse(density, refMat3, m3);
  initSparse(density, refMat3t, m3t);
  initSparse(density, refMat4, m4);
  initSparse(density, refMat6, m6);

  VERIFY_IS_APPROX(m4 += m2 * m3, refMat4 += refMat2 * refMat3);
  VERIFY_IS_APPROX(m4 -= m2 * m3t.transpose(), refMat4 -= refMat2 * refMat3t.transpose());
  VERIFY_IS_APPROX(m4 += m2t.transpose() * m3, refMat4 += refMat2t.transpose() * refMat3);
  VERIFY_IS_APPROX(m4 -= m2t.transpose() * m3t.transpose(), refMat4 -= refMat2t.transpose() * refMat3t.transpose());
  VERIFY_IS_APPROX(m4 += s1 * (m2 * m3), refMat4 += s1 * (refMat2 * refMat3));
  VERIFY_IS_APPROX(m4 -= (m2 * m3) * s2, refMat4 -= (refMat2 * refMat3) * s2);
  VERIFY_IS_APPROX(m4 += s1 * m2 * m3, refMat4 += s1 * refMat2 * refMat3);
  VERIFY_IS_APPROX(m4 -= (m2 + m2) * m3, refMat4 -= (refMat2 + refMat2) * refMat3);
  VERIFY_IS_APPROX(m6 += m6 * m6, refMat6 += refMat6 * refMat6);
  VERIFY_IS_APPROX(m6 -= m6.transpose() * m6, refMat6 -= refMat6.transpose() * refMat6);
  m4.reserve(Matrix<StorageIndex, Dynamic, 1>::Constant(m4.outerSize(), 2));
  VERIFY(!m4.isCompressed());
  VERIFY_IS_APPROX(m4 += m2 * m3, refMat4 += refMat2 * refMat3);
  VERIFY(m4.isCompressed());
  VERIFY_IS_EQUAL(m4.innerIndicesAreSorted(), m4.outerSize());

#ifndef EIGEN_SPARSE_PRODUCT_IGNORE_TEMPORARY_COUNT
  if (!SparseMatrixType::IsRowMajor) {
    VERIFY_EVALUATION_COUNT(m4 += m2 * m3, 0);
    VERIFY_EVALUATION_COUNT(m4 -= m2 * m3, 0);
    VERIFY_EVALUATION_COUNT(m4 += s1 * (m2 * m3), 0);
    VERIFY_EVALUATION_COUNT(m4 -= (m2 * m3) * s1, 0);
  }
#endif
}

template <typename SparseMatrixType>
void sparse_product() {
  using StorageIndex = typename SparseMatrixType::StorageIndex;
  Index n = 100;
  const Index rows = internal::random<Index>(1, n);
  const Index cols = internal::random<Index>(1, n);
  const Index depth = internal::random<Index>(1, n);
  using Scalar = typename SparseMatrixType::Scalar;
  enum { Flags = SparseMatrixType::Flags };

  double density = (std::max)(8. / (rows * cols), 0.2);
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVector = Matrix<Scalar, Dynamic, 1>;
  using RowDenseVector = Matrix<Scalar, 1, Dynamic>;
  using ColSpVector = SparseVector<Scalar, 0, StorageIndex>;
  using RowSpVector = SparseVector<Scalar, RowMajor, StorageIndex>;

  Scalar s1 = internal::random<Scalar>();
  Scalar s2 = internal::random<Scalar>();

  // test matrix-matrix product
  {
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, depth);
    DenseMatrix refMat2t = DenseMatrix::Zero(depth, rows);
    DenseMatrix refMat3 = DenseMatrix::Zero(depth, cols);
    DenseMatrix refMat3t = DenseMatrix::Zero(cols, depth);
    DenseMatrix refMat4 = DenseMatrix::Zero(rows, cols);
    DenseMatrix refMat4t = DenseMatrix::Zero(cols, rows);
    DenseMatrix refMat5 = DenseMatrix::Random(depth, cols);
    DenseMatrix refMat6 = DenseMatrix::Random(rows, rows);
    DenseMatrix dm4 = DenseMatrix::Zero(rows, rows);
    //     DenseVector dv1 = DenseVector::Random(rows);
    SparseMatrixType m2(rows, depth);
    SparseMatrixType m2t(depth, rows);
    SparseMatrixType m3(depth, cols);
    SparseMatrixType m3t(cols, depth);
    SparseMatrixType m4(rows, cols);
    SparseMatrixType m4t(cols, rows);
    SparseMatrixType m6(rows, rows);
    initSparse(density, refMat2, m2);
    initSparse(density, refMat2t, m2t);
    initSparse(density, refMat3, m3);
    initSparse(density, refMat3t, m3t);
    initSparse(density, refMat4, m4);
    initSparse(density, refMat4t, m4t);
    initSparse(density, refMat6, m6);

    //     int c = internal::random<int>(0,depth-1);

    // sparse * sparse
    VERIFY_IS_APPROX(m4 = m2 * m3, refMat4 = refMat2 * refMat3);
    VERIFY_IS_APPROX(m4 = m2t.transpose() * m3, refMat4 = refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(m4 = m2t.transpose() * m3t.transpose(), refMat4 = refMat2t.transpose() * refMat3t.transpose());
    VERIFY_IS_APPROX(m4 = m2 * m3t.transpose(), refMat4 = refMat2 * refMat3t.transpose());

    VERIFY_IS_APPROX(m4 = m2 * m3 / s1, refMat4 = refMat2 * refMat3 / s1);
    VERIFY_IS_APPROX(m4 = m2 * m3 * s1, refMat4 = refMat2 * refMat3 * s1);
    VERIFY_IS_APPROX(m4 = s2 * m2 * m3 * s1, refMat4 = s2 * refMat2 * refMat3 * s1);
    VERIFY_IS_APPROX(m4 = (m2 + m2) * m3, refMat4 = (refMat2 + refMat2) * refMat3);
    VERIFY_IS_APPROX(m4 = m2 * m3.leftCols(cols / 2), refMat4 = refMat2 * refMat3.leftCols(cols / 2));
    VERIFY_IS_APPROX(m4 = m2 * (m3 + m3).leftCols(cols / 2),
                     refMat4 = refMat2 * (refMat3 + refMat3).leftCols(cols / 2));

    VERIFY_IS_APPROX(m4 = (m2 * m3).pruned(0), refMat4 = refMat2 * refMat3);
    VERIFY_IS_APPROX(m4 = (m2t.transpose() * m3).pruned(0), refMat4 = refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(m4 = (m2t.transpose() * m3t.transpose()).pruned(0),
                     refMat4 = refMat2t.transpose() * refMat3t.transpose());
    VERIFY_IS_APPROX(m4 = (m2 * m3t.transpose()).pruned(0), refMat4 = refMat2 * refMat3t.transpose());

#ifndef EIGEN_SPARSE_PRODUCT_IGNORE_TEMPORARY_COUNT
    // make sure the right product implementation is called:
    if (!SparseMatrixType::IsRowMajor) {
      VERIFY_EVALUATION_COUNT(m4 = m2 * m3, 0);  // the product is sorted as computed, and moved into m4.
      // Pruned as computed, and moved into m4.
      VERIFY_EVALUATION_COUNT(m4 = (m2 * m3).pruned(0), 0);
      VERIFY_EVALUATION_COUNT(m4 = (m2 * m3).eval().pruned(0), 2);
    }
#endif

    // and that pruning is effective:
    {
      DenseMatrix Ad(2, 2);
      Ad << -1, 1, 1, 1;
      SparseMatrixType As(Ad.sparseView()), B(2, 2);
      VERIFY_IS_EQUAL((As * As.transpose()).eval().nonZeros(), 4);
      VERIFY_IS_EQUAL((Ad * Ad.transpose()).eval().sparseView().eval().nonZeros(), 2);
      VERIFY_IS_EQUAL((As * As.transpose()).pruned(1e-6).eval().nonZeros(), 2);
    }

    // dense ?= sparse * sparse
    VERIFY_IS_APPROX(dm4 = m2 * m3, refMat4 = refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 += m2 * m3, refMat4 += refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 -= m2 * m3, refMat4 -= refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 = m2t.transpose() * m3, refMat4 = refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(dm4 += m2t.transpose() * m3, refMat4 += refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(dm4 -= m2t.transpose() * m3, refMat4 -= refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(dm4 = m2t.transpose() * m3t.transpose(), refMat4 = refMat2t.transpose() * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 += m2t.transpose() * m3t.transpose(), refMat4 += refMat2t.transpose() * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 -= m2t.transpose() * m3t.transpose(), refMat4 -= refMat2t.transpose() * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 = m2 * m3t.transpose(), refMat4 = refMat2 * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 += m2 * m3t.transpose(), refMat4 += refMat2 * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 -= m2 * m3t.transpose(), refMat4 -= refMat2 * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 = m2 * m3 * s1, refMat4 = refMat2 * refMat3 * s1);

    // test aliasing
    m4 = m2;
    refMat4 = refMat2;
    VERIFY_IS_APPROX(m4 = m4 * m3, refMat4 = refMat4 * refMat3);

    // sparse * dense matrix
    VERIFY_IS_APPROX(dm4 = m2 * refMat3, refMat4 = refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 = m2 * refMat3t.transpose(), refMat4 = refMat2 * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 = m2t.transpose() * refMat3, refMat4 = refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(dm4 = m2t.transpose() * refMat3t.transpose(),
                     refMat4 = refMat2t.transpose() * refMat3t.transpose());

    VERIFY_IS_APPROX(dm4 = dm4 + m2 * refMat3, refMat4 = refMat4 + refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 += m2 * refMat3, refMat4 += refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 -= m2 * refMat3, refMat4 -= refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4.noalias() += m2 * refMat3, refMat4 += refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4.noalias() -= m2 * refMat3, refMat4 -= refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 = m2 * (refMat3 + refMat3), refMat4 = refMat2 * (refMat3 + refMat3));
    VERIFY_IS_APPROX(dm4 = m2t.transpose() * (refMat3 + refMat5) * 0.5,
                     refMat4 = refMat2t.transpose() * (refMat3 + refMat5) * 0.5);

    // sparse * dense expression without DirectAccessBit (e.g. CwiseNullaryOp)
    VERIFY_IS_APPROX(dm4 = m2 * DenseMatrix::Constant(depth, cols, s1),
                     refMat4 = refMat2 * DenseMatrix::Constant(depth, cols, s1));
    VERIFY_IS_APPROX(dm4 = m2 * DenseMatrix::Zero(depth, cols), refMat4 = refMat2 * DenseMatrix::Zero(depth, cols));

    // sparse * dense vector
    VERIFY_IS_APPROX(dm4.col(0) = m2 * refMat3.col(0), refMat4.col(0) = refMat2 * refMat3.col(0));
    VERIFY_IS_APPROX(dm4.col(0) = m2 * refMat3t.transpose().col(0),
                     refMat4.col(0) = refMat2 * refMat3t.transpose().col(0));
    VERIFY_IS_APPROX(dm4.col(0) = m2t.transpose() * refMat3.col(0),
                     refMat4.col(0) = refMat2t.transpose() * refMat3.col(0));
    VERIFY_IS_APPROX(dm4.col(0) = m2t.transpose() * refMat3t.transpose().col(0),
                     refMat4.col(0) = refMat2t.transpose() * refMat3t.transpose().col(0));

    // dense * sparse
    VERIFY_IS_APPROX(dm4 = refMat2 * m3, refMat4 = refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 = dm4 + refMat2 * m3, refMat4 = refMat4 + refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 += refMat2 * m3, refMat4 += refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 -= refMat2 * m3, refMat4 -= refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4.noalias() += refMat2 * m3, refMat4 += refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4.noalias() -= refMat2 * m3, refMat4 -= refMat2 * refMat3);
    VERIFY_IS_APPROX(dm4 = refMat2 * m3t.transpose(), refMat4 = refMat2 * refMat3t.transpose());
    VERIFY_IS_APPROX(dm4 = refMat2t.transpose() * m3, refMat4 = refMat2t.transpose() * refMat3);
    VERIFY_IS_APPROX(dm4 = refMat2t.transpose() * m3t.transpose(),
                     refMat4 = refMat2t.transpose() * refMat3t.transpose());

    // sparse * dense and dense * sparse outer product
    {
      Index c = internal::random<Index>(0, depth - 1);
      Index r = internal::random<Index>(0, rows - 1);
      Index c1 = internal::random<Index>(0, cols - 1);
      Index r1 = internal::random<Index>(0, depth - 1);
      DenseMatrix dm5 = DenseMatrix::Random(depth, cols);

      VERIFY_IS_APPROX(m4 = m2.col(c) * dm5.col(c1).transpose(), refMat4 = refMat2.col(c) * dm5.col(c1).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(m4 = m2.middleCols(c, 1) * dm5.col(c1).transpose(),
                       refMat4 = refMat2.col(c) * dm5.col(c1).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = m2.col(c) * dm5.col(c1).transpose(), refMat4 = refMat2.col(c) * dm5.col(c1).transpose());

      VERIFY_IS_APPROX(m4 = dm5.col(c1) * m2.col(c).transpose(), refMat4 = dm5.col(c1) * refMat2.col(c).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(m4 = dm5.col(c1) * m2.middleCols(c, 1).transpose(),
                       refMat4 = dm5.col(c1) * refMat2.col(c).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = dm5.col(c1) * m2.col(c).transpose(), refMat4 = dm5.col(c1) * refMat2.col(c).transpose());

      VERIFY_IS_APPROX(m4 = dm5.row(r1).transpose() * m2.col(c).transpose(),
                       refMat4 = dm5.row(r1).transpose() * refMat2.col(c).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = dm5.row(r1).transpose() * m2.col(c).transpose(),
                       refMat4 = dm5.row(r1).transpose() * refMat2.col(c).transpose());

      VERIFY_IS_APPROX(m4 = m2.row(r).transpose() * dm5.col(c1).transpose(),
                       refMat4 = refMat2.row(r).transpose() * dm5.col(c1).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(m4 = m2.middleRows(r, 1).transpose() * dm5.col(c1).transpose(),
                       refMat4 = refMat2.row(r).transpose() * dm5.col(c1).transpose());
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = m2.row(r).transpose() * dm5.col(c1).transpose(),
                       refMat4 = refMat2.row(r).transpose() * dm5.col(c1).transpose());

      VERIFY_IS_APPROX(m4 = dm5.col(c1) * m2.row(r), refMat4 = dm5.col(c1) * refMat2.row(r));
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(m4 = dm5.col(c1) * m2.middleRows(r, 1), refMat4 = dm5.col(c1) * refMat2.row(r));
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = dm5.col(c1) * m2.row(r), refMat4 = dm5.col(c1) * refMat2.row(r));

      VERIFY_IS_APPROX(m4 = dm5.row(r1).transpose() * m2.row(r), refMat4 = dm5.row(r1).transpose() * refMat2.row(r));
      VERIFY_IS_EQUAL(m4.nonZeros(), (refMat4.array() != 0).count());
      VERIFY_IS_APPROX(dm4 = dm5.row(r1).transpose() * m2.row(r), refMat4 = dm5.row(r1).transpose() * refMat2.row(r));
    }

    VERIFY_IS_APPROX(m6 = m6 * m6, refMat6 = refMat6 * refMat6);

    // sparse matrix * sparse vector
    ColSpVector cv0(cols), cv1;
    DenseVector dcv0(cols), dcv1;
    initSparse(2 * density, dcv0, cv0);

    RowSpVector rv0(depth), rv1;
    RowDenseVector drv0(depth), drv1(rv1);
    initSparse(2 * density, drv0, rv0);

    VERIFY_IS_APPROX(cv1 = m3 * cv0, dcv1 = refMat3 * dcv0);
    VERIFY_IS_APPROX(rv1 = rv0 * m3, drv1 = drv0 * refMat3);
    VERIFY_IS_APPROX(cv1 = m3t.adjoint() * cv0, dcv1 = refMat3t.adjoint() * dcv0);
    VERIFY_IS_APPROX(cv1 = rv0 * m3, dcv1 = drv0 * refMat3);
    VERIFY_IS_APPROX(rv1 = m3 * cv0, drv1 = refMat3 * dcv0);
  }

  // test matrix - diagonal product
  {
    DenseMatrix refM2 = DenseMatrix::Zero(rows, cols);
    DenseMatrix refM3 = DenseMatrix::Zero(rows, cols);
    DenseMatrix d3 = DenseMatrix::Zero(rows, cols);
    DiagonalMatrix<Scalar, Dynamic> d1(DenseVector::Random(cols));
    DiagonalMatrix<Scalar, Dynamic> d2(DenseVector::Random(rows));
    SparseMatrixType m2(rows, cols);
    SparseMatrixType m3(rows, cols);
    initSparse<Scalar>(density, refM2, m2);
    initSparse<Scalar>(density, refM3, m3);
    VERIFY_IS_APPROX(m3 = m2 * d1, refM3 = refM2 * d1);
    VERIFY_IS_APPROX(m3 = m2.transpose() * d2, refM3 = refM2.transpose() * d2);
    VERIFY_IS_APPROX(m3 = d2 * m2, refM3 = d2 * refM2);
    VERIFY_IS_APPROX(m3 = d1 * m2.transpose(), refM3 = d1 * refM2.transpose());

    // also check with a SparseWrapper:
    DenseVector v1 = DenseVector::Random(cols);
    DenseVector v2 = DenseVector::Random(rows);
    DenseVector v3 = DenseVector::Random(rows);
    VERIFY_IS_APPROX(m3 = m2 * v1.asDiagonal(), refM3 = refM2 * v1.asDiagonal());
    VERIFY_IS_APPROX(m3 = m2.transpose() * v2.asDiagonal(), refM3 = refM2.transpose() * v2.asDiagonal());
    VERIFY_IS_APPROX(m3 = v2.asDiagonal() * m2, refM3 = v2.asDiagonal() * refM2);
    VERIFY_IS_APPROX(m3 = v1.asDiagonal() * m2.transpose(), refM3 = v1.asDiagonal() * refM2.transpose());

    VERIFY_IS_APPROX(m3 = v2.asDiagonal() * m2 * v1.asDiagonal(), refM3 = v2.asDiagonal() * refM2 * v1.asDiagonal());

    VERIFY_IS_APPROX(v2 = m2 * v1.asDiagonal() * v1, refM2 * v1.asDiagonal() * v1);
    VERIFY_IS_APPROX(v3 = v2.asDiagonal() * m2 * v1, v2.asDiagonal() * refM2 * v1);

    // A diagonal without LinearAccessBit: a row vector minus a one-row block of runtime shape.
    const Matrix<Scalar, Dynamic, Dynamic, ColMajor> b1 = DenseMatrix::Random(2, cols);
    const Matrix<Scalar, Dynamic, Dynamic, ColMajor> b2 = DenseMatrix::Random(2, rows);
    const RowDenseVector r1 = RowDenseVector::Random(cols), r2 = RowDenseVector::Random(rows);
    VERIFY_IS_APPROX(m3 = m2 * (r1 - b1.block(1, 0, 1, cols)).asDiagonal(),
                     refM3 = refM2 * (r1 - b1.row(1)).asDiagonal());
    VERIFY_IS_APPROX(m3 = (r2 - b2.block(1, 0, 1, rows)).asDiagonal() * m2,
                     refM3 = (r2 - b2.row(1)).asDiagonal() * refM2);

    // evaluate to a dense matrix to check the .row() and .col() iterator functions
    VERIFY_IS_APPROX(d3 = m2 * d1, refM3 = refM2 * d1);
    VERIFY_IS_APPROX(d3 = m2.transpose() * d2, refM3 = refM2.transpose() * d2);
    VERIFY_IS_APPROX(d3 = d2 * m2, refM3 = d2 * refM2);
    VERIFY_IS_APPROX(d3 = d1 * m2.transpose(), refM3 = d1 * refM2.transpose());
  }

  // test self-adjoint and triangular-view products
  {
    DenseMatrix b = DenseMatrix::Random(rows, rows);
    DenseMatrix x = DenseMatrix::Random(rows, rows);
    DenseMatrix refX = DenseMatrix::Random(rows, rows);
    DenseMatrix refUp = DenseMatrix::Zero(rows, rows);
    DenseMatrix refLo = DenseMatrix::Zero(rows, rows);
    DenseMatrix refS = DenseMatrix::Zero(rows, rows);
    DenseMatrix refA = DenseMatrix::Zero(rows, rows);
    SparseMatrixType mUp(rows, rows);
    SparseMatrixType mLo(rows, rows);
    SparseMatrixType mS(rows, rows);
    SparseMatrixType mA(rows, rows);
    initSparse<Scalar>(density, refA, mA);
    initSparse<Scalar>(density, refUp, mUp, ForceRealDiag | /*ForceNonZeroDiag|*/ MakeUpperTriangular);
    if (refUp.isZero()) {
      refUp(0, 0) = Scalar(1);
      mUp.coeffRef(0, 0) = Scalar(1);
    }
    refLo = refUp.adjoint();
    mLo = mUp.adjoint();
    refS = refUp + refLo;
    refS.diagonal() *= 0.5;
    mS = mUp + mLo;
    // TODO be able to address the diagonal....
    for (int k = 0; k < mS.outerSize(); ++k)
      for (typename SparseMatrixType::InnerIterator it(mS, k); it; ++it)
        if (it.index() == k) it.valueRef() *= Scalar(0.5);

    VERIFY_IS_APPROX(refS.adjoint(), refS);
    VERIFY_IS_APPROX(mS.adjoint(), mS);
    VERIFY_IS_APPROX(mS, refS);
    VERIFY_IS_APPROX(x = mS * b, refX = refS * b);

    // sparse selfadjointView with dense matrices
    VERIFY_IS_APPROX(x = mUp.template selfadjointView<Upper>() * b, refX = refS * b);
    VERIFY_IS_APPROX(x = mLo.template selfadjointView<Lower>() * b, refX = refS * b);
    VERIFY_IS_APPROX(x = mS.template selfadjointView<Upper | Lower>() * b, refX = refS * b);

    VERIFY_IS_APPROX(x = b * mUp.template selfadjointView<Upper>(), refX = b * refS);
    VERIFY_IS_APPROX(x = b * mLo.template selfadjointView<Lower>(), refX = b * refS);
    VERIFY_IS_APPROX(x = b * mS.template selfadjointView<Upper | Lower>(), refX = b * refS);

    VERIFY_IS_APPROX(x.noalias() += mUp.template selfadjointView<Upper>() * b, refX += refS * b);
    VERIFY_IS_APPROX(x.noalias() -= mLo.template selfadjointView<Lower>() * b, refX -= refS * b);
    VERIFY_IS_APPROX(x.noalias() += mS.template selfadjointView<Upper | Lower>() * b, refX += refS * b);

    DenseVector scale = DenseVector::Random(rows);
    VERIFY_IS_APPROX(x = mLo.template selfadjointView<Lower>() * scale.asDiagonal(), refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(x = scale.asDiagonal() * mLo.template selfadjointView<Lower>(), refX = scale.asDiagonal() * refS);
    VERIFY_IS_APPROX(x = mUp.template selfadjointView<Upper>() * scale.asDiagonal(), refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(x = scale.asDiagonal() * mUp.template selfadjointView<Upper>(), refX = scale.asDiagonal() * refS);
    VERIFY_IS_APPROX(x = mS.template selfadjointView<Upper | Lower>() * scale.asDiagonal(),
                     refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(x = scale.asDiagonal() * mS.template selfadjointView<Upper | Lower>(),
                     refX = scale.asDiagonal() * refS);
    // A diagonal without linear access.
    const DenseVector reversed = scale.reverse();
    VERIFY_IS_APPROX(x = mLo.template selfadjointView<Lower>() * scale.reverse().asDiagonal(),
                     refX = refS * reversed.asDiagonal());
    VERIFY_IS_APPROX(x = scale.reverse().asDiagonal() * mUp.template selfadjointView<Upper>(),
                     refX = reversed.asDiagonal() * refS);

    // sparse selfadjointView with sparse matrices
    SparseMatrixType mSres(rows, rows);
    VERIFY_IS_APPROX(mSres = mLo.template selfadjointView<Lower>() * mS,
                     refX = refLo.template selfadjointView<Lower>() * refS);
    VERIFY_IS_APPROX(mSres = mS * mLo.template selfadjointView<Lower>(),
                     refX = refS * refLo.template selfadjointView<Lower>());
    VERIFY_IS_APPROX(mSres = mLo.template selfadjointView<Lower>() * scale.asDiagonal(),
                     refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(mSres = scale.asDiagonal() * mLo.template selfadjointView<Lower>(),
                     refX = scale.asDiagonal() * refS);
    VERIFY_IS_APPROX(mSres = mUp.template selfadjointView<Upper>() * scale.asDiagonal(),
                     refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(mSres = scale.asDiagonal() * mUp.template selfadjointView<Upper>(),
                     refX = scale.asDiagonal() * refS);
    VERIFY_IS_APPROX(mSres = mS.template selfadjointView<Upper | Lower>() * scale.asDiagonal(),
                     refX = refS * scale.asDiagonal());
    VERIFY_IS_APPROX(mSres = scale.asDiagonal() * mS.template selfadjointView<Upper | Lower>(),
                     refX = scale.asDiagonal() * refS);

    // A diagonal without LinearAccessBit, next to a self-adjoint view and a sparse vector.
    {
      const Matrix<Scalar, Dynamic, Dynamic, ColMajor> blocks = DenseMatrix::Random(rows, rows);
      const auto colDiag = (scale - blocks.block(0, 1 % rows, rows, 1)).asDiagonal();
      const auto rowDiag = (scale.transpose() - blocks.block(1 % rows, 0, 1, rows)).asDiagonal();
      const DenseMatrix refColDiag = DenseVector(scale - blocks.col(1 % rows)).asDiagonal().toDenseMatrix();
      const DenseMatrix refRowDiag =
          RowDenseVector(scale.transpose() - blocks.row(1 % rows)).asDiagonal().toDenseMatrix();
      VERIFY_IS_APPROX(mSres = mLo.template selfadjointView<Lower>() * rowDiag, refX = refS * refRowDiag);
      VERIFY_IS_APPROX(mSres = colDiag * mUp.template selfadjointView<Upper>(), refX = refColDiag * refS);
      const ColSpVector spCol = mS.col(0);
      const RowSpVector spRow = mS.row(0);
      SparseMatrix<Scalar, RowMajor, StorageIndex> rowRes(1, rows);
      SparseMatrix<Scalar, ColMajor, StorageIndex> colRes(rows, 1);
      VERIFY_IS_APPROX(rowRes = spRow * rowDiag, refX = refS.row(0) * refRowDiag);
      VERIFY_IS_APPROX(colRes = colDiag * spCol, refX = refColDiag * refS.col(0));
    }

    // sparse triangularView with dense matrices
    VERIFY_IS_APPROX(x = mA.template triangularView<Upper>() * b, refX = refA.template triangularView<Upper>() * b);
    VERIFY_IS_APPROX(x = mA.template triangularView<Lower>() * b, refX = refA.template triangularView<Lower>() * b);
    VERIFY_IS_APPROX(x = b * mA.template triangularView<Upper>(), refX = b * refA.template triangularView<Upper>());
    VERIFY_IS_APPROX(x = b * mA.template triangularView<Lower>(), refX = b * refA.template triangularView<Lower>());

    // sparse triangularView with sparse matrices
    VERIFY_IS_APPROX(mSres = mA.template triangularView<Lower>() * mS,
                     refX = refA.template triangularView<Lower>() * refS);
    VERIFY_IS_APPROX(mSres = mS * mA.template triangularView<Lower>(),
                     refX = refS * refA.template triangularView<Lower>());
    VERIFY_IS_APPROX(mSres = mA.template triangularView<Upper>() * mS,
                     refX = refA.template triangularView<Upper>() * refS);
    VERIFY_IS_APPROX(mSres = mS * mA.template triangularView<Upper>(),
                     refX = refS * refA.template triangularView<Upper>());

    VERIFY_IS_APPROX(mSres = mA.template triangularView<UnitLower>() * scale.asDiagonal(),
                     refX = DenseMatrix(refA.template triangularView<UnitLower>()) * scale.asDiagonal());
    VERIFY_IS_APPROX(mSres = scale.asDiagonal() * mA.template triangularView<UnitLower>(),
                     refX = scale.asDiagonal() * DenseMatrix(refA.template triangularView<UnitLower>()));
    VERIFY_IS_APPROX(mSres = mA.template triangularView<UnitUpper>() * scale.asDiagonal(),
                     refX = DenseMatrix(refA.template triangularView<UnitUpper>()) * scale.asDiagonal());
    VERIFY_IS_APPROX(mSres = scale.asDiagonal() * mA.template triangularView<UnitUpper>(),
                     refX = scale.asDiagonal() * DenseMatrix(refA.template triangularView<UnitUpper>()));
  }
}

// New test for Bug in SparseTimeDenseProduct
template <typename SparseMatrixType, typename DenseMatrixType>
void sparse_product_regression_test() {
  // This code does not compile with afflicted versions of the bug
  SparseMatrixType sm1(3, 2);
  DenseMatrixType m2(2, 2);
  sm1.setZero();
  m2.setZero();

  DenseMatrixType m3 = sm1 * m2;

  // This code produces a segfault with afflicted versions of another SparseTimeDenseProduct
  // bug

  SparseMatrixType sm2(20000, 2);
  sm2.setZero();
  DenseMatrixType m4(sm2 * m2);

  VERIFY_IS_APPROX(m4(0, 0), 0.0);
}

template <typename Scalar>
void bug_942() {
  using Vector = Matrix<Scalar, Dynamic, 1>;
  using ColSpMat = SparseMatrix<Scalar, ColMajor>;
  using RowSpMat = SparseMatrix<Scalar, RowMajor>;
  ColSpMat cmA(1, 1);
  cmA.insert(0, 0) = 1;

  RowSpMat rmA(1, 1);
  rmA.insert(0, 0) = 1;

  Vector d(1);
  d[0] = 2;

  double res = 2;

  VERIFY_IS_APPROX((cmA * d.asDiagonal()).eval().coeff(0, 0), res);
  VERIFY_IS_APPROX((d.asDiagonal() * rmA).eval().coeff(0, 0), res);
  VERIFY_IS_APPROX((rmA * d.asDiagonal()).eval().coeff(0, 0), res);
  VERIFY_IS_APPROX((d.asDiagonal() * cmA).eval().coeff(0, 0), res);
}

template <typename Real>
void test_mixing_types() {
  using Cplx = std::complex<Real>;
  using SpMatReal = SparseMatrix<Real>;
  using SpMatCplx = SparseMatrix<Cplx>;
  using SpRowMatCplx = SparseMatrix<Cplx, RowMajor>;
  using DenseMatReal = Matrix<Real, Dynamic, Dynamic>;
  using DenseMatCplx = Matrix<Cplx, Dynamic, Dynamic>;

  Index n = internal::random<Index>(1, 100);
  double density = (std::max)(8. / static_cast<double>(n * n), 0.2);

  SpMatReal sR1(n, n);
  SpMatCplx sC1(n, n), sC2(n, n), sC3(n, n);
  SpRowMatCplx sCR(n, n);
  DenseMatReal dR1(n, n);
  DenseMatCplx dC1(n, n), dC2(n, n), dC3(n, n);

  initSparse<Real>(density, dR1, sR1);
  initSparse<Cplx>(density, dC1, sC1);
  initSparse<Cplx>(density, dC2, sC2);

  VERIFY_IS_APPROX(sC2 = (sR1 * sC1), dC3 = dR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(sC2 = (sC1 * sR1), dC3 = dC1 * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sC2 = (sR1.transpose() * sC1), dC3 = dR1.template cast<Cplx>().transpose() * dC1);
  VERIFY_IS_APPROX(sC2 = (sC1.transpose() * sR1), dC3 = dC1.transpose() * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sC2 = (sR1 * sC1.transpose()), dC3 = dR1.template cast<Cplx>() * dC1.transpose());
  VERIFY_IS_APPROX(sC2 = (sC1 * sR1.transpose()), dC3 = dC1 * dR1.template cast<Cplx>().transpose());
  VERIFY_IS_APPROX(sC2 = (sR1.transpose() * sC1.transpose()),
                   dC3 = dR1.template cast<Cplx>().transpose() * dC1.transpose());
  VERIFY_IS_APPROX(sC2 = (sC1.transpose() * sR1.transpose()),
                   dC3 = dC1.transpose() * dR1.template cast<Cplx>().transpose());

  VERIFY_IS_APPROX(sCR = (sR1 * sC1), dC3 = dR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(sCR = (sC1 * sR1), dC3 = dC1 * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sCR = (sR1.transpose() * sC1), dC3 = dR1.template cast<Cplx>().transpose() * dC1);
  VERIFY_IS_APPROX(sCR = (sC1.transpose() * sR1), dC3 = dC1.transpose() * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sCR = (sR1 * sC1.transpose()), dC3 = dR1.template cast<Cplx>() * dC1.transpose());
  VERIFY_IS_APPROX(sCR = (sC1 * sR1.transpose()), dC3 = dC1 * dR1.template cast<Cplx>().transpose());
  VERIFY_IS_APPROX(sCR = (sR1.transpose() * sC1.transpose()),
                   dC3 = dR1.template cast<Cplx>().transpose() * dC1.transpose());
  VERIFY_IS_APPROX(sCR = (sC1.transpose() * sR1.transpose()),
                   dC3 = dC1.transpose() * dR1.template cast<Cplx>().transpose());

  VERIFY_IS_APPROX(sC2 = (sR1 * sC1).pruned(), dC3 = dR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(sC2 = (sC1 * sR1).pruned(), dC3 = dC1 * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sC2 = (sR1.transpose() * sC1).pruned(), dC3 = dR1.template cast<Cplx>().transpose() * dC1);
  VERIFY_IS_APPROX(sC2 = (sC1.transpose() * sR1).pruned(), dC3 = dC1.transpose() * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sC2 = (sR1 * sC1.transpose()).pruned(), dC3 = dR1.template cast<Cplx>() * dC1.transpose());
  VERIFY_IS_APPROX(sC2 = (sC1 * sR1.transpose()).pruned(), dC3 = dC1 * dR1.template cast<Cplx>().transpose());
  VERIFY_IS_APPROX(sC2 = (sR1.transpose() * sC1.transpose()).pruned(),
                   dC3 = dR1.template cast<Cplx>().transpose() * dC1.transpose());
  VERIFY_IS_APPROX(sC2 = (sC1.transpose() * sR1.transpose()).pruned(),
                   dC3 = dC1.transpose() * dR1.template cast<Cplx>().transpose());

  VERIFY_IS_APPROX(sCR = (sR1 * sC1).pruned(), dC3 = dR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(sCR = (sC1 * sR1).pruned(), dC3 = dC1 * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sCR = (sR1.transpose() * sC1).pruned(), dC3 = dR1.template cast<Cplx>().transpose() * dC1);
  VERIFY_IS_APPROX(sCR = (sC1.transpose() * sR1).pruned(), dC3 = dC1.transpose() * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(sCR = (sR1 * sC1.transpose()).pruned(), dC3 = dR1.template cast<Cplx>() * dC1.transpose());
  VERIFY_IS_APPROX(sCR = (sC1 * sR1.transpose()).pruned(), dC3 = dC1 * dR1.template cast<Cplx>().transpose());
  VERIFY_IS_APPROX(sCR = (sR1.transpose() * sC1.transpose()).pruned(),
                   dC3 = dR1.template cast<Cplx>().transpose() * dC1.transpose());
  VERIFY_IS_APPROX(sCR = (sC1.transpose() * sR1.transpose()).pruned(),
                   dC3 = dC1.transpose() * dR1.template cast<Cplx>().transpose());

  VERIFY_IS_APPROX(dC2 = (sR1 * sC1), dC3 = dR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(dC2 = (sC1 * sR1), dC3 = dC1 * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(dC2 = (sR1.transpose() * sC1), dC3 = dR1.template cast<Cplx>().transpose() * dC1);
  VERIFY_IS_APPROX(dC2 = (sC1.transpose() * sR1), dC3 = dC1.transpose() * dR1.template cast<Cplx>());
  VERIFY_IS_APPROX(dC2 = (sR1 * sC1.transpose()), dC3 = dR1.template cast<Cplx>() * dC1.transpose());
  VERIFY_IS_APPROX(dC2 = (sC1 * sR1.transpose()), dC3 = dC1 * dR1.template cast<Cplx>().transpose());
  VERIFY_IS_APPROX(dC2 = (sR1.transpose() * sC1.transpose()),
                   dC3 = dR1.template cast<Cplx>().transpose() * dC1.transpose());
  VERIFY_IS_APPROX(dC2 = (sC1.transpose() * sR1.transpose()),
                   dC3 = dC1.transpose() * dR1.template cast<Cplx>().transpose());

  VERIFY_IS_APPROX(dC2 = dR1 * sC1, dC3 = dR1.template cast<Cplx>() * sC1);
  VERIFY_IS_APPROX(dC2 = sR1 * dC1, dC3 = sR1.template cast<Cplx>() * dC1);
  VERIFY_IS_APPROX(dC2 = dC1 * sR1, dC3 = dC1 * sR1.template cast<Cplx>());
  VERIFY_IS_APPROX(dC2 = sC1 * dR1, dC3 = sC1 * dR1.template cast<Cplx>());

  VERIFY_IS_APPROX(dC2 = dR1.row(0) * sC1, dC3 = dR1.template cast<Cplx>().row(0) * sC1);
  VERIFY_IS_APPROX(dC2 = sR1 * dC1.col(0), dC3 = sR1.template cast<Cplx>() * dC1.col(0));
  VERIFY_IS_APPROX(dC2 = dC1.row(0) * sR1, dC3 = dC1.row(0) * sR1.template cast<Cplx>());
  VERIFY_IS_APPROX(dC2 = sC1 * dR1.col(0), dC3 = sC1 * dR1.template cast<Cplx>().col(0));
}

// Test mixed storage types
template <int OrderA, int OrderB, int OrderC>
void test_mixed_storage_imp() {
  using Real = float;
  using DenseMat = Matrix<Real, Dynamic, Dynamic>;

  // Case: Large inputs but small result
  {
    SparseMatrix<Real, OrderA> A(8, 512);
    SparseMatrix<Real, OrderB> B(512, 8);
    DenseMat refA(8, 512);
    DenseMat refB(512, 8);

    initSparse<Real>(0.1, refA, A);
    initSparse<Real>(0.1, refB, B);

    SparseMatrix<Real, OrderC, std::int8_t> result;
    SparseMatrix<Real, OrderC> result_large;
    DenseMat refResult;

    VERIFY_IS_APPROX(result = (A * B), refResult = refA * refB);
  }

  // Case: Small input but large result
  {
    SparseMatrix<Real, OrderA, std::int8_t> A(127, 8);
    SparseMatrix<Real, OrderB, std::int8_t> B(8, 127);
    DenseMat refA(127, 8);
    DenseMat refB(8, 127);

    initSparse<Real>(0.01, refA, A);
    initSparse<Real>(0.01, refB, B);

    SparseMatrix<Real, OrderC> result;
    SparseMatrix<Real, OrderC> result_large;
    DenseMat refResult;

    VERIFY_IS_APPROX(result = (A * B), refResult = refA * refB);
  }
}

template <typename = void>
void test_mixed_storage() {
  test_mixed_storage_imp<RowMajor, RowMajor, RowMajor>();
  test_mixed_storage_imp<RowMajor, RowMajor, ColMajor>();
  test_mixed_storage_imp<RowMajor, ColMajor, RowMajor>();
  test_mixed_storage_imp<RowMajor, ColMajor, ColMajor>();
  test_mixed_storage_imp<ColMajor, RowMajor, RowMajor>();
  test_mixed_storage_imp<ColMajor, RowMajor, ColMajor>();
  test_mixed_storage_imp<ColMajor, ColMajor, RowMajor>();
  test_mixed_storage_imp<ColMajor, ColMajor, ColMajor>();
}

// The pruned sparse*sparse product must construct, move, and destroy the coefficients properly for
// non-trivially-copyable scalars (issue #2873).
template <typename = void>
void test_pruned_product_custom_scalar() {
  using SpMat = SparseMatrix<AnnoyingScalar>;
  using DenseMat = Matrix<AnnoyingScalar, Dynamic, Dynamic>;
  int instances_before = AnnoyingScalar::instances;
  {
    for (double density : {0.02, 0.3}) {
      const Index n = 50;
      SpMat A(n, n), B(n, n);
      for (Index k = 0; k < Index(density * n * n); ++k) {
        A.coeffRef(internal::random<Index>(0, n - 1), internal::random<Index>(0, n - 1)) =
            AnnoyingScalar(internal::random<float>());
        B.coeffRef(internal::random<Index>(0, n - 1), internal::random<Index>(0, n - 1)) =
            AnnoyingScalar(internal::random<float>());
      }
      SpMat C = (A * B).pruned();
      DenseMat refC = DenseMat(A).lazyProduct(DenseMat(B));
      VERIFY_IS_APPROX(DenseMat(C), refC);
    }
    // A single long column in a large matrix.
    {
      const Index n = 1200;
      SpMat A(n, n), B(n, n);
      for (Index i = 0; i < 900; ++i) A.coeffRef(i, 0) = AnnoyingScalar(float(i % 7) + 1.0f);
      B.coeffRef(0, 0) = AnnoyingScalar(2.0f);
      SpMat C = (A * B).pruned();
      VERIFY_IS_EQUAL(C.nonZeros(), 900);
      for (Index i = 0; i < 900; i += 123) {
        VERIFY_IS_APPROX(C.coeff(i, 0), AnnoyingScalar(2.0f * (float(i % 7) + 1.0f)));
      }
    }
  }
  // Every constructed AnnoyingScalar must have been destroyed again.
  VERIFY_IS_EQUAL(AnnoyingScalar::instances, instances_before);
}

// A long vector whose lowest index arrives last.
template <typename = void>
void test_pruned_product_front_insertion() {
  const int n = 1000;
  SparseMatrix<double> A(n, 2), B(2, 100);
  for (int i = 1; i <= n / 2; ++i) A.insert(i, 0) = 1.0;
  A.insert(0, 1) = 2.0;
  B.insert(0, 0) = 1.0;
  B.insert(1, 0) = 1.0;
  SparseMatrix<double> C = (A * B).pruned();
  VERIFY_IS_EQUAL(C.nonZeros(), n / 2 + 1);
  VERIFY_IS_APPROX(MatrixXd(C.toDense()), MatrixXd(A.toDense() * B.toDense()));
}

// Result vectors whose products arrive out of order and all cancel, between vectors that keep entries: an emptied
// vector must leave nothing behind for the next one.
template <typename = void>
void test_pruned_product_cancelled_vector() {
  SparseMatrix<double> A(12, 4), B(4, 5);
  A.insert(5, 0) = 1.0;
  A.insert(9, 0) = 1.0;
  A.insert(2, 1) = 1.0;
  A.insert(2, 2) = -1.0;
  A.insert(5, 2) = -1.0;
  A.insert(9, 2) = -1.0;
  A.insert(9, 3) = 3.0;
  A.insert(5, 3) = 2.0;
  for (Index j : {0, 2, 3})
    for (Index k = 0; k < 3; ++k) B.insert(k, j) = 1.0;
  B.insert(0, 1) = 1.0;
  B.insert(3, 1) = 1.0;
  B.insert(3, 4) = 1.0;
  B.insert(1, 4) = 1.0;
  SparseMatrix<double> C = (A * B).pruned();
  VERIFY_IS_EQUAL(C.innerIndicesAreSorted(), C.outerSize());
  VERIFY_IS_EQUAL(C.nonZeros(), Index(5));
  VERIFY_IS_EQUAL((MatrixXd(C) - MatrixXd(A) * MatrixXd(B)).norm(), 0.0);
}

// The first result vector is never marked, and one of 80 entries in a range of 60 rows goes through the table of
// values. Its sums that cancel stay as explicit zeros, and a sum of -0 products alone stays -0, as through the keyed
// table; the pruned product drops both.
template <typename Scalar>
void test_sparse_product_value_table_zeros() {
  using Real = typename NumTraits<Scalar>::Real;
  SparseMatrix<Scalar> A(60, 3), B(3, 1);
  for (Index i = 0; i < 20; ++i) {
    A.insert(i, 0) = Scalar(1);
    A.insert(i, 1) = Scalar(-1);
    A.insert(20 + i, 2) = Scalar(2);
    A.insert(40 + i, 2) = Scalar(0);
  }
  B.insert(0, 0) = Scalar(1);
  B.insert(1, 0) = Scalar(1);
  B.insert(2, 0) = Scalar(-1);
  SparseMatrix<Scalar> C = A * B;
  VERIFY(C.isCompressed());
  VERIFY_IS_EQUAL(C.nonZeros(), Index(60));
  Scalar negativeZero = Scalar(0) * Scalar(-1);
  Index k = 0;
  for (typename SparseMatrix<Scalar>::InnerIterator it(C, 0); it; ++it, ++k) {
    VERIFY_IS_EQUAL(it.index(), k);
    Scalar expected = k < 20 ? Scalar(0) : k < 40 ? Scalar(-2) : negativeZero;
    VERIFY_IS_EQUAL(it.value(), expected);
    VERIFY_IS_EQUAL(bool((std::signbit)(Real(numext::real(it.value())))),
                    bool((std::signbit)(Real(numext::real(expected)))));
    VERIFY_IS_EQUAL(bool((std::signbit)(Real(numext::imag(it.value())))),
                    bool((std::signbit)(Real(numext::imag(expected)))));
  }
  SparseMatrix<Scalar> pruned = (A * B).pruned();
  VERIFY_IS_EQUAL(pruned.nonZeros(), Index(20));
  VERIFY_IS_EQUAL((MatrixX<Scalar>(pruned) - MatrixX<Scalar>(C)).norm(), Real(0));
}

// The product summed entry by entry, so that a repeated inner index of an operand vector counts every time.
template <typename Dense, typename Lhs, typename Rhs>
Dense sparse_product_reference(const Lhs& lhs, const Rhs& rhs) {
  Dense l = Dense::Zero(lhs.rows(), lhs.cols()), r = Dense::Zero(rhs.rows(), rhs.cols());
  for (Index k = 0; k < lhs.outerSize(); ++k)
    for (typename Lhs::InnerIterator it(lhs, k); it; ++it) l(it.row(), it.col()) += it.value();
  for (Index k = 0; k < rhs.outerSize(); ++k)
    for (typename Rhs::InnerIterator it(rhs, k); it; ++it) r(it.row(), it.col()) += it.value();
  return l * r;
}

// Result vectors of two to four terms with at most 8 entries in all are sorted and summed by the network of
// bucket_sorter, which takes terms in any order and with repeated indices; longer ones take the other paths. Terms
// interleave and share indices; one vector is unsorted and one repeats an index. Integer values make sums exact.
template <typename Scalar, int Order>
void test_sparse_product_small_vectors() {
  using SpMat = SparseMatrix<Scalar, Order>;
  using ColMat = SparseMatrix<Scalar, ColMajor>;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = 60, mid = 12, cols = 50;
  // Vector k has k % 4 + 1 entries, every (k % 3 + 2)-th row from k; vector mid - 1 is empty.
  ColMat a(rows, mid), b(mid, cols);
  a.reserve(VectorXi::Constant(mid, 4));
  for (Index k = 0; k + 1 < mid; ++k)
    for (Index q = 0; q <= k % 4; ++q) a.insert(k + q * (k % 3 + 2), k) = Scalar(double(1 + (q + k) % 4));
  a.makeCompressed();
  // Vector 3 is reversed and vector 7 repeats its first index.
  std::reverse(a.innerIndexPtr() + a.outerIndexPtr()[3], a.innerIndexPtr() + a.outerIndexPtr()[4]);
  a.innerIndexPtr()[a.outerIndexPtr()[7] + 1] = a.innerIndexPtr()[a.outerIndexPtr()[7]];
  // Column j of b sums j % 4 + 1 vectors of a from (5 j) % mid, so sums have 1 to 16 entries.
  for (Index j = 0; j < cols; ++j)
    for (Index t = 0; t <= j % 4; ++t) b.insert((5 * j + 3 * t) % mid, j) = Scalar(double(t % 2 ? -1 : 2));
  b.makeCompressed();
  // Row-major, the terms of a result row are rows of the right operand: multiply the transposes, b^T a^T.
  const bool rowMajor = Order == RowMajor;
  Dense ref = sparse_product_reference<Dense>(a, b);
  if (rowMajor) ref = Dense(ref.transpose());
  for (bool compressed : {true, false}) {
    // a, or a^T row-major, from the arrays of a: a conversion would reject the reversed and the repeated indices.
    SpMat terms(rowMajor ? mid : rows, rowMajor ? rows : mid);
    terms.resizeNonZeros(a.nonZeros());
    std::copy(a.outerIndexPtr(), a.outerIndexPtr() + mid + 1, terms.outerIndexPtr());
    std::copy(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros(), terms.innerIndexPtr());
    std::copy(a.valuePtr(), a.valuePtr() + a.nonZeros(), terms.valuePtr());
    SpMat weights = rowMajor ? SpMat(b.transpose()) : SpMat(b);
    if (!compressed) terms.uncompress();
    SpMat c = rowMajor ? SpMat(weights * terms) : SpMat(terms * weights);
    VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
    VERIFY_IS_EQUAL(Dense(c), ref);
    SpMat p = rowMajor ? SpMat((weights * terms).pruned()) : SpMat((terms * weights).pruned());
    VERIFY_IS_EQUAL(p.innerIndicesAreSorted(), p.outerSize());
    VERIFY_IS_EQUAL(Dense(p), ref);
    VERIFY(p.nonZeros() <= c.nonZeros());
  }
}

// A sum of up to 16 terms that average at least 32 entries, in disjoint ranges, is concatenated in the order of the
// ranges; vector k < 4 of a lies in block (3 k + 2) % 4, [100 b, 100 b + 80), so the terms do not come in the order
// of their ranges. A sum whose ranges overlap, or with a term that is unsorted or repeats an index, must take the
// general path instead, and an empty term changes nothing.
template <int Order>
void test_sparse_product_disjoint_terms() {
  using SpMat = SparseMatrix<double, Order>;
  using ColMat = SparseMatrix<double, ColMajor>;
  const Index rows = 600, mid = 8, cols = 6, length = 40;
  // Vectors 0-3 are disjoint; 4 overlaps 0; 5 is reversed and 6 repeats an index, each in a range of its own; 7 is
  // empty.
  ColMat a(rows, mid);
  a.reserve(VectorXi::Constant(mid, int(length)));
  for (Index k = 0; k < 7; ++k)
    for (Index q = 0; q < length; ++q) {
      Index row = k < 4 ? 100 * ((3 * k + 2) % 4) + 2 * q + k % 2 : k == 4 ? 201 + 2 * q : 100 * k - 100 + 2 * q;
      a.insert(row, k) = double(1 + (q + k) % 4);
    }
  a.makeCompressed();
  std::reverse(a.innerIndexPtr() + a.outerIndexPtr()[5], a.innerIndexPtr() + a.outerIndexPtr()[6]);
  a.innerIndexPtr()[a.outerIndexPtr()[6] + 1] = a.innerIndexPtr()[a.outerIndexPtr()[6]];
  // The vectors of a that each column of b sums.
  const std::vector<std::vector<Index>> sums = {
      {0, 1, 2, 3},     // disjoint
      {0, 1, 2, 4},     // 4 overlaps 0
      {0, 1, 5},        // 5 is unsorted
      {0, 1, 6},        // 6 repeats an index
      {0, 1, 2, 3, 7},  // 7 is empty
      {1, 2, 3},        // disjoint
  };
  ColMat b(mid, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index k : sums[j]) b.insert(k, j) = double(k % 2 ? -1 : 2);
  b.makeCompressed();
  // Row-major, the terms of a result row are rows of the right operand: multiply the transposes, b^T a^T.
  const bool rowMajor = Order == RowMajor;
  MatrixXd ref = sparse_product_reference<MatrixXd>(a, b);
  if (rowMajor) ref = MatrixXd(ref.transpose());
  // a, or a^T row-major, from the arrays of a: a conversion would reject the reversed and the repeated indices.
  SpMat terms(rowMajor ? mid : rows, rowMajor ? rows : mid);
  terms.resizeNonZeros(a.nonZeros());
  std::copy(a.outerIndexPtr(), a.outerIndexPtr() + mid + 1, terms.outerIndexPtr());
  std::copy(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros(), terms.innerIndexPtr());
  std::copy(a.valuePtr(), a.valuePtr() + a.nonZeros(), terms.valuePtr());
  SpMat weights = rowMajor ? SpMat(b.transpose()) : SpMat(b);
  SpMat c = rowMajor ? SpMat(weights * terms) : SpMat(terms * weights);
  VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
  VERIFY_IS_EQUAL(MatrixXd(c), ref);
  // Products of magnitude at most 4 are pruned, which empties some runs and not others.
  SpMat p = rowMajor ? SpMat((weights * terms).pruned(1.0, 4.0)) : SpMat((terms * weights).pruned(1.0, 4.0));
  VERIFY_IS_EQUAL(p.innerIndicesAreSorted(), p.outerSize());
  MatrixXd refPruned = (ref.array().abs() > 4.0).select(ref, 0.0);
  VERIFY_IS_EQUAL(MatrixXd(p), refPruned);
  VERIFY_IS_EQUAL(p.nonZeros(), (refPruned.array() != 0.0).count());
}

// rank_bitmap::rank(d) is the number of offsets set below d, for every d in [0, last]. One bitmap is reused and grown
// throughout, so a bit that clear() or the growth leaves set shows in a later rank. The subsets are every subset of
// the 12 offsets around the first word boundary, above a fixed pattern, and random subsets of spans that end before,
// on and after word boundaries.
template <typename = void>
void test_rank_bitmap() {
  using internal::rank_bitmap;
  const Index W = rank_bitmap::kWordBits;
  rank_bitmap bitmap;
  auto check = [&bitmap](const std::vector<bool>& set) {
    Index last = Index(set.size()) - 1;
    bitmap.reserve(last);
    for (Index d = 0; d <= last; ++d)
      if (set[d]) bitmap.set(d);
    bitmap.countRanks(last);
    Index below = 0;
    for (Index d = 0; d <= last; ++d) {
      VERIFY_IS_EQUAL(bitmap.rank(d), below);
      below += set[d] ? 1 : 0;
    }
    bitmap.clear(last);
  };
  const Index window = 12, first = W - window / 2;
  for (unsigned mask = 0; mask < (1u << window); ++mask) {
    std::vector<bool> set(first + window);
    for (Index d = 0; d < first; ++d) set[d] = d % 3 == 0;
    for (Index d = 0; d < window; ++d) set[first + d] = ((mask >> d) & 1u) != 0;
    check(set);
  }
  const Index lasts[] = {0, 1, W - 2, W - 1, W, W + 1, 2 * W - 1, 2 * W, 5 * W + 3, 64 * W + 17, 3 * W};
  for (Index last : lasts)
    for (int density = 0; density <= 8; ++density) {
      std::vector<bool> set(last + 1);
      for (Index d = 0; d <= last; ++d) set[d] = internal::random<int>(0, 7) < density;
      check(set);
    }
  // Nothing set: every rank of the largest span is 0 only if clear() zeroed every word used above.
  check(std::vector<bool>(64 * W + 18, false));
}

// Vectors with fewer than 48 distinct indices make the next one marked, and a marked vector with at least 12 distinct
// indices and at most one 64-bit word of its span per index is sorted through a bitmap. Vector j sums three terms
// with indices base + g q: t0 at q = 3 m, t1 at q = 3 m + 1, and t2 = -t0, so 26 distinct indices, half of them
// cancelled sums that stay as explicit zeros and that the pruned product drops before sorting. The gap g = 1 + 7 j
// makes the span cross ever more words, past the bitmap's limit; bases are not multiples of 64.
template <typename Scalar>
void test_sparse_product_bitmap_sort() {
  const Index terms = 13, cols = 12;
  auto gap = [](Index j) { return 1 + 7 * j; };
  auto base = [](Index j) { return 13 * j + 5; };
  const Index rows = base(cols) + gap(cols) * 3 * terms + 1;
  SparseMatrix<Scalar> A(rows, 3 * cols), B(3 * cols, cols);
  for (Index j = 0; j < cols; ++j) {
    for (Index m = 0; m < terms; ++m) {
      Index i0 = base(j) + gap(j) * 3 * m, i1 = i0 + gap(j);
      A.insert(i0, 3 * j) = Scalar(double(1 + m % 4));
      A.insert(i1, 3 * j + 1) = Scalar(double(2 + m % 3));
      A.insert(i0, 3 * j + 2) = Scalar(double(1 + m % 4));
    }
    B.insert(3 * j, j) = Scalar(1);
    B.insert(3 * j + 1, j) = Scalar(1);
    B.insert(3 * j + 2, j) = Scalar(-1);
  }
  A.makeCompressed();
  B.makeCompressed();
  SparseMatrix<Scalar> C = A * B;
  VERIFY_IS_EQUAL(C.innerIndicesAreSorted(), C.outerSize());
  VERIFY_IS_EQUAL(C.nonZeros(), Index(2 * terms * cols));
  for (Index j = 0; j < cols; ++j) {
    Index q = 0;
    for (typename SparseMatrix<Scalar>::InnerIterator it(C, j); it; ++it, ++q) {
      VERIFY_IS_EQUAL(it.index(), base(j) + gap(j) * (3 * (q / 2) + q % 2));
      VERIFY_IS_EQUAL(it.value(), q % 2 ? Scalar(double(2 + (q / 2) % 3)) : Scalar(0));
    }
  }
  SparseMatrix<Scalar> P = (A * B).pruned();
  VERIFY_IS_EQUAL(P.innerIndicesAreSorted(), P.outerSize());
  VERIFY_IS_EQUAL(P.nonZeros(), Index(terms * cols));
  VERIFY_IS_EQUAL(MatrixX<Scalar>(P), MatrixX<Scalar>(C));
}

// dst = (lhs * rhs).pruned() evaluates in the storage order and index type of dst, also when dst is an operand.
template <int DstOrder>
void test_pruned_product_assignment() {
  using Dst = SparseMatrix<double, DstOrder>;
  using DstLong = SparseMatrix<double, DstOrder, long long>;
  const Index n = 40;
  SparseMatrix<double> A(n, n), B(n, n);
  for (Index k = 0; k < n; ++k)
    for (Index q = 0; q < 4; ++q) {
      A.coeffRef((3 * k + 7 * q) % n, k) = double(1 + (k + q) % 5) - 2.5;
      B.coeffRef((5 * k + 3 * q) % n, k) = double(1 + (2 * k + q) % 4);
    }
  MatrixXd ref = MatrixXd(A) * MatrixXd(B);
  const double tolerance = 6.0;
  MatrixXd kept = (ref.array().abs() > tolerance).select(ref, 0.0);
  Index expected = (kept.array() != 0.0).count();
  Dst C;
  C = (A * B).pruned(1.0, tolerance);
  VERIFY(C.isCompressed());
  VERIFY_IS_EQUAL(C.innerIndicesAreSorted(), C.outerSize());
  VERIFY_IS_EQUAL(C.nonZeros(), expected);
  VERIFY_IS_EQUAL(MatrixXd(C), kept);
  Dst constructed = (A * B).pruned(1.0, tolerance);
  VERIFY_IS_EQUAL(MatrixXd(constructed), kept);
  DstLong wide;
  wide = (A * B).pruned(1.0, tolerance);
  VERIFY_IS_EQUAL(MatrixXd(wide), kept);
  // The product reads C while it is assigned to C.
  Dst square = Dst(A);
  MatrixXd squareRef = MatrixXd(A) * MatrixXd(A);
  square = (square * square).pruned(1.0, tolerance);
  VERIFY_IS_EQUAL(MatrixXd(square), MatrixXd((squareRef.array().abs() > tolerance).select(squareRef, 0.0)));
}

// A pruned product of integers narrower than int, whose tolerance |reference| * epsilon is computed in int, in the
// evaluator of the view and in the assignment to a row-major matrix.
template <typename Scalar>
void test_pruned_product_narrow_scalar() {
  using Col = SparseMatrix<Scalar, ColMajor>;
  using Row = SparseMatrix<Scalar, RowMajor>;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = 12;
  Col A(n, n), B(n, n);
  // Three entries per column of magnitude at most 3, so every sum fits in signed char.
  for (Index k = 0; k < n; ++k)
    for (Index q = 0; q < 3; ++q) {
      A.coeffRef((2 * k + 5 * q) % n, k) = Scalar((k + q) % 7 - 3);
      B.coeffRef((7 * k + q) % n, k) = Scalar((2 * k + q) % 5 - 2);
    }
  Dense ref = Dense(A) * Dense(B);
  const Scalar tolerance = Scalar(4);
  Dense kept = (ref.array().abs() > tolerance).select(ref, Scalar(0));
  Col constructed = (A * B).pruned(Scalar(1), tolerance);
  VERIFY_IS_EQUAL(Dense(constructed), kept);
  Row assigned;
  assigned = (A * B).pruned(Scalar(1), tolerance);
  VERIFY_IS_EQUAL(Dense(assigned), kept);
  VERIFY_IS_EQUAL(assigned.nonZeros(), (kept.array() != Scalar(0)).count());
}

// Indices of 2^61 or more do not fit the keys of bucket_sorter: a small sum of them must take another path.
template <typename = void>
void test_sparse_product_small_vectors_huge_indices() {
  using StorageIndex = long long;
  using SpMat = SparseMatrix<double, ColMajor, StorageIndex>;
  if (sizeof(Index) < 8) return;
  const Index rows = Index(1) << (8 * sizeof(Index) - 2);
  const StorageIndex top = StorageIndex(rows - 1), half = StorageIndex(rows / 2);
  SpMat a(rows, 2), b(2, 1);
  a.insert(half - 1, 0) = 1.0;
  a.insert(top - 2, 0) = 2.0;
  a.insert(half, 1) = 3.0;
  a.insert(top - 2, 1) = 4.0;
  a.insert(top, 1) = 5.0;
  b.insert(0, 0) = 2.0;
  b.insert(1, 0) = -1.0;
  SpMat c = a * b;
  VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
  VERIFY_IS_EQUAL(c.nonZeros(), Index(4));
  const StorageIndex expectedIndices[] = {half - 1, half, top - 2, top};
  const double expectedValues[] = {2.0, -3.0, 0.0, -5.0};
  for (Index p = 0; p < 4; ++p) {
    VERIFY_IS_EQUAL(c.innerIndexPtr()[p], expectedIndices[p]);
    VERIFY_IS_EQUAL(c.valuePtr()[p], expectedValues[p]);
  }
}

// Result vectors of one or two operand vectors are merged, which needs sorted operand vectors without a repeated
// index. An operand that breaks this must take the general path and give the same product.
template <typename = void>
void test_sparse_product_few_terms_unsorted() {
  const Index rows = 200, mid = 12, cols = 30;
  SparseMatrix<double> A(rows, mid), B(mid, cols);
  for (Index k = 0; k < mid; ++k)
    for (Index q = 0; q < 20; ++q) A.coeffRef((7 * q + 13 * k) % rows, k) = double(1 + (q + k) % 5);
  A.makeCompressed();
  for (Index j = 0; j < cols; ++j) {
    B.coeffRef(j % mid, j) = 2.0;
    if (j % 3) B.coeffRef((5 * j + 1) % mid, j) = -1.0;
  }
  B.makeCompressed();
  MatrixXd ref = MatrixXd(A) * MatrixXd(B);
  for (int variant = 0; variant < 3; ++variant) {
    SparseMatrix<double> lhs = A;
    // 1: every vector reversed; 2: one index out of place in every other vector.
    for (Index k = 0; k < mid; ++k) {
      Index begin = lhs.outerIndexPtr()[k], end = lhs.outerIndexPtr()[k + 1];
      if (variant == 1) {
        std::reverse(lhs.innerIndexPtr() + begin, lhs.innerIndexPtr() + end);
        std::reverse(lhs.valuePtr() + begin, lhs.valuePtr() + end);
      } else if (variant == 2 && k % 2 == 0) {
        std::swap(lhs.innerIndexPtr()[begin + 3], lhs.innerIndexPtr()[end - 1]);
        std::swap(lhs.valuePtr()[begin + 3], lhs.valuePtr()[end - 1]);
      }
    }
    SparseMatrix<double> C = lhs * B;
    VERIFY_IS_EQUAL(C.innerIndicesAreSorted(), C.outerSize());
    VERIFY_IS_EQUAL((MatrixXd(C) - ref).norm(), 0.0);
    SparseMatrix<double> P = (lhs * B).pruned();
    VERIFY_IS_EQUAL(P.innerIndicesAreSorted(), P.outerSize());
    VERIFY_IS_EQUAL((MatrixXd(P) - ref).norm(), 0.0);
    VERIFY(P.nonZeros() <= C.nonZeros());
  }
}

// An inner dimension of 2^62: indices there do not fit the packed keys of the bucket sort, which must then sort
// by insertion. Three terms per vector with distinct indices keep the vectors on the appended path, and nothing of
// the inner dimension is allocated.
template <typename = void>
void test_sparse_product_huge_inner_dimension() {
  using StorageIndex = long long;
  using SpMat = SparseMatrix<double, ColMajor, StorageIndex>;
  if (sizeof(Index) < 8) return;
  const Index rows = Index(1) << (8 * sizeof(Index) - 2), perVector = 80, mid = 6;
  SpMat a(rows, mid), b(mid, 2);
  a.reserve(VectorXi::Constant(mid, int(perVector)));
  std::map<StorageIndex, double> expected[2];
  for (Index k = 0; k < mid; ++k)
    for (Index q = 0; q < perVector; ++q) {
      // Spread over the whole range, shifted per vector except for every seventh index, which the vectors share.
      StorageIndex i = StorageIndex(rows - 1 - ((perVector - 1 - q) * (rows / 100) + (q % 7 == 0 ? 0 : k * 1000 + q)));
      a.insertBackUncompressed(Index(i), k) = double(1 + (q + k) % 5);
    }
  for (Index j = 0; j < 2; ++j)
    for (Index t = 0; t < 3; ++t) b.insert(3 * j + t, j) = double(t + 2);
  for (Index j = 0; j < 2; ++j)
    for (SpMat::InnerIterator bi(b, j); bi; ++bi)
      for (SpMat::InnerIterator ai(a, Index(bi.index())); ai; ++ai) expected[j][ai.index()] += ai.value() * bi.value();
  SpMat c = a * b;
  VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
  VERIFY_IS_EQUAL(c.nonZeros(), Index(expected[0].size() + expected[1].size()));
  VERIFY(Index(expected[0].size()) < 3 * perVector);
  for (Index j = 0; j < 2; ++j)
    for (SpMat::InnerIterator it(c, j); it; ++it) {
      auto found = expected[j].find(it.index());
      VERIFY(found != expected[j].end() && found->second == it.value());
    }
  VERIFY(c.innerIndexPtr()[c.nonZeros() - 1] > rows / 2);
}

// The inner indices of a compressed matrix need not be sorted: SparseQR::matrixR()
// returns such a matrix and documents that matrix products with it are fine.
template <typename = void>
void test_pruned_product_unsorted_lhs() {
  // One column of B combines the n full columns of A.
  const Index n = 8;
  SparseMatrix<double> A(n, n), B(n, 200);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < n; ++i) A.insert(i, j) = double(1 + i + n * j);
    B.insert(j, 0) = double(j + 1);
  }
  A.makeCompressed();
  B.makeCompressed();
  const MatrixXd refAB = A.toDense() * B.toDense();
  A.sortInnerIndices<std::greater<>>();
  VERIFY_IS_EQUAL(A.innerIndicesAreSorted(), Index(0));

  SparseMatrix<double> C = (A * B).pruned();
  VERIFY_IS_EQUAL(C.nonZeros(), n);
  VERIFY_IS_EQUAL(C.innerIndicesAreSorted(), C.outerSize());
  VERIFY_IS_APPROX(C.toDense(), refAB);

  SparseMatrix<double, RowMajor> Br = B;
  SparseMatrix<double, RowMajor> Cr = (A * Br).pruned();
  VERIFY_IS_EQUAL(Cr.nonZeros(), n);
  VERIFY_IS_EQUAL(Cr.innerIndicesAreSorted(), Cr.outerSize());
  VERIFY_IS_APPROX(Cr.toDense(), refAB);
}

template <typename = void>
void test_pruned_product_row_vector() {
  SparseMatrix<double> A(4, 3);
  A.insert(0, 1) = 1;
  A.insert(3, 0) = 3;
  SparseVector<double, RowMajor> r(4);
  r.insert(0) = 2;
  r.insert(3) = 5;
  SparseVector<double, RowMajor> c = (r * A).pruned();
  VERIFY_IS_APPROX(MatrixXd(c.toDense()), MatrixXd(r.toDense() * A.toDense()));

  // A row-major product whose nested lhs evaluates column-major.
  SparseMatrix<double> P(4, 4), Q(4, 4);
  SparseMatrix<double, RowMajor> S(4, 4);
  for (int i = 0; i < 4; ++i) {
    P.insert(i, i) = i + 1;
    Q.insert(i, (i + 1) % 4) = 2;
    S.insert(i, (i + 2) % 4) = 3;
  }
  SparseMatrix<double, RowMajor> R = (P * Q * S).pruned();
  VERIFY_IS_APPROX(MatrixXd(R.toDense()), MatrixXd(P.toDense() * Q.toDense() * S.toDense()));
}

// With OpenMP, the row-major sparse-dense kernels for an lhs without compressed storage read nonZerosEstimate() from
// its evaluator to decide on threading. n is chosen so that both views exceed their 20000-entry threshold.
// D.sparseView() * B evaluates the view first (nested_eval<., Dynamic>); the other products pass it to the kernels.
template <int Order>
void test_sparse_view_dense_product() {
  using DenseMat = Matrix<double, Dynamic, Dynamic, Order>;
  using RowMajorMat = Matrix<double, Dynamic, Dynamic, RowMajor>;
  const Index n = 256;
  const DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), 0.0);
  const SparseMatrix<double, Order> A = D.sparseView();
  const VectorXd v = VectorXd::Random(n);
  const RowMajorMat B = RowMajorMat::Random(n, 3);
  const VectorXd refv = D * v;
  const MatrixXd refB = D * B;

  auto estimate = [](const auto& xpr) {
    return internal::evaluator<std::decay_t<decltype(xpr)>>(xpr).nonZerosEstimate();
  };
  VERIFY_IS_EQUAL(estimate(D.sparseView()), n * n);
  VERIFY_IS_EQUAL(estimate(A.pruned()), A.nonZeros());
  VERIFY(A.nonZeros() > 20000);

  VectorXd resv = D.sparseView() * v;
  VERIFY_IS_APPROX(resv, refv);
  resv = A.pruned() * v;
  VERIFY_IS_APPROX(resv, refv);
  MatrixXd resB = D.sparseView() * B;
  VERIFY_IS_APPROX(resB, refB);
  resB = A.pruned() * B;
  VERIFY_IS_APPROX(resB, refB);
}

// Non-const real() and imag() return a CwiseUnaryView, which reaches the same kernels with a vector rhs.
template <int Order>
void test_sparse_unary_view_dense_product() {
  using Scalar = std::complex<double>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic, Order>;
  using RealMat = Matrix<double, Dynamic, Dynamic, Order>;
  using RowMajorMat = Matrix<double, Dynamic, Dynamic, RowMajor>;
  const Index n = 256;
  const DenseMat D = (RealMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), Scalar(0));
  SparseMatrix<Scalar, Order> A = D.sparseView();
  const VectorXd v = VectorXd::Random(n);
  const RowMajorMat B = RowMajorMat::Random(n, 3);

  auto estimate = [](const auto& xpr) {
    return internal::evaluator<std::decay_t<decltype(xpr)>>(xpr).nonZerosEstimate();
  };
  VERIFY_IS_EQUAL(estimate(A.real()), A.nonZeros());
  VERIFY_IS_EQUAL(estimate(A.imag()), A.nonZeros());
  VERIFY(A.nonZeros() > 20000);

  VectorXd resv = A.real() * v;
  VERIFY_IS_APPROX(resv, (D.real() * v).eval());
  resv = A.imag() * v;
  VERIFY_IS_APPROX(resv, (D.imag() * v).eval());
  MatrixXd resB = A.real() * B;
  VERIFY_IS_APPROX(resB, (D.real() * B).eval());
  resB = A.imag() * B;
  VERIFY_IS_APPROX(resB, (D.imag() * B).eval());
}

// An inner panel of a sparse expression derives from SparseCompressedBase but has no storage arrays: the sparse-dense
// kernels must read it through its evaluator, for a vector, a column-major and a row-major rhs. The panel exceeds the
// 20000-entry threshold of the OpenMP kernels. The row-major rhs has two columns at compile time: with Dynamic columns
// the product copies the panel into a SparseMatrix first and never reaches the evaluator path.
template <int Order>
void test_sparse_expression_panel_dense_product() {
  using DenseMat = Matrix<double, Dynamic, Dynamic, Order>;
  using RowMajorMat = Matrix<double, Dynamic, 2, RowMajor>;
  const Index n = 256, start = 40, size = 160;
  const DenseMat D1 = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), 0.0);
  const DenseMat D2 = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), 0.0);
  const SparseMatrix<double, Order> A1 = D1.sparseView(), A2 = D2.sparseView();
  const DenseMat ref =
      Order == RowMajor ? DenseMat((D1 + D2).middleRows(start, size)) : DenseMat((D1 + D2).middleCols(start, size));
  const auto panel = (A1 + A2).innerVectors(start, size);
  STATIC_CHECK((internal::has_compressed_access<std::decay_t<decltype(A1.innerVectors(start, size))>>::value));
  STATIC_CHECK((!internal::has_compressed_access<std::decay_t<decltype(panel)>>::value));
  STATIC_CHECK((!internal::nested_eval<std::decay_t<decltype(panel)>, RowMajorMat::ColsAtCompileTime>::Evaluate));
  VERIFY(panel.nonZeros() > 20000);
  const VectorXd v = VectorXd::Random(ref.cols());
  const MatrixXd C = MatrixXd::Random(ref.cols(), 3);
  const RowMajorMat B = RowMajorMat::Random(ref.cols(), 2);

  VectorXd resv = panel * v;
  VERIFY_IS_APPROX(resv, (ref * v).eval());
  MatrixXd res = panel * C;
  VERIFY_IS_APPROX(res, (ref * C).eval());
  res = panel * B;
  VERIFY_IS_APPROX(res, (ref * B).eval());
  res += panel * B;
  VERIFY_IS_APPROX(res, (2 * ref * B).eval());
}

// A sparse-sparse product evaluates a dense-backed view first: it reserves nonZerosEstimate() entries, size() for that
// view, and traverses a column of its lhs once per rhs entry. A pruned sparse operand is passed through.
template <int Order>
void test_sparse_view_sparse_product() {
  using DenseMat = Matrix<double, Dynamic, Dynamic, Order>;
  using SpMat = SparseMatrix<double, Order>;
  using OtherSpMat = SparseMatrix<double, Order == ColMajor ? RowMajor : ColMajor>;
  using DenseView = SparseView<DenseMat>;
  using SparseOperandView = SparseView<SpMat>;
  STATIC_CHECK(
      (std::is_same<typename internal::nested_eval<DenseView, Dynamic>::type, typename DenseView::PlainObject>::value));
  STATIC_CHECK(
      (!std::is_same<typename internal::nested_eval<DenseView, 1>::type, typename DenseView::PlainObject>::value));
  STATIC_CHECK((!std::is_same<typename internal::nested_eval<SparseOperandView, Dynamic>::type,
                              typename SparseOperandView::PlainObject>::value));

  const Index n = 200;
  const DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), 0.0);
  const SpMat A = D.sparseView();
  const SpMat S = (DenseMat::Random(n, n).array().abs() < 0.05).select(DenseMat::Random(n, n), 0.0).sparseView();
  const MatrixXd denseS = S.toDense();

  SpMat C = D.sparseView() * S;
  VERIFY_IS_APPROX(C.toDense(), (D * denseS).eval());
  C = S * D.sparseView();
  VERIFY_IS_APPROX(C.toDense(), (denseS * D).eval());
  C = A.pruned() * S;
  VERIFY_IS_APPROX(C.toDense(), (D * denseS).eval());
  C = S * A.pruned();
  VERIFY_IS_APPROX(C.toDense(), (denseS * D).eval());
  OtherSpMat Ct = D.sparseView() * S;
  VERIFY_IS_APPROX(Ct.toDense(), (D * denseS).eval());

  // The identity view has n entries; reserving its size() would take n * n.
  max_sparse_reallocation = 0;
  C = DenseMat::Identity(n, n).sparseView() * S;
  VERIFY_IS_APPROX(C.toDense(), denseS);
  VERIFY(max_sparse_reallocation < n * n / 4);
}

// dst += lhs * rhs and dst -= lhs * rhs, and with a scalar factor, against the dense sums: a destination with
// spare capacity, an explicit zero, a cancelled entry, an empty product, an inner panel of a matrix and a sparse
// vector.
template <typename Scalar, int DstOrder>
void test_sparse_product_add_assign() {
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Dst = SparseMatrix<Scalar, DstOrder>;
  SparseMatrix<Scalar> a(5, 4), b(4, 6);
  a.insert(0, 0) = Scalar(1);
  a.insert(3, 0) = Scalar(2);
  a.insert(1, 2) = Scalar(-3);
  a.insert(4, 3) = Scalar(5);
  b.insert(0, 1) = Scalar(2);
  b.insert(2, 1) = Scalar(1);
  b.insert(0, 4) = Scalar(-1);
  b.insert(3, 4) = Scalar(3);
  Dense ad = a.toDense(), bd = b.toDense();

  // c(0, 1) cancels the product, c(2, 2) is an explicit zero, column 3 and row 2 have no product entries.
  Dst c(5, 6);
  c.insert(0, 1) = Scalar(-2);
  c.insert(2, 2) = Scalar(0);
  c.insert(2, 3) = Scalar(7);
  c.insert(4, 0) = Scalar(1);
  c.insert(4, 4) = Scalar(-4);
  VERIFY(!c.isCompressed());
  Dense cd = c.toDense();
  Index patternSize = 9;  // the 5 of c and the 6 of the product, sharing (0, 1) and (4, 4)

  Dst sum = c;
  sum += a * b;
  VERIFY(sum.isCompressed());
  VERIFY_IS_EQUAL(sum.innerIndicesAreSorted(), sum.outerSize());
  VERIFY_IS_EQUAL(sum.nonZeros(), patternSize);
  VERIFY_IS_EQUAL(sum.coeff(0, 1), Scalar(0));
  VERIFY_IS_EQUAL(Dense(sum.toDense()), Dense(cd + ad * bd));
  sum -= a * b;
  VERIFY_IS_EQUAL(sum.nonZeros(), patternSize);
  VERIFY_IS_EQUAL(Dense(sum.toDense()), cd);

  Scalar alpha = Scalar(3);
  sum = c;
  sum += alpha * (a * b);
  VERIFY_IS_EQUAL(Dense(sum.toDense()), Dense(cd + alpha * (ad * bd)));
  sum -= (a * b) * alpha;
  VERIFY_IS_EQUAL(Dense(sum.toDense()), cd);

  // An empty product leaves the pattern and the values of dst, now compressed.
  sum = c;
  sum += a * SparseMatrix<Scalar>(4, 6);
  VERIFY(sum.isCompressed());
  VERIFY_IS_EQUAL(sum.nonZeros(), Index(5));
  VERIFY_IS_EQUAL(Dense(sum.toDense()), cd);
  // An empty dst takes the pattern of the product.
  Dst empty(5, 6);
  empty += a * b;
  VERIFY_IS_EQUAL(empty.nonZeros(), Index(6));
  VERIFY_IS_EQUAL(Dense(empty.toDense()), Dense(ad * bd));

  // The operands may be dst itself.
  Dst square(4, 4);
  Dense squared = Dense::Zero(4, 4);
  for (Index k = 0; k < 4; ++k) square.insert(k, (k + 1) % 4) = Scalar(k + 1);
  square.insert(2, 2) = Scalar(-1);
  squared = square.toDense();
  square += square * square;
  VERIFY_IS_EQUAL(Dense(square.toDense()), Dense(squared + squared * squared));
  squared = square.toDense();
  square -= square.transpose() * square;
  VERIFY_IS_EQUAL(Dense(square.toDense()), Dense(squared - squared.transpose() * squared));

  // An inner panel of a larger matrix.
  SparseMatrix<Scalar, DstOrder> big(DstOrder == ColMajor ? 5 : 8, DstOrder == ColMajor ? 8 : 6);
  big.insert(1, 1) = Scalar(4);
  big.insert(4, 5) = Scalar(2);
  Dense bigd = big.toDense();
  big.innerVectors(1, DstOrder == ColMajor ? 6 : 5) += a * b;
  if (DstOrder == ColMajor)
    bigd.middleCols(1, 6) += ad * bd;
  else
    bigd.middleRows(1, 5) += ad * bd;
  VERIFY_IS_EQUAL(Dense(big.toDense()), bigd);
  // Merged with the panel: a scaled and a pruned product.
  big.innerVectors(1, DstOrder == ColMajor ? 6 : 5) -= alpha * (a * b);
  big.innerVectors(1, DstOrder == ColMajor ? 6 : 5) += (a * b).pruned();
  if (DstOrder == ColMajor)
    bigd.middleCols(1, 6) += ad * bd - alpha * (ad * bd);
  else
    bigd.middleRows(1, 5) += ad * bd - alpha * (ad * bd);
  VERIFY_IS_EQUAL(Dense(big.toDense()), bigd);

  // A sparse vector.
  using DenseVector = Matrix<Scalar, Dynamic, 1>;
  SparseVector<Scalar> v(5), w(4);
  v.insert(1) = Scalar(2);
  v.insert(3) = Scalar(-1);
  w.insert(0) = Scalar(3);
  w.insert(2) = Scalar(1);
  DenseVector vd = v.toDense();
  v += a * w;
  VERIFY_IS_EQUAL(DenseVector(v.toDense()), DenseVector(vd + ad * w.toDense()));
  v -= (a * w) * alpha;
  v += (a * w).pruned();
  VERIFY_IS_EQUAL(DenseVector(v.toDense()),
                  DenseVector(vd + ad * w.toDense() - (ad * w.toDense()) * alpha + ad * w.toDense()));

  // A compressed dst whose pattern holds the product's takes it into its own values, keeping its storage.
  Dst held = c;
  held += a * b;
  held.makeCompressed();
  Dense heldd = held.toDense();
  const Scalar* heldValues = held.valuePtr();
  held += a * b;
  VERIFY(held.valuePtr() == heldValues);
  VERIFY_IS_EQUAL(held.nonZeros(), patternSize);
  VERIFY_IS_EQUAL(Dense(held.toDense()), Dense(heldd + ad * bd));
  held -= alpha * (a * b);
  VERIFY(held.valuePtr() == heldValues);
  VERIFY_IS_EQUAL(Dense(held.toDense()), Dense(heldd + ad * bd - alpha * (ad * bd)));

  // A vector of the product outside the pattern of dst ends the in-place sum: dst gains the entry, and the vectors
  // before it, already summed, are not summed again.
  Dst partial = held;
  partial.prune([](Index i, Index j, const Scalar&) { return !(i == 4 && j == 4); });
  VERIFY(partial.isCompressed());
  Dense partiald = partial.toDense();
  partial += a * b;
  VERIFY_IS_EQUAL(partial.innerIndicesAreSorted(), partial.outerSize());
  VERIFY_IS_EQUAL(partial.nonZeros(), patternSize);
  VERIFY_IS_EQUAL(Dense(partial.toDense()), Dense(partiald + ad * bd));

  // dst in an operand is summed out of place, whatever its pattern.
  Dst diagonal(4, 4);
  for (Index k = 0; k < 4; ++k) diagonal.insert(k, k) = Scalar(k + 2);
  diagonal.makeCompressed();
  Dense diagonald = diagonal.toDense();
  diagonal += diagonal * diagonal;
  VERIFY_IS_EQUAL(Dense(diagonal.toDense()), Dense(diagonald + diagonald * diagonald));
  diagonald = diagonal.toDense();
  diagonal -= diagonal.transpose() * diagonal.innerVectors(0, 4);
  VERIFY_IS_EQUAL(Dense(diagonal.toDense()), Dense(diagonald - diagonald.transpose() * diagonald));
}

// dst += (a * b).pruned(reference, epsilon) and -= prune the product before adding dst: an entry of the product alone
// is kept only above the tolerance, an entry of dst alone always, and an entry of both is c + the pruned product, or
// c + 0 where the product was pruned. The result equals dst + the pruned product, built through a temporary.
template <typename Scalar, int DstOrder>
void test_sparse_product_add_assign_pruned() {
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Dst = SparseMatrix<Scalar, DstOrder>;
  using Real = typename NumTraits<Scalar>::Real;
  SparseMatrix<Scalar> a(5, 4), b(4, 6);
  a.insert(0, 0) = Scalar(1);
  a.insert(3, 0) = Scalar(Real(1) / Real(1024));
  a.insert(1, 2) = Scalar(-3);
  a.insert(4, 3) = Scalar(5);
  a.insert(2, 3) = Scalar(Real(1) / Real(4096));
  b.insert(0, 1) = Scalar(2);
  b.insert(2, 1) = Scalar(1);
  b.insert(0, 4) = Scalar(-1);
  b.insert(3, 4) = Scalar(3);
  b.insert(3, 5) = Scalar(Real(1) / Real(2));
  // The product: (0,1) 2, (3,1) 1/512, (1,1) -3, (0,4) -1, (3,4) -1/1024, (4,4) 15, (2,4) 3/4096, (4,5) 5/2,
  // (2,5) 1/8192. A tolerance of 1/100 prunes (3,1), (3,4), (2,4) and (2,5); c shares (3,1), (0,1) and (4,4).
  // c(3, 1) holds a pruned entry, c(0, 1) cancels a kept one, c(2, 2) is an explicit zero, c(1, 3) is c's alone.
  Dst c(5, 6);
  c.insert(3, 1) = Scalar(7);
  c.insert(0, 1) = Scalar(-2);
  c.insert(2, 2) = Scalar(0);
  c.insert(1, 3) = Scalar(Real(1) / Real(4096));
  c.insert(4, 4) = Scalar(1);
  c.makeCompressed();
  for (Real tolerance : {Real(0), Real(1) / Real(100)}) {
    SparseMatrix<Scalar, DstOrder> product = (a * b).pruned(Real(1), tolerance);
    Dst expected = c + product;
    Dst sum = c;
    sum += (a * b).pruned(Real(1), tolerance);
    VERIFY(sum.isCompressed());
    VERIFY_IS_EQUAL(sum.innerIndicesAreSorted(), sum.outerSize());
    VERIFY_IS_EQUAL(sum.nonZeros(), expected.nonZeros());
    VERIFY_IS_EQUAL(sum.nonZeros(), Index(tolerance > Real(0) ? 8 : 11));
    VERIFY_IS_EQUAL(Dense(sum.toDense()), Dense(expected.toDense()));
    VERIFY_IS_EQUAL(sum.coeff(3, 1), Scalar(tolerance > Real(0) ? Scalar(7) : Scalar(7) + Scalar(Real(1) / Real(512))));
    VERIFY_IS_EQUAL(sum.coeff(1, 3), Scalar(Real(1) / Real(4096)));
    expected = c - product;
    sum = c;
    sum -= (a * b).pruned(Real(1), tolerance);
    VERIFY_IS_EQUAL(sum.nonZeros(), expected.nonZeros());
    VERIFY_IS_EQUAL(Dense(sum.toDense()), Dense(expected.toDense()));
    // An uncompressed dst, read through its inner nonzeros.
    Dst uncompressed = c;
    uncompressed.reserve(Matrix<Index, Dynamic, 1>::Constant(c.outerSize(), 2));
    VERIFY(!uncompressed.isCompressed());
    uncompressed += (a * b).pruned(Real(1), tolerance);
    VERIFY_IS_EQUAL(Dense(uncompressed.toDense()), Dense((c + product).toDense()));
  }
  // The operands may be dst itself.
  Dst square(4, 4);
  for (Index k = 0; k < 4; ++k) square.insert(k, (k + 1) % 4) = Scalar(k + 1);
  square.insert(2, 2) = Scalar(Real(1) / Real(1024));
  square.makeCompressed();
  Dst expected = square + Dst((square * square).pruned(Real(1), Real(1) / Real(100)));
  square += (square * square).pruned(Real(1), Real(1) / Real(100));
  VERIFY_IS_EQUAL(square.nonZeros(), expected.nonZeros());
  VERIFY_IS_EQUAL(Dense(square.toDense()), Dense(expected.toDense()));
}

#ifdef EIGEN_EXCEPTIONS
// A scalar whose + throws once countdown() additions have been made, when countdown() is positive.
struct throwing_sum_scalar {
  struct error {};
  long v;
  throwing_sum_scalar(long x = 0) : v(x) {}
  static int& countdown() {
    static int count = -1;
    return count;
  }
  throwing_sum_scalar operator+(const throwing_sum_scalar& b) const {
    if (countdown() > 0) {
      --countdown();
      if (countdown() == 0) throw error();
    }
    return throwing_sum_scalar(v + b.v);
  }
  throwing_sum_scalar& operator+=(const throwing_sum_scalar& b) { return *this = *this + b; }
  throwing_sum_scalar operator-(const throwing_sum_scalar& b) const { return throwing_sum_scalar(v - b.v); }
  throwing_sum_scalar& operator-=(const throwing_sum_scalar& b) { return *this = *this - b; }
  throwing_sum_scalar operator-() const { return throwing_sum_scalar(-v); }
  throwing_sum_scalar operator*(const throwing_sum_scalar& b) const { return throwing_sum_scalar(v * b.v); }
  bool operator==(const throwing_sum_scalar& b) const { return v == b.v; }
  bool operator!=(const throwing_sum_scalar& b) const { return v != b.v; }
};

namespace Eigen {
template <>
struct NumTraits<throwing_sum_scalar> : GenericNumTraits<throwing_sum_scalar> {
  using Real = throwing_sum_scalar;
  using NonInteger = throwing_sum_scalar;
  using Nested = throwing_sum_scalar;
  using Literal = throwing_sum_scalar;
  static constexpr int IsComplex = 0;
  static constexpr int IsInteger = 0;
  static constexpr int IsSigned = 1;
  static constexpr int RequireInitialization = 1;
  static constexpr int ReadCost = 1;
  static constexpr int AddCost = 1;
  static constexpr int MulCost = 1;
};
}  // namespace Eigen
#endif

// A += whose sum outgrows the StorageIndex after taking some vectors in place gives the basic exception guarantee: dst
// stays a valid matrix, each of its vectors holds either its old values or its sum, and none is added to twice. Column
// 0 of the product lies in the pattern of c and is added in place; the full sum needs 144 entries, which a signed char
// index cannot count. dst = dst + product goes through a temporary and leaves dst unchanged. A custom scalar whose +
// throws partway through a vector added in place leaves that vector unchanged too.
template <typename = void>
void test_sparse_product_add_assign_throw_guarantee() {
#ifdef EIGEN_EXCEPTIONS
  using Mat = SparseMatrix<double, ColMajor, signed char>;
  const int n = 12;
  Mat a(n, n), b(n, n), c(n, n);
  for (int i = 0; i < n; ++i) a.insert(i, 0) = 1.0 + i;
  for (int j = 0; j < n; ++j) b.insert(0, j) = 1.0;
  for (int i = 0; i < n; ++i) c.insert(i, 0) = 100.0;
  a.makeCompressed();
  b.makeCompressed();
  c.makeCompressed();
  MatrixXd cd = c.toDense(), pd = a.toDense() * b.toDense();

  auto throwsBadAlloc = [](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::bad_alloc&) {
      return true;
    }
    return false;
  };
  Mat sum = c;
  VERIFY(throwsBadAlloc([&] { sum = sum + a * b; }));
  VERIFY_IS_EQUAL(MatrixXd(sum.toDense()), cd);

  VERIFY(throwsBadAlloc([&] { sum += a * b; }));
  VERIFY_IS_EQUAL(sum.nonZeros(), Index(n));
  VERIFY(sum.isCompressed());
  MatrixXd sd = sum.toDense();
  for (Index j = 0; j < n; ++j) VERIFY(sd.col(j) == cd.col(j) || sd.col(j) == MatrixXd(cd.col(j) + pd.col(j)));

  // The product's 3 terms take no addition; the merge c + p of a custom scalar then throws at the countdown-th entry of
  // the column, which is added in place.
  using T = throwing_sum_scalar;
  SparseMatrix<T> ta(3, 1), tb(1, 1), tc(3, 1);
  for (int i = 0; i < 3; ++i) {
    ta.insert(i, 0) = T(i + 1);
    tc.insert(i, 0) = T(10 * (i + 1));
  }
  tb.insert(0, 0) = T(1);
  ta.makeCompressed();
  tb.makeCompressed();
  tc.makeCompressed();
  for (int countdown : {1, 2, 3}) {
    SparseMatrix<T> tsum = tc;
    const T* values = tsum.valuePtr();
    T::countdown() = countdown;
    bool threw = false;
    try {
      tsum += ta * tb;
    } catch (const throwing_sum_scalar::error&) {
      threw = true;
    }
    T::countdown() = -1;
    VERIFY(threw);
    VERIFY(tsum.valuePtr() == values);
    for (int i = 0; i < 3; ++i) VERIFY_IS_EQUAL(tsum.coeff(i, 0).v, long(10 * (i + 1)));
  }
  // Without a throw, the same update is in place.
  SparseMatrix<T> tsum = tc;
  const T* values = tsum.valuePtr();
  tsum += ta * tb;
  VERIFY(tsum.valuePtr() == values);
  for (int i = 0; i < 3; ++i) VERIFY_IS_EQUAL(tsum.coeff(i, 0).v, long(11 * (i + 1)));
#endif
}

// Edges of the in-place sum. Its sums start at -0, so an entry of dst that is -0 stays -0 whether or not a term reaches
// it, as in a fused sum out of place, which copies c where the product has no entry. (dst + product through a
// temporary computes -0 + 0 = +0 there instead.) A dst with fewer entries than its inner size is summed out of place,
// to the same result. An integer dst -= a product with the most negative value does not negate it: c - x * y is
// defined, -y is not.
template <typename = void>
void test_sparse_product_add_assign_in_place_edges() {
  SparseMatrix<double> a(3, 2), b(2, 2);
  a.insert(0, 0) = 1;
  a.insert(1, 0) = -0.0;
  b.insert(0, 0) = 2;
  b.insert(1, 1) = 3;
  // The product: (0, 0) 2, (1, 0) -0, and column 1 empty. c(2, 0) is -0 and unreached, c(1, 0) -0 + -0.
  SparseMatrix<double> c(3, 2);
  c.insert(0, 0) = 5;
  c.insert(1, 0) = -0.0;
  c.insert(2, 0) = -0.0;
  c.insert(1, 1) = -0.0;
  c.makeCompressed();
  for (bool inPlace : {true, false}) {
    SparseMatrix<double> sum = c;
    if (!inPlace) sum.uncompress();
    const double* values = sum.valuePtr();
    sum += a * b;
    VERIFY(!inPlace || sum.valuePtr() == values);
    VERIFY_IS_EQUAL(sum.nonZeros(), Index(4));
    VERIFY_IS_EQUAL(sum.coeff(0, 0), 7.0);
    VERIFY(std::signbit(sum.coeff(1, 0)) && sum.coeff(1, 0) == 0.0);
    VERIFY(std::signbit(sum.coeff(2, 0)) && sum.coeff(2, 0) == 0.0);
    VERIFY(std::signbit(sum.coeff(1, 1)) && sum.coeff(1, 1) == 0.0);
  }

  // A tall dst: 2 entries, 1000 rows.
  SparseMatrix<double> tallA(1000, 1), tallB(1, 2), tall(1000, 2);
  tallA.insert(998, 0) = 2;
  tallB.insert(0, 0) = 3;
  tall.insert(998, 0) = 1;
  tall.insert(5, 1) = 4;
  tall.makeCompressed();
  tall += tallA * tallB;
  VERIFY_IS_EQUAL(tall.nonZeros(), Index(2));
  VERIFY_IS_EQUAL(tall.coeff(998, 0), 7.0);
  VERIFY_IS_EQUAL(tall.coeff(5, 1), 4.0);

  // Fused -= sums -x y after the identity -0, so a product entry that cancels to +0 gives +0 + c = +0 at c = -0, where
  // c - p through a temporary gives -0; an entry of c that no term reaches stays -0, as c - 0 does.
  SparseMatrix<double> cancelA(2, 2), cancelB(2, 1), cancel(2, 1);
  cancelA.insert(0, 0) = 1;
  cancelA.insert(0, 1) = 1;
  cancelB.insert(0, 0) = 1;
  cancelB.insert(1, 0) = -1;
  cancel.insert(0, 0) = -0.0;
  cancel.insert(1, 0) = -0.0;
  cancel.makeCompressed();
  for (bool inPlace : {true, false}) {
    SparseMatrix<double> sum = cancel;
    if (!inPlace) sum.uncompress();
    const double* values = sum.valuePtr();
    sum -= cancelA * cancelB;
    VERIFY(!inPlace || sum.valuePtr() == values);
    VERIFY_IS_EQUAL(sum.nonZeros(), Index(2));
    VERIFY(!std::signbit(sum.coeff(0, 0)) && sum.coeff(0, 0) == 0.0);
    VERIFY(std::signbit(sum.coeff(1, 0)) && sum.coeff(1, 0) == 0.0);
  }

  SparseMatrix<int> x(1, 1), y(1, 1), z(1, 1);
  x.insert(0, 0) = 1;
  y.insert(0, 0) = (std::numeric_limits<int>::min)();
  z.insert(0, 0) = -1;
  z.makeCompressed();
  z -= x * y;
  VERIFY_IS_EQUAL(z.coeff(0, 0), (std::numeric_limits<int>::max)());
}

// bool, half and bfloat16 are arithmetic to sparse_sum_has_identity, so += takes the fused path, whose in-place sums
// start at bool(0) or -0, and half and bfloat16 -= negates each rhs value. Each equals the sum through a temporary
// product, in place and out of place.
template <typename Dst>
void sparse_product_sub_assign_narrow(const Dst&, const Dst&, const Dst&, std::false_type) {}
template <typename Dst>
void sparse_product_sub_assign_narrow(const Dst& a, const Dst& b, const Dst& c, std::true_type) {
  Dst sum = c;
  const typename Dst::Scalar* values = sum.valuePtr();
  sum -= a * b;
  VERIFY(c.nonZeros() < c.innerSize() || sum.valuePtr() == values);
  VERIFY(sum.toDense() == Dst(c - Dst(a * b)).toDense());
}
template <typename Scalar>
void test_sparse_product_add_assign_narrow() {
  using Dst = SparseMatrix<Scalar>;
  // The product: (0, 0) 1, (1, 0) 3, (2, 0) 2, (0, 2) 2, (2, 2) 4.
  Dst a(3, 2), b(2, 3);
  a.insert(0, 0) = Scalar(1);
  a.insert(2, 0) = Scalar(2);
  a.insert(1, 1) = Scalar(3);
  b.insert(0, 0) = Scalar(1);
  b.insert(1, 0) = Scalar(1);
  b.insert(0, 2) = Scalar(1);
  for (bool held : {false, true}) {
    Dst c(3, 3);
    c.insert(0, 1) = Scalar(1);
    if (held) {
      c.insert(0, 0) = Scalar(1);
      c.insert(1, 0) = Scalar(1);
      c.insert(2, 0) = Scalar(1);
      c.insert(0, 2) = Scalar(1);
      c.insert(2, 2) = Scalar(1);
    }
    c.makeCompressed();
    Dst sum = c;
    const Scalar* values = sum.valuePtr();
    sum += a * b;
    VERIFY(!held || sum.valuePtr() == values);
    VERIFY_IS_EQUAL(sum.nonZeros(), Index(6));
    VERIFY(sum.toDense() == Dst(c + Dst(a * b)).toDense());
    sparse_product_sub_assign_narrow(a, b, c, internal::bool_constant<!std::is_same<Scalar, bool>::value>());
  }
}

// The rounding of dst ?= lhs * rhs and dst ?= alpha * (lhs * rhs), with values whose sums depend on their order but
// are exact under FMA contraction. With e = 2^-53, fl(fl(e + 1) + e) = 1 and fl(fl(e + e) + 1) = 1 + 2^-52, so dst
// must come after the terms; and 3 fl(1 + e) = 3 but fl(3 + 3e) = 3 + 2^-51, so alpha must scale the finished sum.
// For a column-major dst, each case is checked on the marked, direct and appended paths of the accumulator, on its
// sorting network, and in place; a row-major dst takes the transposed problem, whose terms come in the same order.
template <int DstOrder>
void test_sparse_product_add_assign_rounding() {
  using Dst = SparseMatrix<double, DstOrder>;
  using Dense = MatrixXd;
  double e = std::ldexp(1.0, -53);
  // lhs is rows x 2 and rhs 2 x cols, so that each entry (i, j) of the product sums lhs(i, 0) * rhs(0, j) first.
  // Column 0 of lhs holds `first` at row 0 and 1 at each row of pad, column 1 holds `second` at row 0. Column 0 of
  // rhs is (0, 1) if marked, which makes the next vector marked, and its last column is (1, 1). dst holds c at
  // (0, cols - 1) and, if held, zeros at the other entries of the product. Entry (0, cols - 1) must be
  // c + s(first + second), each operation rounded, with s(p) = p, -p, alpha p or -alpha p.
  auto run = [&](Index rows, const std::vector<Index>& pad, bool marked, bool held, double first, double second,
                 double c, double alpha, bool subtract) {
    Index cols = marked ? 2 : 1;
    SparseMatrix<double> lhs(rows, 2), rhs(2, cols), dst(rows, cols);
    lhs.insert(0, 0) = first;
    for (Index i : pad) lhs.insert(i, 0) = 1;
    lhs.insert(0, 1) = second;
    if (marked) rhs.insert(1, 0) = 1;
    rhs.insert(0, cols - 1) = 1;
    rhs.insert(1, cols - 1) = 1;
    dst.insert(0, cols - 1) = c;
    if (held) {
      for (Index i : pad) dst.insert(i, cols - 1) = 0;
      if (marked) dst.insert(0, 0) = 0;
    }
    dst.makeCompressed();
    double p = alpha == 0 ? first + second : alpha * (first + second);
    double expected = subtract ? c - p : c + p;
    Dense reference = dst.toDense();
    Dense product = lhs.toDense() * rhs.toDense();
    for (Index i : pad) VERIFY_IS_EQUAL(product(i, cols - 1), 1.0);
    // The transposed problem for a row-major dst: dst^T ?= rhs^T * lhs^T.
    SparseMatrix<double> lhsT = lhs.transpose(), rhsT = rhs.transpose();
    const SparseMatrix<double>& l = DstOrder == ColMajor ? lhs : rhsT;
    const SparseMatrix<double>& r = DstOrder == ColMajor ? rhs : lhsT;
    Dst sum;
    if (DstOrder == ColMajor)
      sum = dst;
    else
      sum = dst.transpose();
    const double* values = sum.valuePtr();
    bool inPlace = held && sum.nonZeros() >= sum.innerSize();
    if (alpha == 0 && !subtract)
      sum += l * r;
    else if (alpha == 0)
      sum -= l * r;
    else if (!subtract)
      sum += alpha * (l * r);
    else
      sum -= (l * r) * alpha;
    VERIFY(!inPlace || sum.valuePtr() == values);
    Dense result = DstOrder == ColMajor ? Dense(sum.toDense()) : Dense(sum.toDense().transpose());
    VERIFY_IS_EQUAL(result(0, cols - 1), expected);
    Dense scaled = (alpha == 0 ? 1.0 : alpha) * product;
    for (Index i = 1; i < rows; ++i)
      VERIFY_IS_EQUAL(result(i, cols - 1), subtract ? reference(i, cols - 1) - scaled(i, cols - 1)
                                                    : reference(i, cols - 1) + scaled(i, cols - 1));
  };
  std::vector<Index> none, dense, scattered;
  for (Index k = 1; k <= 30; ++k) dense.push_back(k);
  for (Index k = 1; k <= 30; ++k) scattered.push_back(k * 3000);
  struct Path {
    Index rows;
    const std::vector<Index>* pad;
    bool marked;
  };
  // network: 3 entries; direct: 33 entries in a range of 31, which a held dst of 31 entries takes in place; appended:
  // 33 entries in a range of 90001; marked: the vector after one of a single entry.
  for (const Path& path : {Path{4, &none, false}, Path{31, &dense, false}, Path{100000, &scattered, false},
                           Path{100000, &scattered, true}}) {
    for (bool held : {false, true}) {
      // c after the terms: (e + 1) + e = 1, and e - (e + 1) = e - 1, as negated terms in order give.
      run(path.rows, *path.pad, path.marked, held, e, 1, e, 0, false);
      run(path.rows, *path.pad, path.marked, held, e, 1, e, 0, true);
      // alpha scales the finished sum: 3 (1 + e) = 3, not 3 + 3e.
      run(path.rows, *path.pad, path.marked, held, 1, e, 0, 3, false);
      run(path.rows, *path.pad, path.marked, held, 1, e, 0, 3, true);
    }
  }
  // A 1 x 1 dst, which holds the product in place once it has its entry.
  for (bool subtract : {false, true}) {
    run(1, none, false, true, e, 1, e, 0, subtract);
    run(1, none, false, true, 1, e, 0, 3, subtract);
  }

  // alpha * (x * y) where alpha * y overflows or underflows, in place and out of place. A held c is an explicit 0, so
  // that c + alpha p = 1e-100 differs from the c + x (alpha y) = 0 of scaling each rhs value.
  for (bool held : {false, true}) {
    for (double x : {1e-200, 1e300}) {
      double y = x < 1 ? 1e200 : 1e-200, alpha = y;
      SparseMatrix<double> lhs(1, 1), rhs(1, 1);
      lhs.insert(0, 0) = x;
      rhs.insert(0, 0) = y;
      Dst sum(1, 1);
      if (held) sum.insert(0, 0) = 0.0;
      sum.makeCompressed();
      Dst expected = sum + alpha * Dst(lhs * rhs);
      sum += alpha * (lhs * rhs);
      VERIFY_IS_EQUAL(sum.coeff(0, 0), expected.coeff(0, 0));
      VERIFY((numext::isfinite)(sum.coeff(0, 0)) && sum.coeff(0, 0) != 0.0);
    }
  }

  // A merged sum takes the signs of zeros from c + p, c + 0 and 0 + p, as the sum through a temporary product does:
  // c = -0 at an index the product does not reach, and p = +0 by cancellation where c = -0.
  {
    SparseMatrix<double> lhs(3, 2), rhs(2, 1);
    lhs.insert(0, 0) = 1;
    lhs.insert(0, 1) = 1;
    lhs.insert(1, 0) = -0.0;
    rhs.insert(0, 0) = 1;
    rhs.insert(1, 0) = -1;
    for (bool held : {false, true}) {
      Dst c(3, 1);
      c.insert(0, 0) = -0.0;
      c.insert(2, 0) = -0.0;
      if (held) c.insert(1, 0) = -0.0;
      c.makeCompressed();
      Dst product = lhs * rhs, pruned = (lhs * rhs).pruned(1.0, -1.0);
      auto check = [](const Dst& result, const Dst& expected) {
        VERIFY_IS_EQUAL(result.nonZeros(), expected.nonZeros());
        for (Index i = 0; i < 3; ++i) {
          VERIFY_IS_EQUAL(result.coeff(i, 0), expected.coeff(i, 0));
          VERIFY_IS_EQUAL(bool(std::signbit(result.coeff(i, 0))), bool(std::signbit(expected.coeff(i, 0))));
        }
      };
      Dst sum = c;
      sum += 1.0 * (lhs * rhs);
      check(sum, Dst(c + 1.0 * product));
      sum = c;
      sum -= (lhs * rhs) * 1.0;
      check(sum, Dst(c - product * 1.0));
      sum = c;
      sum += (lhs * rhs).pruned(1.0, -1.0);
      check(sum, Dst(c + pruned));
      sum = c;
      sum -= (lhs * rhs).pruned(1.0, -1.0);
      check(sum, Dst(c - pruned));
    }
  }

  // A compressed dst whose later vector is unsorted: the leading vectors are added in place, once, and the rest out
  // of place, to sorted vectors.
  {
    SparseMatrix<double> lhs(4, 4), rhs(4, 3);
    for (Index k = 0; k < 4; ++k) {
      lhs.insert(k, k) = double(k + 1);
      lhs.insert((k + 1) % 4, k) = 1;
    }
    for (Index j = 0; j < 3; ++j) rhs.insert(j, j) = 2;
    Dst dst = (lhs * rhs).pruned(1.0, -1.0);
    for (Index k = 0; k < 4; ++k) dst.coeffRef(k, 1) += 1;  // vector 1 of a column-major dst gains entries
    dst.coeffRef(3, 2) = 5;
    dst.makeCompressed();
    Index v = 1;
    Index begin = dst.outerIndexPtr()[v], end = dst.outerIndexPtr()[v + 1];
    VERIFY(end - begin >= 2);
    std::reverse(dst.innerIndexPtr() + begin, dst.innerIndexPtr() + end);
    VERIFY(dst.nonZeros() >= dst.innerSize());
    Dense reference = dst.toDense();
    Dst sum = dst;
    sum += lhs * rhs;
    VERIFY_IS_EQUAL(sum.innerIndicesAreSorted(), sum.outerSize());
    VERIFY_IS_EQUAL(Dense(sum.toDense()), Dense(reference + lhs.toDense() * rhs.toDense()));
  }
}

// Which compound assignments take dst as an addend: those into a SparseMatrix, a SparseVector or an inner panel of
// one, from a sparse product of the scalar of dst. The difference negates the rhs values only for signed
// floating-point and complex scalars, and otherwise subtracts the finished product.
template <typename = void>
void test_sparse_product_add_assign_selection() {
  using SpMat = SparseMatrix<double>;
  using Prod = Product<SpMat, SpMat, AliasFreeProduct>;
  STATIC_CHECK((internal::sparse_product_moves_negation<SpMat, SpMat>::value));
  using CSpMat = SparseMatrix<std::complex<float>>;
  STATIC_CHECK((internal::sparse_product_moves_negation<CSpMat, SpMat>::value));
  STATIC_CHECK(
      !(internal::sparse_product_moves_negation<SparseMatrix<AnnoyingScalar>, SparseMatrix<AnnoyingScalar>>::value));
  STATIC_CHECK(!(internal::sparse_product_moves_negation<SparseMatrix<unsigned>, SparseMatrix<unsigned>>::value));
  STATIC_CHECK(!(internal::sparse_product_moves_negation<SparseMatrix<int>, SparseMatrix<int>>::value));
  using CISpMat = SparseMatrix<std::complex<int>>;
  STATIC_CHECK(!(internal::sparse_product_moves_negation<CISpMat, CISpMat>::value));
  using QSpMat = SparseMatrix<noncommutative_scalar::Quaternion>;
  STATIC_CHECK(!(internal::sparse_product_moves_negation<QSpMat, QSpMat>::value));
  STATIC_CHECK((internal::sparse_product_takes_addend<SpMat, SpMat, SpMat>::value));
  STATIC_CHECK((internal::sparse_product_takes_addend<SpMat, SpMat, Transpose<SpMat>>::value));
  STATIC_CHECK((internal::sparse_product_takes_addend<SpMat, TriangularView<SpMat, Lower>,
                                                      SparseMatrix<double, RowMajor>>::value));
  STATIC_CHECK(!(internal::sparse_product_takes_addend<SparseMatrix<float>, SpMat, SpMat>::value));
  STATIC_CHECK(!(internal::sparse_product_takes_addend<SpMat, SpMat, PermutationMatrix<Dynamic>>::value));
  STATIC_CHECK((internal::sparse_product_takes_addend<SparseVector<double>, SpMat, SparseVector<double>>::value));
  STATIC_CHECK((internal::sparse_product_takes_addend<Block<SpMat, Dynamic, Dynamic, true>, SpMat, SpMat>::value));
  STATIC_CHECK(!(internal::sparse_product_takes_addend<Block<SpMat, Dynamic, Dynamic, false>, SpMat, SpMat>::value));
  STATIC_CHECK(
      !(internal::sparse_product_takes_addend<Block<const SpMat, Dynamic, Dynamic, true>, SpMat, SpMat>::value));
  using VecBlock = Block<SparseVector<double>, Dynamic, 1, true>;
  STATIC_CHECK(!(internal::sparse_product_takes_addend<VecBlock, SpMat, SparseVector<double>>::value));
  STATIC_CHECK(!(internal::sparse_product_takes_addend<Ref<SpMat>, SpMat, SpMat>::value));
  STATIC_CHECK(!(internal::sparse_product_takes_addend<Map<SpMat>, SpMat, SpMat>::value));
  STATIC_CHECK((internal::sparse_takes_scaled_product<SpMat, SpMat, SpMat, double>::value));
  STATIC_CHECK(!(internal::sparse_takes_scaled_product<SpMat, SpMat, SpMat, float>::value));
  // The specializations match the expressions that operator+= receives.
  SpMat a(2, 2);
  using Scaled = std::decay_t<decltype(2.0 * (a * a))>;
  using ScaledRight = std::decay_t<decltype((a * a) * 2.0)>;
  STATIC_CHECK((std::is_same<std::decay_t<decltype(a * a)>, Prod>::value));
  STATIC_CHECK((std::is_same<Scaled, CwiseBinaryOp<internal::scalar_product_op<double, double>,
                                                   const CwiseNullaryOp<internal::scalar_constant_op<double>,
                                                                        const Matrix<double, Dynamic, Dynamic>>,
                                                   const Prod>>::value));
  STATIC_CHECK(
      (std::is_same<ScaledRight, CwiseBinaryOp<internal::scalar_product_op<double, double>, const Prod,
                                               const CwiseNullaryOp<internal::scalar_constant_op<double>,
                                                                    const Matrix<double, Dynamic, Dynamic>>>>::value));
}

template <typename = void>
void test_sparse_product_mul_assign() {
  SparseMatrix<double> A(3, 3), B(3, 3);
  A.insert(0, 1) = 2;
  A.insert(2, 2) = 3;
  B.insert(1, 0) = 5;
  B.insert(2, 1) = 7;
  const MatrixXd ref = A.toDense() * B.toDense();
  A *= B;
  VERIFY_IS_APPROX(MatrixXd(A.toDense()), ref);
}

// A Block with no rows or no columns has data() == nullptr but a non-zero outerStride(); the product kernels must not
// offset that pointer. The failure is undefined behavior that only a sanitizer reports (-fsanitize=undefined).
template <int SparseOrder, int DenseOrder>
void test_sparse_dense_product_empty_blocks() {
  using DenseMatrix = Matrix<double, Dynamic, Dynamic, DenseOrder>;
  DenseMatrix big = DenseMatrix::Random(6, 6);
  DenseMatrix dstStorage = DenseMatrix::Constant(6, 6, 7.0);
  for (Index m : {0, 3})
    for (Index k : {0, 3})
      for (Index c : {0, 2}) {
        SparseMatrix<double, SparseOrder> A(m, k);
        for (Index i = 0; k > 0 && i < m; ++i) A.insert(i, i % k) = double(i + 1);
        const DenseMatrix refA = DenseMatrix(A);
        const DenseMatrix B = DenseMatrix::Random(k, c);
        big.block(1, 1, k, c) = B;
        const auto rhs = big.block(1, 1, k, c);
        const DenseMatrix ref = refA * B;

        const DenseMatrix Y = A * rhs;
        VERIFY_IS_EQUAL(Y.rows(), m);
        VERIFY_IS_EQUAL(Y.cols(), c);
        VERIFY_IS_APPROX(Y, ref);
        const DenseMatrix Z = rhs.transpose() * A.transpose();
        VERIFY_IS_EQUAL(Z.rows(), c);
        VERIFY_IS_EQUAL(Z.cols(), m);
        VERIFY_IS_APPROX(Z, ref.transpose());

        auto dst = dstStorage.block(1, 1, m, c);
        dst.noalias() = A * rhs;
        VERIFY_IS_APPROX(DenseMatrix(dst), ref);
        dst.noalias() += A * rhs;
        VERIFY_IS_APPROX(DenseMatrix(dst), DenseMatrix(2 * ref));
      }
}

template <int Order>
void test_sparse_cwise_product_operand_types() {
  using Left = noncommutative_scalar::TaggedScalar<0>;
  using Right = noncommutative_scalar::TaggedScalar<1>;
  using Result = noncommutative_scalar::TaggedScalar<2>;
  SparseMatrix<Left, Order> lhs(3, 3);
  lhs.reserve(VectorXi::Constant(3, 3));
  lhs.insert(0, 1) = Left(2);
  lhs.insert(2, 0) = Left(-3);
  Matrix<Right, Dynamic, Dynamic, Order> rhs(3, 3);
  for (Index j = 0; j < 3; ++j)
    for (Index i = 0; i < 3; ++i) rhs(i, j) = Right(int(i + 2 * j + 1));

  for (int compressed = 0; compressed < 2; ++compressed) {
    SparseMatrix<Result, Order> result = lhs.cwiseProduct(rhs);
    VERIFY_IS_EQUAL(result.nonZeros(), 2);
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i) VERIFY_IS_EQUAL(result.coeff(i, j).value, lhs.coeff(i, j).value * rhs(i, j).value);
    lhs.makeCompressed();
  }

  Matrix<Left, Dynamic, Dynamic, Order> denseLeft(3, 3);
  SparseMatrix<Right, Order> sparseRight(3, 3);
  sparseRight.reserve(VectorXi::Constant(3, 3));
  sparseRight.insert(0, 1) = Right(4);
  sparseRight.insert(2, 0) = Right(5);
  for (Index j = 0; j < 3; ++j)
    for (Index i = 0; i < 3; ++i) denseLeft(i, j) = Left(int(i + 2 * j + 1));
  for (int compressed = 0; compressed < 2; ++compressed) {
    const SparseMatrix<Result, Order> result = denseLeft.cwiseProduct(sparseRight);
    VERIFY_IS_EQUAL(result.nonZeros(), 2);
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i)
        VERIFY_IS_EQUAL(result.coeff(i, j).value, denseLeft(i, j).value * sparseRight.coeff(i, j).value);
    sparseRight.makeCompressed();
  }
}

template <int Order>
void test_sparse_cwise_sum_operand_types() {
  using Left = noncommutative_scalar::TaggedScalar<0>;
  using Right = noncommutative_scalar::TaggedScalar<1>;
  using Result = noncommutative_scalar::TaggedScalar<2>;
  SparseMatrix<Left, Order> lhs(3, 3);
  SparseMatrix<Right, Order> rhs(3, 3);
  lhs.reserve(VectorXi::Constant(3, 3));
  rhs.reserve(VectorXi::Constant(3, 3));
  lhs.insert(0, 1) = Left(2);
  lhs.insert(2, 0) = Left(-3);
  rhs.insert(0, 1) = Right(4);
  rhs.insert(1, 2) = Right(5);
  Matrix<Left, Dynamic, Dynamic, Order> denseLhs(3, 3);
  Matrix<Right, Dynamic, Dynamic, Order> denseRhs(3, 3);
  for (Index j = 0; j < 3; ++j)
    for (Index i = 0; i < 3; ++i) {
      denseLhs(i, j) = Left(int(i + j + 1));
      denseRhs(i, j) = Right(int(i - j - 1));
    }
  for (int compressed = 0; compressed < 2; ++compressed) {
    const SparseMatrix<Result, Order> sparse = lhs + rhs;
    const Matrix<Result, Dynamic, Dynamic, Order> denseSparse = denseLhs + rhs;
    const Matrix<Result, Dynamic, Dynamic, Order> sparseDense = lhs + denseRhs;
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(sparse.coeff(i, j).value, lhs.coeff(i, j).value + rhs.coeff(i, j).value);
        VERIFY_IS_EQUAL(denseSparse(i, j).value, denseLhs(i, j).value + rhs.coeff(i, j).value);
        VERIFY_IS_EQUAL(sparseDense(i, j).value, lhs.coeff(i, j).value + denseRhs(i, j).value);
      }
    lhs.makeCompressed();
    rhs.makeCompressed();
  }

  Matrix<double, 2, 2, Order> real = Matrix<double, 2, 2, Order>::Ones();
  SparseMatrix<std::complex<double>, Order> complex(2, 2);
  complex.insert(0, 1) = std::complex<double>(2, 3);
  const Matrix<std::complex<double>, 2, 2, Order> result = real + complex;
  for (Index j = 0; j < 2; ++j)
    for (Index i = 0; i < 2; ++i) VERIFY_IS_EQUAL(result(i, j), std::complex<double>(real(i, j)) + complex.coeff(i, j));
}

template <int Order>
void test_sparse_diagonal_products() {
  using DiagonalScalar = noncommutative_scalar::TaggedScalar<0>;
  using MatrixScalar = noncommutative_scalar::TaggedScalar<1>;
  using Scalar = noncommutative_scalar::NoncommutingBlock;
  DiagonalMatrix<DiagonalScalar, 3> diagonal;
  DiagonalMatrix<Scalar, 3> blockDiagonal;
  for (Index i = 0; i < 3; ++i) {
    diagonal.diagonal()(i) = DiagonalScalar(int(i) + 2);
    blockDiagonal.diagonal()(i).values = {{1, 0, int(i) + 2, 1}};
  }
  SparseMatrix<MatrixScalar, Order> matrix(3, 3);
  SparseMatrix<Scalar, Order> blocks(3, 3);
  matrix.reserve(VectorXi::Constant(3, 3));
  blocks.reserve(VectorXi::Constant(3, 3));
  matrix.insert(0, 1) = MatrixScalar(5);
  matrix.insert(2, 0) = MatrixScalar(-2);
  blocks.insert(0, 1).values = {{1, 2, 0, 1}};
  blocks.insert(2, 0).values = {{2, 1, 0, 1}};
  for (int compressed = 0; compressed < 2; ++compressed) {
    const SparseMatrix<noncommutative_scalar::TaggedScalar<2>, Order> left = diagonal * matrix;
    const SparseMatrix<noncommutative_scalar::TaggedScalar<3>, Order> right = matrix * diagonal;
    const SparseMatrix<Scalar, Order> blockLeft = blockDiagonal * blocks;
    const SparseMatrix<Scalar, Order> blockRight = blocks * blockDiagonal;
    VERIFY_IS_EQUAL(left.nonZeros(), matrix.nonZeros());
    VERIFY_IS_EQUAL(right.nonZeros(), matrix.nonZeros());
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i) {
        VERIFY_IS_EQUAL(left.coeff(i, j).value, diagonal.diagonal()(i).value * matrix.coeff(i, j).value);
        VERIFY_IS_EQUAL(right.coeff(i, j).value, matrix.coeff(i, j).value * diagonal.diagonal()(j).value);
        const Scalar expectedLeft = blockDiagonal.diagonal()(i) * blocks.coeff(i, j);
        const Scalar expectedRight = blocks.coeff(i, j) * blockDiagonal.diagonal()(j);
        VERIFY(blockLeft.coeff(i, j).values == expectedLeft.values);
        VERIFY(blockRight.coeff(i, j).values == expectedRight.values);
      }
    matrix.makeCompressed();
    blocks.makeCompressed();
  }
}

// The diagonal is evaluated at most once, however many outer vectors the sparse operand has.
template <int Order>
void test_sparse_diagonal_expression_products() {
  const Index size = 64;
  const VectorXd v = VectorXd::LinSpaced(size, 1.0, 2.0);
  const DiagonalMatrix<double, Dynamic> d(v);
  SparseMatrix<double, Order> m(size, size), res;
  m.insert(3, 5) = 2.0;
  m.insert(7, 1) = -1.0;
  m.insert(40, 5) = 4.0;
  const MatrixXd refM = m;
  const MatrixXd refLeft = v.cwiseInverse().asDiagonal() * refM;
  const MatrixXd refRight = refM * v.cwiseInverse().asDiagonal();

  nb_dense_temporaries = 0;
  res = v.cwiseInverse().asDiagonal() * m;
  VERIFY(nb_dense_temporaries <= 1);
  VERIFY_IS_APPROX(res.toDense(), refLeft);

  nb_dense_temporaries = 0;
  res = m * v.cwiseInverse().asDiagonal();
  VERIFY(nb_dense_temporaries <= 1);
  VERIFY_IS_APPROX(res.toDense(), refRight);

  nb_dense_temporaries = 0;
  res = d.inverse() * m;
  VERIFY(nb_dense_temporaries <= 1);
  VERIFY_IS_APPROX(res.toDense(), refLeft);

  nb_dense_temporaries = 0;
  res = m * d.inverse();
  VERIFY(nb_dense_temporaries <= 1);
  VERIFY_IS_APPROX(res.toDense(), refRight);
}

// A narrow StorageIndex bounds the stored inner indices, not the dimensions: n exceeds its range, and the far entry
// lies in the last outer vector, so that its inner index fits. The diagonal of a sparse matrix has that matrix's
// StorageIndex, and so has its product with the selfadjoint view.
template <int Order>
void test_selfadjoint_diagonal_narrow_index() {
  using SpMat = SparseMatrix<double, Order, short>;
  const Index n = Index(NumTraits<short>::highest()) + 1000;
  const Index last = n - 1;
  SpMat m(n, n);
  m.insert(1, 1) = 3.0;
  (SpMat::IsRowMajor ? m.insert(last, 1) : m.insert(1, last)) = 2.0;
  m.makeCompressed();
  const SpMat& cm = m;
  const auto farCoeff = [&](const SpMat& s) { return SpMat::IsRowMajor ? s.coeff(last, 1) : s.coeff(1, last); };

  // m(1, 1) scales row 1 from the left and column 1 from the right; m(last, last) is zero.
  const SpMat left = cm.diagonal().asDiagonal() * cm.template selfadjointView<Upper | Lower>();
  VERIFY_IS_EQUAL(left.nonZeros(), 2);
  VERIFY_IS_EQUAL(left.coeff(1, 1), 9.0);
  VERIFY_IS_EQUAL(farCoeff(left), SpMat::IsRowMajor ? 0.0 : 6.0);

  const SpMat right = cm.template selfadjointView<Upper | Lower>() * cm.diagonal().asDiagonal();
  VERIFY_IS_EQUAL(right.nonZeros(), 2);
  VERIFY_IS_EQUAL(right.coeff(1, 1), 9.0);
  VERIFY_IS_EQUAL(farCoeff(right), SpMat::IsRowMajor ? 6.0 : 0.0);
}

// Checks the expressions that nest the sparse product xpr against the dense reference ref. A lazily evaluated
// sparse product is iterated in the storage order of its evaluator, which its traits have to report.
template <typename Xpr, typename DenseMat>
void check_nested_lazy_sparse_product(const Xpr& xpr, const DenseMat& ref) {
  using Scalar = typename Xpr::Scalar;
  const bool rowMajor = (int(internal::evaluator<Xpr>::Flags) & RowMajorBit) != 0;
  VERIFY_IS_EQUAL((int(internal::traits<Xpr>::Flags) & RowMajorBit) != 0, rowMajor);
  VERIFY_IS_EQUAL(bool(xpr.eval().IsRowMajor), rowMajor);
  VERIFY_IS_APPROX(xpr.eval().toDense(), ref);

  const Scalar factor = internal::random<Scalar>();
  SparseMatrix<Scalar, ColMajor> colRes;
  SparseMatrix<Scalar, RowMajor> rowRes;
  DenseMat denseRes;
  VERIFY_IS_APPROX(colRes = xpr, ref);
  VERIFY_IS_APPROX(rowRes = xpr, ref);
  VERIFY_IS_APPROX(denseRes = xpr, ref);
  VERIFY_IS_APPROX(colRes = xpr.transpose(), ref.transpose());
  VERIFY_IS_APPROX(rowRes = xpr.transpose(), ref.transpose());
  VERIFY_IS_APPROX(colRes = xpr.adjoint(), ref.adjoint());
  VERIFY_IS_APPROX(colRes = xpr + xpr, ref + ref);
  VERIFY_IS_APPROX(rowRes = xpr - xpr * factor, ref - ref * factor);
  VERIFY_IS_APPROX(colRes = -xpr, -ref);
  VERIFY_IS_APPROX(colRes = xpr.cwiseProduct(xpr), ref.cwiseProduct(ref));
  VERIFY_IS_APPROX(colRes = xpr.template triangularView<Upper>(), DenseMat(ref.template triangularView<Upper>()));
  VERIFY_IS_APPROX(rowRes = xpr.block(1, 0, ref.rows() - 1, ref.cols()), ref.block(1, 0, ref.rows() - 1, ref.cols()));
  const DenseMat x = DenseMat::Random(ref.cols(), 2);
  VERIFY_IS_APPROX(denseRes = xpr * x, ref * x);
  VERIFY_IS_APPROX(colRes = xpr * factor, ref * factor);
  // factor * (a * b) is evaluated as (factor * a) * b, a product that does not outlive the evaluator's construction.
  VERIFY_IS_APPROX(colRes = factor * xpr, factor * ref);
  VERIFY_IS_APPROX(rowRes = factor * xpr, factor * ref);
  VERIFY_IS_APPROX(denseRes = factor * xpr, factor * ref);
  VERIFY_IS_APPROX(colRes = (factor * xpr).transpose(), factor * ref.transpose());
  VERIFY_IS_APPROX(rowRes = factor * xpr + factor * xpr, factor * ref + factor * ref);
}

// The operands are expressions whose evaluators refer to them: blocks, a sparse view and a triangular view.
template <typename Scalar, int Order>
void test_sparse_diagonal_product_nesting() {
  using SparseMat = SparseMatrix<Scalar, Order>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVec = Matrix<Scalar, Dynamic, 1>;
  const Index rows = internal::random<Index>(4, 12), cols = internal::random<Index>(4, 12);
  DenseMat refS = DenseMat::Zero(rows, cols);
  SparseMat s(rows, cols);
  initSparse<Scalar>(0.5, refS, s);
  const DenseVec dr = DenseVec::Random(rows), dc = DenseVec::Random(cols);
  const DiagonalMatrix<Scalar, Dynamic> diagRows(dr), diagCols(dc);
  const Index r0 = internal::random<Index>(0, rows - 2), nr = internal::random<Index>(1, rows - r0);
  const Index c0 = internal::random<Index>(0, cols - 2), nc = internal::random<Index>(1, cols - c0);
  const Index n = (std::min)(rows, cols);

  check_nested_lazy_sparse_product(diagRows * s, DenseMat(diagRows * refS));
  check_nested_lazy_sparse_product(s * diagCols, DenseMat(refS * diagCols));
  check_nested_lazy_sparse_product(dc.asDiagonal() * s.transpose(), DenseMat(dc.asDiagonal() * refS.transpose()));
  check_nested_lazy_sparse_product(s.adjoint() * dr.asDiagonal(), DenseMat(refS.adjoint() * dr.asDiagonal()));
  check_nested_lazy_sparse_product(diagRows * s.middleCols(c0, nc), DenseMat(diagRows * refS.middleCols(c0, nc)));
  check_nested_lazy_sparse_product(s.middleRows(r0, nr) * diagCols, DenseMat(refS.middleRows(r0, nr) * diagCols));
  check_nested_lazy_sparse_product(dr.segment(r0, nr).asDiagonal() * s.middleRows(r0, nr),
                                   DenseMat(dr.segment(r0, nr).asDiagonal() * refS.middleRows(r0, nr)));
  check_nested_lazy_sparse_product(s.middleCols(c0, nc) * dc.segment(c0, nc).asDiagonal(),
                                   DenseMat(refS.middleCols(c0, nc) * dc.segment(c0, nc).asDiagonal()));
  check_nested_lazy_sparse_product(s.block(r0, c0, nr, nc) * dc.segment(c0, nc).asDiagonal(),
                                   DenseMat(refS.block(r0, c0, nr, nc) * dc.segment(c0, nc).asDiagonal()));
  check_nested_lazy_sparse_product((dr + dr).asDiagonal() * (s + s), DenseMat((dr + dr).asDiagonal() * (refS + refS)));
  const Scalar factor = internal::random<Scalar>();
  SparseMat res;
  VERIFY_IS_APPROX(res = factor * (diagRows * refS.sparseView()), factor * (diagRows * refS));
  VERIFY_IS_APPROX(res = factor * (refS.sparseView() * diagCols), factor * (refS * diagCols));
  const DenseMat refUpper = refS.topLeftCorner(n, n).template triangularView<Upper>();
  check_nested_lazy_sparse_product(dr.head(n).asDiagonal() * s.topLeftCorner(n, n).template triangularView<Upper>(),
                                   DenseMat(dr.head(n).asDiagonal() * refUpper));
  check_nested_lazy_sparse_product(s.topLeftCorner(n, n).template triangularView<Upper>() * dc.head(n).asDiagonal(),
                                   DenseMat(refUpper * dc.head(n).asDiagonal()));
}

// A sparse selfadjoint view is assigned to a sparse matrix of another StorageIndex, and multiplied by one. The
// scaled product is such a product: (factor * t) has the StorageIndex of the dense constant.
template <typename Scalar, int Order>
void test_sparse_selfadjoint_other_index() {
  using SparseMat = SparseMatrix<Scalar, Order, int>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index size = internal::random<Index>(2, 12);
  DenseMat refT = DenseMat::Zero(size, size), refUp = DenseMat::Zero(size, size);
  SparseMat t(size, size), up(size, size);
  initSparse<Scalar>(0.5, refT, t);
  initSparse<Scalar>(0.5, refUp, up, ForceRealDiag | MakeUpperTriangular);
  const DenseMat refA = refUp.template selfadjointView<Upper>();
  const Scalar factor = internal::random<Scalar>();

  SparseMatrix<Scalar, Order, long long> wide = up.template selfadjointView<Upper>();
  VERIFY_IS_APPROX(wide.toDense(), refA);
  SparseMatrix<Scalar, Order, short> narrow = up.template selfadjointView<Upper>();
  VERIFY_IS_APPROX(narrow.toDense(), refA);
  wide += up.template selfadjointView<Upper>();
  VERIFY_IS_APPROX(wide.toDense(), refA + refA);
  narrow -= up.template selfadjointView<Upper>();
  VERIFY_IS_APPROX(narrow.toDense(), DenseMat::Zero(size, size));

  const SparseMatrix<Scalar, Order, long long> wideT = t;
  VERIFY_IS_APPROX(wide = wideT * up.template selfadjointView<Upper>(), refT * refA);
  VERIFY_IS_APPROX(wide = up.template selfadjointView<Upper>() * wideT, refA * refT);

  SparseMat res;
  VERIFY_IS_APPROX(res = factor * (t * up.template selfadjointView<Upper>()), factor * (refT * refA));
  VERIFY_IS_APPROX(res = factor * (up.template selfadjointView<Upper>() * t), factor * (refA * refT));
  VERIFY_IS_APPROX(res = (factor * (t * up.template selfadjointView<Upper>())).transpose(),
                   (factor * (refT * refA)).transpose());
  VERIFY_IS_APPROX(
      res = factor * (t * up.template selfadjointView<Upper>()) + factor * (up.template selfadjointView<Upper>() * t),
      factor * (refT * refA) + factor * (refA * refT));
  VERIFY_IS_APPROX(res = factor * (t.adjoint() * up.template selfadjointView<Upper>()),
                   factor * (refT.adjoint() * refA));
}

// The full matrix has up to twice the entries of the stored triangle. With short indices, the 19900 entries above the
// diagonal of a 200 by 200 matrix make 39800, which fit a long long index and not a short one: a short destination
// throws std::bad_alloc.
template <int Order>
void test_sparse_selfadjoint_index_limit() {
  using ShortMat = SparseMatrix<double, Order, short>;
  const Index size = 200;
  ShortMat up(size, size);
  Matrix<double, Dynamic, Dynamic> ref = Matrix<double, Dynamic, Dynamic>::Zero(size, size);
  std::vector<Triplet<double, short>> triplets;
  for (Index j = 0; j < size; ++j)
    for (Index i = 0; i < j; ++i) {
      const double value = double(1 + i + size * j);
      triplets.emplace_back(short(i), short(j), value);
      ref(i, j) = ref(j, i) = value;
    }
  up.setFromTriplets(triplets.begin(), triplets.end());
  VERIFY_IS_EQUAL(up.nonZeros(), size * (size - 1) / 2);
  const Matrix<double, Dynamic, Dynamic> refSym = ref.template selfadjointView<Upper>();

  SparseMatrix<double, Order, long long> wide;
  wide = up.template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(wide.nonZeros(), size * (size - 1));
  VERIFY_IS_EQUAL(wide.toDense(), refSym);
  wide.setZero();
  wide += up.template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(wide.toDense(), refSym);

  SparseMatrix<double, Order, int> mid;
  mid = up.template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(mid.toDense(), refSym);

#ifdef EIGEN_EXCEPTIONS
  const auto throwsBadAlloc = [](const std::function<void()>& assign) {
    try {
      assign();
    } catch (const std::bad_alloc&) {
      return true;
    }
    return false;
  };
  ShortMat narrow;
  VERIFY(throwsBadAlloc([&] { narrow = up.template selfadjointView<Upper>(); }));
  VERIFY(throwsBadAlloc([&] { narrow += up.template selfadjointView<Upper>(); }));
#endif
}

// A 257 by 257 matrix fits a signed char destination when its stored inner indices do; one that would need inner index
// 256 throws std::bad_alloc and leaves the destination as it was.
template <int Order>
void test_sparse_selfadjoint_narrow_coordinates() {
  using IntMat = SparseMatrix<double, Order, int>;
  using CharMat = SparseMatrix<double, Order, signed char>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  const Index size = 257;
  const auto makeMatrix = [&](const std::vector<Triplet<double, int>>& triplets) {
    IntMat m(size, size);
    m.setFromTriplets(triplets.begin(), triplets.end());
    return m;
  };

  const IntMat fits = makeMatrix({{2, 2, 1.0}, {10, 2, 2.0}, {100, 50, 3.0}});
  DenseMat ref = DenseMat::Zero(size, size);
  ref(2, 2) = 1.0;
  ref(10, 2) = ref(2, 10) = 2.0;
  ref(100, 50) = ref(50, 100) = 3.0;
  CharMat narrow = fits.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(narrow.toDense(), ref);
  narrow = fits.transpose().template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(narrow.toDense(), ref);
  const IntMat full = ref.sparseView();
  narrow = full.template selfadjointView<Upper | Lower>();
  VERIFY_IS_EQUAL(narrow.toDense(), ref);

#ifdef EIGEN_EXCEPTIONS
  const auto throwsBadAlloc = [](const std::function<void()>& assign) {
    try {
      assign();
    } catch (const std::bad_alloc&) {
      return true;
    }
    return false;
  };
  // A diagonal entry at inner index 256, and an off-diagonal entry at (200, 1), one of whose two mirror images needs
  // inner index 200.
  const IntMat diagonal = makeMatrix({{256, 256, 1.0}});
  const IntMat offDiagonal = makeMatrix({{200, 1, 1.0}});
  VERIFY(throwsBadAlloc([&] { narrow = diagonal.template selfadjointView<Lower>(); }));
  VERIFY(throwsBadAlloc([&] { narrow = diagonal.template selfadjointView<Upper>(); }));
  VERIFY(throwsBadAlloc([&] { narrow = offDiagonal.template selfadjointView<Lower>(); }));
  VERIFY(throwsBadAlloc([&] { narrow = offDiagonal.transpose().template selfadjointView<Upper>(); }));
  const IntMat fullOffDiagonal = DenseMat(offDiagonal.toDense().template selfadjointView<Lower>()).sparseView();
  VERIFY(throwsBadAlloc([&] { narrow = fullOffDiagonal.template selfadjointView<Upper | Lower>(); }));
  VERIFY_IS_EQUAL(narrow.toDense(), ref);
#endif
}

// Pruned selects the pruned product and drops the entries whose product row or column is empty.
template <bool Pruned, int LOrder, int ROrder, int DstOrder>
void test_sparse_product_operand_order() {
  using Scalar = noncommutative_scalar::NoncommutingBlock;
  SparseMatrix<Scalar, LOrder> lhs(2, 3);
  SparseMatrix<Scalar, ROrder> rhs(3, 2);
  lhs.reserve(VectorXi::Constant(lhs.outerSize(), 3));
  rhs.reserve(VectorXi::Constant(rhs.outerSize(), 3));
  lhs.insert(0, 0).values = {{1, 2, 0, 1}};
  lhs.insert(0, 2).values = {{2, 1, 0, 1}};
  rhs.insert(0, 1).values = {{1, 0, 3, 1}};
  rhs.insert(2, 1).values = {{2, 0, 1, 1}};
  if (!Pruned) {
    lhs.insert(1, 1).values = {{1, -1, 1, 1}};
    rhs.insert(1, 0).values = {{1, 1, 2, 1}};
  }
  for (int compressed = 0; compressed < 2; ++compressed) {
    SparseMatrix<Scalar, DstOrder> sparse(2, 2), publicSparse;
    Matrix<Scalar, Dynamic, Dynamic, DstOrder> dense;
    if (Pruned) {
      internal::conservative_sparse_sparse_product_selector<decltype(lhs), decltype(rhs), decltype(sparse)>::run(
          lhs, rhs, sparse, internal::sparse_product_keep_above<double>{0.0});
      publicSparse = (lhs * rhs).pruned(Scalar(0), 0.0);
    } else {
      sparse = lhs * rhs;
      dense = lhs * rhs;
    }
    VERIFY(sparse.innerIndicesAreSorted());
    VERIFY_IS_EQUAL(sparse.nonZeros(), Pruned ? 1 : 2);
    for (Index j = 0; j < 2; ++j)
      for (Index i = 0; i < 2; ++i) {
        Scalar expected;
        for (Index k = 0; k < 3; ++k) expected += lhs.coeff(i, k) * rhs.coeff(k, j);
        const Scalar other = Pruned ? publicSparse.coeff(i, j) : dense(i, j);
        VERIFY(sparse.coeff(i, j).values == expected.values);
        VERIFY(other.values == expected.values);
      }
    lhs.makeCompressed();
    rhs.makeCompressed();
  }
}

// Operands that both lack the storage order of the result. The selector converts the operands, or, when the product
// has fewer than 3 (nnz(lhs) + nnz(rhs)) flops, runs the kernel in their storage order and converts the result. Every
// lhs column has lhsPerColumn entries, so flops = lhsPerColumn * nnz(rhs) in both storage orders: the first three
// shapes convert the result, and the third, whose result vectors sum 3 terms of 3 entries, leaves marked vectors
// unsorted for the transpose; the last two have 8.6 times as many flops. The scalar does not commute, so a swapped
// operand order shows, and some sums cancel to zero, which the pruned product drops.
template <int OperandOrder>
void test_sparse_product_result_conversion() {
  using Scalar = noncommutative_scalar::NoncommutingBlock;
  constexpr int ResOrder = OperandOrder == ColMajor ? RowMajor : ColMajor;
  using Operand = SparseMatrix<Scalar, OperandOrder>;
  using Result = SparseMatrix<Scalar, ResOrder>;
  auto random_operand = [](Index rows, Index cols, Index perColumn) {
    Operand m(rows, cols);
    m.reserve(VectorXi::Constant(m.outerSize(), int(perColumn * cols / m.outerSize() + perColumn)));
    for (Index j = 0; j < cols; ++j) {
      std::set<Index> chosen;
      while (Index(chosen.size()) < perColumn) chosen.insert(internal::random<Index>(0, rows - 1));
      // A fifth of the entries are stored zeros, so that some sums are zero.
      for (Index i : chosen) {
        Scalar& entry = m.insert(i, j);
        if (internal::random<int>(0, 4) != 0)
          for (int& value : entry.values) value = internal::random<int>(-2, 2);
      }
    }
    return m;
  };
  struct Shape {
    Index rows, mid, cols, lhsPerColumn, rhsPerColumn;
  };
  const Shape shapes[] = {
      {60, 40, 30, 6, 1}, {30, 40, 60, 1, 6}, {40, 40, 40, 3, 3}, {60, 10, 30, 30, 4}, {30, 10, 60, 12, 5}};
  for (int s = 0; s < 5; ++s) {
    const Shape& shape = shapes[s];
    Operand lhs = random_operand(shape.rows, shape.mid, shape.lhsPerColumn);
    Operand rhs = random_operand(shape.mid, shape.cols, shape.rhsPerColumn);
    const bool convertsResult = OperandOrder == ColMajor ? internal::sparse_product_converts_result(lhs, rhs)
                                                         : internal::sparse_product_converts_result(rhs, lhs);
    VERIFY_IS_EQUAL(convertsResult, s < 3);

    // The reference sums the products in a dense matrix and marks the entries that the patterns generate.
    using Dense = Matrix<Scalar, Dynamic, Dynamic>;
    Dense expected = Dense::Constant(shape.rows, shape.cols, Scalar(0));
    Matrix<bool, Dynamic, Dynamic> generated = Matrix<bool, Dynamic, Dynamic>::Constant(shape.rows, shape.cols, false);
    for (Index lhsOuter = 0; lhsOuter < lhs.outerSize(); ++lhsOuter)
      for (typename Operand::InnerIterator lhsIt(lhs, lhsOuter); lhsIt; ++lhsIt)
        for (Index rhsOuter = 0; rhsOuter < rhs.outerSize(); ++rhsOuter)
          for (typename Operand::InnerIterator rhsIt(rhs, rhsOuter); rhsIt; ++rhsIt)
            if (rhsIt.row() == lhsIt.col()) {
              expected(lhsIt.row(), rhsIt.col()) += lhsIt.value() * rhsIt.value();
              generated(lhsIt.row(), rhsIt.col()) = true;
            }
    Index generatedCount = 0, nonZeroCount = 0;
    for (Index j = 0; j < shape.cols; ++j)
      for (Index i = 0; i < shape.rows; ++i) {
        generatedCount += generated(i, j);
        nonZeroCount += expected(i, j).values != Scalar(0).values;
      }
    VERIFY(nonZeroCount < generatedCount);

    for (int compressed = 0; compressed < 2; ++compressed) {
      Result conservative = lhs * rhs;
      // The public pruned product runs the selector for its own plain type; this selector is reached directly.
      Result pruned(shape.rows, shape.cols);
      internal::conservative_sparse_sparse_product_selector<Operand, Operand, Result>::run(
          lhs, rhs, pruned, internal::sparse_product_keep_above<double>{0.0});
      Result publicPruned = (lhs * rhs).pruned(Scalar(0), 0.0);
      for (const Result* result : {&conservative, &pruned, &publicPruned}) {
        VERIFY(result->isCompressed());
        VERIFY_IS_EQUAL(result->innerIndicesAreSorted(), result->outerSize());
        VERIFY_IS_EQUAL(result->nonZeros(), result == &conservative ? generatedCount : nonZeroCount);
        for (Index j = 0; j < shape.cols; ++j)
          for (Index i = 0; i < shape.rows; ++i) VERIFY(result->coeff(i, j).values == expected(i, j).values);
      }
      lhs.makeCompressed();
      rhs.makeCompressed();
    }
  }
}

// A selector that converts the result runs the kernel without sorting its marked vectors, which the counting transpose
// then sorts. The result columns here sum 3 terms of 4 entries in random order, so they are marked and some are
// unsorted; each must hold the entries of the sorted kernel, and the transposed result must equal the sorted product.
template <typename = void>
void test_sparse_product_unsorted_kernel() {
  using SpMat = SparseMatrix<double, ColMajor>;
  using SpMatR = SparseMatrix<double, RowMajor>;
  SpMat lhs(200, 100), rhs(100, 40);
  lhs.reserve(VectorXi::Constant(100, 4));
  rhs.reserve(VectorXi::Constant(40, 3));
  for (Index j = 0; j < 100; ++j) {
    std::set<Index> rows;
    while (rows.size() < 4) rows.insert(internal::random<Index>(0, 199));
    for (Index i : rows) lhs.insert(i, j) = double(internal::random<int>(-3, 3));
  }
  for (Index j = 0; j < 40; ++j) {
    std::set<Index> mids;
    while (mids.size() < 3) mids.insert(internal::random<Index>(0, 99));
    for (Index k : mids) rhs.insert(k, j) = double(internal::random<int>(1, 3));
  }
  lhs.makeCompressed();
  rhs.makeCompressed();
  SpMat sorted = lhs * rhs;
  for (int pruned = 0; pruned < 2; ++pruned) {
    SpMat unsorted(lhs.rows(), rhs.cols());
    if (pruned)
      internal::conservative_sparse_sparse_product_sorted_impl<SpMat, SpMat, SpMat>(
          lhs, rhs, unsorted, internal::sparse_product_keep_above<double>{0.0}, false);
    else
      internal::conservative_sparse_sparse_product_sorted_impl<SpMat, SpMat, SpMat>(
          lhs, rhs, unsorted, internal::sparse_product_keep_all(), false);
    VERIFY(unsorted.innerIndicesAreSorted() < unsorted.outerSize());
    SpMat expected = pruned ? SpMat(sorted.pruned(0.0)) : sorted;
    VERIFY_IS_EQUAL(unsorted.nonZeros(), expected.nonZeros());
    for (Index j = 0; j < expected.outerSize(); ++j) {
      std::map<Index, double> got, want;
      for (SpMat::InnerIterator it(unsorted, j); it; ++it) got[it.index()] = it.value();
      for (SpMat::InnerIterator it(expected, j); it; ++it) want[it.index()] = it.value();
      VERIFY(got == want);
    }
    SpMatR transposed = unsorted;
    VERIFY_IS_EQUAL(transposed.innerIndicesAreSorted(), transposed.outerSize());
    VERIFY_IS_EQUAL(MatrixXd(transposed), MatrixXd(expected));
  }
}

// A narrow StorageIndex bounds the stored indices, not the dimensions. Each dimension of the product exceeds the range
// of short wherever the storage orders keep it out of the stored indices of the short-indexed matrices: the result, and
// the operands unless OperandIndex is int. The entries at its far end are then at outer positions, which the kernels'
// temporaries in the other storage order store as inner indices.
template <int LOrder, int ROrder, int DstOrder, typename OperandIndex>
void test_sparse_product_narrow_index() {
  using Lhs = SparseMatrix<double, LOrder, OperandIndex>;
  using Rhs = SparseMatrix<double, ROrder, OperandIndex>;
  using DstMatrix = SparseMatrix<double, DstOrder, short>;
  constexpr bool NarrowOperands = sizeof(OperandIndex) <= sizeof(short);
  const Index n = Index(NumTraits<short>::highest()) + 1000;
  const Index rows = (DstOrder == RowMajor && !(NarrowOperands && LOrder == ColMajor)) ? n : 4;
  const Index depth = (NarrowOperands && (LOrder == RowMajor || ROrder == ColMajor)) ? 4 : n;
  const Index cols = (DstOrder == ColMajor && !(NarrowOperands && ROrder == RowMajor)) ? n : 4;
  Lhs lhs(rows, depth);
  Rhs rhs(depth, cols);
  lhs.insert(1, 1) = 2.0;
  lhs.insert(rows - 1, depth - 1) = 3.0;
  rhs.insert(1, 1) = 5.0;
  rhs.insert(1, cols - 1) = 7.0;
  rhs.insert(depth - 1, cols - 1) = 11.0;
  const auto verify = [&](const DstMatrix& res) {
    VERIFY(res.innerIndicesAreSorted());
    VERIFY_IS_EQUAL(res.nonZeros(), 3);
    VERIFY_IS_EQUAL(res.coeff(1, 1), 10.0);
    VERIFY_IS_EQUAL(res.coeff(1, cols - 1), 14.0);
    VERIFY_IS_EQUAL(res.coeff(rows - 1, cols - 1), 33.0);
  };
  for (int compressed = 0; compressed < 2; ++compressed) {
    DstMatrix sparse, pruned(rows, cols);
    sparse = lhs * rhs;
    verify(sparse);
    pruned = (lhs * rhs).pruned();
    verify(pruned);
    MatrixXd dense = lhs * rhs;
    VERIFY_IS_EQUAL(dense(1, 1), 10.0);
    VERIFY_IS_EQUAL(dense(1, cols - 1), 14.0);
    VERIFY_IS_EQUAL(dense(rows - 1, cols - 1), 33.0);
    VERIFY_IS_EQUAL(dense.sum(), 57.0);
    lhs.makeCompressed();
    rhs.makeCompressed();
  }
}

template <typename = void>
void test_sparse_outer_operand_types() {
  SparseVector<noncommutative_scalar::TaggedScalar<0>> column(2);
  column.insert(1) = noncommutative_scalar::TaggedScalar<0>(3);
  Matrix<noncommutative_scalar::TaggedScalar<1>, 1, Dynamic> row(3);
  for (Index i = 0; i < row.size(); ++i) row(i) = noncommutative_scalar::TaggedScalar<1>(int(i + 2));
  using LeftEval = internal::sparse_dense_outer_product_evaluator<decltype(column), decltype(row), false>;
  const LeftEval left(column, row);
  for (Index j = 0; j < row.size(); ++j) {
    typename LeftEval::InnerIterator it(left, j);
    VERIFY(it);
    VERIFY_IS_EQUAL(it.row(), 1);
    VERIFY_IS_EQUAL(it.value().value, 3 * row(j).value);
    ++it;
    VERIFY(!it);
  }

  SparseVector<noncommutative_scalar::TaggedScalar<1>, RowMajor> sparseRow(3);
  sparseRow.insert(2) = noncommutative_scalar::TaggedScalar<1>(5);
  Matrix<noncommutative_scalar::TaggedScalar<0>, Dynamic, 1> denseColumn(2);
  denseColumn(0) = noncommutative_scalar::TaggedScalar<0>(2);
  denseColumn(1) = noncommutative_scalar::TaggedScalar<0>(4);
  using RightEval = internal::sparse_dense_outer_product_evaluator<decltype(denseColumn), decltype(sparseRow), true>;
  const RightEval right(denseColumn, sparseRow);
  for (Index i = 0; i < denseColumn.size(); ++i) {
    typename RightEval::InnerIterator it(right, i);
    VERIFY(it);
    VERIFY_IS_EQUAL(it.col(), 2);
    VERIFY_IS_EQUAL(it.value().value, denseColumn(i).value * 5);
  }
}

template <typename Scalar, int Order>
void test_sparse_dense_outer_product_nesting() {
  using SparseMat = SparseMatrix<Scalar, Order>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVec = Matrix<Scalar, Dynamic, 1>;
  using RowDenseVec = Matrix<Scalar, 1, Dynamic>;
  const Index rows = internal::random<Index>(2, 12), cols = internal::random<Index>(2, 12);
  const Index r = internal::random<Index>(0, rows - 1), c = internal::random<Index>(0, cols - 1);
  DenseMat refS = DenseMat::Zero(rows, cols);
  SparseMat s(rows, cols);
  initSparse<Scalar>(0.5, refS, s);
  const DenseVec v = DenseVec::Random(rows);
  const RowDenseVec w = RowDenseVec::Random(cols);
  const SparseVector<Scalar> sparseCol = s.col(c);
  const SparseVector<Scalar, RowMajor> sparseRow = s.row(r);

  // dense column * sparse row
  check_nested_lazy_sparse_product(v * s.row(r), DenseMat(v * refS.row(r)));
  check_nested_lazy_sparse_product(v * s.middleRows(r, 1), DenseMat(v * refS.row(r)));
  check_nested_lazy_sparse_product(v * sparseRow, DenseMat(v * refS.row(r)));
  check_nested_lazy_sparse_product(v * s.col(c).transpose(), DenseMat(v * refS.col(c).transpose()));
  check_nested_lazy_sparse_product(v * sparseCol.adjoint(), DenseMat(v * refS.col(c).adjoint()));
  check_nested_lazy_sparse_product((v + v) * (s.row(r) + sparseRow), DenseMat((v + v) * (refS.row(r) + refS.row(r))));
  // sparse column * dense row
  check_nested_lazy_sparse_product(s.col(c) * w, DenseMat(refS.col(c) * w));
  check_nested_lazy_sparse_product(s.middleCols(c, 1) * w, DenseMat(refS.col(c) * w));
  check_nested_lazy_sparse_product(sparseCol * w, DenseMat(refS.col(c) * w));
  check_nested_lazy_sparse_product(s.row(r).transpose() * w, DenseMat(refS.row(r).transpose() * w));
  check_nested_lazy_sparse_product(sparseRow.adjoint() * w, DenseMat(refS.row(r).adjoint() * w));
  check_nested_lazy_sparse_product((s.col(c) + sparseCol) * (w + w), DenseMat((refS.col(c) + refS.col(c)) * (w + w)));
}

// An outer product has size1 * size2 entries; the product with a dense operand takes its threaded path (OpenMP) above
// 20000 of them, and has to estimate the count from the evaluator.
template <typename Scalar, int Order>
void test_sparse_dense_outer_product_estimate() {
  using SparseMat = SparseMatrix<Scalar, Order>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVec = Matrix<Scalar, Dynamic, 1>;
  using RowDenseVec = Matrix<Scalar, 1, Dynamic>;
  const Index n = 160;
  DenseMat refS = DenseMat::Zero(n, n);
  SparseMat s(n, n);
  initSparse<Scalar>(0.99, refS, s);
  const DenseVec v = DenseVec::Random(n);
  const RowDenseVec w = RowDenseVec::Random(n);
  const DenseMat x = DenseMat::Random(n, 2);
  const DenseMat refRow = v * refS.row(3), refCol = refS.col(3) * w;
  DenseMat res;
  VERIFY_IS_APPROX(res = (v * s.row(3)) * x, refRow * x);
  VERIFY_IS_APPROX(res = (v * s.row(3)) * x.col(0), refRow * x.col(0));
  VERIFY_IS_APPROX(res = (s.col(3) * w) * x, refCol * x);
  VERIFY_IS_APPROX(res = (s.col(3) * w) * x.col(0), refCol * x.col(0));
  const SparseMatrix<Scalar, RowMajor> rowS = s;
  VERIFY_IS_APPROX(res = (v * s.row(3) + rowS) * x, (refRow + refS) * x);

  // The evaluator of a sparse view of a dense vector need not have an estimate: every coefficient counts as an entry.
  const auto viewRow = v * w.sparseView();
  const auto viewCol = v.sparseView() * w;
  VERIFY_IS_EQUAL(internal::evaluator<std::decay_t<decltype(viewRow)>>(viewRow).nonZerosEstimate(), n * n);
  VERIFY_IS_EQUAL(internal::evaluator<std::decay_t<decltype(viewCol)>>(viewCol).nonZerosEstimate(), n * n);
  const DenseMat refOuter = v * w;
  VERIFY_IS_APPROX(res = viewRow * x, refOuter * x);
  VERIFY_IS_APPROX(res = viewRow * x.col(0), refOuter * x.col(0));
  VERIFY_IS_APPROX(res = viewCol * x, refOuter * x);
  VERIFY_IS_APPROX(res = viewCol * x.col(0), refOuter * x.col(0));
}

// The estimate of an outer product is the product of the entry counts of its factors, which need not fit Index. It
// saturates at the largest Index. The dense factor is a constant expression, which allocates nothing.
template <typename = void>
void test_sparse_dense_outer_product_estimate_saturates() {
  const Index huge = NumTraits<Index>::highest() / 2 + 1;
  SparseVector<double> sparseCol(3);
  SparseVector<double, RowMajor> sparseRow(3);
  for (Index i = 0; i < 3; ++i) sparseCol.insert(i) = sparseRow.insert(i) = 1.0;
  const auto rowOuter = VectorXd::Ones(huge) * sparseRow;
  const auto colOuter = sparseCol * RowVectorXd::Ones(huge);
  VERIFY_IS_EQUAL(internal::evaluator<std::decay_t<decltype(rowOuter)>>(rowOuter).nonZerosEstimate(),
                  NumTraits<Index>::highest());
  VERIFY_IS_EQUAL(internal::evaluator<std::decay_t<decltype(colOuter)>>(colOuter).nonZerosEstimate(),
                  NumTraits<Index>::highest());
  const auto small = VectorXd::Ones(4) * sparseRow;
  VERIFY_IS_EQUAL(internal::evaluator<std::decay_t<decltype(small)>>(small).nonZerosEstimate(), 12);
}

template <typename = void>
void test_sparse_outer_quaternion_order() {
  using Scalar = noncommutative_scalar::Quaternion;
  const Scalar i(0, 1, 0, 0), j(0, 0, 1, 0), k(0, 0, 0, 1);
  Matrix<Scalar, 1, 1> dense;
  SparseVector<Scalar, RowMajor> row(1);
  row.insert(0) = j;
  dense(0) = i;
  using Outer = internal::sparse_dense_outer_product_evaluator<decltype(dense), decltype(row), true>;
  const Outer outer(dense, row);
  VERIFY(typename Outer::InnerIterator(outer, 0).value() == k);
}

template <int Order>
void test_dense_sparse_quaternion_order() {
  using Scalar = noncommutative_scalar::Quaternion;
  const Scalar i(0, 1, 0, 0), j(0, 0, 1, 0);
  Matrix<Scalar, Dynamic, Dynamic, Order> dense = Matrix<Scalar, Dynamic, Dynamic, Order>::Constant(3, 3, i);
  Matrix<Scalar, 1, Dynamic> row = Matrix<Scalar, 1, Dynamic>::Constant(3, i);
  SparseMatrix<Scalar, Order> sparse(3, 3);
  sparse.reserve(VectorXi::Constant(sparse.outerSize(), 3));
  sparse.insert(0, 0) = j;
  sparse.insert(1, 2) = j;
  for (int compressed = 0; compressed < 2; ++compressed) {
    const Matrix<Scalar, Dynamic, Dynamic> product = dense * sparse;
    Matrix<Scalar, Dynamic, Dynamic> scaled = Matrix<Scalar, Dynamic, Dynamic>::Zero(3, 3);
    scaled.noalias() += j * (dense * sparse);
    Matrix<Scalar, Dynamic, Dynamic> sparseLeft = Matrix<Scalar, Dynamic, Dynamic>::Zero(3, 3);
    sparseLeft.noalias() += i * (sparse * dense);
    const Matrix<Scalar, 1, Dynamic> rowSparse = row * sparse;
    const SparseMatrix<Scalar, Order> cwise = dense.cwiseProduct(sparse);
    for (Index col = 0; col < sparse.cols(); ++col) {
      Scalar expectedRow;
      for (Index k = 0; k < row.size(); ++k) expectedRow += row(k) * sparse.coeff(k, col);
      VERIFY(rowSparse(col) == expectedRow);
      for (Index r = 0; r < dense.rows(); ++r) {
        Scalar expected;
        for (Index k = 0; k < dense.cols(); ++k) expected += dense(r, k) * sparse.coeff(k, col);
        VERIFY(product(r, col) == expected);
        VERIFY(scaled(r, col) == j * expected);
        Scalar expectedLeft;
        for (Index k = 0; k < dense.rows(); ++k) expectedLeft += sparse.coeff(r, k) * dense(k, col);
        VERIFY(sparseLeft(r, col) == i * expectedLeft);
        VERIFY(cwise.coeff(r, col) == dense(r, col) * sparse.coeff(r, col));
      }
    }
    sparse.makeCompressed();
  }
}

// Constructing an Array passes it to the dense * sparse kernel, which must not add a Matrix expression to it (#3227).
template <int Order>
void test_dense_sparse_array_destination() {
  const Index n = 6;
  const MatrixXd dense = MatrixXd::Random(n, n);
  const SparseMatrix<double, Order> sparse = MatrixXd::Random(n, n).sparseView(0.5, 1);
  const MatrixXd sparseDense(sparse);
  const ArrayXXd product = dense * sparse;
  VERIFY_IS_APPROX(product.matrix(), dense * sparseDense);
  // An expression without compressed storage takes the iterator kernel.
  const ArrayXXd absProduct = dense * sparse.cwiseAbs();
  VERIFY_IS_APPROX(absProduct.matrix(), dense * sparseDense.cwiseAbs());
  const ArrayXXd sparseFirst = sparse * dense;
  VERIFY_IS_APPROX(sparseFirst.matrix(), sparseDense * dense);
}

template <typename = void>
void test_sparse_vector_dense_product() {
  SparseVector<double> sv(3);
  sv.insert(0) = 1.0;
  sv.insert(2) = 2.0;

  MatrixXd dm = MatrixXd::Random(3, 2);
  MatrixXd res = sv.transpose() * dm;
  MatrixXd ref = MatrixXd(sv).transpose() * dm;
  VERIFY_IS_APPROX(res, ref);
}

// The inner iterator of a triangular view yields the entries of the view once and is inert after its end, also for the
// unit diagonal that the view adds. The dense-times-sparse kernels increment an iterator past its end.
template <int Order, int Mode>
void check_sparse_triangular_view_products(Index n) {
  using SM = SparseMatrix<double, Order>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  using View = TriangularView<const SM, Mode>;
  DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), 0.0);
  SM A = D.sparseView();
  A.makeCompressed();
  const DenseMat T = D.template triangularView<Mode>();
  const DenseMat v = DenseMat::Random(n, 1), B = DenseMat::Random(n, 3), rv = DenseMat::Random(1, n),
                 C = DenseMat::Random(3, n);

  // Direct iteration, with two increments past the end.
  const View view = A.template triangularView<Mode>();
  internal::evaluator<View> eval(view);
  DenseMat fromIterators = DenseMat::Zero(n, n);
  for (Index k = 0; k < A.outerSize(); ++k) {
    Index count = 0;
    typename internal::evaluator<View>::InnerIterator it(eval, k);
    for (; it && count <= n; ++it, ++count) fromIterators(it.row(), it.col()) += it.value();
    VERIFY(count <= n);
    VERIFY(!it);
    ++it;
    VERIFY(!it);
    ++it;
    VERIFY(!it);
  }
  VERIFY_IS_APPROX(fromIterators, T);

  VERIFY_IS_APPROX(DenseMat(view * v), DenseMat(T * v));
  VERIFY_IS_APPROX(DenseMat(view * B), DenseMat(T * B));
  VERIFY_IS_APPROX(DenseMat(rv * view), DenseMat(rv * T));
  VERIFY_IS_APPROX(DenseMat(C * view), DenseMat(C * T));
  VERIFY_IS_APPROX(DenseMat(v.transpose() * view), DenseMat(v.transpose() * T));

  // The view of a transposed matrix.
  const DenseMat Tt = D.transpose().template triangularView<Mode>();
  VERIFY_IS_APPROX(DenseMat(A.transpose().template triangularView<Mode>() * v), DenseMat(Tt * v));
  VERIFY_IS_APPROX(DenseMat(A.transpose().template triangularView<Mode>() * B), DenseMat(Tt * B));
  VERIFY_IS_APPROX(DenseMat(rv * A.transpose().template triangularView<Mode>()), DenseMat(rv * Tt));
  VERIFY_IS_APPROX(DenseMat(C * A.transpose().template triangularView<Mode>()), DenseMat(C * Tt));
}

template <int Order>
void check_sparse_triangular_view_products_all_modes() {
  for (Index n : {1, 2, 5}) {
    check_sparse_triangular_view_products<Order, Lower>(n);
    check_sparse_triangular_view_products<Order, Upper>(n);
    check_sparse_triangular_view_products<Order, UnitLower>(n);
    check_sparse_triangular_view_products<Order, UnitUpper>(n);
    check_sparse_triangular_view_products<Order, StrictlyLower>(n);
    check_sparse_triangular_view_products<Order, StrictlyUpper>(n);
  }
}

// The scratch buffer of the multithreaded sparse * dense product is aligned to alignof of an over-aligned scalar,
// beyond Eigen's configured alignment, in every language mode.
struct alignas(128) OverAlignedScalar {
  double v;
};

template <typename = void>
void test_sparse_scratch_allocator_alignment() {
  using Alloc = internal::sparse_scratch_allocator<OverAlignedScalar>;
  for (int i = 0; i < 50; ++i) {
    // Small allocations in between move the heap's position, so that an under-aligning allocator is caught.
    std::unique_ptr<char[]> filler(new char[24 + i]);
    std::vector<OverAlignedScalar, Alloc> buf;
    buf.assign(1 + i % 7, OverAlignedScalar());
    VERIFY_IS_EQUAL(reinterpret_cast<std::uintptr_t>(buf.data()) % alignof(OverAlignedScalar), std::uintptr_t(0));
    buf.resize(512);
    VERIFY_IS_EQUAL(reinterpret_cast<std::uintptr_t>(buf.data()) % alignof(OverAlignedScalar), std::uintptr_t(0));
  }
}

struct counting_identity_op {
  double operator()(double x) const {
    ++calls;
    return x;
  }
  static Index calls;
};
Index counting_identity_op::calls = 0;

// A product nested in the diagonal operand is evaluated once, and not once for every entry of the selfadjoint view.
template <int Order>
void test_selfadjoint_diagonal_product_evaluates_diagonal_once() {
  const Index n = 20;
  MatrixXd refLo(n, n);
  SparseMatrix<double, Order> mLo(n, n), mUp, res;
  initSparse(0.2, refLo, mLo, MakeLowerTriangular | ForceNonZeroDiag);
  mUp = mLo.transpose();
  const MatrixXd refS = refLo.selfadjointView<Lower>();
  const VectorXd v = VectorXd::Random(n);
  const MatrixXd refD = (refLo * v).asDiagonal();
  const auto absProduct = (mLo * v.unaryExpr(counting_identity_op())).cwiseAbs().asDiagonal();
  // As the whole diagonal, the product also failed the assertion of ProductImpl::coeff().
  const auto product = (mLo * v.unaryExpr(counting_identity_op())).asDiagonal();

  counting_identity_op::calls = 0;
  res = absProduct * mLo.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(counting_identity_op::calls, n);
  VERIFY_IS_APPROX(MatrixXd(res), refD.cwiseAbs() * refS);

  counting_identity_op::calls = 0;
  res = mUp.template selfadjointView<Upper>() * absProduct;
  VERIFY_IS_EQUAL(counting_identity_op::calls, n);
  VERIFY_IS_APPROX(MatrixXd(res), refS * refD.cwiseAbs());

  counting_identity_op::calls = 0;
  res = product * mUp.template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(counting_identity_op::calls, n);
  VERIFY_IS_APPROX(MatrixXd(res), refD * refS);

  counting_identity_op::calls = 0;
  res = mLo.template selfadjointView<Lower>() * product;
  VERIFY_IS_EQUAL(counting_identity_op::calls, n);
  VERIFY_IS_APPROX(MatrixXd(res), refS * refD);
}

// A product nests a sparse selfadjointView by value: the view is a temporary that is destroyed before a range-for
// iterates over the product, and before a product returned from a function is evaluated.
template <int Order>
void test_selfadjoint_view_product_nesting() {
  using SparseMatrixType = SparseMatrix<double, Order>;
  using ViewType = SparseSelfAdjointView<const SparseMatrixType, Lower>;
  STATIC_CHECK((!std::is_reference<typename Product<ViewType, VectorXd>::LhsNested>::value));
  STATIC_CHECK((!std::is_reference<typename Product<RowVectorXd, ViewType>::RhsNested>::value));
  STATIC_CHECK((!std::is_reference<typename Product<ViewType, SparseMatrixType>::LhsNested>::value));
  STATIC_CHECK((!std::is_reference<typename Product<SparseMatrixType, ViewType>::RhsNested>::value));

  const Index n = 7;
  MatrixXd refLo(n, n);
  SparseMatrixType mLo(n, n);
  initSparse<double>(0.5, refLo, mLo, MakeLowerTriangular);
  const MatrixXd refS = refLo.selfadjointView<Lower>();
  const VectorXd v = VectorXd::Random(n);
  const VectorXd expected = refS * v;

  VectorXd res(n);
  Index k = 0;
  for (double x : mLo.template selfadjointView<Lower>() * v) res(k++) = x;
  VERIFY_IS_EQUAL(k, n);
  VERIFY_IS_APPROX(res, expected);

  k = 0;
  for (double x : v.transpose() * mLo.template selfadjointView<Lower>()) res(k++) = x;
  VERIFY_IS_EQUAL(k, n);
  VERIFY_IS_APPROX(res, expected);

  auto timesDense = [&mLo](const VectorXd& rhs) { return mLo.template selfadjointView<Lower>() * rhs; };
  res = timesDense(v);
  VERIFY_IS_APPROX(res, expected);

  auto timesSparse = [&mLo](const SparseMatrixType& rhs) { return mLo.template selfadjointView<Lower>() * rhs; };
  const SparseMatrixType sparseRes = timesSparse(mLo);
  VERIFY_IS_APPROX(sparseRes.toDense(), refS * refLo);
}

#ifdef EIGEN_EXCEPTIONS
// Applies a compound assignment of a product to a Dst that holds entries at (0, 0) and (10, 1). With throws, it must
// throw std::bad_alloc and leave dst as it was; otherwise dst must change by the dense term.
template <typename Dst, typename Apply>
void verify_sparse_compound_assignment(bool throws, const MatrixXd& term, Apply apply) {
  Dst dst(term.rows(), term.cols());
  dst.insert(0, 0) = -1.0;
  dst.insert(10, 1) = 7.0;
  dst.makeCompressed();
  const MatrixXd start(dst);
  VERIFY_IS_EQUAL(throws_bad_alloc([&] { apply(dst); }), throws);
  if (throws) {
    VERIFY_IS_EQUAL(dst.nonZeros(), 2);
    VERIFY_IS_EQUAL(MatrixXd(dst), start);
  } else {
    VERIFY_IS_EQUAL(MatrixXd(dst), MatrixXd(start + term));
  }
}
#endif

// A product into signed char indices with 300 rows. An entry in row 200 is an inner index of a column-major result,
// which throws std::bad_alloc, plain or pruned, and leaves the destination as it was; an outer index of a row-major
// one. An lhs entry in row 200 that no term reads is never stored. The same holds where the destination is the addend
// of the product: +=, -=, with a scalar factor, and pruned.
template <int LhsOrder, int RhsOrder, int ResOrder>
void sparse_product_narrow_result() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseMatrix<double, ResOrder, signed char>;
  SparseMatrix<double, LhsOrder, int> a(300, 4);
  SparseMatrix<double, RhsOrder, int> b(4, 3);
  a.insert(10, 2) = 1.0;
  a.insert(200, 3) = 5.0;
  b.insert(1, 0) = 3.0;
  b.insert(2, 1) = 1.0;
  a.makeCompressed();
  b.makeCompressed();
  verify_sparse_assignment<Narrow>(false, a * b, MatrixXd(a) * MatrixXd(b));
  verify_sparse_assignment<Narrow>(false, (a * b).pruned(), MatrixXd(a) * MatrixXd(b));
  // Every value is a small integer, so the sums below are exact.
  for (int stored = 0; stored < 2; ++stored) {
    if (stored) a.coeffRef(200, 1) = 2.0;
    const bool throws = stored && ResOrder == ColMajor;
    const MatrixXd product = MatrixXd(a) * MatrixXd(b);
    verify_sparse_compound_assignment<Narrow>(throws, product, [&](Narrow& c) { c += a * b; });
    verify_sparse_compound_assignment<Narrow>(throws, -product, [&](Narrow& c) { c -= a * b; });
    verify_sparse_compound_assignment<Narrow>(throws, 2.0 * product, [&](Narrow& c) { c += 2.0 * (a * b); });
    verify_sparse_compound_assignment<Narrow>(throws, -2.0 * product, [&](Narrow& c) { c -= (a * b) * 2.0; });
    verify_sparse_compound_assignment<Narrow>(throws, product, [&](Narrow& c) { c += (a * b).pruned(); });
    verify_sparse_compound_assignment<Narrow>(throws, -product, [&](Narrow& c) { c -= (a * b).pruned(); });
  }
  verify_sparse_assignment<Narrow>(ResOrder == ColMajor, a * b, MatrixXd(a) * MatrixXd(b));
  verify_sparse_assignment<Narrow>(ResOrder == ColMajor, (a * b).pruned(), MatrixXd(a) * MatrixXd(b));
#endif
}

// Products large enough that the kernel takes each of its ways of building a vector. Long vectors whose indices
// rarely repeat go through a direct table if they are dense in their range, and are otherwise appended to buckets.
// A bucket is sorted by insertion; one that a cluster overfills goes through a direct table or is split again. The
// other vectors are marked and then sorted: already in order, by insertion, through a direct table, or in buckets.
// The reference sums the same products through setFromTriplets. The entries are signed, so some sums cancel, and
// the pruned product must drop exactly those at or below its tolerance on each of the paths.
template <int LhsOrder, int RhsOrder, int ResOrder>
void sparse_product_large() {
  using Triplets = std::vector<Triplet<double, Index>>;
  enum Pattern { Scattered, Run, Window, Pooled };
  // perColumn entries per column: at random rows, in one contiguous run from a random row, at random rows among the
  // 3000 that follow a random row, or 100 of the 300 scattered rows of one of three pools, so that columns of a pool
  // share most of their rows.
  auto random_matrix = [](Index rows, Index cols, Index perColumn, Pattern pattern) {
    Triplets triplets;
    for (Index j = 0; j < cols; ++j) {
      Index first = internal::random<Index>(0, rows - 1);
      for (Index k = 0; k < perColumn; ++k) {
        Index i = internal::random<Index>(0, rows - 1);
        if (pattern == Run) i = (first + k) % rows;
        if (pattern == Window) i = (first + internal::random<Index>(0, 2999)) % rows;
        if (pattern == Pooled) i = ((j % 3) * 7919 + ((j * 37 + k * 3) % 300) * 127) % rows;
        Index v = (i + 3 * j + k) % 7 - 3;
        triplets.emplace_back(i, j, double(v == 0 ? 4 : v));
      }
    }
    SparseMatrix<double> m(rows, cols);
    m.setFromTriplets(triplets.begin(), triplets.end());
    return m;
  };
  struct Shape {
    Index rows, mid, cols, lhsPerColumn, rhsPerColumn;
    Pattern pattern;
  };
  const Shape shapes[] = {
      {3000, 3000, 300, 40, 40, Scattered},  // about 1200 distinct indices of 1600 products on 3000 rows: direct
      {60000, 200, 200, 300, 3, Scattered},  // 900 products on 60000 rows: appended, buckets sorted by insertion
      {200000, 300, 200, 100, 4, Run},       // four runs of 100: appended, each cluster through a direct table
      {400000, 300, 200, 60, 4, Window},     // four windows of 60: appended, each cluster split again
      {400, 400, 200, 60, 60, Scattered},    // 3600 products on 400 rows: marked, then direct as dense in its range
      {40000, 300, 200, 100, 30, Pooled},    // 3000 products on 900 scattered rows: marked, sorted in buckets
      {5000, 500, 500, 20, 3, Run},          // three runs of 20: marked, then in order or sorted by insertion
      {5000, 500, 500, 20, 2, Run},          // two runs of 20: merged
      {60000, 200, 200, 300, 2, Scattered},  // two scattered vectors of 300: merged
      {20000, 300, 100, 40, 1, Run},         // one run of 40: copied; few rhs entries
  };
  Index inPlaceShapes = 0;
  for (const Shape& shape : shapes) {
    SparseMatrix<double> a = random_matrix(shape.rows, shape.mid, shape.lhsPerColumn, shape.pattern);
    SparseMatrix<double> b = random_matrix(shape.mid, shape.cols, shape.rhsPerColumn, Scattered);
    Triplets triplets;
    for (Index j = 0; j < b.outerSize(); ++j)
      for (SparseMatrix<double>::InnerIterator bIt(b, j); bIt; ++bIt)
        for (SparseMatrix<double>::InnerIterator aIt(a, bIt.index()); aIt; ++aIt)
          triplets.emplace_back(aIt.index(), j, aIt.value() * bIt.value());
    SparseMatrix<double, ResOrder> ref(shape.rows, shape.cols);
    ref.setFromTriplets(triplets.begin(), triplets.end());

    SparseMatrix<double, LhsOrder> lhs = std::move(a);
    SparseMatrix<double, RhsOrder> rhs = std::move(b);
    SparseMatrix<double, ResOrder> res = lhs * rhs;
    VERIFY(res.isCompressed());
    VERIFY_IS_EQUAL(res.innerIndicesAreSorted(), res.outerSize());
    VERIFY_IS_EQUAL(res.nonZeros(), ref.nonZeros());
    // integer-valued entries: the sums are exact in any order
    VERIFY_IS_EQUAL((res - ref).norm(), 0.0);

    // The pruned product drops the sums v with |v| <= tolerance: exact zeros, then also 1 and 2.
    for (double tolerance : {0.0, 2.5}) {
      SparseMatrix<double, ResOrder> prunedRef = ref;
      prunedRef.prune([tolerance](Index, Index, double v) { return numext::abs(v) > tolerance; });
      SparseMatrix<double, ResOrder> pruned = (lhs * rhs).pruned(1.0, tolerance);
      VERIFY(pruned.isCompressed());
      VERIFY_IS_EQUAL(pruned.innerIndicesAreSorted(), pruned.outerSize());
      VERIFY_IS_EQUAL(pruned.nonZeros(), prunedRef.nonZeros());
      VERIFY_IS_EQUAL((pruned - prunedRef).norm(), 0.0);
      if (tolerance > 0.0) VERIFY(pruned.nonZeros() < res.nonZeros());
    }

    // dst ?= lhs * rhs sums each vector of dst after the products, on each of the paths. The pattern is the union of
    // the two, with the cancelled sums kept.
    SparseMatrix<double, ResOrder> addend = random_matrix(shape.rows, shape.cols, 3, Scattered);
    SparseMatrix<double, ResOrder> sum = addend;
    auto check = [&sum](const SparseMatrix<double, ResOrder>& expected) {
      VERIFY(sum.isCompressed());
      VERIFY_IS_EQUAL(sum.innerIndicesAreSorted(), sum.outerSize());
      VERIFY_IS_EQUAL(sum.nonZeros(), expected.nonZeros());
      VERIFY_IS_EQUAL((sum - expected).norm(), 0.0);
    };
    sum += lhs * rhs;
    check(SparseMatrix<double, ResOrder>(addend + ref));
    // sum now holds the pattern of the product, so the rest add in place if sum has at least as many entries as its
    // inner size, to the same sums as out of place.
    const double* values = sum.valuePtr();
    bool inPlace = sum.nonZeros() >= sum.innerSize();
    inPlaceShapes += inPlace;
    sum -= 2.0 * (lhs * rhs);
    check(SparseMatrix<double, ResOrder>(addend - ref));
    sum += (lhs * rhs) * 2.0;
    check(SparseMatrix<double, ResOrder>(addend + ref));
    sum -= lhs * rhs;
    check(SparseMatrix<double, ResOrder>(addend + 0.0 * ref));
    VERIFY(!inPlace || sum.valuePtr() == values);

    // dst ?= (lhs * rhs).pruned() prunes the product, not the sum: every entry of dst stays.
    for (double tolerance : {0.0, 2.5}) {
      SparseMatrix<double, ResOrder> prunedRef = ref;
      prunedRef.prune([tolerance](Index, Index, double v) { return numext::abs(v) > tolerance; });
      sum = addend;
      sum += (lhs * rhs).pruned(1.0, tolerance);
      check(SparseMatrix<double, ResOrder>(addend + prunedRef));
      sum = addend;
      sum -= (lhs * rhs).pruned(1.0, tolerance);
      check(SparseMatrix<double, ResOrder>(addend - prunedRef));
    }
  }
  VERIFY(inPlaceShapes > 0);
}

// Long inner vectors of the sorted product, for a scalar type, an index type and each storage order of the operands
// and of the result: these take the bucket paths, which the small products above do not reach. The scalars are
// integer-valued, so every sum is exact and the result is compared with == against products summed in a map.
//
// x has long inner vectors with a dense run, scattered indices, and indices at geometrically growing gaps, which
// are clusters within clusters and split more than once. The vectors of y choose one vector of x, or three with the
// same indices; a vector with three products per index makes the next one marked. For a row-major result the
// product is y^T x^T, so that the long vectors are the rows of the right operand. With unsortedOperands, the inner
// vectors of both operands are stored in reverse order.
template <typename Scalar>
Scalar sparse_product_test_value(Index v, Scalar*) {
  return Scalar(double(v));
}
template <typename Real>
std::complex<Real> sparse_product_test_value(Index v, std::complex<Real>*) {
  return std::complex<Real>(Real(v), Real(v % 3 - 1));
}
inline noncommutative_scalar::Quaternion sparse_product_test_value(Index v, noncommutative_scalar::Quaternion*) {
  return noncommutative_scalar::Quaternion(double(v), double(v % 3 - 1), double(v % 2), double(v % 5 - 2));
}

// Custom scalars, in both storage orders of dst, which add through the kernel as one more term and subtract and scale
// by merging dst with the finished product: AnnoyingScalar, and Quaternion, whose product does not commute.
template <typename Scalar, int DstOrder>
void test_sparse_product_add_assign_custom_scalar() {
  using SpMat = SparseMatrix<Scalar>;
  using Dst = SparseMatrix<Scalar, DstOrder>;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  SpMat a(3, 3), b(3, 3);
  Dst c(3, 3);
  for (Index k = 0; k < 3; ++k) {
    a.insert(k, k) = sparse_product_test_value(k + 1, static_cast<Scalar*>(nullptr));
    a.insert((k + 1) % 3, k) = sparse_product_test_value(k + 4, static_cast<Scalar*>(nullptr));
    b.insert(k, (k + 2) % 3) = sparse_product_test_value(k + 2, static_cast<Scalar*>(nullptr));
    c.insert((k + 2) % 3, k) = sparse_product_test_value(k + 3, static_cast<Scalar*>(nullptr));
  }
  Scalar alpha = sparse_product_test_value(2, static_cast<Scalar*>(nullptr));
  Dense ad = a.toDense(), bd = b.toDense(), cd = c.toDense();
  Index mismatches = 0;
  auto check = [&mismatches](const Dst& result, const Dense& expected) {
    for (Index j = 0; j < 3; ++j)
      for (Index i = 0; i < 3; ++i) mismatches += !(result.coeff(i, j) == expected(i, j));
  };
  Dst sum = c;
  sum += a * b;
  check(sum, cd + ad * bd);
  sum = c;
  sum -= a * b;
  check(sum, cd - ad * bd);
  sum = c;
  sum += alpha * (a * b);
  check(sum, cd + alpha * (ad * bd));
  sum = c;
  sum -= (a * b) * alpha;
  check(sum, cd - (ad * bd) * alpha);
  // A compressed dst that holds the pattern of the product takes it in place, through the flags that mark the entries
  // a term reached, since the scalar's zero need not be an identity of its sum.
  Dst held = c;
  held += a * b;
  held.makeCompressed();
  Dense heldd = held.toDense();
  const Scalar* heldValues = held.valuePtr();
  held += a * b;
  VERIFY(held.valuePtr() == heldValues);
  check(held, heldd + ad * bd);
  held -= (a * b) * alpha;
  VERIFY(held.valuePtr() == heldValues);
  check(held, heldd + ad * bd - (ad * bd) * alpha);
  VERIFY_IS_EQUAL(mismatches, Index(0));
}

// A scalar whose sum does not commute: a + b = 100 a + b. dst += lhs * rhs must sum c + p, as dst + product does, and
// not p + c, also for a custom type that declares IsComplex, for which functor_is_commutative holds.
template <int IsComplex_>
struct ordered_sum_scalar {
  long v;
  ordered_sum_scalar(long x = 0) : v(x) {}
  ordered_sum_scalar<IsComplex_> operator+(const ordered_sum_scalar<IsComplex_>& b) const {
    return ordered_sum_scalar<IsComplex_>(100 * v + b.v);
  }
  ordered_sum_scalar<IsComplex_>& operator+=(const ordered_sum_scalar<IsComplex_>& b) { return *this = *this + b; }
  ordered_sum_scalar<IsComplex_> operator-(const ordered_sum_scalar<IsComplex_>& b) const {
    return ordered_sum_scalar<IsComplex_>(100 * v - b.v);
  }
  ordered_sum_scalar<IsComplex_>& operator-=(const ordered_sum_scalar<IsComplex_>& b) { return *this = *this - b; }
  ordered_sum_scalar<IsComplex_> operator-() const { return ordered_sum_scalar<IsComplex_>(-v); }
  ordered_sum_scalar<IsComplex_> operator*(const ordered_sum_scalar<IsComplex_>& b) const {
    return ordered_sum_scalar<IsComplex_>(v * b.v);
  }
  bool operator==(const ordered_sum_scalar<IsComplex_>& b) const { return v == b.v; }
  bool operator!=(const ordered_sum_scalar<IsComplex_>& b) const { return v != b.v; }
};

namespace Eigen {
template <int IsComplex_>
struct NumTraits<ordered_sum_scalar<IsComplex_>> : GenericNumTraits<ordered_sum_scalar<IsComplex_>> {
  using Real = ordered_sum_scalar<0>;
  using NonInteger = ordered_sum_scalar<IsComplex_>;
  using Nested = NonInteger;
  using Literal = NonInteger;
  static constexpr int IsComplex = IsComplex_;
  static constexpr int IsInteger = 0;
  static constexpr int IsSigned = 1;
  static constexpr int RequireInitialization = 1;
  static constexpr int ReadCost = 1;
  static constexpr int AddCost = 1;
  static constexpr int MulCost = 1;
};
}  // namespace Eigen

// dst += lhs * rhs and dst -= lhs * rhs give dst + product and dst - product entry by entry, for entries of dst
// alone, of the product alone, and of both, out of place and in place.
template <int IsComplex, int DstOrder>
void test_sparse_product_add_assign_sum_order() {
  using Scalar = ordered_sum_scalar<IsComplex>;
  using SpMat = SparseMatrix<Scalar>;
  using Dst = SparseMatrix<Scalar, DstOrder>;
  SpMat a(2, 2), b(2, 2);
  a.insert(0, 0) = Scalar(2);
  a.insert(1, 0) = Scalar(5);
  b.insert(0, 0) = Scalar(3);
  // The product has entries (0, 0) and (1, 0); c has (0, 0) and (1, 1), and then also (1, 0).
  Dst c(2, 2);
  c.insert(0, 0) = Scalar(4);
  c.insert(1, 1) = Scalar(7);
  Index mismatches = 0;
  auto check = [&mismatches](const Dst& result, const Dst& expected) {
    for (Index j = 0; j < 2; ++j)
      for (Index i = 0; i < 2; ++i) mismatches += !(result.coeff(i, j) == expected.coeff(i, j));
  };
  for (bool holdsProduct : {false, true}) {
    if (holdsProduct) c.insert(1, 0) = Scalar(6);
    c.makeCompressed();
    Dst product(a * b);
    Dst sum = c;
    const Scalar* values = sum.valuePtr();
    sum += a * b;
    check(sum, Dst(c + product));
    if (holdsProduct) VERIFY(sum.valuePtr() == values);
    sum = c;
    sum -= a * b;
    check(sum, Dst(c - product));
  }
  VERIFY_IS_EQUAL(mismatches, Index(0));
  // 4 + 2 * 3 = 406, where the product summed first gives 604.
  Dst one(1, 1);
  SpMat x(1, 1), y(1, 1);
  one.insert(0, 0) = Scalar(4);
  x.insert(0, 0) = Scalar(2);
  y.insert(0, 0) = Scalar(3);
  one.makeCompressed();
  one += x * y;
  VERIFY_IS_EQUAL(one.coeff(0, 0).v, 406L);
}

template <typename Scalar, typename StorageIndex, int LhsOrder, int RhsOrder, int ResOrder>
void sparse_product_long_vectors(bool unsortedOperands) {
  using Entry = std::pair<Index, Index>;
  using Entries = std::map<Entry, Scalar>;
  const Index inner =
      NumTraits<StorageIndex>::highest() < 2000000 ? Index(NumTraits<StorageIndex>::highest()) : 2000000;
  const Index mid = 4, outer = 4;

  std::vector<Index> indices;
  for (Index k = 0; k < 30; ++k) indices.push_back(inner / 3 + k);
  for (Index k = 0; k < 60; ++k) indices.push_back((inner / 61) * k + 7);
  double gap = 1.0;
  for (Index k = 0; Index(gap) + k < inner / 4; ++k, gap *= 1.25) indices.push_back(inner / 2 + Index(gap) + k);
  std::sort(indices.begin(), indices.end());
  indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
  VERIFY(Index(indices.size()) > 64);

  // x(i, k) for i in indices; y(k, j): vectors 0 and 3 take x(:, 3), vectors 1 and 2 take x(:, 0..2).
  Entries x, y;
  for (Index k = 0; k < mid; ++k)
    for (Index q = 0; q < Index(indices.size()); ++q)
      x[Entry(indices[q], k)] = sparse_product_test_value(1 + (q + 2 * k) % 5, static_cast<Scalar*>(nullptr));
  y[Entry(3, 0)] = sparse_product_test_value(2, static_cast<Scalar*>(nullptr));
  y[Entry(3, 3)] = sparse_product_test_value(3, static_cast<Scalar*>(nullptr));
  for (Index j = 1; j < 3; ++j)
    for (Index k = 0; k < 3; ++k) y[Entry(k, j)] = sparse_product_test_value(1 + j + k, static_cast<Scalar*>(nullptr));

  const bool transposed = ResOrder == RowMajor;
  auto transpose = [](const Entries& m) {
    Entries t;
    for (const auto& e : m) t[Entry(e.first.second, e.first.first)] = e.second;
    return t;
  };
  const Entries l = transposed ? transpose(y) : x;
  const Entries r = transposed ? transpose(x) : y;
  const Index rows = transposed ? outer : inner, cols = transposed ? inner : outer;
  const Index middle = mid;

  auto build = [&](const Entries& m, Index nrows, Index ncols, auto& matrix) {
    std::vector<Triplet<Scalar, StorageIndex>> triplets;
    for (const auto& e : m) triplets.emplace_back(StorageIndex(e.first.first), StorageIndex(e.first.second), e.second);
    matrix.resize(nrows, ncols);
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    if (unsortedOperands)
      for (Index j = 0; j < matrix.outerSize(); ++j) {
        auto begin = matrix.outerIndexPtr()[j], end = matrix.outerIndexPtr()[j + 1];
        std::reverse(matrix.innerIndexPtr() + begin, matrix.innerIndexPtr() + end);
        std::reverse(matrix.valuePtr() + begin, matrix.valuePtr() + end);
      }
  };
  SparseMatrix<Scalar, LhsOrder, StorageIndex> lhs;
  SparseMatrix<Scalar, RhsOrder, StorageIndex> rhs;
  build(l, rows, middle, lhs);
  build(r, middle, cols, rhs);

  Entries ref;
  for (const auto& b : r)
    for (const auto& a : l)
      if (a.first.second == b.first.first) {
        Entry at(a.first.first, b.first.second);
        auto found = ref.find(at);
        if (found == ref.end())
          ref[at] = a.second * b.second;
        else
          found->second += a.second * b.second;
      }

  SparseMatrix<Scalar, ResOrder, StorageIndex> res = lhs * rhs;
  VERIFY(res.isCompressed());
  VERIFY_IS_EQUAL(res.innerIndicesAreSorted(), res.outerSize());
  VERIFY_IS_EQUAL(res.nonZeros(), Index(ref.size()));
  Index mismatches = 0;
  for (Index j = 0; j < res.outerSize(); ++j)
    for (typename SparseMatrix<Scalar, ResOrder, StorageIndex>::InnerIterator it(res, j); it; ++it) {
      auto found = ref.find(Entry(it.row(), it.col()));
      mismatches += found == ref.end() || !(found->second == it.value());
    }
  VERIFY_IS_EQUAL(mismatches, Index(0));

  // The pruned product keeps exactly the entries above its tolerance.
  using RealScalar = typename NumTraits<Scalar>::Real;
  const RealScalar tolerance = RealScalar(12);
  Index expected = 0;
  for (const auto& e : ref) expected += !(numext::abs(e.second) <= tolerance);
  VERIFY(expected > 0 && expected < Index(ref.size()));
  SparseMatrix<Scalar, ResOrder, StorageIndex> pruned = (lhs * rhs).pruned(Scalar(1), tolerance);
  VERIFY(pruned.isCompressed());
  VERIFY_IS_EQUAL(pruned.innerIndicesAreSorted(), pruned.outerSize());
  VERIFY_IS_EQUAL(pruned.nonZeros(), expected);
  mismatches = 0;
  for (Index j = 0; j < pruned.outerSize(); ++j)
    for (typename SparseMatrix<Scalar, ResOrder, StorageIndex>::InnerIterator it(pruned, j); it; ++it) {
      auto found = ref.find(Entry(it.row(), it.col()));
      mismatches += found == ref.end() || !(found->second == it.value()) || numext::abs(it.value()) <= tolerance;
    }
  VERIFY_IS_EQUAL(mismatches, Index(0));

  // dst ?= lhs * rhs with dst as the addend of the product. dst has an entry at every third index of the product and
  // at indices of its own, and is unsorted if the operands are; the first sum sorts it.
  Entries addend;
  Index q = 0;
  for (const auto& e : ref)
    if (q++ % 3 == 0) addend[e.first] = sparse_product_test_value(q % 4 + 1, static_cast<Scalar*>(nullptr));
  for (Index k = 0; k < 40; ++k) {
    Entry at((k * 7919) % rows, (k * 13) % cols);
    if (ref.find(at) == ref.end()) addend[at] = sparse_product_test_value(k % 5 + 1, static_cast<Scalar*>(nullptr));
  }
  // expected + scaled(e) for each entry e of ref, on the union of the two patterns.
  auto combine = [&ref](Entries expected, const auto& scaled) {
    for (const auto& e : ref) {
      auto found = expected.find(e.first);
      if (found == expected.end())
        expected[e.first] = scaled(e.second);
      else
        found->second = found->second + scaled(e.second);
    }
    return expected;
  };
  SparseMatrix<Scalar, ResOrder, StorageIndex> sum;
  build(addend, rows, cols, sum);
  auto check = [&sum](const Entries& expected) {
    VERIFY(sum.isCompressed());
    VERIFY_IS_EQUAL(sum.innerIndicesAreSorted(), sum.outerSize());
    VERIFY_IS_EQUAL(sum.nonZeros(), Index(expected.size()));
    Index wrong = 0;
    for (Index j = 0; j < sum.outerSize(); ++j)
      for (typename SparseMatrix<Scalar, ResOrder, StorageIndex>::InnerIterator it(sum, j); it; ++it) {
        auto found = expected.find(Entry(it.row(), it.col()));
        wrong += found == expected.end() || !(found->second == it.value());
      }
    VERIFY_IS_EQUAL(wrong, Index(0));
  };
  Scalar two = sparse_product_test_value(2, static_cast<Scalar*>(nullptr));
  Entries sumRef = combine(addend, [](const Scalar& p) { return p; });
  // A scalar whose sum may not commute or lack 0 as its identity merges dst with the product, as a scaled one does.
  if (!internal::sparse_sum_has_identity<Scalar>::value) sum.sortInnerIndices();
  sum += lhs * rhs;
  check(sumRef);
  sum -= lhs * rhs;
  check(combine(sumRef, [](const Scalar& p) { return -p; }));
  sum = SparseMatrix<Scalar, ResOrder, StorageIndex>();
  build(addend, rows, cols, sum);
  // A scaled product is merged with dst, which needs sorted vectors, as dst + alpha * product does.
  sum.sortInnerIndices();
  sum += two * (lhs * rhs);
  Entries scaledRef = combine(addend, [&two](const Scalar& p) { return two * p; });
  check(scaledRef);
  sum -= (lhs * rhs) * two;
  check(combine(scaledRef, [&two](const Scalar& p) { return -(p * two); }));
}

template <typename Scalar, typename StorageIndex>
void sparse_product_long_vectors_all_orders() {
  for (bool unsortedOperands : {false, true}) {
    sparse_product_long_vectors<Scalar, StorageIndex, ColMajor, ColMajor, ColMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, RowMajor, ColMajor, ColMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, ColMajor, RowMajor, ColMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, RowMajor, RowMajor, ColMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, ColMajor, ColMajor, RowMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, RowMajor, ColMajor, RowMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, ColMajor, RowMajor, RowMajor>(unsortedOperands);
    sparse_product_long_vectors<Scalar, StorageIndex, RowMajor, RowMajor, RowMajor>(unsortedOperands);
  }
}

// A matrix may have highest() + 1 rows, so that highest() is an inner index. The direct table of the sorted product
// must keep that index: in the first vector of a product, in a vector that is marked and then sorted, and in a
// cluster at the end of a vector that is appended to buckets.
template <typename StorageIndex>
void sparse_product_highest_inner_index() {
  using SpMat = SparseMatrix<double, ColMajor, StorageIndex>;
  const Index rows = Index(NumTraits<StorageIndex>::highest()) + 1;
  {
    SpMat a(rows, 2), b(2, 2);
    a.insert(rows - 4, 0) = 1.0;
    a.insert(rows - 1, 0) = 2.0;
    a.insert(rows - 3, 1) = 3.0;
    a.insert(rows - 2, 1) = 4.0;
    a.insert(rows - 1, 1) = 5.0;
    for (Index j = 0; j < 2; ++j)
      for (Index i = 0; i < 2; ++i) b.insert(i, j) = 1.0;
    SpMat c = a * b;
    VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
    VERIFY_IS_EQUAL(c.nonZeros(), Index(8));
    for (Index j = 0; j < 2; ++j) {
      VERIFY_IS_EQUAL(c.coeff(rows - 4, j), 1.0);
      VERIFY_IS_EQUAL(c.coeff(rows - 3, j), 3.0);
      VERIFY_IS_EQUAL(c.coeff(rows - 2, j), 4.0);
      VERIFY_IS_EQUAL(c.coeff(rows - 1, j), 7.0);
    }
  }
  {
    // row 0 and the last 12 rows, twice: 26 products
    const Index cluster = 12;
    SpMat a(rows, 2), b(2, 1);
    for (Index j = 0; j < 2; ++j) {
      a.insert(0, j) = 1.0;
      for (Index k = 0; k < cluster; ++k) a.insert(rows - cluster + k, j) = double(k + 1);
      b.insert(j, 0) = 1.0;
    }
    SpMat c = a * b;
    VERIFY_IS_EQUAL(c.innerIndicesAreSorted(), c.outerSize());
    VERIFY_IS_EQUAL(c.nonZeros(), cluster + 1);
    VERIFY_IS_EQUAL(c.coeff(0, 0), 2.0);
    for (Index k = 0; k < cluster; ++k) VERIFY_IS_EQUAL(c.coeff(rows - cluster + k, 0), double(2 * (k + 1)));
  }
}

// A product's storage holds exactly its entries in every storage order, both when the starting reserve,
// nnz(lhs) + nnz(rhs), exceeds the result and when the result outgrows it.
template <int LhsOrder, int RhsOrder, int ResOrder>
void test_sparse_product_exact_capacity() {
  using Lhs = SparseMatrix<double, LhsOrder>;
  using Rhs = SparseMatrix<double, RhsOrder>;
  using Res = SparseMatrix<double, ResOrder>;
  static constexpr Index n = 2000;
  auto random_columns = [](Index cols, Index perColumn, Index stride) {
    SparseMatrix<double> m(n, cols);
    m.reserve(VectorXi::Constant(cols, int(perColumn)));
    for (Index j = 0; j < cols; j += stride) {
      std::set<Index> chosen;
      while (Index(chosen.size()) < perColumn) chosen.insert(internal::random<Index>(0, n - 1));
      for (Index i : chosen) m.insert(i, j) = internal::random<double>(1, 2);
    }
    m.makeCompressed();
    return m;
  };
  // Fewer result entries than the reserve, then more.
  const Index rhsStrides[] = {40, 1};
  for (Index stride : rhsStrides) {
    Lhs lhs = random_columns(n, 8, 1);
    Rhs rhs = random_columns(n, stride == 1 ? 8 : 1, stride);
    Res assigned;
    assigned = lhs * rhs;
    Res constructed = lhs * rhs;
    Res pruned = (lhs * rhs).pruned();
    VERIFY((stride == 1) == (assigned.nonZeros() > lhs.nonZeros() + rhs.nonZeros()));
    for (const Res* res : {&assigned, &constructed, &pruned}) {
      VERIFY(res->isCompressed());
      VERIFY_IS_EQUAL(res->data().allocatedSize(), res->nonZeros());
    }
    VERIFY_IS_EQUAL(assigned.nonZeros(), pruned.nonZeros());
  }
}

template <typename = void>
void test_sparse_product_exact_capacity_all_orders() {
  test_sparse_product_exact_capacity<ColMajor, ColMajor, ColMajor>();
  test_sparse_product_exact_capacity<ColMajor, ColMajor, RowMajor>();
  test_sparse_product_exact_capacity<ColMajor, RowMajor, ColMajor>();
  test_sparse_product_exact_capacity<ColMajor, RowMajor, RowMajor>();
  test_sparse_product_exact_capacity<RowMajor, ColMajor, ColMajor>();
  test_sparse_product_exact_capacity<RowMajor, ColMajor, RowMajor>();
  test_sparse_product_exact_capacity<RowMajor, RowMajor, ColMajor>();
  test_sparse_product_exact_capacity<RowMajor, RowMajor, RowMajor>();
}

// The outer index holds entry positions as StorageIndex. With short indices, 819 vectors of 40 entries take 32760 of
// the 32767 positions, and the vectors are marked. The last vector sums 120 entries into 40 indices: a pruned product
// that keeps 5 of them fits, and the conservative product, with 32800 entries, throws std::bad_alloc.
template <typename = void>
void test_sparse_product_index_limit() {
  using SpMat = SparseMatrix<double, ColMajor, short>;
  const Index rows = 40;
  const Index full = Index(NumTraits<short>::highest()) / rows;
  SpMat a(rows, 6), b(6, full + 1);
  for (Index j = 0; j < 6; ++j)
    for (Index i = 0; i < rows; ++i) a.insert(i, j) = j < 3 || i < 5 ? 1.0 : 1e-20;
  for (Index j = 0; j <= full; ++j)
    for (Index k = 0; k < 3; ++k) b.insert(j < full ? k : k + 3, j) = 1.0;
  SpMat pruned = (a * b).pruned(1.0, 1e-10);
  VERIFY_IS_EQUAL(pruned.nonZeros(), full * rows + 5);
  VERIFY_IS_EQUAL(pruned.innerIndicesAreSorted(), pruned.outerSize());
  for (Index i = 0; i < rows; ++i) {
    VERIFY_IS_EQUAL(pruned.coeff(i, 0), 3.0);
    VERIFY_IS_EQUAL(pruned.coeff(i, full - 1), 3.0);
    VERIFY_IS_EQUAL(pruned.coeff(i, full), i < 5 ? 3.0 : 0.0);
  }
#ifdef EIGEN_EXCEPTIONS
  bool threw = false;
  try {
    SpMat conservative = a * b;
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  VERIFY(threw);
#endif
}

EIGEN_DECLARE_TEST(sparse_product) {
  sparse_structured_view_product_sfinae<SparseMatrix<double, ColMajor>>();
  sparse_structured_view_product_sfinae<SparseMatrix<double, RowMajor>>();
  sparse_product_with_storage_order_traits<signed char>();
  sparse_product_with_storage_order_traits<short>();
  sparse_product_with_storage_order_traits<int>();
  sparse_product_with_storage_order_traits<long long>();

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((test_sparse_vector_dense_product<>()));
    CALL_SUBTEST_1((check_sparse_triangular_view_products_all_modes<ColMajor>()));
    CALL_SUBTEST_1((check_sparse_triangular_view_products_all_modes<RowMajor>()));
    CALL_SUBTEST_1((test_pruned_product_row_vector<>()));
    CALL_SUBTEST_1((test_sparse_product_mul_assign<>()));
    CALL_SUBTEST_1((test_sparse_dense_product_empty_blocks<ColMajor, ColMajor>()));
    CALL_SUBTEST_1((test_sparse_dense_product_empty_blocks<ColMajor, RowMajor>()));
    CALL_SUBTEST_1((test_sparse_dense_product_empty_blocks<RowMajor, ColMajor>()));
    CALL_SUBTEST_1((test_sparse_dense_product_empty_blocks<RowMajor, RowMajor>()));
    CALL_SUBTEST_1((sparse_product<SparseMatrix<double, ColMajor>>()));
    CALL_SUBTEST_1((sparse_product<SparseMatrix<double, RowMajor>>()));
    CALL_SUBTEST_1((bug_942<double>()));
    CALL_SUBTEST_1((test_selfadjoint_view_product_nesting<ColMajor>()));
    CALL_SUBTEST_1((test_selfadjoint_view_product_nesting<RowMajor>()));
    CALL_SUBTEST_2((sparse_product<SparseMatrix<std::complex<double>, ColMajor>>()));
    CALL_SUBTEST_2((sparse_product<SparseMatrix<std::complex<double>, RowMajor>>()));
    CALL_SUBTEST_3((sparse_product<SparseMatrix<float, ColMajor, long int>>()));
    CALL_SUBTEST_3((sparse_product_add_assign_random<SparseMatrix<float, ColMajor, long int>>()));
    CALL_SUBTEST_4(
        (sparse_product_regression_test<SparseMatrix<double, RowMajor>, Matrix<double, Dynamic, Dynamic, RowMajor>>()));

    CALL_SUBTEST_5((test_mixing_types<float>()));
    CALL_SUBTEST_5((test_mixed_storage<>()));
    CALL_SUBTEST_5((test_sparse_cwise_product_operand_types<ColMajor>()));
    CALL_SUBTEST_7((test_sparse_cwise_sum_operand_types<RowMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_products<ColMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_products<RowMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_expression_products<ColMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_expression_products<RowMajor>()));
    CALL_SUBTEST_8((test_selfadjoint_diagonal_narrow_index<ColMajor>()));
    CALL_SUBTEST_8((test_selfadjoint_diagonal_narrow_index<RowMajor>()));
    CALL_SUBTEST_8((test_selfadjoint_diagonal_product_evaluates_diagonal_once<ColMajor>()));
    CALL_SUBTEST_8((test_selfadjoint_diagonal_product_evaluates_diagonal_once<RowMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_product_nesting<double, ColMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_product_nesting<double, RowMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_product_nesting<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_8((test_sparse_diagonal_product_nesting<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_other_index<double, ColMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_other_index<double, RowMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_other_index<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_other_index<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_index_limit<ColMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_index_limit<RowMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_narrow_coordinates<ColMajor>()));
    CALL_SUBTEST_8((test_sparse_selfadjoint_narrow_coordinates<RowMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, ColMajor, ColMajor, ColMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, ColMajor, ColMajor, RowMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, ColMajor, RowMajor, ColMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, ColMajor, RowMajor, RowMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, RowMajor, ColMajor, ColMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, RowMajor, ColMajor, RowMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, RowMajor, RowMajor, ColMajor>()));
    CALL_SUBTEST_9((test_sparse_product_operand_order<false, RowMajor, RowMajor, RowMajor>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, ColMajor, ColMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, ColMajor, RowMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, RowMajor, ColMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, RowMajor, RowMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, ColMajor, ColMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, ColMajor, RowMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, RowMajor, ColMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, RowMajor, RowMajor, short>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, ColMajor, ColMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, ColMajor, RowMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, RowMajor, ColMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<ColMajor, RowMajor, RowMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, ColMajor, ColMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, ColMajor, RowMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, RowMajor, ColMajor, int>()));
    CALL_SUBTEST_9((test_sparse_product_narrow_index<RowMajor, RowMajor, RowMajor, int>()));
    CALL_SUBTEST_10((test_sparse_outer_operand_types<>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_nesting<double, ColMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_nesting<double, RowMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_nesting<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_nesting<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_estimate<double, ColMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_estimate<double, RowMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_estimate<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_10((test_sparse_dense_outer_product_estimate_saturates<>()));
    CALL_SUBTEST_10((test_dense_sparse_array_destination<ColMajor>()));
    CALL_SUBTEST_10((test_dense_sparse_array_destination<RowMajor>()));
    CALL_SUBTEST_12((test_sparse_outer_quaternion_order<>()));
    CALL_SUBTEST_12((test_sparse_view_dense_product<ColMajor>()));
    CALL_SUBTEST_12((test_sparse_view_dense_product<RowMajor>()));
    CALL_SUBTEST_12((test_sparse_unary_view_dense_product<ColMajor>()));
    CALL_SUBTEST_12((test_sparse_unary_view_dense_product<RowMajor>()));
    CALL_SUBTEST_12((test_sparse_expression_panel_dense_product<ColMajor>()));
    CALL_SUBTEST_12((test_sparse_expression_panel_dense_product<RowMajor>()));
    CALL_SUBTEST_12((test_sparse_view_sparse_product<ColMajor>()));
    CALL_SUBTEST_12((test_sparse_view_sparse_product<RowMajor>()));
    CALL_SUBTEST_14((test_dense_sparse_quaternion_order<ColMajor>()));
    CALL_SUBTEST_14((test_dense_sparse_quaternion_order<RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, ColMajor, ColMajor, ColMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, ColMajor, ColMajor, RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, ColMajor, RowMajor, ColMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, ColMajor, RowMajor, RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, RowMajor, ColMajor, ColMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, RowMajor, ColMajor, RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, RowMajor, RowMajor, ColMajor>()));
    CALL_SUBTEST_11((test_sparse_product_operand_order<true, RowMajor, RowMajor, RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_result_conversion<ColMajor>()));
    CALL_SUBTEST_11((test_sparse_product_result_conversion<RowMajor>()));
    CALL_SUBTEST_11((test_sparse_product_unsorted_kernel<>()));

    CALL_SUBTEST_6((test_pruned_product_custom_scalar<>()));
    CALL_SUBTEST_6((test_pruned_product_front_insertion<>()));
    CALL_SUBTEST_6((test_pruned_product_cancelled_vector<>()));
    CALL_SUBTEST_6((test_sparse_product_few_terms_unsorted<>()));
    CALL_SUBTEST_6((test_sparse_product_small_vectors<double, ColMajor>()));
    CALL_SUBTEST_6((test_sparse_product_small_vectors<double, RowMajor>()));
    CALL_SUBTEST_6((test_sparse_product_small_vectors<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_6((test_sparse_product_small_vectors_huge_indices<>()));
    CALL_SUBTEST_6((test_sparse_product_huge_inner_dimension<>()));
    CALL_SUBTEST_6((test_pruned_product_assignment<ColMajor>()));
    CALL_SUBTEST_6((test_pruned_product_assignment<RowMajor>()));
    CALL_SUBTEST_6((test_pruned_product_narrow_scalar<short>()));
    CALL_SUBTEST_6((test_pruned_product_narrow_scalar<signed char>()));
    CALL_SUBTEST_6((test_sparse_product_disjoint_terms<ColMajor>()));
    CALL_SUBTEST_6((test_sparse_product_disjoint_terms<RowMajor>()));
    CALL_SUBTEST_6((test_rank_bitmap<>()));
    CALL_SUBTEST_6((test_sparse_product_bitmap_sort<double>()));
    CALL_SUBTEST_6((test_sparse_product_bitmap_sort<std::complex<double>>()));
    CALL_SUBTEST_6((test_pruned_product_unsorted_lhs<>()));
    CALL_SUBTEST_6((test_sparse_scratch_allocator_alignment<>()));
    CALL_SUBTEST_7((sparse_product_add_assign_random<SparseMatrix<double, ColMajor>>()));
    CALL_SUBTEST_7((sparse_product_add_assign_random<SparseMatrix<double, RowMajor>>()));
    CALL_SUBTEST_7((sparse_product_add_assign_random<SparseMatrix<std::complex<double>, ColMajor>>()));
    CALL_SUBTEST_7((sparse_product_add_assign_random<SparseMatrix<std::complex<double>, RowMajor>>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign<double, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign<double, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_selection<>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_in_place_edges<>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_throw_guarantee<>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_narrow<bool>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_narrow<half>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_narrow<bfloat16>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_pruned<double, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_pruned<double, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_rounding<ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_rounding<RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign<int, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_pruned<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_custom_scalar<AnnoyingScalar, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_custom_scalar<AnnoyingScalar, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_custom_scalar<noncommutative_scalar::Quaternion, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_custom_scalar<noncommutative_scalar::Quaternion, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_sum_order<0, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_sum_order<0, RowMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_sum_order<1, ColMajor>()));
    CALL_SUBTEST_7((test_sparse_product_add_assign_sum_order<1, RowMajor>()));
  }
  CALL_SUBTEST_3((sparse_product_long_vectors_all_orders<double, int>()));
  CALL_SUBTEST_4((sparse_product_long_vectors_all_orders<double, short>()));
  CALL_SUBTEST_4((sparse_product_long_vectors_all_orders<double, long long>()));
  CALL_SUBTEST_5((sparse_product_long_vectors_all_orders<std::complex<double>, int>()));
  CALL_SUBTEST_7((sparse_product_long_vectors_all_orders<noncommutative_scalar::Quaternion, int>()));
  CALL_SUBTEST_3((sparse_product_highest_inner_index<signed char>()));
  CALL_SUBTEST_3((sparse_product_highest_inner_index<short>()));
  CALL_SUBTEST_3((test_sparse_product_index_limit<>()));
  CALL_SUBTEST_3((test_sparse_product_exact_capacity_all_orders<>()));
  CALL_SUBTEST_3((test_sparse_product_value_table_zeros<double>()));
  CALL_SUBTEST_3((test_sparse_product_value_table_zeros<std::complex<double>>()));
  CALL_SUBTEST_3((sparse_product_large<ColMajor, ColMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_large<RowMajor, RowMajor, RowMajor>()));
  CALL_SUBTEST_3((sparse_product_large<RowMajor, ColMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_large<ColMajor, ColMajor, RowMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<ColMajor, ColMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<ColMajor, ColMajor, RowMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<ColMajor, RowMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<ColMajor, RowMajor, RowMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<RowMajor, ColMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<RowMajor, ColMajor, RowMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<RowMajor, RowMajor, ColMajor>()));
  CALL_SUBTEST_3((sparse_product_narrow_result<RowMajor, RowMajor, RowMajor>()));
}
