// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2011 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2008 Daniel Gomez Ferro <dgomezferro@gmail.com>
// Copyright (C) 2013 Désiré Nuentsa-Wakam <desire.nuentsa_wakam@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// heap allocation will raise an assert if enabled at runtime
#define EIGEN_RUNTIME_NO_MALLOC

#ifndef EIGEN_SPARSE_TEST_INCLUDED_FROM_SPARSE_EXTRA
static long g_realloc_count = 0;
#define EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN g_realloc_count++;

static long g_dense_op_sparse_count = 0;
#define EIGEN_SPARSE_ASSIGNMENT_FROM_DENSE_OP_SPARSE_PLUGIN g_dense_op_sparse_count++;
#define EIGEN_SPARSE_ASSIGNMENT_FROM_SPARSE_ADD_DENSE_PLUGIN g_dense_op_sparse_count += 10;
#define EIGEN_SPARSE_ASSIGNMENT_FROM_SPARSE_SUB_DENSE_PLUGIN g_dense_op_sparse_count += 20;
#endif

#include "sparse.h"
#include "sparse_test_helpers.h"
#include "MovableScalar.h"

template <typename SparseMatrixType>
void sparse_basic(const SparseMatrixType& ref) {
  using StorageIndex = typename SparseMatrixType::StorageIndex;
  using Vector2 = Matrix<StorageIndex, 2, 1>;

  const Index rows = ref.rows();
  const Index cols = ref.cols();
  const Index inner = ref.innerSize();
  const Index outer = ref.outerSize();

  using Scalar = typename SparseMatrixType::Scalar;
  using RealScalar = typename SparseMatrixType::RealScalar;
  enum { Flags = SparseMatrixType::Flags };

  double density = (std::max)(8. / (rows * cols), 0.01);
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using DenseVector = Matrix<Scalar, Dynamic, 1>;
  using CompatibleDenseMatrix = Matrix<Scalar, Dynamic, Dynamic, SparseMatrixType::IsRowMajor ? RowMajor : ColMajor>;
  Scalar eps = Scalar(1e-6);

  Scalar s1 = internal::random<Scalar>();
  {
    SparseMatrixType m(rows, cols);
    DenseMatrix refMat = DenseMatrix::Zero(rows, cols);
    DenseVector vec1 = DenseVector::Random(rows);

    std::vector<Vector2> zeroCoords;
    std::vector<Vector2> nonzeroCoords;
    initSparse<Scalar>(density, refMat, m, 0, &zeroCoords, &nonzeroCoords);

    // test coeff and coeffRef
    for (std::size_t i = 0; i < zeroCoords.size(); ++i) {
      VERIFY_IS_MUCH_SMALLER_THAN(m.coeff(zeroCoords[i].x(), zeroCoords[i].y()), eps);
      if (std::is_same<SparseMatrixType, SparseMatrix<Scalar, Flags>>::value)
        VERIFY_RAISES_ASSERT(m.coeffRef(zeroCoords[i].x(), zeroCoords[i].y()) = 5);
    }
    VERIFY_IS_APPROX(m, refMat);

    if (!nonzeroCoords.empty()) {
      m.coeffRef(nonzeroCoords[0].x(), nonzeroCoords[0].y()) = Scalar(5);
      refMat.coeffRef(nonzeroCoords[0].x(), nonzeroCoords[0].y()) = Scalar(5);
    }

    VERIFY_IS_APPROX(m, refMat);

    // test assertion
    VERIFY_RAISES_ASSERT(m.coeffRef(-1, 1) = 0);
    VERIFY_RAISES_ASSERT(m.coeffRef(0, m.cols()) = 0);
  }

  // test insert (inner random)
  {
    DenseMatrix m1(rows, cols);
    m1.setZero();
    SparseMatrixType m2(rows, cols);
    bool call_reserve = internal::random<int>() % 2;
    Index nnz = internal::random<int>(1, int(rows) / 2);
    if (call_reserve) {
      if (internal::random<int>() % 2)
        m2.reserve(VectorXi::Constant(m2.outerSize(), int(nnz)));
      else
        m2.reserve(m2.outerSize() * nnz);
    }
    g_realloc_count = 0;
    for (Index j = 0; j < cols; ++j) {
      for (Index k = 0; k < nnz; ++k) {
        Index i = internal::random<Index>(0, rows - 1);
        if (m1.coeff(i, j) == Scalar(0)) {
          Scalar v = internal::random<Scalar>();
          if (v == Scalar(0)) v = Scalar(1);
          m1(i, j) = v;
          m2.insert(i, j) = v;
        }
      }
    }

    if (call_reserve && !SparseMatrixType::IsRowMajor) {
      VERIFY(g_realloc_count == 0);
    }

    VERIFY_IS_APPROX(m2, m1);
  }

  // test insert (fully random)
  {
    DenseMatrix m1(rows, cols);
    m1.setZero();
    SparseMatrixType m2(rows, cols);
    if (internal::random<int>() % 2) m2.reserve(VectorXi::Constant(m2.outerSize(), 2));
    for (int k = 0; k < rows * cols; ++k) {
      Index i = internal::random<Index>(0, rows - 1);
      Index j = internal::random<Index>(0, cols - 1);
      if ((m1.coeff(i, j) == Scalar(0)) && (internal::random<int>() % 2)) {
        Scalar v = internal::random<Scalar>();
        if (v == Scalar(0)) v = Scalar(1);
        m1(i, j) = v;
        m2.insert(i, j) = v;
      } else {
        Scalar v = internal::random<Scalar>();
        if (v == Scalar(0)) v = Scalar(1);
        m1(i, j) = v;
        m2.coeffRef(i, j) = v;
      }
    }
    VERIFY_IS_APPROX(m2, m1);
  }

  // test insert (un-compressed)
  for (int mode = 0; mode < 4; ++mode) {
    DenseMatrix m1(rows, cols);
    m1.setZero();
    SparseMatrixType m2(rows, cols);
    VectorXi r(VectorXi::Constant(m2.outerSize(),
                                  ((mode % 2) == 0) ? int(m2.innerSize()) : std::max<int>(1, int(m2.innerSize()) / 8)));
    m2.reserve(r);
    for (Index k = 0; k < rows * cols; ++k) {
      Index i = internal::random<Index>(0, rows - 1);
      Index j = internal::random<Index>(0, cols - 1);
      if (m1.coeff(i, j) == Scalar(0)) {
        Scalar v = internal::random<Scalar>();
        if (v == Scalar(0)) v = Scalar(1);
        m1(i, j) = v;
        m2.insert(i, j) = v;
      }
      if (mode == 3) m2.reserve(r);
    }
    if (internal::random<int>() % 2) m2.makeCompressed();
    VERIFY_IS_APPROX(m2, m1);
  }

  // test removeOuterVectors / insertEmptyOuterVectors
  {
    for (int mode = 0; mode < 4; mode++) {
      CompatibleDenseMatrix m1(rows, cols);
      m1.setZero();
      SparseMatrixType m2(rows, cols);
      Vector<Index, Dynamic> reserveSizes(outer);
      for (Index j = 0; j < outer; j++) reserveSizes(j) = internal::random<Index>(1, inner - 1);
      m2.reserve(reserveSizes);
      for (Index j = 0; j < outer; j++) {
        Index i = internal::random<Index>(0, inner - 1);
        Scalar val = internal::random<Scalar>();
        m1.coeffRefByOuterInner(j, i) = val;
        m2.insertByOuterInner(j, i) = val;
      }
      if (mode % 2 == 0) m2.makeCompressed();

      if (mode < 2) {
        Index num = internal::random<Index>(0, outer - 1);
        Index start = internal::random<Index>(0, outer - num);

        Index newRows = SparseMatrixType::IsRowMajor ? rows - num : rows;
        Index newCols = SparseMatrixType::IsRowMajor ? cols : cols - num;

        CompatibleDenseMatrix m3(newRows, newCols);
        m3.setConstant(Scalar(NumTraits<RealScalar>::quiet_NaN()));

        if (SparseMatrixType::IsRowMajor) {
          m3.topRows(start) = m1.topRows(start);
          m3.bottomRows(newRows - start) = m1.bottomRows(newRows - start);
        } else {
          m3.leftCols(start) = m1.leftCols(start);
          m3.rightCols(newCols - start) = m1.rightCols(newCols - start);
        }

        SparseMatrixType m4 = m2;
        m4.removeOuterVectors(start, num);

        VERIFY_IS_CWISE_EQUAL(m3, m4.toDense());

        SparseMatrixType m5 = m2;
        m5.removeOuterVectors(0, outer);
        VERIFY_IS_EQUAL(m5.outerSize(), 0);
        VERIFY_IS_EQUAL(m5.nonZeros(), 0);
      } else {
        Index num = internal::random<Index>(0, outer - 1);
        Index start = internal::random<Index>(0, outer - 1);

        Index newRows = SparseMatrixType::IsRowMajor ? rows + num : rows;
        Index newCols = SparseMatrixType::IsRowMajor ? cols : cols + num;

        CompatibleDenseMatrix m3(newRows, newCols);
        m3.setConstant(Scalar(NumTraits<RealScalar>::quiet_NaN()));

        if (SparseMatrixType::IsRowMajor) {
          m3.topRows(start) = m1.topRows(start);
          m3.middleRows(start, num).setZero();
          m3.bottomRows(rows - start) = m1.bottomRows(rows - start);
        } else {
          m3.leftCols(start) = m1.leftCols(start);
          m3.middleCols(start, num).setZero();
          m3.rightCols(cols - start) = m1.rightCols(cols - start);
        }

        SparseMatrixType m4 = m2;
        m4.insertEmptyOuterVectors(start, num);

        VERIFY_IS_CWISE_EQUAL(m3, m4.toDense());
      }
    }
  }

  // test sort
  if (inner > 1) {
    bool StorageOrdersMatch = int(DenseMatrix::IsRowMajor) == int(SparseMatrixType::IsRowMajor);
    DenseMatrix m1(rows, cols);
    m1.setZero();
    SparseMatrixType m2(rows, cols);
    // generate random inner indices with no repeats
    Vector<Index, Dynamic> innerIndices(inner);
    innerIndices.setLinSpaced(inner, 0, inner - 1);
    std::mt19937 g(static_cast<unsigned int>(internal::random<int>(0, 1 << 30)));
    for (Index j = 0; j < outer; j++) {
      std::shuffle(innerIndices.begin(), innerIndices.end(), g);
      Index nzj = internal::random<Index>(2, inner / 2);
      for (Index k = 0; k < nzj; k++) {
        Index i = innerIndices[k];
        Scalar val = internal::random<Scalar>();
        m1.coeffRefByOuterInner(StorageOrdersMatch ? j : i, StorageOrdersMatch ? i : j) = val;
        m2.insertByOuterInner(j, i) = val;
      }
    }

    VERIFY_IS_APPROX(m2, m1);
    // sort wrt greater
    m2.template sortInnerIndices<std::greater<>>();
    // verify that all inner vectors are not sorted wrt less
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::less<>>(), 0);
    // verify that all inner vectors are sorted wrt greater
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::greater<>>(), m2.outerSize());
    // verify that sort does not change evaluation
    VERIFY_IS_APPROX(m2, m1);
    // sort wrt less
    m2.template sortInnerIndices<std::less<>>();
    // verify that all inner vectors are sorted wrt less
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::less<>>(), m2.outerSize());
    // verify that all inner vectors are not sorted wrt greater
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::greater<>>(), 0);
    // verify that sort does not change evaluation
    VERIFY_IS_APPROX(m2, m1);

    m2.makeCompressed();
    // sort wrt greater
    m2.template sortInnerIndices<std::greater<>>();
    // verify that all inner vectors are not sorted wrt less
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::less<>>(), 0);
    // verify that all inner vectors are sorted wrt greater
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::greater<>>(), m2.outerSize());
    // verify that sort does not change evaluation
    VERIFY_IS_APPROX(m2, m1);
    // sort wrt less
    m2.template sortInnerIndices<std::less<>>();
    // verify that all inner vectors are sorted wrt less
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::less<>>(), m2.outerSize());
    // verify that all inner vectors are not sorted wrt greater
    VERIFY_IS_EQUAL(m2.template innerIndicesAreSorted<std::greater<>>(), 0);
    // verify that sort does not change evaluation
    VERIFY_IS_APPROX(m2, m1);
  }

  // test basic computations
  {
    DenseMatrix refM1 = DenseMatrix::Zero(rows, cols);
    DenseMatrix refM2 = DenseMatrix::Zero(rows, cols);
    DenseMatrix refM3 = DenseMatrix::Zero(rows, cols);
    DenseMatrix refM4 = DenseMatrix::Zero(rows, cols);
    SparseMatrixType m1(rows, cols);
    SparseMatrixType m2(rows, cols);
    SparseMatrixType m3(rows, cols);
    SparseMatrixType m4(rows, cols);
    initSparse<Scalar>(density, refM1, m1);
    initSparse<Scalar>(density, refM2, m2);
    initSparse<Scalar>(density, refM3, m3);
    initSparse<Scalar>(density, refM4, m4);

    if (internal::random<bool>()) m1.makeCompressed();

    Index m1_nnz = m1.nonZeros();

    VERIFY_IS_APPROX(m1 * s1, refM1 * s1);
    VERIFY_IS_APPROX(m1 + m2, refM1 + refM2);
    VERIFY_IS_APPROX(m1 + m2 + m3, refM1 + refM2 + refM3);
    VERIFY_IS_APPROX(m3.cwiseProduct(m1 + m2), refM3.cwiseProduct(refM1 + refM2));
    VERIFY_IS_APPROX(m1 * s1 - m2, refM1 * s1 - refM2);
    VERIFY_IS_APPROX(m4 = m1 / s1, refM1 / s1);
    VERIFY_IS_EQUAL(m4.nonZeros(), m1_nnz);

    if (SparseMatrixType::IsRowMajor)
      VERIFY_IS_APPROX(m1.innerVector(0).dot(refM2.row(0)), refM1.row(0).dot(refM2.row(0)));
    else
      VERIFY_IS_APPROX(m1.innerVector(0).dot(refM2.col(0)), refM1.col(0).dot(refM2.col(0)));

    DenseVector rv = DenseVector::Random(m1.cols());
    DenseVector cv = DenseVector::Random(m1.rows());
    Index r = internal::random<Index>(0, m1.rows() - 2);
    Index c = internal::random<Index>(0, m1.cols() - 1);
    VERIFY_IS_APPROX((m1.template block<1, Dynamic>(r, 0, 1, m1.cols()).dot(rv)), refM1.row(r).dot(rv));
    VERIFY_IS_APPROX(m1.row(r).dot(rv), refM1.row(r).dot(rv));
    VERIFY_IS_APPROX(m1.col(c).dot(cv), refM1.col(c).dot(cv));

    VERIFY_IS_APPROX(m1.conjugate(), refM1.conjugate());
    VERIFY_IS_APPROX(m1.real(), refM1.real());

    refM4.setRandom();
    // sparse cwise* dense
    VERIFY_IS_APPROX(m3.cwiseProduct(refM4), refM3.cwiseProduct(refM4));
    // dense cwise* sparse
    VERIFY_IS_APPROX(refM4.cwiseProduct(m3), refM4.cwiseProduct(refM3));
    //     VERIFY_IS_APPROX(m3.cwise()/refM4, refM3.cwise()/refM4);

    // mixed sparse-dense
    VERIFY_IS_APPROX(refM4 + m3, refM4 + refM3);
    VERIFY_IS_APPROX(m3 + refM4, refM3 + refM4);
    VERIFY_IS_APPROX(refM4 - m3, refM4 - refM3);
    VERIFY_IS_APPROX(m3 - refM4, refM3 - refM4);
    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + RealScalar(0.5) * m3).eval(),
                     RealScalar(0.5) * refM4 + RealScalar(0.5) * refM3);
    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + m3 * RealScalar(0.5)).eval(),
                     RealScalar(0.5) * refM4 + RealScalar(0.5) * refM3);
    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + m3.cwiseProduct(m3)).eval(),
                     RealScalar(0.5) * refM4 + refM3.cwiseProduct(refM3));

    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + (m3 + m3)).eval(), RealScalar(0.5) * refM4 + (refM3 + refM3));
    VERIFY_IS_APPROX(((refM3 + m3) + RealScalar(0.5) * m3).eval(), RealScalar(0.5) * refM3 + (refM3 + refM3));
    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + (refM3 + m3)).eval(), RealScalar(0.5) * refM4 + (refM3 + refM3));
    VERIFY_IS_APPROX((RealScalar(0.5) * refM4 + (m3 + refM3)).eval(), RealScalar(0.5) * refM4 + (refM3 + refM3));

    // Only the stored entries contribute rounding error in either summation order.
    const RealScalar rounding = RealScalar(2 * m1.nonZeros()) * NumTraits<RealScalar>::epsilon();
    VERIFY(rounding < RealScalar(1));
    VERIFY(numext::abs(m1.sum() - refM1.sum()) <= rounding / (1 - rounding) * refM1.cwiseAbs().sum());

    m4 = m1;
    refM4 = m4;

    VERIFY_IS_APPROX(m1 *= s1, refM1 *= s1);
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);
    VERIFY_IS_APPROX(m1 /= s1, refM1 /= s1);
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);

    VERIFY_IS_APPROX(m1 += m2, refM1 += refM2);
    VERIFY_IS_APPROX(m1 -= m2, refM1 -= refM2);

    refM3 = refM1;

    VERIFY_IS_APPROX(refM1 += m2, refM3 += refM2);
    VERIFY_IS_APPROX(refM1 -= m2, refM3 -= refM2);

    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 = m2 + refM4, refM3 = refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 10);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 += m2 + refM4, refM3 += refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 -= m2 + refM4, refM3 -= refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 = refM4 + m2, refM3 = refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 += refM4 + m2, refM3 += refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 -= refM4 + m2, refM3 -= refM2 + refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);

    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 = m2 - refM4, refM3 = refM2 - refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 20);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 += m2 - refM4, refM3 += refM2 - refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 -= m2 - refM4, refM3 -= refM2 - refM4);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 = refM4 - m2, refM3 = refM4 - refM2);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 += refM4 - m2, refM3 += refM4 - refM2);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    g_dense_op_sparse_count = 0;
    VERIFY_IS_APPROX(refM1 -= refM4 - m2, refM3 -= refM4 - refM2);
    VERIFY_IS_EQUAL(g_dense_op_sparse_count, 1);
    refM3 = m3;

    if (rows >= 2 && cols >= 2) {
      VERIFY_RAISES_ASSERT(m1 += m1.innerVector(0));
      VERIFY_RAISES_ASSERT(m1 -= m1.innerVector(0));
      VERIFY_RAISES_ASSERT(refM1 -= m1.innerVector(0));
      VERIFY_RAISES_ASSERT(refM1 += m1.innerVector(0));
    }
    m1 = m4;
    refM1 = refM4;

    // test aliasing
    VERIFY_IS_APPROX((m1 = -m1), (refM1 = -refM1));
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);
    m1 = m4;
    refM1 = refM4;
    VERIFY_IS_APPROX((m1 = m1.transpose()), (refM1 = refM1.transpose().eval()));
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);
    m1 = m4;
    refM1 = refM4;
    VERIFY_IS_APPROX((m1 = -m1.transpose()), (refM1 = -refM1.transpose().eval()));
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);
    m1 = m4;
    refM1 = refM4;
    VERIFY_IS_APPROX((m1 += -m1), (refM1 += -refM1));
    VERIFY_IS_EQUAL(m1.nonZeros(), m1_nnz);
    m1 = m4;
    refM1 = refM4;

    if (m1.isCompressed()) {
      VERIFY_IS_APPROX(m1.coeffs().sum(), m1.sum());
      m1.coeffs() += s1;
      for (Index j = 0; j < m1.outerSize(); ++j)
        for (typename SparseMatrixType::InnerIterator it(m1, j); it; ++it) refM1(it.row(), it.col()) += s1;
      VERIFY_IS_APPROX(m1, refM1);
    }

    // and/or
    {
      using SpBool = SparseMatrix<bool, SparseMatrixType::Options, typename SparseMatrixType::StorageIndex>;
      SpBool mb1 = m1.real().template cast<bool>();
      SpBool mb2 = m2.real().template cast<bool>();
      VERIFY_IS_EQUAL(mb1.template cast<int>().sum(), refM1.real().template cast<bool>().count());
      VERIFY_IS_EQUAL((mb1 && mb2).template cast<int>().sum(),
                      (refM1.real().template cast<bool>() && refM2.real().template cast<bool>()).count());
      VERIFY_IS_EQUAL((mb1 || mb2).template cast<int>().sum(),
                      (refM1.real().template cast<bool>() || refM2.real().template cast<bool>()).count());
      SpBool mb3 = mb1 && mb2;
      if (mb1.coeffs().all() && mb2.coeffs().all()) {
        VERIFY_IS_EQUAL(mb3.nonZeros(),
                        (refM1.real().template cast<bool>() && refM2.real().template cast<bool>()).count());
      }
    }
  }

  // test reverse iterators
  {
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, cols);
    SparseMatrixType m2(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    std::vector<Scalar> ref_value(m2.innerSize());
    std::vector<Index> ref_index(m2.innerSize());
    if (internal::random<bool>()) m2.makeCompressed();
    for (Index j = 0; j < m2.outerSize(); ++j) {
      Index count_forward = 0;

      for (typename SparseMatrixType::InnerIterator it(m2, j); it; ++it) {
        ref_value[ref_value.size() - 1 - count_forward] = it.value();
        ref_index[ref_index.size() - 1 - count_forward] = it.index();
        count_forward++;
      }
      Index count_reverse = 0;
      for (typename SparseMatrixType::ReverseInnerIterator it(m2, j); it; --it) {
        VERIFY_IS_APPROX(std::abs(ref_value[ref_value.size() - count_forward + count_reverse]) + 1,
                         std::abs(it.value()) + 1);
        VERIFY_IS_EQUAL(ref_index[ref_index.size() - count_forward + count_reverse], it.index());
        count_reverse++;
      }
      VERIFY_IS_EQUAL(count_forward, count_reverse);
    }
  }

  // test transpose
  {
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, cols);
    SparseMatrixType m2(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    VERIFY_IS_APPROX(m2.transpose().eval(), refMat2.transpose().eval());
    VERIFY_IS_APPROX(m2.transpose(), refMat2.transpose());

    VERIFY_IS_APPROX(SparseMatrixType(m2.adjoint()), refMat2.adjoint());

    // check isApprox handles opposite storage order
    typename Transpose<SparseMatrixType>::PlainObject m3(m2);
    VERIFY(m2.isApprox(m3));
  }

  // test prune
  {
    SparseMatrixType m2(rows, cols);
    DenseMatrix refM2(rows, cols);
    refM2.setZero();
    int countFalseNonZero = 0;
    int countTrueNonZero = 0;
    m2.reserve(VectorXi::Constant(m2.outerSize(), int(m2.innerSize())));
    for (Index j = 0; j < m2.cols(); ++j) {
      for (Index i = 0; i < m2.rows(); ++i) {
        float x = internal::random<float>(0, 1);
        if (x < 0.1f) {
          // do nothing
        } else if (x < 0.5f) {
          countFalseNonZero++;
          m2.insert(i, j) = Scalar(0);
        } else {
          countTrueNonZero++;
          m2.insert(i, j) = Scalar(1);
          refM2(i, j) = Scalar(1);
        }
      }
    }
    if (internal::random<bool>()) m2.makeCompressed();
    VERIFY(countFalseNonZero + countTrueNonZero == m2.nonZeros());
    if (countTrueNonZero > 0) VERIFY_IS_APPROX(m2, refM2);
    m2.prune(Scalar(1));
    VERIFY(countTrueNonZero == m2.nonZeros());
    VERIFY_IS_APPROX(m2, refM2);
  }

  // an empty range of triplets leaves a compressed, empty matrix, also when the matrix was uncompressed
  {
    using TripletType = Triplet<Scalar, StorageIndex>;
    const std::vector<TripletType> none;
    SparseMatrixType e(rows, cols);
    e.insert(0, 0) = Scalar(1);
    VERIFY(!e.isCompressed());
    e.setFromTriplets(none.begin(), none.end());
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 0);
    VERIFY_IS_EQUAL(e.outerIndexPtr()[e.outerSize()], 0);
    e.insert(0, 0) = Scalar(1);
    VERIFY(!e.isCompressed());
    e.setFromTriplets(none.begin(), none.end(), [](Scalar a, Scalar b) { return a + b; });
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 0);
    e.insert(0, 0) = Scalar(1);
    e.insertFromTriplets(none.begin(), none.end());
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 1);

    // the sorted variants destroy the previous contents as well, the insertFrom variants preserve them
    e.setFromSortedTriplets(none.begin(), none.end());
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 0);
    e.insert(0, 0) = Scalar(1);
    e.setFromSortedTriplets(none.begin(), none.end(), [](Scalar a, Scalar b) { return a + b; });
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 0);
    e.insert(0, 0) = Scalar(1);
    e.insertFromSortedTriplets(none.begin(), none.end());
    VERIFY(e.isCompressed());
    VERIFY_IS_EQUAL(e.nonZeros(), 1);
    e.insertFromSortedTriplets(none.begin(), none.end(), [](Scalar a, Scalar b) { return a + b; });
    VERIFY_IS_EQUAL(e.nonZeros(), 1);
  }

  // test setFromTriplets / insertFromTriplets
  {
    using TripletType = Triplet<Scalar, StorageIndex>;
    Index ntriplets = rows * cols;

    std::vector<TripletType> triplets;

    triplets.reserve(ntriplets);
    DenseMatrix refMat_sum = DenseMatrix::Zero(rows, cols);

    for (Index i = 0; i < ntriplets; ++i) {
      StorageIndex r = internal::random<StorageIndex>(0, StorageIndex(rows - 1));
      StorageIndex c = internal::random<StorageIndex>(0, StorageIndex(cols - 1));
      Scalar v = internal::random<Scalar>();
      triplets.push_back(TripletType(r, c, v));
      refMat_sum(r, c) += v;
    }
    triplets.emplace_back(0, 0, Scalar(0));
    triplets.emplace_back(0, 0, Scalar(2));
    refMat_sum(0, 0) += Scalar(2);

    std::vector<TripletType> moreTriplets;
    moreTriplets.reserve(ntriplets);
    DenseMatrix refMat_sum_more = refMat_sum;

    for (Index i = 0; i < ntriplets; ++i) {
      StorageIndex r = internal::random<StorageIndex>(0, StorageIndex(rows - 1));
      StorageIndex c = internal::random<StorageIndex>(0, StorageIndex(cols - 1));
      Scalar v = internal::random<Scalar>();
      moreTriplets.push_back(TripletType(r, c, v));
      refMat_sum_more(r, c) += v;
    }
    moreTriplets.emplace_back(0, 0, Scalar(0));
    moreTriplets.emplace_back(0, 0, Scalar(3));
    refMat_sum_more(0, 0) += Scalar(3);

    // setFromTriplets sorts internally by (outer, inner), so non-commutative
    // reductions (std::multiplies, "last wins") depend on sorted order.
    // Compute these references from sorted triplets to match.
    struct triplet_comp {
      inline bool operator()(const TripletType& a, const TripletType& b) {
        return SparseMatrixType::IsRowMajor ? ((a.row() != b.row()) ? (a.row() < b.row()) : (a.col() < b.col()))
                                            : ((a.col() != b.col()) ? (a.col() < b.col()) : (a.row() < b.row()));
      }
    };

    DenseMatrix refMat_prod = DenseMatrix::Zero(rows, cols);
    DenseMatrix refMat_last = DenseMatrix::Zero(rows, cols);
    // A stored zero still participates in duplicate reductions.
    Matrix<bool, Dynamic, Dynamic> visited = Matrix<bool, Dynamic, Dynamic>::Constant(rows, cols, false);
    {
      auto sorted = triplets;
      std::stable_sort(sorted.begin(), sorted.end(), triplet_comp());
      for (const auto& t : sorted) {
        if (!visited(t.row(), t.col()))
          refMat_prod(t.row(), t.col()) = t.value();
        else
          refMat_prod(t.row(), t.col()) *= t.value();
        visited(t.row(), t.col()) = true;
        refMat_last(t.row(), t.col()) = t.value();
      }
    }

    DenseMatrix refMat_prod_more = refMat_prod;
    DenseMatrix refMat_last_more = refMat_last;
    {
      auto sorted = moreTriplets;
      std::stable_sort(sorted.begin(), sorted.end(), triplet_comp());
      for (const auto& t : sorted) {
        if (!visited(t.row(), t.col()))
          refMat_prod_more(t.row(), t.col()) = t.value();
        else
          refMat_prod_more(t.row(), t.col()) *= t.value();
        visited(t.row(), t.col()) = true;
        refMat_last_more(t.row(), t.col()) = t.value();
      }
    }

    SparseMatrixType m(rows, cols);

    // test setFromTriplets / insertFromTriplets

    m.setFromTriplets(triplets.begin(), triplets.end());
    VERIFY_IS_APPROX(m, refMat_sum);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    VERIFY(m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end());
    VERIFY_IS_APPROX(m, refMat_sum_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromTriplets(triplets.begin(), triplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    VERIFY(m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromTriplets(triplets.begin(), triplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    m.setFromTriplets(triplets.begin(), triplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY(m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    // insert into an uncompressed matrix

    VectorXi reserveSizes(m.outerSize());
    for (Index i = 0; i < m.outerSize(); i++) reserveSizes[i] = internal::random<int>(1, 7);

    m.setFromTriplets(triplets.begin(), triplets.end());
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end());
    VERIFY_IS_APPROX(m, refMat_sum_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromTriplets(triplets.begin(), triplets.end(), std::multiplies<Scalar>());
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromTriplets(triplets.begin(), triplets.end(), [](Scalar, Scalar b) { return b; });
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromTriplets(moreTriplets.begin(), moreTriplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    // test setFromSortedTriplets / insertFromSortedTriplets

    // stable_sort is only necessary when the reduction functor is dependent on the order of the triplets
    // this is the case with refMat_last
    // for most cases, std::sort is sufficient and preferred

    std::stable_sort(triplets.begin(), triplets.end(), triplet_comp());
    std::stable_sort(moreTriplets.begin(), moreTriplets.end(), triplet_comp());

    m.setFromSortedTriplets(triplets.begin(), triplets.end());
    VERIFY_IS_APPROX(m, refMat_sum);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    VERIFY(m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end());
    VERIFY_IS_APPROX(m, refMat_sum_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromSortedTriplets(triplets.begin(), triplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    VERIFY(m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromSortedTriplets(triplets.begin(), triplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
    VERIFY(m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    // insert into an uncompressed matrix

    m.setFromSortedTriplets(triplets.begin(), triplets.end());
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end());
    VERIFY_IS_APPROX(m, refMat_sum_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromSortedTriplets(triplets.begin(), triplets.end(), std::multiplies<Scalar>());
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end(), std::multiplies<Scalar>());
    VERIFY_IS_APPROX(m, refMat_prod_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());

    m.setFromSortedTriplets(triplets.begin(), triplets.end(), [](Scalar, Scalar b) { return b; });
    m.reserve(reserveSizes);
    VERIFY(!m.isCompressed());
    m.insertFromSortedTriplets(moreTriplets.begin(), moreTriplets.end(), [](Scalar, Scalar b) { return b; });
    VERIFY_IS_APPROX(m, refMat_last_more);
    VERIFY_IS_EQUAL(m.innerIndicesAreSorted(), m.outerSize());
  }

  // test Map
  {
    DenseMatrix refMat2(rows, cols), refMat3(rows, cols);
    SparseMatrixType m2(rows, cols), m3(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    initSparse<Scalar>(density, refMat3, m3);
    {
      auto mapMat2 = make_map(m2);
      auto mapMat3 = make_map(m3);
      VERIFY_IS_APPROX(mapMat2 + mapMat3, refMat2 + refMat3);
      VERIFY_IS_APPROX(mapMat2 + mapMat3, refMat2 + refMat3);
    }

    Index i = internal::random<Index>(0, rows - 1);
    Index j = internal::random<Index>(0, cols - 1);
    m2.coeffRef(i, j) = 123;
    if (internal::random<bool>()) m2.makeCompressed();
    auto mapMat2 = make_map(m2);
    VERIFY_IS_EQUAL(m2.coeff(i, j), Scalar(123));
    VERIFY_IS_EQUAL(mapMat2.coeff(i, j), Scalar(123));
    mapMat2.coeffRef(i, j) = -123;
    VERIFY_IS_EQUAL(m2.coeff(i, j), Scalar(-123));
  }

  // test triangularView
  {
    DenseMatrix refMat2(rows, cols), refMat3(rows, cols);
    SparseMatrixType m2(rows, cols), m3(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    refMat3 = refMat2.template triangularView<Lower>();
    m3 = m2.template triangularView<Lower>();
    VERIFY_IS_APPROX(m3, refMat3);

    refMat3 = refMat2.template triangularView<Upper>();
    m3 = m2.template triangularView<Upper>();
    VERIFY_IS_APPROX(m3, refMat3);

    {
      refMat3 = refMat2.template triangularView<UnitUpper>();
      m3 = m2.template triangularView<UnitUpper>();
      VERIFY_IS_APPROX(m3, refMat3);

      refMat3 = refMat2.template triangularView<UnitLower>();
      m3 = m2.template triangularView<UnitLower>();
      VERIFY_IS_APPROX(m3, refMat3);
    }

    refMat3 = refMat2.template triangularView<StrictlyUpper>();
    m3 = m2.template triangularView<StrictlyUpper>();
    VERIFY_IS_APPROX(m3, refMat3);

    refMat3 = refMat2.template triangularView<StrictlyLower>();
    m3 = m2.template triangularView<StrictlyLower>();
    VERIFY_IS_APPROX(m3, refMat3);

    // check sparse-triangular to dense
    refMat3 = m2.template triangularView<StrictlyUpper>();
    VERIFY_IS_APPROX(refMat3, DenseMatrix(refMat2.template triangularView<StrictlyUpper>()));

    // check sparse triangular view iteration-based evaluation
    m2.setZero();
    VERIFY_IS_CWISE_EQUAL(m2.template triangularView<UnitLower>().toDense(), DenseMatrix::Identity(rows, cols));
    VERIFY_IS_CWISE_EQUAL(m2.template triangularView<UnitUpper>().toDense(), DenseMatrix::Identity(rows, cols));
  }

  // test selfadjointView
  if (!SparseMatrixType::IsRowMajor) {
    DenseMatrix refMat2(rows, rows), refMat3(rows, rows);
    SparseMatrixType m2(rows, rows), m3(rows, rows);
    initSparse<Scalar>(density, refMat2, m2);
    refMat3 = refMat2.template selfadjointView<Lower>();
    m3 = m2.template selfadjointView<Lower>();
    VERIFY_IS_APPROX(m3, refMat3);

    refMat3 += refMat2.template selfadjointView<Lower>();
    m3 += m2.template selfadjointView<Lower>();
    VERIFY_IS_APPROX(m3, refMat3);

    refMat3 -= refMat2.template selfadjointView<Lower>();
    m3 -= m2.template selfadjointView<Lower>();
    VERIFY_IS_APPROX(m3, refMat3);

    Scalar s2 = internal::random<Scalar>();
    refMat3 = DenseMatrix(refMat2.template selfadjointView<Upper>());
    refMat3 *= s2;
    SparseMatrixType m4 = s2 * m2.template selfadjointView<Upper>();
    VERIFY_IS_APPROX(m4, refMat3);
    refMat3 = DenseMatrix(refMat2.template selfadjointView<Upper>());
    refMat3 *= s2;
    m4 = m2.template selfadjointView<Upper>() * s2;
    VERIFY_IS_APPROX(m4, refMat3);
    refMat3 = DenseMatrix(refMat2.template selfadjointView<Lower>());
    refMat3 *= s2;
    m4 = s2 * m2.template selfadjointView<Lower>();
    VERIFY_IS_APPROX(m4, refMat3);
    refMat3 = DenseMatrix(refMat2.template selfadjointView<Lower>());
    refMat3 *= s2;
    m4 = m2.template selfadjointView<Lower>() * s2;
    VERIFY_IS_APPROX(m4, refMat3);

    // selfadjointView only works for square matrices:
    SparseMatrixType m5(rows, rows + 1);
    VERIFY_RAISES_ASSERT(m5.template selfadjointView<Lower>());
    VERIFY_RAISES_ASSERT(m5.template selfadjointView<Upper>());
  }

  // test sparseView
  {
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, rows);
    SparseMatrixType m2(rows, rows);
    initSparse<Scalar>(density, refMat2, m2);
    VERIFY_IS_APPROX(m2.eval(), refMat2.sparseView().eval());

    // sparse view on expressions:
    VERIFY_IS_APPROX((s1 * m2).eval(), (s1 * refMat2).sparseView().eval());
    VERIFY_IS_APPROX((m2 + m2).eval(), (refMat2 + refMat2).sparseView().eval());
    VERIFY_IS_APPROX((m2 * m2).eval(), (refMat2.lazyProduct(refMat2)).sparseView().eval());
    VERIFY_IS_APPROX((m2 * m2).eval(), (refMat2 * refMat2).sparseView().eval());
  }

  // test diagonal
  {
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, cols);
    SparseMatrixType m2(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    VERIFY_IS_APPROX(m2.diagonal(), refMat2.diagonal().eval());
    DenseVector d = m2.diagonal();
    VERIFY_IS_APPROX(d, refMat2.diagonal().eval());
    d = m2.diagonal().array();
    VERIFY_IS_APPROX(d, refMat2.diagonal().eval());
    VERIFY_IS_APPROX(const_cast<const SparseMatrixType&>(m2).diagonal(), refMat2.diagonal().eval());

    initSparse<Scalar>(density, refMat2, m2, ForceNonZeroDiag);
    m2.diagonal() += refMat2.diagonal();
    refMat2.diagonal() += refMat2.diagonal();
    VERIFY_IS_APPROX(m2, refMat2);

    // traits<Transpose<D>> and traits<CwiseUnaryView<Op, D>> derive from traits<D> for D = Diagonal<SparseMatrix>.
    VERIFY_IS_APPROX(m2.diagonal().real(), refMat2.diagonal().real().eval());
    VERIFY_IS_APPROX(m2.diagonal().transpose(), refMat2.diagonal().transpose().eval());
    m2.diagonal().real() *= RealScalar(2);
    refMat2.diagonal().real() *= RealScalar(2);
    VERIFY_IS_APPROX(m2, refMat2);
  }

  // test diagonal to sparse
  {
    DenseVector d = DenseVector::Random(rows);
    DenseMatrix refMat2 = d.asDiagonal();
    SparseMatrixType m2;
    m2 = d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);
    SparseMatrixType m3(d.asDiagonal());
    VERIFY_IS_APPROX(m3, refMat2);
    refMat2 += d.asDiagonal();
    m2 += d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);
    m2.setZero();
    m2 += d.asDiagonal();
    refMat2.setZero();
    refMat2 += d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);
    m2.setZero();
    m2 -= d.asDiagonal();
    refMat2.setZero();
    refMat2 -= d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);

    initSparse<Scalar>(density, refMat2, m2);
    m2.makeCompressed();
    m2 += d.asDiagonal();
    refMat2 += d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);

    initSparse<Scalar>(density, refMat2, m2);
    m2.makeCompressed();
    VectorXi res(rows);
    setRandomInRange(res, 0, 3);
    m2.reserve(res);
    m2 -= d.asDiagonal();
    refMat2 -= d.asDiagonal();
    VERIFY_IS_APPROX(m2, refMat2);

    // zero-length diagonal
    d = DenseVector(0);
    SparseMatrixType m4(d.asDiagonal());
  }

  // test conservative resize
  {
    std::vector<std::pair<StorageIndex, StorageIndex>> inc;
    if (rows > 3 && cols > 2) inc.push_back(std::pair<StorageIndex, StorageIndex>(-3, -2));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(0, 0));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(3, 2));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(3, 0));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(0, 3));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(0, -1));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(-1, 0));
    inc.push_back(std::pair<StorageIndex, StorageIndex>(-1, -1));

    for (size_t i = 0; i < inc.size(); i++) {
      StorageIndex incRows = inc[i].first;
      StorageIndex incCols = inc[i].second;
      SparseMatrixType m1(rows, cols);
      DenseMatrix refMat1 = DenseMatrix::Zero(rows, cols);
      initSparse<Scalar>(density, refMat1, m1);

      SparseMatrixType m2 = m1;
      m2.makeCompressed();

      // The inner indices need not be sorted: m3 is compressed and m4 is not, both in descending order.
      SparseMatrixType m3 = m2;
      m3.template sortInnerIndices<std::greater<>>();
      SparseMatrixType m4 = m3;
      m4.uncompress();

      m1.conservativeResize(rows + incRows, cols + incCols);
      m2.conservativeResize(rows + incRows, cols + incCols);
      m3.conservativeResize(rows + incRows, cols + incCols);
      m4.conservativeResize(rows + incRows, cols + incCols);
      refMat1.conservativeResize(rows + incRows, cols + incCols);
      if (incRows > 0) refMat1.bottomRows(incRows).setZero();
      if (incCols > 0) refMat1.rightCols(incCols).setZero();

      VERIFY_IS_APPROX(m1, refMat1);
      VERIFY_IS_APPROX(m2, refMat1);
      for (SparseMatrixType* m : {&m3, &m4}) {
        for (Index j = 0; j < m->outerSize(); ++j)
          for (typename SparseMatrixType::InnerIterator it(*m, j); it; ++it) VERIFY(it.index() < m->innerSize());
        m->sortInnerIndices();
        VERIFY_IS_APPROX(*m, refMat1);
      }

      // Insert new values
      if (incRows > 0) m1.insert(m1.rows() - 1, 0) = refMat1(refMat1.rows() - 1, 0) = 1;
      if (incCols > 0) m1.insert(0, m1.cols() - 1) = refMat1(0, refMat1.cols() - 1) = 1;

      VERIFY_IS_APPROX(m1, refMat1);
    }
  }

  // test resize / conservativeResize with Eigen::NoChange (bug #656)
  {
    SparseMatrixType m1(rows, cols);
    DenseMatrix refMat1 = DenseMatrix::Zero(rows, cols);
    initSparse<Scalar>(density, refMat1, m1);

    SparseMatrixType m2 = m1;

    m1.conservativeResize(NoChange, cols + 2);
    refMat1.conservativeResize(NoChange, cols + 2);
    refMat1.rightCols(2).setZero();
    VERIFY_IS_APPROX(m1, refMat1);

    m1.conservativeResize(rows + 1, NoChange);
    refMat1.conservativeResize(rows + 1, NoChange);
    refMat1.bottomRows(1).setZero();
    VERIFY_IS_APPROX(m1, refMat1);

    m2.resize(NoChange, cols + 4);
    VERIFY(m2.rows() == rows && m2.cols() == cols + 4);
    VERIFY(m2.nonZeros() == 0);

    m2.resize(rows + 2, NoChange);
    VERIFY(m2.rows() == rows + 2 && m2.cols() == cols + 4);

    SparseVector<Scalar, ColMajor, StorageIndex> v(rows);
    v.resize(NoChange, 1);
    VERIFY(v.size() == rows);
    v.resize(rows + 3, NoChange);
    VERIFY(v.size() == rows + 3);
  }

  // test Identity matrix
  {
    DenseMatrix refMat1 = DenseMatrix::Identity(rows, rows);
    SparseMatrixType m1(rows, rows);
    m1.setIdentity();
    VERIFY_IS_APPROX(m1, refMat1);
    for (int k = 0; k < rows * rows / 4; ++k) {
      Index i = internal::random<Index>(0, rows - 1);
      Index j = internal::random<Index>(0, rows - 1);
      Scalar v = internal::random<Scalar>();
      m1.coeffRef(i, j) = v;
      refMat1.coeffRef(i, j) = v;
      VERIFY_IS_APPROX(m1, refMat1);
      if (internal::random<Index>(0, 10) < 2) m1.makeCompressed();
    }
    m1.setIdentity();
    refMat1.setIdentity();
    VERIFY_IS_APPROX(m1, refMat1);
  }

  // test array/vector of InnerIterator
  {
    using IteratorType = typename SparseMatrixType::InnerIterator;

    DenseMatrix refMat2 = DenseMatrix::Zero(rows, cols);
    SparseMatrixType m2(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    IteratorType static_array[2];
    static_array[0] = IteratorType(m2, 0);
    static_array[1] = IteratorType(m2, m2.outerSize() - 1);
    VERIFY(static_array[0] || m2.innerVector(static_array[0].outer()).nonZeros() == 0);
    VERIFY(static_array[1] || m2.innerVector(static_array[1].outer()).nonZeros() == 0);
    if (static_array[0] && static_array[1]) {
      ++(static_array[1]);
      static_array[1] = IteratorType(m2, 0);
      VERIFY(static_array[1]);
      VERIFY(static_array[1].index() == static_array[0].index());
      VERIFY(static_array[1].outer() == static_array[0].outer());
      VERIFY(static_array[1].value() == static_array[0].value());
    }

    std::vector<IteratorType> iters(2);
    iters[0] = IteratorType(m2, 0);
    iters[1] = IteratorType(m2, m2.outerSize() - 1);
  }

  // test InnerIterator equality (bug #1192)
  {
    using IteratorType = typename SparseMatrixType::InnerIterator;
    SparseMatrixType m2(rows, cols);
    DenseMatrix refMat2 = DenseMatrix::Zero(rows, cols);
    initSparse<Scalar>(density, refMat2, m2);
    Index outer_with_two = -1;
    for (Index o = 0; o < m2.outerSize(); ++o)
      if (m2.innerVector(o).nonZeros() >= 2) {
        outer_with_two = o;
        break;
      }
    if (outer_with_two >= 0) {
      IteratorType a(m2, outer_with_two), b(m2, outer_with_two);
      VERIFY(a == b);
      ++b;
      VERIFY(a != b);
      VERIFY(!(a == b));
      ++a;
      VERIFY(a == b);
      while (a) ++a;
      while (b) ++b;
      VERIFY(a == b);
    }
  }

  // test reserve with empty rows/columns
  {
    SparseMatrixType m1(0, cols);
    m1.reserve(ArrayXi::Constant(m1.outerSize(), 1));
    SparseMatrixType m2(rows, 0);
    m2.reserve(ArrayXi::Constant(m2.outerSize(), 1));
  }

  // test move
  {
    using TransposedType = SparseMatrix<Scalar, SparseMatrixType::IsRowMajor ? ColMajor : RowMajor,
                                        typename SparseMatrixType::StorageIndex>;
    DenseMatrix refMat1 = DenseMatrix::Random(rows, cols);
    SparseMatrixType m1(rows, cols);
    initSparse<Scalar>(density, refMat1, m1);
    // test move ctor
    SparseMatrixType m2(std::move(m1));
    VERIFY_IS_APPROX(m2, refMat1);
    // test move assignment
    m1 = std::move(m2);
    VERIFY_IS_APPROX(m1, refMat1);
    // test move ctor (SparseMatrixBase)
    TransposedType m3(std::move(m1.transpose()));
    VERIFY_IS_APPROX(m3, refMat1.transpose());
    // test move assignment (SparseMatrixBase)
    m2 = std::move(m3.transpose());
    VERIFY_IS_APPROX(m2, refMat1);
  }
}

template <typename SparseMatrixType>
void big_sparse_triplet(Index rows, Index cols, double density) {
  using StorageIndex = typename SparseMatrixType::StorageIndex;
  using Scalar = typename SparseMatrixType::Scalar;
  using TripletType = Triplet<Scalar, Index>;
  std::vector<TripletType> triplets;
  double nelements = density * static_cast<double>(rows * cols);
  VERIFY(nelements >= 0 && nelements < static_cast<double>(NumTraits<StorageIndex>::highest()));
  Index ntriplets = Index(nelements);
  triplets.reserve(ntriplets);
  Scalar sum = Scalar(0);
  for (Index i = 0; i < ntriplets; ++i) {
    Index r = internal::random<Index>(0, rows - 1);
    Index c = internal::random<Index>(0, cols - 1);
    // use positive values to prevent numerical cancellation errors in sum
    Scalar v = numext::abs(internal::random<Scalar>());
    triplets.push_back(TripletType(r, c, v));
    sum += v;
  }
  SparseMatrixType m(rows, cols);
  m.setFromTriplets(triplets.begin(), triplets.end());
  VERIFY(m.nonZeros() <= ntriplets);
  VERIFY_IS_APPROX(sum, m.sum());
}

// Regression test: SparseMatrixBase::operator-=(const EigenBase&) must subtract, not overwrite.
// SparseSelfAdjointView inherits EigenBase (not SparseMatrixBase), so it exercises this overload.
template <int>
void sparse_sub_assign_eigenbase() {
  Index n = 10;
  SparseMatrix<double> A(n, n), B(n, n);
  A.setIdentity();
  B.setIdentity();
  B *= 3.0;

  // Make B symmetric so selfadjointView is valid
  MatrixXd refA = MatrixXd(A);
  MatrixXd refB = MatrixXd(B);

  // operator-= going through the EigenBase<OtherDerived> overload
  A -= B.selfadjointView<Lower>();
  refA -= refB.selfadjointView<Lower>();
  VERIFY_IS_APPROX(MatrixXd(A), refA);

  // Also test operator+= for symmetry
  A += B.selfadjointView<Lower>();
  refA += refB.selfadjointView<Lower>();
  VERIFY_IS_APPROX(MatrixXd(A), refA);
}

// Regression test: assigning a diagonal matrix whose scalar type differs from the destination's overwrites the
// destination as a same-scalar one does. The stored coefficients off the diagonal are dropped and the destination is
// resized.
template <int Options>
void sparse_assign_diagonal_other_scalar() {
  using Complex = std::complex<double>;
  using SparseType = SparseMatrix<Complex, Options>;
  const Index n = 7;
  const VectorXd d = VectorXd::Random(n);
  const MatrixXcd ref = d.cast<Complex>().asDiagonal();

  SparseType full = MatrixXcd::Ones(n, n).sparseView();
  VERIFY_IS_EQUAL(full.nonZeros(), n * n);
  full = d.asDiagonal();
  VERIFY_IS_EQUAL(full.nonZeros(), n);
  VERIFY_IS_APPROX(MatrixXcd(full), ref);

  SparseType resized(n - 3, n + 2);
  resized = d.asDiagonal();
  VERIFY_IS_EQUAL(resized.rows(), n);
  VERIFY_IS_EQUAL(resized.cols(), n);
  VERIFY_IS_EQUAL(resized.nonZeros(), n);
  VERIFY_IS_APPROX(MatrixXcd(resized), ref);

  const SparseType constructed(d.asDiagonal());
  VERIFY_IS_EQUAL(constructed.nonZeros(), n);
  VERIFY_IS_APPROX(MatrixXcd(constructed), ref);

  // Compound assignment keeps the other stored coefficients.
  full = MatrixXcd::Ones(n, n).sparseView();
  full += d.asDiagonal();
  VERIFY_IS_EQUAL(full.nonZeros(), n * n);
  VERIFY_IS_APPROX(MatrixXcd(full), MatrixXcd(MatrixXcd::Ones(n, n) + ref));
  full = MatrixXcd::Ones(n, n).sparseView();
  full -= d.asDiagonal();
  VERIFY_IS_EQUAL(full.nonZeros(), n * n);
  VERIFY_IS_APPROX(MatrixXcd(full), MatrixXcd(MatrixXcd::Ones(n, n) - ref));

  // A compound assignment requires a square destination of matching size.
  SparseType rectangular(n - 1, n);
  VERIFY_RAISES_ASSERT(rectangular += d.asDiagonal());
  VERIFY_RAISES_ASSERT(rectangular -= d.asDiagonal());
}

// Regression test: the diagonal being assigned may be read from the destination itself, so the destination must not be
// cleared before the diagonal is read.
template <int Options>
void sparse_assign_diagonal_aliased() {
  using Complex = std::complex<double>;
  using SparseType = SparseMatrix<Complex, Options>;
  for (const Index rows : {Index(6), Index(4), Index(9)}) {
    const Index cols = 6;
    const Index n = (std::min)(rows, cols);
    const MatrixXcd dense = MatrixXcd::Random(rows, cols);
    const VectorXcd diag = dense.diagonal();
    const MatrixXcd refDiag = diag.asDiagonal();
    const MatrixXcd refReal = MatrixXcd(diag.real().cast<Complex>().asDiagonal());
    for (int compressed = 0; compressed < 2; ++compressed) {
      SparseType A = dense.sparseView();
      if (!compressed) A.uncompress();

      // Same scalar type.
      A = A.diagonal().asDiagonal();
      VERIFY_IS_EQUAL(A.rows(), n);
      VERIFY_IS_EQUAL(A.cols(), n);
      VERIFY_IS_EQUAL(A.nonZeros(), n);
      VERIFY_IS_APPROX(MatrixXcd(A), refDiag);

      // Real diagonal of a complex matrix.
      A = dense.sparseView();
      if (!compressed) A.uncompress();
      A = A.diagonal().real().asDiagonal();
      VERIFY_IS_EQUAL(A.rows(), n);
      VERIFY_IS_EQUAL(A.cols(), n);
      VERIFY_IS_EQUAL(A.nonZeros(), n);
      VERIFY_IS_APPROX(MatrixXcd(A), refReal);

      // Compound assignment reads the diagonal entry before it writes it.
      if (rows == cols) {
        A = dense.sparseView();
        if (!compressed) A.uncompress();
        A += A.diagonal().asDiagonal();
        MatrixXcd refSum = dense;
        refSum.diagonal() *= 2.0;
        VERIFY_IS_APPROX(MatrixXcd(A), refSum);
      }
    }
  }
}

// Regression test: a diagonal read from the destination is read in full before any entry of the destination changes,
// also when the destination stores no coefficients and when diagonal entries must be inserted.
template <int Options>
void sparse_assign_diagonal_aliased_missing() {
  using SparseType = SparseMatrix<double, Options>;

  // An empty destination: the reversed diagonal must not see the entries written first.
  SparseType empty(4, 4);
  empty = (empty.diagonal().reverse().array() + 1.0).matrix().asDiagonal();
  VERIFY_IS_EQUAL(MatrixXd(empty), MatrixXd(MatrixXd::Identity(4, 4)));
  empty = SparseType(4, 4);
  empty += (empty.diagonal().reverse().array() + 1.0).matrix().asDiagonal();
  VERIFY_IS_EQUAL(MatrixXd(empty), MatrixXd(MatrixXd::Identity(4, 4)));

  // Inserting a missing diagonal entry moves the entries after it; the diagonal must not be read from the old slots.
  MatrixXd single = MatrixXd::Zero(3, 3);
  single(2, 0) = 3;
  SparseType A = single.sparseView();
  A += A.diagonal().asDiagonal();
  VERIFY_IS_EQUAL(MatrixXd(A), single);
  A = single.sparseView();
  A -= A.diagonal().asDiagonal();
  VERIFY_IS_EQUAL(MatrixXd(A), single);

  for (int repeat = 0; repeat < 20; ++repeat) {
    const Index n = internal::random<Index>(2, 12);
    MatrixXd dense = MatrixXd::Random(n, n);
    dense = (dense.array().abs() < 0.5).select(MatrixXd::Zero(n, n), dense);
    for (Index i = 0; i < n; i += 2) dense(i, i) = 0;
    for (int compressed = 0; compressed < 2; ++compressed) {
      for (int reverse = 0; reverse < 2; ++reverse) {
        const VectorXd diag = reverse ? VectorXd(dense.diagonal().reverse()) : VectorXd(dense.diagonal());
        for (int op = 0; op < 3; ++op) {
          A = dense.sparseView();
          if (!compressed) {
            A.uncompress();
            // Spare room in some inner vectors only, so that some insertions move entries and some do not.
            VectorXi room(n);
            for (Index k = 0; k < n; ++k) room(k) = internal::random<int>(0, 1);
            A.reserve(room);
          }
          MatrixXd ref = dense;
          if (op == 0) {
            ref = diag.asDiagonal();
            if (reverse)
              A = A.diagonal().reverse().asDiagonal();
            else
              A = A.diagonal().asDiagonal();
          } else if (op == 1) {
            ref.diagonal() += diag;
            if (reverse)
              A += A.diagonal().reverse().asDiagonal();
            else
              A += A.diagonal().asDiagonal();
          } else {
            ref.diagonal() -= diag;
            if (reverse)
              A -= A.diagonal().reverse().asDiagonal();
            else
              A -= A.diagonal().asDiagonal();
          }
          VERIFY_IS_EQUAL(MatrixXd(A), ref);
        }
      }
    }
  }
}

// Whether ei_declare_aligned_stack_constructed_variable puts a buffer of `bytes` on the stack rather than the heap.
inline bool stack_holds(std::size_t bytes) {
#if defined(EIGEN_ALLOCA) && !defined(EIGEN_NO_ALLOCA)
  return bytes <= std::size_t(EIGEN_STACK_ALLOCATION_LIMIT);
#else
  EIGEN_UNUSED_VARIABLE(bytes);
  return false;
#endif
}

// Assigning a diagonal to a sparse matrix that already has room for it does not allocate. An overwrite needs no
// scratch. += and -= insert through a workspace of n indices, and a diagonal that is copied first takes n scalars:
// those are checked only where the stack holds them, and the results are checked everywhere.
template <int Options>
void sparse_assign_diagonal_no_malloc() {
  using SparseType = SparseMatrix<double, Options>;
  using StorageIndex = typename SparseType::StorageIndex;
  const auto scratchOnStack = [](Index n, bool copied) {
    return stack_holds(std::size_t(n) * sizeof(StorageIndex)) &&
           (!copied || stack_holds(std::size_t(n) * sizeof(double)));
  };
  const bool inPlaceScratch = scratchOnStack(4, false), copyScratch = scratchOnStack(4, true);
  const Vector4d fixed(1, 2, 3, 4);
  const VectorXd dynamic = fixed;
  SparseType A(4, 4);
  A.setIdentity();
  internal::set_is_malloc_allowed(false);
  A = fixed.asDiagonal();
  internal::set_is_malloc_allowed(!inPlaceScratch);
  A += fixed.asDiagonal();
  A -= (0.5 * fixed).asDiagonal();
  internal::set_is_malloc_allowed(false);
  A = dynamic.asDiagonal();
  internal::set_is_malloc_allowed(!inPlaceScratch);
  A += dynamic.asDiagonal();
  A -= DiagonalMatrix<double, 4>(fixed);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_EQUAL(MatrixXd(A), MatrixXd(fixed.asDiagonal()));

  // A scaled or strided view of dense storage disjoint from A is read in place, at any size.
  const MatrixXd dense = MatrixXd::Random(4, 6);
  internal::set_is_malloc_allowed(false);
  A = (2.0 * dynamic).asDiagonal();
  internal::set_is_malloc_allowed(!inPlaceScratch);
  A += dense.col(1).asDiagonal();
  A -= (dense.row(2).head(4) * 3.0).asDiagonal();
  A += dense.leftCols(4).diagonal().asDiagonal();
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(MatrixXd(A), MatrixXd((2.0 * dynamic + dense.col(1) - 3.0 * dense.row(2).head(4).transpose() +
                                          dense.leftCols(4).diagonal())
                                             .asDiagonal()));
  const Index large = 20000;
  const VectorXd x = VectorXd::Random(large);
  SparseType B(large, large);
  B.setIdentity();
  internal::set_is_malloc_allowed(!scratchOnStack(large, false));
  B += (2.0 * x).asDiagonal();
  B -= x.asDiagonal();
  internal::set_is_malloc_allowed(false);
  B = (-x).asDiagonal();
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_EQUAL(B.nonZeros(), large);
  VERIFY_IS_EQUAL(VectorXd(B.diagonal()), VectorXd(-x));

  // Any other expression, A's own diagonal included, is copied to the stack below EIGEN_STACK_ALLOCATION_LIMIT.
  internal::set_is_malloc_allowed(!copyScratch);
  A = (dynamic + dynamic).asDiagonal();
  A += A.diagonal().reverse().asDiagonal();
  A -= dynamic.cwiseAbs().asDiagonal();
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_APPROX(MatrixXd(A), MatrixXd((2.0 * dynamic + 2.0 * dynamic.reverse() - dynamic.cwiseAbs()).asDiagonal()));
}

// Regression test: a direct-access view of the destination's own arrays is copied before the destination changes.
template <int Options>
void sparse_assign_diagonal_aliased_map() {
  using SparseType = SparseMatrix<double, Options>;
  for (int repeat = 0; repeat < 20; ++repeat) {
    const Index n = internal::random<Index>(2, 12);
    MatrixXd dense = MatrixXd::Random(n, n);
    dense = (dense.array().abs() < 0.3).select(MatrixXd::Zero(n, n), dense);
    for (Index i = 0; i < n; i += 2) dense(i, i) = 0;
    dense.col(n - 1).setOnes();
    dense.row(n - 1).setOnes();
    for (int compressed = 0; compressed < 2; ++compressed) {
      for (int op = 0; op < 3; ++op) {
        SparseType A = dense.sparseView();
        if (!compressed) A.uncompress();
        VERIFY(A.nonZeros() >= 2 * n - 1);
        const Map<const VectorXd> values(A.valuePtr(), n);
        const Map<const VectorXd, 0, InnerStride<2>> strided(A.valuePtr(), n);
        const VectorXd v = values, s = strided;
        MatrixXd ref = dense;
        if (op == 0) {
          A = values.asDiagonal();
          ref = v.asDiagonal();
        } else if (op == 1) {
          A += (2.0 * strided).asDiagonal();
          ref.diagonal() += 2.0 * s;
        } else {
          A -= values.asDiagonal();
          ref.diagonal() -= v;
        }
        VERIFY_IS_EQUAL(MatrixXd(A), ref);
      }
    }
  }

  // The index arrays are checked too.
  using IntSparse = SparseMatrix<int, Options>;
  const Index n = 5;
  MatrixXi dense = MatrixXi::Zero(n, n);
  dense.col(0).setOnes();
  dense.row(0).setOnes();
  IntSparse B = dense.sparseView();
  const VectorXi outer = Map<const VectorXi>(B.outerIndexPtr(), n);
  B = Map<const VectorXi>(B.outerIndexPtr(), n).asDiagonal();
  VERIFY_IS_EQUAL(MatrixXi(B), MatrixXi(outer.asDiagonal()));
}

// Regression test: the source of a selfadjoint view assignment may refer to the destination or to a block of it, so
// the destination must not be cleared and refilled while the source is read.
template <typename Scalar, int Options>
void sparse_assign_aliased_selfadjoint_view() {
  using SparseMatrixType = SparseMatrix<Scalar, Options>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  const Index size = internal::random<Index>(2, 50), trailing = internal::random<Index>(1, size);
  DenseMatrix refA(size, size), refS(size, size), refSum, refLo, refUp;
  SparseMatrixType A(size, size), S(size, size), K;
  initSparse<Scalar>(0.3, refA, A);
  initSparse<Scalar>(0.3, refS, S);
  refSum = refA + refS;
  refLo = refSum.template selfadjointView<Lower>();
  refUp = refSum.template selfadjointView<Upper>();
  PermutationMatrix<Dynamic, Dynamic, typename SparseMatrixType::StorageIndex> P;
  randomPermutationVector(P.indices(), size);

  // SparseMatrix = SparseSelfAdjointView
  K = A;
  K = K.template selfadjointView<Lower>();
  VERIFY_IS_APPROX(K, DenseMatrix(refA.template selfadjointView<Lower>()));

  K = A;
  K.uncompress();
  K = K.template selfadjointView<Upper>();
  VERIFY_IS_APPROX(K, DenseMatrix(refA.template selfadjointView<Upper>()));

  K = A;
  K = (K + S).template selfadjointView<Lower>();
  VERIFY_IS_APPROX(K, refLo);

  K = A;
  K = (K + S).template selfadjointView<Upper>();
  VERIFY_IS_APPROX(K, refUp);

  K = A;
  K = K.bottomRightCorner(trailing, trailing).template selfadjointView<Lower>();
  VERIFY_IS_APPROX(K, DenseMatrix(refA.bottomRightCorner(trailing, trailing).template selfadjointView<Lower>()));

  // SparseSelfAdjointView = SparseSelfAdjointView, with and without a permutation
  K = A;
  K.template selfadjointView<Lower>() = K.template selfadjointView<Lower>();
  VERIFY_IS_APPROX(K, DenseMatrix(refA.template triangularView<Lower>()));

  K = A;
  K.template selfadjointView<Upper>() = (K + S).template selfadjointView<Lower>();
  VERIFY_IS_APPROX(K, DenseMatrix(refLo.template triangularView<Upper>()));

  K = A;
  K.template selfadjointView<Lower>() = (K + S).template selfadjointView<Upper>().twistedBy(P);
  VERIFY_IS_APPROX(K, DenseMatrix(((P * refUp) * P.inverse()).eval().template triangularView<Lower>()));
}

// Regression test: assigning one of the iterators that sortInnerIndices() passes to std::sort must rebind it. It must
// not write to the entry at the start of the arrays, which belongs to an inner vector another thread may be sorting.
template <int>
void compressed_storage_iterator_assignment() {
  using Iterator = internal::CompressedStorageIterator<double, int>;
  int indices1[] = {3, 1}, indices2[] = {7, 5};
  double values1[] = {30, 10}, values2[] = {70, 50};
  Iterator it(0, indices1, values1);
  it = Iterator(1, indices2, values2);
  VERIFY_IS_EQUAL(indices1[0], 3);
  VERIFY_IS_EQUAL(values1[0], 30.0);
  VERIFY_IS_EQUAL((*it).key(), 5);
  VERIFY_IS_EQUAL((*it).value(), 50.0);
}

// resize(size, factor) reserves size + factor * size, capped at sparse_max_stored_entries(). A factor <= 0 or NaN
// reserves no spare, and a spare beyond the range of Index is capped instead of converted.
template <int>
void compressed_storage_resize_factor() {
  using Storage = internal::CompressedStorage<double, signed char>;
  const Index highest = NumTraits<signed char>::highest();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const struct {
    Index size;
    double factor;
    Index allocated;
  } cases[] = {{10, -0.5, 10},      {10, 0.0, 10},       {10, nan, 10},      {10, 1.0, 20},
               {100, 1.0, highest}, {10, 1e30, highest}, {10, inf, highest}, {highest, 1.0, highest}};
  for (const auto& c : cases) {
    Storage storage;
    storage.resize(c.size, c.factor);
    VERIFY_IS_EQUAL(storage.size(), c.size);
    VERIFY_IS_EQUAL(storage.allocatedSize(), c.allocated);
  }
}

template <typename Pattern, typename SparseMatrixType>
void verify_sparsity_pattern_ref_matches(const Pattern& pattern, const SparseMatrixType& expected) {
  VERIFY_IS_EQUAL(pattern.outerSize, expected.cols());
  VERIFY_IS_EQUAL(pattern.innerSize, expected.rows());

  Index pattern_nonzeros = 0;
  for (Index j = 0; j < pattern.outerSize; ++j) {
    const Index nz = pattern.nonZeros(j);
    pattern_nonzeros += nz;
    for (Index k = pattern.outer[j], end = k + nz; k < end; ++k) {
      VERIFY(expected.coeff(pattern.inner[k], j) != typename SparseMatrixType::Scalar(0));
    }
  }
  VERIFY_IS_EQUAL(pattern_nonzeros, expected.nonZeros());
}

template <int>
void sparsity_pattern_ref_sparse_expressions() {
  using Scalar = std::complex<double>;
  using SparseMatrixType = SparseMatrix<Scalar, ColMajor, int>;
  using RealSparseMatrixType = SparseMatrix<double, ColMajor, int>;
  using RowMajorSparseMatrixType = SparseMatrix<double, RowMajor, int>;
  using VectorI = Matrix<int, Dynamic, 1>;

  SparseMatrixType a(3, 3);
  std::vector<Triplet<Scalar, int>> triplets;
  triplets.emplace_back(0, 0, Scalar(1.0, 1.0));
  triplets.emplace_back(1, 0, Scalar(2.0, -1.0));
  triplets.emplace_back(2, 1, Scalar(3.0, 2.0));
  triplets.emplace_back(2, 2, Scalar(4.0, -3.0));
  a.setFromTriplets(triplets.begin(), triplets.end());

  PermutationMatrix<Dynamic, Dynamic, int> p(3);
  p.indices() << 1, 2, 0;

  VectorI outer, inner;
  SparseMatrixType permuted = p * a;
  const internal::SparsityPatternRef<int> permuted_pattern = internal::make_col_major_pattern_ref(p * a, outer, inner);
  verify_sparsity_pattern_ref_matches(permuted_pattern, permuted);

  RealSparseMatrixType real_part = a.real();
  const internal::SparsityPatternRef<int> real_pattern = internal::make_col_major_pattern_ref(a.real(), outer, inner);
  verify_sparsity_pattern_ref_matches(real_pattern, real_part);

  RowMajorSparseMatrixType row_major = real_part;
  const internal::SparsityPatternRef<int> row_major_pattern =
      internal::make_col_major_pattern_ref(row_major, outer, inner);
  verify_sparsity_pattern_ref_matches(row_major_pattern, real_part);
}

// Verify that two compressed column-major sparse matrices have the same
// sparsity pattern (rows, cols, and per-column inner indices).
template <typename SparseA, typename SparseB>
void verify_same_pattern(const SparseA& got, const SparseB& expected) {
  VERIFY_IS_EQUAL(got.rows(), expected.rows());
  VERIFY_IS_EQUAL(got.cols(), expected.cols());
  for (Index j = 0; j < expected.cols(); ++j) {
    std::vector<Index> got_rows, expected_rows;
    for (typename SparseA::InnerIterator it(got, j); it; ++it) got_rows.push_back(it.row());
    for (typename SparseB::InnerIterator it(expected, j); it; ++it) expected_rows.push_back(it.row());
    std::sort(got_rows.begin(), got_rows.end());
    std::sort(expected_rows.begin(), expected_rows.end());
    VERIFY_IS_EQUAL(Index(got_rows.size()), Index(expected_rows.size()));
    for (size_t k = 0; k < got_rows.size(); ++k) VERIFY_IS_EQUAL(got_rows[k], expected_rows[k]);
  }
}

template <int>
void materialize_at_plus_a_pattern_basic() {
  using SparseMatrixType = SparseMatrix<double, ColMajor, int>;
  using PatternMatrixType = SparseMatrix<signed char, ColMajor, int>;
  using VectorI = Matrix<int, Dynamic, 1>;

  // Asymmetric pattern: (0,0), (1,0), (2,1), (0,2), (2,2). Its A^T+A pattern
  // adds (0,1), (1,2), (2,0).
  SparseMatrixType a(3, 3);
  std::vector<Triplet<double, int>> triplets;
  triplets.emplace_back(0, 0, 1.0);
  triplets.emplace_back(1, 0, 2.0);
  triplets.emplace_back(2, 1, 3.0);
  triplets.emplace_back(0, 2, 4.0);
  triplets.emplace_back(2, 2, 5.0);
  a.setFromTriplets(triplets.begin(), triplets.end());

  VectorI outer, inner;
  internal::SparsityPatternRef<int> pat = internal::make_col_major_pattern_ref(a, outer, inner);

  PatternMatrixType got;
  internal::materialize_at_plus_a_pattern(pat, got);

  // Reference: pattern of (a + a.transpose()), keeping structural nonzeros.
  SparseMatrixType expected = a + SparseMatrixType(a.transpose());
  verify_same_pattern(got, expected);
  // Output values must be the placeholder sentinel.
  const signed char one = 1;
  for (Index j = 0; j < got.cols(); ++j) {
    for (PatternMatrixType::InnerIterator it(got, j); it; ++it) {
      VERIFY_IS_EQUAL(it.value(), one);
    }
  }
}

template <int>
void materialize_at_plus_a_pattern_random() {
  using SparseMatrixType = SparseMatrix<double, ColMajor, int>;
  using PatternMatrixType = SparseMatrix<signed char, ColMajor, int>;
  using DenseMatrixType = Matrix<double, Dynamic, Dynamic, ColMajor>;
  using VectorI = Matrix<int, Dynamic, 1>;

  const int n = internal::random<int>(8, 64);
  DenseMatrixType ref(n, n);
  SparseMatrixType a(n, n);
  initSparse<double>(0.4, ref, a, ForceNonZeroDiag);

  VectorI outer, inner;
  internal::SparsityPatternRef<int> pat = internal::make_col_major_pattern_ref(a, outer, inner);
  PatternMatrixType got;
  internal::materialize_at_plus_a_pattern(pat, got);

  SparseMatrixType expected = a + SparseMatrixType(a.transpose());
  verify_same_pattern(got, expected);
}

template <unsigned int UpLo>
void materialize_selfadjoint_pattern_random_impl() {
  using SparseMatrixType = SparseMatrix<double, ColMajor, int>;
  using PatternMatrixType = SparseMatrix<signed char, ColMajor, int>;
  using DenseMatrixType = Matrix<double, Dynamic, Dynamic, ColMajor>;
  using VectorI = Matrix<int, Dynamic, 1>;

  // Build a random sparse matrix that may have entries on both triangles; the
  // selfadjoint pattern must filter to only the requested triangle.
  const int n = internal::random<int>(8, 64);
  DenseMatrixType ref(n, n);
  SparseMatrixType a(n, n);
  initSparse<double>(0.4, ref, a, ForceNonZeroDiag);
  a.makeCompressed();

  VectorI outer, inner;
  internal::SparsityPatternRef<int> pat = internal::make_col_major_pattern_ref(a, outer, inner);
  PatternMatrixType got;
  internal::materialize_selfadjoint_pattern<UpLo>(pat, got);

  // Reference: explicit symmetrization of the requested triangle.
  SparseMatrixType expected(n, n);
  expected = a.template selfadjointView<UpLo>();
  verify_same_pattern(got, expected);

  // The pattern must not depend on the order of the inner indices, which a compressed matrix need not keep sorted.
  // The triangle used to be selected by binary search, and AMD indexed out of bounds with the non-symmetric result.
  a.sortInnerIndices<std::greater<>>();
  pat = internal::make_col_major_pattern_ref(a, outer, inner);
  internal::materialize_selfadjoint_pattern<UpLo>(pat, got);
  verify_same_pattern(got, expected);
}

template <int>
void materialize_selfadjoint_pattern_lower_upper() {
  materialize_selfadjoint_pattern_random_impl<Lower>();
  materialize_selfadjoint_pattern_random_impl<Upper>();
}

// isApprox() compared squared norms, which overflow to inf <= inf or underflow to 0 <= 0, so a.isApprox(3 * a) held for
// tiny and huge matrices, and a.isApprox(-a) where a - (-a) overflows.
template <typename Scalar, int Options>
void sparse_isapprox_extreme_scales() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using SpMat = SparseMatrix<Scalar, Options>;
  using OtherSpMat = SparseMatrix<Scalar, Options ^ RowMajor>;
  const RealScalar highest = NumTraits<RealScalar>::highest();
  const RealScalar min = (std::numeric_limits<RealScalar>::min)();
  for (const RealScalar s : extreme_scales<RealScalar>()) {
    SpMat a(5, 4);
    a.insert(0, 0) = Scalar(s);
    a.insert(2, 1) = Scalar(-2 * s);
    a.insert(4, 3) = Scalar(s / 2);
    a.makeCompressed();
    const SpMat b = Scalar(3) * a;
    SpMat uncompressed = a;
    uncompressed.uncompress();
    const OtherSpMat other = a;

    VERIFY(a.isApprox(a));
    VERIFY(!a.isApprox(b));
    VERIFY(!b.isApprox(a));
    VERIFY(!a.isApprox(SpMat(-a)));
    VERIFY(!a.isApprox(SpMat(a.rows(), a.cols())));
    VERIFY(uncompressed.isApprox(a));
    VERIFY(!uncompressed.isApprox(b));
    VERIFY(other.isApprox(a));
    VERIFY(!a.isApprox(Scalar(3) * other));

    SparseVector<Scalar> v(6);
    v.insert(1) = Scalar(s);
    v.insert(4) = Scalar(-s);
    VERIFY(v.isApprox(v));
    VERIFY(!v.isApprox(SparseVector<Scalar>(Scalar(3) * v)));

    // A tight prec: |a - c| = 2^-10 |a| exactly where the values stay normal.
    if (s >= min * RealScalar(16) && s <= highest / RealScalar(8)) {
      const SpMat c = a * Scalar(RealScalar(1) + RealScalar(1) / RealScalar(1024));
      VERIFY(a.isApprox(c, RealScalar(1) / RealScalar(512)));
      VERIFY(!a.isApprox(c, RealScalar(1) / RealScalar(2048)));
    }
  }
}

template <int>
void bug1105() {
  // Regression test for bug 1105
  int n = Eigen::internal::random<int>(200, 600);
  SparseMatrix<std::complex<double>, 0, long> mat(n, n);
  std::complex<double> val;

  for (int i = 0; i < n; ++i) {
    mat.coeffRef(i, i % (n / 10)) = val;
    VERIFY(mat.data().allocatedSize() < 20 * n);
  }
}

// reserve() throws when Index or StorageIndex cannot hold the stored entries plus the reserved slots, whose sum must
// not wrap around into a small reservation, and leaves the matrix as it was.
template <int Options, typename StorageIndex>
void sparse_reserve_overflow() {
#ifdef EIGEN_EXCEPTIONS
  using SpMat = SparseMatrix<double, Options, StorageIndex>;
  using SizesType = Matrix<Index, Dynamic, 1>;
  const Index highest = numext::mini<Index>(NumTraits<StorageIndex>::highest(), NumTraits<Index>::highest());
  // 4 * (highest / 2 + 1) + 8 == 8 in the narrower of Index and StorageIndex.
  SizesType sizes = SizesType::Constant(5, highest / 2 + 1);
  sizes(4) = 8;
  for (int compressed = 0; compressed < 2; ++compressed) {
    SpMat m(5, 5);
    m.insert(2, 2) = 1.0;
    if (compressed) m.makeCompressed();
    bool threw = false;
    try {
      m.reserve(sizes);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY(threw);
    VERIFY_IS_EQUAL(m.isCompressed(), compressed == 1);
    VERIFY_IS_EQUAL(m.nonZeros(), 1);
    VERIFY_IS_EQUAL(m.coeff(2, 2), 1.0);
    // The matrix is still usable, and each inner vector takes what was reserved for it.
    m.reserve(SizesType::Constant(5, 2));
    for (Index k = 0; k < 5; ++k) m.coeffRef(k, k) = double(k + 1);
    m.coeffRef(0, 4) = 6.0;
    m.coeffRef(4, 0) = 7.0;
    VERIFY_IS_EQUAL(m.nonZeros(), 7);
    for (Index k = 0; k < 5; ++k) VERIFY_IS_EQUAL(m.coeff(k, k), double(k + 1));
    VERIFY_IS_EQUAL(m.coeff(0, 4), 6.0);
    VERIFY_IS_EQUAL(m.coeff(4, 0), 7.0);

    // A size that does not fit in Index must not narrow to a small positive one: 2^32 + 1 is 1 in a 32-bit Index.
    // The wide types below do not fit in any Index narrower than 64 bits, or in a narrower StorageIndex.
    SpMat w(1, 1);
    w.insert(0, 0) = 1.0;
    if (compressed) w.makeCompressed();
    const long long wideSigned = sizeof(Index) < 8 ? (1LL << 32) + 1 : NumTraits<long long>::highest();
    const unsigned long long wideUnsigned = sizeof(Index) < 8 ? (1ULL << 32) + 1 : (1ULL << 63) + 1;
    for (int kind = 0; kind < 2; ++kind) {
      bool wideThrew = false;
      try {
        if (kind == 0)
          w.reserve(std::vector<long long>(1, wideSigned));
        else
          w.reserve(std::vector<unsigned long long>(1, wideUnsigned));
      } catch (const std::bad_alloc&) {
        wideThrew = true;
      }
      VERIFY(wideThrew);
      VERIFY_IS_EQUAL(w.isCompressed(), compressed == 1);
      VERIFY_IS_EQUAL(w.nonZeros(), 1);
      VERIFY_IS_EQUAL(w.coeff(0, 0), 1.0);
    }
  }

  // The single-size overload adds to the stored entries as well.
  SpMat m(5, 5);
  m.insert(2, 2) = 1.0;
  m.makeCompressed();
  bool threw = false;
  try {
    m.reserve(NumTraits<Index>::highest());
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  VERIFY(threw);
  VERIFY_IS_EQUAL(m.nonZeros(), 1);
  VERIFY_IS_EQUAL(m.coeff(2, 2), 1.0);
#endif
}

// A short StorageIndex bounds the number of stored entries, not the outer dimension, which exceeds its range here.
template <int Options>
void sparse_insert_narrow_index() {
  using SpMat = SparseMatrix<double, Options, short>;
  const Index highest = NumTraits<short>::highest();
  const Index n = highest + 1000;
  SpMat m(SpMat::IsRowMajor ? n : 4, SpMat::IsRowMajor ? 4 : n);
  // The first insertion goes into an empty matrix; the rest go below and above it.
  const Index outers[] = {n - 1, 0, n / 2, highest + 1, 1};
  for (Index k = 0; k < 5; ++k) {
    const Index outer = outers[k], inner = k % 4;
    insert_by_outer(m, outer, inner) = double(k + 1);
  }
  // The storage grows geometrically: five entries must not reserve the whole index range.
  VERIFY(m.data().allocatedSize() < highest);
  for (int compressed = 0; compressed < 2; ++compressed) {
    if (compressed) m.makeCompressed();
    VERIFY_IS_EQUAL(m.nonZeros(), 5);
    for (Index k = 0; k < 5; ++k) {
      const Index outer = outers[k], inner = k % 4;
      VERIFY_IS_EQUAL(coeff_by_outer(m, outer, inner), double(k + 1));
    }
  }

  // setZero() keeps the allocation, which must not count as stored entries.
  SpMat refill(m.rows(), m.cols());
  insert_by_outer(refill, n - 1, 1) = 1.0;
  refill.setZero();
  insert_by_outer(refill, n - 1, 1) = 2.0;
  VERIFY_IS_EQUAL(refill.nonZeros(), 1);
  VERIFY_IS_EQUAL(coeff_by_outer(refill, n - 1, 1), 2.0);
}

// insert() can store highest() entries, however much reserve() or an earlier fill allocated, and throws past that.
template <int Options>
void sparse_insert_full_index_range() {
  using SpMat = SparseMatrix<double, Options, short>;
  const Index highest = NumTraits<short>::highest();
  const Index n = 256;
  const auto insert = [&](SpMat& m, Index k) -> double& { return insert_by_outer(m, k / n, k % n); };
  const auto coeff = [&](const SpMat& m, Index k) { return coeff_by_outer(m, k / n, k % n); };

  SpMat m(n, n);
  m.reserve(highest);
  insert(m, 1) = 1.0;
  VERIFY_IS_EQUAL(m.nonZeros(), 1);
  VERIFY_IS_EQUAL(coeff(m, 1), 1.0);

  for (int fill = 0; fill < 2; ++fill) {
    m.setZero();
    for (Index k = 0; k < highest; ++k) insert(m, k) = double(k + 1);
    VERIFY_IS_EQUAL(m.nonZeros(), highest);
#ifdef EIGEN_EXCEPTIONS
    bool threw = false;
    try {
      insert(m, highest) = 0.0;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY(threw);
    VERIFY_IS_EQUAL(m.nonZeros(), highest);
#endif
    VERIFY_IS_EQUAL(coeff(m, 0), 1.0);
    VERIFY_IS_EQUAL(coeff(m, highest - 1), double(highest));
  }
}

// Appending fills storage that reserve() sized without growing it. Assignment from a matrix of the same storage order,
// assignment of a selfadjointView * diagonal product, and the low-level fill API all append, and must still refuse more
// than highest() entries.
template <int Options>
void sparse_append_full_index_range() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseMatrix<double, Options, signed char>;
  using Wide = SparseMatrix<double, Options, int>;
  const Index highest = NumTraits<signed char>::highest();
  const Index n = 16;

  for (Index extra = 0; extra < 2; ++extra) {
    Wide wide(n, n);
    for (Index k = 0; k < highest + extra; ++k) insert_by_outer(wide, k / n, k % n) = double(k + 1);
    wide.makeCompressed();
    Narrow narrow(n, n);
    insert_by_outer(narrow, 1, 2) = -1.0;
    bool threw = false;
    try {
      narrow = wide;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY_IS_EQUAL(threw, extra == 1);
    if (threw) {
      VERIFY_IS_EQUAL(narrow.nonZeros(), 1);
      VERIFY_IS_EQUAL(coeff_by_outer(narrow, 1, 2), -1.0);
    } else {
      VERIFY_IS_EQUAL(narrow.nonZeros(), highest);
      VERIFY_IS_EQUAL(MatrixXd(narrow), MatrixXd(wide));
    }
  }

  // The expanded view of a lower triangle with d diagonal and o strictly lower entries holds d + 2 o entries.
  const Index lowerEntries = (highest - 1) / 2;
  for (Index extra = 0; extra < 2; ++extra) {
    Wide lower(n, n);
    Index k = 0;
    for (Index j = 0; j < n && k < lowerEntries; ++j)
      for (Index i = j + 1; i < n && k < lowerEntries; ++i, ++k) lower.insert(i, j) = double(k + 1);
    for (Index j = 0; j < 1 + extra; ++j) lower.insert(j, j) = -double(j + 1);
    lower.makeCompressed();
    const VectorXd d = VectorXd::LinSpaced(n, 1.0, double(n));
    const MatrixXd expected = MatrixXd(Wide(lower.template selfadjointView<Lower>())) * d.asDiagonal();
    Narrow narrow(n, n);
    insert_by_outer(narrow, 1, 2) = -1.0;
    bool threw = false;
    try {
      narrow = lower.template selfadjointView<Lower>() * d.asDiagonal();
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY_IS_EQUAL(threw, extra == 1);
    if (threw) {
      VERIFY_IS_EQUAL(narrow.nonZeros(), 1);
      VERIFY_IS_EQUAL(coeff_by_outer(narrow, 1, 2), -1.0);
    } else {
      VERIFY_IS_EQUAL(narrow.nonZeros(), highest);
      VERIFY_IS_EQUAL(MatrixXd(narrow), expected);
    }
  }

  for (int unordered = 0; unordered < 2; ++unordered) {
    Narrow m(n, n);
    m.reserve(2 * highest);
    Index appended = 0;
    bool threw = false;
    try {
      for (Index j = 0; j < n; ++j) {
        m.startVec(j);
        for (Index i = 0; i < n; ++i, ++appended) {
          (unordered ? m.insertBackByOuterInnerUnordered(j, i) : m.insertBackByOuterInner(j, i)) = 1.0;
        }
      }
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY(threw);
    VERIFY_IS_EQUAL(appended, highest);
    // The failed append leaves the outer index consistent with the stored entries.
    m.finalize();
    VERIFY_IS_EQUAL(m.nonZeros(), highest);
    // finalize() does not rewrite the column that was being filled, so check it, and the order, directly.
    VERIFY_IS_EQUAL(Index(m.outerIndexPtr()[highest / n + 1]), highest);
    for (Index j = 0; j < n; ++j) VERIFY(m.outerIndexPtr()[j] <= m.outerIndexPtr()[j + 1]);
  }
#endif
}

#ifdef EIGEN_EXCEPTIONS
// Runs `store` on `x`, which holds the single entry -1, and checks that it throws std::bad_alloc and leaves that entry
// alone: `entry(x)` reads it.
template <typename X, typename Entry, typename Store>
void verify_store_throws(X& x, Entry entry, Store store) {
  VERIFY(throws_bad_alloc([&] { store(x); }));
  VERIFY_IS_EQUAL(x.nonZeros(), 1);
  VERIFY_IS_EQUAL(entry(x), -1.0);
}
#endif

// A dimension may exceed the range of StorageIndex, but a stored inner index may not. Copying a matrix with an entry at
// inner index 250 into signed char indices throws and leaves the destination as it was; the copy succeeds when only
// the dimension and an outer index exceed 127.
template <int SrcOptions, int DstOptions>
void sparse_copy_narrow_inner_index() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseMatrix<double, DstOptions, signed char>;
  using Wide = SparseMatrix<double, SrcOptions, int>;
  constexpr bool DstRowMajor = (DstOptions & RowMajorBit) != 0;
  const Index n = 300;
  const auto entry = [](const Narrow& x) { return coeff_by_outer(x, 1, 2); };
  const auto row = [](Index outer, Index inner) { return Narrow::IsRowMajor ? outer : inner; };
  const auto col = [](Index outer, Index inner) { return Narrow::IsRowMajor ? inner : outer; };
  for (int fits = 0; fits < 2; ++fits) {
    Wide source(n, n);
    source.insert(row(250, 5), col(250, 5)) = 1.0;
    const Index inner = fits ? 100 : 250;
    source.insert(row(5, inner), col(5, inner)) = 2.0;
    // Uncompressed, compressed, without compressed access, and an rvalue.
    for (int variant = 0; variant < 4; ++variant) {
      if (variant == 1) source.makeCompressed();
      Wide moved = source;
      const double scale = variant == 2 ? 2.0 : 1.0;
      Narrow narrow(n, n);
      insert_by_outer(narrow, 1, 2) = -1.0;
      const auto assign = [&](Narrow& m) {
        if (variant == 2)
          m = 2.0 * source;
        else if (variant == 3)
          m = std::move(moved);
        else
          m = source;
      };
      if (fits) {
        assign(narrow);
        VERIFY_IS_EQUAL(MatrixXd(narrow), scale * MatrixXd(source));
      } else {
        verify_store_throws(narrow, entry, assign);
      }
    }
  }

  // 225 entries: an rvalue whose entry count exceeds the range is not filled into dst in place.
  Wide full = MatrixXd::Ones(15, 15).sparseView();
  Narrow narrow(15, 15);
  insert_by_outer(narrow, 1, 2) = -1.0;
  verify_store_throws(narrow, entry, [&](Narrow& m) { m = std::move(full); });

  // All entries in one destination vector, whose own count reaches 128 when the total does.
  for (Index entries = 127; entries <= 128; ++entries) {
    const Index rows = DstRowMajor ? 1 : entries, cols = DstRowMajor ? entries : 1;
    const Wide line = MatrixXd::Ones(rows, cols).sparseView();
    verify_sparse_assignment<Narrow>(entries > 127, line, MatrixXd::Ones(rows, cols));
    verify_sparse_assignment<Narrow>(entries > 127, 2.0 * line, MatrixXd::Constant(rows, cols, 2.0));
  }
#endif
}

// insert(), coeffRef(), insertBackUncompressed(), the low-level insertBack(), diagonal assignment and setIdentity()
// store inner indices up to 299 in a 300 x 300 matrix with signed char indices.
template <int Options>
void sparse_insert_narrow_inner_index() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseMatrix<double, Options, signed char>;
  const Index n = 300;
  const auto entry = [](const Narrow& x) { return coeff_by_outer(x, 1, 2); };
  for (int compressed = 0; compressed < 2; ++compressed) {
    Narrow m(n, n);
    if (!compressed) {
      // Room for the entries below; the total must fit signed char.
      VectorXi room = VectorXi::Zero(n);
      room(1) = room(5) = room(250) = 2;
      m.reserve(room);
    }
    insert_by_outer(m, 1, 2) = -1.0;
    if (compressed) m.makeCompressed();
    verify_store_throws(m, entry, [](Narrow& x) { insert_by_outer(x, 5, 250) = 1.0; });
    verify_store_throws(m, entry, [](Narrow& x) { coeffRef_by_outer(x, 5, 250) = 1.0; });
    if (!compressed) {
      verify_store_throws(m, entry, [](Narrow& x) {
        x.insertBackUncompressed(Narrow::IsRowMajor ? 5 : 250, Narrow::IsRowMajor ? 250 : 5) = 1.0;
      });
    }
    verify_store_throws(m, entry, [](Narrow& x) { x += VectorXd::Ones(x.rows()).asDiagonal(); });
    verify_store_throws(m, entry, [](Narrow& x) { x = VectorXd::Ones(x.rows()).asDiagonal(); });
    verify_store_throws(m, entry, [](Narrow& x) { x.setIdentity(); });
    // An outer index beyond the range is not stored.
    insert_by_outer(m, 250, 5) = 3.0;
    VERIFY_IS_EQUAL(coeff_by_outer(m, 250, 5), 3.0);
    VERIFY_IS_EQUAL(coeff_by_outer(m, 5, 250), 0.0);
  }

  // A diagonal of 128 entries does not fit signed char, although its largest inner index, 127, does.
  for (Index size = 127; size <= 128; ++size) {
    Narrow m(size, size);
    VectorXi room = VectorXi::Zero(size);
    room(1) = 2;
    m.reserve(room);
    insert_by_outer(m, 1, 2) = -1.0;
    const auto assign = [size](Narrow& x) { x = VectorXd::Ones(size).asDiagonal(); };
    if (size == 128) {
      verify_store_throws(m, entry, assign);
      VERIFY(!m.isCompressed());
    } else {
      assign(m);
      VERIFY_IS_EQUAL(MatrixXd(m), MatrixXd::Identity(size, size));
    }
  }

  // x += diagonal adds the 99 diagonal entries missing from (0, 0) and k subdiagonal entries; a slot reserved in vector
  // 50 takes one without growing the storage. 127 entries fit with k = 27, and k = 28 throws before (0, 0) or the slot
  // changes.
  for (int k = 27; k <= 28; ++k) {
    for (int slot = 0; slot < 2; ++slot) {
      Narrow x(100, 100);
      std::vector<Triplet<double>> triplets{{0, 0, 1.0}};
      for (int j = 0; j < k; ++j) triplets.emplace_back(j + 1, j, 1.0);
      x.setFromTriplets(triplets.begin(), triplets.end());
      if (slot) {
        VectorXi room = VectorXi::Zero(100);
        room(50) = 1;
        x.reserve(room);
      }
      const MatrixXd before(x);
      const auto add = [](Narrow& y) { y += VectorXd::Ones(100).asDiagonal(); };
      if (k == 27) {
        add(x);
        VERIFY_IS_EQUAL(x.nonZeros(), 127);
        VERIFY_IS_EQUAL(MatrixXd(x), before + MatrixXd::Identity(100, 100));
      } else {
        VERIFY(throws_bad_alloc([&] { add(x); }));
        VERIFY_IS_EQUAL(x.nonZeros(), k + 1);
        VERIFY_IS_EQUAL(MatrixXd(x), before);
      }
    }
  }

  Narrow m(n, n);
  m.reserve(2);
  m.startVec(0);
  VERIFY(throws_bad_alloc([&] { m.insertBackByOuterInner(0, 250) = 1.0; }));
  m.finalize();
  VERIFY_IS_EQUAL(m.nonZeros(), 0);
#endif
}

// setFromTriplets(), setFromSortedTriplets() and insertFromTriplets() with an inner coordinate beyond the range of
// StorageIndex, or with more entries than it, throw before the matrix changes. An outer coordinate beyond it is not
// stored and does not throw, and neither do duplicate triplets that outnumber it.
template <int Options>
void sparse_triplets_narrow_inner_index() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseMatrix<double, Options, signed char>;
  const Index outerSize = 300, innerSize = 300;
  const auto entry = [](const Narrow& x) { return coeff_by_outer(x, 1, 2); };
  const auto triplet = [](Index outer, Index inner, double value) {
    return Triplet<double>(int(Narrow::IsRowMajor ? outer : inner), int(Narrow::IsRowMajor ? inner : outer), value);
  };
  for (int fits = 0; fits < 2; ++fits) {
    const Index inner = fits ? 100 : 250;
    const std::vector<Triplet<double>> triplets = {triplet(3, 4, 1.0), triplet(5, inner, 2.0), triplet(250, 3, 3.0)};
    for (int method = 0; method < 3; ++method) {
      Narrow m(Narrow::IsRowMajor ? outerSize : innerSize, Narrow::IsRowMajor ? innerSize : outerSize);
      insert_by_outer(m, 1, 2) = -1.0;
      const auto store = [&](Narrow& x) {
        if (method == 0)
          x.setFromTriplets(triplets.begin(), triplets.end());
        else if (method == 1)
          x.setFromSortedTriplets(triplets.begin(), triplets.end());
        else
          x.insertFromTriplets(triplets.begin(), triplets.end());
      };
      if (fits) {
        store(m);
        VERIFY_IS_EQUAL(m.nonZeros(), method == 2 ? 4 : 3);
        VERIFY_IS_EQUAL(coeff_by_outer(m, 5, inner), 2.0);
        VERIFY_IS_EQUAL(coeff_by_outer(m, 250, 3), 3.0);
      } else {
        verify_store_throws(m, entry, store);
      }
    }
  }

  // Only the entries left after combining duplicates must fit: 200 unsorted triplets on 3 coordinates assemble as they
  // do with int indices, where one pass counts them. The subtraction checks the order of combination.
  using Wide = SparseMatrix<double, Options, int>;
  std::vector<Triplet<double>> duplicates;
  for (int k = 0; k < 200; ++k) duplicates.push_back(triplet(k % 3 == 2 ? 9 : 1, k % 3 == 1 ? 5 : 2, 1.0 + k));
  const auto subtract = [](double a, double b) { return a - b; };
  for (int method = 0; method < 3; ++method) {
    Narrow m(16, 16);
    Wide reference(16, 16);
    insert_by_outer(m, 1, 2) = -1.0;
    insert_by_outer(reference, 1, 2) = -1.0;
    if (method == 0) {
      m.setFromTriplets(duplicates.begin(), duplicates.end());
      reference.setFromTriplets(duplicates.begin(), duplicates.end());
    } else if (method == 1) {
      m.setFromTriplets(duplicates.begin(), duplicates.end(), subtract);
      reference.setFromTriplets(duplicates.begin(), duplicates.end(), subtract);
    } else {
      m.insertFromTriplets(duplicates.begin(), duplicates.end(), subtract);
      reference.insertFromTriplets(duplicates.begin(), duplicates.end(), subtract);
    }
    VERIFY(m.isCompressed());
    VERIFY_IS_EQUAL(m.nonZeros(), 3);
    VERIFY_IS_EQUAL(MatrixXd(m), MatrixXd(reference));
  }

  // More entries than the range assert, or throw std::bad_alloc without assertions, before the matrix changes. The
  // list has no length to read, so its entries are counted in a pass of their own; 100 of them fit.
  std::vector<Triplet<double>> sorted;
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 16; ++i) sorted.push_back(triplet(j, i, 1.0));
  const std::vector<Triplet<double>> reversed(sorted.rbegin(), sorted.rend());
  const std::list<Triplet<double>> listed(sorted.begin(), sorted.end());
  for (int method = 0; method < 3; ++method) {
    Narrow m(16, 16);
    insert_by_outer(m, 1, 2) = -1.0;
    if (method == 0) {
      VERIFY_RAISES_ASSERT(m.setFromSortedTriplets(sorted.begin(), sorted.end()));
    } else if (method == 1) {
      VERIFY_RAISES_ASSERT(m.setFromSortedTriplets(listed.begin(), listed.end()));
    } else {
      VERIFY_RAISES_ASSERT(m.setFromTriplets(reversed.begin(), reversed.end()));
    }
    VERIFY_IS_EQUAL(m.nonZeros(), 1);
    VERIFY_IS_EQUAL(entry(m), -1.0);
  }
  Narrow m(16, 16);
  m.setFromSortedTriplets(listed.begin(), std::next(listed.begin(), 100));
  VERIFY_IS_EQUAL(m.nonZeros(), 100);
  VERIFY_IS_EQUAL(MatrixXd(m).sum(), 100.0);
#endif
}

// SparseVector: assignment (from a vector, an expression and the outer vectors of a matrix), insert(), coeffRef() and
// insertBack() store the index; coeff() must not find another entry through a narrowed index.
void sparse_vector_narrow_inner_index() {
#ifdef EIGEN_EXCEPTIONS
  using Narrow = SparseVector<double, ColMajor, signed char>;
  const Index n = 300;
  const auto entry = [](const Narrow& x) { return x.coeff(1); };
  for (int fits = 0; fits < 2; ++fits) {
    const Index i = fits ? 100 : 250;
    SparseVector<double, ColMajor, int> wide(n);
    wide.insert(i) = 2.0;
    SparseMatrix<double, RowMajor, int> column(n, 1);
    column.insert(i, 0) = 2.0;
    for (int variant = 0; variant < 3; ++variant) {
      Narrow v(n);
      v.insert(1) = -1.0;
      const auto assign = [&](Narrow& x) {
        if (variant == 0)
          x = wide;
        else if (variant == 1)
          x = 2.0 * wide;
        else
          x = column;
      };
      if (fits) {
        assign(v);
        VERIFY_IS_EQUAL(v.nonZeros(), 1);
        VERIFY_IS_EQUAL(v.coeff(i), variant == 1 ? 4.0 : 2.0);
      } else {
        verify_store_throws(v, entry, assign);
      }
    }
  }
  Narrow v(n);
  v.insert(1) = -1.0;
  verify_store_throws(v, entry, [](Narrow& x) { x.insert(250) = 1.0; });
  verify_store_throws(v, entry, [](Narrow& x) { x.coeffRef(250) = 1.0; });
  verify_store_throws(v, entry, [](Narrow& x) { x.insertBack(250) = 1.0; });
  // 257 and 263 narrow to the stored indices 1 and 7.
  v.insert(7) = 2.0;
  VERIFY_IS_EQUAL(v.coeff(257), 0.0);
  VERIFY_IS_EQUAL(v.coeff(263), 0.0);
  VERIFY_IS_EQUAL(v.nonZeros(), 2);
#endif
}

// isApprox() evaluates the other operand, and operator<< copies a column-major expression into row-major storage. The
// copy holds the other operand's inner indices, or column numbers, which need not fit signed char: row 328 must not
// compare equal to row 72, nor column 150 print as column 22.
void sparse_compare_print_narrow_index() {
  SparseMatrix<double, ColMajor, signed char> a(700, 4);
  a.insert(72, 1) = 2.0;
  SparseMatrix<double, RowMajor, int> b(700, 4);
  b.insert(328, 1) = 2.0;
  SparseMatrix<double, ColMajor, int> c(700, 4);
  c.insert(328, 1) = 2.0;
  VERIFY(!a.isApprox(c));
  VERIFY(!a.isApprox(b));
  VERIFY(!a.isApprox(c + c - c));
  VERIFY(a.isApprox(SparseMatrix<double, RowMajor, int>(a)));
  // The scaled comparison, for norms whose squares underflow.
  a.coeffRef(72, 1) = 1e-200;
  c.coeffRef(328, 1) = 1e-200;
  VERIFY(!a.isApprox(c));
  VERIFY(a.isApprox(SparseMatrix<double, ColMajor, int>(a)));

  // Both operands with signed char indices, in opposite storage orders: the copy of the other in the order of a stores
  // its outer index 200.
  SparseMatrix<double, ColMajor, signed char> s(300, 300);
  s.insert(1, 200) = 1.0;
  SparseMatrix<double, RowMajor, signed char> t(300, 300);
  t.insert(200, 1) = 1.0;
  VERIFY(!s.isApprox(s.transpose()));
  VERIFY(!s.isApprox(t));
  VERIFY(!t.isApprox(s));
  // The difference holds the union of both patterns, 200 entries, although each operand's 100 fit.
  for (double value : {1.0, 1e-200}) {
    SparseMatrix<double, ColMajor, signed char> u(100, 2), w(100, 2);
    for (Index i = 0; i < 100; ++i) {
      u.insert(i, 0) = value;
      w.insert(i, 1) = value;
    }
    VERIFY(!u.isApprox(w));
  }

  SparseMatrix<int, ColMajor, signed char> p(2, 200);
  p.insert(0, 150) = 7;
  const SparseMatrix<int, ColMajor, int> q = p;
  std::ostringstream narrow, wide;
  narrow << p.transpose().transpose();
  wide << q.transpose().transpose();
  VERIFY_IS_EQUAL(narrow.str(), wide.str());
}

// Reads `m` through its iterators into a dense matrix, so that the inner indices are compared along with the values.
template <typename SparseType>
void verify_movable_entries(const SparseType& m, const MatrixXd& ref) {
  MatrixXd dense = MatrixXd::Zero(m.rows(), m.cols());
  Index entries = 0;
  for (Index j = 0; j < m.outerSize(); ++j)
    for (typename SparseType::InnerIterator it(m, j); it; ++it, ++entries)
      dense(it.row(), it.col()) = double(it.value());
  VERIFY_IS_EQUAL(entries, m.nonZeros());
  VERIFY_IS_CWISE_EQUAL(dense, ref);
}

// The operation since the last MovableScalarCounters::reset() shifted stored entries: it moved them, copied exactly
// `COPIES` values, and move-assigned no entry to itself.
#define VERIFY_SHIFT_COUNTS(COPIES)                                      \
  do {                                                                   \
    VERIFY(MovableScalarCounters::get().moves > 0);                      \
    VERIFY_IS_EQUAL(MovableScalarCounters::get().copies, Index(COPIES)); \
    VERIFY_IS_EQUAL(MovableScalarCounters::get().self_moves, Index(0));  \
  } while (false)

// Every shift, compaction and relocation of stored entries inside SparseCore, for a scalar that owns heap memory.
template <int Options>
void sparse_shift_moves() {
  using Scalar = MovableScalar<double>;
  using SpMat = SparseMatrix<Scalar, Options>;
  const Index n = 8;
  auto coeff = [](MatrixXd& dense, Index outer, Index inner) -> double& {
    return SpMat::IsRowMajor ? dense(outer, inner) : dense(inner, outer);
  };

  // Inner vector j holds the indices {1, 4, 6} \ {j}, so no diagonal entry is stored.
  SpMat base(n, n);
  MatrixXd baseRef = MatrixXd::Zero(n, n);
  double value = 1;
  for (Index j = 0; j < n; ++j) {
    for (Index i : {1, 4, 6}) {
      if (i == j) continue;
      base.insertByOuterInner(j, i) = Scalar(value);
      coeff(baseRef, j, i) = value++;
    }
  }
  base.makeCompressed();
  verify_movable_entries(base, baseRef);

  auto insert = [&](SpMat& m, MatrixXd& ref, Index outer, Index inner) {
    MovableScalarCounters::reset();
    m.insertByOuterInner(outer, inner) = Scalar(value);
    coeff(ref, outer, inner) = value++;
  };

  {
    SpMat m = base;
    MatrixXd ref = baseRef;

    // reserve() on a compressed matrix: vectors 0 to 2 have nothing reserved before them and stay in place.
    VectorXi sizes(n);
    sizes << 0, 0, 2, 0, 1, 0, 3, 0;
    MovableScalarCounters::reset();
    m.reserve(sizes);
    VERIFY_SHIFT_COUNTS(0);
    VERIFY(!m.isCompressed());
    verify_movable_entries(m, ref);

    // reserve() on an uncompressed matrix: vectors 0 to 3 stay in place.
    sizes << 0, 0, 2, 1, 1, 0, 3, 2;
    MovableScalarCounters::reset();
    m.reserve(sizes);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, ref);

    // Vector 2 has capacity: its entries shift right.
    insert(m, ref, 2, 0);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, ref);

    // Vectors 1 and 0 are full, vector 2 has capacity: the tail of vector 1 and all of vector 2 shift right.
    insert(m, ref, 1, 5);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, ref);

    // Vector 5 is full, its left neighbor has capacity: the head of vector 5 shifts left.
    insert(m, ref, 5, 5);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, ref);

    // makeCompressed(): vectors 0 and 1 are contiguous and stay in place, the rest shift left.
    MovableScalarCounters::reset();
    m.makeCompressed();
    VERIFY_SHIFT_COUNTS(0);
    VERIFY(m.isCompressed());
    verify_movable_entries(m, ref);

    // No vector has capacity: the insertion reserves one slot per vector, then shifts within vector 3.
    m.uncompress();
    insert(m, ref, 3, 0);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, ref);
  }

  // removeOuterVectors(): the new first vector shifts left to the start of the buffer.
  {
    SpMat m = base;
    MovableScalarCounters::reset();
    m.removeOuterVectors(0);
    VERIFY_SHIFT_COUNTS(0);
    MatrixXd ref = SpMat::IsRowMajor ? MatrixXd(baseRef.bottomRows(n - 1)) : MatrixXd(baseRef.rightCols(n - 1));
    verify_movable_entries(m, ref);
  }

  // Adding a diagonal inserts into every vector. With no capacity everything is shifted; with capacity in every
  // vector each chunk stays in place until its own insertion; the mixed layout shifts some of them early.
  for (int layout = 0; layout < 3; ++layout) {
    SpMat m = base;
    if (layout == 1) m.reserve(VectorXi::Constant(n, 1));
    if (layout == 2) m.reserve((VectorXi(n) << 1, 0, 0, 1, 0, 1, 1, 0).finished());
    Matrix<Scalar, Dynamic, 1> diagonal(n);
    MatrixXd ref = baseRef;
    for (Index j = 0; j < n; ++j) {
      diagonal(j) = Scalar(100.0 + double(j));
      ref(j, j) = 100.0 + double(j);
    }
    MovableScalarCounters::reset();
    m += diagonal.asDiagonal();
    const MovableScalarCounters inserted = MovableScalarCounters::get();
    verify_movable_entries(m, ref);
    // A second addition updates the stored diagonal in place, so its copies are those of reading `diagonal`.
    MovableScalarCounters::reset();
    m += diagonal.asDiagonal();
    VERIFY_IS_EQUAL(MovableScalarCounters::get().moves, Index(0));
    VERIFY(inserted.moves > 0);
    VERIFY_IS_EQUAL(inserted.copies, MovableScalarCounters::get().copies);
    VERIFY_IS_EQUAL(inserted.self_moves, Index(0));
    ref.diagonal() *= 2;
    verify_movable_entries(m, ref);
  }

  // Assigning an inner vector of a compressed matrix shifts the entries behind it: left when the vector shrinks,
  // right when it grows. In an uncompressed matrix a vector that outgrows its room reallocates the storage, and the
  // entries in front of it and behind it move to the new buffer. Only the `nnz` assigned values are copied.
  struct InnerVectorCase {
    bool compressed;
    Index nnz;
  };
  for (InnerVectorCase c : {InnerVectorCase{true, 1}, InnerVectorCase{true, 6}, InnerVectorCase{false, 6}}) {
    const Index nnz = c.nnz;
    SpMat m = base;
    if (c.compressed)
      m.data().reserve(n);
    else
      m.uncompress();
    MatrixXd ref = baseRef;
    SpMat source(SpMat::IsRowMajor ? 1 : n, SpMat::IsRowMajor ? n : 1);
    for (Index i = 0; i < n; ++i) coeff(ref, 2, i) = 0;
    for (Index i = 0; i < nnz; ++i) {
      source.insertByOuterInner(0, i) = Scalar(value);
      coeff(ref, 2, i) = value++;
    }
    source.makeCompressed();
    MovableScalarCounters::reset();
    m.innerVector(2) = source;
    VERIFY_SHIFT_COUNTS(nnz);
    VERIFY_IS_EQUAL(m.isCompressed(), c.compressed);
    verify_movable_entries(m, ref);
  }

  // SparseVector::coeffRef() inserts in sorted order; its one copy is the default value of the new entry.
  {
    SparseVector<Scalar> v(n);
    MatrixXd ref = MatrixXd::Zero(n, 1);
    for (Index i : {2, 5, 7}) {
      v.coeffRef(i) = Scalar(value);
      ref(i) = value++;
    }
    MovableScalarCounters::reset();
    v.coeffRef(0) = Scalar(value);
    ref(0) = value++;
    VERIFY_SHIFT_COUNTS(1);
    verify_movable_entries(v, ref);
  }

  // SparseVector::insert() shifts the entries behind the new one.
  {
    SparseVector<Scalar> v(n);
    MatrixXd ref = MatrixXd::Zero(n, 1);
    for (Index i : {2, 5, 7}) {
      v.insert(i) = Scalar(value);
      ref(i) = value++;
    }
    MovableScalarCounters::reset();
    v.insert(0) = Scalar(value);
    ref(0) = value++;
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(v, ref);
  }

  // SparseVector::prune() packs the kept entries; the one in front of the dropped entry stays in place.
  {
    SparseVector<Scalar> v(n);
    MatrixXd ref = MatrixXd::Zero(n, 1);
    for (Index i : {1, 3, 4, 6}) {
      v.insert(i) = Scalar(value);
      ref(i) = value++;
    }
    const double dropped = ref(3);
    ref(3) = 0;
    MovableScalarCounters::reset();
    v.prune([dropped](const Scalar& x) { return double(x) != dropped; });
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(v, ref);
  }

  // prune() packs the kept entries across the vectors of a compressed matrix and within each vector of an
  // uncompressed one. Dropping inner index 4 leaves the entries in front of the first dropped one in place.
  for (bool compressed : {true, false}) {
    SpMat m = base;
    if (!compressed) m.uncompress();
    MatrixXd ref = baseRef;
    for (Index j = 0; j < n; ++j) coeff(ref, j, 4) = 0;
    MovableScalarCounters::reset();
    m.prune([](Index row, Index col, const Scalar&) { return (SpMat::IsRowMajor ? col : row) != 4; });
    VERIFY_SHIFT_COUNTS(0);
    VERIFY_IS_EQUAL(m.isCompressed(), compressed);
    verify_movable_entries(m, ref);
  }

  // conservativeResize() to 5 inner indices drops the index 6. In descending order it is the first entry of its
  // vector, and the entries behind it are packed.
  for (bool compressed : {true, false}) {
    SpMat m = base;
    m.template sortInnerIndices<std::greater<>>();
    if (!compressed) m.uncompress();
    MovableScalarCounters::reset();
    m.conservativeResize(SpMat::IsRowMajor ? n : 5, SpMat::IsRowMajor ? 5 : n);
    VERIFY_SHIFT_COUNTS(0);
    verify_movable_entries(m, SpMat::IsRowMajor ? MatrixXd(baseRef.leftCols(5)) : MatrixXd(baseRef.topRows(5)));
  }

  // setFromTriplets() sums duplicate entries and packs the first entry of each coefficient in front. Its copies are
  // those of reading the triplets and of the transposing assignment that sorts the result.
  {
    std::vector<Triplet<Scalar>> triplets;
    MatrixXd ref = MatrixXd::Zero(n, n);
    for (Index j = 0; j < n; ++j) {
      for (Index i : {1, 4, 6, 4}) {
        const int outer = int(j), inner = int(i);
        triplets.emplace_back(SpMat::IsRowMajor ? outer : inner, SpMat::IsRowMajor ? inner : outer, Scalar(value));
        coeff(ref, j, i) += value++;
      }
    }
    SpMat m(n, n);
    MovableScalarCounters::reset();
    m.setFromTriplets(triplets.begin(), triplets.end(),
                      [](const Scalar& a, const Scalar& b) { return Scalar(double(a) + double(b)); });
    VERIFY_SHIFT_COUNTS(Index(triplets.size()) + m.nonZeros());
    verify_movable_entries(m, ref);
  }
}

// User-provided copy operations, which make a class built on it not trivially copyable.
template <bool TriviallyCopyable>
struct CopyOnlyBase {
  double value = 0;
  CopyOnlyBase() = default;
  CopyOnlyBase(const CopyOnlyBase& other) : value(other.value) {}
  CopyOnlyBase& operator=(const CopyOnlyBase& other) {
    value = other.value;
    return *this;
  }
};

template <>
struct CopyOnlyBase<true> {
  double value = 0;
};

// A copy assignment and a deleted move assignment.
template <bool TriviallyCopyable, int RequireInitialization>
struct CopyOnlyScalar : CopyOnlyBase<TriviallyCopyable> {
  CopyOnlyScalar() = default;
  CopyOnlyScalar(double v) { this->value = v; }
  CopyOnlyScalar(const CopyOnlyScalar&) = default;
  CopyOnlyScalar& operator=(const CopyOnlyScalar&) = default;
  CopyOnlyScalar& operator=(CopyOnlyScalar&&) = delete;
  explicit operator double() const { return this->value; }
};

namespace Eigen {
template <bool TriviallyCopyable, int RequireInitialization_>
struct NumTraits<CopyOnlyScalar<TriviallyCopyable, RequireInitialization_>> : NumTraits<double> {
  static constexpr int RequireInitialization = RequireInitialization_;
};
}  // namespace Eigen

// The shifts copy a scalar that cannot be move-assigned rather than reject it. With RequireInitialization == 0,
// growing the storage move-constructs the stored entries of a scalar that is not trivially copyable, and reallocates
// the bytes of one that is.
template <bool TriviallyCopyable, int RequireInitialization, int Options>
void sparse_shift_copy_only() {
  using Scalar = CopyOnlyScalar<TriviallyCopyable, RequireInitialization>;
  using SpMat = SparseMatrix<Scalar, Options>;
  STATIC_CHECK(std::is_trivially_copyable<Scalar>::value == TriviallyCopyable);
  STATIC_CHECK(!std::is_move_assignable<Scalar>::value);
  const Index n = 6;
  auto coeff = [](MatrixXd& dense, Index outer, Index inner) -> double& {
    return SpMat::IsRowMajor ? dense(outer, inner) : dense(inner, outer);
  };
  // insert() assigns a temporary, which this scalar forbids, so the arrays are filled directly. Outer vector j
  // holds `perVector` entries at the inner indices j % 2, j % 2 + 2, ...
  auto fill = [&coeff](SpMat& m, MatrixXd& ref, Index perVector, double value) {
    m.resizeNonZeros(perVector * m.outerSize());
    for (Index j = 0; j < m.outerSize(); ++j) {
      m.outerIndexPtr()[j] = int(perVector * j);
      for (Index k = 0; k < perVector; ++k, ++value) {
        const Scalar entry(value);
        m.innerIndexPtr()[perVector * j + k] = int(j % 2 + 2 * k);
        m.valuePtr()[perVector * j + k] = entry;
        coeff(ref, j, j % 2 + 2 * k) = value;
      }
    }
    m.outerIndexPtr()[m.outerSize()] = int(perVector * m.outerSize());
  };
  SpMat m(n, n);
  MatrixXd ref = MatrixXd::Zero(n, n);
  fill(m, ref, 2, 1.0);

  m.reserve(VectorXi::Constant(n, 2));
  VERIFY(!m.isCompressed());
  verify_movable_entries(m, ref);

  m.makeCompressed();
  verify_movable_entries(m, ref);

  m.prune([](Index, Index, const Scalar& x) { return int(x.value) % 3 != 0; });
  ref = (ref.array() != 0 && ref.array().cast<int>() % 3 == 0).select(0.0, ref);
  verify_movable_entries(m, ref);

  // The first inner vector outgrows its room, so the entries behind it shift right.
  SpMat source(SpMat::IsRowMajor ? 1 : n, SpMat::IsRowMajor ? n : 1);
  MatrixXd sourceRef = MatrixXd::Zero(source.rows(), source.cols());
  fill(source, sourceRef, 3, 100.0);
  m.innerVector(0) = source;
  for (Index i = 0; i < n; ++i) coeff(ref, 0, i) = coeff(sourceRef, 0, i);
  verify_movable_entries(m, ref);

  // Removing the vectors in front shifts the next one to the start of the storage.
  m.removeOuterVectors(0, 2);
  const MatrixXd remaining = SpMat::IsRowMajor ? MatrixXd(ref.bottomRows(n - 2)) : MatrixXd(ref.rightCols(n - 2));
  verify_movable_entries(m, remaining);
}

#ifndef EIGEN_SPARSE_TEST_INCLUDED_FROM_SPARSE_EXTRA

// An entry count that Index and StorageIndex hold can still need more than PTRDIFF_MAX bytes, which the storage refuses
// with std::bad_alloc. The matrix must be left as it was, compressed or not, and usable.
template <int Options>
void sparse_reserve_bad_alloc() {
#ifdef EIGEN_EXCEPTIONS
  if (sizeof(Index) < 8) return;
  using SpMat = SparseMatrix<std::complex<double>, Options, long long>;
  // 2^59 entries of 16 bytes each: 2^63 bytes. Written without a shift, which is invalid where Index has 32 bits.
  const Index tooMany = NumTraits<Index>::highest() / Index(sizeof(std::complex<double>)) + 1;
  for (int compressed = 0; compressed < 2; ++compressed) {
    SpMat m(3, 3);
    m.insert(1, 1) = 2.0;
    if (compressed) m.makeCompressed();
    bool threw = false;
    try {
      m.reserve(Matrix<Index, Dynamic, 1>::Constant(3, tooMany / 3 + 1));
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY(threw);
    VERIFY_IS_EQUAL(m.isCompressed(), compressed == 1);
    VERIFY_IS_EQUAL(m.nonZeros(), 1);
    VERIFY_IS_EQUAL(m.coeff(1, 1), std::complex<double>(2.0));
    m.reserve(Matrix<Index, Dynamic, 1>::Constant(3, 2));
    m.coeffRef(0, 0) = 1.0;
    m.coeffRef(2, 2) = 3.0;
    VERIFY_IS_EQUAL(m.nonZeros(), 3);
    VERIFY_IS_EQUAL(m.coeff(0, 0), std::complex<double>(1.0));
    VERIFY_IS_EQUAL(m.coeff(2, 2), std::complex<double>(3.0));
  }
#endif
}

template <int Order>
void sparse_wide_outer_triplets() {
  using SpMat = SparseMatrix<double, Order, signed char>;
  auto triplet = [](int outer, int inner, double value) {
    return Triplet<double>(Order == RowMajor ? outer : inner, Order == RowMajor ? inner : outer, value);
  };
  SpMat m(Order == RowMajor ? 300 : 3, Order == RowMajor ? 3 : 300);
  std::vector<Triplet<double>> entries = {triplet(250, 1, 1), triplet(5, 0, 2), triplet(250, 1, 10),
                                          triplet(299, 2, 3)};
  auto subtract = [](double a, double b) { return a - b; };
  for (bool sorted : {false, true}) {
    if (sorted) {
      std::swap(entries[0], entries[1]);
      m.setFromSortedTriplets(entries.begin(), entries.end(), subtract);
    } else {
      m.setFromTriplets(entries.begin(), entries.end(), subtract);
    }
    VERIFY_IS_EQUAL(m.nonZeros(), 3);
    VERIFY_IS_EQUAL(m.coeff(entries[2].row(), entries[2].col()), -9);
    m.prune([](Index row, Index col, double) { return (Order == RowMajor ? row : col) < 260; });
    VERIFY_IS_EQUAL(m.nonZeros(), 2);
    VERIFY_IS_EQUAL(m.coeff(entries.back().row(), entries.back().col()), 0);
  }
}

#ifdef EIGEN_EXCEPTIONS
void sparse_assembly_count_boundaries() {
  using Narrow = SparseMatrix<double, ColMajor, signed char>;
  using Wide = SparseMatrix<double, RowMajor>;
  for (bool compressed : {false, true}) {
    Wide source(128, 1);
    for (Index i = 0; i < 127; ++i) source.insert(i, 0) = 1;
    if (compressed) source.makeCompressed();
    VERIFY_IS_EQUAL(Narrow(source).nonZeros(), 127);
    // The scaled expression takes the entry-by-entry counting path.
    VERIFY_IS_EQUAL(Narrow(2.0 * source).nonZeros(), 127);
    source.insert(127, 0) = 1;
    if (compressed) source.makeCompressed();
    VERIFY_IS_EQUAL(source.isCompressed(), compressed);
    const auto checkOverflow = [](const auto& input) {
      bool threw = false;
      try {
        Narrow dest(input);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      VERIFY(threw);
    };
    checkOverflow(source);
    checkOverflow(2.0 * source);
  }
}
#endif

void sparse_nonrepeatable_selfadjoint() {
  using SpMat = SparseMatrix<double, ColMajor, Index>;
  constexpr Index n = 16;
  std::mt19937 rng;
  const auto input = MatrixXd::NullaryExpr(n, n, [&rng]() { return double(1 + rng() % 4); }).sparseView(2.0, 1.0);
  const SpMat snapshot = input;
  const SpMat expected = snapshot.selfadjointView<Lower>();
  rng.seed();
  SpMat result = input.selfadjointView<Lower>();
  VERIFY_IS_EQUAL(result.nonZeros(), expected.nonZeros());
  VERIFY_IS_EQUAL(MatrixXd(result), MatrixXd(expected));

  rng.seed();
  result = input.selfadjointView<Lower>() * VectorXd::Ones(n).asDiagonal();
  VERIFY_IS_EQUAL(result.nonZeros(), expected.nonZeros());
  VERIFY_IS_EQUAL(MatrixXd(result), MatrixXd(expected));

  PermutationMatrix<Dynamic, Dynamic, Index> perm(n);
  perm.setIdentity();
  perm.indices().reverseInPlace();
  SpMat upper(n, n);
  upper.selfadjointView<Upper>() = snapshot.selfadjointView<Lower>().twistedBy(perm);
  rng.seed();
  result.selfadjointView<Upper>() = input.selfadjointView<Lower>().twistedBy(perm);
  VERIFY_IS_EQUAL(result.nonZeros(), upper.nonZeros());
  VERIFY_IS_EQUAL(MatrixXd(result), MatrixXd(upper));
}

// resize() and conservativeResize() take non-negative sizes: an outer size of -1 used to slip through as a 0-entry
// outer index array. An outer size whose outer index array needs more than PTRDIFF_MAX bytes is refused with
// std::bad_alloc, including highest(), where outerSize + 1 overflows Index, and the matrix keeps its contents.
template <int Options>
void sparse_resize_invalid_sizes() {
  using SpMat = SparseMatrix<double, Options>;
  SpMat m(3, 3);
  m.insert(1, 1) = 2.0;
  m.makeCompressed();
  VERIFY_RAISES_ASSERT(SpMat(-1, 3));
  VERIFY_RAISES_ASSERT(SpMat(3, -1));
  VERIFY_RAISES_ASSERT(m.resize(-1, 3));
  VERIFY_RAISES_ASSERT(m.resize(3, -1));
  VERIFY_RAISES_ASSERT(m.conservativeResize(-1, 3));
  VERIFY_RAISES_ASSERT(m.conservativeResize(3, -1));
#ifdef EIGEN_EXCEPTIONS
  // With a 32-bit Index, highest() / sizeof(int) + 1 ints fit PTRDIFF_MAX bytes and would really be allocated.
  std::vector<Index> outerSizes{NumTraits<Index>::highest()};
  if (sizeof(Index) >= sizeof(std::ptrdiff_t)) outerSizes.push_back(NumTraits<Index>::highest() / Index(sizeof(int)));
  for (bool compressed : {true, false}) {
    if (!compressed) m.uncompress();
    for (Index outer : outerSizes) {
      // The requested inner size differs from the current one, so that assigning it before the allocation shows.
      Index rows = SpMat::IsRowMajor ? outer : 4, cols = SpMat::IsRowMajor ? 4 : outer;
      for (bool conservative : {false, true}) {
        bool threw = false;
        try {
          if (conservative)
            m.conservativeResize(rows, cols);
          else
            m.resize(rows, cols);
        } catch (const std::bad_alloc&) {
          threw = true;
        }
        VERIFY(threw);
        VERIFY_IS_EQUAL(m.rows(), 3);
        VERIFY_IS_EQUAL(m.cols(), 3);
        VERIFY_IS_EQUAL(m.isCompressed(), compressed);
        // A compressed matrix stores exactly its nonzeros: resize() used to clear them before the allocation threw.
        if (compressed) VERIFY_IS_EQUAL(m.data().size(), 1);
        VERIFY_IS_EQUAL(m.nonZeros(), 1);
        VERIFY_IS_EQUAL(m.coeff(1, 1), 2.0);
      }
    }
  }
  m.makeCompressed();
#endif
  VERIFY_IS_EQUAL(m.rows(), 3);
  VERIFY_IS_EQUAL(m.nonZeros(), 1);
  m.coeffRef(0, 2) = 1.0;
  VERIFY_IS_EQUAL(m.nonZeros(), 2);
  VERIFY_IS_EQUAL(m.coeff(1, 1), 2.0);
  VERIFY_IS_EQUAL(m.coeff(0, 2), 1.0);
}

EIGEN_DECLARE_TEST(sparse_basic) {
  CALL_SUBTEST_3(sparse_wide_outer_triplets<ColMajor>());
  CALL_SUBTEST_3(sparse_wide_outer_triplets<RowMajor>());
  CALL_SUBTEST_3(sparse_nonrepeatable_selfadjoint());
#ifdef EIGEN_EXCEPTIONS
  CALL_SUBTEST_2(sparse_assembly_count_boundaries());
#endif

  g_dense_op_sparse_count = 0;  // Suppresses compiler warning.
  for (int i = 0; i < g_repeat; i++) {
    int r = Eigen::internal::random<int>(1, 200), c = Eigen::internal::random<int>(1, 200);
    if (Eigen::internal::random<int>(0, 3) == 0) {
      r = c;  // check square matrices in 25% of tries
    }
    EIGEN_UNUSED_VARIABLE(r + c);
    CALL_SUBTEST_1((sparse_basic(SparseMatrix<double>(1, 1))));
    CALL_SUBTEST_1((sparse_basic(SparseMatrix<double>(8, 8))));
    CALL_SUBTEST_2((sparse_basic(SparseMatrix<std::complex<double>, ColMajor>(r, c))));
    CALL_SUBTEST_2((sparse_basic(SparseMatrix<std::complex<double>, RowMajor>(r, c))));
    CALL_SUBTEST_2((sparse_basic(SparseMatrix<float, RowMajor>(r, c))));
    CALL_SUBTEST_2((sparse_basic(SparseMatrix<float, ColMajor>(r, c))));
    CALL_SUBTEST_3((sparse_basic(SparseMatrix<double, ColMajor>(r, c))));
    CALL_SUBTEST_3((sparse_basic(SparseMatrix<double, RowMajor>(r, c))));
    CALL_SUBTEST_4((sparse_basic(SparseMatrix<double, ColMajor, long int>(r, c))));
    CALL_SUBTEST_4((sparse_basic(SparseMatrix<double, RowMajor, long int>(r, c))));

    r = Eigen::internal::random<int>(1, 100);
    c = Eigen::internal::random<int>(1, 100);
    if (Eigen::internal::random<int>(0, 3) == 0) {
      r = c;  // check square matrices in 25% of tries
    }

    CALL_SUBTEST_5((sparse_basic(SparseMatrix<double, ColMajor, short int>(short(r), short(c)))));
    CALL_SUBTEST_5((sparse_basic(SparseMatrix<double, RowMajor, short int>(short(r), short(c)))));
  }

  // Regression test for bug 900: (manually insert higher values here, if you have enough RAM):
  CALL_SUBTEST_5((big_sparse_triplet<SparseMatrix<float, RowMajor, int>>(10000, 10000, 0.125)));
  CALL_SUBTEST_5((big_sparse_triplet<SparseMatrix<double, ColMajor, long int>>(10000, 10000, 0.125)));

  CALL_SUBTEST_5(bug1105<0>());
  CALL_SUBTEST_2((sparse_reserve_overflow<ColMajor, Index>()));
  CALL_SUBTEST_2((sparse_reserve_overflow<RowMajor, Index>()));
  CALL_SUBTEST_2((sparse_reserve_overflow<ColMajor, short>()));
  CALL_SUBTEST_2((sparse_reserve_overflow<RowMajor, short>()));
  CALL_SUBTEST_2((sparse_reserve_bad_alloc<ColMajor>()));
  CALL_SUBTEST_2((sparse_reserve_bad_alloc<RowMajor>()));
  CALL_SUBTEST_2((sparse_resize_invalid_sizes<ColMajor>()));
  CALL_SUBTEST_2((sparse_resize_invalid_sizes<RowMajor>()));
  CALL_SUBTEST_2((sparse_insert_narrow_index<ColMajor>()));
  CALL_SUBTEST_2((sparse_insert_narrow_index<RowMajor>()));
  CALL_SUBTEST_2((sparse_insert_full_index_range<ColMajor>()));
  CALL_SUBTEST_2((sparse_insert_full_index_range<RowMajor>()));
  CALL_SUBTEST_2((sparse_append_full_index_range<ColMajor>()));
  CALL_SUBTEST_2((sparse_append_full_index_range<RowMajor>()));
  CALL_SUBTEST_2((sparse_copy_narrow_inner_index<ColMajor, ColMajor>()));
  CALL_SUBTEST_2((sparse_copy_narrow_inner_index<ColMajor, RowMajor>()));
  CALL_SUBTEST_2((sparse_copy_narrow_inner_index<RowMajor, ColMajor>()));
  CALL_SUBTEST_2((sparse_copy_narrow_inner_index<RowMajor, RowMajor>()));
  CALL_SUBTEST_2((sparse_insert_narrow_inner_index<ColMajor>()));
  CALL_SUBTEST_2((sparse_insert_narrow_inner_index<RowMajor>()));
  CALL_SUBTEST_2((sparse_triplets_narrow_inner_index<ColMajor>()));
  CALL_SUBTEST_2((sparse_triplets_narrow_inner_index<RowMajor>()));
  CALL_SUBTEST_2(sparse_vector_narrow_inner_index());
  CALL_SUBTEST_2(sparse_compare_print_narrow_index());
  CALL_SUBTEST_2(compressed_storage_resize_factor<0>());
  CALL_SUBTEST_1((sparse_shift_moves<ColMajor>()));
  CALL_SUBTEST_1((sparse_shift_moves<RowMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<false, 1, ColMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<false, 1, RowMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<false, 0, ColMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<false, 0, RowMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<true, 0, ColMajor>()));
  CALL_SUBTEST_1((sparse_shift_copy_only<true, 0, RowMajor>()));
  CALL_SUBTEST_1((sparse_isapprox_extreme_scales<float, ColMajor>()));
  CALL_SUBTEST_1((sparse_isapprox_extreme_scales<double, RowMajor>()));
  CALL_SUBTEST_1((sparse_isapprox_extreme_scales<std::complex<double>, ColMajor>()));
  CALL_SUBTEST_1(sparse_sub_assign_eigenbase<0>());
  CALL_SUBTEST_1(sparse_assign_diagonal_other_scalar<ColMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_other_scalar<RowMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased<ColMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased<RowMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased_missing<ColMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased_missing<RowMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_no_malloc<ColMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_no_malloc<RowMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased_map<ColMajor>());
  CALL_SUBTEST_1(sparse_assign_diagonal_aliased_map<RowMajor>());
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST_1((sparse_assign_aliased_selfadjoint_view<double, ColMajor>()));
    CALL_SUBTEST_1((sparse_assign_aliased_selfadjoint_view<std::complex<double>, RowMajor>()));
  }
  CALL_SUBTEST_1(compressed_storage_iterator_assignment<0>());
  CALL_SUBTEST_1(sparsity_pattern_ref_sparse_expressions<0>());
  CALL_SUBTEST_1(materialize_at_plus_a_pattern_basic<0>());
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST_1(materialize_at_plus_a_pattern_random<0>());
    CALL_SUBTEST_1(materialize_selfadjoint_pattern_lower_upper<0>());
  }
}
#endif
