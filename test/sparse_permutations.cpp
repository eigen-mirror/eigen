// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011-2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

static long int nb_transposed_copies;
#define EIGEN_SPARSE_TRANSPOSED_COPY_PLUGIN \
  { nb_transposed_copies++; }
#define VERIFY_TRANSPOSITION_COUNT(XPR, N)                                                                  \
  {                                                                                                         \
    nb_transposed_copies = 0;                                                                               \
    XPR;                                                                                                    \
    if (nb_transposed_copies != N) std::cerr << "nb_transposed_copies == " << nb_transposed_copies << "\n"; \
    VERIFY((#XPR) && nb_transposed_copies == N);                                                            \
  }

static long int nb_temporaries;
#define EIGEN_SPARSE_CREATE_TEMPORARY_PLUGIN \
  { nb_temporaries++; }
#define VERIFY_TEMPORARY_COUNT(XPR, N)                                                    \
  {                                                                                       \
    nb_temporaries = 0;                                                                   \
    XPR;                                                                                  \
    if (nb_temporaries != N) std::cerr << "nb_temporaries == " << nb_temporaries << "\n"; \
    VERIFY((#XPR) && nb_temporaries == N);                                                \
  }

#include <cstdint>
#include "sparse.h"
#include "sparse_test_helpers.h"

template <typename T>
bool is_sorted(const T& mat) {
  for (Index k = 0; k < mat.outerSize(); ++k) {
    Index prev = -1;
    for (typename T::InnerIterator it(mat, k); it; ++it) {
      if (prev >= it.index()) return false;
      prev = internal::convert_index<Index>(it.index());
    }
  }
  return true;
}

template <typename T>
typename internal::nested_eval<T, 1>::type eval(const T& xpr) {
  VERIFY(int(internal::nested_eval<T, 1>::type::Flags & RowMajorBit) ==
         int(internal::evaluator<T>::Flags & RowMajorBit));
  return xpr;
}

template <int OtherStorage, typename SparseMatrixType>
void sparse_permutations(const SparseMatrixType& ref) {
  const Index rows = ref.rows();
  const Index cols = ref.cols();
  using Scalar = typename SparseMatrixType::Scalar;
  using StorageIndex = typename SparseMatrixType::StorageIndex;
  using OtherSparseMatrixType = SparseMatrix<Scalar, OtherStorage, StorageIndex>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using VectorI = Matrix<StorageIndex, Dynamic, 1>;
  //   bool IsRowMajor1 = SparseMatrixType::IsRowMajor;
  //   bool IsRowMajor2 = OtherSparseMatrixType::IsRowMajor;

  double density = (std::max)(8. / static_cast<double>(rows * cols), 0.01);

  SparseMatrixType mat(rows, cols), up(rows, cols), lo(rows, cols);
  OtherSparseMatrixType res;
  DenseMatrix mat_d = DenseMatrix::Zero(rows, cols), up_sym_d, lo_sym_d, res_d;

  initSparse<Scalar>(density, mat_d, mat, 0);

  up = mat.template triangularView<Upper>();
  lo = mat.template triangularView<Lower>();

  up_sym_d = mat_d.template selfadjointView<Upper>();
  lo_sym_d = mat_d.template selfadjointView<Lower>();

  VERIFY_IS_APPROX(mat, mat_d);
  VERIFY_IS_APPROX(up, DenseMatrix(mat_d.template triangularView<Upper>()));
  VERIFY_IS_APPROX(lo, DenseMatrix(mat_d.template triangularView<Lower>()));

  PermutationMatrix<Dynamic> p, p_null;
  VectorI pi;
  randomPermutationVector(pi, cols);
  p.indices() = pi;

  VERIFY(is_sorted(::eval(mat * p)));
  VERIFY(is_sorted(res = mat * p));
  VERIFY_TRANSPOSITION_COUNT(::eval(mat * p), 0);
  VERIFY_TEMPORARY_COUNT(::eval(mat * p), 1)
  res_d = mat_d * p;
  VERIFY(res.isApprox(res_d) && "mat*p");

  VERIFY(is_sorted(::eval(p * mat)));
  VERIFY(is_sorted(res = p * mat));
  VERIFY_TRANSPOSITION_COUNT(::eval(p * mat), 0);
  VERIFY_TEMPORARY_COUNT(::eval(p * mat), 1);
  res_d = p * mat_d;
  VERIFY(res.isApprox(res_d) && "p*mat");

  VERIFY(is_sorted((mat * p).eval()));
  VERIFY(is_sorted(res = mat * p.inverse()));
  VERIFY_TRANSPOSITION_COUNT(::eval(mat * p.inverse()), 0);
  VERIFY_TEMPORARY_COUNT(::eval(mat * p.inverse()), 1);
  res_d = mat * p.inverse();
  VERIFY(res.isApprox(res_d) && "mat*inv(p)");

  VERIFY(is_sorted((p * mat + p * mat).eval()));
  VERIFY(is_sorted(res = p.inverse() * mat));
  VERIFY_TRANSPOSITION_COUNT(::eval(p.inverse() * mat), 0);
  VERIFY_TEMPORARY_COUNT(::eval(p.inverse() * mat), 1);
  res_d = p.inverse() * mat_d;
  VERIFY(res.isApprox(res_d) && "inv(p)*mat");

  //

  VERIFY(is_sorted((p * mat * p.inverse()).eval()));
  VERIFY(is_sorted(res = mat.twistedBy(p)));
  VERIFY_TRANSPOSITION_COUNT(::eval(p * mat * p.inverse()), 0);
  res_d = (p * mat_d) * p.inverse();
  VERIFY(res.isApprox(res_d) && "p*mat*inv(p)");

  VERIFY(is_sorted(res = mat.template selfadjointView<Upper>().twistedBy(p_null)));
  res_d = up_sym_d;
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper to full");

  VERIFY(is_sorted(res = mat.template selfadjointView<Lower>().twistedBy(p_null)));
  res_d = lo_sym_d;
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower to full");

  VERIFY(is_sorted(res = up.template selfadjointView<Upper>().twistedBy(p_null)));
  res_d = up_sym_d;
  VERIFY(res.isApprox(res_d) && "upper selfadjoint to full");

  VERIFY(is_sorted(res = lo.template selfadjointView<Lower>().twistedBy(p_null)));
  res_d = lo_sym_d;
  VERIFY(res.isApprox(res_d) && "lower selfadjoint full");

  VERIFY(is_sorted(res = mat.template selfadjointView<Upper>()));
  res_d = up_sym_d;
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper to full");

  VERIFY(is_sorted(res = mat.template selfadjointView<Lower>()));
  res_d = lo_sym_d;
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower to full");

  VERIFY(is_sorted(res = up.template selfadjointView<Upper>()));
  res_d = up_sym_d;
  VERIFY(res.isApprox(res_d) && "upper selfadjoint to full");

  VERIFY(is_sorted(res = lo.template selfadjointView<Lower>()));
  res_d = lo_sym_d;
  VERIFY(res.isApprox(res_d) && "lower selfadjoint full");

  res.template selfadjointView<Upper>() = mat.template selfadjointView<Upper>();
  res_d = up_sym_d.template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper to upper");

  res.template selfadjointView<Lower>() = mat.template selfadjointView<Upper>();
  res_d = up_sym_d.template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper to lower");

  res.template selfadjointView<Upper>() = mat.template selfadjointView<Lower>();
  res_d = lo_sym_d.template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower to upper");

  res.template selfadjointView<Lower>() = mat.template selfadjointView<Lower>();
  res_d = lo_sym_d.template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower to lower");

  res.template selfadjointView<Upper>() = mat.template selfadjointView<Upper>().twistedBy(p);
  res_d = ((p * up_sym_d) * p.inverse()).eval().template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper twisted to upper");

  res.template selfadjointView<Upper>() = mat.template selfadjointView<Lower>().twistedBy(p);
  res_d = ((p * lo_sym_d) * p.inverse()).eval().template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower twisted to upper");

  res.template selfadjointView<Lower>() = mat.template selfadjointView<Lower>().twistedBy(p);
  res_d = ((p * lo_sym_d) * p.inverse()).eval().template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower twisted to lower");

  res.template selfadjointView<Lower>() = mat.template selfadjointView<Upper>().twistedBy(p);
  res_d = ((p * up_sym_d) * p.inverse()).eval().template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper twisted to lower");

  res.template selfadjointView<Upper>() = up.template selfadjointView<Upper>().twistedBy(p);
  res_d = ((p * up_sym_d) * p.inverse()).eval().template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "upper selfadjoint twisted to upper");

  res.template selfadjointView<Upper>() = lo.template selfadjointView<Lower>().twistedBy(p);
  res_d = ((p * lo_sym_d) * p.inverse()).eval().template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "lower selfadjoint twisted to upper");

  res.template selfadjointView<Lower>() = lo.template selfadjointView<Lower>().twistedBy(p);
  res_d = ((p * lo_sym_d) * p.inverse()).eval().template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "lower selfadjoint twisted to lower");

  res.template selfadjointView<Lower>() = up.template selfadjointView<Upper>().twistedBy(p);
  res_d = ((p * up_sym_d) * p.inverse()).eval().template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "upper selfadjoint twisted to lower");

  // A symmetric matrix with both triangles stored, viewed as Upper | Lower: only one triangle may be copied, so
  // each off-diagonal entry appears once.
  const SparseMatrixType sym = mat + SparseMatrixType(mat.adjoint());
  const DenseMatrix sym_d = mat_d + mat_d.adjoint();
  const DenseMatrix sym_twisted_d = ((p * sym_d) * p.inverse()).eval();
  Index sym_triangle_nonzeros = 0;
  for (Index k = 0; k < sym.outerSize(); ++k)
    for (typename SparseMatrixType::InnerIterator it(sym, k); it; ++it)
      if (it.row() <= it.col()) ++sym_triangle_nonzeros;

  res.template selfadjointView<Upper>() = sym.template selfadjointView<Upper | Lower>().twistedBy(p_null);
  res_d = sym_d.template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "both selfadjoint to upper");
  VERIFY_IS_EQUAL(res.nonZeros(), sym_triangle_nonzeros);

  res.template selfadjointView<Lower>() = sym.template selfadjointView<Upper | Lower>().twistedBy(p_null);
  res_d = sym_d.template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "both selfadjoint to lower");
  VERIFY_IS_EQUAL(res.nonZeros(), sym_triangle_nonzeros);

  res.template selfadjointView<Upper>() = sym.template selfadjointView<Upper | Lower>().twistedBy(p);
  res_d = sym_twisted_d.template triangularView<Upper>();
  VERIFY(res.isApprox(res_d) && "both selfadjoint twisted to upper");
  VERIFY_IS_EQUAL(res.nonZeros(), sym_triangle_nonzeros);

  res.template selfadjointView<Lower>() = sym.template selfadjointView<Upper | Lower>().twistedBy(p);
  res_d = sym_twisted_d.template triangularView<Lower>();
  VERIFY(res.isApprox(res_d) && "both selfadjoint twisted to lower");
  VERIFY_IS_EQUAL(res.nonZeros(), sym_triangle_nonzeros);

  VERIFY(is_sorted(res = sym.template selfadjointView<Upper | Lower>().twistedBy(p)));
  VERIFY(res.isApprox(sym_twisted_d) && "both selfadjoint twisted to full");

  VERIFY(is_sorted(res = mat.template selfadjointView<Upper>().twistedBy(p)));
  res_d = (p * up_sym_d) * p.inverse();
  VERIFY(res.isApprox(res_d) && "full selfadjoint upper twisted to full");

  VERIFY(is_sorted(res = mat.template selfadjointView<Lower>().twistedBy(p)));
  res_d = (p * lo_sym_d) * p.inverse();
  VERIFY(res.isApprox(res_d) && "full selfadjoint lower twisted to full");

  VERIFY(is_sorted(res = up.template selfadjointView<Upper>().twistedBy(p)));
  res_d = (p * up_sym_d) * p.inverse();
  VERIFY(res.isApprox(res_d) && "upper selfadjoint twisted to full");

  VERIFY(is_sorted(res = lo.template selfadjointView<Lower>().twistedBy(p)));
  res_d = (p * lo_sym_d) * p.inverse();
  VERIFY(res.isApprox(res_d) && "lower selfadjoint twisted to full");
}

// A narrow StorageIndex bounds the stored indices, not the dimensions: n exceeds its range, while every stored index
// fits. The storage-order copy and both selfadjoint copies visit all n outer vectors.
template <int SrcOrder, int DstOrder>
void sparse_permutations_narrow_index() {
  using StorageIndex = short;
  using DstMatrix = SparseMatrix<double, DstOrder, StorageIndex>;
  const Index n = Index(NumTraits<StorageIndex>::highest()) + 1000;
  const std::vector<Triplet<double, StorageIndex>> entries = {{1, 1, 1.0}, {3, 1, 2.0}};
  SparseMatrix<double, SrcOrder, StorageIndex> lower(n, n);
  lower.setFromTriplets(entries.begin(), entries.end());

  const DstMatrix copy = lower;
  VERIFY_IS_EQUAL(copy.nonZeros(), 2);
  VERIFY_IS_EQUAL(copy.coeff(1, 1), 1.0);
  VERIFY_IS_EQUAL(copy.coeff(3, 1), 2.0);

  const DstMatrix full = lower.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(full.nonZeros(), 3);
  VERIFY_IS_EQUAL(full.coeff(1, 1), 1.0);
  VERIFY_IS_EQUAL(full.coeff(3, 1), 2.0);
  VERIFY_IS_EQUAL(full.coeff(1, 3), 2.0);
  VERIFY(is_sorted(full));

  DstMatrix upper(n, n);
  upper.template selfadjointView<Upper>() = lower.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(upper.nonZeros(), 2);
  VERIFY_IS_EQUAL(upper.coeff(1, 1), 1.0);
  VERIFY_IS_EQUAL(upper.coeff(1, 3), 2.0);

  // An entry in an outer vector beyond highest(): only its inner index has to fit, in the source and the destination.
  constexpr int SrcMode = SrcOrder == ColMajor ? Upper : Lower;
  constexpr int DstMode = DstOrder == ColMajor ? Upper : Lower;
  const Index last = n - 1;
  SparseMatrix<double, SrcOrder, StorageIndex> far(n, n);
  insert_by_outer(far, last, 1) = 2.0;
  far.makeCompressed();
  DstMatrix dst(n, n);
  dst.template selfadjointView<DstMode>() = far.template selfadjointView<SrcMode>();
  VERIFY_IS_EQUAL(dst.nonZeros(), 1);
  VERIFY_IS_EQUAL(coeff_by_outer(dst, last, 1), 2.0);

  // Viewed as Upper | Lower, the full copy keeps the entry in its outer vector, so with matching storage orders its
  // inner index still fits.
  if (int(SrcOrder) == int(DstOrder)) {
    const DstMatrix farFull = far.template selfadjointView<Upper | Lower>();
    VERIFY_IS_EQUAL(farFull.nonZeros(), 1);
    VERIFY_IS_EQUAL(coeff_by_outer(farFull, last, 1), 2.0);
  }
}

// Selfadjoint copies into a destination whose StorageIndex differs from the source's. The scaled expression has a third
// one: its StorageIndex is Index.
template <int SrcOrder, int DstOrder, typename SrcIndex, typename DstIndex>
void sparse_selfadjoint_mixed_index() {
  using Scalar = std::complex<double>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  using DstMatrix = SparseMatrix<Scalar, DstOrder, DstIndex>;
  const Index n = internal::random<Index>(1, 20);
  DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.5).select(DenseMat::Random(n, n), Scalar(0));
  D.diagonal() = D.diagonal().real().template cast<Scalar>();
  const SparseMatrix<Scalar, SrcOrder, SrcIndex> A = D.sparseView();
  const DenseMat full = D.template selfadjointView<Lower>();
  PermutationMatrix<Dynamic, Dynamic, SrcIndex> p(n);
  p.setIdentity();
  for (Index i = 0; i < n; ++i) std::swap(p.indices()(i), p.indices()(internal::random<Index>(0, n - 1)));
  const DenseMat P = p.toDenseMatrix().template cast<Scalar>();
  const DenseMat twisted = P * full * P.transpose();

  DstMatrix R;
  auto check = [&](const DenseMat& expected) {
    VERIFY(is_sorted(R));
    VERIFY_IS_APPROX(DenseMat(R), expected);
  };
  R = A.template selfadjointView<Lower>();
  check(full);
  R = (Scalar(2) * A).template selfadjointView<Lower>();
  check(Scalar(2) * full);
  R += A.template selfadjointView<Lower>();
  check(Scalar(3) * full);
  R -= (Scalar(2) * A).template selfadjointView<Lower>();
  check(full);
  R = A.template selfadjointView<Lower>().twistedBy(p);
  check(twisted);
  R = A.twistedBy(p);
  check(P * D * P.transpose());

  // A triangle-to-triangle copy does not sort the inner indices.
  R.resize(n, n);
  R.template selfadjointView<Upper>() = A.template selfadjointView<Lower>();
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(full.template triangularView<Upper>()));
  R.template selfadjointView<Lower>() = (Scalar(2) * A).template selfadjointView<Lower>();
  VERIFY_IS_APPROX(DenseMat(R), Scalar(2) * DenseMat(full.template triangularView<Lower>()));
  R.template selfadjointView<Upper>() = A.template selfadjointView<Lower>().twistedBy(p);
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(twisted.template triangularView<Upper>()));
}

#ifdef EIGEN_EXCEPTIONS
template <typename DstMatrix, typename Assign>
void verify_bad_alloc_keeps(DstMatrix& dst, Assign assign) {
  const MatrixXd before = dst;
  bool threw = false;
  try {
    assign();
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  VERIFY(threw);
  VERIFY_IS_EQUAL(dst.rows(), before.rows());
  VERIFY((MatrixXd(dst).array() == before.array()).all());
}
#endif

// Selfadjoint copies into a destination with a narrower StorageIndex. The entry count and every stored inner index must
// fit it, or std::bad_alloc is thrown and the destination keeps its contents. The dimension may exceed its range.
template <int SrcOrder, int DstOrder>
void sparse_selfadjoint_narrow_destination() {
#ifdef EIGEN_EXCEPTIONS
  using SrcMatrix = SparseMatrix<double, SrcOrder, int>;
  using DstMatrix = SparseMatrix<double, DstOrder, signed char>;
  const Index n = 257;
  const auto lowerFrom = [](Index size, const std::vector<Triplet<double, int>>& entries) {
    SrcMatrix m(size, size);
    m.setFromTriplets(entries.begin(), entries.end());
    return m;
  };
  const auto fullOf = [](const SrcMatrix& m) { return MatrixXd(MatrixXd(m).selfadjointView<Lower>()); };
  const auto upperOf = [&](const SrcMatrix& m) { return MatrixXd(fullOf(m).template triangularView<Upper>()); };
  const auto verifyFits = [&](const SrcMatrix& m) {
    DstMatrix full = m.template selfadjointView<Lower>();
    VERIFY(is_sorted(full));
    VERIFY_IS_EQUAL(MatrixXd(full), fullOf(m));
    DstMatrix upper(m.rows(), m.cols());
    upper.template selfadjointView<Upper>() = m.template selfadjointView<Lower>();
    VERIFY_IS_EQUAL(MatrixXd(upper), upperOf(m));
  };
  const auto verifyThrows = [&](const SrcMatrix& m) {
    DstMatrix dst(m.rows(), m.cols());
    dst.insert(1, 1) = 7.0;
    verify_bad_alloc_keeps(dst, [&] { dst = m.template selfadjointView<Lower>(); });
    verify_bad_alloc_keeps(dst, [&] { dst.template selfadjointView<Upper>() = m.template selfadjointView<Lower>(); });
  };

  // Every stored coordinate below highest() = 127, in a 257 x 257 matrix.
  verifyFits(lowerFrom(n, {{5, 1, 1.0}, {100, 100, 2.0}, {127, 3, 3.0}}));
  // A stored inner index of 256.
  verifyThrows(lowerFrom(n, {{256, 256, 1.0}}));
  // The twist moves an entry at (0, 0) to (256, 256).
  {
    const SrcMatrix m = lowerFrom(n, {{0, 0, 1.0}});
    PermutationMatrix<Dynamic, Dynamic, int> p(n);
    p.setIdentity();
    std::swap(p.indices()(0), p.indices()(n - 1));
    DstMatrix dst(n, n);
    dst.insert(1, 1) = 7.0;
    verify_bad_alloc_keeps(dst, [&] { dst = m.template selfadjointView<Lower>().twistedBy(p); });
    verify_bad_alloc_keeps(
        dst, [&] { dst.template selfadjointView<Upper>() = m.template selfadjointView<Lower>().twistedBy(p); });
  }
  // A.twistedBy(p) copies all of A: only the coordinate that the destination stores as an inner index must fit.
  {
    PermutationMatrix<Dynamic, Dynamic, int> p(n);
    p.setIdentity();
    const int narrow = 5, wide = 200;  // wide exceeds highest() = 127
    const bool colMajor = DstOrder == ColMajor;
    const SrcMatrix fits = lowerFrom(n, {{colMajor ? narrow : wide, colMajor ? wide : narrow, 1.0}});
    DstMatrix twisted;
    twisted = fits.twistedBy(p);
    VERIFY_IS_EQUAL(MatrixXd(twisted), MatrixXd(fits));
    const SrcMatrix m = lowerFrom(n, {{colMajor ? wide : narrow, colMajor ? narrow : wide, 1.0}});
    DstMatrix dst(n, n);
    dst.insert(1, 1) = 7.0;
    verify_bad_alloc_keeps(dst, [&] { dst = m.twistedBy(p); });
  }

  // Entry counts: the full copy of 63 strictly lower and k diagonal entries holds 126 + k; the triangle copy of a lower
  // triangle with m entries holds m.
  std::vector<Triplet<double, int>> strict;
  for (int j = 0; j < 12; ++j)
    for (int i = j + 1; i < 12 && strict.size() < 63; ++i) strict.emplace_back(i, j, 1.0 + i + j);
  std::vector<Triplet<double, int>> entries = strict;
  entries.emplace_back(0, 0, 1.0);
  {
    const SrcMatrix m = lowerFrom(12, entries);  // 127 in the full copy
    DstMatrix full = m.template selfadjointView<Lower>();
    VERIFY_IS_EQUAL(full.nonZeros(), 127);
    VERIFY_IS_EQUAL(MatrixXd(full), fullOf(m));
  }
  entries.emplace_back(1, 1, 2.0);
  {
    const SrcMatrix m = lowerFrom(12, entries);  // 128 in the full copy
    DstMatrix dst(12, 12);
    dst.insert(1, 1) = 7.0;
    verify_bad_alloc_keeps(dst, [&] { dst = m.template selfadjointView<Lower>(); });
  }
  std::vector<Triplet<double, int>> triangle;
  for (int j = 0; j < 16; ++j)
    for (int i = j; i < 16 && triangle.size() < 127; ++i) triangle.emplace_back(i, j, 1.0 + i + j);
  {
    const SrcMatrix m = lowerFrom(16, triangle);
    DstMatrix upper(16, 16);
    upper.template selfadjointView<Upper>() = m.template selfadjointView<Lower>();
    VERIFY_IS_EQUAL(upper.nonZeros(), 127);
    VERIFY_IS_EQUAL(MatrixXd(upper), upperOf(m));
  }
  triangle.emplace_back(15, 15, 1.0);
  {
    const SrcMatrix m = lowerFrom(16, triangle);
    DstMatrix dst(16, 16);
    dst.insert(1, 1) = 7.0;
    verify_bad_alloc_keeps(dst, [&] { dst.template selfadjointView<Upper>() = m.template selfadjointView<Lower>(); });
  }
#endif
}

template <typename Scalar>
void sparse_permutations_all(int size) {
  CALL_SUBTEST((sparse_permutations<ColMajor>(SparseMatrix<Scalar, ColMajor>(size, size))));
  CALL_SUBTEST((sparse_permutations<ColMajor>(SparseMatrix<Scalar, RowMajor>(size, size))));
  CALL_SUBTEST((sparse_permutations<RowMajor>(SparseMatrix<Scalar, ColMajor>(size, size))));
  CALL_SUBTEST((sparse_permutations<RowMajor>(SparseMatrix<Scalar, RowMajor>(size, size))));
}

// Products of permutations with a sparse matrix and with products of one, for both storage orders of the matrix and of
// the destination, against a dense reference.
template <int SrcOrder, int DstOrder>
void sparse_permutation_products() {
  using SrcMatrix = SparseMatrix<double, SrcOrder>;
  using DstMatrix = SparseMatrix<double, DstOrder>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  using Perm = PermutationMatrix<Dynamic, Dynamic, int>;
  const Index n = internal::random<Index>(1, 20);
  DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.3).select(DenseMat::Random(n, n), 0.0);
  SrcMatrix A = D.sparseView();
  Perm p(n), q(n);
  p.setIdentity();
  q.setIdentity();
  for (Index i = 0; i < n; ++i) {
    std::swap(p.indices()(i), p.indices()(internal::random<Index>(0, n - 1)));
    std::swap(q.indices()(i), q.indices()(internal::random<Index>(0, n - 1)));
  }
  const DenseMat P = p.toDenseMatrix().cast<double>(), Q = q.toDenseMatrix().cast<double>();
  DstMatrix R;
  auto check = [&](const DenseMat& expected) {
    VERIFY(is_sorted(R));
    VERIFY_IS_APPROX(DenseMat(R), expected);
  };

  R = p * A;
  check(P * D);
  R = A * q;
  check(D * Q);
  R = p.inverse() * A;
  check(P.transpose() * D);
  R = A * q.transpose();
  check(D * Q.transpose());
  R = p * A * q;
  check(P * D * Q);
  R = (p * A) * q;
  check(P * D * Q);
  R = p * (A * q);
  check(P * D * Q);
  R = p * A * p.transpose();
  check(P * D * P.transpose());
  R = p.inverse() * A * q.inverse();
  check(P.transpose() * D * Q.transpose());
  R = p.transpose() * (A * p);
  check(P.transpose() * D * P);
  R = (p * A) * p.inverse();
  check(P * D * P.transpose());
  R = (p * A * q) * p.inverse();
  check(P * D * Q * P.transpose());
  R = p * (2.0 * A) * q;
  check(P * (2.0 * D) * Q);
  R = (A * q).eval() * p;
  check(D * Q * P);

  R = A.twistedBy(p);
  check(P * D * P.transpose());
}

// Checks a sparse-permutation product nested in other expressions, which traverse it in the storage order that
// its traits report, into a destination of each storage order.
template <int DstOrder, typename Xpr, typename DenseMat>
void check_nested_permutation_product(const Xpr& xpr, const DenseMat& expected) {
  using Scalar = typename Xpr::Scalar;
  using DstMatrix = SparseMatrix<Scalar, DstOrder, typename Xpr::StorageIndex>;
  using DenseVec = Matrix<Scalar, Dynamic, 1>;
  const Index rows = expected.rows(), cols = expected.cols();
  VERIFY_IS_EQUAL(xpr.rows(), rows);
  VERIFY_IS_EQUAL(xpr.cols(), cols);
  DstMatrix R;
  auto check = [&](const DenseMat& reference) {
    VERIFY(is_sorted(R));
    VERIFY_IS_APPROX(DenseMat(R), reference);
  };

  R = xpr + xpr;
  check(expected + expected);
  R = Scalar(2) * xpr;
  check(Scalar(2) * expected);
  R = xpr.transpose();
  check(expected.transpose());
  R = xpr.cwiseProduct(xpr);
  check(expected.cwiseProduct(expected));

  DenseMat upper = expected;
  for (Index j = 0; j < cols; ++j) upper.col(j).tail(rows - numext::mini(rows, j + 1)).setZero();
  R = xpr.template triangularView<Upper>();
  check(upper);

  const Index r0 = internal::random<Index>(0, rows - 1), c0 = internal::random<Index>(0, cols - 1);
  const Index nr = internal::random<Index>(1, rows - r0), nc = internal::random<Index>(1, cols - c0);
  R = xpr.block(r0, c0, nr, nc);
  check(expected.block(r0, c0, nr, nc));
  R = xpr.col(c0);
  check(expected.col(c0));
  R = xpr.row(r0);
  check(expected.row(r0));

  const DenseVec left = DenseVec::Random(rows), right = DenseVec::Random(cols);
  R = left.asDiagonal() * xpr;
  check(left.asDiagonal() * expected);
  R = xpr * right.asDiagonal();
  check(expected * right.asDiagonal());

  VERIFY_IS_EQUAL(bool(internal::traits<Xpr>::Flags & RowMajorBit),
                  bool(internal::evaluator<Xpr>::Flags & RowMajorBit));
}

template <typename Xpr, typename DenseMat>
void check_nested_permutation_product(const Xpr& xpr, const DenseMat& expected) {
  check_nested_permutation_product<ColMajor>(xpr, expected);
  check_nested_permutation_product<RowMajor>(xpr, expected);
}

template <int Order, typename StorageIndex>
void sparse_permutation_nesting() {
  using SparseType = SparseMatrix<double, Order, StorageIndex>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  using Perm = PermutationMatrix<Dynamic, Dynamic, int>;
  const Index n = internal::random<Index>(1, 20);
  DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.3).select(DenseMat::Random(n, n), 0.0);
  const SparseType A = D.sparseView();
  VectorXi pi, qi;
  randomPermutationVector(pi, n);
  randomPermutationVector(qi, n);
  const Perm p(pi), q(qi);
  const DenseMat P = p.toDenseMatrix().template cast<double>(), Q = q.toDenseMatrix().template cast<double>();

  check_nested_permutation_product(A * q, DenseMat(D * Q));
  check_nested_permutation_product(p * A, DenseMat(P * D));
  check_nested_permutation_product(A * q.inverse(), DenseMat(D * Q.transpose()));
  check_nested_permutation_product(p.transpose() * A, DenseMat(P.transpose() * D));
  check_nested_permutation_product(A * qi.asPermutation(), DenseMat(D * Q));
  check_nested_permutation_product(Map<Perm>(pi.data(), n) * A, DenseMat(P * D));
  // Operands whose storage order is not that of the matrix they are built from.
  check_nested_permutation_product(A.transpose() * q, DenseMat(D.transpose() * Q));
  check_nested_permutation_product(p * A.transpose(), DenseMat(P * D.transpose()));
  check_nested_permutation_product(p * (2.0 * A), DenseMat(P * (2.0 * D)));
  check_nested_permutation_product(p * A * q, DenseMat(P * D * Q));
  check_nested_permutation_product(p * A * p.inverse(), DenseMat(P * D * P.transpose()));

  // A product whose size makes it a compile-time vector takes the order of that vector.
  PermutationMatrix<1> one;
  one.setIdentity();
  const SparseType row = D.row(0).sparseView(), col = D.col(0).sparseView();
  check_nested_permutation_product(one * row, DenseMat(D.row(0)));
  check_nested_permutation_product(col * one, DenseMat(D.col(0)));

  // The product has the storage order and the index type of its sparse operand, whatever the permutation's index
  // type, so that it combines with that operand and the evaluator can move the permuted matrix into place.
  using UnsignedPerm = PermutationMatrix<Dynamic, Dynamic, std::uint32_t>;
  using WidePerm = PermutationMatrix<Dynamic, Dynamic, long long>;
  const UnsignedPerm up(pi.template cast<std::uint32_t>());
  const WidePerm wp(pi.template cast<long long>());
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((A * q).eval())>, SparseType>::value));
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((p.inverse() * A).eval())>, SparseType>::value));
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((up * A).eval())>, SparseType>::value));
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((A * up.inverse()).eval())>, SparseType>::value));
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((wp * A).eval())>, SparseType>::value));
  STATIC_CHECK((std::is_same<internal::remove_all_t<decltype((A * wp).eval())>, SparseType>::value));
  SparseType R = A * q + A;
  VERIFY(is_sorted(R));
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(D * Q + D));
  R = A - p * A;
  VERIFY(is_sorted(R));
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(D - P * D));
  R = up * A + A;
  VERIFY(is_sorted(R));
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(P * D + D));
  R = A * up.inverse() + A;
  VERIFY(is_sorted(R));
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(D * P.transpose() + D));
  R = A - wp.inverse() * A;
  VERIFY(is_sorted(R));
  VERIFY_IS_APPROX(DenseMat(R), DenseMat(D - P.transpose() * D));
  check_nested_permutation_product(up * A, DenseMat(P * D));
  check_nested_permutation_product(A * up, DenseMat(D * P));
}

// Whether a and b store the same entries in the same order, whatever their index types.
template <typename SparseA, typename SparseB>
bool same_storage(const SparseA& a, const SparseB& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols() || a.nonZeros() != b.nonZeros()) return false;
  for (Index j = 0; j <= a.outerSize(); ++j)
    if (a.outerIndexPtr()[j] != b.outerIndexPtr()[j]) return false;
  for (Index k = 0; k < a.nonZeros(); ++k)
    if (a.innerIndexPtr()[k] != b.innerIndexPtr()[k] || a.valuePtr()[k] != b.valuePtr()[k]) return false;
  return true;
}

// A sparse matrix constructed from a permutation product, or from its eval(), holds the kernel's result, as one
// assigned from the product does, also when its index type differs from the operand's. A permutation of the outer
// index moves whole inner vectors and keeps their stored order, sorted or not; a permutation of the inner index sorts
// them.
template <int Order>
void sparse_permutation_construction_unsorted() {
  using SparseType = SparseMatrix<double, Order>;
  using OtherOrderSparse = SparseMatrix<double, Order == ColMajor ? RowMajor : ColMajor>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  const Index n = internal::random<Index>(2, 20);
  const DenseMat D = DenseMat::Random(n, n);
  SparseType A = D.sparseView();
  A.makeCompressed();
  for (Index j = 0; j < A.outerSize(); ++j) {
    std::reverse(A.innerIndexPtr() + A.outerIndexPtr()[j], A.innerIndexPtr() + A.outerIndexPtr()[j + 1]);
    std::reverse(A.valuePtr() + A.outerIndexPtr()[j], A.valuePtr() + A.outerIndexPtr()[j + 1]);
  }
  VERIFY(!is_sorted(A));
  VectorXi pi;
  randomPermutationVector(pi, n);
  const PermutationMatrix<Dynamic, Dynamic, int> p(pi);
  const DenseMat P = p.toDenseMatrix().template cast<double>();

  const SparseType right = A * p, left(p * A), rightInverse = A * p.inverse(), leftEval = (p * A).eval();
  SparseType assigned;
  assigned = A * p;
  VERIFY(same_storage(right, assigned));
  assigned = p * A;
  VERIFY(same_storage(left, assigned));
  VERIFY(same_storage(leftEval, assigned));
  VERIFY_IS_APPROX(DenseMat(right), DenseMat(D * P));
  VERIFY_IS_APPROX(DenseMat(left), DenseMat(P * D));
  VERIFY_IS_APPROX(DenseMat(rightInverse), DenseMat(D * P.transpose()));
  // The inner index is permuted by p on the left of a column-major matrix and on the right of a row-major one.
  VERIFY(is_sorted(Order == ColMajor ? left : right));

  using WideSparse = SparseMatrix<double, Order, long long>;
  const WideSparse wideRight = A * p, wideLeft(p * A);
  VERIFY(same_storage(wideRight, right));
  VERIFY(same_storage(wideLeft, left));
  WideSparse wideAssigned;
  wideAssigned = A * p;
  VERIFY(same_storage(wideAssigned, right));
  wideAssigned = p * A;
  VERIFY(same_storage(wideAssigned, left));

  const OtherOrderSparse rightOther(A * p);
  VERIFY(is_sorted(rightOther));
  VERIFY_IS_APPROX(DenseMat(rightOther), DenseMat(D * P));
}

// A permutation product built in a narrower destination index type: the entry count must fit that type, or the product
// throws std::bad_alloc before it writes anything. Each stored coordinate must fit too, but a dimension need not.
// For one storage order, A * p and p * A run the kernels that permute the outer and the inner index.
template <int Order>
void sparse_permutation_narrow_destination() {
  using Narrow = SparseMatrix<double, Order, signed char>;
  using Source = SparseMatrix<double, Order, int>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  using Perm = PermutationMatrix<Dynamic, Dynamic, int>;
  const Index highest = NumTraits<signed char>::highest();

  for (Index n = highest; n <= highest + 1; ++n) {
    Source A(n, n);
    for (Index k = 0; k < n; ++k) A.insert(k, k) = double(k + 1);
    A.makeCompressed();
    VectorXi pi;
    randomPermutationVector(pi, n);
    const Perm p(pi);
    const DenseMat D(A), P = p.toDenseMatrix().template cast<double>();
    if (n == highest) {
      const Narrow right = A * p, left(p * A);
      VERIFY_IS_EQUAL(right.nonZeros(), n);
      VERIFY_IS_EQUAL(left.nonZeros(), n);
      VERIFY_IS_EQUAL(DenseMat(right), DenseMat(D * P));
      VERIFY_IS_EQUAL(DenseMat(left), DenseMat(P * D));
    } else {
#ifdef EIGEN_EXCEPTIONS
      for (int side = 0; side < 2; ++side) {
        Narrow dst(2, 2);
        dst.insert(1, 0) = 3.0;
        bool threw = false;
        try {
          if (side == 0)
            dst = A * p;
          else
            dst = p * A;
        } catch (const std::bad_alloc&) {
          threw = true;
        }
        VERIFY(threw);
        VERIFY_IS_EQUAL(dst.rows(), 2);
        VERIFY_IS_EQUAL(dst.nonZeros(), 1);
        VERIFY_IS_EQUAL(dst.coeff(1, 0), 3.0);
      }
#endif
    }
  }

  // One outer vector of inner size 300, which signed char cannot index.
  const Index innerSize = 300;
  const Index rows = Order == ColMajor ? innerSize : 1, cols = Order == ColMajor ? 1 : innerSize;
  Perm identity1(1);
  identity1.setIdentity();
  Perm swap(innerSize);
  swap.setIdentity();
  std::swap(swap.indices()(5), swap.indices()(100));
  std::swap(swap.indices()(0), swap.indices()(256));

  // Permuting the outer index copies the inner coordinates.
  Source far(rows, cols);
  insert_by_outer(far, 0, 256) = 2.0;
  far.makeCompressed();
  if (Order == ColMajor) {
    VERIFY_RAISES_ASSERT(Narrow r = far * identity1);
  } else {
    VERIFY_RAISES_ASSERT(Narrow r = identity1 * far);
  }

  // Permuting the inner index maps them: 5 to 100 fits, 0 to 256 does not.
  Source near(rows, cols);
  insert_by_outer(near, 0, 5) = 4.0;
  near.makeCompressed();
  const Narrow moved = Order == ColMajor ? Narrow(swap * near) : Narrow(near * swap);
  VERIFY_IS_EQUAL(moved.nonZeros(), 1);
  VERIFY_IS_EQUAL(coeff_by_outer(moved, 0, 100), 4.0);
  Source low(rows, cols);
  insert_by_outer(low, 0, 0) = 5.0;
  low.makeCompressed();
  if (Order == ColMajor) {
    VERIFY_RAISES_ASSERT(Narrow r = swap * low);
  } else {
    VERIFY_RAISES_ASSERT(Narrow r = low * swap);
  }
}

EIGEN_DECLARE_TEST(sparse_permutations) {
  for (int i = 0; i < g_repeat; i++) {
    int s = Eigen::internal::random<int>(1, 50);
    CALL_SUBTEST_1((sparse_permutations_all<double>(s)));
    CALL_SUBTEST_2((sparse_permutations_all<std::complex<double>>(s)));
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((sparse_permutation_products<ColMajor, ColMajor>()));
    CALL_SUBTEST_1((sparse_permutation_products<ColMajor, RowMajor>()));
    CALL_SUBTEST_1((sparse_permutation_products<RowMajor, ColMajor>()));
    CALL_SUBTEST_1((sparse_permutation_products<RowMajor, RowMajor>()));
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((sparse_permutation_nesting<ColMajor, int>()));
    CALL_SUBTEST_1((sparse_permutation_nesting<RowMajor, int>()));
    CALL_SUBTEST_1((sparse_permutation_nesting<ColMajor, short>()));
    CALL_SUBTEST_1((sparse_permutation_nesting<RowMajor, long long>()));
    CALL_SUBTEST_1((sparse_permutation_construction_unsorted<ColMajor>()));
    CALL_SUBTEST_1((sparse_permutation_construction_unsorted<RowMajor>()));
    CALL_SUBTEST_1((sparse_permutation_narrow_destination<ColMajor>()));
    CALL_SUBTEST_1((sparse_permutation_narrow_destination<RowMajor>()));
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_2((sparse_selfadjoint_mixed_index<ColMajor, ColMajor, int, long long>()));
    CALL_SUBTEST_2((sparse_selfadjoint_mixed_index<ColMajor, RowMajor, long long, int>()));
    CALL_SUBTEST_2((sparse_selfadjoint_mixed_index<RowMajor, ColMajor, short, int>()));
    CALL_SUBTEST_2((sparse_selfadjoint_mixed_index<RowMajor, RowMajor, int, short>()));
  }
  CALL_SUBTEST_2((sparse_selfadjoint_narrow_destination<ColMajor, ColMajor>()));
  CALL_SUBTEST_2((sparse_selfadjoint_narrow_destination<ColMajor, RowMajor>()));
  CALL_SUBTEST_2((sparse_selfadjoint_narrow_destination<RowMajor, ColMajor>()));
  CALL_SUBTEST_2((sparse_selfadjoint_narrow_destination<RowMajor, RowMajor>()));
  CALL_SUBTEST_1((sparse_permutations_narrow_index<ColMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_permutations_narrow_index<ColMajor, RowMajor>()));
  CALL_SUBTEST_1((sparse_permutations_narrow_index<RowMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_permutations_narrow_index<RowMajor, RowMajor>()));

  VERIFY((std::is_same<
          internal::permutation_matrix_product<SparseMatrix<double>, OnTheRight, false, SparseShape>::ReturnType,
          internal::nested_eval<Product<SparseMatrix<double>, PermutationMatrix<Dynamic, Dynamic>, AliasFreeProduct>,
                                1>::type>::value));

  VERIFY((std::is_same<
          internal::permutation_matrix_product<SparseMatrix<double>, OnTheLeft, false, SparseShape>::ReturnType,
          internal::nested_eval<Product<PermutationMatrix<Dynamic, Dynamic>, SparseMatrix<double>, AliasFreeProduct>,
                                1>::type>::value));
}
