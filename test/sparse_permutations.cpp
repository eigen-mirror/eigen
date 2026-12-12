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
#include "MovableScalar.h"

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

// Copies of a self-adjoint view into a full matrix, for a source read through its arrays (a SparseMatrix, compressed or
// not, a Map, a Ref, a Transpose or an inner panel) or through its evaluator, against a dense reference. Vectors hold 0
// to 40 entries, around the length from which the vectors in the triangle are copied as blocks, and some have no
// diagonal entry. Each source is built from the triangle alone, whose longer vectors are copied as blocks, and with
// unrelated values in the other triangle, which the copy must ignore entry by entry.
template <typename Scalar, int SrcOrder, int DstOrder, typename StorageIndex, int Mode>
void sparse_selfadjoint_to_full() {
  using Src = SparseMatrix<Scalar, SrcOrder, StorageIndex>;
  using Dst = SparseMatrix<Scalar, DstOrder, StorageIndex>;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Index n = 90;
  const Index lengths[] = {0, 1, 3, 7, 8, 9, 20, 40};
  DenseMatrix triangle = DenseMatrix::Zero(n, n), other = DenseMatrix::Zero(n, n);
  for (Index j = 0; j < n; ++j) {
    Index length = lengths[j % 8];
    for (Index k = 0; k < length; ++k) {
      Index i = Mode == Lower ? j + k : j - k;
      if (i < 0 || i >= n || (i == j && j % 3 == 1)) continue;
      triangle(i, j) = i == j ? Scalar(internal::random<RealScalar>(1, 2)) : internal::random<Scalar>();
      if (i != j && k % 2 == 0) other(j, i) = internal::random<Scalar>();
    }
  }
  DenseMatrix full = triangle.template selfadjointView<Mode>();
  Index triangleNonZeros = (triangle.array() != Scalar(0)).count();
  Index diagonalNonZeros = (triangle.diagonal().array() != Scalar(0)).count();
  using SrcTransposed = SparseMatrix<Scalar, SrcOrder == ColMajor ? RowMajor : ColMajor, StorageIndex>;

  auto check = [&](const Dst& res, bool sorted) {
    VERIFY_IS_EQUAL(res.nonZeros(), 2 * triangleNonZeros - diagonalNonZeros);
    VERIFY_IS_CWISE_EQUAL(res.toDense(), full);
    if (sorted) VERIFY(is_sorted(res));
  };
  for (const DenseMatrix& source : {triangle, DenseMatrix(triangle + other)}) {
    Src src = source.sparseView();
    check(Dst(src.template selfadjointView<Mode>()), true);
    check(Dst(make_map(src).template selfadjointView<Mode>()), true);
    check(Dst(Ref<const Src>(src).template selfadjointView<Mode>()), true);
    SrcTransposed srcTransposed = DenseMatrix(source.transpose()).sparseView();
    check(Dst(srcTransposed.transpose().template selfadjointView<Mode>()), true);
    // An expression, read through its evaluator.
    check(Dst((src + Src(n, n)).template selfadjointView<Mode>()), true);
    // Inner panels starting past the first outer vector: of a matrix, read through its arrays, and of an expression,
    // which derives from SparseCompressedBase but has no arrays, read through its evaluator.
    Index offset = 5;
    DenseMatrix padded =
        DenseMatrix::Zero(SrcOrder == RowMajor ? n + offset : n, SrcOrder == ColMajor ? n + offset : n);
    padded.block(SrcOrder == RowMajor ? offset : 0, SrcOrder == ColMajor ? offset : 0, n, n) = source;
    Src wide = padded.sparseView();
    check(Dst(wide.innerVectors(offset, n).template selfadjointView<Mode>()), true);
    check(Dst((wide + Src(wide.rows(), wide.cols())).innerVectors(offset, n).template selfadjointView<Mode>()), true);

    // Uncompressed, with spare room after each vector.
    Src gaps = src;
    gaps.reserve(Matrix<StorageIndex, Dynamic, 1>::Constant(n, 3));
    VERIFY(!gaps.isCompressed());
    check(Dst(gaps.template selfadjointView<Mode>()), true);

    // Unsorted: the entries of each vector reversed.
    Src reversed = src;
    for (Index j = 0; j < n; ++j) {
      auto begin = reversed.outerIndexPtr()[j], end = reversed.outerIndexPtr()[j + 1];
      std::reverse(reversed.innerIndexPtr() + begin, reversed.innerIndexPtr() + end);
      std::reverse(reversed.valuePtr() + begin, reversed.valuePtr() + end);
    }
    check(Dst(reversed.template selfadjointView<Mode>()), false);
  }

  // The symmetric, not Hermitian, copy that SimplicialCholesky makes: no entry is conjugated.
  Src tri = triangle.sparseView();
  Dst symmetric;
  internal::symm_to_fullsymm<Mode, true>(tri, symmetric);
  DenseMatrix strict = triangle;
  strict.diagonal().setZero();
  VERIFY_IS_CWISE_EQUAL(symmetric.toDense(), DenseMatrix(triangle + strict.transpose()));
  VERIFY(is_sorted(symmetric));
}

template <typename Scalar>
void sparse_selfadjoint_to_full_all() {
  using Sp = SparseMatrix<Scalar>;
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, Sp>::value));
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Upper, Map<const Sp>>::value));
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, Ref<const Sp>>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Upper | Lower, Sp>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<
                Lower, CwiseBinaryOp<internal::scalar_sum_op<Scalar>, const Sp, const Sp>>::value));
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, Block<Sp, Dynamic, Dynamic, true>>::value));
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Upper, Transpose<const Sp>>::value));
  // A SparseVector has no outer index array, nor have the inner panels and transposes that view one, which need not be
  // vectors at compile time. A destination with another index type takes the general path.
  using SpVec = SparseVector<Scalar>;
  using SpVecPanel = Block<SpVec, Dynamic, Dynamic, true>;
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, SpVec>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, SpVecPanel>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, Transpose<const SpVecPanel>>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, Block<SpVecPanel, Dynamic, Dynamic, true>>::value));
  // A column of a matrix is a vector at compile time, but has its matrix's arrays.
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, Block<Sp, Dynamic, 1, true>>::value));
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, Sp, long long>::value));
  using Sum = CwiseBinaryOp<internal::scalar_sum_op<Scalar>, const Sp, const Sp>;
  STATIC_CHECK((!internal::symm_to_fullsymm_reads_arrays<Lower, Block<Sum, Dynamic, Dynamic, true>>::value));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, ColMajor, ColMajor, int, Lower>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, ColMajor, ColMajor, int, Upper>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, ColMajor, RowMajor, int, Lower>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, ColMajor, RowMajor, int, Upper>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, RowMajor, ColMajor, int, Lower>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, RowMajor, ColMajor, int, Upper>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, RowMajor, RowMajor, int, Lower>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, RowMajor, RowMajor, int, Upper>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, ColMajor, ColMajor, short, Lower>()));
  CALL_SUBTEST((sparse_selfadjoint_to_full<Scalar, RowMajor, ColMajor, long long, Upper>()));
}

// A scalar that is not trivially copyable: the vectors copied as blocks go through std::copy, not memcpy.
template <int SrcOrder, int DstOrder>
void sparse_selfadjoint_to_full_movable() {
  using Scalar = MovableScalar<double>;
  const Index n = 40;
  MatrixXd triangle = MatrixXd::Zero(n, n);
  for (Index j = 0; j < n; ++j)
    for (Index i = j; i < numext::mini(n, j + 12); ++i) triangle(i, j) = double(i * n + j + 1);
  SparseMatrix<double, SrcOrder> tri = triangle.sparseView();
  SparseMatrix<Scalar, SrcOrder> movable = tri.template cast<Scalar>();
  SparseMatrix<Scalar, DstOrder> res = movable.template selfadjointView<Lower>();
  SparseMatrix<double, DstOrder> back = res.template cast<double>();
  VERIFY_IS_CWISE_EQUAL(back.toDense(), MatrixXd(triangle.selfadjointView<Lower>()));
  VERIFY(is_sorted(back));
}

// A 1 x 1 inner panel of a SparseVector (the columns of a column vector, the rows of a row vector), viewed as
// self-adjoint, has no outer index array to read, nor has its transpose or a panel of it.
template <typename Scalar>
void sparse_selfadjoint_to_full_vector_panel() {
  SparseVector<Scalar> v(1);
  v.insert(0) = Scalar(2);
  SparseVector<Scalar, RowMajor> w(1);
  w.insert(0) = Scalar(3);
  SparseMatrix<Scalar> full = v.middleCols(0, 1).template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(full.nonZeros(), 1);
  VERIFY_IS_EQUAL(full.coeff(0, 0), Scalar(2));
  full = w.middleRows(0, 1).transpose().template selfadjointView<Upper>();
  VERIFY_IS_EQUAL(full.nonZeros(), 1);
  VERIFY_IS_EQUAL(full.coeff(0, 0), Scalar(3));
  full = w.middleRows(0, 1).middleRows(0, 1).template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(full.nonZeros(), 1);
  VERIFY_IS_EQUAL(full.coeff(0, 0), Scalar(3));
}

// An empty Map may be made without an outer index array. The array path then reads none of it.
template <typename Scalar>
void sparse_selfadjoint_to_full_empty_map() {
  using EmptyMap = Map<const SparseMatrix<Scalar>>;
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, EmptyMap>::value));
  EmptyMap empty(0, 0, 0, nullptr, nullptr, nullptr);
  SparseMatrix<Scalar> full(2, 2);
  full.insert(1, 0) = Scalar(1);
  full = empty.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(full.rows(), 0);
  VERIFY_IS_EQUAL(full.cols(), 0);
  VERIFY_IS_EQUAL(full.nonZeros(), 0);
}

// Asserts that the full copy of the triangle Mode of src throws std::bad_alloc and leaves the destination as it was,
// through the public assignment, through symm_to_fullsymm, which reads src's arrays, and through the general path of
// permute_symm_to_fullsymm.
template <int Mode, typename Dst, typename Src>
void verify_full_copy_throws(const Src& src) {
#ifdef EIGEN_EXCEPTIONS
  for (int direct = 0; direct < 3; ++direct) {
    Dst dst(2, 2);
    dst.insert(1, 0) = 3.0;
    bool threw = false;
    try {
      if (direct == 1)
        internal::symm_to_fullsymm<Mode, false>(src, dst);
      else if (direct == 2)
        internal::permute_symm_to_fullsymm<Mode, false>(src, dst, nullptr);
      else
        dst = src.template selfadjointView<Mode>();
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    VERIFY(threw);
    VERIFY_IS_EQUAL(dst.rows(), 2);
    VERIFY_IS_EQUAL(dst.nonZeros(), 1);
    VERIFY_IS_EQUAL(dst.coeff(1, 0), 3.0);
  }
#else
  EIGEN_UNUSED_VARIABLE(src);
#endif
}

// The full copy read from the arrays checks what permute_symm_to_fullsymm checks, with signed char indices: 63 entries
// below the diagonal and one on it make 127 entries and fit, 64 below it make 128 and throw. A 300 x 300 source with
// one entry off the diagonal at inner index 5 and outer index j fits for j = 100, and throws for j = 200, which the
// full matrix also stores as an inner index.
template <int SrcOrder, int DstOrder>
void sparse_selfadjoint_to_full_index_limit() {
  using Src = SparseMatrix<double, SrcOrder, signed char>;
  using Dst = SparseMatrix<double, DstOrder, signed char>;
  using DenseMat = Matrix<double, Dynamic, Dynamic>;
  // The triangle in which the source stores (5, j) or (j, 5) at inner index 5.
  constexpr int Far = SrcOrder == ColMajor ? Upper : Lower;
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Lower, Src>::value));
  STATIC_CHECK((internal::symm_to_fullsymm_reads_arrays<Far, Src>::value));

  const auto lower = [](Index n, Index strict, bool diagonal) {
    std::vector<Triplet<double, int>> triplets;
    for (int j = 0; j < n; ++j)
      for (int i = j + 1; i < n && Index(triplets.size()) < strict; ++i) triplets.emplace_back(i, j, 1.0 + i + j);
    if (diagonal) triplets.emplace_back(0, 0, 1.0);
    Src m(n, n);
    m.setFromTriplets(triplets.begin(), triplets.end());
    return m;
  };
  const auto far = [](Index j) {
    Src m(300, 300);
    if (SrcOrder == ColMajor)
      m.insert(5, j) = 2.0;
    else
      m.insert(j, 5) = 2.0;
    m.makeCompressed();
    return m;
  };

  const Src fits = lower(12, 63, true);
  const Dst full = fits.template selfadjointView<Lower>();
  VERIFY_IS_EQUAL(full.nonZeros(), 127);
  VERIFY_IS_EQUAL(DenseMat(full), DenseMat(DenseMat(fits).selfadjointView<Lower>()));
  const Src near = far(100);
  const Dst nearFull = near.template selfadjointView<Far>();
  VERIFY_IS_EQUAL(nearFull.nonZeros(), 2);
  VERIFY_IS_EQUAL(nearFull.coeff(5, 100), 2.0);
  VERIFY_IS_EQUAL(nearFull.coeff(100, 5), 2.0);

  verify_full_copy_throws<Lower, Dst>(lower(12, 64, false));
  verify_full_copy_throws<Far, Dst>(far(200));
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
#ifdef EIGEN_EXCEPTIONS
  if (Order == ColMajor)
    verify_sparse_assignment<Narrow>(true, far * identity1, DenseMat(far));
  else
    verify_sparse_assignment<Narrow>(true, identity1 * far, DenseMat(far));
#endif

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
#ifdef EIGEN_EXCEPTIONS
  if (Order == ColMajor)
    verify_sparse_assignment<Narrow>(true, swap * low, DenseMat(low));
  else
    verify_sparse_assignment<Narrow>(true, low * swap, DenseMat(low));

  // A permutation can also move a coordinate of a Narrow matrix beyond the range: the row permutation stores row 250,
  // the column permutation column 250, and only the inner one must fit.
  Narrow a(innerSize, innerSize);
  a.insert(5, 5) = 1.0;
  a.makeCompressed();
  Perm far5(innerSize);
  far5.setIdentity();
  std::swap(far5.indices()(5), far5.indices()(250));
  const DenseMat Da(a), P5 = far5.toDenseMatrix().template cast<double>();
  verify_sparse_assignment<Narrow>(Order == ColMajor, far5 * a, P5 * Da);
  verify_sparse_assignment<Narrow>(Order == RowMajor, a * far5, Da * P5);
#endif
}

// Products of a transposition sequence with a sparse matrix, for both storage orders of the matrix and of the
// destination, against the same products of the dense matrix.
template <typename Scalar, int SrcOrder, int DstOrder, typename Tr>
void sparse_transposition_products(const Tr& tr) {
  using SrcMatrix = SparseMatrix<Scalar, SrcOrder>;
  using DstMatrix = SparseMatrix<Scalar, DstOrder>;
  using DenseMat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = tr.size();
  const DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.3).select(DenseMat::Random(n, n), Scalar(0));
  const SrcMatrix A = D.sparseView();
  DstMatrix R;
  auto check = [&](const DenseMat& expected) {
    VERIFY(is_sorted(R));
    VERIFY_IS_APPROX(DenseMat(R), expected);
  };
  VERIFY((std::is_same<decltype(tr * A), SrcMatrix>::value));
  VERIFY((std::is_same<decltype(A * tr.transpose()), SrcMatrix>::value));

  R = tr * A;
  check(tr * D);
  R = A * tr;
  check(D * tr);
  R = tr.transpose() * A;
  check(tr.transpose() * D);
  R = A * tr.inverse();
  check(D * tr.inverse());
  R = tr * A * tr.transpose();
  check(tr * D * tr.transpose());
  R = tr.adjoint() * (A * tr);
  check(tr.adjoint() * (D * tr).eval());
  R = tr * (Scalar(2) * A);
  check(tr * (Scalar(2) * D).eval());
  R = (tr * A) + A * tr;
  check(DenseMat(tr * D) + DenseMat(D * tr));
  VERIFY_IS_APPROX(DenseMat(tr * A), DenseMat(tr * D));
}

template <typename Scalar, int SrcOrder, int DstOrder>
void sparse_transposition_product_cases() {
  for (Index n : {Index(0), Index(1), Index(7), Index(20)}) {
    Transpositions<Dynamic> dynamic(n);
    Transpositions<Dynamic, 20, std::int8_t> narrow(n);
    for (Index i = 0; i < n; ++i) {
      dynamic.coeffRef(i) = internal::random<int>(0, int(n) - 1);
      narrow.coeffRef(i) = std::int8_t(dynamic.coeff(i));
    }
    sparse_transposition_products<Scalar, SrcOrder, DstOrder>(dynamic);
    sparse_transposition_products<Scalar, SrcOrder, DstOrder>(narrow);
    const Map<Transpositions<Dynamic>> mapped(dynamic.indices().data(), n);
    sparse_transposition_products<Scalar, SrcOrder, DstOrder>(mapped);
    const TranspositionsWrapper<VectorXi> wrapper(dynamic.indices());
    sparse_transposition_products<Scalar, SrcOrder, DstOrder>(wrapper);
  }
}

// Generic code that holds the base class of a sequence gets the same sparse products as the derived type.
template <typename Derived>
void sparse_transposition_base_operand(const TranspositionsBase<Derived>& base) {
  using Sparse = SparseMatrix<double>;
  const Derived& tr = base.derived();
  const Index n = base.size();
  using DenseMat = MatrixXd;
  const DenseMat D = (DenseMat::Random(n, n).array().abs() < 0.3).select(DenseMat::Random(n, n), 0.0);
  const Sparse A = D.sparseView();
  const auto transposed = base.transpose();
  VERIFY((std::is_same<decltype(base * A), Sparse>::value));
  VERIFY_IS_EQUAL(DenseMat(base * A), DenseMat(tr * A));
  VERIFY_IS_EQUAL(DenseMat(A * base), DenseMat(A * tr));
  VERIFY_IS_EQUAL(DenseMat(transposed * A), DenseMat(tr.transpose() * A));
  VERIFY_IS_EQUAL(DenseMat(A * transposed), DenseMat(A * tr.transpose()));
}

// A sequence whose size differs from the matrix dimension it multiplies is rejected, as for a permutation.
template <int Order>
void sparse_transposition_shape_mismatch() {
  SparseMatrix<double, Order> A(5, 5);
  A.setIdentity();
  Transpositions<Dynamic> tr(3);
  tr.setIdentity();
  VERIFY_RAISES_ASSERT(A * tr);
  VERIFY_RAISES_ASSERT(tr * A);
  VERIFY_RAISES_ASSERT(A * tr.transpose());
  VERIFY_RAISES_ASSERT(tr.transpose() * A);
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
    CALL_SUBTEST_1((sparse_transposition_product_cases<double, ColMajor, ColMajor>()));
    CALL_SUBTEST_1((sparse_transposition_product_cases<double, ColMajor, RowMajor>()));
    CALL_SUBTEST_2((sparse_transposition_product_cases<std::complex<double>, RowMajor, ColMajor>()));
    CALL_SUBTEST_2((sparse_transposition_product_cases<std::complex<double>, RowMajor, RowMajor>()));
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
  {
    const int n = internal::random<int>(1, 12);
    Transpositions<Dynamic> tr(n);
    for (int i = 0; i < n; ++i) tr.coeffRef(i) = internal::random<int>(0, n - 1);
    CALL_SUBTEST_1(sparse_transposition_base_operand(tr));
  }
  CALL_SUBTEST_1(sparse_transposition_shape_mismatch<ColMajor>());
  CALL_SUBTEST_1(sparse_transposition_shape_mismatch<RowMajor>());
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
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((sparse_selfadjoint_to_full_all<double>()));
    CALL_SUBTEST_2((sparse_selfadjoint_to_full_all<std::complex<double>>()));
  }
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_vector_panel<double>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_empty_map<double>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_movable<ColMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_movable<ColMajor, RowMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_movable<RowMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_movable<RowMajor, RowMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_index_limit<ColMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_index_limit<ColMajor, RowMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_index_limit<RowMajor, ColMajor>()));
  CALL_SUBTEST_1((sparse_selfadjoint_to_full_index_limit<RowMajor, RowMajor>()));

  VERIFY((std::is_same<
          internal::permutation_matrix_product<SparseMatrix<double>, OnTheRight, false, SparseShape>::ReturnType,
          internal::nested_eval<Product<SparseMatrix<double>, PermutationMatrix<Dynamic, Dynamic>, AliasFreeProduct>,
                                1>::type>::value));

  VERIFY((std::is_same<
          internal::permutation_matrix_product<SparseMatrix<double>, OnTheLeft, false, SparseShape>::ReturnType,
          internal::nested_eval<Product<PermutationMatrix<Dynamic, Dynamic>, SparseMatrix<double>, AliasFreeProduct>,
                                1>::type>::value));
}
