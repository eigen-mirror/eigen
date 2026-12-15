// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2013 Hauke Heibel <hauke.heibel@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_TESTING_PLAINOBJECT_CTOR

#include "main.h"
#include "AnnoyingScalar.h"
#include "MovableScalar.h"
#include "SafeScalar.h"

#include <Eigen/Core>
#include <new>

using DenseStorageD3x3 = Eigen::DenseStorage<double, 9, 3, 3, 0>;
#if !defined(EIGEN_DENSE_STORAGE_CTOR_PLUGIN)
static_assert(std::is_trivially_copy_constructible<DenseStorageD3x3>::value,
              "DenseStorage not trivially_copy_constructible");
static_assert(std::is_trivially_move_constructible<DenseStorageD3x3>::value,
              "DenseStorage not trivially_move_constructible");
static_assert(std::is_trivially_copy_assignable<DenseStorageD3x3>::value, "DenseStorage not trivially_copy_assignable");
static_assert(std::is_trivially_move_assignable<DenseStorageD3x3>::value, "DenseStorage not trivially_move_assignable");
#endif
// all plain object types conform to standard layout
static_assert(std::is_standard_layout<Matrix4f>::value, "Matrix4f not standard_layout");
static_assert(std::is_standard_layout<Array4f>::value, "Array4f not standard_layout");
static_assert(std::is_standard_layout<VectorXf>::value, "VectorXf not standard_layout");
static_assert(std::is_standard_layout<ArrayXf>::value, "ArrayXf not standard_layout");
static_assert(std::is_standard_layout<MatrixXf>::value, "MatrixXf not standard_layout");
static_assert(std::is_standard_layout<ArrayXXf>::value, "ArrayXXf not standard_layout");
// all fixed-size, fixed-dimension plain object types are trivially default constructible
static_assert(std::is_trivially_default_constructible<Matrix4f>::value, "Matrix4f not trivially_default_constructible");
static_assert(std::is_trivially_default_constructible<Array4f>::value, "Array4f not trivially_default_constructible");
// all fixed-size, fixed-dimension plain object types are trivially move constructible
static_assert(std::is_trivially_move_constructible<Matrix4f>::value, "Matrix4f not trivially_move_constructible");
static_assert(std::is_trivially_move_constructible<Array4f>::value, "Array4f not trivially_move_constructible");
// all statically-allocated plain object types are trivially destructible
static_assert(std::is_trivially_destructible<Matrix4f>::value, "Matrix4f not trivially_destructible");
static_assert(std::is_trivially_destructible<Array4f>::value, "Array4f not trivially_destructible");
static_assert(std::is_trivially_destructible<Matrix<float, 4, Dynamic, 0, 4, 4>>::value,
              "Matrix4X44 not trivially_destructible");
static_assert(std::is_trivially_destructible<Array<float, 4, Dynamic, 0, 4, 4>>::value,
              "Array4X44 not trivially_destructible");
#if !defined(EIGEN_DENSE_STORAGE_CTOR_PLUGIN)
// all fixed-size, fixed-dimension plain object types are trivially copy constructible
static_assert(std::is_trivially_copy_constructible<Matrix4f>::value, "Matrix4f not trivially_copy_constructible");
static_assert(std::is_trivially_copy_constructible<Array4f>::value, "Array4f not trivially_copy_constructible");

// Fixed-size moves are nothrow iff the scalar's move is, whatever its copy.
static_assert(std::is_nothrow_move_assignable<Matrix<MovableScalar<float>, 3, 1>>::value,
              "a fixed-size move assignment should be noexcept if the scalar's is");
static_assert(std::is_nothrow_move_constructible<Matrix<MovableScalar<float>, 3, 1>>::value,
              "a fixed-size move construction should be noexcept if the scalar's is");
static_assert(std::is_nothrow_move_assignable<Array<MovableScalar<float>, 3, 1>>::value,
              "a fixed-size move assignment should be noexcept if the scalar's is");
static_assert(std::is_nothrow_move_assignable<Matrix<MovableScalar<float>, Dynamic, 1, 0, 3, 1>>::value,
              "a fixed-maximum-size move assignment should be noexcept if the scalar's is");
static_assert(!std::is_nothrow_move_assignable<Matrix<AnnoyingScalar, 3, 1>>::value,
              "a fixed-size move assignment must not be noexcept if the scalar's may throw");
static_assert(!std::is_nothrow_move_assignable<Matrix<AnnoyingScalar, Dynamic, 1, 0, 3, 1>>::value,
              "a fixed-maximum-size move assignment must not be noexcept if the scalar's may throw");
static_assert(std::is_nothrow_move_assignable<DenseStorage<MovableScalar<float>, 3, 3, 1, 0>>::value,
              "fixed-size storage should move-assign without throwing if the scalar does");
static_assert(std::is_nothrow_move_constructible<DenseStorage<MovableScalar<float>, 3, 3, 1, 0>>::value,
              "fixed-size storage should move-construct without throwing if the scalar does");
static_assert(std::is_nothrow_move_assignable<DenseStorage<MovableScalar<float>, 3, Dynamic, 1, 0>>::value,
              "fixed-maximum-size storage should move-assign without throwing if the scalar does");
// Triviality decides how the type is passed by value.
static_assert(!std::is_trivially_move_constructible<DenseStorage<float, 0, Dynamic, 1, 0>>::value,
              "zero-size storage with a dynamic dimension must not become trivially move constructible");
static_assert(std::is_nothrow_move_assignable<Matrix4f>::value, "Matrix4f not nothrow_move_assignable");
static_assert(std::is_nothrow_move_assignable<Array4f>::value, "Array4f not nothrow_move_assignable");
static_assert(std::is_nothrow_move_assignable<Matrix<float, Dynamic, 1, 0, 4, 1>>::value,
              "Matrix<float, Dynamic, 1, 0, 4, 1> not nothrow_move_assignable");
#endif

template <typename T, int Size, int Rows, int Cols>
void dense_storage_copy(int rows, int cols) {
  using DenseStorageType = DenseStorage<T, Size, Rows, Cols, 0>;

  const int size = rows * cols;
  DenseStorageType reference(size, rows, cols);
  T* raw_reference = reference.data();
  for (int i = 0; i < size; ++i) raw_reference[i] = internal::random<T>();

  DenseStorageType copied_reference(reference);
  const T* raw_copied_reference = copied_reference.data();
  for (int i = 0; i < size; ++i) VERIFY_IS_EQUAL(raw_reference[i], raw_copied_reference[i]);
}

template <typename T, int Size, int Rows, int Cols>
void dense_storage_assignment(int rows, int cols) {
  using DenseStorageType = DenseStorage<T, Size, Rows, Cols, 0>;

  const int size = rows * cols;
  DenseStorageType reference(size, rows, cols);
  T* raw_reference = reference.data();
  for (int i = 0; i < size; ++i) raw_reference[i] = internal::random<T>();

  DenseStorageType copied_reference;
  copied_reference = reference;
  const T* raw_copied_reference = copied_reference.data();
  for (int i = 0; i < size; ++i) VERIFY_IS_EQUAL(raw_reference[i], raw_copied_reference[i]);
}

template <typename T, int Size, int Rows, int Cols>
void dense_storage_swap(int rowsa, int colsa, int rowsb, int colsb) {
  using DenseStorageType = DenseStorage<T, Size, Rows, Cols, 0>;

  const int sizea = rowsa * colsa;
  ArrayX<T> referencea(sizea);
  referencea.setRandom();
  DenseStorageType a(sizea, rowsa, colsa);
  for (int i = 0; i < sizea; ++i) a.data()[i] = referencea(i);

  const int sizeb = rowsb * colsb;
  ArrayX<T> referenceb(sizeb);
  referenceb.setRandom();
  DenseStorageType b(sizeb, rowsb, colsb);
  for (int i = 0; i < sizeb; ++i) b.data()[i] = referenceb(i);

  a.swap(b);

  VERIFY_IS_EQUAL(a.rows(), rowsb);
  VERIFY_IS_EQUAL(a.cols(), colsb);
  VERIFY_IS_EQUAL(b.rows(), rowsa);
  VERIFY_IS_EQUAL(b.cols(), colsa);
  for (int i = 0; i < sizea; i++) VERIFY_IS_EQUAL(b.data()[i], referencea(i));
  for (int i = 0; i < sizeb; i++) VERIFY_IS_EQUAL(a.data()[i], referenceb(i));

  a.swap(a);
  VERIFY_IS_EQUAL(a.rows(), rowsb);
  VERIFY_IS_EQUAL(a.cols(), colsb);
  for (int i = 0; i < sizeb; i++) VERIFY_IS_EQUAL(a.data()[i], referenceb(i));
}

template <typename T, int Size, std::size_t Alignment>
void dense_storage_alignment() {
  struct alignas(Alignment) Empty1 {};
  VERIFY_IS_EQUAL(std::alignment_of<Empty1>::value, Alignment);

  struct EIGEN_ALIGN_TO_BOUNDARY(Alignment) Empty2 {};
  VERIFY_IS_EQUAL(std::alignment_of<Empty2>::value, Alignment);

  struct Nested1 {
    EIGEN_ALIGN_TO_BOUNDARY(Alignment) T data[Size];
  };
  VERIFY_IS_EQUAL(std::alignment_of<Nested1>::value, Alignment);

  VERIFY_IS_EQUAL((std::alignment_of<internal::plain_array<T, Size, AutoAlign, Alignment>>::value), Alignment);

  const std::size_t default_alignment = internal::compute_default_alignment<T, Size>::value;
  if (default_alignment > 0) {
    VERIFY_IS_EQUAL((std::alignment_of<DenseStorage<T, Size, 1, 1, AutoAlign>>::value), default_alignment);
    VERIFY_IS_EQUAL((std::alignment_of<Matrix<T, Size, 1, AutoAlign>>::value), default_alignment);
    struct Nested2 {
      Matrix<T, Size, 1, AutoAlign> mat;
    };
    VERIFY_IS_EQUAL(std::alignment_of<Nested2>::value, default_alignment);
  }
}

template <typename T>
void dense_storage_tests() {
  // Dynamic Storage.
  dense_storage_copy<T, Dynamic, Dynamic, Dynamic>(4, 3);
  dense_storage_copy<T, Dynamic, Dynamic, 3>(4, 3);
  dense_storage_copy<T, Dynamic, 4, Dynamic>(4, 3);
  // Fixed Storage.
  dense_storage_copy<T, 12, 4, 3>(4, 3);
  dense_storage_copy<T, 12, Dynamic, Dynamic>(4, 3);
  dense_storage_copy<T, 12, 4, Dynamic>(4, 3);
  dense_storage_copy<T, 12, Dynamic, 3>(4, 3);
  // Fixed Storage with Uninitialized Elements.
  dense_storage_copy<T, 18, Dynamic, Dynamic>(4, 3);
  dense_storage_copy<T, 18, 4, Dynamic>(4, 3);
  dense_storage_copy<T, 18, Dynamic, 3>(4, 3);

  // Dynamic Storage.
  dense_storage_assignment<T, Dynamic, Dynamic, Dynamic>(4, 3);
  dense_storage_assignment<T, Dynamic, Dynamic, 3>(4, 3);
  dense_storage_assignment<T, Dynamic, 4, Dynamic>(4, 3);
  // Fixed Storage.
  dense_storage_assignment<T, 12, 4, 3>(4, 3);
  dense_storage_assignment<T, 12, Dynamic, Dynamic>(4, 3);
  dense_storage_assignment<T, 12, 4, Dynamic>(4, 3);
  dense_storage_assignment<T, 12, Dynamic, 3>(4, 3);
  // Fixed Storage with Uninitialized Elements.
  dense_storage_assignment<T, 18, Dynamic, Dynamic>(4, 3);
  dense_storage_assignment<T, 18, 4, Dynamic>(4, 3);
  dense_storage_assignment<T, 18, Dynamic, 3>(4, 3);

  // Dynamic Storage.
  dense_storage_swap<T, Dynamic, Dynamic, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, Dynamic, Dynamic, Dynamic>(4, 3, 2, 1);
  dense_storage_swap<T, Dynamic, Dynamic, Dynamic>(2, 1, 4, 3);
  dense_storage_swap<T, Dynamic, Dynamic, 3>(4, 3, 4, 3);
  dense_storage_swap<T, Dynamic, Dynamic, 3>(4, 3, 2, 3);
  dense_storage_swap<T, Dynamic, Dynamic, 3>(2, 3, 4, 3);
  dense_storage_swap<T, Dynamic, 4, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, Dynamic, 4, Dynamic>(4, 3, 4, 1);
  dense_storage_swap<T, Dynamic, 4, Dynamic>(4, 1, 4, 3);
  // Fixed Storage.
  dense_storage_swap<T, 12, 4, 3>(4, 3, 4, 3);
  dense_storage_swap<T, 12, Dynamic, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, 12, Dynamic, Dynamic>(4, 3, 2, 1);
  dense_storage_swap<T, 12, Dynamic, Dynamic>(2, 1, 4, 3);
  dense_storage_swap<T, 12, 4, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, 12, 4, Dynamic>(4, 3, 4, 1);
  dense_storage_swap<T, 12, 4, Dynamic>(4, 1, 4, 3);
  dense_storage_swap<T, 12, Dynamic, 3>(4, 3, 4, 3);
  dense_storage_swap<T, 12, Dynamic, 3>(4, 3, 2, 3);
  dense_storage_swap<T, 12, Dynamic, 3>(2, 3, 4, 3);
  // Fixed Storage with Uninitialized Elements.
  dense_storage_swap<T, 18, Dynamic, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, 18, Dynamic, Dynamic>(4, 3, 2, 1);
  dense_storage_swap<T, 18, Dynamic, Dynamic>(2, 1, 4, 3);
  dense_storage_swap<T, 18, 4, Dynamic>(4, 3, 4, 3);
  dense_storage_swap<T, 18, 4, Dynamic>(4, 3, 4, 1);
  dense_storage_swap<T, 18, 4, Dynamic>(4, 1, 4, 3);
  dense_storage_swap<T, 18, Dynamic, 3>(4, 3, 4, 3);
  dense_storage_swap<T, 18, Dynamic, 3>(4, 3, 2, 3);
  dense_storage_swap<T, 18, Dynamic, 3>(2, 3, 4, 3);
  // Fixed Storage too large to swap whole.
  dense_storage_swap<T, 100, Dynamic, Dynamic>(10, 10, 3, 2);
  dense_storage_swap<T, 100, Dynamic, Dynamic>(3, 2, 10, 10);
  dense_storage_swap<T, 100, 10, Dynamic>(10, 7, 10, 10);

  dense_storage_alignment<T, 16, 8>();
  dense_storage_alignment<T, 16, 16>();
  dense_storage_alignment<T, 16, 32>();
  dense_storage_alignment<T, 16, 64>();
}

template <typename PlainType>
void plaintype_tests() {
  constexpr int RowsAtCompileTime = PlainType::RowsAtCompileTime;
  constexpr int ColsAtCompileTime = PlainType::ColsAtCompileTime;
  constexpr int MaxRowsAtCompileTime = PlainType::MaxRowsAtCompileTime;
  constexpr int MaxColsAtCompileTime = PlainType::MaxColsAtCompileTime;
  constexpr Index expectedDefaultRows = RowsAtCompileTime == Dynamic ? 0 : RowsAtCompileTime;
  constexpr Index expectedDefaultCols = ColsAtCompileTime == Dynamic ? 0 : ColsAtCompileTime;
  constexpr Index minRows = RowsAtCompileTime == Dynamic ? 0 : RowsAtCompileTime;
  constexpr Index minCols = ColsAtCompileTime == Dynamic ? 0 : ColsAtCompileTime;
  constexpr Index maxRows = MaxRowsAtCompileTime == Dynamic ? 100 : MaxRowsAtCompileTime;
  constexpr Index maxCols = MaxColsAtCompileTime == Dynamic ? 100 : MaxColsAtCompileTime;
  const Index rows = internal::random<Index>(minRows, maxRows);
  const Index cols = internal::random<Index>(minCols, maxCols);
  // default construction
  PlainType m0;
  VERIFY_IS_EQUAL(m0.rows(), expectedDefaultRows);
  VERIFY_IS_EQUAL(m0.cols(), expectedDefaultCols);
  m0.resize(rows, cols);
  m0.setRandom();
  // copy construction
  PlainType m1(m0);
  VERIFY_IS_EQUAL(m1.rows(), m0.rows());
  VERIFY_IS_EQUAL(m1.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m0);
  // move construction
  PlainType m2(std::move(m1));
  VERIFY_IS_EQUAL(m2.rows(), m0.rows());
  VERIFY_IS_EQUAL(m2.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m2, m0);
  // check that object is usable after move construction
  m1.resize(minRows, minCols);
  m1.setRandom();
  // copy assignment
  m1 = m0;
  VERIFY_IS_EQUAL(m1.rows(), m0.rows());
  VERIFY_IS_EQUAL(m1.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m0);
  // self copy assignment
  PlainType& self = m1;
  m1 = self;
  VERIFY_IS_EQUAL(m1.rows(), m0.rows());
  VERIFY_IS_EQUAL(m1.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m0);
  // move assignment
  m2.resize(minRows, minCols);
  m2.setRandom();
  m2 = std::move(m1);
  VERIFY_IS_EQUAL(m2.rows(), m0.rows());
  VERIFY_IS_EQUAL(m2.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m2, m0);
  // check that object is usable after move assignment
  m1.resize(minRows, minCols);
  m1.setRandom();
  m1 = m2;
  VERIFY_IS_EQUAL(m1.rows(), m0.rows());
  VERIFY_IS_EQUAL(m1.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m0);
  // swap with an object of another size
  PlainType m3;
  m3.resize(minRows, minCols);
  m3.setRandom();
  PlainType m4(m3);
  m1.swap(m3);
  VERIFY_IS_EQUAL(m3.rows(), m0.rows());
  VERIFY_IS_EQUAL(m3.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m3, m0);
  VERIFY_IS_EQUAL(m1.rows(), m4.rows());
  VERIFY_IS_EQUAL(m1.cols(), m4.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m4);
  std::swap(m1, m3);
  VERIFY_IS_EQUAL(m1.rows(), m0.rows());
  VERIFY_IS_EQUAL(m1.cols(), m0.cols());
  VERIFY_IS_CWISE_EQUAL(m1, m0);
  VERIFY_IS_EQUAL(m3.rows(), m4.rows());
  VERIFY_IS_EQUAL(m3.cols(), m4.cols());
  VERIFY_IS_CWISE_EQUAL(m3, m4);
}

// Building a fixed-maximum-size object from an expression must not value-initialize its storage: that zero-fills the
// whole inline buffer whatever the logical size (#3179). The object is constructed over a sentinel pattern and the
// bytes past the logical size are checked to still hold it. Aggregate member initialization is copy-initialization,
// which selects the implicit converting constructors rather than the explicit one-argument one. The sentinel is written
// and read through volatile so that the optimizer keeps both accesses. Only scalars with a trivial default constructor
// can be probed this way: std::complex, for instance, zero-initializes itself on default-initialization.
template <typename PlainType>
struct plain_holder {
  PlainType m;
};

template <typename PlainType>
struct plain_storage {
  alignas(PlainType) unsigned char bytes[sizeof(PlainType)];
  void fill() {
    volatile unsigned char* v = bytes;
    for (std::size_t i = 0; i < sizeof(bytes); ++i) v[i] = 0xAB;
  }
};

template <typename PlainType>
void verify_unused_storage_untouched(const PlainType& m) {
  const volatile unsigned char* p = reinterpret_cast<const unsigned char*>(m.data() + m.size());
  const volatile unsigned char* end =
      reinterpret_cast<const unsigned char*>(m.data() + PlainType::MaxSizeAtCompileTime);
  VERIFY(p < end);
  for (; p != end; ++p) VERIFY_IS_EQUAL(int(*p), 0xAB);
}

template <typename PlainType, typename Expr, typename Reference>
void check_unused_storage_untouched(const Expr& expr, const Reference& reference) {
  plain_storage<PlainType> storage;
  storage.fill();
  plain_holder<PlainType>* holder = new (storage.bytes) plain_holder<PlainType>{expr};
  VERIFY_IS_CWISE_EQUAL(holder->m, reference);
  verify_unused_storage_untouched(holder->m);
}

void fixed_max_storage_tests() {
  using MatrixMax = Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>;
  using RowMatrixMax = Matrix<float, Dynamic, Dynamic, RowMajor, 8, 8>;
  using ArrayMax = Array<int, 4, Dynamic, ColMajor, 4, 8>;
  using VectorMax = Matrix<int, Dynamic, 1, ColMajor, 16, 1>;
  MatrixMax matrix = MatrixMax::Random(8, 8);
  RowMatrixMax row_matrix = RowMatrixMax::Random(8, 8);
  ArrayMax array = ArrayMax::Random(4, 8);
  VectorMax vector = VectorMax::Random(16);
  // conversion from a DenseBase expression
  check_unused_storage_untouched<MatrixMax>(matrix.topLeftCorner(3, 5), matrix.topLeftCorner(3, 5));
  check_unused_storage_untouched<RowMatrixMax>(row_matrix.bottomRows(6) * 2.0f, row_matrix.bottomRows(6) * 2.0f);
  check_unused_storage_untouched<ArrayMax>(array.leftCols(3) + 1, array.leftCols(3) + 1);
  check_unused_storage_untouched<VectorMax>(vector.head(5), vector.head(5));
  // conversion from an EigenBase expression
  check_unused_storage_untouched<MatrixMax>(matrix.col(0).head(4).asDiagonal(),
                                            matrix.col(0).head(4).asDiagonal().toDenseMatrix());
  // initializer list
  plain_storage<MatrixMax> storage;
  storage.fill();
  MatrixMax* m = new (storage.bytes) MatrixMax({{1.0, 2.0}, {3.0, 4.0}});
  VERIFY_IS_EQUAL(m->rows(), 2);
  VERIFY_IS_EQUAL(m->cols(), 2);
  VERIFY_IS_EQUAL((*m)(1, 0), 3.0);
  verify_unused_storage_untouched(*m);
}

// The constructors above default-initialize the storage. Every coefficient of a scalar with a non-trivial default
// constructor must still be constructed before it is assigned: SafeScalar asserts on any read of a value that was not.
void fixed_max_safe_scalar_tests() {
  using Scalar = SafeScalar<float>;
  using MatrixMax = Matrix<Scalar, Dynamic, Dynamic, ColMajor, 8, 8>;
  using VectorMax = Matrix<Scalar, Dynamic, 1, ColMajor, 16, 1>;
  using Vector4 = Matrix<Scalar, 4, 1>;
  MatrixMax source = MatrixMax::Random(8, 8);
  // conversion from a DenseBase expression
  MatrixMax dense = source.topLeftCorner(3, 5);
  VERIFY_IS_CWISE_EQUAL(dense, source.topLeftCorner(3, 5));
  VectorMax vector = source.col(1).head(5);
  VERIFY_IS_CWISE_EQUAL(vector, source.col(1).head(5));
  // conversion from an EigenBase expression
  MatrixMax diagonal = source.col(0).head(4).asDiagonal();
  VERIFY_IS_CWISE_EQUAL(diagonal, source.col(0).head(4).asDiagonal().toDenseMatrix());
  // initializer list
  MatrixMax list({{Scalar(1.f), Scalar(2.f)}, {Scalar(3.f), Scalar(4.f)}});
  VERIFY_IS_EQUAL(list.rows(), 2);
  VERIFY_IS_EQUAL(list.cols(), 2);
  VERIFY_IS_EQUAL(float(list(1, 0)), 3.f);
  // four or more coefficients
  Vector4 coefficients(Scalar(1.f), Scalar(2.f), Scalar(3.f), Scalar(4.f));
  VERIFY_IS_EQUAL(float(coefficients(3)), 4.f);
}

// Trivially constructible and destructible, so RequireInitialization stays 0, but not trivially copyable: a copy has
// to run the assignment operator.
struct CopyCountingScalar {
  CopyCountingScalar() = default;
  explicit CopyCountingScalar(float v) : value(v) {}
  CopyCountingScalar(const CopyCountingScalar&) = default;
  CopyCountingScalar& operator=(const CopyCountingScalar& other) {
    value = other.value;
    ++copy_assignments();
    return *this;
  }
  static Index& copy_assignments() {
    static Index count = 0;
    return count;
  }
  float value;
};

namespace Eigen {
template <>
struct NumTraits<CopyCountingScalar> : NumTraits<float> {};
}  // namespace Eigen

void copy_of_non_trivially_copyable_scalar() {
  STATIC_CHECK(!NumTraits<CopyCountingScalar>::RequireInitialization);
  STATIC_CHECK(!std::is_trivially_copyable<CopyCountingScalar>::value);
  using Vector = Matrix<CopyCountingScalar, Dynamic, 1>;
  const Index size = 5;
  Vector source(size);
  for (Index i = 0; i < size; ++i) source.coeffRef(i).value = float(i);
  CopyCountingScalar::copy_assignments() = 0;
  Vector copy(source);
  VERIFY_IS_EQUAL(CopyCountingScalar::copy_assignments(), size);
  for (Index i = 0; i < size; ++i) VERIFY_IS_EQUAL(copy.coeff(i).value, float(i));
}

// Moving fixed-size storage moves each coefficient and copies none.
template <typename PlainType>
void fixed_size_move_tests(Index rows, Index cols) {
  using Scalar = typename PlainType::Scalar;
  const Index size = rows * cols;
  PlainType source(rows, cols);
  for (Index i = 0; i < size; ++i) source.coeffRef(i) = Scalar(float(i + 1));

  MovableScalarCounters::reset();
  PlainType constructed(std::move(source));
  VERIFY_IS_EQUAL(MovableScalarCounters::get().copies, 0);
  VERIFY_IS_EQUAL(MovableScalarCounters::get().moves, size);
  VERIFY_IS_EQUAL(constructed.rows(), rows);
  VERIFY_IS_EQUAL(constructed.cols(), cols);
  for (Index i = 0; i < size; ++i) VERIFY_IS_EQUAL(float(constructed.coeff(i)), float(i + 1));

  // NOLINTBEGIN(bugprone-use-after-move): the checks use the moved-from source on purpose.
  VERIFY_IS_EQUAL(source.rows(), rows);
  VERIFY_IS_EQUAL(source.cols(), cols);
  for (Index i = 0; i < size; ++i) source.coeffRef(i) = constructed.coeff(i);
  for (Index i = 0; i < size; ++i) VERIFY_IS_EQUAL(float(source.coeff(i)), float(i + 1));
  // NOLINTEND(bugprone-use-after-move)

  PlainType assigned(rows, cols);
  for (Index i = 0; i < size; ++i) assigned.coeffRef(i) = Scalar(0.f);
  MovableScalarCounters::reset();
  assigned = std::move(constructed);
  VERIFY_IS_EQUAL(MovableScalarCounters::get().copies, 0);
  VERIFY_IS_EQUAL(MovableScalarCounters::get().moves, size);
  for (Index i = 0; i < size; ++i) VERIFY_IS_EQUAL(float(assigned.coeff(i)), float(i + 1));

  PlainType& alias = assigned;
  MovableScalarCounters::reset();
  assigned = std::move(alias);
  VERIFY_IS_EQUAL(MovableScalarCounters::get().moves, 0);
  for (Index i = 0; i < size; ++i) VERIFY_IS_EQUAL(float(assigned.coeff(i)), float(i + 1));
}

EIGEN_DECLARE_TEST(dense_storage) {
  dense_storage_tests<int>();
  dense_storage_tests<float>();
  dense_storage_tests<SafeScalar<float>>();
  dense_storage_tests<MovableScalar<float>>();
  dense_storage_tests<AnnoyingScalar>();
  fixed_max_storage_tests();
  fixed_max_safe_scalar_tests();
  copy_of_non_trivially_copyable_scalar();
  fixed_size_move_tests<Matrix<MovableScalar<float>, 3, 2>>(3, 2);
  fixed_size_move_tests<Array<MovableScalar<float>, 3, 2>>(3, 2);
  fixed_size_move_tests<Matrix<MovableScalar<float>, Dynamic, Dynamic, ColMajor, 4, 4>>(3, 2);
  fixed_size_move_tests<Matrix<MovableScalar<float>, 4, Dynamic, ColMajor, 4, 4>>(4, 3);
  for (int i = 0; i < g_repeat; i++) {
    plaintype_tests<Matrix<float, 0, 0, ColMajor>>();
    plaintype_tests<Matrix<float, Dynamic, Dynamic, ColMajor, 0, 0>>();

    plaintype_tests<Matrix<float, 16, 16, ColMajor>>();
    plaintype_tests<Matrix<float, 16, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<float, Dynamic, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<float, Dynamic, Dynamic, ColMajor, 16, 16>>();
    // Buffers of 64 bytes or less are copied, moved and swapped whole; up to 128 bytes are copied and moved whole when
    // EIGEN_IDEAL_MAX_ALIGN_BYTES >= 32. The vectors of 16/17 elements sit on either side of those limits.
    plaintype_tests<Matrix<float, Dynamic, Dynamic, ColMajor, 4, 4>>();
    plaintype_tests<Matrix<float, 4, Dynamic, ColMajor, 4, 4>>();
    plaintype_tests<Matrix<float, Dynamic, Dynamic, ColMajor | DontAlign, 4, 4>>();
    plaintype_tests<Matrix<double, Dynamic, Dynamic, RowMajor, 4, 4>>();
    plaintype_tests<Matrix<double, Dynamic, 1, ColMajor, 3, 1>>();
    plaintype_tests<Matrix<std::complex<double>, Dynamic, Dynamic, ColMajor, 2, 2>>();
    plaintype_tests<Matrix<std::complex<float>, Dynamic, Dynamic, ColMajor, 2, 4>>();
    plaintype_tests<Matrix<float, Dynamic, 1, ColMajor, 16, 1>>();
    plaintype_tests<Matrix<float, Dynamic, 1, ColMajor, 17, 1>>();
    plaintype_tests<Matrix<double, Dynamic, 1, ColMajor, 16, 1>>();
    plaintype_tests<Matrix<double, Dynamic, 1, ColMajor, 17, 1>>();
    plaintype_tests<Array<double, Dynamic, Dynamic, ColMajor, 4, 4>>();
    plaintype_tests<Array<float, Dynamic, Dynamic, ColMajor, 4, 4>>();

    plaintype_tests<Matrix<SafeScalar<float>, 16, 16, ColMajor>>();
    plaintype_tests<Matrix<SafeScalar<float>, 16, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<SafeScalar<float>, Dynamic, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<SafeScalar<float>, Dynamic, Dynamic, ColMajor, 16, 16>>();

    plaintype_tests<Matrix<MovableScalar<float>, 16, 16, ColMajor>>();
    plaintype_tests<Matrix<MovableScalar<float>, 16, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<MovableScalar<float>, Dynamic, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<MovableScalar<float>, Dynamic, Dynamic, ColMajor, 16, 16>>();

    plaintype_tests<Matrix<AnnoyingScalar, 16, 16, ColMajor>>();
    plaintype_tests<Matrix<AnnoyingScalar, 16, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<AnnoyingScalar, Dynamic, Dynamic, ColMajor>>();
    plaintype_tests<Matrix<AnnoyingScalar, Dynamic, Dynamic, ColMajor, 16, 16>>();
  }
}

#undef EIGEN_TESTING_PLAINOBJECT_CTOR
