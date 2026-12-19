// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "exception_test_helpers.h"
#include "overaligned_scalar.h"

#if EIGEN_MAX_ALIGN_BYTES > 0
#define ALIGNMENT EIGEN_MAX_ALIGN_BYTES
#else
#define ALIGNMENT 1
#endif

using Vector16f = Matrix<float, 16, 1>;
using Vector8f = Matrix<float, 8, 1>;
using BoundedVector4f = Matrix<float, Dynamic, 1, 0, 4, 1>;
using BoundedVector4d = Matrix<double, Dynamic, 1, 0, 4, 1>;

void check_handmade_aligned_malloc() {
  // Hand-make alignment needs at least sizeof(void*) to store the offset.
  constexpr int alignment = (std::max<int>)(EIGEN_DEFAULT_ALIGN_BYTES, sizeof(void *));

  for (std::size_t i = 1; i < 1000; i++) {
    char *p = (char *)internal::handmade_aligned_malloc(i, alignment);
    VERIFY(std::uintptr_t(p) % ALIGNMENT == 0);
    // if the buffer is wrongly allocated this will give a bad write --> check with valgrind
    for (std::size_t j = 0; j < i; j++) p[j] = 0;
    internal::handmade_aligned_free(p);
  }

  // A request that would exceed PTRDIFF_MAX bytes with its padding fails, and one within `alignment` of SIZE_MAX does
  // not wrap around to a tiny block.
  const std::size_t max_object = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
  for (std::size_t huge : {max_object - std::size_t(alignment) + 1, (std::numeric_limits<std::size_t>::max)()}) {
    char *p = static_cast<char *>(internal::handmade_aligned_malloc(huge, alignment));
    VERIFY(p == nullptr);
    internal::handmade_aligned_free(p);
    p = static_cast<char *>(internal::handmade_aligned_malloc(8, alignment));
    for (int j = 0; j < 8; j++) p[j] = char(j);
    char *q = static_cast<char *>(internal::handmade_aligned_realloc(p, huge, 8, alignment));
    VERIFY(q == nullptr);
    for (int j = 0; j < 8; j++) VERIFY_IS_EQUAL(p[j], char(j));
    internal::handmade_aligned_free(q == nullptr ? p : q);
  }
}

void check_aligned_malloc() {
  for (std::size_t i = ALIGNMENT; i < 1000; i++) {
    char *p = (char *)internal::aligned_malloc(i);
    VERIFY(std::uintptr_t(p) % ALIGNMENT == 0);
    // if the buffer is wrongly allocated this will give a bad write --> check with valgrind
    for (std::size_t j = 0; j < i; j++) p[j] = 0;
    internal::aligned_free(p);
  }
}

void check_aligned_new() {
  for (std::size_t i = ALIGNMENT; i < 1000; i++) {
    float *p = internal::aligned_new<float>(i);
    VERIFY(std::uintptr_t(p) % ALIGNMENT == 0);
    // if the buffer is wrongly allocated this will give a bad write --> check with valgrind
    for (std::size_t j = 0; j < i; j++) p[j] = 0;
    internal::aligned_delete(p, i);
  }
}

void check_aligned_stack_alloc() {
  for (int i = ALIGNMENT; i < 400; i++) {
    ei_declare_aligned_stack_constructed_variable(float, p, i, 0);
    VERIFY(std::uintptr_t(p) % ALIGNMENT == 0);
    // if the buffer is wrongly allocated this will give a bad write --> check with valgrind
    for (int j = 0; j < i; j++) p[j] = 0;
  }
}

// test compilation with both a struct and a class...
struct MyStruct {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  char dummychar;
  Vector16f avec;
};

class MyClassA {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  char dummychar;
  Vector16f avec;
};

template <typename T>
void check_dynaligned() {
  // TODO have to be updated once we support multiple alignment values
  if (T::SizeAtCompileTime % ALIGNMENT == 0) {
    T *obj = new T;
    VERIFY(T::NeedsToAlign == 1);
    VERIFY(std::uintptr_t(obj) % ALIGNMENT == 0);
    delete obj;
  }
}

// `new` must return storage that is aligned for a class holding a fixed-size or bounded object, also before C++17.
template <typename T, typename... Args>
void check_new_alignment(const Args &...args) {
  // The objects are alive together, so that an allocator aligning to 16 bytes cannot pass by chance.
  T *objects[8];
  for (T *&obj : objects) {
    obj = new T(args...);
    VERIFY(std::uintptr_t(obj) % alignof(T) == 0);
  }
  for (T *obj : objects) delete obj;
}

template <typename T>
void check_custom_new_delete() {
  {
    T *t = new T;
    delete t;
  }

  {
    std::size_t N = internal::random<std::size_t>(1, 10);
    T *t = new T[N];
    delete[] t;
  }

  {
    T *t = new (std::nothrow) T;
    VERIFY(t != nullptr);
    delete t;
  }

  {
    std::size_t N = internal::random<std::size_t>(1, 10);
    T *t = new (std::nothrow) T[N];
    VERIFY(t != nullptr);
    delete[] t;
  }

#if EIGEN_MAX_ALIGN_BYTES > 0 && (!EIGEN_HAS_CXX17_OVERALIGN)
  {
    T *t = static_cast<T *>((T::operator new)(sizeof(T)));
    (T::operator delete)(t, sizeof(T));
  }

  {
    T *t = static_cast<T *>((T::operator new)(sizeof(T)));
    (T::operator delete)(t);
  }
#endif
}

template <int Alignment>
struct alignas(Alignment) ScratchScalar {
  static int alive;
  int value;
  ScratchScalar() : value(17) {
    VERIFY(std::uintptr_t(this) % Alignment == 0);
    ++alive;
  }
  ~ScratchScalar() { --alive; }
};
template <int Alignment>
int ScratchScalar<Alignment>::alive = 0;

template <int Alignment>
void check_typed_scratch() {
  using T = ScratchScalar<Alignment>;
  STATIC_CHECK((std::is_same<decltype(internal::scratch_malloc<T>(sizeof(T))), T *>::value));
  const std::size_t sizes[] = {1, 3, EIGEN_STACK_ALLOCATION_LIMIT / sizeof(T) + 1};
  for (std::size_t size : sizes) {
    T *raw = internal::scratch_malloc<T>(sizeof(T) * size);
    VERIFY(std::uintptr_t(raw) % Alignment == 0);
    VERIFY_IS_EQUAL(T::alive, 0);
    std::memset(static_cast<void *>(raw), 0, sizeof(T) * size);
    internal::scratch_free<T>(raw);
    {
      ei_declare_aligned_stack_constructed_variable(T, data, size, nullptr);
      VERIFY_IS_EQUAL(T::alive, Index(size));
      for (std::size_t i = 0; i < size; ++i) VERIFY_IS_EQUAL(data[i].value, 17);
    }
    VERIFY_IS_EQUAL(T::alive, 0);
    T *data = internal::scratch_new<T>(size);
    VERIFY_IS_EQUAL(T::alive, Index(size));
    internal::scratch_delete(data, size);
    VERIFY_IS_EQUAL(T::alive, 0);
  }
  internal::scratch_free<T>(nullptr);
#ifdef EIGEN_EXCEPTIONS
  EIGEN_IF_CONSTEXPR (alignof(T) > EIGEN_STACK_ALIGN_BYTES &&
                      (EIGEN_STACK_ALIGN_BYTES != 0 || alignof(T) > alignof(std::max_align_t))) {
    const std::size_t overhead = alignof(T) - 1 + sizeof(void *);
    const std::size_t max_size = (std::numeric_limits<std::size_t>::max)();
    for (std::size_t bytes : {max_size, max_size - overhead + 1}) {
      VERIFY(throws_bad_alloc([&] {
        T *raw = internal::scratch_malloc<T>(bytes);
        internal::scratch_free<T>(raw);
      }));
    }
  }
#endif
  {
    T supplied[2];
    {
      ei_declare_aligned_stack_constructed_variable(T, data, 2, supplied);
      VERIFY(data == supplied);
      VERIFY_IS_EQUAL(T::alive, 2);
    }
    VERIFY_IS_EQUAL(T::alive, 2);
  }
  VERIFY_IS_EQUAL(T::alive, 0);
#if defined(EIGEN_ALLOCA) && !defined(EIGEN_NO_ALLOCA)
  {
    T supplied[3];
    using Vector = Matrix<T, Dynamic, 1>;
    using View = Map<Vector, Unaligned>;
    View input(supplied, 3);
    internal::local_nested_eval_wrapper<View, 2, true> copy(input, nullptr);
    VERIFY(std::uintptr_t(copy.object.data()) % Alignment == 0);
    VERIFY_IS_EQUAL(copy.object(0).value, 17);
  }
  VERIFY_IS_EQUAL(T::alive, 0);
#endif
}

// A scalar aligned beyond what malloc and Eigen's default storage alignment provide must still be constructed at an
// aligned address. The allocations in between shift where malloc places the next block.
template <typename Scalar>
void check_overaligned_dynamic_storage() {
  using Vec = Matrix<Scalar, Dynamic, 1, DontAlign>;
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using StdVec = std::vector<Scalar, aligned_allocator<Scalar>>;
  const auto aligned = [](const Scalar *p) { return std::uintptr_t(p) % alignof(Scalar) == 0; };
  overaligned_scalar_misplaced_objects() = 0;
  std::vector<void *> perturbation;
  for (int n = 1; n <= 24; ++n) {
    perturbation.push_back(std::malloc(8 * n));
    Vec v(n);
    VERIFY(aligned(v.data()));
    v.conservativeResize(n + 5);
    VERIFY(aligned(v.data()));
    v.resize(2 * n + 1);
    VERIFY(aligned(v.data()));
    Vec copy(v);
    VERIFY(aligned(copy.data()));
    Mat m(n, 3);
    VERIFY(aligned(m.data()));
    m.conservativeResize(n + 1, 4);
    VERIFY(aligned(m.data()));
    StdVec std_vec(n);
    VERIFY(aligned(std_vec.data()));
    std_vec.resize(3 * n);
    VERIFY(aligned(std_vec.data()));
    Scalar *array = internal::aligned_new<Scalar>(n);
    VERIFY(aligned(array));
    internal::aligned_delete(array, n);
  }
  for (void *p : perturbation) std::free(p);
  VERIFY_IS_EQUAL(overaligned_scalar_misplaced_objects(), 0);
}

// Alignments above 256 bytes, which the byte-offset allocator cannot represent, with the values kept across
// reallocation.
template <typename Scalar>
void check_page_aligned_storage() {
  using Vec = Matrix<Scalar, Dynamic, 1, DontAlign>;
  using StdVec = std::vector<Scalar, aligned_allocator<Scalar>>;
  const auto aligned = [](const Scalar *p) { return std::uintptr_t(p) % alignof(Scalar) == 0; };
  overaligned_scalar_misplaced_objects() = 0;
  std::vector<void *> perturbation;
  for (int n = 1; n <= 12; ++n) {
    perturbation.push_back(std::malloc(24 * n));
    Vec v(n);
    for (int i = 0; i < n; ++i) v(i) = Scalar(i);
    for (int size : {n + 1, 7 * n, 3 * n, n}) {
      v.conservativeResize(size);
      VERIFY(aligned(v.data()));
      for (int i = 0; i < (std::min)(n, size); ++i) VERIFY_IS_EQUAL(v(i).value, float(i));
    }
    StdVec std_vec;
    for (int i = 0; i < 3 * n; ++i) {
      std_vec.push_back(Scalar(i));
      VERIFY(aligned(std_vec.data()));
    }
    for (int i = 0; i < 3 * n; ++i) VERIFY_IS_EQUAL(std_vec[i].value, float(i));
    Scalar *array = internal::aligned_new<Scalar>(n);
    VERIFY(aligned(array));
    internal::aligned_delete(array, n);
  }
  for (void *p : perturbation) std::free(p);
  VERIFY_IS_EQUAL(overaligned_scalar_misplaced_objects(), 0);
}

EIGEN_DECLARE_TEST(dynalloc) {
#ifdef EIGEN_EXCEPTIONS
  VERIFY(throws_bad_alloc([] { internal::allocation_bytes<float>((std::numeric_limits<std::size_t>::max)()); }));
#if EIGEN_HAS_BUILTIN_INT128
  // Truncating this count to size_t would request an empty allocation.
  const __uint128_t wide_count = __uint128_t((std::numeric_limits<std::size_t>::max)()) + 1;
  VERIFY(throws_bad_alloc([&] {
    float *ptr = internal::conditional_aligned_new_auto<float, true>(wide_count);
    internal::conditional_aligned_delete_auto<float, true>(ptr, 0);
  }));
  VERIFY(throws_bad_alloc([&] {
    ei_declare_aligned_stack_constructed_variable(float, ptr, wide_count, nullptr);
    EIGEN_UNUSED_VARIABLE(ptr);
  }));
#endif
#endif
  CALL_SUBTEST((check_page_aligned_storage<OverAlignedScalar<512, false>>()));
  CALL_SUBTEST((check_page_aligned_storage<OverAlignedScalar<512, true>>()));
  CALL_SUBTEST((check_page_aligned_storage<OverAlignedScalar<4096, false>>()));
  CALL_SUBTEST((check_page_aligned_storage<OverAlignedScalar<4096, true>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<32, false>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<64, false>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<128, false>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<32, true>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<64, true>>()));
  CALL_SUBTEST((check_overaligned_dynamic_storage<OverAlignedScalar<128, true>>()));
  CALL_SUBTEST(check_typed_scratch<16>());
  CALL_SUBTEST(check_typed_scratch<64>());
  CALL_SUBTEST(check_typed_scratch<512>());
  // low level dynamic memory allocation
  CALL_SUBTEST(check_handmade_aligned_malloc());
  CALL_SUBTEST(check_aligned_malloc());
  CALL_SUBTEST(check_aligned_new());
  CALL_SUBTEST(check_aligned_stack_alloc());

  for (int i = 0; i < g_repeat * 100; ++i) {
    CALL_SUBTEST(check_custom_new_delete<Vector4f>());
    CALL_SUBTEST(check_custom_new_delete<Vector2f>());
    CALL_SUBTEST(check_custom_new_delete<Matrix4f>());
    CALL_SUBTEST(check_custom_new_delete<MatrixXi>());
    CALL_SUBTEST(check_custom_new_delete<BoundedVector4f>());
    CALL_SUBTEST((check_custom_new_delete<DiagonalMatrix<double, 4>>()));
    CALL_SUBTEST(check_custom_new_delete<PermutationMatrix<8>>());
    CALL_SUBTEST(check_custom_new_delete<Transpositions<8>>());
    CALL_SUBTEST((check_custom_new_delete<ScaledPermutationMatrix<double, 4>>()));
    CALL_SUBTEST(check_custom_new_delete<SkewSymmetricMatrix3<double>>());
  }

  // A bounded object holds the same aligned array as the fixed-size object of its maximal size.
  STATIC_CHECK(int(BoundedVector4f::NeedsToAlign) == int(Vector4f::NeedsToAlign));
  CALL_SUBTEST(check_new_alignment<BoundedVector4d>());
  CALL_SUBTEST((check_new_alignment<DiagonalMatrix<double, 4>>()));
  CALL_SUBTEST((check_new_alignment<DiagonalMatrix<double, Dynamic, 4>>()));
  CALL_SUBTEST(check_new_alignment<PermutationMatrix<8>>());
  CALL_SUBTEST(check_new_alignment<Transpositions<8>>());
  CALL_SUBTEST((check_new_alignment<ScaledPermutationMatrix<double, 4>>()));
  CALL_SUBTEST(check_new_alignment<SkewSymmetricMatrix3<double>>());

// check static allocation, who knows ?
#if EIGEN_MAX_STATIC_ALIGN_BYTES
  for (int i = 0; i < g_repeat * 100; ++i) {
    CALL_SUBTEST(check_dynaligned<Vector4f>());
    CALL_SUBTEST(check_dynaligned<Vector2d>());
    CALL_SUBTEST(check_dynaligned<Matrix4f>());
    CALL_SUBTEST(check_dynaligned<Vector4d>());
    CALL_SUBTEST(check_dynaligned<Vector4i>());
    CALL_SUBTEST(check_dynaligned<Vector8f>());
    CALL_SUBTEST(check_dynaligned<Vector16f>());
  }

  // A fixed-size object is aligned to the largest power of two that divides its byte size, capped at
  // EIGEN_MAX_STATIC_ALIGN_BYTES: 64 for Vector16f even where the cap is 128.
  constexpr int kVector16fAlignment = internal::traits<Vector16f>::Alignment;
  STATIC_CHECK(kVector16fAlignment == (std::min)(EIGEN_MAX_STATIC_ALIGN_BYTES, int(sizeof(Vector16f))));
  {
    MyStruct foo0;
    VERIFY(std::uintptr_t(foo0.avec.data()) % kVector16fAlignment == 0);
    MyClassA fooA;
    VERIFY(std::uintptr_t(fooA.avec.data()) % kVector16fAlignment == 0);
  }

  // dynamic allocation, single object
  for (int i = 0; i < g_repeat * 100; ++i) {
    MyStruct *foo0 = new MyStruct();
    VERIFY(std::uintptr_t(foo0->avec.data()) % kVector16fAlignment == 0);
    MyClassA *fooA = new MyClassA();
    VERIFY(std::uintptr_t(fooA->avec.data()) % kVector16fAlignment == 0);
    delete foo0;
    delete fooA;
  }

  // dynamic allocation, array
  const int N = 10;
  for (int i = 0; i < g_repeat * 100; ++i) {
    MyStruct *foo0 = new MyStruct[N];
    VERIFY(std::uintptr_t(foo0->avec.data()) % kVector16fAlignment == 0);
    MyClassA *fooA = new MyClassA[N];
    VERIFY(std::uintptr_t(fooA->avec.data()) % kVector16fAlignment == 0);
    delete[] foo0;
    delete[] fooA;
  }
#endif
}
