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
#include "NonCommutativeScalar.h"

#include <array>
#include <Eigen/src/Core/util/Meta.h>

struct FooReturnType {
  using ReturnType = int;
};

struct CommutativeScalarOptIn {};
struct UnannotatedScalar {};
namespace Eigen {
template <>
struct ScalarBinaryOpTraits<CommutativeScalarOptIn, CommutativeScalarOptIn> {
  using ReturnType = CommutativeScalarOptIn;
  static constexpr bool IsCommutative = true;
};
}  // namespace Eigen

using Eigen::internal::apply_op_from_right;
using Eigen::internal::concat;
using Eigen::internal::contained_in_list_gf;
// Eigen::internal::get is intentionally left fully-qualified below: test/main.h
// does `using namespace Eigen;`, and Eigen/src/Core/StructuredBindings.h defines
// free functions `Eigen::get` that would otherwise clash with this metafunction.
using Eigen::internal::skip;
using Eigen::internal::type_list;

struct dummy_a {};
struct dummy_b {};
struct dummy_c {};
struct dummy_d {};
struct dummy_e {};

// dummy operation for testing apply
template <typename A, typename B>
struct dummy_op;
template <>
struct dummy_op<dummy_b, dummy_a> {
  using type = dummy_d;
};
template <>
struct dummy_op<dummy_c, dummy_a> {
  using type = dummy_b;
};
template <>
struct dummy_op<dummy_a, dummy_a> {
  using type = dummy_e;
};

template <typename A, typename B>
struct dummy_test {
  constexpr static bool value = false;
  constexpr static int global_flags = 0;
};
template <>
struct dummy_test<dummy_a, dummy_a> {
  constexpr static bool value = true;
  constexpr static int global_flags = 1;
};
template <>
struct dummy_test<dummy_b, dummy_b> {
  constexpr static bool value = true;
  constexpr static int global_flags = 2;
};
template <>
struct dummy_test<dummy_c, dummy_c> {
  constexpr static bool value = true;
  constexpr static int global_flags = 4;
};

static void test_concat() {
  VERIFY((std::is_same<typename concat<type_list<dummy_a, dummy_a>, type_list<>>::type,
                       type_list<dummy_a, dummy_a>>::value));
  VERIFY((std::is_same<typename concat<type_list<>, type_list<dummy_a, dummy_a>>::type,
                       type_list<dummy_a, dummy_a>>::value));
  VERIFY((std::is_same<typename concat<type_list<dummy_a, dummy_a>, type_list<dummy_a, dummy_a>>::type,
                       type_list<dummy_a, dummy_a, dummy_a, dummy_a>>::value));
  VERIFY((std::is_same<typename concat<type_list<dummy_a, dummy_a>, type_list<dummy_b, dummy_c>>::type,
                       type_list<dummy_a, dummy_a, dummy_b, dummy_c>>::value));
  VERIFY((std::is_same<typename concat<type_list<dummy_a>, type_list<dummy_b, dummy_c>>::type,
                       type_list<dummy_a, dummy_b, dummy_c>>::value));
}

static void test_skip() {
  using tl = type_list<dummy_a, dummy_a, dummy_b, dummy_b, dummy_c, dummy_c>;

  VERIFY((std::is_same<typename skip<0, tl>::type,
                       type_list<dummy_a, dummy_a, dummy_b, dummy_b, dummy_c, dummy_c>>::value));
  VERIFY((std::is_same<typename skip<1, tl>::type, type_list<dummy_a, dummy_b, dummy_b, dummy_c, dummy_c>>::value));
  VERIFY((std::is_same<typename skip<2, tl>::type, type_list<dummy_b, dummy_b, dummy_c, dummy_c>>::value));
  VERIFY((std::is_same<typename skip<3, tl>::type, type_list<dummy_b, dummy_c, dummy_c>>::value));
  VERIFY((std::is_same<typename skip<4, tl>::type, type_list<dummy_c, dummy_c>>::value));
  VERIFY((std::is_same<typename skip<5, tl>::type, type_list<dummy_c>>::value));
  VERIFY((std::is_same<typename skip<6, tl>::type, type_list<>>::value));
  VERIFY((std::is_same<typename skip<7, tl>::type, type_list<>>::value));
}

static void test_get() {
  using tl = type_list<dummy_a, dummy_a, dummy_b, dummy_b, dummy_c, dummy_c>;
  using il = std::integer_sequence<int, 4, 8, 15, 16, 23, 42>;

  VERIFY((std::is_same<typename Eigen::internal::get<0, tl>::type, dummy_a>::value));
  VERIFY((std::is_same<typename Eigen::internal::get<1, tl>::type, dummy_a>::value));
  VERIFY((std::is_same<typename Eigen::internal::get<2, tl>::type, dummy_b>::value));
  VERIFY((std::is_same<typename Eigen::internal::get<3, tl>::type, dummy_b>::value));
  VERIFY((std::is_same<typename Eigen::internal::get<4, tl>::type, dummy_c>::value));
  VERIFY((std::is_same<typename Eigen::internal::get<5, tl>::type, dummy_c>::value));

  VERIFY_IS_EQUAL(((int)Eigen::internal::get<0, il>::value), 4);
  VERIFY_IS_EQUAL(((int)Eigen::internal::get<1, il>::value), 8);
  VERIFY_IS_EQUAL(((int)Eigen::internal::get<2, il>::value), 15);
  VERIFY_IS_EQUAL(((int)Eigen::internal::get<3, il>::value), 16);
  VERIFY_IS_EQUAL(((int)Eigen::internal::get<4, il>::value), 23);
  VERIFY_IS_EQUAL(((int)Eigen::internal::get<5, il>::value), 42);
}

static void test_apply_op() {
  using tl = type_list<dummy_a, dummy_b, dummy_c>;
  VERIFY((!!std::is_same<typename apply_op_from_right<dummy_op, dummy_a, tl>::type,
                         type_list<dummy_e, dummy_d, dummy_b>>::value));
  VERIFY((!!std::is_same<typename apply_op_from_right<dummy_op, dummy_a, type_list<>>::type, type_list<>>::value));
}

static void test_contained_in_list_gf() {
  using tl = type_list<dummy_a, dummy_b, dummy_c>;

  VERIFY((!!contained_in_list_gf<dummy_test, dummy_a, tl>::value));
  VERIFY((!!contained_in_list_gf<dummy_test, dummy_b, tl>::value));
  VERIFY((!!contained_in_list_gf<dummy_test, dummy_c, tl>::value));
  VERIFY((!contained_in_list_gf<dummy_test, dummy_d, tl>::value));
  VERIFY((!contained_in_list_gf<dummy_test, dummy_e, tl>::value));

  VERIFY_IS_EQUAL(((int)contained_in_list_gf<dummy_test, dummy_a, tl>::global_flags), 1);
  VERIFY_IS_EQUAL(((int)contained_in_list_gf<dummy_test, dummy_b, tl>::global_flags), 2);
  VERIFY_IS_EQUAL(((int)contained_in_list_gf<dummy_test, dummy_c, tl>::global_flags), 4);
  VERIFY_IS_EQUAL(((int)contained_in_list_gf<dummy_test, dummy_d, tl>::global_flags), 0);
  VERIFY_IS_EQUAL(((int)contained_in_list_gf<dummy_test, dummy_e, tl>::global_flags), 0);
}

EIGEN_DECLARE_TEST(meta) {
  using Quaternion = noncommutative_scalar::Quaternion;
  STATIC_CHECK(NumTraits<Quaternion>::IsComplex);
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<double>>::value));
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<std::complex<double>>>::value));
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<double, float>>::value));
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<double, std::complex<double>>>::value));
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<std::complex<double>, double>>::value));
  STATIC_CHECK((!internal::functor_is_commutative<internal::scalar_product_op<Quaternion>>::value));
  STATIC_CHECK((!internal::functor_is_commutative<internal::scalar_product_op<Quaternion, double>>::value));
  STATIC_CHECK((!internal::functor_is_commutative<internal::scalar_product_op<double, Quaternion>>::value));
  STATIC_CHECK((internal::functor_is_commutative<internal::scalar_product_op<CommutativeScalarOptIn>>::value));
  STATIC_CHECK((!internal::functor_is_commutative<internal::scalar_product_op<UnannotatedScalar>>::value));

  VERIFY((std::is_same<float, float>::value));
  VERIFY((!std::is_same<float, double>::value));
  VERIFY((!std::is_same<float, float&>::value));
  VERIFY((!std::is_same<float, const float&>::value));

  VERIFY((std::is_same<float, internal::remove_all_t<const float&>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<const float*>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<const float*&>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<float**>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<float**&>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<float* const*&>>::value));
  VERIFY((std::is_same<float, internal::remove_all_t<float* const>>::value));

  // test add_const_on_value_type
  VERIFY((std::is_same<internal::add_const_on_value_type_t<float&>, float const&>::value));
  VERIFY((std::is_same<internal::add_const_on_value_type_t<float*>, float const*>::value));

  VERIFY((std::is_same<internal::add_const_on_value_type_t<float>, const float>::value));
  VERIFY((std::is_same<internal::add_const_on_value_type_t<const float>, const float>::value));

  VERIFY((std::is_same<internal::add_const_on_value_type_t<const float* const>, const float* const>::value));
  VERIFY((std::is_same<internal::add_const_on_value_type_t<float* const>, const float* const>::value));

  // is_convertible
  STATIC_CHECK((std::is_convertible<float, double>::value));
  STATIC_CHECK((std::is_convertible<int, double>::value));
  STATIC_CHECK((std::is_convertible<int, short>::value));
  STATIC_CHECK((std::is_convertible<short, int>::value));
  STATIC_CHECK((std::is_convertible<double, int>::value));
  STATIC_CHECK((std::is_convertible<double, std::complex<double>>::value));
  STATIC_CHECK((!std::is_convertible<std::complex<double>, double>::value));
  STATIC_CHECK((std::is_convertible<Array33f, Matrix3f>::value));
  STATIC_CHECK((std::is_convertible<Matrix3f&, Matrix3f>::value));
  STATIC_CHECK((std::is_convertible<Matrix3f&, Matrix3f&>::value));
  STATIC_CHECK((std::is_convertible<Matrix3f&, const Matrix3f&>::value));
  STATIC_CHECK((std::is_convertible<const Matrix3f&, Matrix3f>::value));
  STATIC_CHECK((std::is_convertible<const Matrix3f&, const Matrix3f&>::value));
  STATIC_CHECK((!std::is_convertible<const Matrix3f&, Matrix3f&>::value));
  STATIC_CHECK((!std::is_convertible<const Matrix3f, Matrix3f&>::value));
  STATIC_CHECK(!(std::is_convertible<Matrix3f, Matrix3f&>::value));

  STATIC_CHECK(!(std::is_convertible<int, int&>::value));
  STATIC_CHECK((std::is_convertible<const int, const int&>::value));

  // STATIC_CHECK((!std::is_convertible<Matrix3f,Matrix3d>::value )); //does not even compile because the
  // conversion is prevented by a static assertion
  STATIC_CHECK((!std::is_convertible<Array33f, int>::value));
  STATIC_CHECK((!std::is_convertible<MatrixXf, float>::value));
  {
    MatrixXf A, B;
    VectorXf a, b;
    VERIFY((std::is_convertible<decltype(a.dot(b)), float>::value));
    VERIFY((std::is_convertible<decltype(a.transpose() * b), float>::value));
    VERIFY((!std::is_convertible<decltype(A * B), float>::value));
    VERIFY((std::is_convertible<decltype(A * B), MatrixXf>::value));
  }

  {
    VERIFY((std::is_convertible<decltype(fix<3>()), int>::value));
    VERIFY((!std::is_convertible<int, decltype(fix<DynamicIndex>())>::value));
  }

  VERIFY((internal::has_ReturnType<FooReturnType>::value));
  VERIFY((internal::has_ReturnType<ScalarBinaryOpTraits<int, int>>::value));
  VERIFY((!internal::has_ReturnType<MatrixXf>::value));
  VERIFY((!internal::has_ReturnType<int>::value));

  // size_at_compile_time falls back to Dynamic rather than overflowing int
  // (46341^2 is the first square past INT_MAX).
  STATIC_CHECK((internal::size_at_compile_time(0, Dynamic) == 0));
  STATIC_CHECK((internal::size_at_compile_time(3, Dynamic) == Dynamic));
  STATIC_CHECK((internal::size_at_compile_time(46340, 46340) == 46340 * 46340));
  STATIC_CHECK((internal::size_at_compile_time(46341, 46341) == Dynamic));
  STATIC_CHECK((internal::size_at_compile_time(1 << 16, 1 << 16) == Dynamic));

  CALL_SUBTEST(test_concat());
  CALL_SUBTEST(test_skip());
  CALL_SUBTEST(test_get());
  CALL_SUBTEST(test_apply_op());
  CALL_SUBTEST(test_contained_in_list_gf());
}
