// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2021 Andrew Johnson <andrew.johnson@arjohnsonau.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include <type_traits>
#include "main.h"

// Base of local view functors that return a sub-object at a fixed offset (a local class cannot declare the alias
// without -Wunused-local-typedefs firing).
struct UnaryViewFixedOffset {
  using IsFixedOffsetView = std::true_type;
};

struct UnaryViewBox {
  explicit UnaryViewBox(double v = 0.) : value(v) {}

  double value;
};

namespace Eigen {
template <>
struct NumTraits<UnaryViewBox> : NumTraits<double> {
  using Real = UnaryViewBox;
  using NonInteger = UnaryViewBox;
  using Nested = UnaryViewBox;
  enum {
    IsComplex = 0,
    IsInteger = 0,
    IsSigned = 1,
    RequireInitialization = 1,
    ReadCost = NumTraits<double>::ReadCost,
    AddCost = NumTraits<double>::AddCost,
    MulCost = NumTraits<double>::MulCost
  };
};

namespace internal {
struct unaryview_box_ref_op {
  EIGEN_EMPTY_STRUCT_CTOR(unaryview_box_ref_op)
  using IsFixedOffsetView = std::true_type;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE double& operator()(const UnaryViewBox& box) const {
    return numext::real_ref(*const_cast<double*>(&box.value));
  }
};

template <>
struct functor_traits<unaryview_box_ref_op> {
  enum { Cost = 0, PacketAccess = false };
};
}  // namespace internal
}  // namespace Eigen

template <int OuterStride, int InnerStride, typename VectorType>
void unaryview_stride(const VectorType& m) {
  using Scalar = typename VectorType::Scalar;
  Index rows = m.rows();
  Index cols = m.cols();
  VectorType vec = VectorType::Random(rows, cols);

  struct view_op : UnaryViewFixedOffset {
    EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Scalar& operator()(const Scalar& v) const { return v; }
  };

  CwiseUnaryView<view_op, VectorType, Stride<OuterStride, InnerStride>> vec_view(vec);
  VERIFY(vec_view.outerStride() == (OuterStride == 0 ? 0 : OuterStride));
  VERIFY(vec_view.innerStride() == (InnerStride == 0 ? 1 : InnerStride));
}

// A negative stride of the nested expression stays negative, scaled by the scalar size ratio.
template <typename Scalar>
void test_unaryview_negative_strides() {
  using Complex = std::complex<Scalar>;
  using VectorXc = Matrix<Complex, Dynamic, 1>;
  using RowMajorMatrixXc = Matrix<Complex, Dynamic, Dynamic, RowMajor>;
  const Index n = 8;
  const Index step = -1;  // opaque to the type system: the strides are known only at run time

  VectorXc x = VectorXc::Random(n);
  auto reversed = x(seqN(n - 1, n, step));
  VERIFY_IS_EQUAL(reversed.innerStride(), -1);
  auto re = reversed.real();
  auto im = reversed.imag();
  VERIFY_IS_EQUAL(re.innerStride(), -2);
  VERIFY_IS_EQUAL(im.innerStride(), -2);
  for (Index i = 0; i < n; ++i) {
    VERIFY_IS_EQUAL(re(i), numext::real(x(n - 1 - i)));
    VERIFY_IS_EQUAL(im(i), numext::imag(x(n - 1 - i)));
  }
  Ref<Matrix<Scalar, Dynamic, 1>, 0, InnerStride<>> ref(re);
  VERIFY_IS_EQUAL(ref.innerStride(), -2);
  VERIFY(ref.data() == re.data());
  for (Index i = 0; i < n; ++i) VERIFY_IS_EQUAL(ref(i), re(i));

  RowMajorMatrixXc A = RowMajorMatrixXc::Random(n, 3);
  auto flipped = A(seqN(n - 1, n, step), Eigen::placeholders::all);
  VERIFY_IS_EQUAL(flipped.outerStride(), -3);
  VERIFY_IS_EQUAL(flipped.real().outerStride(), -6);
  VERIFY_IS_EQUAL(flipped.real().innerStride(), 2);
  VERIFY_IS_EQUAL(flipped.imag().outerStride(), -6);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < 3; ++j) VERIFY_IS_EQUAL(flipped.real()(i, j), numext::real(A(n - 1 - i, j)));
  Ref<Matrix<Scalar, Dynamic, Dynamic, RowMajor>, 0, Stride<Dynamic, Dynamic>> refm(flipped.imag());
  VERIFY_IS_EQUAL(refm.outerStride(), -6);
  VERIFY_IS_EQUAL(refm.innerStride(), 2);
}

void test_mutable_unaryview() {
  struct Vec3 {
    double x;
    double y;
    double z;
  };

  Eigen::Vector<Vec3, 3> m;
  auto x_view = m.unaryViewExpr([](Vec3& v) -> double& { return v.x; });
  auto y_view = m.unaryViewExpr([](Vec3& v) -> double& { return v.y; });
  auto z_view = m.unaryViewExpr([](Vec3& v) -> double& { return v.z; });

  x_view.setConstant(1);
  y_view.setConstant(2);
  z_view.setConstant(3);

  for (int i = 0; i < m.size(); ++i) {
    VERIFY_IS_EQUAL(m(i).x, 1);
    VERIFY_IS_EQUAL(m(i).y, 2);
    VERIFY_IS_EQUAL(m(i).z, 3);
  }
}

void test_unaryview_pointer_result() {
  struct Payload {
    double value;
  };

  struct Holder {
    Payload* ptr;
  };

  struct pointer_view_op {
    Payload*& operator()(Holder& x) const { return x.ptr; }
    Payload* const& operator()(const Holder& x) const { return x.ptr; }
  };

  Payload p0 = {0.0};
  Payload p1 = {1.0};
  Payload p2 = {2.0};

  Eigen::Vector<Holder, 2> holders;
  holders(0).ptr = &p0;
  holders(1).ptr = &p1;

  auto view = holders.unaryViewExpr(pointer_view_op());
  VERIFY((std::is_same<typename Eigen::internal::traits<decltype(view)>::Scalar, Payload*>::value));

  Eigen::Vector<Payload*, 2> out = view;
  VERIFY_IS_EQUAL(out(0), &p0);
  VERIFY_IS_EQUAL(out(1), &p1);

  view(0) = &p2;
  VERIFY_IS_EQUAL(holders(0).ptr, &p2);
}

void test_unaryview_solve() {
  // Random upper-triangular system.
  Eigen::MatrixXd A = Eigen::MatrixXd::Random(5, 5);
  A.triangularView<Eigen::Lower>().setZero();
  A.diagonal().setRandom();
  Eigen::VectorXd b = Eigen::VectorXd::Random(5);

  struct trivial_view_op {
    double& operator()(double& x) const { return x; }
    const double& operator()(const double& x) const { return x; }
  };

  // Non-const view:
  {
    auto b_view = b.unaryViewExpr(trivial_view_op());
    b_view(0) = 1;  // Allows modification.
    Eigen::VectorXd x = A.triangularView<Eigen::Upper>().solve(b_view);
    VERIFY_IS_APPROX(A * x, b);
  }

  // Const view:
  {
    const auto b_view = b.unaryViewExpr(trivial_view_op());
    Eigen::VectorXd x = A.triangularView<Eigen::Upper>().solve(b_view);
    VERIFY_IS_APPROX(A * x, b);
  }

  // Non-const view of const matrix:
  {
    const Eigen::VectorXd const_b = b;
    auto b_view = const_b.unaryViewExpr(trivial_view_op());
    Eigen::VectorXd x = A.triangularView<Eigen::Upper>().solve(b_view);
    VERIFY_IS_APPROX(A * x, b);
  }

  // Const view of const matrix:
  {
    const Eigen::VectorXd const_b = b;
    const auto b_view = const_b.unaryViewExpr(trivial_view_op());
    Eigen::VectorXd x = A.triangularView<Eigen::Upper>().solve(b_view);
    VERIFY_IS_APPROX(A * x, b);
  }

  // Eigen::MatrixXd out =
  //       mat_in.real()
  //             .triangularView<Eigen::Upper>()
  //             .solve(mat_in.unaryViewExpr([&](const auto& x){ return std::real(x); }));
}

void test_unaryview_direct_access_product() {
  using BoxMatrix = Matrix<UnaryViewBox, Dynamic, Dynamic>;

  BoxMatrix a(4, 4), b(4, 4);
  MatrixXd a_values(4, 4), b_values(4, 4);

  for (Index j = 0; j < a.cols(); ++j) {
    for (Index i = 0; i < a.rows(); ++i) {
      a_values(i, j) = 1. + 0.5 * double(i) + 0.25 * double(j);
      b_values(i, j) = -0.75 + 0.125 * double(i) - 0.5 * double(j);
      a(i, j).value = a_values(i, j);
      b(i, j).value = b_values(i, j);
    }
  }

  CwiseUnaryView<internal::unaryview_box_ref_op, BoxMatrix> a_view(a);
  CwiseUnaryView<internal::unaryview_box_ref_op, BoxMatrix> b_view(b);

  const auto& const_a_view = a_view;
  const auto& const_b_view = b_view;
  VERIFY_IS_EQUAL(&const_a_view.coeffRef(0, 0), &a(0, 0).value);
  VERIFY_IS_EQUAL(&const_b_view.coeffRef(0, 0), &b(0, 0).value);

  MatrixXd actual = a_view * b_view;
  VERIFY_IS_APPROX(actual, a_values * b_values);
}

void test_unaryview_empty() {
  // An empty view has no coefficient 0, so data() has nothing to apply the functor to.
  struct counting_view_op : UnaryViewFixedOffset {
    Index* calls;
    double& operator()(UnaryViewBox& box) const {
      ++*calls;
      return box.value;
    }
    const double& operator()(const UnaryViewBox& box) const {
      ++*calls;
      return box.value;
    }
  };

  Index calls = 0;
  Matrix<UnaryViewBox, Dynamic, 1> boxes(0);
  counting_view_op op;
  op.calls = &calls;
  auto view = boxes.unaryViewExpr(op);
  const auto& const_view = view;
  VERIFY(view.data() == nullptr);
  VERIFY(const_view.data() == nullptr);

  // Direct access sends all of these through data().
  MatrixXd m(3, 0);
  const VectorXd zero = VectorXd::Zero(3);
  VERIFY_IS_EQUAL(VectorXd(m * view), zero);
  VERIFY_IS_EQUAL(RowVectorXd(view.transpose() * m.transpose()), zero.transpose());
  for (double& x : view) x = 0.;
  Ref<VectorXd, 0, InnerStride<>> view_ref(view);
  VERIFY_IS_EQUAL(view_ref.size(), Index(0));
  VERIFY_IS_EQUAL(calls, Index(0));

  // real() and imag() are views too. Over an empty indexed view, coefficient 0 fails the index assertion.
  VectorXcd z(0);
  VERIFY_IS_EQUAL(VectorXd(m * z.real()), zero);
  VERIFY_IS_EQUAL(VectorXd(m * z(seqN(0, 0, 2)).imag()), zero);
}

// A functor that follows an index returns no sub-object at a fixed offset, so the view is not a strided array.
void test_unaryview_gather() {
  using internal::view_functor_has_direct_access;
  const Index n = 12;
  VectorXd params = VectorXd::LinSpaced(n, 1., 12.);
  const VectorXd original = params;
  VectorXi indices(4);
  indices << 7, 0, 1, 2;
  const Index touched[] = {7, 0, 1, 2};

  MatrixXd J = MatrixXd::Random(4, 3);
  VectorXd r = VectorXd::Random(3);
  MatrixXd K = MatrixXd::Random(3, 4);
  auto gather = [&](const Index& i) -> double& { return params[i]; };

  Matrix<Index, Dynamic, 1> idx = indices.cast<Index>();
  auto view = idx.unaryViewExpr(gather);
  VERIFY(!(internal::traits<decltype(view)>::Flags & DirectAccessBit));
  VERIFY(!(internal::evaluator<decltype(view)>::Flags & DirectAccessBit));
  VERIFY(!(internal::traits<decltype(view.segment(1, 2))>::Flags & DirectAccessBit));

  VectorXd expected = original;
  VectorXd delta = J * r;
  for (int k = 0; k < 4; ++k) expected(touched[k]) += delta(k);
  // noalias() needs a destination with direct access, which a gather view does not have; += evaluates a temporary.
  view += J * r;
  VERIFY_IS_APPROX(params, expected);

  VectorXd gathered(4);
  for (int k = 0; k < 4; ++k) gathered(k) = params(touched[k]);
  VectorXd product = K * view;
  VERIFY_IS_APPROX(product, K * gathered);
  RowVectorXd rowproduct = view.transpose() * K.transpose();
  VERIFY_IS_APPROX(rowproduct, (K * gathered).transpose());

  Ref<const VectorXd> ref(view);
  VERIFY(ref.data() != params.data() + 7);
  VERIFY_IS_APPROX(VectorXd(ref), gathered);

  VectorXd blk = view.segment(1, 2);
  VERIFY_IS_APPROX(blk, gathered.segment(1, 2));
  view.segment(1, 2).setZero();
  VERIFY_IS_EQUAL(params(0), 0.);
  VERIFY_IS_EQUAL(params(1), 0.);
  VERIFY_IS_EQUAL(params(8), original(8));

  Index k = 0;
  for (double& x : view) x = double(++k);
  for (k = 0; k < 4; ++k) VERIFY_IS_EQUAL(params(touched[k]), double(k + 1));
  VERIFY_IS_EQUAL(params(3), original(3));
  VERIFY_IS_EQUAL(params(11), original(11));

  // real() and imag() views, and a data member view declaring IsFixedOffsetView, keep direct access.
  VERIFY((internal::traits<decltype(std::declval<VectorXcd&>().real())>::Flags & DirectAccessBit) != 0);
  VERIFY((internal::traits<decltype(std::declval<VectorXcd&>().imag())>::Flags & DirectAccessBit) != 0);
  VERIFY((internal::evaluator<decltype(std::declval<VectorXcd&>().real())>::Flags & DirectAccessBit) != 0);
  VERIFY((internal::evaluator<decltype(std::declval<MatrixXcf&>().imag())>::Flags & DirectAccessBit) != 0);
  using BoxView = CwiseUnaryView<internal::unaryview_box_ref_op, Matrix<UnaryViewBox, Dynamic, 1>>;
  VERIFY((internal::traits<BoxView>::Flags & DirectAccessBit) != 0);
  VERIFY((view_functor_has_direct_access<internal::scalar_real_ref_op<std::complex<float>>>::value));
  VERIFY(!(view_functor_has_direct_access<decltype(gather)>::value));
}

template <typename View, typename = void>
struct unaryview_has_data : std::false_type {};
template <typename View>
struct unaryview_has_data<View, internal::void_t<decltype(std::declval<View&>().data())>> : std::true_type {};

// A lambda cannot declare IsFixedOffsetView; fixedOffsetView() opts it in to direct access.
void test_unaryview_fixed_offset_wrapper() {
  using Cd = std::complex<double>;
  // Reads reach the functor through a const reference, so it takes one and casts it away, like unaryview_box_ref_op.
  auto imag_of = [](const Cd& c) -> double& { return numext::imag_ref(const_cast<Cd&>(c)); };

  MatrixXcd Z = MatrixXcd::Random(4, 3);
  const MatrixXcd Z0 = Z;

  // Without the wrapper the view has no direct access.
  using Plain = decltype(Z.unaryViewExpr(imag_of));
  static_assert(!unaryview_has_data<Plain>::value, "a lambda view must not have data()");
  VERIFY(!(internal::traits<Plain>::Flags & DirectAccessBit));

  auto view = Z.unaryViewExpr(fixedOffsetView(imag_of));
  using Wrapped = decltype(view);
  static_assert(unaryview_has_data<Wrapped>::value, "a fixedOffsetView() view must have data()");
  VERIFY((internal::traits<Wrapped>::Flags & DirectAccessBit) != 0);
  VERIFY((internal::evaluator<Wrapped>::Flags & DirectAccessBit) != 0);
  VERIFY_IS_EQUAL(view.innerStride(), 2);
  VERIFY_IS_EQUAL(view.outerStride(), 8);
  VERIFY_IS_EQUAL(view.data(), reinterpret_cast<double*>(Z.data()) + 1);

  // Same strides and coefficients as imag().
  VERIFY_IS_EQUAL(view.innerStride(), Z.imag().innerStride());
  VERIFY_IS_EQUAL(view.outerStride(), Z.imag().outerStride());
  VERIFY_IS_EQUAL(MatrixXd(view), MatrixXd(Z.imag()));

  // A writable Ref binds to the view and writes through it.
  Ref<MatrixXd, 0, Stride<Dynamic, Dynamic>> ref(view);
  VERIFY_IS_EQUAL(ref.data(), view.data());
  VERIFY_IS_EQUAL(ref.innerStride(), 2);
  VERIFY_IS_EQUAL(ref.outerStride(), 8);
  ref.setConstant(3.);
  VERIFY_IS_EQUAL(Z.imag(), MatrixXd::Constant(4, 3, 3.));
  VERIFY_IS_EQUAL(Z.real(), Z0.real());

  // A Ref to a const view does not copy.
  Ref<const MatrixXd, 0, Stride<Dynamic, Dynamic>> cref(view);
  VERIFY_IS_EQUAL(cref.data(), view.data());

  // Vectors: Ref<Vector4d, 0, InnerStride<>>.
  Matrix<Cd, 4, 1> z = Matrix<Cd, 4, 1>::Random();
  const Matrix<Cd, 4, 1> z0 = z;
  auto zview = z.unaryViewExpr(fixedOffsetView(imag_of));
  VERIFY_IS_EQUAL(zview.innerStride(), 2);
  Ref<Vector4d, 0, InnerStride<>> zref(zview);
  VERIFY_IS_EQUAL(zref.innerStride(), 2);
  VERIFY_IS_EQUAL(zref.data(), reinterpret_cast<double*>(z.data()) + 1);
  zref.setOnes();
  VERIFY_IS_EQUAL(z.imag(), Vector4d::Ones());
  VERIFY_IS_EQUAL(z.real(), z0.real());

  // Products with the view go through direct access and agree with the coefficient path.
  MatrixXd A = MatrixXd::Random(5, 4);
  VectorXd b = VectorXd::Random(3);
  MatrixXd B = MatrixXd::Random(3, 4);
  VERIFY_IS_APPROX(MatrixXd(Z.imag() * B), MatrixXd(view * B));
  VERIFY_IS_APPROX(VectorXd(A * view * b), VectorXd(A * Z.imag() * b));
  const MatrixXd C = MatrixXd::Random(4, 4);
  const MatrixXd D = MatrixXd::Random(4, 3);
  view.noalias() = C * D;
  VERIFY_IS_APPROX(MatrixXd(Z.imag()), MatrixXd(C * D));
  VERIFY_IS_EQUAL(Z.real(), Z0.real());
}

EIGEN_DECLARE_TEST(unaryviewstride) {
  CALL_SUBTEST_1((unaryview_stride<1, 2>(MatrixXf())));
  CALL_SUBTEST_1((unaryview_stride<0, 0>(MatrixXf())));
  CALL_SUBTEST_2((unaryview_stride<1, 2>(VectorXf())));
  CALL_SUBTEST_2((unaryview_stride<0, 0>(VectorXf())));
  CALL_SUBTEST_3((unaryview_stride<1, 2>(RowVectorXf())));
  CALL_SUBTEST_3((unaryview_stride<0, 0>(RowVectorXf())));
  CALL_SUBTEST_4(test_mutable_unaryview());
  CALL_SUBTEST_4(test_unaryview_negative_strides<float>());
  CALL_SUBTEST_4(test_unaryview_negative_strides<double>());
  CALL_SUBTEST_4(test_unaryview_pointer_result());
  CALL_SUBTEST_4(test_unaryview_solve());
  CALL_SUBTEST_4(test_unaryview_direct_access_product());
  CALL_SUBTEST_4(test_unaryview_empty());
  CALL_SUBTEST_4(test_unaryview_gather());
  CALL_SUBTEST_4(test_unaryview_fixed_offset_wrapper());
}
