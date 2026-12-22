// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifdef EIGEN_TEST_PART_1
#define EIGEN_UNALIGNED_VECTORIZE 1
#endif

#ifdef EIGEN_TEST_PART_2
#define EIGEN_UNALIGNED_VECTORIZE 0
#endif

#ifdef EIGEN_DEFAULT_TO_ROW_MAJOR
#undef EIGEN_DEFAULT_TO_ROW_MAJOR
#endif
#define EIGEN_DEBUG_ASSIGN
#include "main.h"
#include <typeinfo>

// Disable "ignoring attributes on template argument"
// for packet_traits<Packet*>
// => The only workaround would be to wrap _m128 and the likes
//    within wrappers.
#if EIGEN_GNUC_STRICT_AT_LEAST(6, 0, 0)
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif

using internal::demangle_flags;
using internal::demangle_traversal;
using internal::demangle_unrolling;

// The traits of the kernel that `Dst = Src` runs, with the source evaluator the assignment uses.
template <typename Dst, typename Src>
using assign_traits = internal::copy_using_evaluator_traits<
    internal::evaluator<Dst>, typename internal::dense_assignment_source_evaluator<internal::evaluator<Dst>, Src>::type,
    internal::assign_op<typename Dst::Scalar, typename Src::Scalar>>;

template <typename Dst, typename Src>
bool test_assign(const Dst&, const Src&, int traversal, int unrolling) {
  EIGEN_STATIC_ASSERT_SAME_MATRIX_SIZE(Dst, Src);
  using traits = assign_traits<Dst, Src>;
  // If traversal or unrolling are negative, ignore.
  bool res = traversal > -1 ? traits::Traversal == traversal : true;
  if (unrolling > -1) {
    if (unrolling == InnerUnrolling + CompleteUnrolling) {
      res = res && (int(traits::Unrolling) == InnerUnrolling || int(traits::Unrolling) == CompleteUnrolling);
    } else {
      res = res && int(traits::Unrolling) == unrolling;
    }
  }
  if (!res) {
    std::cerr << "Src: " << demangle_flags(Src::Flags) << std::endl;
    std::cerr << "     " << demangle_flags(internal::evaluator<Src>::Flags) << std::endl;
    std::cerr << "Dst: " << demangle_flags(Dst::Flags) << std::endl;
    std::cerr << "     " << demangle_flags(internal::evaluator<Dst>::Flags) << std::endl;
    traits::debug();
    std::cerr << " Expected Traversal == " << demangle_traversal(traversal) << " got "
              << demangle_traversal(traits::Traversal) << "\n";
    std::cerr << " Expected Unrolling == " << demangle_unrolling(unrolling) << " got "
              << demangle_unrolling(traits::Unrolling) << "\n";
  }
  return res;
}

template <typename Dst, typename Src>
bool test_assign(int traversal, int unrolling) {
  EIGEN_STATIC_ASSERT_SAME_MATRIX_SIZE(Dst, Src);
  using traits = assign_traits<Dst, Src>;
  bool res = traits::Traversal == traversal && traits::Unrolling == unrolling;
  if (!res) {
    std::cerr << "Src: " << demangle_flags(Src::Flags) << std::endl;
    std::cerr << "     " << demangle_flags(internal::evaluator<Src>::Flags) << std::endl;
    std::cerr << "Dst: " << demangle_flags(Dst::Flags) << std::endl;
    std::cerr << "     " << demangle_flags(internal::evaluator<Dst>::Flags) << std::endl;
    traits::debug();
    std::cerr << " Expected Traversal == " << demangle_traversal(traversal) << " got "
              << demangle_traversal(traits::Traversal) << "\n";
    std::cerr << " Expected Unrolling == " << demangle_unrolling(unrolling) << " got "
              << demangle_unrolling(traits::Unrolling) << "\n";
  }
  return res;
}

template <typename Xpr>
bool test_redux(const Xpr&, int traversal, int unrolling) {
  using Scalar = typename Xpr::Scalar;
  using traits = internal::redux_traits<internal::scalar_sum_op<Scalar, Scalar>, internal::redux_evaluator<Xpr>>;

  bool res = traits::Traversal == traversal && traits::Unrolling == unrolling;
  if (!res) {
    std::cerr << demangle_flags(Xpr::Flags) << std::endl;
    std::cerr << demangle_flags(internal::evaluator<Xpr>::Flags) << std::endl;
    traits::debug();

    std::cerr << " Expected Traversal == " << demangle_traversal(traversal) << " got "
              << demangle_traversal(traits::Traversal) << "\n";
    std::cerr << " Expected Unrolling == " << demangle_unrolling(unrolling) << " got "
              << demangle_unrolling(traits::Unrolling) << "\n";
  }
  return res;
}

template <typename Scalar, bool Enable = internal::packet_traits<Scalar>::Vectorizable>
struct vectorization_logic {
  using PacketTraits = internal::packet_traits<Scalar>;

  using PacketType = typename internal::packet_traits<Scalar>::type;
  using HalfPacketType = typename internal::unpacket_traits<PacketType>::half;
  enum {
    PacketSize = internal::unpacket_traits<PacketType>::size,
    HalfPacketSize = internal::unpacket_traits<HalfPacketType>::size
  };
  static void run() {
    using Vector1 EIGEN_UNUSED = Matrix<Scalar, PacketSize, 1>;
    using VectorX = Matrix<Scalar, Dynamic, 1>;
    using MatrixXX = Matrix<Scalar, Dynamic, Dynamic>;
    using Matrix11 = Matrix<Scalar, PacketSize, PacketSize>;
    using Matrix22 EIGEN_UNUSED = Matrix<Scalar, (Matrix11::Flags & RowMajorBit) ? 8 : 2 * PacketSize,
                                         (Matrix11::Flags & RowMajorBit) ? 2 * PacketSize : 8>;
    using Matrix44 EIGEN_UNUSED = Matrix<Scalar, (Matrix11::Flags & RowMajorBit) ? 16 : 4 * PacketSize,
                                         (Matrix11::Flags & RowMajorBit) ? 4 * PacketSize : 16>;
    using Matrix44u EIGEN_UNUSED = Matrix<Scalar, (Matrix11::Flags & RowMajorBit) ? 16 : 4 * PacketSize,
                                          (Matrix11::Flags & RowMajorBit) ? 4 * PacketSize : 16,
                                          DontAlign | EIGEN_DEFAULT_MATRIX_STORAGE_ORDER_OPTION>;
    using Matrix44c EIGEN_UNUSED = Matrix<Scalar, 4 * PacketSize, 4 * PacketSize, ColMajor>;
    using Matrix44r EIGEN_UNUSED = Matrix<Scalar, 4 * PacketSize, 4 * PacketSize, RowMajor>;

    using Matrix1 = Matrix<Scalar, (PacketSize >= 2 ? PacketSize / 2 : 1), (PacketSize >= 2 ? 2 : 1)>;

    using Matrix1u EIGEN_UNUSED = Matrix<Scalar, (PacketSize >= 2 ? PacketSize / 2 : 1), (PacketSize >= 2 ? 2 : 1),
                                         DontAlign | ((Matrix1::Flags & RowMajorBit) ? RowMajor : ColMajor)>;

    // this type is made such that it can only be vectorized when viewed as a linear 1D vector
    using Matrix3 EIGEN_UNUSED = Matrix<Scalar,
                                        (PacketSize >= 8   ? 4
                                         : PacketSize == 4 ? 6
                                         : PacketSize == 2 ? ((Matrix11::Flags & RowMajorBit) ? 2 : 3)
                                                           : /*PacketSize==1 ?*/ 1),
                                        (PacketSize >= 8   ? 3 * PacketSize / 4
                                         : PacketSize == 4 ? 2
                                         : PacketSize == 2 ? ((Matrix11::Flags & RowMajorBit) ? 3 : 2)
                                                           : /*PacketSize==1 ?*/ 3)>;

#if !EIGEN_GCC_AND_ARCH_DOESNT_WANT_STACK_ALIGNMENT
    VERIFY(test_assign(Vector1(), Vector1(), InnerVectorizedTraversal, CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1() + Vector1(), InnerVectorizedTraversal, CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1().cwiseProduct(Vector1()), InnerVectorizedTraversal, CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1().template cast<Scalar>(), InnerVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_assign(Matrix44(), Matrix44() + Matrix44(), InnerVectorizedTraversal, InnerUnrolling));

    VERIFY(test_assign(Matrix44u(), Matrix44() + Matrix44(),
                       EIGEN_UNALIGNED_VECTORIZE ? InnerVectorizedTraversal : LinearTraversal,
                       EIGEN_UNALIGNED_VECTORIZE ? InnerUnrolling : NoUnrolling));

    VERIFY(test_assign(Matrix1(), Matrix1() + Matrix1(),
                       (int(Matrix1::InnerSizeAtCompileTime) % int(PacketSize)) == 0 ? InnerVectorizedTraversal
                                                                                     : LinearVectorizedTraversal,
                       CompleteUnrolling));

    VERIFY(test_assign(Matrix1u(), Matrix1() + Matrix1(),
                       EIGEN_UNALIGNED_VECTORIZE
                           ? ((int(Matrix1::InnerSizeAtCompileTime) % int(PacketSize)) == 0 ? InnerVectorizedTraversal
                                                                                            : LinearVectorizedTraversal)
                           : LinearTraversal,
                       CompleteUnrolling));

    VERIFY(test_assign(Matrix44c().col(1), Matrix44c().col(2) + Matrix44c().col(3), InnerVectorizedTraversal,
                       CompleteUnrolling));

    VERIFY(test_assign(Matrix44r().row(2), Matrix44r().row(1) + Matrix44r().row(1), InnerVectorizedTraversal,
                       CompleteUnrolling));

    if (PacketSize > 1) {
      using Matrix33c = Matrix<Scalar, 3, 3, ColMajor>;
      using Vector3 = Matrix<Scalar, 3, 1, ColMajor>;
      VERIFY(
          test_assign(Matrix33c().row(2), Matrix33c().row(1) + Matrix33c().row(1), LinearTraversal, CompleteUnrolling));
      // Vectorization depends on too many factors - ignore.
      VERIFY(test_assign(Vector3(), Vector3() + Vector3(), -1, CompleteUnrolling));

      VERIFY(test_assign(Matrix3(), Matrix3().cwiseProduct(Matrix3()), LinearVectorizedTraversal, CompleteUnrolling));

      // Vectorization and unrolling depend on too many factors (packet size, etc.) - ignore both.
      VERIFY(test_assign(Matrix<Scalar, 17, 17>(), Matrix<Scalar, 17, 17>() + Matrix<Scalar, 17, 17>(), -1, -1));

      // Complete unrolling is budgeted at EIGEN_UNROLLING_LIMIT * PacketSize while Matrix11 is
      // PacketSize^2 coefficients, so the object outgrows the budget once the vector is wide and
      // Eigen falls back to InnerUnrolling. Spell the budget out rather than assert a constant.
      using Sum11 = decltype(Matrix11() + Matrix11());
      constexpr int Cost11 =
          int(internal::evaluator<Matrix11>::CoeffReadCost) + int(internal::evaluator<Sum11>::CoeffReadCost);
      constexpr bool Unrolls11 = int(Matrix11::SizeAtCompileTime) * Cost11 <= EIGEN_UNROLLING_LIMIT * int(PacketSize);
      VERIFY(test_assign(Matrix11(), Matrix11() + Matrix11(), InnerVectorizedTraversal,
                         Unrolls11 ? CompleteUnrolling : InnerUnrolling));

      VERIFY(
          test_assign(Matrix11(),
                      Matrix<Scalar, PacketSize + 5, PacketSize + 5>().template block<PacketSize, PacketSize>(2, 3) +
                          Matrix<Scalar, PacketSize + 5, PacketSize + 5>().template block<PacketSize, PacketSize>(3, 2),
                      (EIGEN_UNALIGNED_VECTORIZE) ? InnerVectorizedTraversal : DefaultTraversal,
                      CompleteUnrolling | InnerUnrolling));

      VERIFY(test_assign(Vector1(), Matrix11() * Vector1(), InnerVectorizedTraversal, CompleteUnrolling));

      // Same budget, and a lazyProduct's coefficients are dear enough that a wide vector outgrows
      // the inner allowance too. Assert the exact choice rather than accept any of the three.
      using Prod11 = decltype(Matrix11().lazyProduct(Matrix11()));
      constexpr int CostP11 =
          int(internal::evaluator<Matrix11>::CoeffReadCost) + int(internal::evaluator<Prod11>::CoeffReadCost);
      constexpr int BudgetP11 = EIGEN_UNROLLING_LIMIT * int(PacketSize);
      VERIFY(test_assign(Matrix11(), Matrix11().lazyProduct(Matrix11()), InnerVectorizedTraversal,
                         int(Matrix11::SizeAtCompileTime) * CostP11 <= BudgetP11        ? CompleteUnrolling
                         : int(Matrix11::InnerSizeAtCompileTime) * CostP11 <= BudgetP11 ? InnerUnrolling
                                                                                        : NoUnrolling));

      // An assignment evaluates a lazy product along the destination's storage order, so it vectorizes whenever the
      // operand along that order is contiguous, whatever order the product expression reports.
      using MatrixC = Matrix<Scalar, PacketSize, PacketSize, ColMajor>;
      using MatrixR = Matrix<Scalar, PacketSize, PacketSize, RowMajor>;
      VERIFY(test_assign(MatrixC(), MatrixC().lazyProduct(MatrixC()), InnerVectorizedTraversal, -1));
      VERIFY(test_assign(MatrixC(), MatrixC().lazyProduct(MatrixR()), InnerVectorizedTraversal, -1));
      VERIFY(test_assign(MatrixR(), MatrixC().lazyProduct(MatrixR()), InnerVectorizedTraversal, -1));
      VERIFY(test_assign(MatrixR(), MatrixR().lazyProduct(MatrixR()), InnerVectorizedTraversal, -1));
      // The strided column cannot vectorize the product, the contiguous row can.
      VERIFY(test_assign(MatrixR(), MatrixR().col(0).lazyProduct(MatrixR().row(0)), InnerVectorizedTraversal, -1));
    }

    VERIFY(test_redux(Vector1(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Vector1().array() * Vector1().array(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux((Vector1().array() * Vector1().array()).col(0), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix<Scalar, PacketSize, 3>(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix3(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix44(), LinearVectorizedTraversal, NoUnrolling));

    if (PacketSize > 1) {
      VERIFY(test_redux(Matrix44().template block < (Matrix1::Flags & RowMajorBit) ? 4 : PacketSize,
                        (Matrix1::Flags & RowMajorBit) ? PacketSize : 4 > (1, 2), SliceVectorizedTraversal,
                        CompleteUnrolling));

      VERIFY(test_redux(Matrix44().template block < (Matrix1::Flags & RowMajorBit) ? 2 : PacketSize,
                        (Matrix1::Flags & RowMajorBit) ? PacketSize : 2 > (1, 2), DefaultTraversal, CompleteUnrolling));
    }

    // the actual packet type used by the assignment evaluator is not necessarily PacketType for small fixed-size arrays
    if (internal::unpacket_traits<typename internal::find_best_packet<Scalar, 2>::type>::size > 2) {
      // the expression should not be vectorized if the size is too small
      using Vector2 = Matrix<Scalar, 2, 1, ColMajor>;
      using VectorMax3 = Matrix<Scalar, Dynamic, 1, ColMajor, 3, 1>;
      VERIFY(test_assign(Vector2(), Vector2(), LinearTraversal, InnerUnrolling + CompleteUnrolling));
      VERIFY(test_assign(VectorMax3(), Vector2(), LinearTraversal, InnerUnrolling + CompleteUnrolling));
      VERIFY(test_assign(Vector2(), VectorMax3(), LinearTraversal, InnerUnrolling + CompleteUnrolling));
      VERIFY(test_assign(VectorMax3(), VectorMax3(), LinearTraversal, NoUnrolling));
    }

    if (PacketSize > 1 && PacketSize < 8) {
      // the size of the expression should be deduced at compile time by considering both the lhs and rhs
      using Lhs = Matrix<Scalar, 7, Dynamic, ColMajor>;
      using Rhs = Matrix<Scalar, Dynamic, 7, ColMajor>;
      VERIFY(test_assign(Lhs(), Rhs(), -1, InnerUnrolling + CompleteUnrolling));
    }

    VERIFY(
        test_redux(Matrix44c().template block<2 * PacketSize, 1>(1, 2), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(
        test_redux(Matrix44r().template block<1, 2 * PacketSize>(2, 1), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY((test_assign<Map<Matrix22, AlignedMax, OuterStride<3 * PacketSize>>, Matrix22>(InnerVectorizedTraversal,
                                                                                          CompleteUnrolling)));

    VERIFY((test_assign<
            Map<Matrix<Scalar, internal::plain_enum_max(2, PacketSize), internal::plain_enum_max(2, PacketSize)>,
                AlignedMax, InnerStride<3 * PacketSize>>,
            Matrix<Scalar, internal::plain_enum_max(2, PacketSize), internal::plain_enum_max(2, PacketSize)>>(
        DefaultTraversal, PacketSize >= 8 ? InnerUnrolling : CompleteUnrolling)));

    VERIFY((test_assign(Matrix11(),
                        Matrix<Scalar, PacketSize, internal::plain_enum_min(2, PacketSize)>() *
                            Matrix<Scalar, internal::plain_enum_min(2, PacketSize), PacketSize>(),
                        InnerVectorizedTraversal, CompleteUnrolling)));

    if (PacketSize > 1) {
      // Matrix22 is column-major here, since EIGEN_DEFAULT_TO_ROW_MAJOR is #undef'd above; Matrix22r
      // is its row-major twin, so the pair below isolates the effect of storage order alone.
      using Matrix22r = Matrix<Scalar, 2 * PacketSize, 8, RowMajor>;
      using VectorFlat = Matrix<Scalar, Matrix22::SizeAtCompileTime, 1>;
      using Matrix2x16 = Matrix<Scalar, 2 * PacketSize, 16, ColMajor>;
      VERIFY(test_assign(VectorFlat(), Matrix22().reshaped(), InnerVectorizedTraversal, -1));
      VERIFY(test_assign(VectorFlat(), (Matrix22() + Matrix22()).reshaped(), InnerVectorizedTraversal, -1));
      // A cross-order flat view cannot serve packets, but stays linear...
      VERIFY(test_assign(VectorFlat(), Matrix22r().reshaped(), LinearTraversal, -1));
      // ... and vectorizes again when the requested order follows the storage order.
      VERIFY(test_assign(VectorFlat(), Matrix22r().template reshaped<AutoOrder>(), InnerVectorizedTraversal, -1));
      VERIFY(test_redux(Matrix22().reshaped(), LinearVectorizedTraversal, CompleteUnrolling));
      VERIFY(test_assign(VectorX(160), MatrixXX(10, 16).reshaped(), LinearVectorizedTraversal, NoUnrolling));

      // Replicate serves packets only when the inner (storage-order) direction is not replicated.
      VERIFY(test_assign(Matrix2x16(), Matrix22().template replicate<1, 2>(), InnerVectorizedTraversal, -1));
      VERIFY(test_assign(MatrixXX(10, 8), MatrixXX(10, 4).template replicate<1, 2>(), SliceVectorizedTraversal,
                         NoUnrolling));
      // Replicating the inner direction would need wrap-around loads: scalar fallback.
      VERIFY(test_assign(Matrix44(), Matrix2x16().template replicate<2, 1>(), DefaultTraversal, -1));
      // A replicated vector keeps linear access even when packets are unavailable.
      VERIFY(
          test_assign(Matrix<Scalar, 2 * PacketSize, 1>(), Vector1().template replicate<2, 1>(), LinearTraversal, -1));
      // Runtime factors cannot prove the inner direction intact: no packets, no linear access.
      VERIFY(test_assign(MatrixXX(10, 8), MatrixXX(10, 4).replicate(1, 2), DefaultTraversal, NoUnrolling));
    }
#endif

    VERIFY(test_assign(MatrixXX(10, 10), MatrixXX(20, 20).block(10, 10, 2, 3), SliceVectorizedTraversal, NoUnrolling));

    VERIFY(test_redux(VectorX(10), LinearVectorizedTraversal, NoUnrolling));
  }
};

template <typename Scalar>
struct vectorization_logic<Scalar, false> {
  static void run() {}
};

template <typename Scalar,
          bool Enable =
              !std::is_same<typename internal::unpacket_traits<typename internal::packet_traits<Scalar>::type>::half,
                            typename internal::packet_traits<Scalar>::type>::value>
struct vectorization_logic_half {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using PacketTraits = internal::packet_traits<Scalar>;
  using PacketType = typename internal::unpacket_traits<typename internal::packet_traits<Scalar>::type>::half;
  static constexpr int PacketSize = internal::unpacket_traits<PacketType>::size;

  static void run() {
    // Some half-packets have a byte size < EIGEN_MIN_ALIGN_BYTES (e.g. Packet2f),
    // which causes many of these tests to fail since they don't vectorize if
    // EIGEN_UNALIGNED_VECTORIZE is 0 (the matrix is assumed unaligned).
    // Adjust the matrix sizes to account for these alignment issues.
    constexpr int PacketBytes = sizeof(Scalar) * PacketSize;
    constexpr int MinVSize = int(EIGEN_UNALIGNED_VECTORIZE) ? PacketSize
                             : PacketBytes >= EIGEN_MIN_ALIGN_BYTES
                                 ? PacketSize
                                 : (EIGEN_MIN_ALIGN_BYTES + sizeof(Scalar) - 1) / sizeof(Scalar);

    using Vector1 EIGEN_UNUSED = Matrix<Scalar, MinVSize, 1>;
    using Matrix11 = Matrix<Scalar, MinVSize, MinVSize>;
    using Matrix57 EIGEN_UNUSED = Matrix<Scalar, 5 * MinVSize, 7, ColMajor>;
    using Matrix35 EIGEN_UNUSED = Matrix<Scalar, 3 * MinVSize, 5, ColMajor>;
    using Matrix57u EIGEN_UNUSED = Matrix<Scalar, 5 * MinVSize, 7, DontAlign | ColMajor>;

    using Matrix1 = Matrix<Scalar, (PacketSize >= 2 ? PacketSize / 2 : 1), (PacketSize >= 2 ? 2 : 1)>;

    using Matrix1u EIGEN_UNUSED = Matrix<Scalar, (PacketSize >= 2 ? PacketSize / 2 : 1), (PacketSize >= 2 ? 2 : 1),
                                         DontAlign | ((Matrix1::Flags & RowMajorBit) ? RowMajor : ColMajor)>;

    // this type is made such that it can only be vectorized when viewed as a linear 1D vector
    using Matrix3 EIGEN_UNUSED = Matrix<Scalar,
                                        (MinVSize >= 8   ? 4
                                         : MinVSize == 4 ? 6
                                         : MinVSize == 2 ? ((Matrix11::Flags & RowMajorBit) ? 2 : 3)
                                                         : /*MinVSize==1 ?*/ 1),
                                        (MinVSize >= 8   ? 3 * MinVSize / 4
                                         : MinVSize == 4 ? 2
                                         : MinVSize == 2 ? ((Matrix11::Flags & RowMajorBit) ? 3 : 2)
                                                         : /*MinVSize==1 ?*/ 3)>;

#if !EIGEN_GCC_AND_ARCH_DOESNT_WANT_STACK_ALIGNMENT
    VERIFY(test_assign(Vector1(), Vector1(), InnerVectorizedTraversal, CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1() + Vector1(), InnerVectorizedTraversal, CompleteUnrolling));
    // A full-packet segment retains alignment when inferred as an inner panel.
    VERIFY(test_assign(Vector1(), Vector1().template segment<MinVSize>(0).derived(),
                       EIGEN_UNALIGNED_VECTORIZE || MinVSize == PacketTraits::size ? InnerVectorizedTraversal
                                                                                   : LinearVectorizedTraversal,
                       CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Scalar(RealScalar(2.1)) * Vector1() - Vector1(), InnerVectorizedTraversal,
                       CompleteUnrolling));
    VERIFY(test_assign(
        Vector1(),
        (Scalar(RealScalar(2.1)) * Vector1().template segment<MinVSize>(0) - Vector1().template segment<MinVSize>(0))
            .derived(),
        EIGEN_UNALIGNED_VECTORIZE || MinVSize == PacketTraits::size ? InnerVectorizedTraversal
                                                                    : LinearVectorizedTraversal,
        CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1().cwiseProduct(Vector1()), InnerVectorizedTraversal, CompleteUnrolling));
    VERIFY(test_assign(Vector1(), Vector1().template cast<Scalar>(), InnerVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_assign(Matrix57(), Matrix57() + Matrix57(), InnerVectorizedTraversal, InnerUnrolling));

    VERIFY(test_assign(Matrix57u(), Matrix57() + Matrix57(),
                       EIGEN_UNALIGNED_VECTORIZE ? InnerVectorizedTraversal : LinearTraversal,
                       EIGEN_UNALIGNED_VECTORIZE ? InnerUnrolling : NoUnrolling));

    VERIFY(test_assign(Matrix1u(), Matrix1() + Matrix1(),
                       EIGEN_UNALIGNED_VECTORIZE
                           ? ((int(Matrix1::InnerSizeAtCompileTime) % int(PacketSize)) == 0 ? InnerVectorizedTraversal
                                                                                            : LinearVectorizedTraversal)
                           : LinearTraversal,
                       CompleteUnrolling));

    if (PacketSize > 1) {
      // Unrolling depends on read costs and unroll limits, which vary - ignore.
      VERIFY(test_assign(Matrix3(), Matrix3().cwiseQuotient(Matrix3()),
                         PacketTraits::HasDiv ? LinearVectorizedTraversal : LinearTraversal, -1));

      // Unrolling further depends on the linear packet width: find_assign_linear_packet
      // may pick a full-width packet here (e.g. Packet16i on AVX-512), which scales the
      // unrolling limit - ignore.
      VERIFY(test_assign(Matrix<Scalar, 17, 17>(), Matrix<Scalar, 17, 17>() + Matrix<Scalar, 17, 17>(),
                         sizeof(Scalar) == 16
                             ? InnerVectorizedTraversal
                             : (EIGEN_UNALIGNED_VECTORIZE ? LinearVectorizedTraversal : LinearTraversal),
                         -1));

      VERIFY(test_assign(Matrix11(),
                         Matrix<Scalar, MinVSize + 9, MinVSize + 9>().template block<MinVSize, MinVSize>(2, 3) +
                             Matrix<Scalar, MinVSize + 9, MinVSize + 9>().template block<MinVSize, MinVSize>(8, 4),
                         EIGEN_UNALIGNED_VECTORIZE ? InnerVectorizedTraversal : DefaultTraversal,
                         InnerUnrolling + CompleteUnrolling));

      VERIFY(test_assign(Vector1(), Matrix11() * Vector1(), InnerVectorizedTraversal, CompleteUnrolling));

      VERIFY(test_assign(Matrix11(), Matrix11().lazyProduct(Matrix11()), InnerVectorizedTraversal,
                         InnerUnrolling + CompleteUnrolling));
    }

    VERIFY(test_redux(Vector1(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix<Scalar, MinVSize, 3>(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix3(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix35(), LinearVectorizedTraversal, CompleteUnrolling));

    VERIFY(test_redux(Matrix57().template block < PacketSize == 1 ? 2 : PacketSize, 3 > (1, 0),
                      SliceVectorizedTraversal, CompleteUnrolling));

    if (PacketSize > 1) {
      VERIFY(test_redux(Matrix57().template block<PacketSize, 2>(1, 0), DefaultTraversal, CompleteUnrolling));
    }

    VERIFY((test_assign<
            Map<Matrix<Scalar, internal::plain_enum_max(2, PacketSize), internal::plain_enum_max(2, PacketSize)>,
                AlignedMax, InnerStride<3 * PacketSize>>,
            Matrix<Scalar, internal::plain_enum_max(2, PacketSize), internal::plain_enum_max(2, PacketSize)>>(
        DefaultTraversal, PacketSize > 4 ? InnerUnrolling : CompleteUnrolling)));

    VERIFY((test_assign(Matrix57(), Matrix<Scalar, 5 * MinVSize, 3>() * Matrix<Scalar, 3, 7>(),
                        InnerVectorizedTraversal, InnerUnrolling + CompleteUnrolling)));
#endif
  }
};

template <typename Scalar>
struct vectorization_logic_half<Scalar, false> {
  static void run() {}
};

// The compilers and architectures that kScalarsForPacketAndScalar was measured on.
#if EIGEN_COMP_GNUC_STRICT && EIGEN_ARCH_x86_64
STATIC_CHECK(internal::kScalarsForPacketAndScalar);
STATIC_CHECK(internal::kScalarsForPacketAndScalarProducts);
#elif EIGEN_COMP_GNUC_STRICT && EIGEN_ARCH_ARM_OR_ARM64
STATIC_CHECK(internal::kScalarsForPacketAndScalar);
STATIC_CHECK(!internal::kScalarsForPacketAndScalarProducts);
#elif EIGEN_COMP_CLANG || EIGEN_COMP_MSVC || (EIGEN_COMP_GNUC_STRICT && EIGEN_ARCH_i386)
STATIC_CHECK(!internal::kScalarsForPacketAndScalar);
STATIC_CHECK(!internal::kScalarsForPacketAndScalarProducts);
#endif

// Where kScalarsForPacketAndScalar holds, a small fixed object of three real coefficients is not assigned, reduced or
// read as one 2-lane packet and one scalar. Lazy products follow kScalarsForPacketAndScalarProducts. Complex types,
// bulk data and long reductions keep their packets.
template <typename Scalar>
void three_vector_traversals() {
  using Vector3 = Matrix<Scalar, 3, 1>;
  using RowVector3 = Matrix<Scalar, 1, 3>;
  using Matrix33 = Matrix<Scalar, 3, 3>;
  using Matrix34 = Matrix<Scalar, 3, 4>;
  using Wide = Matrix<Scalar, 3, 4096, ColMajor>;
  using Tall = Matrix<Scalar, 1024, 3, RowMajor>;
  using Matrix3X = Matrix<Scalar, 3, Dynamic>;
  using Matrix4X = Matrix<Scalar, 4, Dynamic>;
  constexpr int kPacketSize = internal::unpacket_traits<typename internal::find_best_packet<Scalar, 3>::type>::size;
  if (kPacketSize != 2) return;
  const bool real = !NumTraits<Scalar>::IsComplex;
  const bool scalars = real && internal::kScalarsForPacketAndScalar;
  const int linear = scalars ? LinearTraversal : LinearVectorizedTraversal;

  // A column of a 3x4 matrix has packet access even without EIGEN_UNALIGNED_VECTORIZE, which a Vector3 lacks.
  using Column = typename Matrix34::ColXpr;
  VERIFY(test_redux(Matrix34().col(1), linear, CompleteUnrolling));
  using Dot =
      internal::inner_product_evaluator<internal::scalar_inner_product_op<Scalar, Scalar, true>, Column, Column>;
  VERIFY(Dot::Vectorize == !scalars);
  using AllFinite = internal::predicate_reduction<Column, internal::isfinite_predicate<Scalar>>;
  if (internal::functor_traits<internal::isfinite_predicate<Scalar>>::PacketAccess)
    VERIFY(AllFinite::Vectorize == !scalars);
  // Visitors use full packets.
  using Count = internal::visit_impl<Column, internal::count_visitor<Scalar>, false>;
  if (internal::functor_traits<internal::count_visitor<Scalar>>::PacketAccess)
    VERIFY(Count::Vectorize == !(scalars && internal::packet_traits<Scalar>::size == 2));

  // Long fixed reductions can cost less than HugeCost and still need a packet pass.
  VERIFY(test_redux(Wide().rowwise().sum(), LinearVectorizedTraversal, NoUnrolling));
  if (!EIGEN_UNALIGNED_VECTORIZE) return;
  VERIFY(test_redux(Vector3(), linear, CompleteUnrolling));
  VERIFY(test_redux(Vector3().cwiseProduct(Vector3()), linear, CompleteUnrolling));
  VERIFY(test_assign(Vector3(), Vector3() + Vector3(), linear, CompleteUnrolling));
  VERIFY(test_assign(RowVector3(), RowVector3() - RowVector3(), linear, CompleteUnrolling));
  VERIFY(test_assign(Matrix33().col(1), Vector3() + Vector3(), linear, CompleteUnrolling));

  // A 3xN block is bulk data, and each coefficient of rowwise().sum() is a long reduction: both keep their packets.
  VERIFY(
      test_assign(Matrix4X(4, 8).template topRows<3>(), Matrix3X(3, 8) + Matrix3X(3, 8), SliceVectorizedTraversal, -1));
  VERIFY(test_assign(Vector3(), Matrix3X(3, 8).rowwise().sum(), LinearVectorizedTraversal, NoUnrolling));
  VERIFY(test_assign(Vector3(), Wide().rowwise().sum(), LinearVectorizedTraversal, NoUnrolling));
  VERIFY(test_assign(RowVector3(), Tall().colwise().sum(), LinearVectorizedTraversal, NoUnrolling));
  VERIFY(test_assign(Vector3(), Matrix34().rowwise().sum(), linear, CompleteUnrolling));

  const bool scalar_products = real && internal::kScalarsForPacketAndScalarProducts;
  VERIFY(test_assign(Vector3(), Matrix33().lazyProduct(Vector3()),
                     scalar_products ? LinearTraversal : LinearVectorizedTraversal, CompleteUnrolling));
  // A product with several columns keeps its packets. A sum that holds one is no lazy product, so its columns follow
  // the rule for assignments. The unrolling of the scalar form depends on the coefficient cost.
  VERIFY(test_assign(Matrix33(), Matrix33().lazyProduct(Matrix33()), SliceVectorizedTraversal, InnerUnrolling));
  VERIFY(test_assign(Matrix33(), Matrix33().lazyProduct(Matrix33()) + Matrix33(),
                     scalars ? DefaultTraversal : SliceVectorizedTraversal, -1));

  // Nine coefficients take several packets, so they stay vectorized.
  VERIFY(test_assign(Matrix33(), Matrix33() + Matrix33(), LinearVectorizedTraversal, CompleteUnrolling));
}

EIGEN_DECLARE_TEST(vectorization_logic) {
#ifdef EIGEN_VECTORIZE

  CALL_SUBTEST(vectorization_logic<int>::run());
  CALL_SUBTEST(vectorization_logic<float>::run());
  CALL_SUBTEST(vectorization_logic<double>::run());
  CALL_SUBTEST(vectorization_logic<std::complex<float>>::run());
  CALL_SUBTEST(vectorization_logic<std::complex<double>>::run());

  CALL_SUBTEST(vectorization_logic_half<int>::run());
  CALL_SUBTEST(vectorization_logic_half<float>::run());
  CALL_SUBTEST(vectorization_logic_half<double>::run());
  CALL_SUBTEST(vectorization_logic_half<std::complex<float>>::run());
  CALL_SUBTEST(vectorization_logic_half<std::complex<double>>::run());

  // For backends without sub-packet types (e.g. the generic clang backend),
  // find_best_packet may return a packet larger than the matrix, making
  // MayLinearVectorize false in the assignment path (which requires
  // SizeAtCompileTime >= PacketSize). The redux path has no such constraint.
  if (internal::packet_traits<float>::Vectorizable) {
    constexpr int kFloatBestPacketSize3x3 =
        internal::unpacket_traits<typename internal::find_best_packet<float, 9>::type>::size;
    VERIFY(test_assign(
        Matrix<float, 3, 3>(), Matrix<float, 3, 3>() + Matrix<float, 3, 3>(),
        EIGEN_UNALIGNED_VECTORIZE && kFloatBestPacketSize3x3 <= 9 ? LinearVectorizedTraversal : LinearTraversal,
        CompleteUnrolling));

    VERIFY(test_redux(Matrix<float, 5, 2>(), EIGEN_UNALIGNED_VECTORIZE ? LinearVectorizedTraversal : LinearTraversal,
                      CompleteUnrolling));
  }

  if (internal::packet_traits<double>::Vectorizable) {
    constexpr int kDoubleBestPacketSize3x3 =
        internal::unpacket_traits<typename internal::find_best_packet<double, 9>::type>::size;
    VERIFY(test_assign(
        Matrix<double, 3, 3>(), Matrix<double, 3, 3>() + Matrix<double, 3, 3>(),
        EIGEN_UNALIGNED_VECTORIZE && kDoubleBestPacketSize3x3 <= 9 ? LinearVectorizedTraversal : LinearTraversal,
        CompleteUnrolling));

    VERIFY(test_redux(Matrix<double, 7, 3>(), EIGEN_UNALIGNED_VECTORIZE ? LinearVectorizedTraversal : LinearTraversal,
                      CompleteUnrolling));
  }

  CALL_SUBTEST(three_vector_traversals<float>());
  CALL_SUBTEST(three_vector_traversals<double>());
  CALL_SUBTEST(three_vector_traversals<std::int64_t>());
  CALL_SUBTEST(three_vector_traversals<std::complex<float>>());
#endif  // EIGEN_VECTORIZE
}
