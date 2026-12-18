// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
// Copyright (C) 2008-2011 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GENERAL_PRODUCT_H
#define EIGEN_GENERAL_PRODUCT_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

enum { Large = 2, Small = 3 };

// Runtime-size threshold for falling back from the generic matrix-matrix product
// implementation (heavy) to the lightweight coeff-based product one. See
// generic_product_impl<Lhs,Rhs,DenseShape,DenseShape,GemmProduct> in
// products/GeneralMatrixMatrix.h for more details.
// The crossover belongs to the kernel the GEMM path would select, not to the
// build: a scalar type that falls back to the generic gebp kernel keeps this
// value even in an SME build. The SME kernels have their own crossovers
// -- sme_gemm_to_coeffbased_threshold and
// EIGEN_SME_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD below.
#ifndef EIGEN_GEMM_TO_COEFFBASED_THRESHOLD
// This default value has been obtained on a Haswell architecture.
#define EIGEN_GEMM_TO_COEFFBASED_THRESHOLD 20
#endif

// Fixed-size products can reach the GEMM product path even when the
// coeff-based evaluator is still faster. Keep this threshold separate so
// runtime-size dispatch preserves the historical heuristic above. This default
// was tuned on the same Haswell system as the runtime threshold. It does not
// follow a user-defined EIGEN_GEMM_TO_COEFFBASED_THRESHOLD, which still applies
// at run time, so a fixed-size product's crossover is the larger of the two.
#ifndef EIGEN_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD
#define EIGEN_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD 40
#endif

#ifdef EIGEN_VECTORIZE_SME
// Read only for SME-kernel scalar pairs; fitted on Apple M4 Pro to today's NEON small-block bounds (re-measure: #3194).
#ifndef EIGEN_SME_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD
#define EIGEN_SME_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD 61
#endif
#endif

// The dimension-sum bound in sme_gemm_to_coeffbased_threshold below grows with
// the depth, so it cannot reach a small output over a long depth: a 2x2 result
// at k=1024 sums to 1028 and takes the SME path with nearly the whole ZA grid
// predicated off. The crossover for that shape family is an output *area* rather
// than a dimension sum, and it tracks the scalar width.
//
// Measured on Apple M4 at SVL=512, every m x n with m,n in [2,12] against the
// coeff-based path: the largest area at which *no* shape loses is 27, 14, 15 and
// 6 for float, complex<float>, double and complex<double>. 96/sizeof (24, 12,
// 12, 6) sits just inside all four, and holds out to k=32768 -- the worst cell
// there is float 4x6 at 1.03x, i.e. neutral, while 2x2 is 13x and 3x3 2.0x.
// A flat constant does not work: the value that is safe for complex<double>
// admits only 2x2 for float, and float's would cost complex<double> up to 2x.
#ifndef EIGEN_SME_GEMM_TO_COEFFBASED_OUTPUT_AREA_THRESHOLD
#define EIGEN_SME_GEMM_TO_COEFFBASED_OUTPUT_AREA_THRESHOLD(Scalar) (96 / int(sizeof(Scalar)))
#endif

namespace internal {

#ifdef EIGEN_VECTORIZE_SME
// Defined in products/GeneralBlockPanelKernel.h, which Core includes after this
// header; only the declaration is needed to form the dependent type below.
template <typename LhsScalar, typename RhsScalar>
struct sme_has_gebp_kernel;
// Dimension sum below which the coeff-based product beats the SME GEMM kernel.
// mr x nr is sized in ZA tiles, so a product too small to fill the grid wastes
// most of the outer products the kernel issues, and the block holds fewer
// scalars as the scalar widens: the crossover sits well above the Haswell-tuned
// EIGEN_GEMM_TO_COEFFBASED_THRESHOLD, and it moves with the scalar type.
//
// First cube (m=n=k) at which the SME kernel wins, from two sweeps that each
// built the same source twice with only this threshold changed, so that the real
// dispatch selected the path in both:
//
//   scalar            M4   M4 Pro   M4 Pro, result 64-byte aligned
//   complex<double>   14   14       15
//   double            16   18       16
//   complex<float>    20   19       19
//   float             26   22       23
//
// The entries below are 3n for the largest of each row, so neither host loses at
// the crossover it gets. Over the sizes where the two disagree the paths are
// within 1.2x on both, while at n=14 a too-low bound costs 1.7x to 2.9x.
//
// Defining EIGEN_SME_GEMM_TO_COEFFBASED_THRESHOLD replaces every entry with one
// value, which is what such a sweep wants. The primary template answers with the
// generic threshold: sme_has_gebp_kernel gates the dispatch, so a scalar pair
// without an SME kernel never reads the table.
// With the NEON small-block path (arch/SME/GeneralBlockPanelKernel.h) the SME
// kernels take the generic crossover: below it the small products run the NEON
// packers and kernel, so the SME build matches a NEON build there.
#ifdef EIGEN_SME_GEMM_TO_COEFFBASED_THRESHOLD
template <typename Scalar>
struct sme_gemm_to_coeffbased_threshold : std::integral_constant<int, EIGEN_SME_GEMM_TO_COEFFBASED_THRESHOLD> {};
#else
template <typename Scalar>
struct sme_gemm_to_coeffbased_threshold : std::integral_constant<int, EIGEN_GEMM_TO_COEFFBASED_THRESHOLD> {};
#endif
#endif

template <int Rows, int Cols, int Depth>
struct product_type_selector;

template <int Size, int MaxSize>
struct product_size_category {
  enum {
#ifndef EIGEN_GPU_COMPILE_PHASE
    is_large = MaxSize == Dynamic || Size >= EIGEN_CACHEFRIENDLY_PRODUCT_THRESHOLD ||
               (Size == Dynamic && MaxSize >= EIGEN_CACHEFRIENDLY_PRODUCT_THRESHOLD),
#else
    is_large = 0,
#endif
    value = is_large    ? Large
            : Size == 1 ? 1
                        : Small
  };
};

template <typename Lhs, typename Rhs>
struct product_type {
  using Lhs_ = remove_all_t<Lhs>;
  using Rhs_ = remove_all_t<Rhs>;
  enum {
    MaxRows = traits<Lhs_>::MaxRowsAtCompileTime,
    Rows = traits<Lhs_>::RowsAtCompileTime,
    MaxCols = traits<Rhs_>::MaxColsAtCompileTime,
    Cols = traits<Rhs_>::ColsAtCompileTime,
    MaxDepth = min_size_prefer_fixed(traits<Lhs_>::MaxColsAtCompileTime, traits<Rhs_>::MaxRowsAtCompileTime),
    Depth = min_size_prefer_fixed(traits<Lhs_>::ColsAtCompileTime, traits<Rhs_>::RowsAtCompileTime)
  };

  static constexpr int ProductType =
      product_type_selector<product_size_category<Rows, MaxRows>::value, product_size_category<Cols, MaxCols>::value,
                            product_size_category<Depth, MaxDepth>::value>::value;

  // Same rule as the runtime dispatch in products/GeneralMatrixMatrix.h: the
  // threshold follows the kernel the GEMM path would select, so a scalar pair
  // without an SME kernel keeps the generic crossover in an SME build.
  static constexpr int FixedSizeThreshold =
#ifdef EIGEN_VECTORIZE_SME
      sme_has_gebp_kernel<typename traits<Lhs_>::Scalar, typename traits<Rhs_>::Scalar>::value
          ? EIGEN_SME_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD
          :
#endif
          EIGEN_FIXED_SIZE_GEMM_TO_COEFFBASED_THRESHOLD;

  static constexpr bool FixedSizeCoeffBasedProduct = ProductType == GemmProduct && Rows != Dynamic && Cols != Dynamic &&
                                                     Depth != Dynamic &&
                                                     (int(Rows) + int(Cols) + int(Depth) < FixedSizeThreshold);

  static constexpr int value = FixedSizeCoeffBasedProduct ? CoeffBasedProductMode : ProductType;
#ifdef EIGEN_DEBUG_PRODUCT
  static void debug() {
    const int rows_select = product_size_category<Rows, MaxRows>::value;
    const int cols_select = product_size_category<Cols, MaxCols>::value;
    const int depth_select = product_size_category<Depth, MaxDepth>::value;
    EIGEN_DEBUG_VAR(Rows);
    EIGEN_DEBUG_VAR(Cols);
    EIGEN_DEBUG_VAR(Depth);
    EIGEN_DEBUG_VAR(rows_select);
    EIGEN_DEBUG_VAR(cols_select);
    EIGEN_DEBUG_VAR(depth_select);
    EIGEN_DEBUG_VAR(ProductType);
    EIGEN_DEBUG_VAR(FixedSizeCoeffBasedProduct);
    EIGEN_DEBUG_VAR(value);
  }
#endif
};

/* The following allows to select the kind of product at compile time
 * based on the three dimensions of the product.
 * This is a compile time mapping from {1,Small,Large}^3 -> {product types} */
// FIXME: the current compile-time product-type mapping may not be optimal.
template <int M, int N>
struct product_type_selector<M, N, 1> : std::integral_constant<int, OuterProduct> {};
template <int M>
struct product_type_selector<M, 1, 1> : std::integral_constant<int, LazyCoeffBasedProductMode> {};
template <int N>
struct product_type_selector<1, N, 1> : std::integral_constant<int, LazyCoeffBasedProductMode> {};
template <int Depth>
struct product_type_selector<1, 1, Depth> : std::integral_constant<int, InnerProduct> {};
template <>
struct product_type_selector<1, 1, 1> : std::integral_constant<int, InnerProduct> {};
template <>
struct product_type_selector<Small, 1, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<1, Small, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Small, Small, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Small, Small, 1> : std::integral_constant<int, LazyCoeffBasedProductMode> {};
template <>
struct product_type_selector<Small, Large, 1> : std::integral_constant<int, LazyCoeffBasedProductMode> {};
template <>
struct product_type_selector<Large, Small, 1> : std::integral_constant<int, LazyCoeffBasedProductMode> {};
template <>
struct product_type_selector<1, Large, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<1, Large, Large> : std::integral_constant<int, GemvProduct> {};
template <>
struct product_type_selector<1, Small, Large> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Large, 1, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Large, 1, Large> : std::integral_constant<int, GemvProduct> {};
template <>
struct product_type_selector<Small, 1, Large> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Small, Small, Large> : std::integral_constant<int, GemmProduct> {};
template <>
struct product_type_selector<Large, Small, Large> : std::integral_constant<int, GemmProduct> {};
template <>
struct product_type_selector<Small, Large, Large> : std::integral_constant<int, GemmProduct> {};
template <>
struct product_type_selector<Large, Large, Large> : std::integral_constant<int, GemmProduct> {};
template <>
struct product_type_selector<Large, Small, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Small, Large, Small> : std::integral_constant<int, CoeffBasedProductMode> {};
template <>
struct product_type_selector<Large, Large, Small> : std::integral_constant<int, GemmProduct> {};

}  // end namespace internal

/***********************************************************************
 *  Implementation of Inner Vector Vector Product
 ***********************************************************************/

// FIXME: consider returning a Scalar instead of a 1x1 matrix for inner products.
// Pro: more natural for the user.
// Con: in a meta-unrolled algorithm a matrix-matrix product may reduce to a
// row-vector times column-vector product. To handle this, we could specialize
// Block<MatrixType,1,1> with operator=(Scalar x).

/***********************************************************************
 *  Implementation of Outer Vector Vector Product
 ***********************************************************************/

/***********************************************************************
 *  Implementation of General Matrix Vector Product
 ***********************************************************************/

/*  According to the shape/flags of the matrix we have to distinguish 3 different cases:
 *   1 - the matrix is col-major, BLAS compatible and M is large => call fast BLAS-like colmajor routine
 *   2 - the matrix is row-major, BLAS compatible and N is large => call fast BLAS-like rowmajor routine
 *   3 - all other cases are handled using a simple loop along the outer-storage direction.
 *  Therefore we need a lower level meta selector.
 *  Furthermore, if the matrix is the rhs, then the product has to be transposed.
 */
namespace internal {

template <int Side, int StorageOrder, bool BlasCompatible>
struct gemv_dense_selector;

}  // end namespace internal

namespace internal {

template <typename Scalar, int Size, int MaxSize, bool Cond>
struct gemv_static_vector_if;

template <typename Scalar, int Size, int MaxSize>
struct gemv_static_vector_if<Scalar, Size, MaxSize, false> {
  EIGEN_DEVICE_FUNC constexpr Scalar* data() {
    eigen_internal_assert(false && "should never be called");
    return 0;
  }
};

template <typename Scalar, int Size>
struct gemv_static_vector_if<Scalar, Size, Dynamic, true> {
  EIGEN_DEVICE_FUNC constexpr Scalar* data() { return 0; }
};

template <typename Scalar, int Size>
struct gemv_static_vector_if<Scalar, Size, 0, true> {
  EIGEN_DEVICE_FUNC constexpr Scalar* data() { return nullptr; }
};

template <typename Scalar, int Size, int MaxSize>
struct gemv_static_vector_if<Scalar, Size, MaxSize, true> {
#if EIGEN_MAX_STATIC_ALIGN_BYTES != 0
  internal::plain_array<Scalar, internal::min_size_prefer_fixed(Size, MaxSize), 0, AlignedMax> m_data;
  EIGEN_DEVICE_FUNC constexpr Scalar* data() { return m_data.array; }
#elif EIGEN_MAX_ALIGN_BYTES == 0
  // No alignment is required: ~(0 - 1) below would clear every bit and return a null pointer.
  internal::plain_array<Scalar, internal::min_size_prefer_fixed(Size, MaxSize), 0> m_data;
  EIGEN_DEVICE_FUNC constexpr Scalar* data() { return m_data.array; }
#else
  // Some architectures cannot align on the stack,
  // => let's manually enforce alignment by allocating more data and return the address of the first aligned element.
  internal::plain_array<Scalar, internal::min_size_prefer_fixed(Size, MaxSize) + EIGEN_MAX_ALIGN_BYTES, 0> m_data;
  EIGEN_DEVICE_FUNC constexpr Scalar* data() {
    return reinterpret_cast<Scalar*>((std::uintptr_t(m_data.array) & ~(std::size_t(EIGEN_MAX_ALIGN_BYTES - 1))) +
                                     EIGEN_MAX_ALIGN_BYTES);
  }
#endif
};

template <typename ResScalar>
using gemv_mapped_destination =
    Map<Matrix<ResScalar, Dynamic, 1>, plain_enum_min(AlignedMax, internal::packet_traits<ResScalar>::size)>;

template <typename Dest>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE gemv_mapped_destination<typename Dest::Scalar> gemv_construct_mapped_destination(
    Dest& dest, typename Dest::Scalar* actual_dest_ptr) {
#ifdef EIGEN_DENSE_STORAGE_CTOR_PLUGIN
  constexpr int Size = Dest::SizeAtCompileTime;
  Index size = dest.size();
  EIGEN_DENSE_STORAGE_CTOR_PLUGIN
#endif
  return gemv_mapped_destination<typename Dest::Scalar>(actual_dest_ptr, dest.size());
}

// Prepares the temporary destination shared by general, triangular, and selfadjoint GEMV kernels.
template <bool EvalToDest, typename Dest>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_prepare_destination(Dest& dest,
                                                                    typename Dest::Scalar* actual_dest_ptr) {
  EIGEN_IF_CONSTEXPR (!EvalToDest) {
    auto mapped = gemv_construct_mapped_destination(dest, actual_dest_ptr);
    call_assignment_no_alias(mapped, dest);
  }
}

template <bool EvalToDest, typename Dest>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_copy_destination(Dest& dest, typename Dest::Scalar* actual_dest_ptr) {
  EIGEN_IF_CONSTEXPR (!EvalToDest) {
    dest = gemv_mapped_destination<typename Dest::Scalar>(actual_dest_ptr, dest.size());
  }
}

template <typename Scalar>
struct gebp_overwritable_scalar;

// Assigning x is known to equal 0 + x only for integers; non-integer scalars (including half/bfloat16) may carry -0.
template <typename Scalar>
struct gemv_needs_signed_zero_fix
    : bool_constant<(gebp_overwritable_scalar<Scalar>::value &&
                     !NumTraits<typename NumTraits<Scalar>::Real>::IsInteger) ||
                    std::is_same<Scalar, half>::value || std::is_same<Scalar, bfloat16>::value> {};

template <typename Dst, typename Expr>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_assign_vector_overwrite_impl(std::true_type, Dst&& dst,
                                                                           const Expr& expr) {
  using Scalar = typename std::decay_t<Dst>::Scalar;
  dst = (expr.array() + Scalar(0)).matrix();
}
template <typename Dst, typename Expr>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_assign_vector_overwrite_impl(std::false_type, Dst&& dst,
                                                                           const Expr& expr) {
  dst = expr;
}
template <typename Dst, typename Expr>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_assign_vector_overwrite(Dst&& dst, const Expr& expr) {
  using Scalar = typename std::decay_t<Dst>::Scalar;
  gemv_assign_vector_overwrite_impl(gemv_needs_signed_zero_fix<Scalar>(), std::forward<Dst>(dst), expr);
}

// Adds complex-by-real scalar adaptation to the shared destination handling when necessary.
template <typename RhsScalar, typename ResScalar, bool EvalToDestAtCompileTime, bool ComplexByReal>
class gemv_destination_policy {
 public:
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit gemv_destination_policy(const ResScalar& alpha) : alpha_(alpha) {}

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool alpha_is_compatible() const {
    return !ComplexByReal || numext::is_exactly_zero(numext::imag(alpha_));
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool eval_to_dest() const {
    return EvalToDestAtCompileTime && alpha_is_compatible();
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RhsScalar compatible_alpha() const {
    return alpha_is_compatible() ? get_factor<ResScalar, RhsScalar>::run(alpha_) : RhsScalar(1);
  }

  template <typename Dest>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void prepare(Dest& dest, ResScalar* actual_dest_ptr,
                                                     bool overwrite = false) const {
    if (!alpha_is_compatible()) {
      gemv_mapped_destination<ResScalar> mapped = gemv_construct_mapped_destination(dest, actual_dest_ptr);
      if (!overwrite) mapped.setZero();
    } else {
      EIGEN_IF_CONSTEXPR (!EvalToDestAtCompileTime) {
        gemv_mapped_destination<ResScalar> mapped = gemv_construct_mapped_destination(dest, actual_dest_ptr);
        if (!overwrite) call_assignment_no_alias(mapped, dest);
      }
    }
  }

  template <typename Dest>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void copy_back(Dest& dest, ResScalar* actual_dest_ptr,
                                                       bool overwrite = false) const {
    if (!alpha_is_compatible()) {
      if (overwrite) {
        gemv_assign_vector_overwrite(dest.matrix(),
                                     alpha_ * gemv_mapped_destination<ResScalar>(actual_dest_ptr, dest.size()));
      } else {
        dest.matrix() += alpha_ * gemv_mapped_destination<ResScalar>(actual_dest_ptr, dest.size());
      }
    } else {
      gemv_copy_destination<EvalToDestAtCompileTime>(dest, actual_dest_ptr);
    }
  }

 private:
  ResScalar alpha_;
};

// Copies a non-contiguous GEMV right-hand side into the aligned buffer allocated by the caller.
template <bool DirectlyUseRhs, typename ActualRhsType>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_prepare_rhs(
    const ActualRhsType& rhs, typename remove_all_t<ActualRhsType>::Scalar* actual_rhs_ptr) {
  using ActualRhsTypeCleaned = remove_all_t<ActualRhsType>;
  EIGEN_IF_CONSTEXPR (!DirectlyUseRhs) {
#ifdef EIGEN_DENSE_STORAGE_CTOR_PLUGIN
    constexpr int Size = ActualRhsTypeCleaned::SizeAtCompileTime;
    Index size = rhs.size();
    EIGEN_DENSE_STORAGE_CTOR_PLUGIN
#endif
    // The caller obtains this temporary from ei_declare_aligned_stack_constructed_variable.
    Map<typename ActualRhsTypeCleaned::PlainObject, AlignedMax>(actual_rhs_ptr, rhs.size()) = rhs;
  }
}

template <typename Scalar, typename IndexType, typename ResIncrType>
EIGEN_DEVICE_FUNC inline void gemv_zero_result(Scalar* res, IndexType rows, ResIncrType resIncr) {
  if (rows <= 0) return;
  const IndexType stride = static_cast<IndexType>(resIncr);
  if (stride == 1) {
    Map<Matrix<Scalar, Dynamic, 1>>(res, rows).setZero();
  } else {
    for (IndexType i = 0; i < rows; ++i) res[i * stride] = Scalar(0);
  }
}

template <typename Gemv, typename = void>
struct gemv_can_overwrite : std::false_type {};
template <typename Gemv>
struct gemv_can_overwrite<Gemv, std::enable_if_t<Gemv::CanOverwrite>> : std::true_type {};

template <typename Gemv, typename = void>
struct gemv_has_run_overwrite : std::false_type {};
template <typename Gemv>
struct gemv_has_run_overwrite<Gemv, void_t<decltype(&Gemv::run_overwrite)>> : std::true_type {};

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename ResScalar, typename Alpha>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_run_overwrite_impl(std::true_type, Index rows, Index cols,
                                                                   const LhsMapper& lhs, const RhsMapper& rhs,
                                                                   ResScalar* res, Index resIncr, Alpha alpha) {
  Gemv::run_overwrite(rows, cols, lhs, rhs, res, resIncr, alpha);
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename ResScalar, typename Alpha>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_run_overwrite_impl(std::false_type, Index rows, Index cols,
                                                                   const LhsMapper& lhs, const RhsMapper& rhs,
                                                                   ResScalar* res, Index resIncr, Alpha alpha) {
  if (rows <= 0) return;
  gemv_zero_result(res, rows, resIncr);
  if (cols <= 0) return;
  Gemv::run(rows, cols, lhs, rhs, res, resIncr, alpha);
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename ResScalar, typename Alpha>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_run_overwrite(Index rows, Index cols, const LhsMapper& lhs,
                                                              const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                              Alpha alpha) {
  constexpr bool UseOverwrite = gemv_can_overwrite<Gemv>::value && gemv_has_run_overwrite<Gemv>::value;
  gemv_run_overwrite_impl<Gemv>(bool_constant<UseOverwrite>(), rows, cols, lhs, rhs, res, resIncr, alpha);
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename ResScalar, typename Alpha>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_run(Index rows, Index cols, const LhsMapper& lhs,
                                                    const RhsMapper& rhs, ResScalar* res, Index resIncr,
                                                    Alpha alpha, bool overwrite) {
  if (overwrite) {
    gemv_run_overwrite<Gemv>(rows, cols, lhs, rhs, res, resIncr, alpha);
  } else {
    Gemv::run(rows, cols, lhs, rhs, res, resIncr, alpha);
  }
}

// The caller has already established commutative coefficient multiplication.
template <int StorageOrder, bool BlasCompatible>
struct gemv_dense_selector<OnTheLeft, StorageOrder, BlasCompatible> {
  template <typename Lhs, typename Rhs, typename Dest>
  static void run(const Lhs& lhs, const Rhs& rhs, Dest& dest, const typename Dest::Scalar& alpha,
                  bool overwrite = false) {
    Transpose<Dest> destT(dest);
    enum { OtherStorageOrder = StorageOrder == RowMajor ? ColMajor : RowMajor };
    gemv_dense_selector<OnTheRight, OtherStorageOrder, BlasCompatible>::run(rhs.transpose(), lhs.transpose(), destT,
                                                                            alpha, overwrite);
  }

};

template <bool ConjugateLhs, typename Column, typename RhsScalar, typename Dest>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void gemv_single_column_apply(const Column& column, RhsScalar rhsValue,
                                                                    typename Dest::Scalar alpha, Dest& dest,
                                                                    bool overwrite) {
  if (overwrite) {
    gemv_assign_vector_overwrite(dest.col(0).matrix(),
                                 alpha * (column.template conjugateIf<ConjugateLhs>() * rhsValue));
  } else {
    dest.col(0).matrix() += alpha * (column.template conjugateIf<ConjugateLhs>() * rhsValue);
  }
}

// Keep the shortcut's expression out of the general GEMV caller's inlining budget.
template <bool ConjugateLhs, typename LhsScalar, typename RhsScalar, typename Dest>
EIGEN_DONT_INLINE void gemv_single_column_update(const LhsScalar* data, Index rows, Index stride, RhsScalar rhsValue,
                                                 typename Dest::Scalar alpha, Dest& dest, bool overwrite = false) {
  using Column = Matrix<LhsScalar, Dynamic, 1>;
  // A runtime stride of one must be visible to the assignment evaluator to enable packets.
  // Preserve alpha * (lhs * rhs): folding alpha into rhs can overflow before the product.
  if (stride == 1) {
    gemv_single_column_apply<ConjugateLhs>(Map<const Column>(data, rows), rhsValue, alpha, dest, overwrite);
  } else {
    gemv_single_column_apply<ConjugateLhs>(
        Map<const Column, Unaligned, InnerStride<>>(data, rows, InnerStride<>(stride)), rhsValue, alpha, dest,
        overwrite);
  }
}

template <bool Enable, bool ConjugateLhs, bool ConjugateRhs>
struct gemv_single_column {
  template <typename Lhs, typename Rhs, typename Scalar, typename Dest>
  static EIGEN_STRONG_INLINE bool run(const Lhs&, const Rhs&, const Scalar&, Dest&, bool, bool = false) {
    return false;
  }
};

template <bool ConjugateLhs, bool ConjugateRhs>
struct gemv_single_column<true, ConjugateLhs, ConjugateRhs> {
  template <typename Lhs, typename Rhs, typename Scalar, typename Dest>
  static EIGEN_STRONG_INLINE bool run(const Lhs& lhs, const Rhs& rhs, const Scalar& alpha, Dest& dest, bool eligible,
                                      bool overwrite = false) {
    if (!eligible || lhs.cols() != 1) return false;
    if (is_identically_zero(alpha)) {
      if (overwrite) dest.col(0).setZero();
    } else {
      gemv_single_column_update<ConjugateLhs>(lhs.data(), lhs.rows(), lhs.col(0).innerStride(),
                                              conj_if<ConjugateRhs>()(rhs.coeff(0, 0)), alpha, dest, overwrite);
    }
    return true;
  }
};

// Guards direct destination pointer/stride queries; rowStride() matches col(0).innerStride() (bug 1166).
template <typename Dest, bool Direct = has_direct_access<Dest>::value>
struct gemv_direct_dest {
  static EIGEN_STRONG_INLINE bool has_unit_stride(const Dest&) { return false; }
  static EIGEN_STRONG_INLINE typename Dest::Scalar* data(Dest&) { return nullptr; }
};

template <typename Dest>
struct gemv_direct_dest<Dest, true> {
  static EIGEN_STRONG_INLINE bool has_unit_stride(const Dest& dest) { return dest.rowStride() == 1; }
  static EIGEN_STRONG_INLINE typename Dest::Scalar* data(Dest& dest) { return dest.data(); }
};

// Tag-dispatched for C++14 instantiation safety; outlined to keep cold scratch buffers off the fast-path frame.
template <typename Gemv, typename LhsMapper, typename RhsMapper, typename Dest, typename DestPolicy>
EIGEN_STRONG_INLINE void gemv_run_buffered_dest(std::false_type, Index, Index, const LhsMapper&, const RhsMapper&,
                                                Dest&, const DestPolicy&, bool) {
  eigen_internal_assert(false && "should never be called");
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename Dest, typename DestPolicy>
EIGEN_DONT_INLINE void gemv_run_buffered_dest(std::true_type, Index rows, Index cols, const LhsMapper& lhs_mapper,
                                              const RhsMapper& rhs_mapper, Dest& dest, const DestPolicy& destPolicy,
                                              bool overwrite) {
  using ResScalar = typename Dest::Scalar;
  using ActualDest = std::conditional_t<Dest::IsVectorAtCompileTime, Dest, typename Dest::ColXpr>;
  gemv_static_vector_if<ResScalar, ActualDest::SizeAtCompileTime, ActualDest::MaxSizeAtCompileTime, true> static_dest;
  ei_declare_aligned_stack_constructed_variable(ResScalar, tempDestPtr, dest.size(), static_dest.data());
  const bool kernel_overwrite = overwrite || !destPolicy.alpha_is_compatible();
  destPolicy.prepare(dest, tempDestPtr, kernel_overwrite);
  gemv_run<Gemv>(rows, cols, lhs_mapper, rhs_mapper, tempDestPtr, Index(1), destPolicy.compatible_alpha(),
                 kernel_overwrite);
  destPolicy.copy_back(dest, tempDestPtr, overwrite);
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename Dest>
EIGEN_STRONG_INLINE void gemv_run_rowmajor_dest(std::true_type, Index rows, Index cols, const LhsMapper& lhs_mapper,
                                                const RhsMapper& rhs_mapper, Dest& dest,
                                                const typename Dest::Scalar& alpha, bool overwrite = false) {
  gemv_run<Gemv>(rows, cols, lhs_mapper, rhs_mapper, dest.data(), dest.rowStride(), alpha, overwrite);
}

template <typename Gemv, typename LhsMapper, typename RhsMapper, typename Dest>
EIGEN_STRONG_INLINE void gemv_run_rowmajor_dest(std::false_type, Index rows, Index cols, const LhsMapper& lhs_mapper,
                                                const RhsMapper& rhs_mapper, Dest& dest,
                                                const typename Dest::Scalar& alpha, bool overwrite = false) {
  using ResScalar = typename Dest::Scalar;
  gemv_run_buffered_dest<Gemv>(std::true_type(), rows, cols, lhs_mapper, rhs_mapper, dest,
                               gemv_destination_policy<ResScalar, ResScalar, false, false>(alpha), overwrite);
}

// Tag-dispatched for C++14 instantiation safety; outlined to keep cold RHS scratch buffers off the fast-path frame.
template <typename Gemv, typename LhsMapper, typename ActualRhsType, typename Dest>
EIGEN_STRONG_INLINE void gemv_run_buffered_rhs(std::true_type, Index, Index, const LhsMapper&, const ActualRhsType&,
                                               Dest&, const typename Dest::Scalar&, bool = false) {
  eigen_internal_assert(false && "should never be called");
}

template <typename Gemv, typename LhsMapper, typename ActualRhsType, typename Dest>
EIGEN_DONT_INLINE void gemv_run_buffered_rhs(std::false_type, Index rows, Index cols, const LhsMapper& lhs_mapper,
                                             const ActualRhsType& actualRhs, Dest& dest,
                                             const typename Dest::Scalar& alpha, bool overwrite = false) {
  using ActualRhsTypeCleaned = remove_all_t<ActualRhsType>;
  using RhsScalar = typename ActualRhsTypeCleaned::Scalar;
  using RhsMapper = const_blas_data_mapper<RhsScalar, Index, ColMajor>;
  gemv_static_vector_if<RhsScalar, ActualRhsTypeCleaned::SizeAtCompileTime,
                        ActualRhsTypeCleaned::MaxSizeAtCompileTime, true>
      static_rhs;
  ei_declare_aligned_stack_constructed_variable(RhsScalar, tempRhsPtr, actualRhs.size(), static_rhs.data());
  gemv_prepare_rhs<false>(actualRhs, tempRhsPtr);
  gemv_run_rowmajor_dest<Gemv>(bool_constant<has_direct_access<Dest>::value>(), rows, cols, lhs_mapper,
                               RhsMapper(tempRhsPtr, 1), dest, alpha, overwrite);
}
template <>
struct gemv_dense_selector<OnTheRight, ColMajor, true> {
  template <typename Lhs, typename Rhs, typename Dest>
  static inline void run(const Lhs& lhs, const Rhs& rhs, Dest& dest, const typename Dest::Scalar& alpha,
                         bool overwrite = false) {
    using LhsScalar = typename Lhs::Scalar;
    using RhsScalar = typename Rhs::Scalar;
    using ResScalar = typename Dest::Scalar;

    using LhsBlasTraits = internal::blas_traits<Lhs>;
    using ActualLhsType = typename LhsBlasTraits::DirectLinearAccessType;
    using RhsBlasTraits = internal::blas_traits<Rhs>;
    using ActualRhsType = typename RhsBlasTraits::DirectLinearAccessType;

    ActualLhsType actualLhs = LhsBlasTraits::extract(lhs);
    ActualRhsType actualRhs = RhsBlasTraits::extract(rhs);

    ResScalar actualAlpha = combine_scalar_factors(alpha, lhs, rhs);

    constexpr bool DoubleScalars = std::is_same<LhsScalar, RhsScalar>::value &&
                                   std::is_same<LhsScalar, ResScalar>::value && std::is_same<ResScalar, double>::value;
    // Float updates can be slower than the buffered packet kernel; bypass it only for matching double scalars.
    constexpr bool EnableSingleColumn =
        Lhs::ColsAtCompileTime == Dynamic && DoubleScalars && Dest::InnerStrideAtCompileTime != 1;
    if (gemv_single_column<EnableSingleColumn, LhsBlasTraits::NeedToConjugate, RhsBlasTraits::NeedToConjugate>::run(
            actualLhs, actualRhs, actualAlpha, dest,
            Dest::InnerStrideAtCompileTime != Dynamic || !gemv_direct_dest<Dest>::has_unit_stride(dest), overwrite))
      return;

    // make sure Dest is a compile-time vector type (bug 1166)
    using ActualDest = std::conditional_t<Dest::IsVectorAtCompileTime, Dest, typename Dest::ColXpr>;

    enum {
      // FIXME: find a way to allow an inner stride on the result if packet_traits<Scalar>::size==1
      // on the other hand it is good for the cache to pack the vector anyways...
      EvalToDestAtCompileTime = has_direct_access<Dest>::value && (ActualDest::InnerStrideAtCompileTime == 1),
      ComplexByReal = (NumTraits<LhsScalar>::IsComplex) && (!NumTraits<RhsScalar>::IsComplex),
      MightCannotUseDest = ((!EvalToDestAtCompileTime) || ComplexByReal) && (ActualDest::MaxSizeAtCompileTime != 0)
    };

    using LhsMapper = const_blas_data_mapper<LhsScalar, Index, ColMajor>;
    using RhsMapper = const_blas_data_mapper<RhsScalar, Index, RowMajor>;
    using Gemv = general_matrix_vector_product<Index, LhsScalar, LhsMapper, ColMajor, LhsBlasTraits::NeedToConjugate,
                                               RhsScalar, RhsMapper, RhsBlasTraits::NeedToConjugate>;
    const LhsMapper lhs_mapper(actualLhs.data(), actualLhs.outerStride());
    const RhsMapper rhs_mapper(actualRhs.data(), actualRhs.innerStride());
    gemv_destination_policy<RhsScalar, ResScalar, EvalToDestAtCompileTime, ComplexByReal> destPolicy(actualAlpha);
    if (!MightCannotUseDest || (destPolicy.alpha_is_compatible() && gemv_direct_dest<Dest>::has_unit_stride(dest))) {
      gemv_run<Gemv>(actualLhs.rows(), actualLhs.cols(), lhs_mapper, rhs_mapper, gemv_direct_dest<Dest>::data(dest),
                     Index(1), get_factor<ResScalar, RhsScalar>::run(actualAlpha), overwrite);
    } else {
      gemv_run_buffered_dest<Gemv>(bool_constant<MightCannotUseDest>(), actualLhs.rows(), actualLhs.cols(), lhs_mapper,
                                   rhs_mapper, dest, destPolicy, overwrite);
    }
  }
};

template <>
struct gemv_dense_selector<OnTheRight, RowMajor, true> {
  template <typename Lhs, typename Rhs, typename Dest>
  static void run(const Lhs& lhs, const Rhs& rhs, Dest& dest, const typename Dest::Scalar& alpha,
                  bool overwrite = false) {
    using LhsScalar = typename Lhs::Scalar;
    using RhsScalar = typename Rhs::Scalar;
    using ResScalar = typename Dest::Scalar;

    using LhsBlasTraits = internal::blas_traits<Lhs>;
    using ActualLhsType = typename LhsBlasTraits::DirectLinearAccessType;
    using RhsBlasTraits = internal::blas_traits<Rhs>;
    using ActualRhsType = typename RhsBlasTraits::DirectLinearAccessType;
    using ActualRhsTypeCleaned = internal::remove_all_t<ActualRhsType>;

    std::add_const_t<ActualLhsType> actualLhs = LhsBlasTraits::extract(lhs);
    std::add_const_t<ActualRhsType> actualRhs = RhsBlasTraits::extract(rhs);

    ResScalar actualAlpha = combine_scalar_factors(alpha, lhs, rhs);

    // Cost heuristic: broadcasts may allocate for owning scalars. Complex shortcuts can worsen GCC's kernel spilling.
    constexpr bool EnableSingleColumn = Lhs::ColsAtCompileTime == Dynamic && !NumTraits<ResScalar>::IsComplex &&
                                        std::is_trivially_copyable<LhsScalar>::value &&
                                        std::is_trivially_copyable<RhsScalar>::value &&
                                        std::is_trivially_copyable<ResScalar>::value;
    if (gemv_single_column<EnableSingleColumn, LhsBlasTraits::NeedToConjugate, RhsBlasTraits::NeedToConjugate>::run(
            actualLhs, actualRhs, actualAlpha, dest, true, overwrite))
      return;

    enum {
      // FIXME: find a way to allow an inner stride on the result if packet_traits<Scalar>::size==1
      // on the other hand it is good for the cache to pack the vector anyways...
      DirectlyUseRhs =
          ActualRhsTypeCleaned::InnerStrideAtCompileTime == 1 || ActualRhsTypeCleaned::MaxSizeAtCompileTime == 0
    };

    using LhsMapper = const_blas_data_mapper<LhsScalar, Index, RowMajor>;
    using RhsMapper = const_blas_data_mapper<RhsScalar, Index, ColMajor>;
    using Gemv = general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, LhsBlasTraits::NeedToConjugate,
                                               RhsScalar, RhsMapper, RhsBlasTraits::NeedToConjugate>;
    if (actualLhs.rows() == 0 || actualLhs.cols() == 0) {
      if (overwrite && actualLhs.rows() > 0) dest.setZero();
      return;
    }
    const LhsMapper lhs_mapper(actualLhs.data(), actualLhs.outerStride());
    if (DirectlyUseRhs || actualRhs.innerStride() == 1) {
      gemv_run_rowmajor_dest<Gemv>(bool_constant<has_direct_access<Dest>::value>(), actualLhs.rows(), actualLhs.cols(),
                                   lhs_mapper, RhsMapper(actualRhs.data(), 1), dest, actualAlpha, overwrite);
    } else {
      gemv_run_buffered_rhs<Gemv>(bool_constant<DirectlyUseRhs>(), actualLhs.rows(), actualLhs.cols(), lhs_mapper,
                                  actualRhs, dest, actualAlpha, overwrite);
    }
  }
};

template <>
struct gemv_dense_selector<OnTheRight, ColMajor, false> {
  template <typename Lhs, typename Rhs, typename Dest>
  static void run(const Lhs& lhs, const Rhs& rhs, Dest& dest, const typename Dest::Scalar& alpha,
                  bool overwrite = false) {
    EIGEN_STATIC_ASSERT((!nested_eval<Lhs, 1>::Evaluate),
                        EIGEN_INTERNAL_COMPILATION_ERROR_OR_YOU_MADE_A_PROGRAMMING_MISTAKE);
    // TODO: if rhs is large enough it might be beneficial to make sure that dest is sequentially stored in memory,
    // otherwise use a temp
    typename nested_eval<Rhs, 1>::type actual_rhs(rhs);
    const Index size = rhs.rows();
    if (overwrite) dest.setZero();
    for (Index k = 0; k < size; ++k) dest.matrix() += internal::mul(alpha, actual_rhs.coeff(k)) * lhs.col(k);
  }
};

template <>
struct gemv_dense_selector<OnTheRight, RowMajor, false> {
  template <typename Lhs, typename Rhs, typename Dest>
  static void run(const Lhs& lhs, const Rhs& rhs, Dest& dest, const typename Dest::Scalar& alpha,
                  bool overwrite = false) {
    EIGEN_STATIC_ASSERT((!nested_eval<Lhs, 1>::Evaluate),
                        EIGEN_INTERNAL_COMPILATION_ERROR_OR_YOU_MADE_A_PROGRAMMING_MISTAKE);
    typename nested_eval<Rhs, Lhs::RowsAtCompileTime>::type actual_rhs(rhs);
    const Index rows = dest.rows();
    for (Index i = 0; i < rows; ++i) {
      const auto sum = (lhs.row(i).cwiseProduct(actual_rhs.transpose())).sum();
      if (overwrite) dest.coeffRef(i) = typename Dest::Scalar(0);
      dest.coeffRef(i) += internal::mul(alpha, sum);
    }
  }
};

}  // end namespace internal

/***************************************************************************
 * Implementation of matrix base methods
 ***************************************************************************/

/** \returns the matrix product of \c *this and \a other.
 *
 * \note If instead of the matrix product you want the coefficient-wise product, see Cwise::operator*().
 *
 * \sa lazyProduct(), operator*=(const MatrixBase&), Cwise::operator*()
 */
template <typename Derived>
template <typename OtherDerived>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Product<Derived, OtherDerived> MatrixBase<Derived>::operator*(
    const MatrixBase<OtherDerived>& other) const {
  // A note regarding the function declaration: In MSVC, this function will sometimes
  // not be inlined since DenseStorage is an unwindable object for dynamic
  // matrices and product types are holding a member to store the result.
  // Thus it does not help tagging this function with EIGEN_STRONG_INLINE.
  enum {
    ProductIsValid = Derived::ColsAtCompileTime == Dynamic || OtherDerived::RowsAtCompileTime == Dynamic ||
                     int(Derived::ColsAtCompileTime) == int(OtherDerived::RowsAtCompileTime),
    AreVectors = Derived::IsVectorAtCompileTime && OtherDerived::IsVectorAtCompileTime,
    SameSizes = EIGEN_PREDICATE_SAME_MATRIX_SIZE(Derived, OtherDerived)
  };
  // note to the lost user:
  //    * for a dot product use: v1.dot(v2)
  //    * for a coeff-wise product use: v1.cwiseProduct(v2)
  EIGEN_STATIC_ASSERT(
      ProductIsValid || !(AreVectors && SameSizes),
      INVALID_VECTOR_VECTOR_PRODUCT__IF_YOU_WANTED_A_DOT_OR_COEFF_WISE_PRODUCT_YOU_MUST_USE_THE_EXPLICIT_FUNCTIONS)
  EIGEN_STATIC_ASSERT(ProductIsValid || !(SameSizes && !AreVectors),
                      INVALID_MATRIX_PRODUCT__IF_YOU_WANTED_A_COEFF_WISE_PRODUCT_YOU_MUST_USE_THE_EXPLICIT_FUNCTION)
  EIGEN_STATIC_ASSERT(ProductIsValid || SameSizes, INVALID_MATRIX_PRODUCT)
#ifdef EIGEN_DEBUG_PRODUCT
  internal::product_type<Derived, OtherDerived>::debug();
#endif

  return Product<Derived, OtherDerived>(derived(), other.derived());
}

/** \returns an expression of the matrix product of \c *this and \a other without implicit evaluation.
 *
 * The returned product will behave like any other expressions: the coefficients of the product will be
 * computed once at a time as requested. This might be useful in some extremely rare cases when only
 * a small and no coherent fraction of the result's coefficients have to be computed.
 *
 * \warning This version of the matrix product can be much much slower. So use it only if you know
 * what you are doing and that you measured a true speed improvement.
 *
 * \sa operator*(const MatrixBase&)
 */
template <typename Derived>
template <typename OtherDerived>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Product<Derived, OtherDerived, LazyProduct>
MatrixBase<Derived>::lazyProduct(const MatrixBase<OtherDerived>& other) const {
  enum {
    ProductIsValid = Derived::ColsAtCompileTime == Dynamic || OtherDerived::RowsAtCompileTime == Dynamic ||
                     int(Derived::ColsAtCompileTime) == int(OtherDerived::RowsAtCompileTime),
    AreVectors = Derived::IsVectorAtCompileTime && OtherDerived::IsVectorAtCompileTime,
    SameSizes = EIGEN_PREDICATE_SAME_MATRIX_SIZE(Derived, OtherDerived)
  };
  // note to the lost user:
  //    * for a dot product use: v1.dot(v2)
  //    * for a coeff-wise product use: v1.cwiseProduct(v2)
  EIGEN_STATIC_ASSERT(
      ProductIsValid || !(AreVectors && SameSizes),
      INVALID_VECTOR_VECTOR_PRODUCT__IF_YOU_WANTED_A_DOT_OR_COEFF_WISE_PRODUCT_YOU_MUST_USE_THE_EXPLICIT_FUNCTIONS)
  EIGEN_STATIC_ASSERT(ProductIsValid || !(SameSizes && !AreVectors),
                      INVALID_MATRIX_PRODUCT__IF_YOU_WANTED_A_COEFF_WISE_PRODUCT_YOU_MUST_USE_THE_EXPLICIT_FUNCTION)
  EIGEN_STATIC_ASSERT(ProductIsValid || SameSizes, INVALID_MATRIX_PRODUCT)

  return Product<Derived, OtherDerived, LazyProduct>(derived(), other.derived());
}

}  // end namespace Eigen

#endif  // EIGEN_GENERAL_PRODUCT_H
