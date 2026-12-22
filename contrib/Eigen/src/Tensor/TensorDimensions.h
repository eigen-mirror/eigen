// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2014 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_TENSOR_DIMENSIONS_H
#define EIGEN_TENSOR_TENSOR_DIMENSIONS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

// Boilerplate code
namespace internal {

template <std::ptrdiff_t n, typename Dimension>
struct dget;

template <std::ptrdiff_t n, typename T, T first, T... rest>
struct dget<n, std::integer_sequence<T, first, rest...>> : dget<n - 1, std::integer_sequence<T, rest...>> {};

template <typename T, T first, T... rest>
struct dget<0, std::integer_sequence<T, first, rest...>> {
  static constexpr T value = first;
};

template <typename Index, std::ptrdiff_t NumIndices, std::ptrdiff_t n, bool RowMajor>
struct fixed_size_tensor_index_linearization_helper {
  template <typename Dimensions>
  constexpr EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Index run(array<Index, NumIndices> const& indices,
                                                                   const Dimensions& dimensions) {
    return array_get < RowMajor                             ? n - 1
           : (NumIndices - n) > (indices) + dget < RowMajor ? n - 1
                                                            : (NumIndices - n),
           Dimensions > ::value * fixed_size_tensor_index_linearization_helper<Index, NumIndices, n - 1, RowMajor>::run(
                                      indices, dimensions);
  }
};

template <typename Index, std::ptrdiff_t NumIndices, bool RowMajor>
struct fixed_size_tensor_index_linearization_helper<Index, NumIndices, 0, RowMajor> {
  template <typename Dimensions>
  constexpr EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Index run(array<Index, NumIndices> const&, const Dimensions&) {
    return 0;
  }
};

template <typename Index, std::ptrdiff_t n>
struct fixed_size_tensor_index_extraction_helper {
  template <typename Dimensions>
  constexpr EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Index run(const Index index, const Dimensions& dimensions) {
    const Index mult = (index == n - 1) ? 1 : 0;
    return dget<n - 1, Dimensions>::value * mult +
           fixed_size_tensor_index_extraction_helper<Index, n - 1>::run(index, dimensions);
  }
};

template <typename Index>
struct fixed_size_tensor_index_extraction_helper<Index, 0> {
  template <typename Dimensions>
  constexpr EIGEN_DEVICE_FUNC static EIGEN_STRONG_INLINE Index run(const Index, const Dimensions&) {
    return 0;
  }
};

template <std::ptrdiff_t... Indices>
EIGEN_DEVICE_FUNC constexpr std::ptrdiff_t fixed_tensor_size() {
  // Keep the right-to-left product and provide an element for rank zero.
  constexpr std::ptrdiff_t dimensions[] = {1, Indices...};
  std::ptrdiff_t size = 1;
  for (std::size_t i = sizeof...(Indices); i > 0; --i) size *= dimensions[i];
  return size;
}

}  // end namespace internal

/** \internal
 *
 * \ingroup Tensor_Module
 *
 * \brief Fixed dimensions of a Tensor.
 *
 * The Sizes class encodes as part of the type the number of dimensions and the
 * sizes corresponding to each dimension. It uses no storage space since it is
 * entirely known at compile time.
 *
 * \sa Tensor
 */
template <std::ptrdiff_t... Indices>
struct Sizes {
  using Base = std::integer_sequence<std::ptrdiff_t, Indices...>;
  const Base t = Base();
  static constexpr ptrdiff_t count = sizeof...(Indices);

  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t rank() const { return count; }

  static constexpr std::ptrdiff_t total_size = internal::fixed_tensor_size<Indices...>();

  static constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t TotalSize() { return total_size; }

  constexpr EIGEN_DEVICE_FUNC Sizes() = default;
  template <typename DenseIndex>
  explicit constexpr EIGEN_DEVICE_FUNC Sizes(const array<DenseIndex, count>& /*indices*/) {
    // TODO: Add assertion.
  }
  template <typename... DenseIndex>
  constexpr EIGEN_DEVICE_FUNC Sizes(DenseIndex...) {}
  explicit EIGEN_DEVICE_FUNC Sizes(std::initializer_list<std::ptrdiff_t> /*l*/) {
    // TODO: Add assertion.
  }

  template <typename T>
  Sizes& operator=(const T& /*other*/) {
    // add assertion failure if the size of other is different
    return *this;
  }

  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t operator[](const std::ptrdiff_t index) const {
    return internal::fixed_size_tensor_index_extraction_helper<std::ptrdiff_t, count>::run(index, t);
  }

  template <typename DenseIndex>
  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE ptrdiff_t
  IndexOfColMajor(const array<DenseIndex, count>& indices) const {
    return internal::fixed_size_tensor_index_linearization_helper<DenseIndex, count, count, false>::run(indices, t);
  }
  template <typename DenseIndex>
  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE ptrdiff_t
  IndexOfRowMajor(const array<DenseIndex, count>& indices) const {
    return internal::fixed_size_tensor_index_linearization_helper<DenseIndex, count, count, true>::run(indices, t);
  }
};

#if EIGEN_COMP_CXXVER < 17
template <std::ptrdiff_t... Indices>
constexpr std::ptrdiff_t Sizes<Indices...>::total_size;
template <std::ptrdiff_t... Indices>
constexpr std::ptrdiff_t Sizes<Indices...>::count;
#endif

namespace internal {
template <typename T>
EIGEN_DEVICE_FUNC constexpr T array_prod(const array<T, 0>&) {
  return T(1);
}

template <typename T>
EIGEN_DEVICE_FUNC constexpr T array_prod(const array<T, 1>& dimensions) {
  return dimensions[0];
}

template <typename T, std::size_t N>
EIGEN_DEVICE_FUNC constexpr auto array_prod(const array<T, N>& dimensions) {
  // Start with the first product so narrow indices undergo integer promotion.
  auto size = dimensions[0] * dimensions[1];
  for (std::size_t i = 2; i < N; ++i) size = size * dimensions[i];
  return size;
}

// Keep the caller's index type for custom dimension containers.
template <typename Dimensions, typename Position>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE decltype(auto) dimension_at(const Dimensions& dims, Position&& i) {
  return dims[std::forward<Position>(i)];
}

template <typename T, std::size_t N, typename Position>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE T dimension_at(const array<T, N>& dims, Position i) {
  return dims[static_cast<std::size_t>(i)];
}

template <typename T, typename Allocator, typename Position>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE T dimension_at(const std::vector<T, Allocator>& dims, Position i) {
  return dims[static_cast<std::size_t>(i)];
}

template <std::ptrdiff_t... Indices, typename Position>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t dimension_at(const Sizes<Indices...>& dims, Position i) {
  return dims[static_cast<std::ptrdiff_t>(i)];
}

template <typename t>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE t array_prod(const std::vector<t>& a) {
  eigen_assert(!a.empty());
  t prod = 1;
  for (size_t i = 0; i < a.size(); ++i) {
    prod *= a[i];
  }
  return prod;
}

template <std::ptrdiff_t... Indices>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t array_prod(const Sizes<Indices...>&) {
  return Sizes<Indices...>::total_size;
}
}  // namespace internal

// Boilerplate
namespace internal {
template <typename Index, std::ptrdiff_t NumIndices, std::ptrdiff_t n, bool RowMajor>
struct tensor_index_linearization_helper {
  static constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index run(array<Index, NumIndices> const& indices,
                                                                   array<Index, NumIndices> const& dimensions) {
    return array_get < RowMajor ? n
           : (NumIndices - n - 1) > (indices) + array_get < RowMajor
               ? n
               : (NumIndices - n - 1) >
                     (dimensions)*tensor_index_linearization_helper<Index, NumIndices, n - 1, RowMajor>::run(
                         indices, dimensions);
  }
};

template <typename Index, std::ptrdiff_t NumIndices, bool RowMajor>
struct tensor_index_linearization_helper<Index, NumIndices, 0, RowMajor> {
  static constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index run(array<Index, NumIndices> const& indices,
                                                                   array<Index, NumIndices> const&) {
    return array_get < RowMajor ? 0 : NumIndices - 1 > (indices);
  }
};

template <typename Index, std::size_t NumDims>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_array_prod(const array<Index, NumDims>& dimensions);
}  // end namespace internal

/** \internal
 *
 * \ingroup Tensor_Module
 *
 * \brief Dynamic dimensions of a Tensor.
 *
 * The DSizes class is its dynamic sibling: the number of dimensions is known
 * at compile time but the sizes are set during execution.
 *
 * \sa Tensor
 */
template <typename DenseIndex, int NumDims>
struct DSizes : array<DenseIndex, NumDims> {
  using Base = array<DenseIndex, NumDims>;
  static constexpr int count = NumDims;

  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index rank() const { return NumDims; }

  constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE DenseIndex TotalSize() const {
    // Multiplication promotes narrow indices to int, whose product may not fit DenseIndex.
    EIGEN_IF_CONSTEXPR (sizeof(DenseIndex) < sizeof(int)) {
      return internal::checked_array_prod(static_cast<const Base&>(*this));
    }
    // A later zero can make the tensor empty even when an earlier partial product would overflow.
    for (std::size_t i = 2; i < NumDims; ++i) {
      if ((*this)[i] == 0) return 0;
    }
    return static_cast<DenseIndex>(internal::array_prod(static_cast<const Base&>(*this)));
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE DSizes() {
    for (std::size_t i = 0; i < NumDims; ++i) {
      (*this)[i] = 0;
    }
  }
  EIGEN_DEVICE_FUNC explicit DSizes(const array<DenseIndex, NumDims>& a) : Base(a) {}

  template <typename First,
            std::enable_if_t<std::is_integral<First>::value && !std::is_same<First, DenseIndex>::value, int> = 0>
  EIGEN_DEVICE_FUNC explicit DSizes(First i0) : DSizes(internal::checked_tensor_dimension<DenseIndex>(i0)) {}

  EIGEN_DEVICE_FUNC explicit DSizes(const DenseIndex i0) {
    eigen_assert(NumDims == 1);
    (*this)[0] = i0;
  }

  EIGEN_DEVICE_FUNC DSizes(const DimensionList<DenseIndex, NumDims>& a) {
    for (int i = 0; i < NumDims; ++i) {
      (*this)[i] = a[i];
    }
  }

  // Enable DSizes index type promotion only if we are promoting to the
  // larger type, e.g. allow to promote dimensions of type int to long.
  template <typename OtherIndex,
            std::enable_if_t<
                std::is_same<DenseIndex, typename internal::promote_index_type<DenseIndex, OtherIndex>::type>::value,
                int> = 0>
  EIGEN_DEVICE_FUNC explicit DSizes(const array<OtherIndex, NumDims>& other) {
    for (std::size_t i = 0; i < NumDims; ++i) {
      (*this)[i] = internal::checked_tensor_dimension<DenseIndex>(other[i]);
    }
  }

  template <typename OtherIndex>
  EIGEN_DEPRECATED_WITH_REASON("Omit the implementation-only second argument.")
  EIGEN_DEVICE_FUNC explicit DSizes(
      const array<OtherIndex, NumDims>& other,
      std::enable_if_t<
          std::is_same<DenseIndex, typename internal::promote_index_type<DenseIndex, OtherIndex>::type>::value, void*>)
      : DSizes(other) {}

 private:
  // IndexList::operator[] converts to Eigen::Index before we can check the original value.
  template <typename... Types, int... Is>
  EIGEN_DEVICE_FUNC static Base checkedDimensions(const internal::IndexTuple<Types...>& dimensions,
                                                  std::integer_sequence<int, Is...>) {
    return Base{{internal::checked_tensor_dimension<DenseIndex>(internal::array_get<Is>(dimensions))...}};
  }

 public:
  template <typename FirstType, typename... OtherTypes>
  EIGEN_DEVICE_FUNC explicit DSizes(const Eigen::IndexList<FirstType, OtherTypes...>& dimensions)
      : Base(checkedDimensions(dimensions, std::make_integer_sequence<int, NumDims>{})) {
    EIGEN_STATIC_ASSERT(1 + sizeof...(OtherTypes) == NumDims, YOU_MADE_A_PROGRAMMING_MISTAKE)
  }

  template <std::ptrdiff_t... Indices>
  EIGEN_DEVICE_FUNC DSizes(const Sizes<Indices...>& a) {
    for (std::size_t i = 0; i < NumDims; ++i) {
      (*this)[i] = internal::checked_tensor_dimension<DenseIndex>(internal::dimension_at(a, i));
    }
  }

  // Keep implicit conversions to DenseIndex for custom dimensions without copying the source objects.
  template <typename... IndexTypes>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit DSizes(DenseIndex first, DenseIndex second, IndexTypes... rest) {
    initDimensions(first, second, rest...);
  }

  template <typename First, typename... IndexTypes, std::enable_if_t<std::is_integral<First>::value, int> = 0>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit DSizes(First first, DenseIndex second, IndexTypes... rest) {
    initDimensions(internal::checked_tensor_dimension<DenseIndex>(first), second, rest...);
  }

  template <typename Second, typename... IndexTypes, std::enable_if_t<std::is_integral<Second>::value, int> = 0>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit DSizes(DenseIndex first, Second second, IndexTypes... rest) {
    initDimensions(first, internal::checked_tensor_dimension<DenseIndex>(second), rest...);
  }

  template <typename First, typename Second, typename... IndexTypes,
            std::enable_if_t<std::is_integral<First>::value && std::is_integral<Second>::value, int> = 0>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit DSizes(First first, Second second, IndexTypes... rest) {
    initDimensions(internal::checked_tensor_dimension<DenseIndex>(first),
                   internal::checked_tensor_dimension<DenseIndex>(second), rest...);
  }

 private:
  template <typename... IndexTypes>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void initDimensions(DenseIndex firstDimension, DenseIndex secondDimension,
                                                            IndexTypes&... otherDimensions) {
    EIGEN_STATIC_ASSERT(sizeof...(otherDimensions) + 2 == NumDims, YOU_MADE_A_PROGRAMMING_MISTAKE)
    *this = Base{{firstDimension, secondDimension, internal::checked_tensor_dimension<DenseIndex>(otherDimensions)...}};
  }

 public:
  EIGEN_DEVICE_FUNC DSizes& operator=(const array<DenseIndex, NumDims>& other) {
    *static_cast<Base*>(this) = other;
    return *this;
  }

  // A constexpr would be so much better here
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE DenseIndex IndexOfColMajor(const array<DenseIndex, NumDims>& indices) const {
    return internal::tensor_index_linearization_helper<DenseIndex, NumDims, NumDims - 1, false>::run(
        indices, *static_cast<const Base*>(this));
  }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE DenseIndex IndexOfRowMajor(const array<DenseIndex, NumDims>& indices) const {
    return internal::tensor_index_linearization_helper<DenseIndex, NumDims, NumDims - 1, true>::run(
        indices, *static_cast<const Base*>(this));
  }
};

#if EIGEN_COMP_CXXVER < 17
template <typename DenseIndex, int NumDims>
constexpr int DSizes<DenseIndex, NumDims>::count;
#endif

template <typename IndexType, int NumDims>
std::ostream& operator<<(std::ostream& os, const DSizes<IndexType, NumDims>& dims) {
  os << "[";
  for (int i = 0; i < NumDims; ++i) {
    if (i > 0) os << ", ";
    os << dims[i];
  }
  os << "]";
  return os;
}

namespace internal {

template <typename Index, int NumDims, typename Position>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index dimension_at(const DSizes<Index, NumDims>& dims, Position i) {
  return dims[static_cast<std::size_t>(i)];
}

template <typename Index, int NumDims>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index array_prod(const DSizes<Index, NumDims>& dimensions) {
  return dimensions.TotalSize();
}

/** \internal Multiplies \a extent and \a factor in \a Index, signaling a negative input or overflow via
 * throw_std_bad_alloc(). Returns Index(0) on device passes where throw_std_bad_alloc() returns. */
template <typename Index, typename Extent, typename Factor>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_extent_product(Extent extent, Factor factor) {
  using WideIndex = std::common_type_t<Index, Extent, Factor>;
  if (extent < 0 || factor < 0 ||
      (extent != 0 && WideIndex(factor) > WideIndex(NumTraits<Index>::highest()) / WideIndex(extent))) {
    throw_std_bad_alloc();
    return Index(0);
  }
  return extent == 0 || factor == 0 ? Index(0) : static_cast<Index>(extent) * static_cast<Index>(factor);
}

/** \internal The sum \a extent + \a addend as an Index. Throws std::bad_alloc if \a extent is negative or the sum is
 * not in [0, highest Index]. \a addend may be negative (a crop). */
template <typename Index, typename Extent, typename Addend>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_extent_sum(Extent extent, Addend addend) {
  using WideIndex = std::common_type_t<Index, Extent, Addend>;
  if (extent < 0 || WideIndex(extent) > WideIndex(NumTraits<Index>::highest())) throw_std_bad_alloc();
  if (addend >= 0) {
    if (WideIndex(addend) > WideIndex(NumTraits<Index>::highest()) - WideIndex(extent)) throw_std_bad_alloc();
    return static_cast<Index>(WideIndex(extent) + WideIndex(addend));
  }
  // A crop. The common type may be unsigned (an unsigned Index), where the sum would wrap instead of going negative,
  // so compare against the magnitude of the addend: |addend| = 0 - addend modulo 2^bits.
  using Magnitude = std::common_type_t<std::make_unsigned_t<Extent>, std::make_unsigned_t<Addend>>;
  const Magnitude crop = static_cast<Magnitude>(Magnitude(0) - Magnitude(addend));
  if (Magnitude(extent) < crop) throw_std_bad_alloc();
  return static_cast<Index>(Magnitude(extent) - crop);
}

/** \internal The extent of \a extent elements spaced \a factor apart: (extent - 1) * factor + 1, or 0 if \a extent is
 * 0. Used for inflated inputs and dilated patches. Throws std::bad_alloc if it does not fit in an Index. */
template <typename Index>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index checked_inflated_extent(Index extent, Index factor) {
  return extent > 0 ? checked_extent_sum<Index>(checked_extent_product<Index>(extent - 1, factor), 1) : Index(0);
}

/** \internal How far the last of \a count windows spaced \a stride apart, each \a patch_extent wide, reaches beyond
 * an input of \a input_extent: max(0, (count - 1) * stride + patch_extent - input_extent). Clamped at 0 so that an
 * unsigned Index does not wrap when the last window ends inside the input. Throws std::bad_alloc if the start of the
 * last window or its end does not fit in an Index. */
template <typename Index>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index checked_window_overhang(Index count, Index stride, Index patch_extent,
                                                                    Index input_extent) {
  const Index last_start = count > 0 ? checked_extent_product<Index>(count - 1, stride) : Index(0);
  const Index end = checked_extent_sum<Index>(last_start, patch_extent);
  return end > input_extent ? static_cast<Index>(end - input_extent) : Index(0);
}

/** \internal An integer as a sign and a magnitude. The sum of an extent and signed amounts of other integer types
 * can pass through partial sums that no integer type holds, although the result fits; this form holds them all.
 * \c overflow says that the magnitude does not fit in std::uintmax_t, and \c magnitude is then meaningless. */
struct signed_magnitude {
  bool negative;
  bool overflow;
  std::uintmax_t magnitude;
};

template <typename T>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE signed_magnitude to_signed_magnitude(T value) {
  // For a negative value, 0 - value modulo 2^bits is |value|, also for the lowest value.
  return value < 0 ? signed_magnitude{true, false, std::uintmax_t(0) - static_cast<std::uintmax_t>(value)}
                   : signed_magnitude{false, false, static_cast<std::uintmax_t>(value)};
}

/** \internal \a a + \a b. A term with \c overflow set must have the sign of the other one. */
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE signed_magnitude signed_magnitude_sum(const signed_magnitude& a,
                                                                                      const signed_magnitude& b) {
  if (a.negative == b.negative) {
    const std::uintmax_t magnitude = a.magnitude + b.magnitude;
    return {a.negative, a.overflow || b.overflow || magnitude < a.magnitude, magnitude};
  }
  return a.magnitude > b.magnitude
             ? signed_magnitude{a.negative, false, a.magnitude - b.magnitude}
             : signed_magnitude{b.negative && a.magnitude != b.magnitude, false, b.magnitude - a.magnitude};
}

/** \internal \a x + \a a + \a b. Two terms of opposite sign are added first, so \c overflow is set only if the
 * magnitude of the sum itself does not fit. */
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE signed_magnitude signed_magnitude_sum(const signed_magnitude& x,
                                                                                      const signed_magnitude& a,
                                                                                      const signed_magnitude& b) {
  return a.negative != b.negative ? signed_magnitude_sum(x, signed_magnitude_sum(a, b))
                                  : signed_magnitude_sum(signed_magnitude_sum(x, a), b);
}

/** \internal The extent \a extent + \a before + \a after of a dimension padded at both ends, as an Index. A negative
 * amount crops, and the amounts may have any integer types. Throws std::bad_alloc if \a extent is negative or the sum
 * is not in [0, highest Index]. Only the sum is checked: {-3, 3} keeps the extent of a dimension shorter than 3. */
template <typename Index, typename Extent, typename Before, typename After>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_padded_extent(Extent extent, Before before, After after) {
  if (extent < 0) throw_std_bad_alloc();
  const signed_magnitude sum =
      signed_magnitude_sum(to_signed_magnitude(extent), to_signed_magnitude(before), to_signed_magnitude(after));
  if (sum.negative || sum.overflow || sum.magnitude > static_cast<std::uintmax_t>(NumTraits<Index>::highest())) {
    throw_std_bad_alloc();
  }
  return static_cast<Index>(sum.magnitude);
}

/** \internal The number of positions of a window of \a patch_extent coefficients that moves in steps of \a stride
 * over \a input_extent coefficients padded by \a padding_before and \a padding_after (negative amounts crop):
 *   floor((input_extent + padding_before + padding_after - patch_extent) / stride) + 1,
 * or 0 if the window is longer than the padded input. The count is exact: it is computed in integers, and no partial
 * sum has to fit in an Index. Throws std::bad_alloc if an extent is negative, \a stride is not positive, the count
 * does not fit in an Index, or the numerator does not fit in std::uintmax_t (the last window then starts beyond
 * every Index). */
template <typename Index, typename Padding = Index>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index checked_window_count(Index input_extent, Index patch_extent, Index stride,
                                                                 Padding padding_before = Padding(0),
                                                                 Padding padding_after = Padding(0)) {
  if (input_extent < 0 || patch_extent < 0 || stride <= 0) throw_std_bad_alloc();
  signed_magnitude patch = to_signed_magnitude(patch_extent);
  patch.negative = patch.magnitude != 0;
  // The largest start of a window.
  const signed_magnitude max_start =
      signed_magnitude_sum(signed_magnitude_sum(to_signed_magnitude(input_extent), patch),
                           to_signed_magnitude(padding_before), to_signed_magnitude(padding_after));
  if (max_start.negative) return Index(0);
  if (max_start.overflow) throw_std_bad_alloc();
  const std::uintmax_t steps = max_start.magnitude / static_cast<std::uintmax_t>(stride);
  if (steps >= static_cast<std::uintmax_t>(NumTraits<Index>::highest())) throw_std_bad_alloc();
  return static_cast<Index>(steps + 1);
}

/** \internal The number of coefficients of a tensor with the given \a dimensions: their product. Unlike array_prod,
 * signals a negative dimension or overflow via throw_std_bad_alloc() and returns Index(0) on device passes where that
 * call returns, so that a wrapped size is never returned or used to allocate storage. */
template <typename Index, typename Dimensions>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_array_prod_as(const Dimensions& dimensions) {
  constexpr std::size_t NumDims = array_size<Dimensions>::value;
  bool empty = false;
  for (std::size_t i = 0; i < NumDims; ++i) {
    const auto extent = dimension_at(dimensions, i);
    if (extent < 0) {
      throw_std_bad_alloc();
      return Index(0);
    }
    empty |= extent == 0;
  }
  if (empty) return Index(0);
  Index size = Index(1);
  for (std::size_t i = 0; i < NumDims; ++i) {
    size = checked_extent_product<Index>(size, dimension_at(dimensions, i));
  }
  return size;
}

template <typename Index, std::size_t NumDims>
EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Index checked_array_prod(const array<Index, NumDims>& dimensions) {
  return checked_array_prod_as<Index>(dimensions);
}

template <typename DenseIndex, int NumDims>
struct array_size<const DSizes<DenseIndex, NumDims>> {
  static constexpr ptrdiff_t value = NumDims;
};
template <typename DenseIndex, int NumDims>
struct array_size<DSizes<DenseIndex, NumDims>> {
  static constexpr ptrdiff_t value = NumDims;
};
template <std::ptrdiff_t... Indices>
struct array_size<const Sizes<Indices...>> {
  static constexpr std::ptrdiff_t value = Sizes<Indices...>::count;
};
template <std::ptrdiff_t... Indices>
struct array_size<Sizes<Indices...>> {
  static constexpr std::ptrdiff_t value = Sizes<Indices...>::count;
};
template <std::ptrdiff_t n, std::ptrdiff_t... Indices>
constexpr EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t array_get(const Sizes<Indices...>&) {
  return dget<n, typename Sizes<Indices...>::Base>::value;
}
template <std::ptrdiff_t n>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::ptrdiff_t array_get(const Sizes<>&) {
  eigen_assert(false && "should never be called");
  return -1;
}

// Fixed rank (DSizes) does not imply fixed extents (Sizes).
template <typename Dims1, typename Dims2>
struct tensor_dimension_relation {
  static constexpr bool Compatible = array_size<Dims1>::value == array_size<Dims2>::value;
  static constexpr bool Known = !Compatible;
  static constexpr bool Proven = false;
};

template <std::ptrdiff_t... Left, std::ptrdiff_t... Right>
struct tensor_dimension_relation<Sizes<Left...>, Sizes<Right...>> {
  static constexpr bool Known = true;
  static constexpr bool Compatible = std::is_same<Sizes<Left...>, Sizes<Right...>>::value;
  static constexpr bool Proven = Compatible;
};

template <typename Dims1, typename Dims2, ptrdiff_t n, ptrdiff_t m>
struct sizes_match_below_dim {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const Dims1&, const Dims2&) { return false; }
};
template <typename Dims1, typename Dims2, ptrdiff_t n>
struct sizes_match_below_dim<Dims1, Dims2, n, n> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const Dims1& dims1, const Dims2& dims2) {
    return numext::equal_strict(array_get<n - 1>(dims1), array_get<n - 1>(dims2)) &&
           sizes_match_below_dim<Dims1, Dims2, n - 1, n - 1>::run(dims1, dims2);
  }
};
template <typename Dims1, typename Dims2>
struct sizes_match_below_dim<Dims1, Dims2, 0, 0> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const Dims1&, const Dims2&) { return true; }
};

}  // end namespace internal

template <typename Dims1, typename Dims2>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool dimensions_match(const Dims1& dims1, const Dims2& dims2) {
  return internal::sizes_match_below_dim<Dims1, Dims2, internal::array_size<Dims1>::value,
                                         internal::array_size<Dims2>::value>::run(dims1, dims2);
}

}  // end namespace Eigen

#define EIGEN_INTERNAL_ASSERT_TENSOR_SHAPE(Lhs, Rhs)                                                                   \
  EIGEN_INTERNAL_CHECK_SHAPE(                                                                                          \
      Eigen::dimensions_match((Lhs).dimensions(), (Rhs).dimensions()) && "Both tensors must have the same dimensions", \
      YOU_MIXED_TENSORS_OF_DIFFERENT_SIZES,                                                                            \
      Eigen::internal::tensor_dimension_relation<Eigen::internal::remove_all_t<decltype((Lhs).dimensions())>,          \
                                                 Eigen::internal::remove_all_t<decltype((Rhs).dimensions())>>)

#endif  // EIGEN_TENSOR_TENSOR_DIMENSIONS_H
