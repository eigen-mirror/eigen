// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPARSE_REF_H
#define EIGEN_SPARSE_REF_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

enum {
  StandardCompressedFormat =
      2 /**< used by Ref<SparseMatrix> to specify whether the input storage must be in standard compressed form */
};

namespace internal {

template <typename Derived>
class SparseRefBase;

template <typename MatScalar, int MatOptions, typename MatIndex, int Options_, typename StrideType_>
struct traits<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>>
    : public traits<SparseMatrix<MatScalar, MatOptions, MatIndex>> {
  using PlainObjectType = SparseMatrix<MatScalar, MatOptions, MatIndex>;
  enum { Options = Options_, Flags = traits<PlainObjectType>::Flags | CompressedAccessBit | NestByRefBit };

  template <typename Derived>
  struct match {
    static constexpr bool StorageOrderMatch = (PlainObjectType::Flags & RowMajorBit) == (Derived::Flags & RowMajorBit);
    static constexpr bool MatchAtCompileTime = (Derived::Flags & CompressedAccessBit) && StorageOrderMatch &&
                                               std::is_same<typename Derived::StorageIndex, MatIndex>::value;
    using type = bool_constant<MatchAtCompileTime>;
  };
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options_, typename StrideType_>
struct traits<Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>>
    : public traits<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>> {
  enum {
    Flags =
        (traits<SparseMatrix<MatScalar, MatOptions, MatIndex>>::Flags | CompressedAccessBit | NestByRefBit) & ~LvalueBit
  };
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options_, typename StrideType_>
struct traits<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>>
    : public traits<SparseVector<MatScalar, MatOptions, MatIndex>> {
  using PlainObjectType = SparseVector<MatScalar, MatOptions, MatIndex>;
  enum { Options = Options_, Flags = traits<PlainObjectType>::Flags | CompressedAccessBit | NestByRefBit };

  template <typename Derived>
  struct match {
    static constexpr bool MatchAtCompileTime = (Derived::Flags & CompressedAccessBit) &&
                                               Derived::IsVectorAtCompileTime &&
                                               std::is_same<typename Derived::StorageIndex, MatIndex>::value;
    using type = bool_constant<MatchAtCompileTime>;
  };
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options_, typename StrideType_>
struct traits<Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>>
    : public traits<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options_, StrideType_>> {
  enum {
    Flags =
        (traits<SparseVector<MatScalar, MatOptions, MatIndex>>::Flags | CompressedAccessBit | NestByRefBit) & ~LvalueBit
  };
};

// True if p points at one of the size elements starting at first. std::less orders pointers into unrelated arrays.
template <typename T>
bool points_into(const T* p, const T* first, Index size) {
  return size > 0 && !std::less<const T*>()(p, first) && std::less<const T*>()(p, first + size);
}

template <typename Derived>
struct traits<SparseRefBase<Derived>> : public traits<Derived> {};

template <typename Derived>
class SparseRefBase : public SparseMapBase<Derived> {
 public:
  using Base = SparseMapBase<Derived>;
  EIGEN_SPARSE_PUBLIC_INTERFACE(SparseRefBase)

  SparseRefBase()
      : Base(RowsAtCompileTime == Dynamic ? 0 : RowsAtCompileTime, ColsAtCompileTime == Dynamic ? 0 : ColsAtCompileTime,
             0, 0, 0, 0, 0) {}

 protected:
  template <typename Expression>
  void construct(Expression& expr) {
    EIGEN_IF_CONSTEXPR (Expression::IsVectorAtCompileTime) {
      const Index offset = expr.outerIndexPtr() ? internal::convert_index<Index>(expr.outerIndexPtr()[0]) : 0;
      auto inner_index_ptr = expr.innerIndexPtr();
      auto value_ptr = expr.valuePtr();
      if (inner_index_ptr) inner_index_ptr += offset;
      if (value_ptr) value_ptr += offset;
      internal::construct_at<Base>(this, expr.size(), expr.nonZeros(), inner_index_ptr, value_ptr);
    } else if (expr.outerIndexPtr() == 0) {
      internal::construct_at<Base>(this, expr.size(), expr.nonZeros(), expr.innerIndexPtr(), expr.valuePtr());
    } else {
      internal::construct_at<Base>(this, expr.rows(), expr.cols(), expr.nonZeros(), expr.outerIndexPtr(),
                                   expr.innerIndexPtr(), expr.valuePtr(), expr.innerNonZeroPtr());
    }
  }
};

}  // namespace internal

/**
 * \ingroup SparseCore_Module
 *
 * \brief A sparse matrix expression referencing an existing sparse expression
 *
 * \tparam SparseMatrixType the equivalent sparse matrix type of the referenced data, it must be a template instance of
 * class SparseMatrix. \tparam Options specifies whether a standard compressed format is required \c Options is  \c
 * #StandardCompressedFormat, or \c 0. The default is \c 0.
 *
 * \sa class Ref
 */
#ifndef EIGEN_PARSED_BY_DOXYGEN
template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
class Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>
    : public internal::SparseRefBase<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
#else
template <typename SparseMatrixType, int Options>
class Ref<SparseMatrixType, Options>
    : public SparseMapBase<Derived, WriteAccessors>  // Note: 'Derived' is used here intentionally; it resolves
                                                     // correctly via CRTP.
#endif
{
  using Traits = internal::traits<Ref>;
  template <int OtherOptions>
  inline Ref(const SparseMatrix<MatScalar, OtherOptions, MatIndex>& expr);
  template <int OtherOptions>
  inline Ref(const Map<SparseMatrix<MatScalar, OtherOptions, MatIndex>>& expr);

 public:
  using Base = internal::SparseRefBase<Ref>;
  EIGEN_SPARSE_PUBLIC_INTERFACE(Ref)

#ifndef EIGEN_PARSED_BY_DOXYGEN
  template <int OtherOptions>
  inline Ref(SparseMatrix<MatScalar, OtherOptions, MatIndex>& expr) {
    EIGEN_STATIC_ASSERT(
        bool(Traits::template match<SparseMatrix<MatScalar, OtherOptions, MatIndex>>::MatchAtCompileTime),
        STORAGE_LAYOUT_DOES_NOT_MATCH);
    eigen_assert(((Options & int(StandardCompressedFormat)) == 0) || (expr.isCompressed()));
    Base::construct(expr.derived());
  }

  template <int OtherOptions>
  inline Ref(Map<SparseMatrix<MatScalar, OtherOptions, MatIndex>>& expr) {
    EIGEN_STATIC_ASSERT(
        bool(Traits::template match<SparseMatrix<MatScalar, OtherOptions, MatIndex>>::MatchAtCompileTime),
        STORAGE_LAYOUT_DOES_NOT_MATCH);
    eigen_assert(((Options & int(StandardCompressedFormat)) == 0) || (expr.isCompressed()));
    Base::construct(expr.derived());
  }

  template <typename Derived>
  inline Ref(const SparseCompressedBase<Derived>& expr)
#else
  /** Implicit constructor from any sparse expression (2D matrix or 1D vector) */
  template <typename Derived>
  inline Ref(SparseCompressedBase<Derived>& expr)
#endif
  {
    EIGEN_STATIC_ASSERT(bool(internal::is_lvalue<Derived>::value), THIS_EXPRESSION_IS_NOT_A_LVALUE__IT_IS_READ_ONLY);
    EIGEN_STATIC_ASSERT(bool(Traits::template match<Derived>::MatchAtCompileTime), STORAGE_LAYOUT_DOES_NOT_MATCH);
    eigen_assert(((Options & int(StandardCompressedFormat)) == 0) || (expr.isCompressed()));
    Base::construct(expr.const_cast_derived());
  }

  /** Assigning a sparse expression does not compile: it would rebind this Ref to the expression instead of writing
   * through it. Assigning a Ref of the same type rebinds this Ref. */
  template <typename OtherDerived>
  Ref& operator=(const SparseMatrixBase<OtherDerived>& other) = delete;
};

// this is the const ref version
template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
class Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>
    : public internal::SparseRefBase<Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>> {
  using TPlainObjectType = SparseMatrix<MatScalar, MatOptions, MatIndex>;
  using Traits = internal::traits<Ref>;

 public:
  using Base = internal::SparseRefBase<Ref>;
  EIGEN_SPARSE_PUBLIC_INTERFACE(Ref)

  template <typename Derived>
  inline Ref(const SparseMatrixBase<Derived>& expr) : m_hasCopy(false) {
    construct(expr.derived(), typename Traits::template match<Derived>::type());
  }

  inline Ref(const Ref& other) : Base(other), m_hasCopy(false) {
    // copy constructor shall not copy the m_object, to avoid unnecessary malloc and copy
  }

  template <typename OtherRef>
  inline Ref(const RefBase<OtherRef>& other) : m_hasCopy(false) {
    construct(other.derived(), typename Traits::template match<OtherRef>::type());
  }

  ~Ref() {
    if (m_hasCopy) {
      internal::destroy_at(reinterpret_cast<TPlainObjectType*>(&m_storage));
    }
  }

  // Taking over the copy keeps its buffers, so the view taken from other stays valid. std::vector moves a Ref when it
  // reallocates only if this is noexcept. A copied Ref would read the original's copy, which the reallocation destroys.
  Ref(Ref&& other) noexcept : Base(other), m_hasCopy(false) {
    if (other.reads_copy_of(other)) take_copy(other);
  }

  // Unlike the copy constructor, this does not share a copy that other reads, so this Ref does not depend on other.
  // A copy that other keeps after a rebind is not copied: this Ref views what other views.
  Ref& operator=(const Ref& other) {
    if (this == &other) return *this;
    if (other.reads_copy_of(other)) {
      TPlainObjectType* obj = owned_copy();
      if (m_hasCopy) {
        // other can also read this Ref's copy, so the copy is replaced only after the new one exists.
        TPlainObjectType copy(other);
        obj->swap(copy);
      } else {
        internal::construct_at(obj, other);
        m_hasCopy = true;
      }
      Base::construct(*obj);
    } else {
      // other can view this Ref's copy, as in `r = r.middleCols(1, 2)`, so the copy stays until it is replaced.
      Base::operator=(other);
    }
    return *this;
  }

  // Taking other's copy hands this Ref's copy to other, which is safe only if other does not read it.
  Ref& operator=(Ref&& other) {
    if (this != &other && other.reads_copy_of(other) && !other.reads_copy_of(*this)) {
      take_copy(other);
    } else {
      *this = static_cast<const Ref&>(other);
    }
    return *this;
  }

 protected:
  TPlainObjectType* owned_copy() { return reinterpret_cast<TPlainObjectType*>(&m_storage); }
  const TPlainObjectType* owned_copy() const { return reinterpret_cast<const TPlainObjectType*>(&m_storage); }

  // Takes over what other views along with other's copy, without allocating. other then views this Ref's old copy, or
  // nothing if this Ref had none.
  void take_copy(Ref& other) noexcept {
    Base::operator=(other);
    if (m_hasCopy) {
      owned_copy()->swap(*other.owned_copy());
      other.Base::construct(*other.owned_copy());
    } else {
      internal::construct_at(owned_copy(), internal::take_storage_tag(), *other.owned_copy());
      m_hasCopy = true;
      internal::destroy_at(other.owned_copy());
      other.m_hasCopy = false;
      other.Base::operator=(Base());
    }
  }

  // True if this Ref's view reads an array of owner's copy. A view whose arrays all come from elsewhere does not depend
  // on the copy, even when this Ref is its owner.
  bool reads_copy_of(const Ref& owner) const {
    if (!owner.m_hasCopy) return false;
    const TPlainObjectType& copy = *owner.owned_copy();
    const Index capacity = copy.data().allocatedSize();
    return internal::points_into(Base::outerIndexPtr(), copy.outerIndexPtr(), copy.outerSize() + 1) ||
           internal::points_into(Base::innerIndexPtr(), copy.innerIndexPtr(), capacity) ||
           internal::points_into(Base::valuePtr(), copy.valuePtr(), capacity);
  }

  template <typename Expression>
  void construct(const Expression& expr, std::true_type) {
    EIGEN_IF_CONSTEXPR (Options & int(StandardCompressedFormat)) {
      if (!expr.isCompressed()) {
        TPlainObjectType* obj = internal::construct_at(reinterpret_cast<TPlainObjectType*>(&m_storage), expr);
        m_hasCopy = true;
        Base::construct(*obj);
        return;
      }
    }
    Base::construct(expr);
  }

  template <typename Expression>
  void construct(const Expression& expr, std::false_type) {
    TPlainObjectType* obj = internal::construct_at(reinterpret_cast<TPlainObjectType*>(&m_storage), expr);
    m_hasCopy = true;
    Base::construct(*obj);
  }

  typename internal::aligned_storage<sizeof(TPlainObjectType), EIGEN_ALIGNOF(TPlainObjectType)>::type m_storage;
  bool m_hasCopy;
};

/**
 * \ingroup SparseCore_Module
 *
 * \brief A sparse vector expression referencing an existing sparse vector expression
 *
 * \tparam SparseVectorType the equivalent sparse vector type of the referenced data, it must be a template instance of
 * class SparseVector.
 *
 * \sa class Ref
 */
#ifndef EIGEN_PARSED_BY_DOXYGEN
template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
class Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>
    : public internal::SparseRefBase<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
#else
template <typename SparseVectorType>
class Ref<SparseVectorType> : public SparseMapBase<Derived, WriteAccessors>
#endif
{
  using PlainObjectType = SparseVector<MatScalar, MatOptions, MatIndex>;
  using Traits = internal::traits<Ref>;
  template <int OtherOptions>
  inline Ref(const SparseVector<MatScalar, OtherOptions, MatIndex>& expr);

 public:
  using Base = internal::SparseRefBase<Ref>;
  EIGEN_SPARSE_PUBLIC_INTERFACE(Ref)

#ifndef EIGEN_PARSED_BY_DOXYGEN
  template <int OtherOptions>
  inline Ref(SparseVector<MatScalar, OtherOptions, MatIndex>& expr) {
    EIGEN_STATIC_ASSERT(
        bool(Traits::template match<SparseVector<MatScalar, OtherOptions, MatIndex>>::MatchAtCompileTime),
        STORAGE_LAYOUT_DOES_NOT_MATCH);
    Base::construct(expr.derived());
  }

  template <typename Derived>
  inline Ref(const SparseCompressedBase<Derived>& expr)
#else
  /** Implicit constructor from any 1D sparse vector expression */
  template <typename Derived>
  inline Ref(SparseCompressedBase<Derived>& expr)
#endif
  {
    EIGEN_STATIC_ASSERT(bool(internal::is_lvalue<Derived>::value), THIS_EXPRESSION_IS_NOT_A_LVALUE__IT_IS_READ_ONLY);
    EIGEN_STATIC_ASSERT(bool(Traits::template match<Derived>::MatchAtCompileTime), STORAGE_LAYOUT_DOES_NOT_MATCH);
    EIGEN_STATIC_ASSERT((!std::is_same<Derived, PlainObjectType>::value),
                        THIS_EXPRESSION_IS_NOT_A_LVALUE__IT_IS_READ_ONLY);
    Base::construct(expr.const_cast_derived());
  }

  /** Assigning a sparse expression does not compile: it would rebind this Ref to the expression instead of writing
   * through it. Assigning a Ref of the same type rebinds this Ref. */
  template <typename OtherDerived>
  Ref& operator=(const SparseMatrixBase<OtherDerived>& other) = delete;
};

// this is the const ref version
template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
class Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>
    : public internal::SparseRefBase<Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>> {
  using TPlainObjectType = SparseVector<MatScalar, MatOptions, MatIndex>;
  using Traits = internal::traits<Ref>;

 public:
  using Base = internal::SparseRefBase<Ref>;
  EIGEN_SPARSE_PUBLIC_INTERFACE(Ref)

  template <typename Derived>
  inline Ref(const SparseMatrixBase<Derived>& expr) : m_hasCopy(false) {
    construct(expr.derived(), typename Traits::template match<Derived>::type());
  }

  inline Ref(const Ref& other) : Base(other), m_hasCopy(false) {
    // copy constructor shall not copy the m_object, to avoid unnecessary malloc and copy
  }

  template <typename OtherRef>
  inline Ref(const RefBase<OtherRef>& other) : m_hasCopy(false) {
    construct(other.derived(), typename Traits::template match<OtherRef>::type());
  }

  ~Ref() {
    if (m_hasCopy) {
      internal::destroy_at(reinterpret_cast<TPlainObjectType*>(&m_storage));
    }
  }

  // The move and assignment operators follow those of Ref<const SparseMatrix>.
  Ref(Ref&& other) noexcept : Base(other), m_hasCopy(false) {
    if (other.reads_copy_of(other)) take_copy(other);
  }

  Ref& operator=(const Ref& other) {
    if (this == &other) return *this;
    if (other.reads_copy_of(other)) {
      TPlainObjectType* obj = owned_copy();
      if (m_hasCopy) {
        TPlainObjectType copy(other);
        obj->swap(copy);
      } else {
        internal::construct_at(obj, other);
        m_hasCopy = true;
      }
      Base::construct(*obj);
    } else {
      Base::operator=(other);
    }
    return *this;
  }

  Ref& operator=(Ref&& other) {
    if (this != &other && other.reads_copy_of(other) && !other.reads_copy_of(*this)) {
      take_copy(other);
    } else {
      *this = static_cast<const Ref&>(other);
    }
    return *this;
  }

 protected:
  TPlainObjectType* owned_copy() { return reinterpret_cast<TPlainObjectType*>(&m_storage); }
  const TPlainObjectType* owned_copy() const { return reinterpret_cast<const TPlainObjectType*>(&m_storage); }

  // Moving a SparseVector allocates nothing, so other can keep the empty vector it gets back.
  void take_copy(Ref& other) noexcept {
    if (m_hasCopy) {
      owned_copy()->swap(*other.owned_copy());
    } else {
      internal::construct_at(owned_copy(), std::move(*other.owned_copy()));
      m_hasCopy = true;
    }
    Base::operator=(other);
    other.Base::construct(*other.owned_copy());
  }

  // A vector view's outer index is its own m_zero_nnz, so only the inner indices and values can be the copy's.
  bool reads_copy_of(const Ref& owner) const {
    if (!owner.m_hasCopy) return false;
    const TPlainObjectType& copy = *owner.owned_copy();
    const Index capacity = copy.data().allocatedSize();
    return internal::points_into(Base::innerIndexPtr(), copy.innerIndexPtr(), capacity) ||
           internal::points_into(Base::valuePtr(), copy.valuePtr(), capacity);
  }

  template <typename Expression>
  void construct(const Expression& expr, std::true_type) {
    Base::construct(expr);
  }

  template <typename Expression>
  void construct(const Expression& expr, std::false_type) {
    TPlainObjectType* obj = internal::construct_at(reinterpret_cast<TPlainObjectType*>(&m_storage), expr);
    m_hasCopy = true;
    Base::construct(*obj);
  }

  typename internal::aligned_storage<sizeof(TPlainObjectType), EIGEN_ALIGNOF(TPlainObjectType)>::type m_storage;
  bool m_hasCopy;
};

namespace internal {

// FIXME: consider introducing a general evaluator_ref that we can specialize for any sparse object once, and thus
// remove this copy-pasta thing...

template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
struct evaluator<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
    : evaluator<SparseCompressedBase<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>> {
  using Base = evaluator<SparseCompressedBase<Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>>;
  using XprType = Ref<SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>;
  evaluator() = default;
  explicit evaluator(const XprType& mat) : Base(mat) {}
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
struct evaluator<Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
    : evaluator<SparseCompressedBase<Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>> {
  using Base =
      evaluator<SparseCompressedBase<Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>>>;
  using XprType = Ref<const SparseMatrix<MatScalar, MatOptions, MatIndex>, Options, StrideType>;
  evaluator() = default;
  explicit evaluator(const XprType& mat) : Base(mat) {}
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
struct evaluator<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
    : evaluator<SparseCompressedBase<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>> {
  using Base = evaluator<SparseCompressedBase<Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>>;
  using XprType = Ref<SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>;
  evaluator() = default;
  explicit evaluator(const XprType& mat) : Base(mat) {}
};

template <typename MatScalar, int MatOptions, typename MatIndex, int Options, typename StrideType>
struct evaluator<Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>
    : evaluator<SparseCompressedBase<Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>> {
  using Base =
      evaluator<SparseCompressedBase<Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>>>;
  using XprType = Ref<const SparseVector<MatScalar, MatOptions, MatIndex>, Options, StrideType>;
  evaluator() = default;
  explicit evaluator(const XprType& mat) : Base(mat) {}
};

}  // namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SPARSE_REF_H
