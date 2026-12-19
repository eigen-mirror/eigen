// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_CONSERVATIVESPARSESPARSEPRODUCT_H
#define EIGEN_CONSERVATIVESPARSESPARSEPRODUCT_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

// The outer index and inner sizes of an expression with compressed access, null without it. A SparseVector has
// compressed access and no outer index: vectorSize() is then the size of its one inner vector, and -1 otherwise. Only
// a vector type lacks the outer index; testing that at compile time also keeps GCC from warning that nonZeros() of a
// matrix would read a null outer index.
template <typename Xpr, bool = has_compressed_access<Xpr>::value>
struct sparse_outer_pointers {
  using StorageIndex = typename Xpr::StorageIndex;
  static const StorageIndex* outer(const Xpr&) { return nullptr; }
  static const StorageIndex* innerNonZeros(const Xpr&) { return nullptr; }
  static Index vectorSize(const Xpr&) { return -1; }
};
template <typename Xpr>
struct sparse_outer_pointers<Xpr, true> {
  using StorageIndex = typename Xpr::StorageIndex;
  static const StorageIndex* outer(const Xpr& xpr) { return xpr.outerIndexPtr(); }
  static const StorageIndex* innerNonZeros(const Xpr& xpr) { return xpr.innerNonZeroPtr(); }
  static Index vectorSize(const Xpr& xpr) {
    return Xpr::IsVectorAtCompileTime && xpr.outerIndexPtr() == nullptr && xpr.outerSize() == 1 ? xpr.nonZeros() : -1;
  }
};

// The size and the index range of each inner vector of the lhs of a product, in arrays the caller owns. A size is
// read from the outer index, or from a SparseVector, without a scan; only the direct and appended vectors ask for a
// range. A vector is scanned when first needed, so that few rhs entries do not cost a pass over the lhs, unless
// scanAll: the first need then scans all of them in storage order, which beats first uses in rhs order.
template <typename Lhs, typename StorageIndex>
class sparse_product_lhs_stats {
  using LhsIterator = typename evaluator<Lhs>::InnerIterator;
  using Pointers = sparse_outer_pointers<Lhs>;

 public:
  // known has outerSize entries, or none if scanAll.
  sparse_product_lhs_stats(const Lhs& lhs, const evaluator<Lhs>& lhsEval, bool scanAll, Index* count, StorageIndex* lo,
                           StorageIndex* hi, bool* known)
      : m_lhsEval(lhsEval),
        m_outer(Pointers::outer(lhs)),
        m_innerNonZeros(Pointers::innerNonZeros(lhs)),
        m_vectorSize(Pointers::vectorSize(lhs)),
        m_outerSize(lhs.outerSize()),
        m_scanAll(scanAll),
        m_count(count),
        m_lo(lo),
        m_hi(hi),
        m_known(known) {
    if (!scanAll) std::fill_n(known, m_outerSize, false);
  }

  EIGEN_ALWAYS_INLINE Index count(Index k) {
    if (m_outer != nullptr)
      return m_innerNonZeros != nullptr ? Index(m_innerNonZeros[k]) : Index(m_outer[k + 1]) - Index(m_outer[k]);
    if (m_vectorSize >= 0) return m_vectorSize;
    scan(k);
    return m_count[k];
  }

  // Widens [lo, hi] to hold the indices of vector k.
  EIGEN_ALWAYS_INLINE void range(Index k, StorageIndex& lo, StorageIndex& hi) {
    scan(k);
    // An empty vector has lo = highest() and hi = 0, which change nothing.
    lo = numext::mini(lo, m_lo[k]);
    hi = numext::maxi(hi, m_hi[k]);
  }

 private:
  EIGEN_ALWAYS_INLINE void scan(Index k) {
    if (m_allKnown || (!m_scanAll && m_known[k])) return;
    scanMissing(k);
  }
  EIGEN_DONT_INLINE void scanMissing(Index k) {
    Index begin = m_scanAll ? 0 : k, end = m_scanAll ? m_outerSize : k + 1;
    for (Index v = begin; v < end; ++v) {
      Index count = 0;
      StorageIndex lo = NumTraits<StorageIndex>::highest(), hi = 0;
      for (LhsIterator lhsIt(m_lhsEval, v); lhsIt; ++lhsIt, ++count) {
        lo = numext::mini(lo, StorageIndex(lhsIt.index()));
        hi = numext::maxi(hi, StorageIndex(lhsIt.index()));
      }
      m_count[v] = count;
      m_lo[v] = lo;
      m_hi[v] = hi;
    }
    if (m_scanAll)
      m_allKnown = true;
    else
      m_known[k] = true;
  }

  const evaluator<Lhs>& m_lhsEval;
  const typename Pointers::StorageIndex* m_outer;
  const typename Pointers::StorageIndex* m_innerNonZeros;
  Index m_vectorSize;
  Index m_outerSize;
  bool m_scanAll;
  bool m_allKnown = false;
  Index* m_count;
  StorageIndex* m_lo;
  StorageIndex* m_hi;
  bool* m_known;
};

// The factor s(y) that a product applies to each rhs value y: y or -y. x * (-y) = -(x * y) exactly, so the terms of a
// negated product sum to the negated sum, up to the sign of a zero.
struct sparse_product_unscaled {
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE Scalar operator()(const Scalar& y) const {
    return y;
  }
};
struct sparse_product_negated {
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE Scalar operator()(const Scalar& y) const {
    return -y;
  }
};

// How an addend takes the product: fused into the sums, as one more term after those of the product, so that an
// entry is p + c, or merged with the finished vector of the product as dst + s(p) merges it, so that an entry is
// combine(c, post(p)), and combine(c, 0) or combine(0, post(p)) where only one of the two holds the index.
struct sparse_product_fused {
  static constexpr bool kMerged = false;
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE void addSum(Scalar& value, const Scalar& sum) const {
    value = sum + value;
  }
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE void addNone(Scalar&) const {}
};
template <typename Post, bool Subtract>
struct sparse_product_merged : private Post {
  static constexpr bool kMerged = true;
  explicit sparse_product_merged(const Post& post = Post()) : Post(post) {}
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE Scalar post(const Scalar& p) const {
    return static_cast<const Post&>(*this)(p);
  }
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE Scalar combine(const Scalar& c, const Scalar& p) const {
    return combine(c, p, bool_constant<Subtract>());
  }
  // In place, for an entry that a term reached, and one that none reached.
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE void addSum(Scalar& value, const Scalar& sum) const {
    value = combine(value, post(sum));
  }
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE void addNone(Scalar& value) const {
    value = combine(value, Scalar(0));
  }

 private:
  // The functors of dst + product and dst - product, which also reject a boolean difference at compile time.
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE static Scalar combine(const Scalar& c, const Scalar& p, std::false_type) {
    return scalar_sum_op<Scalar, Scalar>()(c, p);
  }
  template <typename Scalar>
  EIGEN_ALWAYS_INLINE static Scalar combine(const Scalar& c, const Scalar& p, std::true_type) {
    return scalar_difference_op<Scalar, Scalar>()(c, p);
  }
};

// alpha * p, or p * alpha with OnRight, as alpha * (lhs * rhs) and (lhs * rhs) * alpha scale a finished sum p.
template <typename Scalar, bool OnRight>
struct sparse_product_post_scaled {
  EIGEN_ALWAYS_INLINE Scalar operator()(const Scalar& p) const {
    return OnRight ? Scalar(p * alpha) : Scalar(alpha * p);
  }
  Scalar alpha;
};

// The terms lhs(:, k) * s(rhs(k, j)) of vector j of a product, for sparse_accumulator. The members are always inlined:
// left to itself, GCC 14 called the constructor of Term once per term in a unit with several products, which cost
// 15-45% on vectors of one or two terms. s is a base, which takes no space when it is empty, as for a plain product.
template <typename Lhs, typename Rhs, typename ResScalar, typename StorageIndex, bool ReverseProduct,
          typename Scale = sparse_product_unscaled>
class sparse_product_terms : private Scale {
  using LhsEvaluator = evaluator<Lhs>;
  using RhsEvaluator = evaluator<Rhs>;
  using LhsIterator = typename LhsEvaluator::InnerIterator;
  using RhsIterator = typename RhsEvaluator::InnerIterator;
  using LhsScalar = typename remove_all_t<Lhs>::Scalar;
  using RhsScalar = typename remove_all_t<Rhs>::Scalar;
  using Product = sparse_scalar_product_op<LhsScalar, RhsScalar, ReverseProduct>;

 public:
  class Term {
   public:
    EIGEN_ALWAYS_INLINE Term(const LhsEvaluator& lhsEval, const RhsIterator& rhsIt, const Scale& scale)
        : m_it(lhsEval, Index(rhsIt.index())), m_y(scale(rhsIt.value())) {}
    EIGEN_ALWAYS_INLINE explicit operator bool() const { return bool(m_it); }
    EIGEN_ALWAYS_INLINE Term& operator++() {
      ++m_it;
      return *this;
    }
    EIGEN_ALWAYS_INLINE StorageIndex index() const { return StorageIndex(m_it.index()); }
    EIGEN_ALWAYS_INLINE void assignTo(ResScalar& value) const {
      using Result = integer_result_t<ResScalar, decltype(Product()(m_it.value(), m_y))>;
      value = static_cast<Result>(Product()(m_it.value(), m_y));
    }
    EIGEN_ALWAYS_INLINE void addTo(ResScalar& value) const { Product().accumulate(value, m_it.value(), m_y); }

   private:
    LhsIterator m_it;
    RhsScalar m_y;
  };

  using LhsStats = sparse_product_lhs_stats<Lhs, StorageIndex>;

  sparse_product_terms(const LhsEvaluator& lhsEval, const RhsEvaluator& rhsEval, Index j, Index terms, Index entries,
                       LhsStats& lhsStats, const Scale& scale)
      : Scale(scale),
        m_lhsEval(lhsEval),
        m_rhsEval(rhsEval),
        m_j(j),
        m_terms(terms),
        m_entries(entries),
        m_lhsStats(lhsStats) {}

  Index count() const { return m_terms; }
  Index maxEntries() const { return m_entries; }
  void range(StorageIndex& lo, StorageIndex& hi) const {
    for (RhsIterator rhsIt(m_rhsEval, m_j); rhsIt; ++rhsIt) m_lhsStats.range(Index(rhsIt.index()), lo, hi);
  }
  void termRanges(StorageIndex* lo, StorageIndex* hi) const {
    Index t = 0;
    for (RhsIterator rhsIt(m_rhsEval, m_j); rhsIt; ++rhsIt, ++t) {
      lo[t] = NumTraits<StorageIndex>::highest();
      hi[t] = 0;
      m_lhsStats.range(Index(rhsIt.index()), lo[t], hi[t]);
    }
  }
  EIGEN_ALWAYS_INLINE Term term(Index t) const {
    RhsIterator rhsIt(m_rhsEval, m_j);
    for (; t > 0; --t) ++rhsIt;
    return Term(m_lhsEval, rhsIt, scale());
  }
  template <typename Func>
  EIGEN_ALWAYS_INLINE void forEachTerm(const Func& func) const {
    for (RhsIterator rhsIt(m_rhsEval, m_j); rhsIt; ++rhsIt) func(Term(m_lhsEval, rhsIt, scale()));
  }

 private:
  EIGEN_ALWAYS_INLINE const Scale& scale() const { return *this; }

  const LhsEvaluator& m_lhsEval;
  const RhsEvaluator& m_rhsEval;
  Index m_j, m_terms, m_entries;
  LhsStats& m_lhsStats;
};

// No addend: res = lhs * rhs.
struct sparse_product_no_addend {
  static constexpr bool kEmpty = true;
  using Scale = sparse_product_unscaled;
  Scale scale() const { return Scale(); }
  constexpr Index nonZerosEstimate() const { return 0; }
  template <typename Accumulator, typename Terms, typename Keep>
  EIGEN_ALWAYS_INLINE void append(Accumulator& acc, const Terms& terms, Index, const Keep& keep) const {
    acc.appendInline(terms, keep);
  }
  template <bool ReverseProduct, typename Lhs, typename Rhs>
  constexpr Index addInPlace(const Lhs&, const evaluator<Lhs>&, const Rhs&, const evaluator<Rhs>&) const {
    return -1;
  }
  template <typename Accumulator, typename StorageIndex, typename Keep>
  void appendAlone(Accumulator&, StorageIndex*, Index, const Keep&) const {}
};

// Whether the addend dst can take a product into its own values: a SparseMatrix, whose values are not shared.
template <typename Dst>
struct sparse_product_adds_in_place : std::false_type {};
template <typename Scalar, int Options, typename StorageIndex>
struct sparse_product_adds_in_place<SparseMatrix<Scalar, Options, StorageIndex>> : std::true_type {};

// The sums of the terms at the entries of one vector of dst, for sparse_product_addend::addInPlace(). Each starts as
// the identity of the scalar's addition, so that a term at an entry is added the same way whether or not it is the
// first: -0 for a floating-point type (x + -0 = x for every x, where +0 would turn a sum of -0 into +0), 0 for an
// integer, and their std::complex. For any other scalar, whose zero may not be such an identity or constructible, a
// flag marks the entries that a term reached, and the first term is assigned. A merged addend also takes the flags:
// it combines an entry that no term reached with 0, as dst + s(lhs * rhs) does, not with an identity.
template <typename Scalar, typename Real = typename NumTraits<Scalar>::Real>
struct sparse_sum_has_identity
    : bool_constant<is_arithmetic<Scalar>::value ||
                    (is_arithmetic<Real>::value && std::is_same<Scalar, std::complex<Real>>::value)> {};

template <typename Scalar, bool = sparse_sum_has_identity<Scalar>::value>
class sparse_in_place_sums {
 public:
  static constexpr bool kFlags = false;
  sparse_in_place_sums(Scalar* sums, bool*) : m_sums(sums) {}
  void start(Index n) { std::fill_n(m_sums, n, identity(bool_constant<NumTraits<Scalar>::IsInteger>())); }
  template <typename Product, typename LhsScalar, typename RhsScalar>
  EIGEN_ALWAYS_INLINE void add(Index q, const LhsScalar& x, const RhsScalar& y) {
    Product().accumulate(m_sums[q], x, y);
  }
  template <typename Merge>
  void addTo(Index q, Scalar& value, const Merge& merge) const {
    merge.addSum(value, m_sums[q]);
  }
  void store(Scalar*, Index) const {}

 private:
  static Scalar identity(std::true_type) { return Scalar(0); }
  static Scalar identity(std::false_type) { return -Scalar(0); }
  Scalar* m_sums;
};

template <typename Scalar>
class sparse_in_place_sums<Scalar, false> {
 public:
  static constexpr bool kFlags = true;
  sparse_in_place_sums(Scalar* sums, bool* added) : m_sums(sums), m_added(added) {}
  void start(Index n) { std::fill_n(m_added, n, false); }
  template <typename Product, typename LhsScalar, typename RhsScalar>
  EIGEN_ALWAYS_INLINE void add(Index q, const LhsScalar& x, const RhsScalar& y) {
    if (m_added[q]) {
      Product().accumulate(m_sums[q], x, y);
    } else {
      m_sums[q] = Product()(x, y);
      m_added[q] = true;
    }
  }
  // For a scalar that is not arithmetic, whose + may throw, the new values of a vector go into the sums, and store()
  // moves them into dst once all are computed, so that a throw leaves the vector of dst as it was.
  template <typename Merge>
  void addTo(Index q, Scalar& value, const Merge& merge) const {
    EIGEN_IF_CONSTEXPR (kStaged) {
      Scalar result = value;
      combine(q, result, merge);
      m_sums[q] = std::move(result);
    } else {
      combine(q, value, merge);
    }
  }
  void store(Scalar* values, Index n) const {
    EIGEN_IF_CONSTEXPR (kStaged) std::move(m_sums, m_sums + n, values);
  }

 private:
  static constexpr bool kStaged = !sparse_sum_has_identity<Scalar>::value;
  template <typename Merge>
  void combine(Index q, Scalar& value, const Merge& merge) const {
    if (m_added[q])
      merge.addSum(value, m_sums[q]);
    else
      merge.addNone(value);
  }

  Scalar* m_sums;
  bool* m_added;
};

// Whether xpr may read the values in [begin, end): it does if it holds compressed values that overlap them, as a Block,
// Map or Ref of the matrix that owns them does, and may if it has no compressed access, whose operands are not
// inspected.
template <typename Xpr, typename Scalar>
bool sparse_may_read_values(const Xpr& xpr, const Scalar* begin, const Scalar* end) {
  return sparse_may_read_values(xpr, begin, end, has_compressed_access<Xpr>());
}
template <typename Xpr, typename Scalar>
bool sparse_may_read_values(const Xpr&, const Scalar*, const Scalar*, std::false_type) {
  return true;
}
template <typename Xpr, typename Scalar>
bool sparse_may_read_values(const Xpr& xpr, const Scalar* begin, const Scalar* end, std::true_type) {
  if (!std::is_same<typename Xpr::Scalar, Scalar>::value) return false;
  const typename Xpr::StorageIndex* outer = xpr.outerIndexPtr();
  // The values of a Block start at those of its matrix, and its outer index reaches its last stored entry.
  Index size = outer != nullptr ? Index(outer[xpr.outerSize()]) : xpr.nonZeros();
  const Scalar* values = reinterpret_cast<const Scalar*>(xpr.valuePtr());
  std::less<const Scalar*> less;
  return size > 0 && less(values, end) && less(begin, values + size);
}

// The inner vectors of dst as the addend of res = dst + s(lhs * rhs), fused or merged as Merge says, which the kernel
// builds in the storage order of dst. res must not share storage with dst, which is read while res is written. A
// merged addend takes the product after the entries that keep rejects are pruned, so res keeps every entry of dst; the
// vectors of dst must then have increasing indices. PruneProduct, which needs a merged addend, also keeps dst from
// taking the product in place.
template <typename Dst, typename Scale_, typename Merge = sparse_product_fused, bool PruneProduct = false>
class sparse_product_addend {
  EIGEN_STATIC_ASSERT(Merge::kMerged || !PruneProduct, YOU_MADE_A_PROGRAMMING_MISTAKE)
  using DstEvaluator = evaluator<Dst>;
  using DstIterator = typename DstEvaluator::InnerIterator;
  using Pointers = sparse_outer_pointers<Dst>;
  using StorageIndex = typename Dst::StorageIndex;

 public:
  static constexpr bool kEmpty = false;
  using Scale = Scale_;

  class Vector {
   public:
    class Term {
     public:
      EIGEN_ALWAYS_INLINE explicit Term(const DstIterator& it) : m_it(it) {}
      EIGEN_ALWAYS_INLINE explicit operator bool() const { return bool(m_it); }
      EIGEN_ALWAYS_INLINE Term& operator++() {
        ++m_it;
        return *this;
      }
      EIGEN_ALWAYS_INLINE StorageIndex index() const { return StorageIndex(m_it.index()); }
      template <typename Scalar>
      EIGEN_ALWAYS_INLINE void assignTo(Scalar& value) const {
        value = m_it.value();
      }
      template <typename Scalar>
      EIGEN_ALWAYS_INLINE void addTo(Scalar& value) const {
        sparse_add_assign(value, m_it.value());
      }
      EIGEN_ALWAYS_INLINE typename Dst::Scalar value() const { return m_it.value(); }

     private:
      DstIterator m_it;
    };

    EIGEN_ALWAYS_INLINE Vector(const DstEvaluator& dstEval, Index j, Index entries)
        : m_dstEval(dstEval), m_j(j), m_entries(entries) {}
    EIGEN_ALWAYS_INLINE Index entries() const { return m_entries; }
    // The vector need not be sorted, so its range takes a scan.
    template <typename ResStorageIndex>
    void range(ResStorageIndex& lo, ResStorageIndex& hi) const {
      for (DstIterator it(m_dstEval, m_j); it; ++it) {
        lo = numext::mini(lo, ResStorageIndex(it.index()));
        hi = numext::maxi(hi, ResStorageIndex(it.index()));
      }
    }
    EIGEN_ALWAYS_INLINE Term term() const { return Term(DstIterator(m_dstEval, m_j)); }

   private:
    const DstEvaluator& m_dstEval;
    Index m_j, m_entries;
  };

  sparse_product_addend(Dst& dst, const Scale& scale, const Merge& merge = Merge())
      : m_dst(dst),
        m_dstEval(dst),
        m_outer(Pointers::outer(dst)),
        m_innerNonZeros(Pointers::innerNonZeros(dst)),
        m_vectorSize(Pointers::vectorSize(dst)),
        m_scale(scale),
        m_merge(merge) {}

  const Scale& scale() const { return m_scale; }
  Index nonZerosEstimate() const { return m_dstEval.nonZerosEstimate(); }

  template <typename Accumulator, typename Terms, typename Keep>
  EIGEN_ALWAYS_INLINE void append(Accumulator& acc, const Terms& terms, Index j, const Keep& keep) const {
    append(acc, terms, j, keep, bool_constant<Merge::kMerged>());
  }
  // Appends the first count vectors of dst unchanged, which addInPlace() has already added to, and sets their starts
  // in outer. Not inlined: inlined, it would enlarge the kernel past inlining the accumulator's main path.
  template <typename Accumulator, typename ResStorageIndex, typename Keep>
  EIGEN_DONT_INLINE void appendAlone(Accumulator& acc, ResStorageIndex* outer, Index count, const Keep& keep) const {
    for (Index j = 0; j < count; ++j) {
      outer[j] = convert_index<ResStorageIndex>(acc.size());
      acc.append(sparse_no_terms<StorageIndex>(), Vector(m_dstEval, j, entries(j)), keep);
    }
  }

  // Adds s(lhs * rhs) to the values of dst, one vector after the other, while the vector of the product lies in the
  // pattern of the vector of dst, and returns how many vectors it added: all of them, or those before the first that
  // would gain an entry, which it leaves unchanged. Returns -1, adding none, if dst is not a compressed SparseMatrix
  // with at least innerSize() entries, or an operand may read its values. A vector of dst must have sorted indices, as
  // a vector of res has. An entry is computed from (sum of the terms in order) and c as in res, so without FMA
  // contraction it does not depend on where its vector was added.
  template <bool ReverseProduct, typename Lhs, typename Rhs>
  Index addInPlace(const Lhs& lhs, const evaluator<Lhs>& lhsEval, const Rhs& rhs, const evaluator<Rhs>& rhsEval) const {
    using AddsInPlace = bool_constant<!PruneProduct && sparse_product_adds_in_place<Dst>::value>;
    return addInPlace<ReverseProduct>(lhs, lhsEval, rhs, rhsEval, AddsInPlace());
  }

 private:
  template <typename Accumulator, typename Terms, typename Keep>
  EIGEN_ALWAYS_INLINE void append(Accumulator& acc, const Terms& terms, Index j, const Keep& keep,
                                  std::false_type) const {
    acc.append(terms, Vector(m_dstEval, j, entries(j)), keep);
  }
  template <typename Accumulator, typename Terms, typename Keep>
  EIGEN_ALWAYS_INLINE void append(Accumulator& acc, const Terms& terms, Index j, const Keep& keep,
                                  std::true_type) const {
    acc.appendThenAdd(terms, Vector(m_dstEval, j, entries(j)), keep, m_merge);
  }

  template <bool ReverseProduct, typename Lhs, typename Rhs>
  Index addInPlace(const Lhs&, const evaluator<Lhs>&, const Rhs&, const evaluator<Rhs>&, std::false_type) const {
    return -1;
  }
  template <bool ReverseProduct, typename Lhs, typename Rhs>
  Index addInPlace(const Lhs& lhs, const evaluator<Lhs>& lhsEval, const Rhs& rhs, const evaluator<Rhs>& rhsEval,
                   std::true_type) const {
    using Scalar = typename Dst::Scalar;
    using LhsScalar = typename remove_all_t<Lhs>::Scalar;
    using RhsScalar = typename remove_all_t<Rhs>::Scalar;
    using Product = sparse_scalar_product_op<LhsScalar, RhsScalar, ReverseProduct>;
    using LhsIterator = typename evaluator<Lhs>::InnerIterator;
    using RhsIterator = typename evaluator<Rhs>::InnerIterator;
    if (!m_dst.isCompressed()) return -1;
    const StorageIndex* outer = m_dst.outerIndexPtr();
    const StorageIndex* inner = m_dst.innerIndexPtr();
    Scalar* values = m_dst.valuePtr();
    Index outerSize = m_dst.outerSize();
    // The marker below takes innerSize() entries: no more than dst holds, which res would copy.
    if (Index(outer[outerSize]) < m_dst.innerSize()) return -1;
    if (sparse_may_read_values(lhs, values, values + outer[outerSize]) ||
        sparse_may_read_values(rhs, values, values + outer[outerSize]))
      return -1;
    std::size_t widest = 0;
    for (Index j = 0; j < outerSize; ++j)
      widest = numext::maxi(widest, static_cast<std::size_t>(outer[j + 1] - outer[j]));
    // position[i] is the entry of inner index i in the current vector, or -1; each vector clears its own marks.
    const auto innerSize = static_cast<std::size_t>(m_dst.innerSize());
    ei_declare_aligned_stack_constructed_variable(StorageIndex, position, innerSize, 0);
    std::fill_n(position, innerSize, StorageIndex(-1));
    using Sums = sparse_in_place_sums<Scalar, sparse_sum_has_identity<Scalar>::value && !Merge::kMerged>;
    ei_declare_aligned_stack_constructed_variable(Scalar, sumBuffer, widest, 0);
    ei_declare_aligned_stack_constructed_variable(bool, added, Sums::kFlags ? widest : 0, 0);
    Sums sums(sumBuffer, added);
    for (Index j = 0; j < outerSize; ++j) {
      const Index begin = convert_index<Index>(outer[j]), end = convert_index<Index>(outer[j + 1]);
      for (Index p = begin; p < end; ++p) {
        if (p > begin && inner[p - 1] >= inner[p]) return j;
        position[inner[p]] = StorageIndex(p - begin);
      }
      sums.start(end - begin);
      for (RhsIterator rhsIt(rhsEval, j); rhsIt; ++rhsIt) {
        RhsScalar y = m_scale(rhsIt.value());
        for (LhsIterator lhsIt(lhsEval, convert_index<Index>(rhsIt.index())); lhsIt; ++lhsIt) {
          const Index q = convert_index<Index>(position[lhsIt.index()]);
          if (q < 0) return j;
          sums.template add<Product>(q, lhsIt.value(), y);
        }
      }
      for (Index p = begin; p < end; ++p) {
        sums.addTo(p - begin, values[p], m_merge);
        position[inner[p]] = StorageIndex(-1);
      }
      sums.store(values + begin, end - begin);
    }
    return outerSize;
  }

  Index entries(Index j) const {
    if (m_outer != nullptr)
      return m_innerNonZeros != nullptr ? Index(m_innerNonZeros[j]) : Index(m_outer[j + 1]) - Index(m_outer[j]);
    if (m_vectorSize >= 0) return m_vectorSize;
    Index count = 0;
    for (DstIterator it(m_dstEval, j); it; ++it) ++count;
    return count;
  }

  Dst& m_dst;
  DstEvaluator m_dstEval;
  const typename Pointers::StorageIndex* m_outer;
  const typename Pointers::StorageIndex* m_innerNonZeros;
  Index m_vectorSize;
  Scale m_scale;
  Merge m_merge;
};

// An entry of lhs * rhs has the inner index of an entry of lhs. Where StorageIndex cannot hold every inner index of
// lhs, throws std::bad_alloc if a vector of lhs that a term reads holds one beyond its range. The check is structural:
// such an entry throws even if keep would reject the product entry.
template <typename StorageIndex, typename Lhs, typename Rhs>
void check_sparse_product_inner_indices(const Lhs& lhs, const evaluator<Lhs>& lhsEval, const evaluator<Rhs>& rhsEval,
                                        Index cols) {
  const Index maxStored = sparse_max_stored_entries<StorageIndex>();
  if (lhs.innerSize() - 1 <= maxStored) return;
  Matrix<uint8_t, Dynamic, 1> read = Matrix<uint8_t, Dynamic, 1>::Zero(lhs.outerSize());
  for (Index j = 0; j < cols; ++j)
    for (typename evaluator<Rhs>::InnerIterator it(rhsEval, j); it; ++it) read[convert_index<Index>(it.index())] = 1;
  for (Index k = 0; k < lhs.outerSize(); ++k) {
    if (!read[k]) continue;
    for (typename evaluator<Lhs>::InnerIterator it(lhsEval, k); it; ++it)
      if (Index(it.index()) > maxStored) throw_std_bad_alloc();
  }
}

// Computes res = addend + s(lhs * rhs) with sorted inner vectors and no transpose, without the entries that keep
// rejects. A sparse_accumulator builds each vector of res in res's own storage, which ends with no spare capacity.
// With sortInner false, some vectors of res may be unsorted: res is then fit only for a change of storage order, which
// sorts them. Returns false, leaving res unset, if the addend took the whole product into its own values.
template <typename Lhs, typename Rhs, typename ResultType, bool ReverseProduct = false,
          typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
static bool conservative_sparse_sparse_product_sorted_impl(const Lhs& lhs, const Rhs& rhs, ResultType& res,
                                                           const Keep& keep = Keep(), bool sortInner = true,
                                                           const Addend& addend = Addend()) {
  using ResScalar = typename remove_all_t<ResultType>::Scalar;
  using StorageIndex = typename remove_all_t<ResultType>::StorageIndex;
  using RhsIterator = typename evaluator<Rhs>::InnerIterator;
  using Terms = sparse_product_terms<Lhs, Rhs, ResScalar, StorageIndex, ReverseProduct, typename Addend::Scale>;

  // make sure to call innerSize/outerSize since we fake the storage order.
  Index rows = lhs.innerSize();
  Index cols = rhs.outerSize();
  Index mid = lhs.outerSize();
  eigen_assert(mid == rhs.innerSize());

  evaluator<Lhs> lhsEval(lhs);
  evaluator<Rhs> rhsEval(rhs);
  check_sparse_product_inner_indices<StorageIndex>(lhs, lhsEval, rhsEval, cols);
  // The vectors before inPlace are final in the addend, which res copies.
  Index inPlace = addend.template addInPlace<ReverseProduct>(lhs, lhsEval, rhs, rhsEval);
  if (inPlace == cols) return false;

  ei_declare_aligned_stack_constructed_variable(Index, lhsCount, mid, 0);
  ei_declare_aligned_stack_constructed_variable(StorageIndex, lhsLo, mid, 0);
  ei_declare_aligned_stack_constructed_variable(StorageIndex, lhsHi, mid, 0);
  // With an rhs entry per lhs vector or more, a need for the lhs statistics is a need for all of them.
  const bool scanAll = rhsEval.nonZerosEstimate() >= mid;
  ei_declare_aligned_stack_constructed_variable(bool, lhsKnown, scanAll ? 0 : mid, 0);
  sparse_product_lhs_stats<Lhs, StorageIndex> lhsStats(lhs, lhsEval, scanAll, lhsCount, lhsLo, lhsHi, lhsKnown);

  res.setZero();
  res.data().reserve(lhsEval.nonZerosEstimate() + rhsEval.nonZerosEstimate() + addend.nonZerosEstimate());
  StorageIndex* outer = res.outerIndexPtr();
  sparse_accumulator<ResScalar, StorageIndex> acc(rows, res.data(), sortInner);
  const typename Addend::Scale& scale = addend.scale();
  if (inPlace > 0) addend.appendAlone(acc, outer, inPlace, keep);
  for (Index j = numext::maxi(inPlace, Index(0)); j < cols; ++j) {
    outer[j] = convert_index<StorageIndex>(acc.size());
    Index entries = 0, terms = 0;
    for (RhsIterator rhsIt(rhsEval, j); rhsIt; ++rhsIt, ++terms) entries += lhsStats.count(Index(rhsIt.index()));
    addend.append(acc, Terms(lhsEval, rhsEval, j, terms, entries, lhsStats, scale), j, keep);
  }
  outer[cols] = convert_index<StorageIndex>(acc.size());
  acc.finish();
  return true;
}

template <typename Lhs, typename Rhs, typename ResultType,
          int LhsStorageOrder = (traits<Lhs>::Flags & RowMajorBit) ? RowMajor : ColMajor,
          int RhsStorageOrder = (traits<Rhs>::Flags & RowMajorBit) ? RowMajor : ColMajor,
          int ResStorageOrder = (traits<ResultType>::Flags & RowMajorBit) ? RowMajor : ColMajor>
struct conservative_sparse_sparse_product_selector;

// The kernel yields sorted vectors in the storage order of its operands, so each selector below converts the operands
// that lack the storage order of the result. Where both lack it, the selector can instead run the kernel in the
// storage order of the operands and convert the result. A change of storage order is a counting transpose, which
// sorts the vectors it builds, so that kernel leaves its marked vectors unsorted.
//
// For the kernel run on (K, T), which sums one term per entry (k, j) of T, the term being vector k of K, converting
// the result beat converting the operands when
//
//   flops < 3 (nnz(K) + nnz(T)),   flops = sum over entries (k, j) of T of nnz(K_k).
//
// nnz(C) <= flops, and converting C costs about as much per entry as converting K and T, while the unsorted kernel
// saves the sort of the vectors of C, so C may have more entries than K and T. flops is counted only up to its bound.
// The rule cannot see how scattered the vectors of C are, which decides the cost of converting C on a machine with a
// small cache: there, the crossover is nearer flops = nnz(K) + nnz(T).
template <typename K, typename T>
bool sparse_product_converts_result(const K& kernelLhs, const T& kernelRhs) {
  using StorageIndex = typename K::StorageIndex;
  using TIterator = typename evaluator<T>::InnerIterator;
  evaluator<K> kEval(kernelLhs);
  evaluator<T> tEval(kernelRhs);
  // Only count() is read, and it scans, needing the arrays, only without an outer index or a vector size.
  using Pointers = sparse_outer_pointers<K>;
  const bool scans = Pointers::outer(kernelLhs) == nullptr && Pointers::vectorSize(kernelLhs) < 0;
  const Index outer = scans ? kernelLhs.outerSize() : 0;
  ei_declare_aligned_stack_constructed_variable(Index, count, outer, 0);
  ei_declare_aligned_stack_constructed_variable(StorageIndex, lo, outer, 0);
  ei_declare_aligned_stack_constructed_variable(StorageIndex, hi, outer, 0);
  ei_declare_aligned_stack_constructed_variable(bool, known, outer, 0);
  // scanAll leaves known untouched; without a scan it is never set.
  sparse_product_lhs_stats<K, StorageIndex> kStats(kernelLhs, kEval, !scans, count, lo, hi, known);
  const Index bound = 3 * (kEval.nonZerosEstimate() + tEval.nonZerosEstimate());
  Index flops = 0;
  for (Index j = 0; j < kernelRhs.outerSize(); ++j)
    for (TIterator tIt(tEval, j); tIt; ++tIt) {
      flops += kStats.count(Index(tIt.index()));
      if (flops >= bound) return false;
    }
  return true;
}

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, ColMajor, ColMajor, ColMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using ColMajorRes = typename sparse_product_with_storage_order<ResultType, ColMajor>::type;
    ColMajorRes resCol(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<Lhs, Rhs, ColMajorRes>(lhs, rhs, resCol, keep, true,
                                                                                        addend))
      res = resCol.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, RowMajor, ColMajor, ColMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using ColMajorLhs = typename sparse_product_with_storage_order<Lhs, ColMajor>::type;
    ColMajorLhs lhsCol = lhs;
    using ColMajorRes = typename sparse_product_with_storage_order<ResultType, ColMajor>::type;
    ColMajorRes resCol(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<ColMajorLhs, Rhs, ColMajorRes>(lhsCol, rhs, resCol,
                                                                                                keep, true, addend))
      res = resCol.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, ColMajor, RowMajor, ColMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using ColMajorRhs = typename sparse_product_with_storage_order<Rhs, ColMajor>::type;
    ColMajorRhs rhsCol = rhs;
    using ColMajorRes = typename sparse_product_with_storage_order<ResultType, ColMajor>::type;
    ColMajorRes resCol(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<Lhs, ColMajorRhs, ColMajorRes>(lhs, rhsCol, resCol,
                                                                                                keep, true, addend))
      res = resCol.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, RowMajor, RowMajor, ColMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    if (Addend::kEmpty && sparse_product_converts_result(rhs, lhs)) {
      using RowMajorRes = typename sparse_product_with_storage_order<ResultType, RowMajor>::type;
      RowMajorRes resRow(lhs.rows(), rhs.cols());
      internal::conservative_sparse_sparse_product_sorted_impl<Rhs, Lhs, RowMajorRes, true>(rhs, lhs, resRow, keep,
                                                                                            false);
      res = resRow;
      return;
    }
    using ColMajorLhs = typename sparse_product_with_storage_order<Lhs, ColMajor>::type;
    ColMajorLhs lhsCol = lhs;
    using ColMajorRhs = typename sparse_product_with_storage_order<Rhs, ColMajor>::type;
    ColMajorRhs rhsCol = rhs;
    using ColMajorRes = typename sparse_product_with_storage_order<ResultType, ColMajor>::type;
    ColMajorRes resCol(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<ColMajorLhs, ColMajorRhs, ColMajorRes>(
            lhsCol, rhsCol, resCol, keep, true, addend))
      res = resCol.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, ColMajor, ColMajor, RowMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    if (Addend::kEmpty && sparse_product_converts_result(lhs, rhs)) {
      using ColMajorRes = typename sparse_product_with_storage_order<ResultType, ColMajor>::type;
      ColMajorRes resCol(lhs.rows(), rhs.cols());
      internal::conservative_sparse_sparse_product_sorted_impl<Lhs, Rhs, ColMajorRes>(lhs, rhs, resCol, keep, false);
      res = resCol;
      return;
    }
    using RowMajorLhs = typename sparse_product_with_storage_order<Lhs, RowMajor>::type;
    RowMajorLhs lhsRow = lhs;
    using RowMajorRhs = typename sparse_product_with_storage_order<Rhs, RowMajor>::type;
    RowMajorRhs rhsRow = rhs;
    using RowMajorRes = typename sparse_product_with_storage_order<ResultType, RowMajor>::type;
    RowMajorRes resRow(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<RowMajorRhs, RowMajorLhs, RowMajorRes, true>(
            rhsRow, lhsRow, resRow, keep, true, addend))
      res = resRow.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, RowMajor, ColMajor, RowMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using RowMajorRhs = typename sparse_product_with_storage_order<Rhs, RowMajor>::type;
    RowMajorRhs rhsRow = rhs;
    using RowMajorRes = typename sparse_product_with_storage_order<ResultType, RowMajor>::type;
    RowMajorRes resRow(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<RowMajorRhs, Lhs, RowMajorRes, true>(
            rhsRow, lhs, resRow, keep, true, addend))
      res = resRow.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, ColMajor, RowMajor, RowMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using RowMajorLhs = typename sparse_product_with_storage_order<Lhs, RowMajor>::type;
    RowMajorLhs lhsRow = lhs;
    using RowMajorRes = typename sparse_product_with_storage_order<ResultType, RowMajor>::type;
    RowMajorRes resRow(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<Rhs, RowMajorLhs, RowMajorRes, true>(
            rhs, lhsRow, resRow, keep, true, addend))
      res = resRow.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct conservative_sparse_sparse_product_selector<Lhs, Rhs, ResultType, RowMajor, RowMajor, RowMajor> {
  template <typename Keep = sparse_product_keep_all, typename Addend = sparse_product_no_addend>
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res, const Keep& keep = Keep(),
                  const Addend& addend = Addend()) {
    using RowMajorRes = typename sparse_product_with_storage_order<ResultType, RowMajor>::type;
    RowMajorRes resRow(lhs.rows(), rhs.cols());
    if (internal::conservative_sparse_sparse_product_sorted_impl<Rhs, Lhs, RowMajorRes, true>(rhs, lhs, resRow, keep,
                                                                                              true, addend))
      res = resRow.markAsRValue();
  }
};

template <typename Lhs, typename Rhs, typename ResultType, bool ReverseProduct = false>
static void sparse_sparse_to_dense_product_impl(const Lhs& lhs, const Rhs& rhs, ResultType& res) {
  using LhsScalar = typename remove_all_t<Lhs>::Scalar;
  using RhsScalar = typename remove_all_t<Rhs>::Scalar;
  const sparse_scalar_product_op<LhsScalar, RhsScalar, ReverseProduct> product;
  Index cols = rhs.outerSize();
  eigen_assert(lhs.outerSize() == rhs.innerSize());

  evaluator<Lhs> lhsEval(lhs);
  evaluator<Rhs> rhsEval(rhs);

  for (Index j = 0; j < cols; ++j) {
    for (typename evaluator<Rhs>::InnerIterator rhsIt(rhsEval, j); rhsIt; ++rhsIt) {
      RhsScalar y = rhsIt.value();
      Index k = convert_index<Index>(rhsIt.index());
      for (typename evaluator<Lhs>::InnerIterator lhsIt(lhsEval, k); lhsIt; ++lhsIt) {
        Index i = lhsIt.index();
        LhsScalar x = lhsIt.value();
        product.accumulate(res.coeffRef(i, j), x, y);
      }
    }
  }
}

}  // end namespace internal

namespace internal {

template <typename Lhs, typename Rhs, typename ResultType,
          int LhsStorageOrder = (traits<Lhs>::Flags & RowMajorBit) ? RowMajor : ColMajor,
          int RhsStorageOrder = (traits<Rhs>::Flags & RowMajorBit) ? RowMajor : ColMajor>
struct sparse_sparse_to_dense_product_selector;

template <typename Lhs, typename Rhs, typename ResultType>
struct sparse_sparse_to_dense_product_selector<Lhs, Rhs, ResultType, ColMajor, ColMajor> {
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res) {
    internal::sparse_sparse_to_dense_product_impl<Lhs, Rhs, ResultType>(lhs, rhs, res);
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct sparse_sparse_to_dense_product_selector<Lhs, Rhs, ResultType, RowMajor, ColMajor> {
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res) {
    using ColMajorLhs = typename sparse_product_with_storage_order<Lhs, ColMajor>::type;
    ColMajorLhs lhsCol(lhs);
    internal::sparse_sparse_to_dense_product_impl<ColMajorLhs, Rhs, ResultType>(lhsCol, rhs, res);
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct sparse_sparse_to_dense_product_selector<Lhs, Rhs, ResultType, ColMajor, RowMajor> {
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res) {
    using ColMajorRhs = typename sparse_product_with_storage_order<Rhs, ColMajor>::type;
    ColMajorRhs rhsCol(rhs);
    internal::sparse_sparse_to_dense_product_impl<Lhs, ColMajorRhs, ResultType>(lhs, rhsCol, res);
  }
};

template <typename Lhs, typename Rhs, typename ResultType>
struct sparse_sparse_to_dense_product_selector<Lhs, Rhs, ResultType, RowMajor, RowMajor> {
  static void run(const Lhs& lhs, const Rhs& rhs, ResultType& res) {
    Transpose<ResultType> trRes(res);
    internal::sparse_sparse_to_dense_product_impl<Rhs, Lhs, Transpose<ResultType>, true>(rhs, lhs, trRes);
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_CONSERVATIVESPARSESPARSEPRODUCT_H
