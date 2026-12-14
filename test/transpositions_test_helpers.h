// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_TRANSPOSITIONS_TEST_HELPERS_H
#define EIGEN_TEST_TRANSPOSITIONS_TEST_HELPERS_H

// Uses VERIFY and internal::random. Include after main.h.

#include <cstdint>
#include <type_traits>

namespace Eigen {

template <typename F>
void call_on_row_wrapper(std::true_type, const Transpositions<Dynamic>& dynamic, F&& f) {
  RowVectorXi row = dynamic.indices().transpose();
  const TranspositionsWrapper<RowVectorXi> rowWrapper(row);
  f(rowWrapper);
}

template <typename F>
void call_on_row_wrapper(std::false_type, const Transpositions<Dynamic>&, F&&) {}

// Calls f on one random sequence of n swaps stored as each kind of Transpositions: dynamic, bounded with int8_t
// indices, a Map over the dynamic indices, and a TranspositionsWrapper over a column vector, plus one over a row
// vector when RowWrapper is true. The bounded kind holds at most Capacity swaps. Every swap partner is drawn from
// [0, n).
template <bool RowWrapper = true, int Capacity = 32, typename F>
void for_each_transpositions_kind(Index n, F&& f) {
  VERIFY(n <= Capacity);
  Transpositions<Dynamic> dynamic(n);
  Transpositions<Dynamic, Capacity, std::int8_t> narrow(n);
  for (Index i = 0; i < n; ++i) {
    dynamic.coeffRef(i) = internal::random<int>(0, int(n) - 1);
    narrow.coeffRef(i) = std::int8_t(dynamic.coeff(i));
  }
  f(dynamic);
  f(narrow);
  const Map<Transpositions<Dynamic>> mapped(dynamic.indices().data(), n);
  f(mapped);
  const TranspositionsWrapper<VectorXi> wrapper(dynamic.indices());
  f(wrapper);
  call_on_row_wrapper(internal::bool_constant<RowWrapper>(), dynamic, f);
}

// A fixed-size sequence of N swaps with random partners.
template <int N>
Transpositions<N, N, short> random_fixed_transpositions() {
  Transpositions<N, N, short> fixed;
  for (Index i = 0; i < N; ++i) fixed.coeffRef(i) = internal::random<short>(0, N - 1);
  return fixed;
}

}  // namespace Eigen

#endif  // EIGEN_TEST_TRANSPOSITIONS_TEST_HELPERS_H
