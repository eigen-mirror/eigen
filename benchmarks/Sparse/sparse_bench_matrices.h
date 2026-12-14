// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Generators for the test matrices that several sparse benchmarks share. Each takes the matrix type as its first
// template argument, so a benchmark can choose the scalar, storage order and StorageIndex. Generators with an optional
// value functor give every entry the value 1 when it is left out.
#ifndef EIGEN_BENCH_SPARSE_BENCH_MATRICES_H
#define EIGEN_BENCH_SPARSE_BENCH_MATRICES_H

#include <Eigen/SparseCore>
#include <algorithm>
#include <random>
#include <vector>

namespace sparse_bench {

template <typename SpMat>
using Triplets = std::vector<Eigen::Triplet<typename SpMat::Scalar, typename SpMat::StorageIndex>>;

struct UnitValue {
  template <typename... Args>
  double operator()(Args&&...) const {
    return 1.0;
  }
};

template <typename SpMat>
SpMat fromTriplets(Eigen::Index rows, Eigen::Index cols, const Triplets<SpMat>& t) {
  SpMat m(rows, cols);
  m.setFromTriplets(t.begin(), t.end());
  return m;
}

// 5-point Laplacian on a k x k grid: 4 on the diagonal, -1 for each grid neighbor.
template <typename SpMat>
SpMat laplacian2d(typename SpMat::StorageIndex k) {
  using I = typename SpMat::StorageIndex;
  Triplets<SpMat> t;
  for (I a = 0; a < k; ++a)
    for (I b = 0; b < k; ++b) {
      I n = a * k + b;
      t.emplace_back(n, n, 4.0);
      if (a) t.emplace_back(n, n - k, -1.0);
      if (a + 1 < k) t.emplace_back(n, n + k, -1.0);
      if (b) t.emplace_back(n, n - 1, -1.0);
      if (b + 1 < k) t.emplace_back(n, n + 1, -1.0);
    }
  return fromTriplets<SpMat>(k * k, k * k, t);
}

// Trilinear hexahedra on a k^3 node grid, 3 dof per node: up to 81 entries per vector, in 9 clusters. Entry (r, w)
// is value(r, w).
template <typename SpMat, typename Value = UnitValue>
SpMat hexahedra(typename SpMat::StorageIndex k, Value value = Value()) {
  using I = typename SpMat::StorageIndex;
  Triplets<SpMat> t;
  for (I a = 0; a + 1 < k; ++a)
    for (I b = 0; b + 1 < k; ++b)
      for (I e = 0; e + 1 < k; ++e) {
        I dof[24];
        int q = 0;
        for (int da = 0; da < 2; ++da)
          for (int db = 0; db < 2; ++db)
            for (int de = 0; de < 2; ++de)
              for (int f = 0; f < 3; ++f) dof[q++] = 3 * (((a + da) * k + b + db) * k + e + de) + f;
        for (I r : dof)
          for (I w : dof) t.emplace_back(r, w, value(r, w));
      }
  return fromTriplets<SpMat>(3 * k * k * k, 3 * k * k * k, t);
}

// Entries (i, j) with |i - j| <= bw, half-bandwidth bw. Entry (i, j) is value(i, j).
template <typename SpMat, typename Value = UnitValue>
SpMat banded(typename SpMat::StorageIndex n, typename SpMat::StorageIndex bw, Value value = Value()) {
  using I = typename SpMat::StorageIndex;
  Triplets<SpMat> t;
  for (I j = 0; j < n; ++j)
    for (I i = std::max<I>(0, j - bw); i <= std::min<I>(n - 1, j + bw); ++i) t.emplace_back(i, j, value(i, j));
  return fromTriplets<SpMat>(n, n, t);
}

// perCol entries per column in uniformly random rows; duplicates are summed. The q-th entry of a column is value(g, q),
// where g is the generator that draws the rows, drawn after the entry's row.
template <typename SpMat, typename Value = UnitValue>
SpMat randomColumns(typename SpMat::StorageIndex rows, typename SpMat::StorageIndex cols, int perCol, unsigned seed,
                    Value value = Value()) {
  using I = typename SpMat::StorageIndex;
  std::mt19937 g(seed);
  std::uniform_int_distribution<I> row(0, rows - 1);
  Triplets<SpMat> t;
  for (I j = 0; j < cols; ++j)
    for (int q = 0; q < perCol; ++q) {
      const I i = row(g);
      t.emplace_back(i, j, value(g, q));
    }
  return fromTriplets<SpMat>(rows, cols, t);
}

}  // namespace sparse_bench

#endif  // EIGEN_BENCH_SPARSE_BENCH_MATRICES_H
