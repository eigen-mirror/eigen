// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_SVD_TEST_HELPERS_H
#define EIGEN_TEST_SVD_TEST_HELPERS_H

// Checks of SVD factors that need none of svd_common.h's configuration macros. Include after main.h.

// Normwise backward error and loss of orthogonality of factors u, sigma, v of m:
//   ||m - U S V^H||_F <= bound ||m||_F,  ||U^H U - I||_F <= bound,  ||V^H V - I||_F <= bound,
// where U and V are the leading sigma.size() columns of u and v in the product, and the whole of them in the
// orthogonality checks, so full and thin factors both work.
template <typename MatrixType, typename UType, typename SigmaType, typename VType>
void svd_check_backward_error(const MatrixType& m, const UType& u, const SigmaType& sigma, const VType& v,
                              typename MatrixType::RealScalar bound) {
  using Scalar = typename MatrixType::Scalar;
  using DenseMatrix = Matrix<Scalar, Dynamic, Dynamic>;
  const Index k = sigma.size();
  const DenseMatrix reconstruction =
      u.leftCols(k) * sigma.template cast<Scalar>().asDiagonal() * v.leftCols(k).adjoint();
  VERIFY_LE((m - reconstruction).norm(), bound * m.norm());
  VERIFY_LE((u.adjoint() * u - DenseMatrix::Identity(u.cols(), u.cols())).norm(), bound);
  VERIFY_LE((v.adjoint() * v - DenseMatrix::Identity(v.cols(), v.cols())).norm(), bound);
}

#endif  // EIGEN_TEST_SVD_TEST_HELPERS_H
