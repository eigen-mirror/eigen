#include "../Eigen/Sparse"

using namespace Eigen;

int main() {
  SparseMatrix<float> a(10, 10), b(10, 10);
  Ref<SparseMatrix<float> > r(a);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r = b;
#else
  r = Ref<SparseMatrix<float> >(b);
#endif
}
