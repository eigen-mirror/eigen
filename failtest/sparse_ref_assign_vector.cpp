#include "../Eigen/Sparse"

using namespace Eigen;

int main() {
  SparseVector<float> a(10), b(10);
  Ref<SparseVector<float> > r(a);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r = b;
#else
  r = Ref<SparseVector<float> >(b);
#endif
}
