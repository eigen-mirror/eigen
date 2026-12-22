# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

eigen_add_benchmark(bench_transforms bench_transforms.cpp)
eigen_add_benchmark(bench_geometry bench_geometry.cpp)
eigen_add_benchmark(bench_quatmul bench_quatmul.cpp)
eigen_add_benchmark(bench_quat_compose bench_quat_compose.cpp)
eigen_add_benchmark(bench_geometry_ops bench_geometry_ops.cpp)
eigen_add_benchmark(bench_transform_compose bench_transform_compose.cpp)
eigen_add_benchmark(bench_vector3 bench_vector3.cpp)
eigen_add_benchmark(bench_vector3_complex bench_vector3_complex.cpp)
# One binary per expression. With several in one file, GCC's inlining of each depends on the others.
foreach(op
    TransformPoint ProductThenPoint ThreeLinksThenPoint InversePoint QuatToTransformPoint TranslationQuatPoint
    QuatProductRotate QuatProductNormalizedRotate QuatProductMatrixTimes ProductToQuatRotate QuatRotateTranslate
    QuatInverseRotate)
  eigen_add_benchmark(bench_geometry_pipeline_${op} bench_geometry_pipeline.cpp
    DEFINITIONS EIGEN_BENCH_PIPELINE_OP=${op})
endforeach()
