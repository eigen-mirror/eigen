# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

# With static libraries disabled, both LP64 and ILP64 BLAS/LAPACK targets must
# be shared when shared libraries are available.
bs_configure("shared BLAS/LAPACK libraries without static libraries"
             "${EIGEN_SOURCE_DIR}" "${WORK_DIR}/shared-build"
             -DEIGEN_BUILD_TESTING=OFF
             -DEIGEN_BUILD_DOC=OFF
             -DEIGEN_BUILD_BLAS=ON
             -DEIGEN_BUILD_LAPACK=ON
             -DEIGEN_BUILD_BLAS_ILP64=ON
             -DEIGEN_BUILD_LAPACK_ILP64=ON
             -DEIGEN_BUILD_STATIC_LIBS=OFF
             -DEIGEN_BUILD_SHARED_LIBS=ON
             -DEIGEN_INSTALL=OFF)

bs_run(WHAT "list shared BLAS/LAPACK targets" OUTPUT_VARIABLE targets
       COMMAND ${CMAKE_COMMAND} --build "${WORK_DIR}/shared-build" --target help)

foreach(target eigen_blas eigen_blas_ilp64 eigen_lapack eigen_lapack_ilp64)
    if(NOT targets MATCHES "(^|\n)[ \t]*(\.\.\. )?${target}(:|\n)")
        bs_fail("static-off configure did not create ${target}\\n----\\n${targets}\\n----")
    endif()
endforeach()

foreach(target eigen_blas_static eigen_blas_ilp64_static eigen_lapack_static eigen_lapack_ilp64_static)
    if(targets MATCHES "(^|\n)[ \t]*(\.\.\. )?${target}(:|\n)")
        bs_fail("static-off configure unexpectedly created ${target}")
    endif()
endforeach()

# Neither kind of library can satisfy the BLAS/LAPACK build, and the error
# should be reported during configure rather than as a generator-expression
# failure later.
bs_configure_expect_failure("BLAS/LAPACK without static or shared libraries"
                            "${EIGEN_SOURCE_DIR}" "${WORK_DIR}/both-off-build" output
                            -DEIGEN_BUILD_TESTING=OFF
                            -DEIGEN_BUILD_DOC=OFF
                            -DEIGEN_BUILD_BLAS=ON
                            -DEIGEN_BUILD_LAPACK=ON
                            -DEIGEN_BUILD_STATIC_LIBS=OFF
                            -DEIGEN_BUILD_SHARED_LIBS=OFF
                            -DEIGEN_INSTALL=OFF)
if(NOT output MATCHES "EIGEN_BUILD_STATIC_LIBS=OFF requires shared BLAS/LAPACK libraries")
    bs_fail("both-off configure did not report the requested library combination\n----\n${output}\n----")
endif()
