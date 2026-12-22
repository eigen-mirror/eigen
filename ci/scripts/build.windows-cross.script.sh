#!/bin/bash
# Cross-compiles the Windows unit tests on a Linux runner using MSVC via Wine.
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

set -x

rootdir=$(pwd)

# Puts the MSVC wrappers (cl, link, ...) on PATH.
. "${rootdir}/ci/scripts/setup.msvc-wine.sh"
# Without set -e a failed download or install would surface only as CMake's
# missing compiler.
if [ ! -x "${msvc_dir}/bin/x64/cl" ]; then
  echo "MSVC toolchain setup failed; see the installer output above." >&2
  exit 1
fi

# Record the toolset these binaries were built with, so the Windows test job can
# report it next to the runtime it actually has.
mkdir -p "${EIGEN_CI_BUILDDIR}"
printf '%s\n' "${EIGEN_CI_MSVC_TOOLSET}" > "${EIGEN_CI_BUILDDIR}/.eigen_ci_msvc_toolset"

# ccache and sccache identify a compiler by its executable, here the cl wrapper
# script, which every job installs afresh and which stays the same when the
# toolset changes.  Key both on the toolset and SDK instead; the pinned manifest
# fixes the two.
sdk_version=$(sed -n 's/^SDKVER=//p' "${msvc_dir}/bin/x64/msvcenv.sh")
compiler_id="msvc-${EIGEN_CI_MSVC_TOOLSET}-sdk-${sdk_version}"
export CCACHE_COMPILERCHECK="string:${compiler_id}"
export SCCACHE_C_CUSTOM_CACHE_BUSTER="${compiler_id}"
# For cl, ccache also hashes the build directory's absolute path, because the
# object file names it.  These objects are only linked into tests and run, so
# leave it out: with it, CCACHE_BASEDIR could not make a checkout at another
# path (a fork's, or another runner's) hit.  Leaving it out is safe only when
# ccache records headers relative to CCACHE_BASEDIR.  ccache 4.12.2 to 4.13.6
# record cl's headers by absolute path, so without the directory in the hash
# they can return a direct hit checked against the headers of whichever checkout
# filled the cache, even when this checkout's differ.  So set CCACHE_NOHASHDIR
# (which sccache does not read) only for a ccache known to be right:
# install_compiler_cache.sh's pinned release, which the job uses when the image
# has no ccache, or an image's ccache from 4.14 on.  A runner keeps the
# directory in the hash by setting CCACHE_HASHDIR, and then this sets nothing:
# with both variables set, ccache obeys whichever comes last in the environment.
if [[ -z "${CCACHE_HASHDIR+x}" ]]; then
  if command -v ccache >/dev/null 2>&1; then
    case "$(ccache --version | sed -n '1s/^ccache version //p')" in
      4.1[4-9]|4.1[4-9].*|4.[2-9][0-9]|4.[2-9][0-9].*|[5-9].*|[1-9][0-9].*)
        export CCACHE_NOHASHDIR=1 ;;
    esac
  else
    export CCACHE_NOHASHDIR=1
  fi
fi

# The rest is the Linux build: the compiler cache, the affected-tests selection,
# and the retries with fewer jobs of targets that ran out of memory.
# This job has no common.linux.before_script.sh, which would set NPROC.
export NPROC=${NPROC:-$(nproc)}
export EIGEN_CI_C_COMPILER=cl
export EIGEN_CI_CXX_COMPILER=cl
export EIGEN_CI_ADDITIONAL_ARGS="-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_BUILD_TYPE=MinSizeRel \
-DEIGEN_TEST_CUSTOM_CXX_FLAGS=${EIGEN_CI_TEST_CUSTOM_CXX_FLAGS} ${EIGEN_CI_ADDITIONAL_ARGS}"
. "${rootdir}/ci/scripts/build.linux.script.sh"
