#!/usr/bin/env python3
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for scripts/affected_tests.py.

Runs against a synthetic source tree so the expectations do not drift as the
real headers change, plus a few assertions against the checked-out tree that
only depend on properties the selector must always hold.

Usage: python3 scripts/test_affected_tests.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import configured_tests
from affected_tests import (
    INCLUDE_RE,
    IncludeGraph,
    Selection,
    changed_files_from_git,
    configuration_inputs,
    full_suite,
    select,
    test_registrations,
)

FIXTURE = {
    "Eigen/Core": '#include "src/Core/util/Meta.h"\n#include "src/Core/Block.h"\n',
    "Eigen/Dense": '#include "Core"\n#include "SVD"\n',
    "Eigen/SVD": '#include "Core"\n#include "src/SVD/BDCSVD.h"\n',
    "Eigen/src/Core/util/Meta.h": "",
    "Eigen/src/Core/Block.h": "",
    "Eigen/src/SVD/BDCSVD.h": "",
    "Eigen/src/Geometry/Quaternion.h": "",
    "test/main.h": "#include <Eigen/Core>\n",
    "test/block.cpp": '#include "main.h"\n',
    "test/bdcsvd.cpp": '#include "main.h"\n#include <Eigen/SVD>\n',
    "test/dense.cpp": '#include "main.h"\n#include <Eigen/Dense>\n',
    "test/multitu.cpp": '#include "main.h"\n',
    "test/multitu_main.cpp": '#include "main.h"\n',
    "test/gpu_common.h": '#include "main.h"\n',
    "test/gpu_basic.cu": '#include "gpu_common.h"\n',
    "test/after_gpu.cpp": '#include "main.h"\n',
    "test/CMakeLists.txt": """ei_add_test(block)
ei_add_test(bdcsvd)
ei_add_test(dense)
add_executable(multitu multitu.cpp multitu_main.cpp)
set(EIGEN_ADD_TEST_FILENAME_EXTENSION  "cu")
ei_add_test(gpu_basic)
unset(EIGEN_ADD_TEST_FILENAME_EXTENSION)
ei_add_test(after_gpu)
""",
    # Standalone CMake projects, configured by test:linux:buildsystem alone.
    # The two target names differ so that a source shared between them would
    # be a duplicate registration if the scan looked at them at all.
    "test/buildsystem/consumers/main.cpp": "#include <Eigen/Dense>\n",
    "test/buildsystem/consumers/installed/CMakeLists.txt":
        "add_executable(installed_consumer ../main.cpp)\n",
    "test/buildsystem/consumers/subproject/CMakeLists.txt":
        "add_executable(subproject_consumer ../main.cpp)\n",
    "contrib/test/extra.cpp": '#include "../../test/main.h"\n',
    "contrib/test/CMakeLists.txt": "ei_add_test(extra)\n",
    "failtest/svd_int.cpp": "#include <Eigen/SVD>\n",
    "failtest/const_block.cpp": "#include <Eigen/Core>\n",
    "failtest/CMakeLists.txt": 'ei_add_failtest("svd_int")\nei_add_failtest("const_block")\n',
}


def build_fixture(root):
    for rel, content in FIXTURE.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(content)


FAILURES = []


def check(condition, message):
    if condition:
        return
    FAILURES.append(message)
    print("FAIL: %s" % message)


def targets_of(selection):
    return sorted(selection.targets)


def test_fixture_graph(root):
    graph = IncludeGraph(root)
    sources = sorted(test_registrations(graph).targets)
    check(sources == ["contrib/test/extra.cpp", "test/after_gpu.cpp", "test/bdcsvd.cpp",
                      "test/block.cpp", "test/dense.cpp", "test/gpu_basic.cu",
                      "test/multitu.cpp", "test/multitu_main.cpp"],
          "test sources discovered in both trees, got %s" % sources)

    header = "Eigen/src/SVD/BDCSVD.h"
    check(configuration_inputs(graph, [header, "README.md"]) == [header], "headers use compiler dependencies")
    check(configuration_inputs(graph, ["test/block.cpp"]) == [], "test sources need no extra scan")
    for path in ("Eigen/deleted", "CMakeLists.txt", "test/CMakeLists.txt", "ci/scripts/build.linux.script.sh"):
        check(configuration_inputs(graph, [header, path]) == [], "preserve full rebuild for " + path)

    # A leaf header reaches only the tests whose closure includes it.
    sel = select(graph, ["Eigen/src/SVD/BDCSVD.h"])
    check(sel.mode == "targets" and targets_of(sel) == ["bdcsvd", "dense"],
          "BDCSVD.h selects bdcsvd and dense, got %s (%s)" % (targets_of(sel), sel.mode))

    # A hub header reaches everything and degrades to the full suite.
    sel = select(graph, ["Eigen/src/Core/util/Meta.h"])
    check(sel.mode == "all", "Meta.h degrades to the full suite, got %s" % sel.mode)

    # ... but not when the threshold allows the explicit list.
    sel = select(graph, ["Eigen/src/Core/util/Meta.h"], max_fraction=1.0)
    check(sel.mode == "targets" and len(sel.targets) == 7,
          "Meta.h reaches all seven targets, got %s" % targets_of(sel))

    # Umbrella indirection is followed: Dense -> SVD -> BDCSVD.h.
    sel = select(graph, ["Eigen/Dense"])
    check(sel.mode == "targets" and targets_of(sel) == ["dense"],
          "Eigen/Dense selects only the test including it, got %s" % targets_of(sel))

    # A header that no test reaches selects nothing.
    sel = select(graph, ["Eigen/src/Geometry/Quaternion.h"])
    check(sel.mode == "none", "an unreached header selects nothing, got %s" % sel.mode)

    # A changed test source selects itself.
    sel = select(graph, ["test/block.cpp"])
    check(sel.mode == "targets" and targets_of(sel) == ["block"],
          "a changed test selects itself, got %s" % targets_of(sel))

    # Multi-translation-unit executables map every source to the registered
    # target rather than assuming each basename is a target.
    sel = select(graph, ["test/multitu_main.cpp"])
    check(sel.mode == "targets" and targets_of(sel) == ["multitu"],
          "a secondary translation unit selects its executable, got %s" % targets_of(sel))

    # Documentation, benchmarks and metadata select nothing, including their
    # own CMakeLists.txt -- which must not trip the full-rebuild rule.
    sel = select(graph, ["doc/TopicLazyEvaluation.dox", "README.md", ".agents/ci.md",
                         "benchmarks/Core/bench_reductions.cpp",
                         "contrib/benchmarks/GPU/CMakeLists.txt",
                         "doc/CMakeLists.txt", "debug/gdb/printers.py"])
    check(sel.mode == "none", "docs and benchmarks select nothing, got %s (%s)"
          % (sel.mode, sel.reasons))

    # CMake and CI changes invalidate the mapping.
    for path in ["CMakeLists.txt", "test/CMakeLists.txt", "cmake/EigenTesting.cmake",
                 "ci/scripts/build.linux.script.sh", "ci/scripts/test_cache.py",
                 "ci/docker/ubuntu-24.04-amd64-smoketest-run/Dockerfile",
                 ".gitlab-ci.yml", "blas/level3_impl.h"]:
        sel = select(graph, [path])
        check(sel.mode == "all", "%s forces the full suite, got %s" % (path, sel.mode))

    # The CI YAML is orchestration: it cannot change which test includes which
    # header.  "none", not "all" -- these files are outside SCAN_ROOTS, so
    # merely dropping them from FULL_REBUILD_PATTERNS would leave them falling
    # through to "not in the include graph" and forcing the full suite anyway.
    for path in ["ci/test.linux.gitlab-ci.yml", "ci/common.gitlab-ci.yml",
                 "ci/build.linux.gitlab-ci.yml", "ci/CTest2JUnit.xsl", "ci/README.md",
                 "ci/tidy/Dockerfile", "ci/lint/Dockerfile"]:
        sel = select(graph, [path])
        check(sel.mode == "none", "%s selects nothing, got %s (%s)"
              % (path, sel.mode, sel.reasons))

    # An ignored CI path neither widens nor suppresses a real selection.
    sel = select(graph, ["ci/test.linux.gitlab-ci.yml", "Eigen/src/SVD/BDCSVD.h"])
    check(sel.mode == "targets" and "bdcsvd" in sel.targets,
          "a CI YAML edit alongside a real change still selects bdcsvd, got %s %s"
          % (sel.mode, sorted(sel.targets)))

    # An unknown path (deleted or renamed away) is not guessed at.
    sel = select(graph, ["Eigen/src/Core/util/Removed.h"])
    check(sel.mode == "all", "an unknown path forces the full suite, got %s" % sel.mode)

    # A new test source must not disappear as an unconfigured target if its
    # CMake registration was forgotten.
    new_test = os.path.join(root, "test", "brand_new.cpp")
    with open(new_test, "w") as handle:
        handle.write('#include "main.h"\n')
    graph = IncludeGraph(root)
    sel = select(graph, ["test/brand_new.cpp"])
    check(sel.mode == "error", "an unregistered test source fails selection, got %s" % sel.mode)

    # A full-suite change takes precedence regardless of path order; this is
    # the normal path when a new source and its CMake registration land together.
    sel = select(graph, ["test/brand_new.cpp", "test/CMakeLists.txt"])
    check(sel.mode == "all", "CMake changes force the full suite before source validation")

    with open(os.path.join(root, "test", "CMakeLists.txt"), "a") as handle:
        handle.write("ei_add_test(brand_new)\n")
    graph = IncludeGraph(root)
    sel = select(graph, ["test/brand_new.cpp"])
    check(sel.mode == "targets" and "brand_new" in sel.targets,
          "a registered new test source is selected, got %s" % targets_of(sel))
    os.remove(new_test)

    # Mixed changes union their selections.
    graph = IncludeGraph(root)
    sel = select(graph, ["Eigen/src/SVD/BDCSVD.h", "contrib/test/extra.cpp"])
    check(sel.mode == "targets" and targets_of(sel) == ["bdcsvd", "dense", "extra"],
          "mixed changes union, got %s" % targets_of(sel))


def test_buildsystem_fixtures(root):
    """test/buildsystem/ registers nothing: it is not part of this build."""
    graph = IncludeGraph(root)
    registered = test_registrations(graph)
    check("test/buildsystem/consumers/main.cpp" not in registered.targets,
          "a buildsystem consumer is not a test translation unit")
    check("installed_consumer" not in registered.standalone
          and "subproject_consumer" not in registered.standalone,
          "a buildsystem consumer is not a standalone target, got %s"
          % sorted(registered.standalone))
    check("consumer" not in full_suite(graph, []).targets_file,
          "full mode does not name a target no configuration has, got %r"
          % full_suite(graph, []).targets_file)

    # Falling to "reaches no test" is the honest answer: test:linux:buildsystem
    # covers these on every merge request through its own changes: rule.
    sel = select(graph, ["test/buildsystem/consumers/main.cpp"])
    check(sel.mode == "none",
          "a buildsystem source reaches no test, got %s (%s)" % (sel.mode, sel.reasons))

    # A .cpp there is not an unregistered test source either, so adding one
    # must not fail the selection.
    extra = os.path.join(root, "test", "buildsystem", "consumers", "extra.cpp")
    with open(extra, "w") as handle:
        handle.write("#include <Eigen/Core>\n")
    try:
        sel = select(IncludeGraph(root), ["test/buildsystem/consumers/extra.cpp"])
        check(sel.mode == "none",
              "a new buildsystem source is not an unregistered test, got %s" % sel.mode)
    finally:
        os.remove(extra)


def test_failtests(root):
    """The compile-failure suite is selected as CTest names, never as targets."""
    graph = IncludeGraph(root)
    registered = test_registrations(graph)
    check(sorted(registered.failtests) == ["failtest/const_block.cpp", "failtest/svd_int.cpp"],
          "failtests are discovered, got %s" % sorted(registered.failtests))
    check(registered.failtests["failtest/svd_int.cpp"] == ("svd_int_ok", "svd_int_ko"),
          "each failtest registers an _ok and a _ko CTest test")
    check(not any(t.startswith("svd_int") for t in registered.targets.values()),
          "failtests are not build targets")

    # A changed failtest source runs itself and nothing else.  It has no build
    # target: CTest compiles it as the test action.
    sel = select(graph, ["failtest/svd_int.cpp"])
    check(sel.mode == "targets" and targets_of(sel) == [],
          "a failtest selects no build target, got %s" % targets_of(sel))
    check(sorted(sel.ctest_names) == ["svd_int_ko", "svd_int_ok"],
          "a failtest selects its CTest names, got %s" % sorted(sel.ctest_names))
    check(sel.targets_file == "", "a failtest-only selection builds nothing, got %r"
          % sel.targets_file)
    check(sel.regex_file == "^(svd_int_ko|svd_int_ok)(_[0-9]+)?$\n",
          "a failtest-only regex names both parts, got %r" % sel.regex_file)

    # A header reaches its failtests through the same include closure as its
    # tests, so both are selected together.
    sel = select(graph, ["Eigen/src/SVD/BDCSVD.h"])
    check(sel.mode == "targets" and targets_of(sel) == ["bdcsvd", "dense"],
          "BDCSVD.h still selects its tests, got %s" % targets_of(sel))
    check(sorted(sel.ctest_names) == ["svd_int_ko", "svd_int_ok"],
          "BDCSVD.h also selects the failtest reaching it, got %s" % sorted(sel.ctest_names))
    check(sel.regex_file == "^(bdcsvd|dense|svd_int_ko|svd_int_ok)(_[0-9]+)?$\n",
          "targets and CTest-only names share one regex, got %r" % sel.regex_file)

    # A failtest with no ei_add_failtest call is an error, like a test source
    # with no registration.
    orphan = os.path.join(root, "failtest", "orphan.cpp")
    with open(orphan, "w") as handle:
        handle.write("#include <Eigen/Core>\n")
    try:
        sel = select(IncludeGraph(root), ["failtest/orphan.cpp"])
        check(sel.mode == "error",
              "an unregistered failtest fails selection, got %s" % sel.mode)
    finally:
        os.remove(orphan)


def test_cuda_registrations(root):
    """ei_add_test compiles .cu while EIGEN_ADD_TEST_FILENAME_EXTENSION is set."""
    graph = IncludeGraph(root)
    registered = test_registrations(graph)
    check(registered.targets.get("test/gpu_basic.cu") == "gpu_basic",
          "a .cu test registers its own source, got %s"
          % registered.targets.get("test/gpu_basic.cu"))
    check("test/gpu_basic.cpp" not in registered.targets,
          "the .cu registration does not synthesise a .cpp source")
    check(registered.targets.get("test/after_gpu.cpp") == "after_gpu",
          "unset restores the default extension, got %s"
          % registered.targets.get("test/after_gpu.cpp"))

    sel = select(graph, ["test/gpu_basic.cu"])
    check(sel.mode == "targets" and targets_of(sel) == ["gpu_basic"],
          "a changed .cu source selects its target, got %s (%s)"
          % (targets_of(sel), sel.mode))

    # A header only the .cu test includes must still reach it: a configuration
    # without CUDA reports the target as unconfigured, which is not the same as
    # reporting that no test is affected.
    sel = select(graph, ["test/gpu_common.h"])
    check(sel.mode == "targets" and targets_of(sel) == ["gpu_basic"],
          "a GPU-only header selects the .cu test, got %s (%s)"
          % (targets_of(sel), sel.mode))

    # An unregistered .cu is an error, like an unregistered .cpp.
    orphan = os.path.join(root, "test", "gpu_orphan.cu")
    with open(orphan, "w") as handle:
        handle.write('#include "main.h"\n')
    try:
        sel = select(IncludeGraph(root), ["test/gpu_orphan.cu"])
        check(sel.mode == "error", "an unregistered .cu fails selection, got %s" % sel.mode)
    finally:
        os.remove(orphan)


FOREACH_FIXTURE = {
    "test/main.h": "",
    "contrib/test/GPU/gpu_test_helpers.h": '#include "../../../test/main.h"\n',
    "contrib/test/GPU/device_matrix.cpp": '#include "gpu_test_helpers.h"\n',
    "contrib/test/GPU/cusolver_llt.cpp": '#include "gpu_test_helpers.h"\n',
    "contrib/test/GPU/cusolver_qr.cpp": '#include "gpu_test_helpers.h"\n',
    "contrib/test/GPU/from_variable.cpp": '#include "gpu_test_helpers.h"\n',
    "contrib/test/GPU/unregistered.cpp": '#include "gpu_test_helpers.h"\n',
    "contrib/test/GPU/CMakeLists.txt": """function(ei_add_gpu_test test_name)
  ei_add_test(${test_name} "" "CUDA::cudart_static")
  foreach(t ${_targets})
    add_dependencies(buildtests_gpu ${t})
  endforeach()
endfunction()

ei_add_gpu_test(device_matrix EXTRA_LIBS CUDA::cublas)

foreach(_cusolver_test IN ITEMS cusolver_llt cusolver_qr)
  ei_add_gpu_test(${_cusolver_test} EXTRA_LIBS CUDA::cusolver)
endforeach()

foreach(_computed IN LISTS SOME_LIST)
  ei_add_gpu_test(${_computed})
endforeach()
""",
}


def test_foreach_registrations():
    """GPU registrations are derived from the calls, including foreach items."""
    root = tempfile.mkdtemp(prefix="eigen-affected-foreach-")
    try:
        for rel, content in FOREACH_FIXTURE.items():
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write(content)
        graph = IncludeGraph(root)
        sources = test_registrations(graph).targets

        check(sources.get("contrib/test/GPU/device_matrix.cpp") == "device_matrix",
              "a literal ei_add_gpu_test registers its source, got %s"
              % sources.get("contrib/test/GPU/device_matrix.cpp"))
        check(sources.get("contrib/test/GPU/cusolver_llt.cpp") == "cusolver_llt"
              and sources.get("contrib/test/GPU/cusolver_qr.cpp") == "cusolver_qr",
              "foreach(... IN ITEMS ...) expands to one registration per item, got %s"
              % sorted(sources))

        # ei_add_test(${test_name}) inside the wrapper's own body is a function
        # parameter, not a loop item, so it must not register anything.
        check("contrib/test/GPU/test_name.cpp" not in sources
              and "test_name" not in set(sources.values()),
              "the wrapper's own parameter is not a registration, got %s" % sorted(sources))

        # A .cpp whose only registration iterates a variable, and one with no
        # registration at all, must both reach the error path rather than being
        # assumed registered because of where they live.
        for path in ("contrib/test/GPU/from_variable.cpp",
                     "contrib/test/GPU/unregistered.cpp"):
            check(path not in sources, "%s is not registered, got %s" % (path, sources.get(path)))
            sel = select(graph, [path])
            check(sel.mode == "error",
                  "%s fails selection, got %s (%s)" % (path, sel.mode, sel.reasons))

        # The header the registered tests share still reaches them.
        sel = select(graph, ["contrib/test/GPU/gpu_test_helpers.h"], max_fraction=1.0)
        check(sel.mode == "targets"
              and targets_of(sel) == ["cusolver_llt", "cusolver_qr", "device_matrix"],
              "the GPU header reaches its registered tests, got %s (%s)"
              % (targets_of(sel), sel.mode))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_include_dirs():
    """Includes resolve through the contrib tests' include path, and an ambiguous suffix keeps every match."""
    root = tempfile.mkdtemp(prefix="eigen-affected-include-dirs-")
    files = {
        "Eigen/Core": "",
        "Eigen/src/Core/Shared.h": "",
        "contrib/Eigen/Tensor": '#include "src/Tensor/TensorFFT.h"\n',
        "contrib/Eigen/src/Tensor/TensorFFT.h": "",
        "contrib/Eigen/src/Tensor/Shared.h": "",
        "unsupported/Eigen/Tensor": '#include "../../contrib/Eigen/Tensor"\n',
        "test/main.h": "#include <Eigen/Core>\n",
        "test/core.cpp": '#include "main.h"\n',
        "test/shared.cpp": '#include "main.h"\n#include "Shared.h"\n',
        "test/CMakeLists.txt": "ei_add_test(core)\nei_add_test(shared)\n",
        "contrib/test/tensor_fft.cpp": '#include "main.h"\n#include <Eigen/Tensor>\n',
        "contrib/test/CMakeLists.txt": "ei_add_test(tensor_fft)\n",
    }
    try:
        for rel, content in files.items():
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write(content)
        graph = IncludeGraph(root)
        check(graph.resolve("contrib/test/tensor_fft.cpp", "Eigen/Tensor") == ["contrib/Eigen/Tensor"],
              "<Eigen/Tensor> names contrib/Eigen/Tensor, got %s"
              % graph.resolve("contrib/test/tensor_fft.cpp", "Eigen/Tensor"))
        check(graph.resolve("contrib/test/tensor_fft.cpp", "main.h") == ["test/main.h"],
              "contrib tests find main.h in test/, got %s"
              % graph.resolve("contrib/test/tensor_fft.cpp", "main.h"))
        sel = select(graph, ["contrib/Eigen/src/Tensor/TensorFFT.h"], max_fraction=1.0)
        check(sel.mode == "targets" and targets_of(sel) == ["tensor_fft"],
              "a Tensor header selects the test including <Eigen/Tensor>, got %s (%s)"
              % (targets_of(sel), sel.mode))
        for header in ("Eigen/src/Core/Shared.h", "contrib/Eigen/src/Tensor/Shared.h"):
            sel = select(graph, [header], max_fraction=1.0)
            check(sel.mode == "targets" and targets_of(sel) == ["shared"],
                  "an ambiguous include keeps the edge to %s, got %s (%s)"
                  % (header, targets_of(sel), sel.mode))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_configured_selection():
    """Use the actual command per part, follow linked libraries and keep failtest pairs."""
    targets = {}
    commands = []

    def target(name, sources=(), deps=(), kind="EXECUTABLE", directory="test"):
        targets[name] = {
            "id": "id-" + name,
            "paths": {"source": directory},
            "type": kind,
            "dependencies": [{"id": "id-" + dep} for dep in deps],
            # The File API spells a source outside the source tree as an absolute path.
            "sources": [{"path": src, "compileGroupIndex": 0} for src in sources],
        }
        for src in sources:
            path = os.path.join("/src", src)
            output = "%s/CMakeFiles/%s.dir/%s.o" % (directory, name, os.path.basename(src))
            commands.append({"directory": "/build", "file": path,
                             "arguments": ["c++", "-D" + name, "-o", output, "-c", path]})

    target("buildtests", deps=["foo_1", "foo_2", "linked", "unrelated", "fft", "buildtests_lapack"], kind="UTILITY")
    target("buildfailtests", deps=["bad_ok", "bad_ko"], kind="UTILITY")
    target("bad_ok", ["bad.cpp"])
    target("bad_ko", ["bad.cpp"])
    target("foo_1", ["foo.cpp"])
    target("foo_2", ["foo.cpp"])
    target("linked", ["linked.cpp"], ["lapack"])
    target("lapack", ["lapack.cpp"], ["blas"], "STATIC_LIBRARY")
    target("blas", ["blas.cpp"], kind="SHARED_LIBRARY")
    target("unrelated", ["other.cpp"])
    target("fft", ["fft.cpp"], ["ducc"])
    target("ducc", ["/ext/ducc.cc"], kind="STATIC_LIBRARY")
    # An aggregate that compiles nothing, and a driver that CTest runs under other names.
    target("buildtests_lapack", deps=["xlintsts"], kind="UTILITY", directory="lapack")
    target("xlintsts", ["xlintsts.f"], ["tmglib"], directory="lapack")
    target("tmglib", deps=["tmglib_obj"], kind="STATIC_LIBRARY", directory="lapack")
    target("tmglib_obj", ["matgen.f"], kind="OBJECT_LIBRARY", directory="lapack")
    target("link_check", ["first.cpp", "second.cpp"])
    names = {"foo_1", "foo_2", "linked", "unrelated", "fft", "bad_ok", "bad_ko", "LAPACK-xlintsts_stest_in"}

    def preprocess(args, **kwargs):
        check("-c" not in args and "-o" not in args and "-M" in args, "probe only emits dependencies")
        deps = "deps: " + args[2]
        if args[1] in ("-Dfoo_2", "-Dbad_ko", "-Dblas") or args[2] == "/src/second.cpp":
            deps += " \\\n /src/dir/../changed.h"
        if args[1] in ("-Dducc", "-Dtmglib_obj"):
            deps += " /src/%s.h" % args[1][2:]
        return subprocess.CompletedProcess(args, 0, deps + "\n")

    with mock.patch("configured_tests.subprocess.run", side_effect=preprocess):
        build, tests = configured_tests.affected_targets("/src", targets, commands, {"/src/changed.h"}, 2, names)
        check(build == {"foo_2", "linked", "link_check"}, "configured build targets: %s" % build)
        check(tests == {"foo_2", "linked", "bad_ok", "bad_ko"}, "configured CTest names: %s" % tests)
        empty = configured_tests.affected_targets("/src", targets, commands, {"/src/other.h"}, 2, names)
        check(empty == (set(), set()), "an inactive include selects nothing")
        external = configured_tests.affected_targets("/src", targets, commands, {"/src/ducc.h"}, 2, names)
        check(external == ({"fft"}, {"fft"}), "follow a library built outside the source tree: %s" % (external,))
        full = configured_tests.affected_targets("/src", targets, commands, {"/src/tmglib_obj.h"}, 2, names)
        check(full == ({"buildtests", "link_check"}, None),
              "a test target without a CTest test of its name selects the full suite: %s" % (full,))
        broken = dict(targets, buildtests=dict(targets["buildtests"], dependencies=[]))
        no_objects = dict(targets, tmglib=dict(targets["tmglib"], dependencies=[]))
        for model, database in ((targets, commands[:-1]), (broken, commands), (no_objects, commands)):
            try:
                configured_tests.affected_targets("/src", model, database, {"/src/changed.h"}, 2, names)
                check(False, "incomplete build metadata must fail selection")
            except ValueError:
                pass

    for result in (subprocess.CompletedProcess([], 1, ""), subprocess.CompletedProcess([], 0, "unexpected"),
                   subprocess.CompletedProcess([], 0, "deps: /src/unrelated.cpp\n"),
                   subprocess.CompletedProcess([], 0, "deps: /src/bad.cpp\nsecond: /src/other.cpp\n")):
        with mock.patch("configured_tests.subprocess.run", return_value=result):
            check(configured_tests.reads_change(commands[0], set()), "keep an inconclusive compile")
    driver = {"directory": "/build", "file": "../src/driver.f",
              "arguments": ["gfortran", "-o", "driver.o", "-c", "../src/driver.f"]}
    with mock.patch("configured_tests.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, "deps: ../src/driver.f\n")) as run:
        check(configured_tests.reads_change(driver, {"/src/driver.f"}), "keep a changed source")
        run.assert_not_called()
        check(not configured_tests.reads_change(driver, {"/src/unrelated.h"}), "an unrelated Fortran driver")
        args = run.call_args[0][0]
        check("-cpp" in args and "-MF" not in args, "gfortran must write its dependencies to stdout")
    names = tests | {"foo_1", "foo_20", "bar_1", "bar_2", "bar_extra"}
    selected = tests | {"bar_1", "bar_2"}
    regex = configured_tests.test_regex(selected, names)
    check({name for name in names if re.match(regex, name)} == selected,
          "only complete families share a regex, got %s" % regex)
    check(configured_tests.test_regex(set(), names) == "NONE", "empty filter skips CTest")


def test_output_encoding():
    sel = Selection("targets", ["adjoint", "bdcsvd"])
    check(sel.targets_file == "adjoint\nbdcsvd\n",
          "target list is newline separated, got %r" % sel.targets_file)
    check(sel.regex_file == "^(adjoint|bdcsvd)(_[0-9]+)?$\n",
          "regex matches every part, got %r" % sel.regex_file)

    sel = Selection("targets", ["adjoint"], ctest_names=["x_ok", "x_ko"])
    check(sel.targets_file == "adjoint\n",
          "CTest-only names stay out of the target list, got %r" % sel.targets_file)
    check(sel.regex_file == "^(adjoint|x_ko|x_ok)(_[0-9]+)?$\n",
          "CTest-only names join the regex, got %r" % sel.regex_file)

    check(Selection("all").targets_file == "buildtests\n", "full mode builds everything")
    # buildtests does not aggregate a bare add_executable, so full mode has to
    # name those targets or they stop being compiled.
    check(Selection("all", standalone=["bug1213"]).targets_file == "buildtests\nbug1213\n",
          "full mode names the targets buildtests omits, got %r"
          % Selection("all", standalone=["bug1213"]).targets_file)
    check(Selection("all").regex_file == "ALL\n", "full mode runs everything")
    check(Selection("none").targets_file == "NONE\n", "empty mode builds nothing")
    check(Selection("none").regex_file == "NONE\n", "empty mode runs nothing")


def test_git_rename_paths():
    root = tempfile.mkdtemp(prefix="eigen-affected-git-")
    try:
        old_path = os.path.join(root, "Eigen", "src", "Old.h")
        new_path = os.path.join(root, "Eigen", "src", "New.h")
        os.makedirs(os.path.dirname(old_path))
        with open(old_path, "w") as handle:
            handle.write("// test\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "Eigen/src/Old.h"], cwd=root, check=True)
        subprocess.run(
            ["git", "-c", "user.name=Eigen Tests", "-c", "user.email=eigen@example.com",
             "commit", "-qm", "base"],
            cwd=root,
            check=True,
        )
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        os.rename(old_path, new_path)
        subprocess.run(
            ["git", "add", "Eigen/src/Old.h", "Eigen/src/New.h"], cwd=root, check=True
        )
        subprocess.run(
            ["git", "-c", "user.name=Eigen Tests", "-c", "user.email=eigen@example.com",
             "commit", "-qm", "rename"],
            cwd=root,
            check=True,
        )
        changed = changed_files_from_git(root, base)
        check(changed == ["Eigen/src/New.h", "Eigen/src/Old.h"],
              "renames expose both paths, got %s" % changed)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_git_shallow_base():
    """The diff works in a depth-1 clone that fetched only the base, as CI does."""
    root = tempfile.mkdtemp(prefix="eigen-affected-shallow-")
    try:
        source = os.path.join(root, "source")
        os.makedirs(source)
        git = ["git", "-c", "user.name=Eigen Tests", "-c", "user.email=eigen@example.com"]
        subprocess.run(["git", "init", "-q"], cwd=source, check=True)
        for name in ("Base.h", "Middle.h", "Head.h"):
            with open(os.path.join(source, name), "w") as handle:
                handle.write("// test\n")
            subprocess.run(["git", "add", name], cwd=source, check=True)
            subprocess.run(git + ["commit", "-qm", name], cwd=source, check=True)
        base = subprocess.run(
            ["git", "rev-parse", "HEAD~2"], cwd=source, check=True, capture_output=True, text=True
        ).stdout.strip()
        clone = os.path.join(root, "clone")
        subprocess.run(["git", "clone", "-q", "--depth=1", "file://" + source, clone], check=True)
        # Fetching an unadvertised SHA over file:// needs protocol v2, whatever the user's git config says.
        subprocess.run(["git", "-c", "protocol.version=2", "fetch", "-q", "--depth=1", "origin", base], cwd=clone,
                       check=True)
        changed = changed_files_from_git(clone, base)
        check(changed == ["Head.h", "Middle.h"],
              "a shallow clone with only the base diffs against it, got %s" % changed)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_git_merge_base():
    """With history, the diff is three-dot: a commit on the base branch alone does not count."""
    root = tempfile.mkdtemp(prefix="eigen-affected-merge-base-")
    try:
        git = ["git", "-c", "user.name=Eigen Tests", "-c", "user.email=eigen@example.com"]

        def commit(name):
            with open(os.path.join(root, name), "w") as handle:
                handle.write("// test\n")
            subprocess.run(["git", "add", name], cwd=root, check=True)
            subprocess.run(git + ["commit", "-qm", name], cwd=root, check=True)

        subprocess.run(["git", "init", "-q", "-b", "target"], cwd=root, check=True)
        commit("Base.h")
        subprocess.run(["git", "checkout", "-qb", "topic"], cwd=root, check=True)
        commit("Topic.h")
        subprocess.run(["git", "checkout", "-q", "target"], cwd=root, check=True)
        commit("Target.h")
        changed = changed_files_from_git(root, "target", "topic")
        check(changed == ["Topic.h"], "changes on the base branch alone are not selected, got %s" % changed)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_real_tree():
    """Properties that must hold against the checked-out tree."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(root, "Eigen", "src")):
        print("skipping real-tree checks: not an Eigen source tree")
        return
    graph = IncludeGraph(root)
    registered = test_registrations(graph)
    source_targets = registered.targets
    check(len(source_targets) > 200,
          "real tree has many test sources, got %d" % len(source_targets))

    # Manual add_executable targets are named explicitly in full-suite selection.
    # Both redux_bounded_compile targets are dependencies of redux_bounded; bug1213 and
    # ulp_accuracy have no aggregate. Asserted as an exact set, because a
    # name that reaches this set without belonging in it makes the build jobs'
    # "not configured in this build" diagnostic permanently non-empty.
    compile_targets = {"redux_bounded_compile", "redux_bounded_compile_vectorized"}
    check(registered.standalone == {"bug1213", "ulp_accuracy", "dense_storage_compile"} | compile_targets,
          "unexpected standalone target set, got %s" % sorted(registered.standalone))
    if "test/bug1213.cpp" in graph.files:
        check("\nbug1213\n" in full_suite(graph, []).targets_file,
              "full mode names bug1213, got %r" % full_suite(graph, []).targets_file)

    check(compile_targets <= set(full_suite(graph, []).targets_file.splitlines()),
          "full mode names both bounded compile targets")
    sel = select(graph, ["test/redux_bounded_compile.cpp"])
    check(sel.mode == "targets" and sel.targets == compile_targets,
          "compile regression source selects both targets, got %s (%s)"
          % (sorted(sel.targets), sel.mode))
    sel = select(graph, ["test/redux_bounded_compile_vectorized.cpp"])
    check(sel.mode == "targets" and sel.targets == {"redux_bounded_compile_vectorized"},
          "compile regression wrapper selects only its target, got %s (%s)"
          % (sorted(sel.targets), sel.mode))

    sel = select(graph, ["test/dense_storage_compile.cpp"])
    check(sel.targets == {"dense_storage_compile"}, "select the object library compile check")
    sel = select(graph, ["test/blas_vendor_header.h"])
    check(sel.targets == {"blas_vendor_header"}, "resolve the macro include of the vendor header")

    # Only existing BLAS and LAPACK C++ sources skip the full suite.
    sources = ["blas/level3_impl.h", "lapack/double.cpp"]
    check(configuration_inputs(graph, sources) == sources, "refine existing BLAS and LAPACK sources")
    for path in ("blas/testing/runblastest.sh", "lapack/testing/dtest_large.in", "blas/deleted.cpp", "Eigen/Version"):
        check(configuration_inputs(graph, sources + [path]) == [], "preserve full rebuild for " + path)

    # test/buildsystem/ is under a test root but is not part of this build.
    check(not any(rel.startswith("test/buildsystem/") for rel in source_targets),
          "no buildsystem fixture is registered, got %s"
          % sorted(rel for rel in source_targets if rel.startswith("test/buildsystem/")))

    # The GPU tests are registered as .cu through EIGEN_ADD_TEST_FILENAME_EXTENSION.
    # Configurations without CUDA report them as unconfigured; dropping them from
    # the mapping instead would report that no test is affected at all.
    if "test/gpu_basic.cu" in graph.files:
        check(source_targets.get("test/gpu_basic.cu") == "gpu_basic",
              "test/gpu_basic.cu maps to gpu_basic, got %s"
              % source_targets.get("test/gpu_basic.cu"))
        sel = select(graph, ["test/gpu_common.h"])
        check(sel.mode == "targets" and "gpu_basic" in sel.targets,
              "test/gpu_common.h reaches gpu_basic, got %s (%s)"
              % (sorted(sel.targets), sel.mode))

    # Every GPU module test is registered by a call the parser can see, so a
    # source added without a registration reaches the error path.
    gpu_dir = os.path.join(root, "contrib", "test", "GPU")
    if os.path.isdir(gpu_dir):
        gpu_sources = sorted("contrib/test/GPU/" + name for name in os.listdir(gpu_dir)
                             if name.endswith(".cpp"))
        unmapped = [rel for rel in gpu_sources if rel not in source_targets]
        check(gpu_sources and not unmapped,
              "every GPU test source is registered, got %s unmapped of %d"
              % (unmapped, len(gpu_sources)))
        check(source_targets.get("contrib/test/GPU/cusolver_svd.cpp") == "cusolver_svd",
              "a foreach-registered GPU test maps to its target, got %s"
              % source_targets.get("contrib/test/GPU/cusolver_svd.cpp"))
        probe = os.path.join(gpu_dir, "affected_tests_probe.cpp")
        with open(probe, "w") as handle:
            handle.write('#include "gpu_test_helpers.h"\n')
        try:
            sel = select(IncludeGraph(root), ["contrib/test/GPU/affected_tests_probe.cpp"])
            check(sel.mode == "error",
                  "an unregistered GPU source fails selection, got %s" % sel.mode)
        finally:
            os.remove(probe)

    # The compile-failure suite must stay reachable: it is filtered out by any
    # -R regex that does not name it.
    check(len(registered.failtests) > 50,
          "real tree registers the failtest suite, got %d" % len(registered.failtests))
    sel = select(graph, sorted(registered.failtests)[:1])
    check(sel.mode == "targets" and sel.ctest_names,
          "a changed failtest selects CTest names, got %s (%s)" % (sel.mode, sel.reasons))

    # Every include that names a file in the scanned roots resolves to one.
    unresolved = sorted({(rel, spelling) for rel in graph.files
                         for spelling in INCLUDE_RE.findall(graph.read_text(rel))
                         if any(f == spelling or f.endswith("/" + spelling) for f in graph.files)
                         and not graph.resolve(rel, spelling)})
    check(not unresolved, "in-tree includes resolve, got %s" % unresolved[:10])
    if "contrib/test/tensor_ifft.cpp" in graph.files:
        sel = select(graph, ["contrib/Eigen/src/Tensor/TensorFFT.h"], max_fraction=1.0)
        check(sel.mode == "targets" and "tensor_ifft" in sel.targets,
              "TensorFFT.h reaches tensor_ifft through <Eigen/Tensor>, got %s (%s)"
              % (sorted(sel.targets), sel.mode))

    # main.h is a hub: changing it must run everything.
    sel = select(graph, ["test/main.h"])
    check(sel.mode == "all", "test/main.h runs the full suite, got %s" % sel.mode)

    # Private implementation headers may legitimately move.  While present,
    # they must reach their focused test; broadening to the full suite is safe.
    selections = []
    for path, target in (("Eigen/src/Eigenvalues/RealQZ.h", "real_qz"),
                         ("Eigen/src/SVD/BDCSVD.h", "bdcsvd")):
        if path not in graph.files:
            print("skipping real-tree check for absent private header %s" % path)
            continue
        sel = select(graph, [path])
        selections.append(sel)
        check(sel.mode in ("targets", "all"), "%s yields safe coverage, got %s" % (path, sel.mode))
        if sel.mode == "targets":
            check(target in sel.targets, "%s selects %s" % (path, target))

    # Every selected name must come from a real CMake registration.
    registered_targets = set(source_targets.values())
    for sel in selections:
        unknown = sorted(t for t in sel.targets if t not in registered_targets)
        check(not unknown, "selected names are test sources, got %s" % unknown)


def main():
    root = tempfile.mkdtemp(prefix="eigen-affected-")
    try:
        build_fixture(root)
        test_fixture_graph(root)
        test_buildsystem_fixtures(root)
        test_failtests(root)
        test_cuda_registrations(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    test_foreach_registrations()
    test_include_dirs()
    test_output_encoding()
    test_configured_selection()
    test_git_rename_paths()
    test_git_shallow_base()
    test_git_merge_base()
    test_real_tree()

    if FAILURES:
        print("\n%d check(s) failed" % len(FAILURES))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
