#!/usr/bin/env python3
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Resolve affected tests after a Linux Ninja build has been configured.

Run from the build directory. The CMake File API gives the targets and their
libraries. The compiler supplies the includes for each actual translation
unit, including the defines for this backend and split part.
"""

import collections
import concurrent.futures
import functools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from tidy_compile_db import arguments_of


@functools.lru_cache(maxsize=16384)
def absolute_path(directory, path):
    # Most of the dependencies of the split parts are the same headers.
    return os.path.normpath(os.path.join(directory, path))


def reads_change(entry, changed):
    """Keep a compile on any uncertainty, including a broken include."""
    directory = entry["directory"]
    source = absolute_path(directory, entry["file"])
    if source in changed:
        return True
    args = arguments_of(entry)
    # Never send make dependencies to the original object file.
    out = args.index("-o")
    del args[out:out + 2]
    args.remove("-c")
    if entry["file"].endswith(".f"):
        args.append("-cpp")  # gfortran requires preprocessing for -M.
    # With -o removed, -M defaults to stdout. gfortran treats -MF - as
    # a literal filename shared by all the parallel probes.
    result = subprocess.run(args + ["-M", "-MT", "deps"],
                            cwd=directory, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    rule = result.stdout.replace("\\\n", " ").rstrip()
    if result.returncode or not rule.startswith("deps: ") or "\n" in rule:
        print("Keeping %s: dependency scan failed" % entry["file"], file=sys.stderr)
        return True
    # A project path may contain '..'. Fall back for make escapes rather
    # than interpreting a partial filename as evidence of independence.
    if "\\" in rule or "$" in rule:
        return True
    paths = {absolute_path(directory, path) for path in rule[6:].split()}
    return source not in paths or not changed.isdisjoint(paths)


def load_targets():
    reply = Path(".cmake/api/v1/reply")
    index = json.loads(max(reply.glob("index-*.json")).read_text())
    model = json.loads((reply / index["reply"]["codemodel-v2"]["jsonFile"]).read_text())
    config, = model["configurations"]
    targets = {}
    for ref in config["targets"]:
        target = json.loads((reply / ref["jsonFile"]).read_text())
        targets[target["name"]] = target
    return model["paths"]["source"], targets


def compiles(target):
    return any("compileGroupIndex" in source for source in target.get("sources", []))


def affected_targets(source_dir, targets, commands, changed, jobs, names):
    """Return build targets and CTest names, with both halves of each failtest.

    The CTest names are None when the selection needs the full suite.
    """
    by_id = {target["id"]: name for name, target in targets.items()}

    def dependencies(target):
        return {by_id[dep["id"]] for dep in target.get("dependencies", [])}

    def compiled_dependencies(name):
        # Descend through aggregates that compile nothing, such as buildtests_lapack and doc.
        found, seen, stack = set(), set(), [name]
        while stack:
            for dep in dependencies(targets[stack.pop()]) - seen:
                seen.add(dep)
                if compiles(targets[dep]):
                    found.add(dep)
                else:
                    stack.append(dep)
        return found

    tests = compiled_dependencies("buildtests")
    failtests = compiled_dependencies("buildfailtests") if "buildfailtests" in targets else set()
    if not tests or ("buildfailtests" in targets and not failtests):
        raise ValueError("missing test dependencies in the CMake File API reply")
    # Include standalone link regressions and compile-only object libraries.
    standalone = {name for name, target in targets.items()
                  if target["paths"]["source"] in ("test", "contrib/test")
                  and target["type"] in ("EXECUTABLE", "OBJECT_LIBRARY")} - tests - failtests
    consumers = collections.defaultdict(set)
    relevant = tests | standalone | failtests
    stack = list(relevant)
    while stack:
        name = stack.pop()
        for dep in dependencies(targets[name]):
            # add_dependencies also orders independent compile regressions.
            # Only a library contributes code to the consuming target. An
            # object library can make up all of it, as tmglib_obj does for tmglib.
            if targets[dep]["type"] not in ("STATIC_LIBRARY", "SHARED_LIBRARY", "OBJECT_LIBRARY"):
                continue
            consumers[dep].add(name)
            if dep not in relevant:
                relevant.add(dep)
                stack.append(dep)

    probes = []
    sources = collections.defaultdict(set)
    for entry in commands:
        args = arguments_of(entry)
        output = args[args.index("-o") + 1]
        match = re.search(r"(?:^|/)CMakeFiles/([^/]+)\.dir/", output)
        if not match or match[1] not in relevant:
            continue
        name = match[1]
        sources[name].add(absolute_path(entry["directory"], entry["file"]))
        probes.append((name, entry))

    # Validate the join against CMake. A missing command must never mean
    # that its source has no dependencies. The File API gives a source
    # outside the source tree, such as DUCC's, as an absolute path.
    with_objects = {name for dep in relevant if targets[dep]["type"] == "OBJECT_LIBRARY" for name in consumers[dep]}
    for name in relevant:
        expected = {absolute_path(source_dir, s["path"])
                    for s in targets[name].get("sources", []) if "compileGroupIndex" in s}
        if not (expected or name in with_objects) or expected != sources[name]:
            raise ValueError("incomplete compilation database for " + name)

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = pool.map(lambda item: reads_change(item[1], changed), probes)
        affected = {name for (name, _), hit in zip(probes, results) if hit}

    stack = list(affected)
    while stack:
        for name in consumers[stack.pop()] - affected:
            affected.add(name)
            stack.append(name)

    # A test target can run under other CTest names, as the reference LAPACK
    # drivers do in LAPACK-<driver>_<input>. Never drop those tests.
    unnamed = affected & tests - names
    if unnamed:
        print("Selecting the full suite: no CTest test is named after %d affected targets, such as %s"
              % (len(unnamed), ", ".join(sorted(unnamed)[:3])), file=sys.stderr)
        return {"buildtests"} | standalone, None

    pairs = {name[:-3] for name in affected & failtests}
    checks = {name for name in failtests if name[:-3] in pairs}
    return affected & (tests | standalone), (affected & tests) | checks


def test_regex(selected, names):
    """Compact complete split families to stay below CTest's regex limit."""
    if not selected:
        return "NONE"
    groups = collections.defaultdict(set)
    for name in names:
        groups[re.sub(r"_[0-9]+$", "", name)].add(name)
    patterns = []
    for prefix, group in sorted(groups.items()):
        if len(group) > 1 and group <= selected:
            patterns.append(re.escape(prefix) + "_[0-9]+")
            if prefix in group:
                patterns.append(re.escape(prefix))
        else:
            patterns.extend(map(re.escape, sorted(group & selected)))
    return "^(%s)$" % "|".join(patterns)


def ctest_names(*args):
    data = subprocess.check_output(["ctest", "--show-only=json-v1", *args])
    return {test["name"] for test in json.loads(data)["tests"]}


if __name__ == "__main__":
    source_dir, targets = load_targets()
    commands = json.loads(Path("compile_commands.json").read_text())
    paths = json.loads(Path(sys.argv[1]).read_text())
    changed = {os.path.join(source_dir, path) for path in paths}
    names = ctest_names()
    build, tests = affected_targets(source_dir, targets, commands, changed, int(sys.argv[2]), names)
    if tests is None:
        regex = "ALL"
    else:
        regex = test_regex(tests, names)
        # Check CTest's own regex engine and size limits, without automatic fixtures.
        if tests and ctest_names("-R", regex, "-FA", ".*") != tests:
            raise ValueError("CTest filter does not match the selected targets")
    print("Configured selection: %d build targets, %s tests" % (len(build), "all" if tests is None else len(tests)))
    Path("affected-targets.txt").write_text("".join(name + "\n" for name in sorted(build)))
    Path("affected-regex.txt").write_text(regex + "\n")
