#!/usr/bin/env python3
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Run clang-tidy on the lines an edit added.

``.clang-tidy`` is the authority on the conventions clang-tidy can express, so
rather than restate them this hook runs the real thing on the edited file and
reports only diagnostics on added lines (``--line-filter``).  Without that
restriction the checks would be unusable interactively: ``Eigen/src`` holds
~4100 ``typedef``s, and whole-file output buries the two lines just written.

Editing a header under ``Eigen/src`` cannot be compiled directly — the module's
``InternalHeaderCheck.h`` ``#error``s out — so a driver includes the module
umbrella first and then the edited header.  The umbrella name is read from the
``#error "Please include <X>"`` directive.  This mirrors what
``ci/scripts/run-clang-tidy.sh`` does for merge requests.  Including the edited
header explicitly also covers a new header that the umbrella does not export
yet.  If the umbrella includes the header only when a backend macro is
defined, as ``Eigen/LU`` does ``PartialPivLU_LAPACKE.h`` under
``EIGEN_USE_LAPACKE`` and ``contrib/Eigen/FFT`` does ``fftw_impl.h`` under
``EIGEN_FFTW_DEFAULT``, the driver defines it first; ``--gate-macros`` prints
those macros for the CI script.

LLVM's ``clang-tidy-diff.py`` cannot replace this routing: it invokes changed
headers directly, which trips Eigen's internal-header guard, and a PostToolUse
payload is not a unified diff.

``--hook HARNESS`` runs it as a PostToolUse hook of Claude Code or Codex
(``agent_hooks.py``): after an edit it lints the lines the edit added, and
after a shell command that committed, the lines the commit added.

No compilation database is required: ``-std=c++14 -I<repo>`` parses any file
in the C++14 trees, with ``test/`` added for the test sources and
``contrib/`` for the contrib ones, which keeps the hook usable in a
fresh checkout with no build directory.

The hook fails open — a missing clang-tidy, an unparsable file, a translation
unit that does not compile, or any unexpected error exits 0 rather than blocking
the harness. Only real findings on added lines block.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_hooks import add_hook_arguments, answer, tool_calls  # noqa: E402
from style_common import (REPO_ROOT, diff_added_lines, git, hook_commit_added, hook_edit_snippets,  # noqa: E402
                          hook_post_image_and_added, is_cxx_path, line_filter_json)

# Parsing an umbrella costs about a second, so keep the hook off trees whose
# conventions these checks do not describe (bench/, doc/ examples).
# unsupported/Eigen/ is kept for the legacy umbrella shims that still live
# there; the implementation tree itself is contrib/, which has no shims and
# so needs the src-tree rules.
CHECKED_TREES = ("Eigen/", "contrib/Eigen/", "unsupported/Eigen/", "test/", "contrib/test/", "failtest/", "blas/",
                 "lapack/")
SRC_TREES = ("Eigen/src/", "contrib/Eigen/src/")
# Modules whose umbrella needs a third-party header we cannot assume is present.
EXTERNAL_DEP_MODULES = ("AccelerateSupport", "CholmodSupport", "KLUSupport", "MetisSupport",
                        "PaStiXSupport", "PardisoSupport", "SPQRSupport", "SuperLUSupport",
                        "UmfPackSupport")
PLEASE_INCLUDE = re.compile(r'"Please include ([^ "]+)')
ISA_BACKEND = re.compile(r"/arch/(?!Default/)[^/]+/")
# Macros a user defines to select an optional backend: EIGEN_USE_LAPACKE and the
# like, and the FFT module's EIGEN_FFTW_DEFAULT and siblings.  Macros that the
# compiler or the target sets, such as EIGEN_GPUCC or EIGEN_VECTORIZE_AVX, are
# not among them: defining one would misconfigure the module.
BACKEND_MACRO = r"(EIGEN_USE_\w+|EIGEN_\w+_DEFAULT)"
GATE_CONDITION = re.compile(
    r"#\s*(?:ifdef\s+{0}|(?:el)?if\s+defined(?:\s*\(\s*{0}\s*\)|\s+{0}))$".format(BACKEND_MACRO))
TIMEOUT_SECONDS = 30
# The files one commit-time hook run lints: each takes up to TIMEOUT_SECONDS,
# and .claude/settings.json and .codex/hooks.json give the whole hook 300 s.
HOOK_MAX_FILES = 8


def module_of(rel_path):
    """Return the ``Eigen/src/<Module>`` name owning ``rel_path``, else None."""
    m = re.match(r"^(?:contrib/)?Eigen/src/([^/]+)/", rel_path)
    return m.group(1) if m else None


def umbrella_for(rel_path, root=REPO_ROOT):
    """Return the module umbrella to include when linting a src-tree header.

    The source of truth is the ``#error "Please include <X>"`` directive on the
    header itself or on its sibling ``InternalHeaderCheck.h``; the
    ``<root>/<Module>`` heuristic covers arch-specific backends nested deeper
    than the module root, which carry no directive of their own.
    """
    module = module_of(rel_path)
    if module is None or module in EXTERNAL_DEP_MODULES:
        return None
    for candidate in (rel_path, os.path.join(os.path.dirname(rel_path), "InternalHeaderCheck.h")):
        try:
            with open(os.path.join(root, candidate), encoding="utf-8", errors="replace") as handle:
                hit = PLEASE_INCLUDE.search(handle.read())
        except OSError:
            continue
        if hit and os.path.isfile(os.path.join(root, hit.group(1))):
            return hit.group(1)
    fallback = ("contrib/Eigen/" if rel_path.startswith("contrib/") else "Eigen/") + module
    return fallback if os.path.isfile(os.path.join(root, fallback)) else None


def gate_macros(umbrella, rel_path, root=REPO_ROOT):
    """Return the backend macros ``umbrella`` needs defined to include ``rel_path``.

    ``Eigen/LU`` includes ``PartialPivLU_LAPACKE.h``, and the
    ``lapacke_helpers.h`` that declares its ``lapack_int``, only inside
    ``#ifdef EIGEN_USE_LAPACKE``; without the macro the header does not
    compile.  ``contrib/Eigen/FFT`` likewise includes ``pocketfft_impl.h``,
    after the ``<pocketfft_hdronly.h>`` it needs, only in its ``#elif defined
    EIGEN_POCKETFFT_DEFAULT`` arm.

    Only a ``BACKEND_MACRO`` tested alone counts: ``#ifdef X``, ``#if defined
    X`` or ``#if defined(X)``.  An ``#elif`` arm of that form counts when every
    earlier arm of its chain also does, because those macros stay undefined
    unless the driver defines them; an ``#else`` arm never counts.
    """
    target = os.path.relpath(rel_path, os.path.dirname(umbrella))
    try:
        with open(os.path.join(root, umbrella), encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return []

    def gate_of(directive):
        gate = GATE_CONDITION.match(directive)
        return gate and next(macro for macro in gate.groups() if macro)

    # One (macro the open arm needs, macros of the chain's earlier arms) pair per
    # open #if; the second is None once an earlier arm tested anything else.
    stack = []
    for line in lines:
        directive = re.sub(r"/\*.*?\*/|//.*", "", line).strip()
        if re.match(r"#\s*if", directive):
            stack.append((gate_of(directive), ()))
        elif re.match(r"#\s*elif", directive) and stack:
            gate, earlier = stack[-1]
            earlier = earlier + (gate,) if gate and earlier is not None else None
            stack[-1] = (gate_of(directive) if earlier is not None else None, earlier)
        elif re.match(r"#\s*else", directive) and stack:
            stack[-1] = (None, None)
        elif re.match(r"#\s*endif", directive) and stack:
            stack.pop()
        else:
            include = re.match(r'#\s*include\s*"([^"]+)"', directive)
            if include and os.path.normpath(include.group(1)) == target:
                macros = [gate for gate, _ in stack if gate]
                # Defining a macro an earlier arm tests would select that arm.
                excluded = {macro for _, earlier in stack if earlier for macro in earlier}
                return [] if excluded.intersection(macros) else macros
    return []


def cuda_include_dir(default_root="/usr/local/cuda"):
    """Include directory of an installed CUDA toolkit, or None if there is none.

    Every header in the GPU module that includes ``GpuSupport.h`` reaches
    ``<cuda_runtime.h>``. Without it clang drops the include and every
    declaration behind it, leaving an AST too truncated to check the module
    against; with it the header is checked like any other.

    ``default_root`` is where the toolkit is looked for once the environment
    names none; a test passes a directory that holds no toolkit so the
    negative case does not depend on the host.
    """
    roots = [os.environ.get(name) for name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH")]
    roots.append(default_root)
    for root in roots:
        if root and os.path.isfile(os.path.join(root, "include", "cuda_runtime.h")):
            return os.path.join(root, "include")
    return None


def compile_args(rel_path, root=REPO_ROOT):
    """Include paths sufficient to parse ``rel_path`` without a compile database.

    Test sources reach ``main.h`` through ``test/``; the contrib ones also
    include their module umbrellas as ``<Eigen/Tensor>``, which resolves only
    with ``contrib/`` on the path.  These are the directories
    ``contrib/test/CMakeLists.txt`` adds for them.
    """
    args = ["-std=c++14", "-I" + root]
    if rel_path.startswith(("test/", "contrib/test/")):
        args += ["-I" + os.path.join(root, "test")]
    if rel_path.startswith("contrib/test/"):
        args += ["-I" + os.path.join(root, "contrib")]
    cuda = cuda_include_dir()
    if cuda:
        args += ["-isystem", cuda]
    return args


def tidy_target(rel_path, tmpdir, root=REPO_ROOT):
    """Return the path clang-tidy should be pointed at, or None to skip.

    Source files are linted directly; src-tree headers go through a generated
    driver that includes their module umbrella followed by the header itself.
    """
    if rel_path.startswith(SRC_TREES) or not os.path.splitext(rel_path)[1]:
        include = umbrella_for(rel_path, root) if rel_path.startswith(SRC_TREES) else rel_path
        if include is None:
            return None
        driver = os.path.join(tmpdir, "tidy_driver_" + rel_path.replace("/", "_") + ".cpp")
        with open(driver, "w", encoding="utf-8") as handle:
            # Skip arch/<ISA>/ headers, as run-clang-tidy.sh does: their macro
            # (EIGEN_USE_SYCL) needs a toolchain this host does not have.
            if rel_path.startswith(SRC_TREES) and not ISA_BACKEND.search(rel_path):
                for macro in gate_macros(include, rel_path, root):
                    handle.write("#define %s\n" % macro)
            handle.write("#include <%s>\n" % include)
            if rel_path.startswith(SRC_TREES):
                handle.write("#include <%s>\n" % rel_path)
        return driver
    if os.path.splitext(rel_path)[1].lower() in (".cpp", ".cc", ".cxx"):
        return os.path.join(root, rel_path)
    return None  # a .h outside the src trees has no reliable standalone TU


def run_clang_tidy(per_file, root=REPO_ROOT, tidy=None):
    """Lint the added lines of each file in ``per_file``.

    Returns (diagnostics, skipped): ``diagnostics`` are clang-tidy's warning
    lines, ``skipped`` a list of (path, reason) for files that could not be
    checked.  A file whose translation unit does not compile is one of those:
    clang-tidy emits no useful check output for it, and reporting it as clean
    would claim a check that never ran.
    """
    tidy = shutil.which(tidy or "clang-tidy")
    if tidy is None:
        return None, []
    diagnostics, skipped = [], []
    with tempfile.TemporaryDirectory() as tmpdir:
        for rel_path, added in sorted(per_file.items()):
            if not added or not is_cxx_path(rel_path) or not rel_path.startswith(CHECKED_TREES):
                continue
            target = tidy_target(rel_path, tmpdir, root)
            if target is None:
                skipped.append((rel_path, "no standalone translation unit"))
                continue
            cmd = [tidy, "--quiet",
                   "--config-file=" + os.path.join(root, ".clang-tidy"),
                   "--header-filter=" + re.escape(rel_path),
                   "--line-filter=" + line_filter_json({rel_path: added}),
                   target, "--"] + compile_args(rel_path, root)
            try:
                done = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
            except OSError:
                skipped.append((rel_path, "clang-tidy could not be run"))
                continue
            except subprocess.TimeoutExpired:
                skipped.append((rel_path, "clang-tidy timed out after %ds" % TIMEOUT_SECONDS))
                continue
            broke = False
            output = "\n".join(part for part in (done.stdout, done.stderr) if part)
            for line in output.splitlines():
                if not re.search(r": (warning|error): ", line):
                    continue
                if "clang-diagnostic-error" in line or ": error: " in line:
                    broke = True
                    continue
                diagnostics.append(re.sub(r"^" + re.escape(root) + "/", "", line))
            if broke:
                skipped.append((rel_path, "translation unit did not compile"))
            elif done.returncode != 0:
                skipped.append((rel_path, "clang-tidy failed"))
    return diagnostics, skipped


def hook_targets(harness, payload):
    """Return (targets, unchecked) for the lines a hook payload's edits, or the
    commit its shell command made, added: ``targets`` is {root: {rel_path:
    added line numbers}}, and ``unchecked`` a list of (rel_path, reason) for
    committed files the hook leaves out."""
    targets, unchecked = {}, []
    for call in tool_calls(harness, payload):
        for root, per_file in hook_commit_added(call, hook="clang-tidy"):
            paths = sorted(path for path in per_file if is_cxx_path(path) and path.startswith(CHECKED_TREES))
            # clang-tidy reads the work tree, where an edit made since the
            # commit moves the lines the commit's numbers name.
            changed = set()
            if paths:
                changed = set(git(root, "diff", "--name-only", "HEAD", "--", *paths).stdout.splitlines())
            unchecked += [(path, "changed since the commit") for path in paths if path in changed]
            paths = [path for path in paths if path not in changed]
            budget = HOOK_MAX_FILES - sum(len(files) for files in targets.values())
            paths, over_limit = paths[:budget], paths[budget:]
            unchecked += [(path, "over the hook's %d-file limit" % HOOK_MAX_FILES) for path in over_limit]
            for path in paths:
                targets.setdefault(root, {}).setdefault(path, set()).update(per_file[path])
        rel_path, snippets = hook_edit_snippets(call)
        if rel_path is None or not is_cxx_path(rel_path) or not rel_path.startswith(CHECKED_TREES):
            continue
        _, added, exact = hook_post_image_and_added(call, rel_path, snippets)
        # Without real line numbers a line filter would point at the wrong
        # lines; silence beats a misplaced diagnostic.
        # One patch can update a file in two sections: keep the lines of both.
        if exact and added:
            targets.setdefault(REPO_ROOT, {}).setdefault(rel_path, set()).update(added)
    return targets, unchecked


def unchecked_notice(unchecked):
    """One line naming the files that were not checked, grouped by reason."""
    reasons = {}
    for path, reason in unchecked:
        reasons.setdefault(reason, []).append(path)
    return "clang-tidy: not checked — " + "; ".join(
        "%s (%s)" % (", ".join(paths[:4] + (["..."] if len(paths) > 4 else [])), reason)
        for reason, paths in reasons.items())


def run_hook_mode(harness="claude", tidy=None):
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    targets, unchecked = hook_targets(harness, payload)
    diagnostics, checked = [], []
    for root, per_file in targets.items():
        found, skipped = run_clang_tidy(per_file, root=root, tidy=tidy)
        diagnostics.extend(found or [])
        unchecked += [(path, "the translation unit did not compile") for path, reason in skipped
                      if reason == "translation unit did not compile"]
        checked.extend(sorted(per_file))
    if not diagnostics:
        # A header edited mid-refactor routinely fails to parse on its own,
        # so show the user a non-blocking notice rather than feeding the model
        # an error with no finding to act on.
        return answer(harness, notice=unchecked_notice(unchecked) if unchecked else "")
    names = checked[:4] + (["..."] if len(checked) > 4 else [])
    feedback = ["clang-tidy (%s) — added lines only:\n" % ", ".join(names)]
    feedback.extend("  %s\n" % line for line in diagnostics[:8])
    if len(diagnostics) > 8:
        feedback.append("  ... and %d more\n" % (len(diagnostics) - 8))
    if unchecked:
        feedback.append(unchecked_notice(unchecked) + "\n")
    feedback.append("Advisory: these are Eigen conventions from .clang-tidy; keep a flagged construct only if it is "
                    "justified, and say why at the construct.\n")
    return answer(harness, "".join(feedback))


def run_diff_mode(base, tidy=None):
    per_file = diff_added_lines(base)
    diagnostics, skipped = run_clang_tidy(per_file, tidy=tidy)
    if diagnostics is None:
        sys.stderr.write("%s not found; skipping.\n" % (tidy or "clang-tidy"))
        return 0
    for line in diagnostics:
        print(line)
    for rel_path, reason in skipped:
        print("%s: not checked (%s)" % (rel_path, reason))
    if diagnostics:
        print("\n%d clang-tidy finding(s) on added lines." % len(diagnostics))
    return 1 if diagnostics else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--diff", metavar="BASE", help="lint lines added since merge-base(BASE, HEAD)")
    add_hook_arguments(mode)
    mode.add_argument("--gate-macros", nargs=2, metavar=("UMBRELLA", "HEADER"),
                      help="print the backend macros UMBRELLA needs defined to include HEADER, one per line")
    parser.add_argument("-b", "--binary", metavar="CLANG_TIDY",
                        help="clang-tidy executable to use, as a PATH name or a full path "
                             "(e.g. clang-tidy-19 from LLVM's version-suffixed packages); "
                             "default: clang-tidy")
    args = parser.parse_args()
    if args.gate_macros:
        for macro in gate_macros(*args.gate_macros):
            print(macro)
        return 0
    if args.hook:
        try:
            return run_hook_mode(args.hook, tidy=args.binary)
        except Exception:
            return 0  # a broken hook must not block the harness
    if args.binary and shutil.which(args.binary) is None:
        # In diff mode an explicitly named binary that is absent is a usage
        # error; silently skipping would claim a check that never ran.  Hook
        # mode above keeps the fail-open contract instead.
        parser.error("--binary %s not found" % args.binary)
    return run_diff_mode(args.diff, tidy=args.binary)


if __name__ == "__main__":
    sys.exit(main())
