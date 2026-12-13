#!/usr/bin/env python3
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Run or replay paired Google Benchmark comparisons. See .agents/benchmarking.md."""

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

RANK = {6: 1, 9: 2, 24: 6}
VERDICTS = ("faster", "no regression", "small regression", "regression", "inconclusive")
NS = {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}
# Stay well below libstdc++'s regex state limit and the command-line length limit.
FILTER_BYTES = 16 * 1024


def classify(low, high, margin):
    if low > 1:
        return "faster"
    if high < 1 - margin:
        return "regression"
    if low < 1 - margin:
        return "inconclusive"
    return "small regression" if high < 1 else "no regression"


def summarize(pairs, margin):
    ratios = [a / b for a, b in pairs]
    ordered = sorted(ratios)
    k = RANK[len(pairs)]
    low, high = ordered[k - 1], ordered[-k]
    return dict(baseline_ns=median(a for a, _ in pairs), candidate_ns=median(b for _, b in pairs),
                ratios=ratios, low=low, speedup=median(ratios), high=high, verdict=classify(low, high, margin))


def timer(name):
    # Google Benchmark publishes manually timed results in the real_time column too.
    if {"real_time", "manual_time"}.intersection(name.split("/")):
        return "real_time"
    return "cpu_time"


def escape(name):
    # Google Benchmark compiles the filter as a POSIX extended regular expression, where a backslash
    # before an ordinary character is an error. re.escape also escapes spaces and "-".
    return re.sub(r"([\\^.$|?*+()\[{])", r"\\\1", name)


def batches(names, limit):
    batch = []
    size = 4  # ^(...)$
    for name in names:
        length = len(escape(name).encode("utf-8"))
        if 4 + length > limit:
            raise ValueError(f"benchmark name too long for a {limit}-byte filter: {name}")
        if batch and size + 1 + length > limit:
            yield batch
            batch = []
            size = 4
        size += length + bool(batch)  # One '|' between alternatives.
        batch.append(name)
    if batch:
        yield batch


def samples(path, repetitions):
    cases = defaultdict(dict)
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        # Google Benchmark exits 0 and leaves the file empty in both cases.
        raise ValueError(f"{path}: empty, the filter matched no case or did not compile, see benchmark.log")
    for row in json.loads(text)["benchmarks"]:
        if row.get("error_occurred") or row.get("skipped"):
            # SkipWithError writes error_message. SkipWithMessage writes skip_message.
            reason = row.get("error_message") or row.get("skip_message", "")
            raise ValueError(f"{path}: {row['name']} skipped or failed: {reason}")
        if row["run_type"] == "aggregate":
            continue
        name = row["run_name"]
        i = row["repetition_index"]
        value = row[timer(name)] * NS[row["time_unit"]]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path}: invalid time for {name}")
        if i in cases[name]:
            raise ValueError(f"{path}: duplicate {name} repetition {i}")
        cases[name][i] = value
    if not cases:
        raise ValueError(f"{path}: no benchmark repetitions")
    for name, values in cases.items():
        if len(values) != repetitions or values.keys() != set(range(repetitions)):
            raise ValueError(f"{path}: expected {repetitions} repetitions for {name}")
    return {name: list(values.values()) for name, values in cases.items()}


def compare(directory, settings, replay=False):
    def invoke(side, label, pattern, m, expected=None):
        path = directory / f"{label}-{side}.json"
        if not replay:
            command = [settings[side], f"--benchmark_filter={pattern}", f"--benchmark_repetitions={m}",
                       f"--benchmark_min_time={settings['min_time']}s", "--benchmark_out_format=json",
                       "--benchmark_report_aggregates_only=false", f"--benchmark_out={path}"]
            with (directory / "benchmark.log").open("a", encoding="utf-8") as log:
                print(json.dumps(command), file=log, flush=True)
                try:
                    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=log)
                except subprocess.CalledProcessError as error:
                    raise ValueError(f"{side} failed during {label}, see {log.name}") from error
        data = samples(path, m)
        if expected is not None and data.keys() != set(expected):
            raise ValueError(f"{path}: mismatched benchmark cases: {sorted(data.keys() ^ set(expected))}")
        return data

    def measure(names, stage, n, m, suffix):
        if not names:
            return
        if not replay:
            print(f"{stage} — cases {len(names)}, pairs {n}, repetitions per case {m}", file=sys.stderr)
        # Group only cases with the same fixed repetition count. A retry may select a strict subset.
        pattern = "^(" + "|".join(map(escape, names)) + ")$"
        pairs = {name: [] for name in names}
        for i in range(n):
            order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
            label = f"{stage}-m{m}{suffix}-{i + 1:02d}"
            times = {side: invoke(side, label, pattern, m, names) for side in order}
            for name in names:
                pairs[name].append((median(times["baseline"][name]), median(times["candidate"][name])))
        for name in names:
            results[name][stage] = summarize(pairs[name], settings["margin"])

    a = invoke("baseline", "pilot", settings["filter"], 10)
    b = invoke("candidate", "pilot", settings["filter"], 10, a)
    groups = defaultdict(list)
    results = {}
    for name in sorted(a):
        cv = max(stdev(x) / mean(x) for x in (a[name], b[name]))
        m = max(10, math.ceil((7 * cv / settings["margin"]) ** 2))
        limit = settings.get("max_repetitions")
        if limit is not None and m > limit:
            raise ValueError(f"{name} needs {m} repetitions (pilot CV {cv:.2%}), exceeding the limit of {limit}")
        groups[m].append(name)
        results[name] = dict(repetitions=m, pilot_cv=cv, timer=timer(name))
    # Older recordings have one file per side and pair for each repetition count.
    limit = settings.get("filter_bytes", math.inf)
    plan = []
    for m, group in groups.items():
        for index, names in enumerate(batches(group, limit), 1):
            suffix = f"-b{index}" if "filter_bytes" in settings else ""
            plan.append((m, suffix, names))
    for m, suffix, names in plan:
        measure(names, "initial", settings["pairs"], m, suffix)
    for m, suffix, names in plan:
        retry = [name for name in names if results[name]["initial"]["verdict"] == "inconclusive"]
        measure(retry, "retry", 24, m, suffix)
        confirm = [name for name in names if decision(results[name])["verdict"] == "small regression"]
        measure(confirm, "confirmation", settings["pairs"], m, suffix)
    return results


def decision(case):
    # Only the inconclusive-case retry replaces the initial decision.
    return case.get("retry", case["initial"])


def report(settings, results):
    final = {name: decision(case) for name, case in results.items()}
    counts = Counter(r["verdict"] for r in final.values())
    lines = ["# Paired benchmark comparison", "",
             f"Throughput loss margin {settings['margin'] * 100:g}%. Initial pairs {settings['pairs']}. "
             f"Minimum time {settings['min_time']} s per repetition.", "",
             " · ".join(f"{v.capitalize()} {counts[v]}" for v in VERDICTS), "",
             "Times are medians of run medians. Speedup is the median of paired ratios.", ""]
    if settings["baseline"] == settings["candidate"]:
        lines.extend(["**A/A control.** Both runs use the same executable path. "
                      "A measured difference can come from noise or bias.", ""])
    if any("confirmation" in case for case in results.values()):
        lines.extend(["Small regressions have a separate confirmation below. Counts use the original verdict.", ""])
    for title, rows in [("Results", final),
                        ("First rounds before retry", {k: v["initial"] for k, v in results.items() if "retry" in v}),
                        ("Small regression checks", {k: v["confirmation"] for k, v in results.items() if "confirmation" in v})]:
        if not rows:
            continue
        details = rows is not final or len(rows) > 20
        lines.extend([f"<details><summary>{title}</summary>" if details else f"## {title}", "",
                      "| Case | Timer | Pairs | Reps | Baseline ns | Candidate ns | Speedup [L, U] | Verdict |",
                      "|---|---|---:|---:|---:|---:|---|---|"])
        for name, r in rows.items():
            case = results[name]
            label = name.replace("|", r"\|")
            lines.append(f"| `{label}` | {case['timer']} | {len(r['ratios'])} | {case['repetitions']} | "
                         f"{r['baseline_ns']:.6g} | {r['candidate_ns']:.6g} | "
                         f"{r['speedup']:.4f}× [{r['low']:.4f}, {r['high']:.4f}] | {r['verdict']} |")
        lines.append("")
        if details:
            lines.extend(["</details>", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure two binaries in a new directory")
    run.add_argument("baseline", type=Path)
    run.add_argument("candidate", type=Path)
    run.add_argument("directory", type=Path)
    run.add_argument("--filter", default=".", help="Google Benchmark regular expression")
    run.add_argument("--pairs", type=int, choices=(6, 9), default=6, help="initial pairs (default 6)")
    run.add_argument("--margin", type=float, default=.035, help="fractional throughput loss (default 0.035)")
    run.add_argument("--min-time", type=float, default=.01, help="seconds per repetition (default 0.01)")
    run.add_argument("--max-repetitions", type=int, help="stop after the pilots if any case needs more repetitions")
    replay = commands.add_parser("report", help="read existing JSON without running binaries")
    replay.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    plan = directory / "settings.json"
    try:
        if args.command == "run":
            if not 0 < args.margin < 1 or not 0 < args.min_time < math.inf:
                parser.error("expected 0 < margin < 1 and a positive finite minimum time")
            if args.max_repetitions is not None and args.max_repetitions < 10:
                parser.error("the pilot requires at least 10 repetitions")
            settings = dict(baseline=str(args.baseline.resolve(strict=True)),
                            candidate=str(args.candidate.resolve(strict=True)), filter=args.filter,
                            pairs=args.pairs, margin=args.margin, min_time=args.min_time,
                            max_repetitions=args.max_repetitions, filter_bytes=FILTER_BYTES)
            directory.mkdir(parents=True)
            plan.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        else:
            settings = json.loads(plan.read_text(encoding="utf-8"))
        results = compare(directory, settings, replay=args.command == "report")
        markdown = report(settings, results)
        if args.command == "run":
            (directory / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            (directory / "report.md").write_text(markdown, encoding="utf-8")
        print(markdown, end="")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
