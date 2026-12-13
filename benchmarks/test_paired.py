#!/usr/bin/env python3
# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Run with python3 benchmarks/test_paired.py. No benchmark installation or timing needed."""

import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paired


def row(name, index, time):
    return dict(name=name, run_name=name, run_type="iteration", repetition_index=index,
                cpu_time=time, real_time=2 * time, time_unit="ns")


class PairedTest(unittest.TestCase):
    def test_cli(self):
        def run(command, **kwargs):
            options = dict(arg.split("=", 1) for arg in command[1:])
            path = Path(options["--benchmark_out"])
            self.assertEqual(options["--benchmark_min_time"], "0.02s")
            rows = [row("same", i, 100) for i in range(10)]
            path.write_text(json.dumps({"benchmarks": rows}), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp, patch("paired.subprocess.run", side_effect=run) as invoke:
            binary = Path(tmp) / "bench"
            binary.touch()
            output = Path(tmp) / "results"
            args = ["paired", "run", str(binary), str(binary), str(output), "--pairs", "9", "--min-time", ".02"]
            with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as stdout:
                paired.main()
                self.assertEqual(invoke.call_count, 2 + 2 * 9)
                markdown = (output / "report.md").read_text(encoding="utf-8")
                self.assertEqual(stdout.getvalue(), markdown)
                self.assertIn("Throughput loss margin 3.5%", markdown)
                self.assertIn("No regression 1", markdown)
                self.assertIn("A/A control", markdown)
                with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                    paired.main()  # Refuse to overwrite an earlier comparison.
            binary.unlink()
            (output / "results.json").unlink()
            (output / "report.md").unlink()
            with patch("sys.argv", ["paired", "report", str(output)]), patch("sys.stdout", io.StringIO()) as stdout:
                paired.main()
                self.assertEqual(stdout.getvalue(), markdown)
                self.assertEqual(invoke.call_count, 2 + 2 * 9)
                # Pre-batching recordings omit both the byte budget and batch number.
                plan = output / "settings.json"
                settings = json.loads(plan.read_text(encoding="utf-8"))
                del settings["filter_bytes"]
                plan.write_text(json.dumps(settings), encoding="utf-8")
                for path in output.glob("initial-*.json"):
                    path.rename(output / path.name.replace("-b1-", "-"))
                stdout.seek(0)
                stdout.truncate()
                paired.main()
                self.assertEqual(stdout.getvalue(), markdown)

    def test_verdict_boundaries(self):
        for low, high, expected in [(1.001, 1.01, "faster"), (1, 1.01, "no regression"),
                                    (.965, 1, "no regression"), (.965, .999, "small regression"),
                                    (.96, .965, "inconclusive"), (.95, .96, "regression")]:
            self.assertEqual(paired.classify(low, high, .035), expected)
        self.assertEqual(paired.classify(.965, .979, .02), "regression")

        # A 3.6% increase in time costs about 3.47% in throughput.
        self.assertEqual(paired.summarize([(100, 103.6)] * 6, .035)["verdict"], "small regression")

    def test_filter_budget(self):
        # Count the anchors, parentheses, separator, UTF-8 bytes and escaped metacharacters.
        names = ["π", "x+", "z"]
        self.assertEqual(list(paired.batches(names, 10)), [names[:2], names[2:]])
        with self.assertRaisesRegex(ValueError, "too long"):
            list(paired.batches(["x+"], 6))

    def test_ranks_and_paired_median(self):
        for n, low, high in [(6, 1, 6), (9, 2, 8), (24, 6, 19)]:
            pairs = [(i * i, i) for i in range(n, 0, -1)]
            r = paired.summarize(pairs, .035)
            self.assertEqual((r["low"], r["speedup"], r["high"]), (low, (n + 1) / 2, high))
        # Ratio of the medians is 2, median of the paired ratios is 1.
        r = paired.summarize([(1, 1), (2, 2), (10, 1)] * 2, .035)
        self.assertEqual(r["speedup"], 1)

    def test_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"

            def read(rows):
                path.write_text(json.dumps({"benchmarks": rows}), encoding="utf-8")
                return paired.samples(path, 2)

            a, b = row("a/real_time", 0, 1), row("a/real_time", 1, 2)
            b["time_unit"] = "us"
            self.assertEqual(read([a, b, {"run_type": "aggregate"}]), {"a/real_time": [2, 4000]})
            self.assertEqual(paired.timer("gpu/manual_time/threads:2"), "real_time")
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "filter matched no case"):
                paired.samples(path, 2)
            for invalid in [[], [a], [a, a], [a, dict(b, real_time=0)], [a, dict(b, real_time=float("nan"))]]:
                with self.assertRaises(ValueError):
                    read(invalid)
            # Google Benchmark reports SkipWithError and SkipWithMessage under different keys.
            for skipped in [dict(error_occurred=True, error_message="no device"),
                            dict(skipped=True, skip_message="no device")]:
                with self.assertRaisesRegex(ValueError, "a/real_time skipped or failed: no device"):
                    read([a, dict(b, name="a/real_time", **skipped)])

    def test_run_and_replay(self):
        # Simulate Google Benchmark's JSON writer, including a noisy candidate pilot and
        # names that need escaping in the filter for the second round. Google Benchmark rejects a
        # backslash before an ordinary character such as the space and "-" of a template case.
        names = ["fast", "loss", "near(x)/1", "near(x)/10", "small", "tmpl<float, -1>/[8]"]
        calls = []

        def run(command, **kwargs):
            side = command[0]
            options = dict(arg.split("=", 1) for arg in command[1:])
            path = Path(options["--benchmark_out"])
            stage = path.name.split("-")[0]
            m = int(options["--benchmark_repetitions"])
            self.assertLessEqual(m, 18)
            pattern = options["--benchmark_filter"]
            self.assertLessEqual(len(pattern.encode()), settings["filter_bytes"])
            self.assertIsNone(re.search(r"\\[^\\^.$|?*+()\[{]", pattern))
            cases = [name for name in names if re.search(pattern, name)]
            calls.append((stage, m, side, cases))
            rows = []
            for name in reversed(cases) if side == "B" else cases:
                time = 100
                if stage == "pilot":
                    if name == "fast" and side == "B":
                        rows.extend(row(name, i, 98 if i < 5 else 102) for i in range(m))
                        continue
                elif side == "A":
                    time = {"fast": 120, "loss": 90, "small": 98, "near(x)/1": 95, "near(x)/10": 95}.get(name, 100)
                    if name.startswith("near") and len(calls) % 4 in (0, 3):
                        time = 102
                    if stage == "retry" and name == "near(x)/1":
                        time = 110
                    if stage == "confirmation":
                        time = 100
                rows.extend(row(name, i, time if i or stage == "pilot" else 1000) for i in range(m))
            path.write_text(json.dumps({"benchmarks": rows}), encoding="utf-8")

        # Force the two inconclusive cases into different batches with the same repetition count.
        settings = dict(baseline="A", candidate="B", pairs=6, margin=.035, filter=".", min_time=.01, filter_bytes=25)
        with tempfile.TemporaryDirectory() as tmp, patch("paired.subprocess.run", side_effect=run):
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError, "needs 18 repetitions"):
                paired.compare(directory, dict(settings, max_repetitions=17))
            self.assertEqual(len(calls), 2)
            calls.clear()
            results = paired.compare(directory, settings)
            self.assertEqual(results["fast"]["repetitions"], 18)
            self.assertEqual(results["fast"]["initial"]["speedup"], 1.2)
            self.assertEqual(results["loss"]["initial"]["verdict"], "regression")
            self.assertEqual(results["small"]["initial"]["verdict"], "small regression")
            self.assertEqual(results["small"]["confirmation"]["verdict"], "no regression")
            self.assertEqual(results["near(x)/1"]["initial"]["verdict"], "inconclusive")
            self.assertEqual(results["near(x)/1"]["retry"]["ratios"], [1.1] * 24)
            self.assertEqual(results["near(x)/10"]["retry"]["verdict"], "inconclusive")
            self.assertEqual(results[names[5]]["initial"]["verdict"], "no regression")
            self.assertIn("Inconclusive 1", paired.report(settings, results))
            self.assertEqual(paired.compare(directory, settings, replay=True), results)
            self.assertEqual(len(calls), 2 + 2 * (4 * 6 + 2 * 24 + 6))
            for i in range(2, len(calls), 4):
                self.assertEqual([call[2] for call in calls[i:i + 4]], list("ABBA"))
            for stage, m, _, cases in calls:
                if stage == "retry":
                    self.assertIn(cases, [[names[2]], [names[3]]])
                if stage == "confirmation":
                    self.assertEqual(cases, ["small"])
            # A missing case must not silently reduce the comparison to an intersection.
            path = directory / "pilot-candidate.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["benchmarks"] = data["benchmarks"][10:]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched"):
                paired.compare(directory, settings, replay=True)


if __name__ == "__main__":
    unittest.main()
