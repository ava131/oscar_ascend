"""Archive #94/#95/#125: failures/stale results cannot become valid scores.
User rule: exactly ten successful runs, mean of the highest three.
"""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.phase import PhaseResult
from tools.run_sink_recent_sweep import (BENCH_COMMAND, aggregate, benchmark_identity,
    evaluate_round, main, run_config, score_from_workdir, write_summary)


def make_result(work, accuracy):
    path = work / "20261021_123456/results/vllm-api-stream-chat/LongBenchv2.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"accuracy": accuracy, "accuracy_easy": 99}))
    return path


def runs(scores):
    return [{"index": i, "score": s, "status": "passed"} for i, s in enumerate(scores, 1)]


class RoundTests(unittest.TestCase):
    def test_top_three_not_last_three_or_category_score(self):
        report = aggregate(runs([10, 90, 20, 30, 80, 40, 70, 50, 60, 0]))
        self.assertEqual(report["top3_run_indices"], [2, 5, 7])
        self.assertEqual(report["final_score"], 80)
        self.assertEqual(report["all10_mean"], 45)
        self.assertEqual(aggregate(runs([50] * 10))["top3_run_indices"], [1, 2, 3])

    def test_incomplete_invalid_duplicate_or_failed_round_rejected(self):
        for bad in (runs([50] * 9), runs([50] * 11), runs([float("nan")] * 10),
                    runs([True] * 10), runs([101] * 10)):
            with self.assertRaises(ValueError):
                aggregate(bad)
        bad = runs([50] * 10)
        bad[0]["index"] = 2
        with self.assertRaises(ValueError):
            aggregate(bad)
        bad = runs([50] * 10)
        bad[0]["status"] = "failed"
        with self.assertRaises(ValueError):
            aggregate(bad)

    def test_exact_score_file_and_full_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            with self.assertRaises(ValueError):
                score_from_workdir(work)
            path = make_result(work, 48.031496062992126)
            self.assertEqual(score_from_workdir(work)["score"], 48.031496062992126)
            path.write_text('{"accuracy_easy": 99}')
            with self.assertRaises(ValueError):
                score_from_workdir(work)
            path.write_text('{"accuracy": 50}')
            other = work / "another/results/vllm-api-stream-chat/LongBenchv2.json"
            other.parent.mkdir(parents=True)
            other.write_text(path.read_text())
            with self.assertRaises(ValueError):
                score_from_workdir(work)

    def test_ten_isolated_invocations_and_abort_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            commands = []
            server = SimpleNamespace(check_alive=lambda: None)
            def phase(name, command, **kwargs):
                commands.append(command)
                make_result(Path(command[-1]), len(commands) + 40)
                return PhaseResult(name, command, 0, 0, False, False, "log", True)
            with patch("tools.run_sink_recent_sweep.run_phase", side_effect=phase):
                result = evaluate_round(server, directory, directory, 60, {"runs": []})
            self.assertEqual(len(commands), 10)
            self.assertEqual(result["final_score"], 49)
            self.assertEqual(len({c[-1] for c in commands}), 10)
            self.assertTrue(all(c[:-2] == BENCH_COMMAND for c in commands))
        with tempfile.TemporaryDirectory() as temporary:
            record = {"runs": []}
            failure = PhaseResult("aisbench", BENCH_COMMAND, 7, 0, False, False, "log", True)
            with patch("tools.run_sink_recent_sweep.run_phase", return_value=failure) as call:
                with self.assertRaises(RuntimeError):
                    evaluate_round(server, Path(temporary), Path(temporary), 60, record)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(record["runs"][0]["status"], "failed")

    def test_service_released_and_failed_round_not_ranked(self):
        state = {"exited": False}
        @contextmanager
        def server(config, effective, *, log_dir, lifecycle):
            try:
                yield SimpleNamespace(check_alive=lambda: None)
            finally:
                lifecycle["cleanup_complete"] = True
                state["exited"] = True
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "round"
            with patch("tools.service_probe.managed_server", server), \
                 patch("tools.npu_resources.read_npu_resources", return_value={}), \
                 patch("tools.npu_resources.wait_for_release", return_value={"status": "passed"}), \
                 patch("tools.run_sink_recent_sweep.evaluate_round", side_effect=RuntimeError("bad score")):
                row, interrupted = run_config({"sink_tokens": 64, "recent_tokens": 256}, directory, Path(temporary), 60)
            self.assertTrue(state["exited"])
            self.assertFalse(interrupted)
            self.assertEqual(row["status"], "failed")
            summary = write_summary(Path(temporary), [row], 1)
            self.assertIsNone(summary["best"])
            self.assertEqual(summary["status"], "partial")

    def test_grid_continues_after_safe_failure_and_resume_skips_completed(self):
        from tools.run_sink_recent_sweep import ROOT
        config = json.loads((ROOT / "configs/target.json").read_text())
        calls = []
        def execute(selected, directory, bench_cwd, timeout):
            calls.append(selected["sink_tokens"])
            row = {"sink": selected["sink_tokens"], "recent": selected["recent_tokens"],
                   "directory": str(directory), "runs": [], "status": "failed",
                   "service": {"cleanup_complete": True}, "release": {"status": "passed"}}
            if selected["sink_tokens"] == 64 or len(calls) > 2:
                row.update(status="passed", runs=runs([50] * 10))
                row.update(aggregate(row["runs"]))
            return row, False
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["--output", temporary, "--skip-build", "--sink", "32,64", "--recent", "256"]
            with patch("tools.run_sink_recent_sweep.apply_model_options", return_value=config), \
                 patch("tools.run_sink_recent_sweep.benchmark_identity", return_value={"config": "fixed"}), \
                 patch("tools.run_sink_recent_sweep.run_config", side_effect=execute), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(main(argv), 1)
                self.assertEqual(calls, [64, 32])
                self.assertEqual(main(argv + ["--resume"]), 0)
                self.assertEqual(calls, [64, 32, 32])
            report = json.loads((Path(temporary) / "summary.json").read_text())
            self.assertEqual(report["completed_configs"], 2)
            self.assertEqual(report["status"], "complete")

    def test_identity_skips_dead_config_entries(self):
        # Real machine 2026-10-21: dangling configs/models/vllm_api/vllm_api_chat_temp.py
        # symlink was listed by rglob but unreadable, aborting the sweep pre-flight.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "ais_bench/benchmark"
            models = root / "configs/models/vllm_api"
            models.mkdir(parents=True)
            good = models / "vllm_api_stream_chat.py"
            good.write_text("models = []\n")
            (models / "vllm_api_chat_temp.py").symlink_to(models / "missing_target.py")
            spec = SimpleNamespace(submodule_search_locations=[str(root)])
            with patch("tools.run_sink_recent_sweep.shutil.which",
                       return_value="/fake/ais_bench"), \
                 patch("tools.run_sink_recent_sweep.importlib.util.find_spec",
                       return_value=spec), \
                 redirect_stderr(io.StringIO()) as errors:
                identity = benchmark_identity()
            self.assertEqual(list(identity["config_sha256"]), [str(good.resolve())])
            self.assertIn("vllm_api_chat_temp.py", errors.getvalue())

    def test_plan_never_starts_service_or_benchmark(self):
        with patch("tools.run_sink_recent_sweep.run_config") as run, \
             patch("tools.run_sink_recent_sweep.benchmark_identity") as identity, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--plan", "--sink", "64", "--recent", "256"]), 0)
            run.assert_not_called()
            identity.assert_not_called()


if __name__ == "__main__":
    unittest.main()
