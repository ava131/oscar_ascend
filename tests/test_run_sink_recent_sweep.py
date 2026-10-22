"""Archive #94/#95/#125: failures/stale results cannot become valid scores.
User rule: exactly five successful runs, mean of the highest three.
"""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import io
import sys
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

from tools.phase import PhaseResult
from tools.run_sink_recent_sweep import (BENCH_COMMAND, aggregate, benchmark_identity,
    evaluate_round, main, run_config, score_from_workdir, write_summary,
    write_benchmark_config, benchmark_env)


def make_result(work, accuracy):
    path = work / "20261021_123456/results/vllm-api-stream-chat/LongBenchv2.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"accuracy": accuracy, "accuracy_easy": 99}))
    return path


def runs(scores):
    return [{"index": i, "score": s, "status": "passed"} for i, s in enumerate(scores, 1)]


class RoundTests(unittest.TestCase):
    def test_owned_config_overrides_remote_endpoint_preserves_workload(self):
        from contextlib import nullcontext
        original = {"abbr": "vllm-api-stream-chat", "host_ip": "remote.example",
                    "host_port": 8080, "url": "http://remote.example:8080/v1/chat/completions",
                    "model": "wrong-model", "batch_size": 32, "request_rate": 10,
                    "max_out_len": 1024, "generation_kwargs": {"temperature": 0.5,
                    "seed": 17}, "api_key": "test-only", "type": object}
        modules = {}
        for name, fields in {
            "mmengine.config": {"read_base": nullcontext},
            "ais_bench.benchmark.configs.models.vllm_api.vllm_api_stream_chat": {"models": [copy.deepcopy(original)]},
            "ais_bench.benchmark.configs.datasets.longbenchv2.longbenchv2_gen": {"LongBenchv2_datasets": [{"abbr": "LongBenchv2", "path": "unchanged"}]},
            "ais_bench.benchmark.configs.summarizers.example": {"summarizer": {"attr": "accuracy"}},
        }.items():
            module = ModuleType(name)
            module.__dict__.update(fields)
            modules[name] = module
        with tempfile.TemporaryDirectory() as temporary:
            path = write_benchmark_config(Path(temporary), "http://127.0.0.1:8989", "qwen3.8")
            namespace = {}
            with patch.dict(sys.modules, modules):
                exec(compile(path.read_text(), str(path), "exec"), namespace)
        actual = namespace["models"][0]
        expected = dict(original, host_ip="127.0.0.1", host_port=8989,
                        model="qwen3.8", url="")
        self.assertEqual(actual, expected)
        self.assertEqual(namespace["datasets"], [{"abbr": "LongBenchv2", "path": "unchanged"}])
        with patch.dict("os.environ", {"HTTP_PROXY": "http://proxy:8080",
                                      "NO_PROXY": "existing", "no_proxy": "lowercase"}, clear=True):
            env = benchmark_env("http://127.0.0.1:8989")
        self.assertEqual(env["NO_PROXY"], "existing,lowercase,127.0.0.1")
        self.assertEqual(env["no_proxy"], env["NO_PROXY"])
        self.assertEqual(env["HTTP_PROXY"], "http://proxy:8080")

    def test_owned_config_with_real_mmengine_parser(self):
        try:
            from mmengine.config import Config
        except ModuleNotFoundError:
            self.skipTest("MMEngine parser is an AISBench-environment dependency")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = {
                "ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py":
                    "models = [dict(abbr='vllm-api-stream-chat', type='FakeClient', host_ip='remote', host_port=8080, model='other', url='http://remote/', batch_size=32, request_rate=10, generation_kwargs=dict(seed=17))]\n",
                "ais_bench/benchmark/configs/datasets/longbenchv2/longbenchv2_gen.py":
                    "LongBenchv2_datasets = [dict(abbr='LongBenchv2', path='unchanged')]\n",
                "ais_bench/benchmark/configs/summarizers/example.py":
                    "summarizer = dict(attr='accuracy')\n",
            }
            for name, source in sources.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
                for folder in path.parents:
                    if folder == root:
                        break
                    (folder / "__init__.py").touch()
            generated = write_benchmark_config(root, "http://127.0.0.1:7878", "qwen3.8")
            with patch.object(sys, "path", [str(root), *sys.path]), patch.dict(sys.modules), \
                 patch("mmengine.config.config.get_installed_path", side_effect=lambda name: str(root / name)):
                # Exercise actual read_base resolution and nested config mutation,
                # using fixture AISBench configs, without loading a model/backend.
                config = Config.fromfile(str(generated)).to_dict()
            model = config["models"][0]
            self.assertEqual((model["host_ip"], model["host_port"], model["model"], model["url"]),
                             ("127.0.0.1", 7878, "qwen3.8", ""))
            self.assertEqual((model["batch_size"], model["request_rate"], model["generation_kwargs"]),
                             (32, 10, {"seed": 17}))
            self.assertEqual(config["datasets"], [{"abbr": "LongBenchv2", "path": "unchanged"}])

    def test_top_three_not_last_three_or_category_score(self):
        report = aggregate(runs([10, 90, 20, 30, 80]))
        self.assertEqual(report["top3_run_indices"], [2, 5, 4])
        self.assertAlmostEqual(report["final_score"], 200 / 3)
        self.assertEqual(report["all5_mean"], 46)
        self.assertEqual(aggregate(runs([50] * 5))["top3_run_indices"], [1, 2, 3])

    def test_incomplete_invalid_duplicate_or_failed_round_rejected(self):
        for bad in (runs([50] * 4), runs([50] * 6), runs([float("nan")] * 5),
                    runs([True] * 5), runs([101] * 5)):
            with self.assertRaises(ValueError):
                aggregate(bad)
        bad = runs([50] * 5)
        bad[0]["index"] = 2
        with self.assertRaises(ValueError):
            aggregate(bad)
        bad = runs([50] * 5)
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

    def test_five_isolated_invocations_and_abort_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            commands = []
            server = SimpleNamespace(check_alive=lambda: None, base_url="http://127.0.0.1:8989")
            def phase(name, command, **kwargs):
                commands.append(command)
                self.assertEqual(command[:-2], ["ais_bench",
                    str(directory / "aisbench-owned.py"), "--debug"])
                self.assertIn("127.0.0.1", kwargs["env"]["NO_PROXY"].split(","))
                self.assertEqual(command[-2], "--work-dir")
                self.assertEqual(kwargs["cwd"], directory)
                self.assertEqual(kwargs["env"]["SWEEP_CLIENT_SENTINEL"], "inherited")
                make_result(Path(command[-1]), len(commands) + 40)
                return PhaseResult(name, command, 0, 0, False, False, "log", True)
            with patch.dict("os.environ", {"SWEEP_CLIENT_SENTINEL": "inherited"}), \
                 patch("tools.run_sink_recent_sweep.run_phase", side_effect=phase):
                result = evaluate_round(server, directory, directory, 60, {"runs": []}, model_name="qwen3.8")
            self.assertEqual(len(commands), 5)
            self.assertEqual(result["final_score"], 44)
            self.assertEqual(len({c[-1] for c in commands}), 5)
            self.assertTrue(all(c[1] == commands[0][1] for c in commands))
        with tempfile.TemporaryDirectory() as temporary:
            record = {"runs": []}
            failure = PhaseResult("aisbench", BENCH_COMMAND, 7, 0, False, False, "log", True)
            with patch("tools.run_sink_recent_sweep.run_phase", return_value=failure) as call:
                with self.assertRaises(RuntimeError):
                    evaluate_round(server, Path(temporary), Path(temporary), 60, record, model_name="qwen3.8")
            self.assertEqual(call.call_count, 1)
            self.assertEqual(record["runs"][0]["status"], "failed")

    def test_service_released_and_failed_round_not_ranked(self):
        state = {"exited": False}
        @contextmanager
        def server(config, effective, *, log_dir, lifecycle, worker_trace):
            self.assertFalse(worker_trace)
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
                row, interrupted = run_config({"sink_tokens": 64, "recent_tokens": 256, "served_model_name": "qwen3.8"}, directory, Path(temporary), 60)
            self.assertTrue(state["exited"])
            self.assertFalse(interrupted)
            self.assertEqual(row["status"], "failed")
            summary = write_summary(Path(temporary), [row], 1)
            self.assertIsNone(summary["best"])
            self.assertEqual(summary["status"], "partial")

    def test_sweep_service_omits_probe_trace_without_changing_argv(self):
        from tools import service_probe
        from tools.run_sink_recent_sweep import ROOT
        from tools.serving_variants import variant_config
        from tools.target_cli import serve_argv
        config = variant_config(json.loads((ROOT / "configs/target.json").read_text()),
                                "candidate")
        with tempfile.TemporaryDirectory() as temporary:
            for trace in (True, False):
                lifecycle = {}
                with patch.dict("os.environ", {"OSCAR_TRACE_DIR": "/stale/probe"}), \
                     patch("tools.service_probe._assert_port_free"), \
                     patch("tools.service_probe.subprocess.Popen",
                           side_effect=OSError("stop before device launch")) as spawn, \
                     redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(OSError, "stop before device launch"):
                        with service_probe.managed_server(
                            config, ROOT / "configs/target.json",
                            log_dir=Path(temporary) / str(trace), lifecycle=lifecycle,
                            worker_trace=trace):
                            self.fail("fake launch must not yield")
                    environment = spawn.call_args.kwargs["env"]
                    self.assertEqual("OSCAR_TRACE_DIR" in environment, trace)
                    self.assertEqual(service_probe.os.environ["OSCAR_TRACE_DIR"], "/stale/probe")
                self.assertEqual(lifecycle["target_argv"], serve_argv(config))
                self.assertTrue(lifecycle["cleanup_complete"])
                self.assertEqual(lifecycle["worker_trace"], trace)

    def test_real_supervised_child_has_no_probe_hooks_or_worker_writes(self):
        # Archive #94/#95/#125: exercise real subprocess env/logging/cleanup.
        # No HTTP listener, torch, NPU, model, or benchmark is started.
        from tools import service_probe
        from tools.run_sink_recent_sweep import ROOT
        config = json.loads((ROOT / "configs/target.json").read_text())
        config.update(service_startup_timeout_seconds=5, shutdown_timeout_seconds=1)
        child = """
import json, os, signal, sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
from oscar_ascend import plugin, telemetry
class Graph:
    def __call__(self):
        return 'native'
original = Graph.__call__
plugin._patch_graph_evidence(SimpleNamespace(ACLGraphWrapper=Graph))
telemetry.emit_once('attention_dispatched', key=('layer', 128, 128))
telemetry.emit_throttled('attention_progress', key='layer')
record = {'hook_installed': Graph.__call__ is not original,
          'trace_enabled': bool(os.environ.get('OSCAR_TRACE_DIR')),
          'torch_imported': 'torch' in sys.modules}
print('CHILD_STDOUT', flush=True)
print('CHILD_STDERR', file=sys.stderr, flush=True)
Path(sys.argv[1]).write_text(json.dumps(record))
signal.pause()
"""
        with tempfile.TemporaryDirectory() as temporary:
            for trace in (True, False):
                directory = Path(temporary) / str(trace)
                marker = directory / "ready.json"
                def health(*args, **kwargs):
                    if not marker.exists():
                        raise OSError("local child not ready")
                    return ""
                lifecycle = {}
                with patch.dict("os.environ", {"OSCAR_TIMER_CONTROL": "",
                                               "OSCAR_TRACE_DIR": "/stale/probe"}), \
                     patch("tools.service_probe._assert_port_free"), \
                     patch("tools.service_probe._http", side_effect=health), \
                     redirect_stdout(io.StringIO()):
                    with service_probe.managed_server(
                        config, ROOT / "configs/target.json", log_dir=directory,
                        lifecycle=lifecycle, worker_trace=trace,
                        command=[sys.executable, "-c", child, str(marker)]):
                        record = json.loads(marker.read_text())
                        self.assertEqual(record, {"hook_installed": trace,
                            "trace_enabled": trace, "torch_imported": False})
                        records = list(Path(lifecycle["trace_dir"]).glob("worker-*.jsonl"))
                        self.assertEqual(bool(records), trace)
                self.assertTrue(lifecycle["cleanup_complete"])
                log = Path(lifecycle["log"]).read_text()
                self.assertIn("CHILD_STDOUT", log)
                self.assertIn("CHILD_STDERR", log)

    def test_real_phase_preserves_large_client_output_and_exit_status(self):
        from tools.phase import run_phase
        from tools.run_sink_recent_sweep import ROOT
        # Larger than a typical pipe buffer; the child writes to a regular
        # file while the independent terminal mirror forwards the output.
        child = "import os; os.write(1, b'x' * 131072); os.write(2, b'CLIENT_END'); raise SystemExit(7)"
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as terminal:
            result = run_phase("fake-client", [sys.executable, "-c", child],
                               cwd=ROOT, log_dir=Path(temporary), timeout=5, grace=1)
        self.assertEqual(result.returncode, 7)
        self.assertFalse(result.timed_out)
        self.assertTrue(result.cleanup_complete)
        self.assertIn("x" * 131072 + "CLIENT_END", terminal.getvalue())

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
                row.update(status="passed", runs=runs([50] * 5))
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

    def test_default_sweep_matches_direct_install_serve_plan(self):
        from tools.install_serve import main as direct_main
        from tools.serving_variants import variant_features
        from tools.target_cli import serve_argv
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(direct_main(["--plan"]), 0)
        direct, _ = json.JSONDecoder().raw_decode(output.getvalue())
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--plan", "--sink", "64", "--recent", "256"]), 0)
        sweep, _ = json.JSONDecoder().raw_decode(output.getvalue())
        self.assertEqual(direct["vllm_argv"], serve_argv(sweep["config"]))
        self.assertEqual(direct["optimizations"], variant_features(sweep["config"]))

    def test_plan_never_starts_service_or_benchmark(self):
        with patch("tools.run_sink_recent_sweep.run_config") as run, \
             patch("tools.run_sink_recent_sweep.benchmark_identity") as identity, \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--plan", "--sink", "64", "--recent", "256"]), 0)
            run.assert_not_called()
            identity.assert_not_called()
            manifest, _ = json.JSONDecoder().raw_decode(output.getvalue())
            self.assertEqual(manifest["source_command"], ["ais_bench", "--models",
                "vllm_api_stream_chat", "--datasets", "longbenchv2_gen", "--debug"])


if __name__ == "__main__":
    unittest.main()
