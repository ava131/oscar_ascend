# Archive #84/#166: worker-only pools, restoration on failures and no change
# to request-time settings. Native lifecycle seams: NPUWorker startup RPCs.
import json
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend import plugin
from oscar_ascend.integration.startup_threads import startup_threads, graph_serving_threads
from tools import cpu_parallelism, install_serve


@pytest.mark.parametrize("fail", [False, True])
def test_real_pool_restored_before_requests(monkeypatch, fail):
    monkeypatch.setenv("OSCAR_STARTUP_CPU_THREADS", "2")
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        def startup(self):
            assert torch.get_num_threads() == 2
            assert torch.ones(128, 128).sum().item() == 16384
            if fail:
                raise RuntimeError("native startup failed")
            return "native result"
        def execute(self):
            return torch.get_num_threads()
        worker = type("NPUWorker", (), {
            name: startup for name in ("init_device", "load_model", "determine_available_memory",
                                      "initialize_from_config", "compile_or_warm_up_model")})
        worker.execute_model = execute
        plugin._patch_startup_worker(SimpleNamespace(NPUWorker=worker))
        instance = worker()
        for name in ("init_device", "load_model", "determine_available_memory",
                     "initialize_from_config", "compile_or_warm_up_model"):
            if fail:
                with pytest.raises(RuntimeError, match="native startup failed"):
                    getattr(instance, name)()
            else:
                assert getattr(instance, name)() == "native result"
            assert instance.execute_model() == 1
        assert worker.execute_model is execute
    finally:
        plugin.unregister()
        torch.set_num_threads(original)


def test_graph_compilation_keeps_serving_thread_guard(monkeypatch):
    monkeypatch.setenv("OSCAR_STARTUP_CPU_THREADS", "2")
    original = torch.get_num_threads()
    compilations = []
    def backend(graph, inputs):
        compilations.append(torch.get_num_threads())
        return graph.forward
    try:
        torch.set_num_threads(1)
        compiled = torch.compile(lambda x: x + 1, backend=backend)
        x = torch.ones(8)
        with startup_threads("compile_or_warm_up_model"):
            assert torch.get_num_threads() == 2
            with graph_serving_threads():
                assert torch.get_num_threads() == 1
                compiled(x)
            assert torch.get_num_threads() == 2
        compiled(x)
        assert compilations == [1]  # no recompilation on first request
    finally:
        torch.set_num_threads(original)
        torch._dynamo.reset()


def test_runner_graph_seams_use_request_thread_count(monkeypatch):
    monkeypatch.setenv("OSCAR_STARTUP_CPU_THREADS", "2")
    original = torch.get_num_threads()
    def threads(self):
        return torch.get_num_threads()
    runner = type("NPUModelRunner", (), {name: threads for name in (
        "get_kv_cache_spec", "_allocate_kv_cache_tensors", "_reshape_kv_cache_tensors",
        "_dummy_run", "profile_run", "capture_model")})
    try:
        torch.set_num_threads(1)
        plugin._patch_runner(SimpleNamespace(NPUModelRunner=runner))
        with startup_threads("warmup"):
            for name in ("_dummy_run", "profile_run", "capture_model"):
                assert getattr(runner(), name)() == 1
                assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 1
    finally:
        plugin.unregister()
        torch.set_num_threads(original)


def test_capacity_respects_affinity_and_quota(monkeypatch):
    monkeypatch.setattr(cpu_parallelism.os, "sched_getaffinity", lambda _: set(range(64)))
    def read(path):
        files = {"/proc/self/cgroup": "0::/service\n",
                 "/sys/fs/cgroup/cpu.max": "max 100000",
                 "/sys/fs/cgroup/service/cpu.max": "800000 100000"}
        if str(path) not in files:
            raise FileNotFoundError(path)
        return files[str(path)]
    monkeypatch.setattr(cpu_parallelism.Path, "read_text", read)
    assert cpu_parallelism.available_cpus() == 8


def test_overrides_and_read_only_plan(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setattr(cpu_parallelism, "available_cpus", lambda: 64)
    config = {"tensor_parallel_size": 4, "data_parallel_size": 1}
    assert cpu_parallelism.launch_policy(config)["startup_threads_per_worker"] == 3
    logs = tmp_path / "logs"
    assert install_serve.main(["--plan", "--log-dir", str(logs),
                               "--build-jobs", "12", "--cpu-threads", "8"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["cpu_parallelism"]["startup_threads_per_worker"] == 8
    build = dict(plan["stages"])["build-ops"]
    assert build[-2:] == ["--jobs", "12"]
    assert not logs.exists()


@pytest.mark.parametrize("flag", ["--build-jobs", "--cpu-threads"])
@pytest.mark.parametrize("value", ["0", "-2", "bad"])
def test_invalid_overrides_fail_before_install(flag, value):
    with pytest.raises(SystemExit):
        install_serve.main(["--plan", flag, value])
