"""Four-mode launch contracts; host-only, no device or service acceptance."""
import json
import hashlib
import os
import sys
import types

import pytest

from tools import deploy, install_serve, observe_serve, target_cli, compile_cache
from tools.calibrate_model_rotations import calibration_process_env
from tools.serving_features import resolve_features, requested_features, feature_mode, feature_report
from tools.serving_variants import variant_config, variant_features
from tools.phase import PhaseResult


MODES = [(False, False, "native"), (True, False, "oscar"),
         (False, True, "sparsepc"), (True, True, "oscar")]


def target(oscar=True, sparse=True):
    config = json.loads((target_cli.ROOT / "configs/target.json").read_text())
    config.update(enable_oscar=oscar, enable_sparsepc=sparse)
    return config


def test_checked_in_and_legacy_defaults():
    assert requested_features(target()) == {"enable_oscar": True, "enable_sparsepc": True}
    assert resolve_features(target()) == {"enable_oscar": True, "enable_sparsepc": False}
    assert resolve_features({}) == {"enable_oscar": True, "enable_sparsepc": False}


@pytest.mark.parametrize("key", ["enable_oscar", "enable_sparsepc"])
@pytest.mark.parametrize("value", [None, 0, 1, "true", [], {}])
def test_flags_are_strict_booleans_even_for_native(key, value):
    for native in (False, True):
        with pytest.raises(ValueError, match=key):
            resolve_features({key: value}, native=native)


def test_sparsepc_requires_apc_but_native_override_disables_both():
    config = target(False, True)
    config["enable_prefix_caching"] = False
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        target_cli.target_env(config, {})
    assert resolve_features(config, native=True) == {"enable_oscar": False, "enable_sparsepc": False}
    assert target_cli.target_env(config, {}, native=True)["OSCAR_SPARSEPC_ENABLED"] == "0"
    selected = variant_config(config, "native")
    assert not selected["enable_oscar"] and not selected["enable_sparsepc"]


@pytest.mark.parametrize("oscar,sparse,mode", MODES)
@pytest.mark.parametrize("variant", [None, "baseline", "candidate"])
def test_presets_and_environment_keep_explicit_switches(oscar, sparse, mode, variant):
    config = target(oscar, sparse)
    before = dict(config)
    selected = variant_config(config, variant)
    assert config == before
    assert requested_features(selected) == {"enable_oscar": oscar, "enable_sparsepc": sparse}
    assert resolve_features(selected) == {"enable_oscar": oscar, "enable_sparsepc": sparse and not oscar}
    assert feature_mode(selected) == mode
    if not oscar:
        assert not any(variant_features(selected).values())
    env = target_cli.target_env(selected, {"OSCAR_ENABLED": "stale", "OSCAR_SPARSEPC_ENABLED": "stale",
                                           "VLLM_PLUGINS": "unrelated"})
    assert env["OSCAR_ENABLED"] == str(int(oscar))
    assert env["OSCAR_SPARSEPC_ENABLED"] == str(int(sparse and not oscar))
    assert set(env["VLLM_PLUGINS"].split(",")) == {"unrelated", "ascend", "oscar_ascend"}


@pytest.mark.parametrize("oscar,sparse,mode", MODES)
def test_switches_do_not_change_native_launch_arguments(oscar, sparse, mode):
    assert target_cli.serve_argv(target(oscar, sparse)) == target_cli.serve_argv(target(True, False))


@pytest.mark.parametrize("oscar,sparse,mode", MODES)
@pytest.mark.parametrize("entry", [install_serve, deploy, observe_serve])
def test_all_plans_are_read_only_and_route_selected_features(tmp_path, capsys, oscar, sparse, mode, entry):
    path = tmp_path / "target.json"
    path.write_text(json.dumps(target(oscar, sparse)))
    logs = tmp_path / "logs"
    assert entry.main(["--config", str(path), "--log-dir", str(logs), "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not logs.exists()
    if entry is observe_serve:
        assert plan["runtime_selection"]["mode"] == mode
        if not oscar:
            assert plan["phases"] == ["install", "native_attention_start", "managed_service_health", "external_metrics_and_bounded_async_events"]
    else:
        assert plan["mode"] == mode
        if not oscar:
            assert [name for name, _ in plan["stages"]] == (["install-plugin"] if entry is install_serve else ["install-plugin", "service-probe"])


def test_calibration_disables_both_plugins():
    env = calibration_process_env({"OSCAR_ENABLED": "1", "OSCAR_SPARSEPC_ENABLED": "1"})
    assert env["OSCAR_ENABLED"] == env["OSCAR_SPARSEPC_ENABLED"] == "0"


@pytest.mark.parametrize("oscar,sparse,mode", MODES)
def test_service_registers_plugin_but_requires_runtime_only_for_oscar(monkeypatch, tmp_path, capsys, oscar, sparse, mode):
    from oscar_ascend import plugin
    from oscar_ascend.integration import runtime_api
    config = target(oscar, sparse)
    observed = []
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(compile_cache, "select_compile_cache", lambda *a, **kw: {"mode": mode})
    monkeypatch.setattr(plugin, "register", lambda: observed.append("register"))
    runtime = types.SimpleNamespace(assert_ready=lambda: observed.append("ready"))
    monkeypatch.setattr(runtime_api, "require_runtime", lambda: runtime)
    torch = types.ModuleType("torch")
    torch.set_num_threads = lambda n: None
    ascend = types.ModuleType("vllm_ascend")
    ascend.ops = types.ModuleType("vllm_ascend.ops")
    main = types.ModuleType("vllm.entrypoints.cli.main")
    def launched():
        assert os.environ["OSCAR_ENABLED"] == str(int(oscar))
        assert os.environ["OSCAR_SPARSEPC_ENABLED"] == str(int(sparse and not oscar))
        observed.append("main")
    main.main = launched
    for name, module in {"torch": torch, "vllm_ascend": ascend,
                         "vllm_ascend.ops": ascend.ops, "vllm.entrypoints.cli.main": main}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "argv", [])
    assert target_cli._run_service(config, tmp_path / "target.json", ["serve", "fixture"], native=False) == 0
    assert observed == ["register", *(["ready"] if oscar else []), "main"]
    output = capsys.readouterr().out
    line = next(line for line in output.splitlines() if "SERVING_FEATURES " in line)
    state = json.loads(line.split("SERVING_FEATURES ", 1)[1])
    assert state["requested_enable_oscar"] is oscar
    assert state["requested_enable_sparsepc"] is sparse
    assert state["enable_sparsepc"] is (sparse and not oscar)
    if oscar and sparse:
        assert "SPARSEPC_POLICY additional_retention=0 reason=accuracy_baseline_protection" in output


def test_four_modes_have_distinct_compile_caches_and_disabled_oscar_needs_no_build(tmp_path, monkeypatch):
    source = tmp_path / "oscar_ascend"
    source.mkdir()
    (source / "__init__.py").write_text("")
    sparse_source = source / "sparsepc.py"
    sparse_source.write_text("VERSION = 1\n")
    monkeypatch.setattr(compile_cache, "_versions", lambda: {})
    keys = set()
    for oscar, sparse, mode in MODES:
        env = {"VLLM_CACHE_ROOT": str(tmp_path / "cache")}
        if not oscar:
            env["OSCAR_BUILD_MANIFEST"] = str(tmp_path / "missing-build")
        result = compile_cache.select_compile_cache(target(oscar, sparse), native=False, env=env, source_root=source)
        assert result["mode"] == mode
        keys.add(result["key"])
    assert len(keys) == 4
    sparse_source.write_text("VERSION = 2\n")
    changed = compile_cache.select_compile_cache(target(), native=False,
        env={"VLLM_CACHE_ROOT": str(tmp_path / "cache")}, source_root=source)
    assert changed["key"] not in keys


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("failure", [None, "child", "release", "mtp", "config"])
def test_native_attention_deploy_requires_fresh_service_evidence(monkeypatch, tmp_path, sparse, failure):
    from tools import service_probe
    config = target(False, sparse)
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    calls = []
    def phase(name, command, *, env, **kwargs):
        calls.append(name)
        assert env["OSCAR_ENABLED"] == "0"
        assert env["OSCAR_SPARSEPC_ENABLED"] == str(int(sparse))
        if name == "service-probe":
            report = {"status": "passed", "resource_release": "passed", "server": {"cleanup_complete": True},
                      "device_completion": "real_service_requests_completed", "mtp": {"status": "passed"},
                      "enable_oscar": False, "enable_sparsepc": sparse,
                      "target_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if failure == "release":
                report["resource_release"] = "failed"
            elif failure == "mtp":
                report["mtp"]["status"] = "failed"
            elif failure == "config":
                report["target_config_sha256"] = "stale"
            (tmp_path / "service-probe-report.json").write_text(json.dumps(report))
        return PhaseResult(name, command, 17 if failure == "child" else 0, 0.0,
                           False, False, str(tmp_path / f"{name}.log"), True)
    monkeypatch.setattr(deploy, "run_phase", phase)
    monkeypatch.setattr(service_probe, "main", lambda: calls.append("serve") or 0)
    status = {"phases": []}
    rc = deploy._run_native_attention_deployment(config, path, tmp_path, status, target_cli.target_env(config, {}))
    if failure is None:
        assert rc == 0 and calls == ["install-plugin", "service-probe", "serve"]
        assert status["graph_acceptance"] == status["sparsepc_acceptance"] == "not_established"
    else:
        assert rc == (17 if failure == "child" else 1)
        assert "serve" not in calls and status["status"] == "failed"


@pytest.mark.parametrize("sparse", [False, True])
def test_native_attention_service_probe_does_not_require_oscar_trace(tmp_path, monkeypatch, sparse):
    from test_service_workflow import configured, fake_command, invoke
    from tools import service_probe
    config, path = configured(tmp_path)
    config.update(enable_oscar=False, enable_sparsepc=sparse)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(service_probe, "evaluate_telemetry", lambda *a, **kw: pytest.fail("OSCAR disabled"))
    report, _ = invoke(tmp_path, path, fake_command(tmp_path, config, "no_trace"))
    assert report["status"] == "passed"
    assert report["mtp"]["status"] == "passed"
    assert report["telemetry"]["status"] == "not_applicable"
    assert report["performance"] == "not_run_user_requested"
    assert report["server"]["mode"] == ("sparsepc" if sparse else "native")
