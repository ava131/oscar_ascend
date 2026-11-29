"""CPU launch contracts for independent OSCAR/SparsePC and the upstream env ABI."""
import json
import os
import re
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from oscar_ascend.sparsepc_config import PREFIX, SPARSEPC_DEFAULTS, feature_config
from tools import compile_cache, deploy, install_serve, target_cli
from tools.calibrate_model_rotations import calibration_process_env
from tools.serving_features import variant_config


def target():
    return json.loads((target_cli.ROOT / "configs/target.json").read_text())


@pytest.mark.parametrize("oscar,sparse", [(True, True), (True, False), (False, True), (False, False)])
def test_candidate_executes_selected_features(tmp_path, monkeypatch, capsys, oscar, sparse):
    config = {**target(), "enable_oscar": oscar, "enable_sparsepc": sparse}
    config["sparsepc"]["strategy"] = "hist_exp_decay"
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    assert install_serve.main(["--variant", "candidate", "--config", str(path), "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    summary = plan["runtime_selection"]
    assert summary["enable_oscar"] is oscar and summary["enable_sparsepc"] is sparse
    assert summary["sparsepc"] == config["sparsepc"]
    assert summary["optimizations"]["bf16_attention"] is oscar
    assert [stage[0] for stage in plan["stages"]] == (list(install_serve.BUILD_PHASES) if oscar else ["install-plugin"])
    assert deploy.main(["--config", str(path), "--plan"]) == 0
    probe_plan = json.loads(capsys.readouterr().out)
    assert [stage[0] for stage in probe_plan["stages"]] == [
        "bf16-correctness-gates" if oscar else "install-plugin", "service-probe"]
    assert probe_plan["enable_sparsepc"] is sparse
    assert plan["vllm_argv"] == probe_plan["vllm_argv"] == target_cli.serve_argv(target())

    calls = []
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(sys, "argv", [])
    monkeypatch.setattr(compile_cache, "select_compile_cache", lambda *a, **k: {})
    modules = {name: ModuleType(name) for name in (
        "oscar_ascend.plugin", "oscar_ascend.integration.runtime_api", "torch",
        "vllm_ascend", "vllm_ascend.ops", "vllm.entrypoints.cli.main")}
    modules["oscar_ascend.plugin"].register = lambda: calls.append("register")
    modules["oscar_ascend.integration.runtime_api"].require_runtime = lambda: SimpleNamespace(
        assert_ready=lambda: calls.append("oscar_ready"))
    modules["torch"].set_num_threads = lambda n: None
    modules["vllm_ascend"].ops = modules["vllm_ascend.ops"]
    modules["vllm.entrypoints.cli.main"].main = lambda: calls.append("serve")
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    assert target_cli._run_service(config, path, plan["vllm_argv"], native=False) == 0
    assert os.environ["OSCAR_ENABLED"] == str(int(oscar))
    assert os.environ[PREFIX + "ENABLED"] == str(int(sparse))
    assert os.environ[PREFIX + "STRATEGY"] == "hist_exp_decay"
    assert calls == (["register"] if oscar or sparse else []) + (["oscar_ready"] if oscar else []) + ["serve"]


def test_sparsepc_configuration_coverage_and_precedence():
    # Keys and shipped defaults from the reference plugin's envs.py and README.
    assert target()["sparsepc"] == SPARSEPC_DEFAULTS == {
        "strategy": "fixed_interval", "checkpoint_interval": 256, "kernel_block_size": 16,
        "bin_size": 16, "num_checkpoints": 16, "warmup_requests": 100, "gamma": 0.99,
        "replan_interval": 100, "laplace_alpha": 1.0, "budget_gb": 1.0,
        "recompute_attn_weight": 0.0,
    }
    assert feature_config({}, {}) == {
        "enable_oscar": True, "enable_sparsepc": False, "sparsepc": SPARSEPC_DEFAULTS}
    inherited = {"OSCAR_ENABLED": "0", PREFIX + "ENABLED": "1", PREFIX + "WARMUP_REQUESTS": "30"}
    settings = {"devices": [0, 1, 2, 3], "sparsepc": {"strategy": "hist_exp_decay", "gamma": 0.75}}
    env = target_cli.target_env(settings, base=inherited)
    assert env["OSCAR_ENABLED"] == "0" and env[PREFIX + "ENABLED"] == "1"
    assert env[PREFIX + "WARMUP_REQUESTS"] == "30"
    assert env[PREFIX + "GAMMA"] == "0.75"
    assert {k[len(PREFIX):].lower() for k in env if k.startswith(PREFIX)} == {"enabled", *SPARSEPC_DEFAULTS}
    assert target_cli.target_env(target(), base=env)[PREFIX + "WARMUP_REQUESTS"] == "100"
    assert target_cli.target_env(target(), base=env)["OSCAR_ENABLED"] == "1"
    native = target_cli.target_env(target(), base=env, native=True)
    assert native["OSCAR_ENABLED"] == native[PREFIX + "ENABLED"] == "0"
    selected = variant_config(target(), "native")
    assert selected["enable_oscar"] is False and selected["enable_sparsepc"] is False
    assert calibration_process_env(target_cli.target_env(target(), base=env))[PREFIX + "ENABLED"] == "0"


def test_checked_in_flags_match_reference_readme_and_implementation(monkeypatch):
    reference = target_cli.ROOT / "references/vllm-ascend-sparsepc-plugin"
    envs = reference / "src/vllm_ascend_sparse_pc/envs.py"
    if not envs.exists():
        pytest.skip("independent SparsePC source checkout is unavailable")
    upstream = runpy.run_path(str(envs))["env_variables"]
    for name in upstream:
        monkeypatch.delenv(name, raising=False)
    readme_keys = set(re.findall(r"`(VLLM_ASCEND_SPARSE_PREFIX_CACHE_[A-Z_]+)`",
                                 (reference / "README.md").read_text()))
    expected = {PREFIX + key.upper(): value for key, value in target()["sparsepc"].items()}
    expected[PREFIX + "ENABLED"] = False  # upstream opt-in, enabled explicitly in this target
    assert readme_keys == set(upstream) == set(expected)
    assert {name: getter() for name, getter in upstream.items()} == expected


def test_separately_installed_reference_plugin_is_excluded(monkeypatch):
    class Entries:
        groups = {"vllm.general_plugins", "vllm.platform_plugins", "other"}
        def select(self, group, name=None):
            names = {"vllm.general_plugins": ["ascend_sparse_pc", "other_plugin"],
                     "vllm.platform_plugins": ["other_platform"], "other": ["ignore"]}[group]
            return [SimpleNamespace(name=n) for n in names if name in (n, None)]
    monkeypatch.setattr(target_cli.importlib.metadata, "entry_points", Entries)
    assert set(target_cli.target_env(target(), base={})["VLLM_PLUGINS"].split(",")) == {
        "ascend", "oscar_ascend", "other_platform", "other_plugin"}
    assert target_cli.target_env(target(), base={"VLLM_PLUGINS": "ascend_sparse_pc,custom"})["VLLM_PLUGINS"] == (
        "custom,ascend,oscar_ascend")
    assert target_cli.target_env(target(), base={"VLLM_PLUGINS": ""})["VLLM_PLUGINS"] == (
        "ascend,oscar_ascend")


def test_direct_entry_from_raw_target_and_explicit_native(tmp_path, monkeypatch, capsys):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"architectures":["Qwen3_5ForConditionalGeneration"]}')
    config = {**target(), "model": str(model)}
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    def run(selected, receipt, argv, *, native):
        assert not native and selected["experimental_official_math"]
        assert json.loads(receipt.read_text()) == selected
        assert target_cli.serve_argv(config) == argv
        return 0
    monkeypatch.setattr(target_cli, "_run_service", run)
    assert target_cli.main(["--config", str(path)]) == 0
    assert install_serve.main(["--config", str(path), "--variant", "native", "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runtime_selection"]["enable_oscar"] is False
    assert plan["runtime_selection"]["enable_sparsepc"] is False
    assert plan["serve"][-1] == "--native"


@pytest.mark.parametrize("bad", [
    {"enable_oscar": "false"}, {"enable_sparsepc": 1}, {"sparsepc": {"unknown": True}},
    {"sparsepc": {"strategy": "dp"}}, {"sparsepc": {"bin_size": True}},
    {"sparsepc": {"checkpoint_interval": 0}}, {"sparsepc": {"num_checkpoints": 4.5}},
    {"sparsepc": {"budget_gb": float("nan")}}, {"sparsepc": {"recompute_attn_weight": -1}},
])
def test_invalid_settings_fail_before_build(bad):
    with pytest.raises(ValueError):
        variant_config({**target(), **bad}, "candidate")
