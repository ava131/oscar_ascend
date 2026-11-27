"""Reject independent auto-patching sparsePC without importing plugin targets."""
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tools import plugin_isolation, target_cli, install_serve
from tools.calibrate_model_rotations import calibration_process_env
from tools.serving_features import feature_report
from tools.serving_variants import variant_config


def entry(name, value, distribution="fixture", group="vllm.general_plugins"):
    return SimpleNamespace(name=name, value=value, group=group,
                           dist=SimpleNamespace(name=distribution),
                           load=lambda: pytest.fail("metadata filtering must not load plugins"))


@pytest.fixture
def installed(monkeypatch):
    entries = [entry("ascend", "vllm_ascend:register", group="vllm.platform_plugins"),
               entry("oscar_ascend", "oscar_ascend.plugin:register"),
               entry("observer", "custom_observer:register"),
               entry("image_reader", "reader:register", group="vllm.io_processor_plugins"),
               entry("ascend_sparse_pc", "vllm_ascend_sparse_pc:register"),
               entry("renamed_sparse", "vllm_ascend_sparse_pc.patch:apply"),
               entry("dist_alias", "renamed_reference.entry:register", "VLLM_Ascend_Sparse_PC"),
               entry("unrelated_tool", "unrelated_tool:main", group="console_scripts")]
    monkeypatch.setattr(plugin_isolation.importlib.metadata, "entry_points", lambda: entries)
    return entries


@pytest.mark.parametrize("allowlist", [None, ""])
def test_implicit_selection_preserves_other_plugins_and_excludes_reference(installed, allowlist):
    env = {"VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED": "1"}
    if allowlist is not None:
        env["VLLM_PLUGINS"] = allowlist
    selected = plugin_isolation.isolate_plugin_environment(env)
    assert set(selected["VLLM_PLUGINS"].split(",")) == {"ascend", "oscar_ascend", "observer", "image_reader"}
    assert selected["VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED"] == "0"
    assert env["VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED"] == "1"


def test_explicit_selection_filters_aliases_without_enabling_unrequested_plugins(installed):
    env = {"VLLM_PLUGINS": "ascend_sparse_pc,renamed_sparse,dist_alias,observer,custom_unknown,observer"}
    selected = plugin_isolation.isolate_plugin_environment(env)
    assert selected["VLLM_PLUGINS"] == "observer,custom_unknown,ascend,oscar_ascend"


@pytest.mark.parametrize("module", ["vllm_ascend_sparse_pc", "vllm_ascend_sparse_pc.patch", "renamed_reference.entry"])
def test_loaded_reference_cannot_be_hidden_by_disabling_its_environment(installed, monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, ModuleType(module))
    for action in (plugin_isolation.isolate_plugin_environment, calibration_process_env):
        with pytest.raises(RuntimeError, match="already imported"):
            action({"VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED": "0"})
    with pytest.raises(RuntimeError, match="already imported"):
        target_cli.target_env({"devices": [0, 1, 2, 3]}, {}, native=True)


def test_required_plugin_name_collision_is_rejected(installed):
    installed.append(entry("ascend", "vllm_ascend_sparse_pc:register"))
    with pytest.raises(RuntimeError, match="required vLLM plugin name"):
        plugin_isolation.isolate_plugin_environment({})


def test_direct_registration_rejects_an_already_imported_reference(installed, monkeypatch):
    from oscar_ascend import plugin
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    monkeypatch.setenv("OSCAR_SPARSEPC_ENABLED", "1")
    monkeypatch.setitem(sys.modules, "vllm_ascend_sparse_pc.patch", ModuleType("vllm_ascend_sparse_pc.patch"))
    with pytest.raises(RuntimeError, match="already imported"):
        plugin.register()


def test_calibration_and_native_child_disable_reference_in_addition_to_integrated_flags(installed):
    base = {"OSCAR_ENABLED": "1", "OSCAR_SPARSEPC_ENABLED": "1",
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED": "1"}
    for env in (calibration_process_env(base), target_cli.target_env({"devices": [0, 1, 2, 3]}, base, native=True)):
        assert env["OSCAR_ENABLED"] == env["OSCAR_SPARSEPC_ENABLED"] == "0"
        assert env["VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED"] == "0"
        assert "ascend_sparse_pc" not in env["VLLM_PLUGINS"]


def test_metadata_is_refreshed_after_an_installation(installed):
    before = plugin_isolation.isolate_plugin_environment({})
    installed.append(entry("new_observer", "later_observer:register"))
    after = plugin_isolation.isolate_plugin_environment({})
    assert "new_observer" not in before["VLLM_PLUGINS"]
    assert "new_observer" in after["VLLM_PLUGINS"]


def test_combined_request_is_retained_but_reports_baseline_protection(tmp_path, capsys):
    config = json.loads((target_cli.ROOT / "configs/target.json").read_text())
    assert config["enable_oscar"] and config["enable_sparsepc"]
    selected = variant_config(config, "candidate")
    assert selected["enable_oscar"] and selected["enable_sparsepc"]
    state = feature_report(selected)
    assert state["requested_enable_oscar"] and state["requested_enable_sparsepc"]
    assert state["enable_oscar"] and not state["enable_sparsepc"]
    assert state["sparsepc_policy"] == {"additional_retention": 0, "reason": "accuracy_baseline_protection"}
    assert install_serve.main(["--plan", "--log-dir", str(tmp_path / "absent")]) == 0
    plan = json.loads(capsys.readouterr().out)
    for key, value in state.items():
        assert plan[key] == value
    assert not (tmp_path / "absent").exists()


def test_policy_is_resolved_before_sparse_apc_dependency():
    assert feature_report({"enable_oscar": True, "enable_sparsepc": True, "enable_prefix_caching": False})["enable_sparsepc"] is False
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        feature_report({"enable_oscar": False, "enable_sparsepc": True, "enable_prefix_caching": False})


def test_protected_combination_preserves_oscar_numerics_argv_and_pt_selection():
    from oscar_ascend.rotations import calibration_cache_identity, rotation_artifact_path
    config = json.loads((target_cli.ROOT / "configs/target.json").read_text())
    baseline = variant_config({**config, "enable_sparsepc": False}, "candidate")
    protected = variant_config({**config, "enable_sparsepc": True}, "candidate")
    assert {key for key in baseline if baseline[key] != protected[key]} == {"enable_sparsepc"}
    assert target_cli.serve_argv(baseline) == target_cli.serve_argv(protected)
    assert calibration_cache_identity(baseline, "same-model") == calibration_cache_identity(protected, "same-model")
    assert rotation_artifact_path(baseline, "same-model") == rotation_artifact_path(protected, "same-model")
