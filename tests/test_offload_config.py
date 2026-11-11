"""Archive #94/#125/#148/#150: effective offload config reaches native launch."""
import copy
import json
from pathlib import Path

import pytest

from oscar_ascend.offload_config import GIB, normalize_offload_config
from tools import install_serve
from tools.target_cli import serve_argv, target_env


@pytest.fixture
def configured(tmp_path):
    local = tmp_path / "mmc-local.conf"
    local.write_text("\n".join([
        "ock.mmc.meta_service_url=tcp://127.0.0.1:5000",
        "ock.mmc.local_service.config_store_url=tcp://127.0.0.1:6000",
        "ock.mmc.local_service.protocol=device_rdma",
        "ock.mmc.local_service.dram.size=4GiB",
        "ock.mmc.local_service.max.dram.size=4294967296",
        "ock.mmc.local_service.storage.enabled=false",
    ]))
    target = json.loads((install_serve.ROOT / "configs/target.json").read_text())
    target["oscar_kv_offload"] = {"enabled": True, "host_pool_gib": 16,
                                  "memcache_config_path": str(local)}
    return target


def test_explicit_budget_is_total_and_argv_and_environment_agree(configured):
    before = copy.deepcopy(configured)
    effective = normalize_offload_config(configured)
    assert configured == before
    assert effective["enable_prefix_caching"] is True
    transfer = effective["kv_transfer_config"]
    assert transfer["kv_load_failure_policy"] == "fail"
    extra = transfer["kv_connector_extra_config"]
    assert extra["host_pool_gib_total"] == 16
    assert extra["host_pool_bytes_per_rank"] == 4 * GIB
    assert normalize_offload_config(effective) == effective
    argv = serve_argv(effective)
    assert json.loads(argv[argv.index("--kv-transfer-config") + 1]) == transfer
    assert "--enable-prefix-caching" in argv
    assert argv[argv.index("--max-num-batched-tokens") + 1] == "16384"
    assert target_env(effective, {})["MMC_LOCAL_CONFIG_PATH"] == extra["memcache_config_path"]


@pytest.mark.parametrize("budget", [None, True, 0, -4, 1, 6, 4.0, "16"])
def test_missing_invalid_or_unaligned_budget_fails(configured, budget):
    configured["oscar_kv_offload"]["host_pool_gib"] = budget
    with pytest.raises(ValueError, match="budget|multiple of 4"):
        normalize_offload_config(configured)


def test_single_node_host_shm_reaches_service_environment(configured):
    local = Path(configured["oscar_kv_offload"]["memcache_config_path"])
    local.write_text(local.read_text().replace("device_rdma", "host_shm"))
    effective = normalize_offload_config(configured)
    assert target_env(effective, {})["MMC_LOCAL_CONFIG_PATH"] == str(local)
    assert normalize_offload_config(effective) == effective


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_cli_file_profile_plan_is_read_only(configured, tmp_path, capsys, custom, stale):
    source = Path(configured["oscar_kv_offload"]["memcache_config_path"])
    if stale:
        source.write_text(source.read_text() + "\nock.mmc.ubs_io.enable=false\n")
    before = source.read_bytes()
    target = tmp_path / "target.json"
    target.write_text(json.dumps(configured))
    logs = tmp_path / "not-created"
    args = ["--config", str(target), "--log-dir", str(logs),
            "--kv-offload-host-gib", "16", "--plan"]
    cache_dir = tmp_path / "custom cache"
    if not custom:
        configured["oscar_kv_offload"]["file_cache"] = dict(directory="/home/kvcache_lxl", capacity_bytes=1 << 40, headroom_bytes=256 << 30)
        target.write_text(json.dumps(configured))
    if custom:
        args += ["--kv-offload-cache-dir", str(cache_dir)]
    assert install_serve.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    argv = plan["vllm_argv"]
    extra = json.loads(argv[argv.index("--kv-transfer-config") + 1])["kv_connector_extra_config"]
    assert extra["file_cache"]["directory"] == (str(cache_dir) if custom else "/home/kvcache_lxl")
    assert extra["file_cache"]["capacity_bytes"] == 1 << 40
    assert extra["memcache_properties"]["ock.mmc.local_service.protocol"] == "device_rdma"
    assert "ock.mmc.ubs_io.enable" not in extra["memcache_properties"]
    assert extra["memcache_properties"]["ock.mmc.local_service.storage.enabled"] == "false"
    assert source.read_bytes() == before
    assert not logs.exists()
    assert not cache_dir.exists()


def test_actual_memcache_budget_cannot_exceed_declared_total(configured):
    configured["oscar_kv_offload"]["host_pool_gib"] = 8
    extra = normalize_offload_config(configured)["kv_transfer_config"]["kv_connector_extra_config"]
    assert extra["memcache_properties"]["ock.mmc.local_service.dram.size"] == str(2 * GIB)


@pytest.mark.parametrize("key", ["hbm.size", "max.hbm.size"])
def test_host_offload_cannot_reserve_an_extra_hbm_pool(configured, key):
    local = Path(configured["oscar_kv_offload"]["memcache_config_path"])
    local.write_text(local.read_text() + f"\nock.mmc.local_service.{key}=1GB\n")
    with pytest.raises(ValueError, match="additional HBM pool"):
        normalize_offload_config(configured)


def test_explicit_prefix_disable_and_foreign_connector_fail(configured):
    with pytest.raises(ValueError, match="no-enable-prefix-caching conflicts"):
        normalize_offload_config(configured, prefix_override=False)
    configured["kv_transfer_config"] = {"kv_connector": "OtherConnector"}
    with pytest.raises(ValueError, match="another kv_transfer_config"):
        normalize_offload_config(configured)


def test_cli_budget_can_enable_from_mmc_environment(configured, monkeypatch):
    local = configured.pop("oscar_kv_offload")["memcache_config_path"]
    monkeypatch.setenv("MMC_LOCAL_CONFIG_PATH", local)
    assert normalize_offload_config(configured, cli_host_pool_gib=16)["enable_prefix_caching"]


def test_meta_endpoint_mismatch_is_visible_before_launch(configured, tmp_path):
    meta = tmp_path / "mmc-meta.conf"
    meta.write_text("ock.mmc.meta_service_url=tcp://127.0.0.2:5000\n"
                    "ock.mmc.meta_service.config_store_url=tcp://127.0.0.1:6000\n")
    configured["oscar_kv_offload"]["memcache_meta_config_path"] = str(meta)
    with pytest.raises(ValueError, match="endpoint mismatch"):
        normalize_offload_config(configured)


def test_disabled_default_has_no_transfer_config_or_new_argv():
    config = json.loads((install_serve.ROOT / "configs/target.json").read_text())
    assert normalize_offload_config(config) == config
    assert "--kv-transfer-config" not in serve_argv(config)
    assert "--no-enable-prefix-caching" in serve_argv(config)
    # This delivery does not implicitly enable unrelated foreign connectors.
    config["kv_transfer_config"] = {"kv_connector": "OtherConnector"}
    assert "--kv-transfer-config" not in serve_argv(config)


def test_same_launcher_plan_uses_offload_without_probes(configured, tmp_path, capsys):
    path = tmp_path / "target.json"
    path.write_text(json.dumps(configured))
    logs = tmp_path / "logs"
    assert install_serve.main(["--config", str(path), "--log-dir", str(logs), "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["probes"] == "none" and not logs.exists()
    assert [name for name, _ in plan["stages"]] == list(install_serve.BUILD_PHASES)
    assert plan["runtime_selection"]["kv_offload"]["reuse_verified"] is False
    assert "--kv-transfer-config" in plan["vllm_argv"]


def test_same_launcher_forwards_log_directory_to_foreground_service(configured, tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    configured["model"] = str(model)
    path = tmp_path / "target.json"
    path.write_text(json.dumps(configured))
    logs = tmp_path / "logs"
    from tools.phase import PhaseResult
    monkeypatch.setattr(install_serve, "run_phase", lambda name, command, **kwargs:
                        PhaseResult(name, command, 0, 0, False, False, name, True))
    class Launched(Exception):
        pass
    def launch(executable, command, env):
        assert env["OSCAR_OFFLOAD_LOG_DIR"] == str(logs / "offload")
        effective = json.loads(open(command[-1]).read())
        assert effective["enable_prefix_caching"] is True
        assert effective["kv_transfer_config"]["kv_connector"] == "OscarAscendStoreConnector"
        raise Launched
    def phase(name, command, **kwargs):
        if name == "serve":
            assert kwargs["timeout"] == float("inf")
            return launch(command[0], command, kwargs["env"])
        return PhaseResult(name, command, 0, 0, False, False, name, True)
    monkeypatch.setattr(install_serve, "run_phase", phase)
    with pytest.raises(Launched):
        install_serve.main(["--config", str(path), "--log-dir", str(logs)])


def test_example_requires_budget_edit_and_plans_with_real_config(configured, tmp_path, capsys):
    template = json.loads((install_serve.ROOT / "configs/offload_memcache.example.json").read_text())
    with pytest.raises(ValueError, match="explicit positive integer"):
        normalize_offload_config(template)
    template["oscar_kv_offload"].update(configured["oscar_kv_offload"])
    path = tmp_path / "edited-example.json"
    path.write_text(json.dumps(template))
    assert install_serve.main(["--config", str(path), "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runtime_selection"]["kv_offload"]["host_pool_gib_total"] == 16
    assert plan["probes"] == "none"


def test_invalid_ubs_key_fails_before_native_init(configured):
    local = Path(configured["oscar_kv_offload"]["memcache_config_path"])
    local.write_text(local.read_text() + "\nock.mmc.ubs_io.enable=false\n")
    extra = normalize_offload_config(configured)["kv_transfer_config"]["kv_connector_extra_config"]
    assert "ock.mmc.ubs_io.enable" not in extra["memcache_properties"]


def test_generated_local_file_removes_stale_key(configured, tmp_path, monkeypatch):
    source = Path(configured["oscar_kv_offload"]["memcache_config_path"])
    source.write_text(source.read_text() + "\nock.mmc.ubs_io.enable=false\n")
    original = source.read_bytes()
    target = tmp_path / "target.json"
    target.write_text(json.dumps(configured))
    logs = tmp_path / "run"
    def stop(*args, **kwargs):
        raise RuntimeError("test stop before installation")
    monkeypatch.setattr(install_serve, "run_phase", stop)
    monkeypatch.setattr(install_serve, "apply_model_options", lambda config, *args, **kwargs: {**config, "model_resolution": {}})
    with pytest.raises(RuntimeError, match="test stop"):
        install_serve.main(["--config", str(target), "--log-dir", str(logs), "--kv-offload-host-gib", "16"])
    text = (logs / "mmc-local.conf").read_text()
    assert "ock.mmc.ubs_io.enable" not in text
    assert "ock.mmc.local_service.storage.enabled = false" in text
    assert source.read_bytes() == original


@pytest.mark.parametrize("mode", [False, True])
def test_load_mode_reaches_effective_configuration(configured, mode):
    configured["oscar_kv_offload"]["load_async"] = mode
    effective = normalize_offload_config(configured)
    assert effective["kv_transfer_config"]["kv_connector_extra_config"]["load_async"] is mode
    assert normalize_offload_config(effective) == effective

@pytest.mark.parametrize("mode", [0, 1, "false", None])
def test_invalid_load_mode(configured, mode):
    configured["oscar_kv_offload"]["load_async"] = mode
    with pytest.raises(ValueError, match="load_async"):
        normalize_offload_config(configured)
