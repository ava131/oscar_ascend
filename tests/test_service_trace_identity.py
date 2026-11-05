"""Archive #85/#175/#180: no present-day default or timestamp identity guesses."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from tools import service_trace_identity as subject


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def config(**changes):
    return dict(model="/model", devices=[0, 1, 2, 3], host="127.0.0.1", port=9090,
                max_model_len=262144, enable_prefix_caching=False, **changes)


def launch(repo, name, values=None, **status_changes):
    path = put(repo / "logs" / name / "effective-target.json", values or config())
    status = dict(status="serving", probes="none", effective_config=str(path),
                  target_devices=(values or config())["devices"], port=(values or config())["port"],
                  cpu_parallelism={"startup_threads_per_worker": 12})
    status.update(status_changes)
    put(path.with_name("status.json"), status)
    return path


@pytest.fixture(autouse=True)
def isolated_receipts(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for key in ("VLLM_CACHE_ROOT", "OSCAR_COMPILE_CACHE_ROOT", "OSCAR_COMPILE_CACHE_BASE"):
        monkeypatch.delenv(key, raising=False)


def receipt(tmp_path, values=None, source=None, build=None):
    files = source or {"__init__.py": hashlib.sha256(b"# source\n").hexdigest()}
    value = dict(schema="oscar-compile-v1", mode="oscar", config=values or config(),
                 source=dict(files=files, sha256=subject.digest(files)), build=build or {})
    key = subject.digest(value)
    path = put(tmp_path / "cache" / "vllm" / "oscar-compile-v1" / key / "identity.json", value)
    return path, value


def test_missing_saved_launch_does_not_use_current_target(tmp_path):
    put(tmp_path / "configs" / "target.json", config())
    with pytest.raises(ValueError, match="no saved install_serve"):
        subject.discover_service_config(tmp_path)


def test_unique_saved_launch_preserves_exact_config_and_provenance(tmp_path):
    values = config(phase_timeout_seconds=123, custom_execution_policy={"keep": "exact"})
    path = launch(tmp_path, "one", values)
    before = path.read_bytes()
    selected, actual, evidence = subject.discover_service_config(tmp_path)
    assert selected == path
    assert actual == values
    assert evidence["equivalent_launches"][0]["startup_policy"] == {"startup_threads_per_worker": 12}
    assert evidence["config_sha256"] == hashlib.sha256(before).hexdigest()
    assert evidence["live_service_identity"] == "not_established"
    assert path.read_bytes() == before


def test_equivalent_timeouts_deduplicate_without_latest_selection(tmp_path):
    first = launch(tmp_path, "a", config(phase_timeout_seconds=1))
    launch(tmp_path, "z", config(phase_timeout_seconds=900))
    path, values, evidence = subject.discover_service_config(tmp_path)
    assert path == first and values["phase_timeout_seconds"] == 1
    assert len(evidence["equivalent_launches"]) == 2


@pytest.mark.parametrize("change", [dict(port=7878), dict(devices=[4, 5, 6, 7]),
                                    dict(enable_prefix_caching=True), dict(max_model_len=32768)])
def test_incompatible_launches_fail_instead_of_using_newest(tmp_path, change):
    launch(tmp_path, "old")
    launch(tmp_path, "new", {**config(), **change})
    with pytest.raises(ValueError, match="ambiguous saved service configurations") as error:
        subject.discover_service_config(tmp_path)
    assert "old" in str(error.value) and "new" in str(error.value)


def test_explicit_selection_resolves_ambiguity_without_normalizing(tmp_path):
    path = launch(tmp_path, "a")
    launch(tmp_path, "b", {**config(), "devices": [4, 5, 6, 7]})
    selected, values, evidence = subject.discover_service_config(tmp_path, path)
    assert selected == path and values == config()
    assert evidence["selection"] == "explicit_config"


@pytest.mark.parametrize("body", ["[]", "{}", "null", '{"port":NaN}', '{"port":1,"port":2}'])
def test_invalid_explicit_config_does_not_fallback(tmp_path, body):
    launch(tmp_path, "valid")
    explicit = tmp_path / "bad.json"
    explicit.write_text(body)
    with pytest.raises(ValueError):
        subject.discover_service_config(tmp_path, explicit)


def test_missing_explicit_config_does_not_fallback(tmp_path):
    launch(tmp_path, "valid")
    with pytest.raises(FileNotFoundError):
        subject.discover_service_config(tmp_path, tmp_path / "missing.json")


def test_failed_build_and_probe_statuses_are_not_service_launches(tmp_path):
    launch(tmp_path, "failed", status="failed")
    launch(tmp_path, "probe", probes="device")
    path = launch(tmp_path, "service")
    assert subject.discover_service_config(tmp_path)[0] == path


def test_status_config_disagreement_is_not_silently_ignored(tmp_path):
    launch(tmp_path, "good")
    launch(tmp_path, "bad", port=8989)
    with pytest.raises(ValueError, match="disagree on port"):
        subject.discover_service_config(tmp_path)


def test_placement_only_removed_for_cross_environment_comparison():
    a = config()
    b = {**a, "devices": [4, 5, 6, 7], "port": 7878, "host": "0.0.0.0"}
    assert subject.execution_config(a) != subject.execution_config(b)
    assert subject.execution_config(a, comparison=True) == subject.execution_config(b, comparison=True)


def test_matching_compile_receipt_is_hash_bound(tmp_path):
    launch(tmp_path, "one")
    path, value = receipt(tmp_path)
    _, _, evidence = subject.discover_service_config(tmp_path)
    assert evidence["compile_receipt_status"] == "verified_saved_identity"
    assert evidence["compile_receipts"][0]["identity"] == value
    value["source"]["files"]["__init__.py"] = "0" * 64
    put(path, value)
    _, _, changed = subject.discover_service_config(tmp_path)
    assert changed["compile_receipts"] == []
    assert "key mismatch" in changed["rejected_compile_receipts"][0]["error"]


def test_foreign_config_receipt_does_not_authenticate_selection(tmp_path):
    launch(tmp_path, "one")
    receipt(tmp_path, {**config(), "port": 8989})
    assert subject.discover_service_config(tmp_path)[2]["compile_receipts"] == []


def test_receipt_requires_valid_python_map_aggregate(tmp_path):
    path, value = receipt(tmp_path)
    value["source"]["sha256"] = "0" * 64
    put(path, value)
    with pytest.raises(ValueError, match="aggregate mismatch"):
        subject.read_compile_receipt(path, subject.digest(value))


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


def source_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "user.name", "Fixture")
    (repo / "csrc").mkdir()
    (repo / "oscar_ascend").mkdir()
    cann = b"// kernel\n"
    py = b"# source\n"
    (repo / "csrc" / "kernel.cpp").write_bytes(cann)
    (repo / "oscar_ascend" / "__init__.py").write_bytes(py)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "fixture")
    commit = git(repo, "rev-parse", "HEAD")
    configuration = dict(source={"kernel.cpp": hashlib.sha256(cann).hexdigest()})
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    artifacts = dict(extension=hashlib.sha256(b"extension").hexdigest(),
                     kernel_library=hashlib.sha256(b"kernel").hexdigest())
    manifest = put(tmp_path / "build" / "build_manifest.json", dict(build="passed", signature=signature,
        extension="/build/ext.so", kernel_library="/build/kernel.so",
        sha256={"/build/ext.so": artifacts["extension"], "/build/kernel.so": artifacts["kernel_library"]}))
    put(manifest.with_name("oscar_build_signature.json"), dict(build="passed", signature=signature,
                                                            configuration=configuration))
    path, _ = receipt(tmp_path, source={"__init__.py": hashlib.sha256(py).hexdigest()},
                      build=dict(status="passed", signature=signature, artifacts=artifacts))
    return repo, commit, manifest, subject.read_compile_receipt(path)


def test_complete_python_and_cann_sources_select_revision_without_checkout(tmp_path):
    repo, commit, manifest, saved = source_fixture(tmp_path)
    (repo / "oscar_ascend" / "__init__.py").write_text("# changed Python only\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "changed Python")
    result = subject.source_revision_evidence(repo, manifest, saved, revisions=(commit, "HEAD", "missing"))
    assert result["matching_revisions"] == [commit]
    assert result["revision"] == commit
    assert result["checked"][1] == dict(revision=git(repo, "rev-parse", "HEAD"), cann_match=True, python_match=False)
    assert result["unavailable_revisions"] == ["missing"]
    assert len(git(repo, "worktree", "list").splitlines()) == 1


def test_missing_receipt_cannot_prove_service_python(tmp_path):
    repo, _, manifest, _ = source_fixture(tmp_path)
    result = subject.source_revision_evidence(repo, manifest, None)
    assert result["status"] == "unavailable" and result["matching_revisions"] == []


def test_receipt_edit_after_discovery_is_rejected(tmp_path):
    repo, commit, manifest, saved = source_fixture(tmp_path)
    value = json.loads(Path(saved["path"]).read_text())
    value["mode"] = "native"
    put(Path(saved["path"]), value)
    with pytest.raises(ValueError, match="key mismatch"):
        subject.source_revision_evidence(repo, manifest, saved, revisions=(commit,))


def test_tampered_build_signature_is_rejected(tmp_path):
    repo, commit, manifest, saved = source_fixture(tmp_path)
    path = manifest.with_name("oscar_build_signature.json")
    state = json.loads(path.read_text())
    state["configuration"]["source"]["kernel.cpp"] = "0" * 64
    put(path, state)
    with pytest.raises(ValueError, match="build signature mismatch"):
        subject.source_revision_evidence(repo, manifest, saved, revisions=(commit,))


def test_same_source_signature_different_binary_receipt_is_rejected(tmp_path):
    repo, commit, manifest, saved = source_fixture(tmp_path)
    value = json.loads(manifest.read_text())
    value["sha256"]["/build/kernel.so"] = "0" * 64
    put(manifest, value)
    with pytest.raises(ValueError, match="differ for kernel_library"):
        subject.source_revision_evidence(repo, manifest, saved, revisions=(commit,))


def checkpoint(root, *, bin_format=False):
    put(root / "config.json", {"model_type": "qwen3_5", "num_hidden_layers": 64})
    put(root / "tokenizer_config.json", {"chat_template": "{{ messages }}"})
    put(root / "generation_config.json", {"eos_token_id": [151645]})
    (root / "tokenizer.model").write_bytes(b"tokenizer bytes")
    (root / "chat_templates").mkdir()
    (root / "chat_templates" / "default.jinja").write_text("{{ messages }}")
    names = ["nested/part-1.bin", "nested/part-2.bin"] if bin_format else [
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for i, name in enumerate(names):
        shard = root / name
        shard.parent.mkdir(exist_ok=True)
        shard.write_bytes(bytes([i, 19, 255, 11]) * 100)
    put(root / ("pytorch_model.bin.index.json" if bin_format else "model.safetensors.index.json"),
        {"weight_map": {"a.weight": names[0], "b.weight": names[1], "b.bias": names[1]}})
    (root / "README.md").write_text("excluded model card")
    return root


@pytest.mark.parametrize("bin_format", [False, True])
def test_portable_identity_hashes_full_shards_and_descriptors(tmp_path, bin_format):
    root = checkpoint(tmp_path / "model", bin_format=bin_format)
    result = subject.portable_model_identity(root)
    assert len(result["weight_files"]) == 2
    assert "chat_templates/default.jinja" in result["descriptor_files"]
    assert "tokenizer.model" in result["descriptor_files"]
    assert result["excluded_top_level_entries"] == ["README.md"]
    for name, sha in result["portable_files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
        assert result["protected_sha256"][str(root / name)] == sha
    assert result["bytes_hashed"] == sum((root / name).stat().st_size for name in result["portable_files"])
    assert subject.verify_model_identity(result) is None
    assert subject.verify_model_identity(result, full=False) is None


def test_identical_checkpoint_copy_has_portable_identity_across_mount_paths(tmp_path):
    first = checkpoint(tmp_path / "mount-one" / "model")
    second = tmp_path / "mount-two" / "checkpoint"
    shutil.copytree(first, second)
    a, b = subject.portable_model_identity(first), subject.portable_model_identity(second)
    assert a["identity_sha256"] == b["identity_sha256"]
    assert a["portable_files"] == b["portable_files"]
    assert a["file_stats"] != b["file_stats"]
    assert a["protected_sha256"] != b["protected_sha256"]


def test_checkpoint_symlink_shard_is_hashed_and_target_change_detected(tmp_path):
    root = checkpoint(tmp_path / "model")
    shard = root / "model-00001-of-00002.safetensors"
    target = tmp_path / "blob"
    target.write_bytes(shard.read_bytes())
    shard.unlink()
    shard.symlink_to(target)
    result = subject.portable_model_identity(root)
    assert result["file_stats"][str(shard)]["resolved_path"] == str(target)
    subject.verify_model_identity(result)
    target.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="checkpoint input changed"):
        subject.verify_model_identity(result, full=False)


@pytest.mark.parametrize("filename", ["generation_config.json", "model-00001-of-00002.safetensors",
                                     "chat_templates/default.jinja"])
def test_checkpoint_mutation_is_rejected_even_with_restored_mtime(tmp_path, filename):
    root = checkpoint(tmp_path / "model")
    result = subject.portable_model_identity(root)
    path = root / filename
    before = path.stat()
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="checkpoint input changed"):
        subject.verify_model_identity(result, full=False)


def test_full_verification_reads_content_not_only_cached_stats(tmp_path):
    root = checkpoint(tmp_path / "model")
    result = subject.portable_model_identity(root)
    path = root / "model-00001-of-00002.safetensors"
    path.write_bytes(b"different weights")
    # Simulate metadata that does not reveal an intervening write: full mode
    # must still compare byte hashes rather than treating metadata as proof.
    result["file_stats"][str(path)] = subject._model_stat(path)
    subject.verify_model_identity(result, full=False)
    with pytest.raises(ValueError, match="checkpoint content changed"):
        subject.verify_model_identity(result)


def test_new_descriptor_or_shard_invalidates_selection(tmp_path):
    root = checkpoint(tmp_path / "model")
    result = subject.portable_model_identity(root)
    put(root / "special_tokens_map.json", {"eos_token": "end"})
    with pytest.raises(ValueError, match="selection changed"):
        subject.verify_model_identity(result, full=False)


def test_unselected_model_card_changes_do_not_change_identity(tmp_path):
    root = checkpoint(tmp_path / "model")
    result = subject.portable_model_identity(root)
    (root / "README.md").write_text("updated model card")
    assert subject.portable_model_identity(root)["identity_sha256"] == result["identity_sha256"]
    subject.verify_model_identity(result)


@pytest.mark.parametrize("name", ["../escape.bin", "/tmp/escape.bin", "nested/../escape.bin", "./part.bin", "weights.txt"])
def test_checkpoint_index_rejects_unsafe_or_unknown_shards(tmp_path, name):
    root = checkpoint(tmp_path / "model")
    put(root / "model.safetensors.index.json", {"weight_map": {"x": name}})
    with pytest.raises(ValueError, match="unsafe checkpoint|unsupported checkpoint"):
        subject.portable_model_identity(root)


def test_checkpoint_index_missing_shard_is_not_ignored(tmp_path):
    root = checkpoint(tmp_path / "model")
    put(root / "model.safetensors.index.json", {"weight_map": {"x": "missing.safetensors"}})
    with pytest.raises(ValueError, match="shard is missing"):
        subject.portable_model_identity(root)


def test_checkpoint_receipt_tampering_is_rejected(tmp_path):
    result = subject.portable_model_identity(checkpoint(tmp_path / "model"))
    result["portable_files"]["config.json"] = "0" * 64
    with pytest.raises(ValueError, match="receipt identity mismatch"):
        subject.verify_model_identity(result)


def test_checkpoint_change_during_parallel_hash_is_rejected(tmp_path, monkeypatch):
    root = checkpoint(tmp_path / "model")
    original = subject._stream_model_file
    def changed(path):
        result = original(path)
        if path.name == "model-00001-of-00002.safetensors":
            path.write_bytes(b"changed during the other parallel reads")
        return result
    monkeypatch.setattr(subject, "_stream_model_file", changed)
    with pytest.raises(ValueError, match="changed during identity collection"):
        subject.portable_model_identity(root)


def test_checkpoint_hash_workers_are_capped_by_available_cpu_and_eight(tmp_path, monkeypatch):
    from tools import cpu_parallelism
    root = checkpoint(tmp_path / "model")
    for index in range(10):
        (root / f"extra-{index}.safetensors").write_bytes(bytes([index]))
    monkeypatch.setattr(cpu_parallelism, "available_cpus", lambda: 192)
    assert subject.portable_model_identity(root)["parallelism"]["workers"] == 8
    monkeypatch.setattr(cpu_parallelism, "available_cpus", lambda: 2)
    assert subject.portable_model_identity(root)["parallelism"]["workers"] == 2


def test_unsharded_pytorch_checkpoint_and_empty_directory(tmp_path):
    root = tmp_path / "model"
    put(root / "config.json", {"model_type": "qwen3_5"})
    with pytest.raises(ValueError, match="no safetensors or PyTorch"):
        subject.portable_model_identity(root)
    (root / "pytorch_model.bin").write_bytes(b"weights are only streamed, never deserialized")
    assert subject.portable_model_identity(root)["weight_files"] == ["pytorch_model.bin"]
