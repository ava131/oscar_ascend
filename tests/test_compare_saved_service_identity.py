"""Archive #85/#175: historical evidence must not become present-day guesses."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.compare_saved_service_identity import collect, comparison, fields, receipt, merge_shared_evidence


def build(**changes):
    config = dict(source={"kernels/a.cpp": "old-code"}, soc="ascend910b4",
                  package_versions={"torch": "2.10"}, cann_versions={"version.cfg": "v1"})
    config.update(changes)
    return dict(configuration=config,
                signature=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                build="passed", extension="/old/ext.so", kernel_library="/old/kernel.so",
                sha256={"/old/ext.so": "extension", "/old/kernel.so": "kernel"})


def saved_log(path, manifest=None, extra=""):
    path.write_text("\x1b[32minstall\x1b[0m\n" + json.dumps(manifest or build(), indent=2) +
                    '\n[oscar] CPU_PARALLELISM {"threads":2}\n' +
                    '(EngineCore pid=12) INFO [core.py:113] Initializing a V1 LLM engine (v0.23.0) '
                    "with config: model='/same', speculative_config=SpeculativeConfig(method='mtp', n=3), "
                    "kv_transfer_config=None, compilation_config={'mode': 3, 'nested': [1, 2]}\n" +
                    "INFO [cache.py:1] GPU KV cache size: 100,000 tokens\n" + extra +
                    "INFO Avg prompt throughput: 24 tokens/s\n"
                    "ERROR killed after tests; Mamba cache mode fake\n")
    return collect(path)


def test_pretty_multiline_build_and_nested_native_repr_are_preserved(tmp_path):
    result = saved_log(tmp_path / "old.log")
    assert result["builds"][0]["signature_verified"]
    engine = result["engine_configs"][0]
    assert engine["kv_transfer_config"] == "None"
    assert engine["compilation_config"] == "{'mode': 3, 'nested': [1, 2]}"
    assert engine["speculative_config"] == "SpeculativeConfig(method='mtp', n=3)"
    assert result["startup_notes"] == ["GPU KV cache size: 100,000 tokens"]
    assert fields("value={'broken': [1, 2}") == {"unparsed": "value={'broken': [1, 2}"}


def test_experimental_addition_does_not_hide_real_kernel_or_stack_changes(tmp_path):
    old = saved_log(tmp_path / "old.log")
    new = saved_log(tmp_path / "new.log", build(
        source={"kernels/a.cpp": "changed-code", "experiments/proof.py": "new-experiment"},
        package_versions={"torch": "2.11"}))
    diff = comparison(old, new)["BUILD"]
    assert [x["field"] for x in diff["production_source_changes"]] == ["kernels/a.cpp"]
    assert [x["field"] for x in diff["experimental_source_changes"]] == ["experiments/proof.py"]
    assert [x["field"] for x in diff["environment_changes"]] == ["package_versions.torch"]


def test_invalid_or_missing_build_never_reports_equality(tmp_path):
    a = saved_log(tmp_path / "old.log")
    invalid = build()
    invalid["configuration"]["soc"] = "wrong"
    b = saved_log(tmp_path / "invalid.log", invalid)
    assert comparison(a, b)["BUILD"]["status"] == "missing_multiple_or_invalid_signature"
    (tmp_path / "empty.log").write_text("no build evidence\n")
    assert comparison(a, collect(tmp_path / "empty.log"))["BUILD"]["counts"] == [1, 0]


def test_receipts_are_checked_against_historical_key(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "unavailable-home")
    data = dict(schema="oscar-compile-v1", versions={"torch": "old"})
    key = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(data))
    record = dict(key=key, identity_file=str(path))
    assert receipt(record)["status"] == "verified"
    path.write_text(json.dumps(dict(data, versions={"torch": "current"})))
    result = receipt(record)
    assert result["status"] == "missing"
    assert result["rejected"][0]["reason"] == "key_mismatch"


def test_multiple_engines_remain_explicit_and_route_counts_cover_whole_log(tmp_path):
    result = saved_log(tmp_path / "mixed.log", extra=
        "INFO Initializing a V1 LLM engine (v0.23.0) with config: model='capture', kv_transfer_config=None\n")
    with (tmp_path / "mixed.log").open("a") as handle:
        handle.write("[oscar] PREFILL_STATE_FIX cache_mode=none\n")
    new = collect(tmp_path / "mixed.log")
    assert comparison(result, new)["ENGINE"]["status"] == "missing_or_multiple"
    assert new["route_marker_counts"]["PREFILL_STATE_FIX"] == 1


def test_standalone_cli_saves_full_report_and_bounded_summary(tmp_path):
    old, new, output = (tmp_path / name for name in ("old.log", "new.log", "report.json"))
    saved_log(old)
    saved_log(new, build(source={"kernels/a.cpp": "old-code", "experiments/proof.py": "proof"}))
    script = Path(__file__).resolve().parents[1] / "tools/compare_saved_service_identity.py"
    run = subprocess.run([sys.executable, str(script), "--old-log", str(old), "--new-log", str(new),
                          "--output", str(output)], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stderr
    assert len(run.stdout) < 48000 and len(run.stdout.splitlines()) < 20
    assert json.loads(output.read_text())["differences"]["BUILD"]["production_source_changes"] == []
    assert "DONE report=" in run.stdout


def test_missing_inline_build_is_found_by_recorded_run_directory(tmp_path):
    stamp = '20261028T082415.987705Z'
    old_location = tmp_path / 'absent-container/logs' / stamp
    archived = tmp_path / 'shared/archive/logs' / stamp
    archived.mkdir(parents=True)
    (archived / 'build-ops.log').write_text(json.dumps(build(), indent=2))
    path = tmp_path / 'service.log'
    path.write_text(f'[oscar] SERVE_MODE config={old_location}/effective-target.json\n')
    # An unrelated current manifest must not replace this historical record.
    (tmp_path / 'shared/build.json').write_text(json.dumps(build(soc='wrong-current-soc')))
    result = collect(path, [tmp_path / 'shared'])
    assert len(result['builds']) == 1
    assert result['builds'][0]['configuration']['soc'] == 'ascend910b4'
    assert result['build_sources'][-1]['path'] == str(archived / 'build-ops.log')


@pytest.mark.parametrize('first', ['old', 'new'])
def test_two_container_cli_combines_private_builds_and_receipts_in_either_order(tmp_path, first):
    shared = tmp_path / 'shared'
    shared.mkdir()
    logs, phases, receipts, identities = {}, {}, {}, {}
    for label, stamp in [('old', '20261028T082415.987705Z'), ('new', '20261030T005604.636392Z')]:
        private = tmp_path / ('private-' + label)
        phases[label] = private / 'logs' / stamp / 'build-ops.log'
        receipts[label] = private / 'cache' / 'identity.json'
        identities[label] = dict(schema='oscar-compile-v1', versions={'torch': label})
        key = hashlib.sha256(json.dumps(identities[label], sort_keys=True,
                                       separators=(',', ':')).encode()).hexdigest()
        logs[label] = shared / (label + '.log')
        marker = dict(mode='oscar', key=key, identity_file=str(receipts[label]))
        logs[label].write_text(f'[oscar] SERVE_MODE config={phases[label].parent}/effective-target.json\n'
                               '[oscar] COMPILE_CACHE ' + json.dumps(marker) + '\n')
    script = Path(__file__).resolve().parents[1] / 'tools/compare_saved_service_identity.py'
    def run(label, number):
        phases[label].parent.mkdir(parents=True, exist_ok=True)
        receipts[label].parent.mkdir(parents=True, exist_ok=True)
        phases[label].write_text(json.dumps(build(package_versions={'torch': label}), indent=2))
        receipts[label].write_text(json.dumps(identities[label]))
        output = shared / f'comparison-{number}.json'
        command = [sys.executable, str(script), '--old-log', str(logs['old']),
                   '--new-log', str(logs['new']), '--output', str(output)]
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        phases[label].unlink()
        receipts[label].unlink()
        return json.loads(output.read_text())
    initial = run(first, 1)
    assert initial['differences']['BUILD']['status'] == 'missing_multiple_or_invalid_signature'
    second = 'new' if first == 'old' else 'old'
    combined = run(second, 2)
    assert len(combined['collections']['accepted']) == 2
    assert not combined['collections']['rejected']
    assert combined['differences']['BUILD']['environment_changes'] == [
        {'field': 'package_versions.torch', 'old': 'old', 'new': 'new'}]
    assert combined['differences']['COMPILE_IDENTITY'] == [
        {'field': 'versions.torch', 'old': 'old', 'new': 'new'}]
    assert combined[first]['receipts'][0]['status'] == 'verified'
    assert not receipts[first].exists(), 'peer file must not be needed after collection'


def test_corrupt_peer_collection_is_explicit_and_cannot_supply_build_evidence(tmp_path):
    old = saved_log(tmp_path / 'old.log')
    new = saved_log(tmp_path / 'new.log')
    directory = tmp_path / 'exchange'
    _, _, first = merge_shared_evidence(old, new, directory)
    path = Path(first['snapshot'])
    damaged = json.loads(path.read_text())
    damaged['payload']['old']['builds'][0]['configuration']['soc'] = 'corrupt'
    path.write_text(json.dumps(damaged))
    merged_old, _, second = merge_shared_evidence(old, new, directory)
    assert len(second['accepted']) == 1
    assert second['rejected'] == [{'path': str(path), 'reason': 'snapshot checksum mismatch'}]
    assert merged_old['builds'] == old['builds']


def test_saved_evidence_for_another_service_log_is_not_reused(tmp_path):
    old = saved_log(tmp_path / 'old.log')
    new = saved_log(tmp_path / 'new.log')
    directory = tmp_path / 'exchange'
    _, _, first = merge_shared_evidence(old, new, directory)
    (tmp_path / 'old.log').write_text('different historical run; no build evidence\n')
    changed = collect(tmp_path / 'old.log')
    merged, _, second = merge_shared_evidence(changed, new, directory)
    assert second['pair_sha256'] != first['pair_sha256']
    assert len(second['accepted']) == 1
    assert merged['builds'] == []
