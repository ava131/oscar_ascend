"""Host checks only; real service acceptance belongs to test_prefix_cache.sh."""
import json

import pytest

from tools import test_prefix_cache as probe


def test_target_preserved_except_explicit_apc():
    source = json.loads((probe.ROOT / "configs/target.json").read_text())
    before = json.loads(json.dumps(source))
    selected = probe.effective_config(source)
    assert source == before
    assert selected["enable_prefix_caching"] is True
    for name in ("model", "devices", "port", "sink_tokens", "recent_tokens",
                 "max_num_batched_tokens", "speculative_config", "compilation_config"):
        assert selected[name] == source[name]


def test_metrics_only_local_hit_counter():
    text = '''# HELP vllm:prefix_cache_hits_total Total hits
vllm:prefix_cache_hits_total{model_name="test",engine="0"} 2304
vllm:prefix_cache_hits_total{model_name="test",engine="1"} 4.608e3
vllm:external_prefix_cache_hits_total{model_name="test"} 99999
vllm:prefix_cache_hits_created 99999
'''
    assert probe.counter_value(text) == 6912


@pytest.mark.parametrize("text", ["", "# HELP no metrics", "vllm:prefix_cache_hits_total NaN",
                                  "vllm:prefix_cache_hits_total -1"])
def test_missing_invalid_metrics_fail(text):
    with pytest.raises(ValueError):
        probe.counter_value(text)


def test_waits_for_query_accounting(monkeypatch, tmp_path):
    snapshots = iter([{"hits": 0, "queries": 8192}, {"hits": 6912, "queries": 16384}])
    monkeypatch.setattr(probe, "snapshot", lambda *args: next(snapshots))
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    result = probe.wait_hits(None, tmp_path, "repeat", {"hits": 0, "queries": 8192}, True)
    assert result["hit_tokens_delta"] == 6912


@pytest.mark.parametrize("before,after,required", [
    ({"hits": 0, "queries": 0}, {"hits": 1, "queries": 8192}, False),
    ({"hits": 0, "queries": 8192}, {"hits": 0, "queries": 16384}, True),
    ({"hits": 10, "queries": 8192}, {"hits": 0, "queries": 16384}, True),
])
def test_miss_cold_contamination_and_counter_reset_fail(monkeypatch, tmp_path, before, after, required):
    monkeypatch.setattr(probe, "snapshot", lambda *args: after)
    with pytest.raises(RuntimeError):
        probe.wait_hits(None, tmp_path, "test", before, required)
