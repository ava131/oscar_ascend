"""Archive #37-49/#126/#145/#175: host validation of the remote diagnostic.

These tests validate fixtures/controls and rejection of bad metadata, not
NPU execution, graph correctness or model accuracy.
"""
from pathlib import Path

import pytest
import torch

from tools import probe_accuracy_pipeline as probe
from tools.official_runtime_oracle import sampled_fixture_expected


def prepare_reference(g):
    tasks = torch.zeros(g['n'] * 3, 16, dtype=torch.int64)
    for qb in range(0, g['active'], 21):
        count = min(21, g['active'] - qb)
        for kind, (lo, hi) in enumerate(((1024, g['context']),
                (0, 1024 + g['context'] - g['cut']), (g['context'], g['context'] + qb + count))):
            tasks[qb * 3 + kind, :11] = torch.tensor([qb, count, 0, lo, hi, 0, kind, kind, g['context'], 0, 0])
    return tasks


@pytest.mark.parametrize('family', probe.FAMILIES)
@pytest.mark.parametrize('head', [0, 1])
def test_target_window_cache_tiers_and_mtp_high_water(family, head):
    g = probe.geometry(torch, family, head)
    q, k, v = probe.natural_inputs(torch, g, torch.zeros(256))
    cache = probe.cache_reference(torch, g, k[:g['retained']], v[:g['retained']], (.96, .92))
    # Current production boundary includes one current token in recent2048.
    assert g['cut'] == g['context'] + 1 - 2048
    assert g['context'] - g['cut'] == 2047
    for p in list(range(1024)) + list(range(g['cut'], g['context'])):
        page, within = int(g['pages'][p // g['block']]), p % g['block']
        row = p if p < 1024 else 1024 + within % 2051
        assert cache['tags'][page, row] == within
        assert torch.equal(cache['wk'][page, row], k[p])
        assert torch.equal(cache['wv'][page, row], v[p])
    f = probe.fixture(torch, g, q, k, v, torch.eye(256).bfloat16(), cache)
    if family == 'q1':
        assert f['cpu']['lens'].item() - 1 != g['context']
    clean = sampled_fixture_expected(f, native_current=False, dequant_mode=0)
    for component in ('k', 'v'):
        f['cpu']['raw'] = probe.poison_mirrors(torch, g, cache['raw'], component)
        changed = sampled_fixture_expected(f, native_current=False, dequant_mode=0)
        for i in clean:
            assert torch.equal(clean[i][0], changed[i][0])
            assert torch.equal(clean[i][1], changed[i][1])
        assert not torch.equal(f['cpu']['raw'], cache['raw'])
    tasks = prepare_reference(g)
    probe.validate_tasks(torch, g, tasks, g['positions'])
    broken = tasks.clone(); broken[0, 4] -= 1
    with pytest.raises(RuntimeError, match='interval'):
        probe.validate_tasks(torch, g, broken, g['positions'])
    broken = tasks.clone(); broken[1] = 0
    with pytest.raises(RuntimeError, match='gap'):
        probe.validate_tasks(torch, g, broken, g['positions'])


def test_clip_ablation_changes_packed_bytes_but_not_exact_snapshots():
    g = probe.geometry(torch, 'q4', 0)
    _, k, v = probe.natural_inputs(torch, g, torch.zeros(256))
    clipped = probe.cache_reference(torch, g, k[:g['retained']], v[:g['retained']], (.96, .92))
    unclipped = probe.cache_reference(torch, g, k[:g['retained']], v[:g['retained']], (0., 0.))
    assert not torch.equal(clipped['raw'], unclipped['raw'])
    for name in ('wk', 'wv', 'tags'):
        assert torch.equal(probe.bits(torch, clipped[name]), probe.bits(torch, unclipped[name]))


@pytest.mark.parametrize('family', ['q1', 'c16'])
def test_current_writer_expected_state_retains_unwritten_rejected_slots(family):
    g = probe.geometry(torch, family, 1)
    q, k, v = probe.natural_inputs(torch, g, torch.zeros(256))
    cache = probe.cache_reference(torch, g, k[:g['retained']], v[:g['retained']], (.96, .92))
    f = probe.fixture(torch, g, q, k, v, torch.eye(256).bfloat16(), cache)
    f['cpu']['cv'][:g['active']] += .125
    actual = probe.after_current_store(torch, g, cache, f['cpu']['ck'], f['cpu']['cv'], (.96, .92))
    v2 = v.clone(); v2[g['context']:g['context'] + g['active']] += .125
    length = max(g['retained'], g['context'] + g['active'])
    expected = probe.cache_reference(torch, g, k[:length], v2[:length], (.96, .92))
    for name in expected:
        assert torch.equal(probe.bits(torch, actual[name]), probe.bits(torch, expected[name]))


def test_guard_arena_detects_out_of_bounds_and_supports_16byte_raw_offset():
    arena = probe.Arena(torch, 'cpu')
    raw = arena.empty((144,), torch.uint8, offset=16)
    assert raw.data_ptr() % 32 == 16
    raw.fill_(1); arena.check()
    owner, start, size = arena.guards[0]
    owner[start + size] = 0
    with pytest.raises(RuntimeError, match='guard'):
        arena.check()


def test_npu_call_arity_matches_existing_registered_schemas():
    # Catch host ABI mistakes locally; does not pretend to run those operators.
    import ast
    import re
    root = Path(__file__).resolve().parents[1]
    source = (root / 'csrc/aligned_store_bindings.cpp').read_text()
    strings = ''.join(re.findall(r'"([^"\n]*)"', source))
    schema = re.search(r'store_aligned_int2_out\((.*?)\) ->', strings).group(1)
    assert len(schema.split(',')) == 19
    tree = ast.parse((root / 'tools/probe_accuracy_pipeline.py').read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                isinstance(n.func, ast.Attribute) and n.func.attr == 'store_aligned_int2_out')
    assert len(call.args) == 18 and isinstance(call.args[-1], ast.Starred)  # two clips
