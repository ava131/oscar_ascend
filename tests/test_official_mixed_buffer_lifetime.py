"""Archive #34/#36/#155/#175/#176: production Python scratch lifetimes.

Execute the real v4 mixed dispatcher, projection/centering/rotation/final inverse
and writer call across layers and steps. Device operators are checking CPU
doubles: this proves wiring/ownership only, not attention or NPU numerics.
"""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.runtime import WorkspaceGeometry
from tools.serving_variants import variant_config


@pytest.mark.parametrize('reuse', [False, True])
@pytest.mark.parametrize('strided', [False, True])
def test_mixed_v4_layers_and_steps_preserve_rotated_kv_until_delayed_writer(monkeypatch, reuse, strided):
    import json
    from pathlib import Path
    from test_prepare_reuse import _fixture, AscendAttentionState
    f = _fixture(monkeypatch, reuse, dim=256, tokens=92)
    w = f.workspace
    config = variant_config(json.loads((Path(__file__).resolve().parents[1] / 'configs/target.json').read_text()), 'candidate')
    config['experimental_prepare_reuse'] = reuse
    f.impl.provider.config = config
    w.geometry = WorkspaceGeometry(92, 6, 1, 256, cube_cores=1,
        history_cluster_size=16, c16_l1_reuse=True, aligned_math=True, official_math=True)
    for name, shape, dtype in (
        ('query_rot', (92, 6, 256), torch.bfloat16),
        ('query_rot_bf16', (92, 6, 256), torch.bfloat16),
        ('key_rot_bf16', (92, 1, 256), torch.bfloat16),
        ('value_rot_bf16', (92, 1, 256), torch.bfloat16),
        ('centered_key_bf16', (92, 1, 256), torch.bfloat16),
        ('final_status', (92, 6), torch.int32),
        ('final_lse', (92, 6), torch.float32)):
        setattr(w, name, torch.empty(shape, dtype=dtype))
    w.cluster_stats = torch.empty(1, 8, dtype=torch.int64)
    for index, name in enumerate(('full0', 'full1')):
        state = f.states[name]
        state.cache_format = 'striped_rotated_fp32_v3'
        state.rotation_k_bf16 = torch.eye(256, dtype=torch.bfloat16).roll(index + 1, 1)
        state.rotation_v_bf16 = torch.eye(256, dtype=torch.bfloat16).roll(index + 3, 1)
        state.key_mean_bf16 = torch.arange(256).remainder(5).bfloat16() * (index + 1) / 8
        state.snapshots = NS(sink_tokens=1024, recent_tokens=2048, ring_tokens=2051, speculative_tokens=3)
    ops = f.impl.provider.ops
    events, audit = [], {}

    def prepare(starts, lens, slots, tasks, positions, *attrs):
        events.append('prepare')
        tasks.zero_()
        for request, (begin, end) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist())):
            positions[begin:end] = torch.arange(lens[request] - (end - begin), lens[request])

    def qcopy(q, slots, out, status, cores):
        out.copy_(q); status.zero_()

    def reader(*args, family):
        n = args[0].shape[0]
        begin, end = (0, 4) if n == 4 else (4, 89)
        assert n in (4, 85)
        assert family == ('q4' if n == 4 else 'c4')
        for value, name in zip((args[0], args[1], args[2], args[3]), ('q', 'q', 'k', 'v')):
            assert torch.equal(value, audit[name][begin:end]), (family, name)
        # A deterministic checking double makes scratch overwrites visible;
        # it does not implement or claim an attention numerical reference.
        merged = audit['merged'][begin:end]
        args[11].copy_(merged[:, :, None].expand_as(args[11]))
        args[12].zero_(); args[13].zero_()
        events.append(family)

    def final_copy(value, lse, output, output_lse, status):
        output.copy_(value); output_lse.copy_(lse.squeeze(-1)); status.zero_()
        events.append('inverse')

    def writer(kr, vr, wk, wv, slots, positions, raw, *args):
        n = len(kr)
        begin, end = (0, 4) if n == 4 else (4, 89)
        assert torch.equal(kr, audit['k'][begin:end])
        assert torch.equal(vr, audit['v'][begin:end])
        assert kr.data_ptr() == wk.data_ptr() == w.key_rot_bf16.data_ptr()
        assert vr.data_ptr() == wv.data_ptr() == w.value_rot_bf16.data_ptr()
        assert raw is audit['state'].raw
        assert torch.equal(slots, audit['slots'][begin:end])
        assert torch.equal(positions, audit['positions'][begin:end])
        assert args[-4:] == (1024, 2051, .96, .92)
        args[3].zero_()  # store status after window K/V/tags
        events.append('store')

    ops.prepare_official_attention_tasks_out = prepare
    ops.copy_validate_bf16_query_out = qcopy
    ops.attention_cv_official_decode_out = lambda *args: reader(*args, family='q4')
    ops.attention_cv_official_cluster4_out = lambda *args: reader(*args, family='c4')
    ops.copy_validate_current_out = final_copy
    ops.store_aligned_int2_out = writer
    generator = torch.Generator().manual_seed(176)
    pointers = [getattr(w, n).data_ptr() for n in ('query_input', 'key_rot_bf16', 'value_rot_bf16', 'tasks', 'positions', 'slots')]
    for step in range(2):
        contexts = (5374 + 4 * step, 4354 + 85 * step)
        positions = torch.cat((torch.arange(contexts[0], contexts[0] + 4),
                               torch.arange(contexts[1], contexts[1] + 85)))
        slots = torch.cat((positions.to(torch.int32), torch.full((3,), -1, dtype=torch.int32)))
        metadata = replace(f.metadata, mixed_decode_split=True, num_reqs=2,
            query_start_loc=torch.tensor([0, 4, 89], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4, 89], dtype=torch.int32),
            seq_lens=torch.tensor([contexts[0] + 4, contexts[1] + 85], dtype=torch.int32),
            slot_mapping=slots, block_tables=torch.zeros(2, 64, dtype=torch.int32),
            current_cumulative=(4, 89), num_actual_tokens=89, max_query_len=85,
            num_input_tokens=92, attn_state=AscendAttentionState.ChunkedPrefill)
        f.invocation.attn_metadata = {name: metadata for name in f.states}
        for name in ('full0', 'full1'):
            state = f.states[name]
            joint = torch.randn(92, 8 * 256, generator=generator).bfloat16()
            q, k, v = joint.split((6 * 256, 256, 256), -1)
            if not strided:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            original = [x.clone() for x in (q, k, v)]
            audit.update(state=state, slots=slots, positions=positions,
                q=q.view(92, 6, 256) @ state.rotation_k_bf16,
                k=(k.view(92, 1, 256) - state.key_mean_bf16).bfloat16() @ state.rotation_k_bf16,
                v=v.view(92, 1, 256) @ state.rotation_v_bf16)
            audit['merged'] = audit['q'].float() / 32 + audit['v'].expand(-1, 6, -1).float()
            expected = audit['merged'].bfloat16() @ state.rotation_v_bf16.T
            expected[89:] = 0
            output = torch.full_like(q, float('nan'))
            f.impl.forward(NS(layer_name=name), q, k, v, state.packed, metadata, output=output)
            assert torch.equal(output.view(92, 6, 256), expected)
            assert all(torch.equal(a, b) for a, b in zip((q, k, v), original))
    assert events.count('prepare') == (4 if reuse else 8)
    assert [e for e in events if e != 'prepare'] == ['q4', 'inverse', 'store', 'c4', 'inverse', 'store'] * 4
    assert pointers == [getattr(w, n).data_ptr() for n in ('query_input', 'key_rot_bf16', 'value_rot_bf16', 'tasks', 'positions', 'slots')]
