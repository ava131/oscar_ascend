"""Archive #163/#174: audit complete mixed metadata after disabling the fold.

Execute the pinned native builder on CPU, including gather/order/graph buffers.
Only the unused Triton chunk-planning payload and conv launch plan are stubs;
no NPU arithmetic or model-quality claim follows from this test.
"""
import ast
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.prefill_state_contract import keep_prefill_state


def builder():
    path = Path(__file__).resolve().parents[1] / 'references/vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'AscendGDNAttentionMetadataBuilder')
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name not in {'__init__', '_init_reorder_batch_threshold'}]
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {
        '_stable_argsort_for_npu', '_treat_single_token_prefills_with_state_as_decodes',
        '_build_actual_seq_lengths'}]
    module = ast.Module(body=funcs + [cls], type_ignores=[])
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef):
            node.returns = None
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                arg.annotation = None
    namespace = dict(torch=torch, NULL_BLOCK_ID=0, PAD_SLOT_ID=-1,
        mamba_get_block_table_tensor=lambda table, *_: table,
        compute_causal_conv1d_metadata=lambda *a, **kw: (None, None, None),
        _build_non_spec_chunked_prefill_metadata=lambda *a: NS(
            chunk_indices_chunk64=None, chunk_offsets_chunk64=None))
    for name in ('GDNAttentionMetadata', 'GDNPrefillMetadata', 'GDNCausalConv1dMetadata',
                 'GDNSpecDecodeMetadata', 'GDNSpecCausalConv1dMetadata', 'GDNDecodeMetadata'):
        namespace[name] = NS
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    b = namespace[cls.name]()
    b.vllm_config = NS(cache_config=NS(mamba_cache_mode='align'),
                      speculative_config=NS(method='mtp'), parallel_config=NS())
    b.kv_cache_spec = None  # Input fixture is already the gathered four-column table.
    b.use_spec_decode = b.use_full_cuda_graph = True
    b.num_spec, b.decode_cudagraph_max_bs = 3, 32
    for name in ('spec_sequence_masks', 'spec_sequence_masks_cpu'):
        setattr(b, name, torch.zeros(32, dtype=torch.bool))
    for name in ('spec_sequence_indices', 'spec_sequence_indices_cpu',
                 'non_spec_sequence_indices', 'non_spec_sequence_indices_cpu',
                 'non_spec_token_indx', 'spec_token_indx'):
        setattr(b, name, torch.zeros(128, dtype=torch.int64))
    for name in ('spec_query_start_loc', 'num_accepted_tokens', 'spec_actual_seq_lengths'):
        setattr(b, name, torch.zeros(33, dtype=torch.int32))
    b.spec_state_indices_tensor = torch.zeros((32, 4), dtype=torch.int32)
    original = type(b)._fold_spec_sized_prefill_chunks_into_spec
    b._fold_spec_sized_prefill_chunks_into_spec = lambda common, mask, counts: keep_prefill_state(
        b, original, common, mask, counts)
    return b


@pytest.mark.parametrize('order', list(permutations(range(4))))
@pytest.mark.parametrize('tail_length', [4, 12])
def test_full_builder_keeps_token_state_order_across_graph_mixed_graph(order, tail_length):
    b = builder()
    table = (torch.arange(16, dtype=torch.int32).reshape(4, 4) + 50)[list(order)]
    counts = torch.tensor([2, 1, 3, 1], dtype=torch.int32)[list(order)]
    base_lengths = [4, 4, 4, tail_length]
    for mixed in (False, True, False):
        prefills = [mixed and i in (1, 3) for i in order]
        lengths = [base_lengths[i] if mixed else 4 for i in order]
        qsl = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
        seq_lens = torch.tensor([5000 + n for n in lengths], dtype=torch.int32)
        common = NS(query_start_loc=qsl, query_start_loc_cpu=qsl,
            is_prefilling=torch.tensor(prefills), seq_lens_cpu_upper_bound=seq_lens,
            seq_lens=seq_lens, compute_num_computed_tokens=lambda: torch.full((4,), 5000),
            block_table_tensor=table, num_reqs=4, num_actual_tokens=sum(lengths))
        drafts = torch.tensor([-1 if p else 3 for p in prefills], dtype=torch.int32)
        meta = b.build(0, common, counts, drafts)
        spec_rows = [i for i, p in enumerate(prefills) if not p]
        prefill_rows = [i for i, p in enumerate(prefills) if p]
        assert meta.num_spec_decodes == len(spec_rows)
        assert meta.num_prefills == len(prefill_rows)
        assert meta.spec_state_indices_tensor.tolist() == table[spec_rows].tolist()
        assert meta.num_accepted_tokens.tolist() == counts[spec_rows].tolist()
        assert meta.spec_decode_metadata.actual_seq_lengths.tolist() == [0] + [lengths[i] for i in spec_rows]
        if mixed:
            assert meta.prefill_state_indices.tolist() == table[prefill_rows, 0].tolist()
            assert meta.prefill_has_initial_state.tolist() == [True] * len(prefill_rows)
            expected_tokens = [j for i in prefill_rows for j in range(qsl[i], qsl[i + 1])]
            assert meta.non_spec_token_indx.tolist() == expected_tokens
            expected_spec = [j for i in spec_rows for j in range(qsl[i], qsl[i + 1])]
            assert meta.spec_token_indx.tolist() == expected_spec
            assert torch.diff(meta.prefill_query_start_loc).tolist() == [lengths[i] for i in prefill_rows]
            conv = meta.non_spec_prefill_metadata.causal_conv1d
            assert conv.cache_indices.tolist() == table[prefill_rows, 0].tolist()
            assert conv.initial_state_mode.tolist() == [True] * len(prefill_rows)
