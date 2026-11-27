"""CPU witness of prefix-route sensitivity, not model-accuracy attribution."""
from types import SimpleNamespace as NS

import torch

from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy, split_prefix_checkpoint
from tools.official_reference import pack_kv, unpack_kv
from tools.official_runtime_oracle import request_samples


def test_valid_aligned_prefix_reuse_changes_attention_without_stale_state():
    # Use the unchanged16K splitter: both cases schedule16128 fresh tokens.
    # Sample a query within the first chunk, not a fictional unsplit4609 tail.
    dim, length, prefix, position = 256, 32768, 2304, 4608
    scheduler = NS(_oscar_prefix_checkpoint_policy=PrefixCheckpointPolicy(
        2304, 768, ((2304, True),)))
    request = NS(num_computed_tokens=0, num_prompt_tokens=length, num_tokens=length,
                 has_encoder_inputs=False)
    cold_count = split_prefix_checkpoint(scheduler, request, 16384)
    warm_count = split_prefix_checkpoint(scheduler, request, 16384, prefix)
    assert cold_count == warm_count == 16128
    q = torch.zeros((prefix + warm_count, 1, dim), dtype=torch.bfloat16)
    row = torch.tensor([-3., -1., .5, 3.], dtype=torch.bfloat16).repeat(dim // 4)
    k = row.reshape(1, 1, dim).expand_as(q).clone()
    v = k.clone()
    rotation = torch.eye(dim, dtype=torch.bfloat16)
    packed = pack_kv(k[:prefix], v[:prefix], .96, .92)

    def history(indices):
        return unpack_kv(packed[indices], dim, 0)

    def precise(indices):
        return k[indices], v[indices]

    cold = request_samples(q[:cold_count], q[:cold_count], k[:cold_count], v[:cold_count],
                           0, rotation, history, precise, [position], cached_quant_end=0,
                           native_current=True, dequant_mode=0)[position]
    suffix = slice(prefix, prefix + warm_count)
    warm = request_samples(q[suffix], q[suffix], k[suffix], v[suffix], prefix, rotation,
                           history, precise, [position - prefix], cached_quant_end=prefix - 256,
                           native_current=False, dequant_mode=0)[position - prefix]
    # Zero Q makes all weights exact1; this difference comes from INT2 V,
    # not any assumption about closed native FIA probability rounding.
    assert cold[0][0, 2].item() == .5
    assert warm[0][0, 2].item() == .71484375
    assert (cold[0] != warm[0]).sum().item() == 64
    assert torch.equal(cold[1], warm[1])
