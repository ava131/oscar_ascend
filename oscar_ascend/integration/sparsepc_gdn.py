"""Observe the native Ascend GDN prefill operands at their actual dispatcher.

Interior states use the same chunk operator on a shortened sequence from its
original cleared/gathered initial state. Reusing a previous checkpoint here
would introduce a BF16 state round between the two prefixes. Neither the extra
output nor its final state is used by the producer's original computation.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.overrides import TorchFunctionMode


@dataclass(frozen=True)
class Row:
    offset: int
    length: int
    chunk_row: int
    chunk_offset: int
    conv_page: int
    ssm_page: int
    warm: bool | None


def _rows(meta):
    starts = meta.non_spec_query_start_loc
    indices = meta.non_spec_state_indices_tensor
    if starts is None or indices is None:
        return {}
    starts = starts.tolist()
    if not starts or starts[0] != 0:
        return {}
    source_rows = meta.non_spec_token_indx
    rows = {}  # flat runner token offset -> actual native non-spec sequence
    num_decode = meta.num_decodes
    # In mixed speculative batches GDN's builder moves the few non-spec
    # decodes into prefill before it builds these tensors.
    if meta.num_prefills > 0:
        cm = meta.non_spec_prefill_metadata.causal_conv1d
    elif num_decode:
        cm = meta.non_spec_decode_metadata.causal_conv1d
    else:
        return {}
    conv_indices = cm.cache_indices
    if conv_indices.ndim == 2:
        conv_indices = conv_indices[:, 0]  # Ascend GetCacheIndex uses the first column.
    conv_ids, ssm_ids = conv_indices.tolist(), indices.tolist()
    prefill_indices = getattr(meta, "prefill_state_indices", None)
    if prefill_indices is not None:
        ssm_ids[num_decode:] = prefill_indices.tolist()
    initial = getattr(cm, "initial_state_mode", None)
    initial = initial.tolist() if initial is not None else None
    first = starts[num_decode] if num_decode else 0
    mapped = source_rows.tolist() if source_rows is not None else None
    for i, (start, end) in enumerate(zip(starts, starts[1:])):
        if end <= start or i >= len(conv_ids) or i >= len(ssm_ids):
            continue
        offset = start
        if mapped is not None:
            if end > len(mapped) or mapped[end-1] - mapped[start] != end-start-1:
                continue
            offset = mapped[start]
        if min(conv_ids[i], ssm_ids[i]) > 0:
            rows[offset] = Row(offset, end-start, i-num_decode, start-first, conv_ids[i], ssm_ids[i],
                               None if initial is None else bool(initial[i]))
    return rows


def _spec_page(meta, offset):
    """Resolve an ordinary committed-column input on the speculative branch."""
    if meta.spec_query_start_loc is None:
        return None
    starts = meta.spec_query_start_loc.tolist()
    tokens = meta.spec_token_indx.tolist()
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        if not a < b <= len(tokens) or tokens[a] != offset:
            continue
        cm = meta.spec_decode_metadata.spec_causal_conv1d
        accepted = cm.num_accepted_tokens[i].item()
        if accepted != 1:
            raise ValueError("SparsePC cannot import a speculative GDN column as a committed prompt state")
        conv_page = cm.cache_indices[i].reshape(-1)[0].item()
        ssm_page = meta.spec_state_indices_tensor[i].reshape(-1)[0].item()
        return conv_page, ssm_page
    return None


def active_state_pages(runner, rid, states, indices, *, offset, metadata=None):
    """Read the actual Ascend GDN destinations following native Mamba preprocessing.

    In all mode the align-mode current-index table can be empty for a newly
    imported request. Check the final metadata against the consumer's GDN page
    table before writing either tensor. The sparse scheduler supplies private
    rows for every non-null recurrent block of the imported request.
    """
    if metadata is None:
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().attn_metadata
    pages = {}
    by_meta = {}
    private = runner.requests[rid].block_ids
    for name in states:
        meta = metadata[name]
        key = id(meta)
        if key not in by_meta:
            row = _rows(meta).get(offset)
            if row is not None and row.warm is False:
                raise ValueError("SparsePC imported GDN state would be cleared by a cold native prefill")
            pair = (row.conv_page, row.ssm_page) if row is not None else _spec_page(meta, offset)
            if pair is None or pair[0] != pair[1] or pair[0] <= 0:
                raise ValueError("SparsePC checkpoint has no committed GDN destination in the native metadata")
            by_meta[key] = pair[0]
        page = by_meta[key]
        if page not in private[indices[name]]:
            raise ValueError("SparsePC GDN destination is not owned by the consuming request")
        pages[name] = page
    return pages


def _conv_at(conv, row, mixed, history, depth, warm):
    """Ascend WriteBackState stores width-1 unfiltered mixed-QKV inputs in SD order."""
    if conv.ndim != 3 or conv.shape[-1] != mixed.shape[-1] or not 0 < history <= conv.shape[1]:
        raise ValueError("unsupported Ascend causal-conv state geometry")
    snapshot = torch.zeros_like(conv[row.conv_page])
    take = min(depth, history)
    # Cold short prefixes have zeros before their first token. For warm
    # prefixes read committed taps before the live conv op writes this page.
    if take < history and warm:
        snapshot[:history-take].copy_(conv[row.conv_page, take:history])
    stop = row.offset + depth
    snapshot[history-take:history].copy_(mixed[stop-take:stop])
    return snapshot


class _ObserveChunk(TorchFunctionMode):
    def __init__(self, op, captures, name, payloads, dtype):
        self.op = op
        self.captures = captures
        self.name = name
        self.payloads = payloads
        self.dtype = dtype

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not self.op:
            return func(*args, **(kwargs or {}))
        q, k, v, beta, initial, lengths, gate, scale = args
        for c, row in self.captures:
            depth = c.position-c.start
            if depth < row.length:
                part = slice(row.chunk_offset, row.chunk_offset+depth)
                # Release this throwaway attention output before launching
                # another prefix or the original full-size producer operation.
                state = func(q[part], k[part], v[part], beta[part],
                             initial[row.chunk_row:row.chunk_row+1],
                             lengths.new_full((1,), depth), gate[part], scale)[1][0]
                self.payloads[c.key].recurrent[self.name] = state.to(dtype=self.dtype, copy=True)
        result = func(*args, **(kwargs or {}))
        for c, row in self.captures:
            if c.position == c.end:
                # Make an independent page and apply the native cache dtype
                # conversion. A batched return view would retain extra HBM.
                self.payloads[c.key].recurrent[self.name] = result[1][row.chunk_row].to(
                    dtype=self.dtype, copy=True)
        return result


@contextmanager
def capture_gdn(step, layer, metadata, mixed, *, op=None):
    if metadata is None:
        yield
        return
    name = layer.prefix
    conv, ssm = layer.kv_cache
    meta_key = id(metadata)
    if meta_key not in step.gdn_rows:
        step.gdn_rows[meta_key] = _rows(metadata)
    rows = step.gdn_rows[meta_key]
    chunks, decodes = [], []
    for c in step.captures:
        row = rows.get(c.token_offset)
        if row is None or row.length != c.end-c.start:
            continue  # A speculative/dummy row cannot publish a committed state.
        if row.chunk_row < 0:
            if row.length == 1:
                decodes.append((c, row))
            continue
        step.payloads[c.key].conv[name] = _conv_at(
            conv, row, mixed, layer.conv_kernel_size-1, c.position-c.start,
            bool(c.start) if row.warm is None else row.warm)
        chunks.append((c, row))
    if chunks:
        if op is None:
            op = torch.ops._C_ascend.npu_chunk_gated_delta_rule
        with _ObserveChunk(op, chunks, name, step.payloads, ssm.dtype):
            yield
    else:
        yield
    for c, row in decodes:
        step.payloads[c.key].conv[name] = conv[row.conv_page].clone()
        step.payloads[c.key].recurrent[name] = ssm[row.ssm_page].clone()
