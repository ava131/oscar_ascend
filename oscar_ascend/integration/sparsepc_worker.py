"""Rank-local SparsePC checkpoint tensors. Positions are exclusive endpoints."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Hashable

_step = ContextVar("sparsepc_worker_step", default=None)


@dataclass(frozen=True)
class CaptureSpec:
    key: Hashable
    position: int
    start: int
    end: int
    token_offset: int
    full_pages: dict[str, tuple[int, ...]]
    next_token: int | None = None


@dataclass(frozen=True)
class RestoreSpec:
    payload: WorkerPayload
    source_pages: dict[str, tuple[int, ...]]
    full_pages: dict[str, tuple[int, ...]]
    gdn_pages: dict[str, int]


@dataclass
class Window:
    start: int
    key: Any
    value: Any


@dataclass
class WorkerPayload:
    position: int
    recurrent: dict = field(default_factory=dict)
    conv: dict = field(default_factory=dict)
    windows: dict[str, Window] = field(default_factory=dict)

    @property
    def nbytes(self):
        tensors = list(self.recurrent.values()) + list(self.conv.values())
        for window in self.windows.values():
            tensors.extend((window.key, window.value))
        return sum(t.numel() * t.element_size() for t in tensors)


def precision_counts(context, scheduled, overlap_depth, sink, recent, *, oscar):
    """Causal query/KV token pairs per FULL layer in this forward's replay."""
    if min(context, scheduled, overlap_depth, sink, recent) < 0:
        raise ValueError("negative SparsePC replay geometry")
    replay = min(scheduled, max(0, overlap_depth - context))
    sink_end = min(sink, context)
    cut = min(context, max(sink_end, context+1-recent))
    history = (cut-sink_end) * replay if oscar else 0
    return {"int2_kv_pairs": history,
            "native_kv_pairs": context*replay + replay*(replay+1)//2 - history}


def _window_start(position, state):
    return min(position, max(state.snapshots.sink_tokens,
                             position - state.snapshots.recent_tokens))


def estimate_capture_bytes(position, full_layers, gdn_layers):
    total = 0
    for layer in gdn_layers.values():
        for tensor in layer.kv_cache:
            total += tensor[0].numel() * tensor.element_size()
    for state in full_layers.values():
        if hasattr(state, "snapshots"):
            rows = position - _window_start(position, state)
            for tensor in (state.window_key, state.window_value):
                total += rows * tensor[0, 0].numel() * tensor.element_size()
    return total


def _runs(state, pages, start, end):
    """Contiguous slices confined to a physical page and one ring revolution."""
    size = state.spec.block_size
    while start < end:
        logical, offset = divmod(start, size)
        row = state.snapshots.row_for_position(start)
        stop = min(end, start + size - offset)
        if start < state.snapshots.sink_tokens:
            stop = min(stop, state.snapshots.sink_tokens)
        else:
            ring = state.snapshots.ring_tokens
            stop = min(stop, start + ring - offset % ring)
        page = pages[logical]
        if not 0 < page < state.num_blocks:
            raise ValueError("SparsePC FULL page is null or out of bounds")
        yield start, stop, page, row, offset
        start = stop


def _copy_native_edge(state, src, dst, count):
    key, value, block, physical = state
    if physical % block:
        raise ValueError("native FULL page has nonintegral kernel block count")
    chunks = physical // block
    for tensor in (key, value):
        if tensor.ndim != 4 or tensor.shape[1] != block:
            raise ValueError("unsupported native FULL KV tensor shape for SparsePC")
        if not 0 < min(src, dst) or (max(src, dst)+1)*chunks > tensor.shape[0]:
            raise ValueError("native FULL page out of bounds")
        a, b = src * chunks, dst * chunks
        whole, tail = divmod(count, block)
        tensor[b:b+whole].copy_(tensor[a:a+whole])
        if tail:
            tensor[b+whole, :tail].copy_(tensor[a+whole, :tail])


def _restore_window(state, name, rec):
    import torch
    oscar = hasattr(state, "snapshots")
    size = state.spec.block_size if oscar else state[3]
    position = rec.payload.position
    whole, tail = divmod(position, size)
    src_pages, dst_pages = rec.source_pages[name], rec.full_pages[name]
    if (len(src_pages) < whole + bool(tail) or len(dst_pages) < whole + bool(tail)
            or tuple(src_pages[:whole]) != tuple(dst_pages[:whole])):
        raise ValueError("complete SparsePC FULL pages must be retained by reference")
    if not tail:
        return
    src, dst = src_pages[whole], dst_pages[whole]
    if src <= 0 or dst <= 0 or dst in src_pages:
        raise ValueError("SparsePC partial FULL page requires a private destination")
    if not oscar:
        _copy_native_edge(state, src, dst, tail)
        return
    if max(src, dst) >= state.num_blocks:
        raise ValueError("SparsePC OSCAR page out of bounds")
    # The production writer stores one contiguous row of codes and FP32
    # quantization metadata for each token in the native SSM stripe.
    state.packed[dst, :tail].copy_(state.packed[src, :tail])
    state.window_tags[dst].fill_(-1)
    if whole == 0:
        sink = min(position, state.snapshots.sink_tokens)
        for tensor in (state.window_key, state.window_value, state.window_tags):
            tensor[dst, :sink].copy_(tensor[src, :sink])
    window = rec.payload.windows[name]
    # Shared complete pages already own the exact tail at their page boundary.
    for a, b, page, row, offset in _runs(state, dst_pages, max(whole*size, window.start), position):
        n, i = b - a, a - window.start
        state.window_key[page, row:row+n].copy_(window.key[i:i+n])
        state.window_value[page, row:row+n].copy_(window.value[i:i+n])
        tags = state.window_tags[page, row:row+n]
        tags.copy_(torch.arange(offset, offset+n, device=tags.device))


def restore_checkpoint(rec, full_layers, gdn_layers):
    if set(rec.payload.conv) != set(gdn_layers) or set(rec.payload.recurrent) != set(gdn_layers):
        raise ValueError("incomplete SparsePC GDN state")
    for name, state in full_layers.items():
        _restore_window(state, name, rec)
    for name, layer in gdn_layers.items():
        conv, ssm = layer.kv_cache
        page = rec.gdn_pages[name]
        if not 0 < page < min(conv.shape[0], ssm.shape[0]):
            raise ValueError("SparsePC restore requires a valid private GDN page")
        conv[page].copy_(rec.payload.conv[name])
        ssm[page].copy_(rec.payload.recurrent[name])


class WorkerStep:
    def __init__(self, captures, restores, full_layers, gdn_layers):
        self.captures = tuple(captures)
        self.restores = tuple(restores)
        self.full_layers = full_layers
        self.gdn_layers = gdn_layers
        self.payloads = {}
        self._states = {id(state): name for name, state in full_layers.items()
                        if hasattr(state, "snapshots")}
        self._checks = {}
        self._copied = {}
        self._cursor = {}
        self._mtp_checked = set()
        self._started = False
        self.gdn_rows = {}

    def _begin(self):
        import torch
        for rec in self.restores:
            restore_checkpoint(rec, self.full_layers, self.gdn_layers)
        for c in self.captures:
            if not 0 <= c.start < c.position <= c.end or c.token_offset < 0 or c.key in self.payloads:
                raise ValueError("invalid or duplicate SparsePC capture")
            payload = self.payloads[c.key] = WorkerPayload(c.position)
            checks = self._checks[c.key] = []
            for name in self._states.values():
                state = self.full_layers[name]
                if state.cache_format != "striped_rotated_fp32_v3":
                    raise ValueError("SparsePC requires OSCAR official rotated BF16 windows")
                start = _window_start(c.position, state)
                rows = c.position - start
                window = payload.windows[name] = Window(start,
                    state.window_key.new_empty((rows, *state.window_key.shape[2:])),
                    state.window_value.new_empty((rows, *state.window_value.shape[2:])))
                # Prior-chunk BF16 rows must be read before this step advances
                # the ring, even if the producer continues beyond the checkpoint.
                for a, b, p, r, offset in _runs(state, c.full_pages[name], start, c.start):
                    i, n = a-start, b-a
                    window.key[i:i+n].copy_(state.window_key[p, r:r+n])
                    window.value[i:i+n].copy_(state.window_value[p, r:r+n])
                    tags = state.window_tags[p, r:r+n]
                    checks.append((tags == torch.arange(offset, offset+n, device=tags.device)).all())
                self._copied[c.key, name] = max(0, c.start - start)
        self._started = True

    @contextmanager
    def activate(self):
        if not self._started:
            self._begin()
        token = _step.set(self)
        try:
            yield self
        finally:
            _step.reset(token)

    def record_rotated(self, state, key, value, slots, positions):
        import torch
        name = self._states.get(id(state))
        if name is None:
            return
        # The OSCAR split writers visit contiguous pieces of the original
        # batch in order. Validate both logical position and physical slot.
        base = self._cursor.get(name, 0)
        stop = base + key.shape[0]
        self._cursor[name] = stop
        for c in self.captures:
            win = self.payloads[c.key].windows[name]
            first = max(win.start, c.start, c.start + base - c.token_offset)
            last = min(c.position, c.start + stop - c.token_offset)
            for a, b, p, _, offset in _runs(state, c.full_pages[name], first, last):
                i, dst, n = c.token_offset + a-c.start-base, a-win.start, b-a
                expected = torch.arange(a, b, device=slots.device)
                self._checks[c.key].append(((positions[i:i+n].reshape(-1) == expected) &
                    (slots[i:i+n].reshape(-1) == expected + (p*state.spec.block_size + offset-a))).all())
                win.key[dst:dst+n].copy_(key[i:i+n])
                win.value[dst:dst+n].copy_(value[i:i+n])
                self._copied[c.key, name] += n

    def finish(self):
        import torch
        candidates, checks = [], []
        for c in self.captures:
            payload = self.payloads.get(c.key)
            if (not self.gdn_layers or payload is None or set(payload.recurrent) != set(self.gdn_layers)
                    or set(payload.conv) != set(self.gdn_layers)):
                continue
            if c.next_token is not None and c.key not in self._mtp_checked:
                continue
            if any(self._copied[c.key, name] != c.position - win.start
                   for name, win in payload.windows.items()):
                continue
            candidates.append(c.key)
            flags = self._checks[c.key]
            reference = next(iter(payload.recurrent.values()))
            checks.append(torch.stack(flags).all() if flags else
                          torch.ones((), dtype=torch.bool, device=reference.device))
        # The device read orders state and BF16 copies before rank publication.
        if not checks:
            return {}
        return {key: self.payloads[key] for key, valid in zip(candidates, torch.stack(checks).tolist()) if valid}

    def record_lookahead(self, capture, valid):
        self._checks[capture.key].append(valid)
        self._mtp_checked.add(capture.key)


def install_mtp_proof(cls, patch):
    from .sparsepc_mtp import observe_first_pass
    def observe(original):
        def prepared(proposer, target_token_ids, next_token_ids, target_positions, target_hidden_states,
                     token_indices_to_sample, cad, *args, **kwargs):
            result = original(proposer, target_token_ids, next_token_ids, target_positions,
                              target_hidden_states, token_indices_to_sample, cad, *args, **kwargs)
            bridge = getattr(getattr(proposer, "runner", None), "_sparsepc", None)
            if bridge is not None and proposer.method == "mtp":
                observe_first_pass(proposer, bridge, result, next_token_ids, target_positions, _step.get())
            return result
        return prepared
    patch(cls, "set_inputs_first_pass", observe)


def install_gdn_capture(cls, patch=None):
    """Install these observers only in a SparsePC-enabled worker."""
    if patch is None:
        from ..plugin import _patch as patch
    def observe_gdn(original):
        def wrapped(layer, mixed_qkv, b, a, core_attn_out):
            step = _step.get()
            if step is None or not step.captures or layer.prefix not in step.gdn_layers:
                return original(layer, mixed_qkv, b, a, core_attn_out)
            from vllm.forward_context import get_forward_context
            from .sparsepc_gdn import capture_gdn
            metadata = get_forward_context().attn_metadata[layer.prefix]
            with capture_gdn(step, layer, metadata, mixed_qkv):
                return original(layer, mixed_qkv, b, a, core_attn_out)
        return wrapped

    from . import official_math
    def observe_rotated(writer):
        def record(ops, state, key, value, slots, positions, config, *, rotated_kv=None):
            out = writer(ops, state, key, value, slots, positions, config, rotated_kv=rotated_kv)
            step = _step.get()
            if step is not None and step.captures:
                kr, vr = rotated_kv if rotated_kv is not None else (
                    state.workspace.key_rot_bf16[:key.shape[0]], state.workspace.value_rot_bf16[:value.shape[0]])
                step.record_rotated(state, kr, vr, slots, positions)
            return out
        return record
    patch(cls, "_forward_core", observe_gdn)
    patch(official_math, "store_rotated", observe_rotated)
