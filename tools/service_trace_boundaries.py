"""Archive #163/#174/#180: bounded, logical GDN state observations.

Only the isolated diagnostic bootstrap installs these external wrappers.
The native cache and operators are never modified. Device-side gathers/copies
and counters can be recorded by graph capture; reset and drain are host seams.
Missing hooks or unsupported mappings are explicit gaps, not zero differences.
"""
from __future__ import annotations

import re
import functools
import importlib
import sys


BOUNDARIES = ("gdn.ssm.in", "gdn.ssm.out", "gdn.conv.in", "gdn.conv.out")
REASONS = {
    0: None,
    1: "native GDN state mapping was not observed",
    2: "forward context or layer metadata unavailable",
    3: "unsupported mixed or unrecognized GDN metadata",
    4: "native cache missing, noncontiguous, or unsupported dtype/geometry",
    5: "native device index, accepted count, or history extent is invalid",
    6: "native initial-state metadata unavailable",
    7: "prefill context parallel state handoff is not instrumented",
    8: "speculative conv writeback cannot identify first target history",
}
MODE_NAMES = {1: "prefill", 2: "speculative", 3: "decode"}


def _forward_context():
    from vllm.forward_context import get_forward_context
    return get_forward_context()


class GDNObserver:
    """Sample the first real request using native state indices, never block 0.

    The collector admits only one real request before it drains these buffers.
    Graph padding may add rows; all gathers use logical request row zero. SSM
    takes the first bounded flattened values. Conv takes bounded leading
    channels from every history position. Values are copied to FP32, which
    exactly represents the supported FP16/BF16/FP32 source values.
    """

    def __init__(self, collector, module, layer, device, *, context_getter=None):
        import torch
        self.torch, self.collector, self.module, self.layer = torch, collector, module, layer
        self.context_getter = context_getter or _forward_context
        self.limit = int(collector.plan.get("max_tensor_elements", 4096))
        if not 1 <= self.limit <= 16384:
            raise ValueError("GDN observation bound must be in 1..16384")
        # Storage is allocated before graph capture and never replaced.
        self.values = torch.empty((4, self.limit), dtype=torch.float32, device=device)
        # stamp, status, mode, page, accepted, offset, sampled, full, initial,
        # channels, history, source dtype, query length.
        self.info = torch.zeros((4, 13), dtype=torch.int64, device=device)
        self.ordinal = torch.arange(self.limit, dtype=torch.int64, device=device)
        original = getattr(module, "_forward_core", None)
        if not callable(original):
            raise ValueError("GDN diagnostic requires the native opaque-op _forward_core seam")
        if getattr(original, "_oscar_trace_boundary", False):
            raise ValueError("GDN diagnostic wrapper already installed")
        @functools.wraps(original)
        def core(*args, **kwargs):
            # The native custom op invokes this Python implementation while
            # enqueuing actual device work. Keeping copies inside it prevents
            # a compiler from moving hidden-cache gathers across that op.
            if torch.compiler.is_compiling():
                return original(*args, **kwargs)
            self._observe(False)
            result = original(*args, **kwargs)
            self._observe(True)
            return result
        core._oscar_trace_boundary = True
        module._forward_core = core

    def reset(self):
        self.info.zero_()

    def _mark(self, slots, reason):
        for slot in slots:
            self.info[slot, 1].fill_(reason)

    def _tensor(self, value):
        return isinstance(value, self.torch.Tensor) and value.numel() > 0

    def _scalar(self, value):
        if not self._tensor(value) or value.device != self.info.device:
            return None
        return value.reshape(-1)[:1].to(device=self.info.device, dtype=self.torch.int64)

    def _capture(self, slot, cache, page, accepted, offset, mode, initial,
                 valid, *, history=None, query_length=None):
        torch = self.torch
        if (not self._tensor(cache) or cache.ndim < 2 or cache.shape[0] < 1
                or not cache.is_contiguous() or cache.device != self.info.device
                or cache.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            self._mark((slot,), 4)
            return
        page = page.reshape(1).to(device=cache.device, dtype=torch.int64)
        valid = valid & (page >= 0) & (page < cache.shape[0])
        safe_page = page.clamp(0, cache.shape[0] - 1)
        full = cache[0].numel()
        if history is None:
            size = min(self.limit, full)
            indices = safe_page * full + self.ordinal[:size]
            sample = torch.index_select(cache.view(-1), 0, indices)
            channels = full
            history_count = 1
        else:
            if cache.ndim != 3 or not 1 <= history <= cache.shape[1] or self.limit < history:
                self._mark((slot,), 4)
                return
            channels = min(cache.shape[2], self.limit // history)
            size = history * channels
            history_count = history
            valid = valid & (offset >= 0) & (offset + history <= cache.shape[1])
            safe_offset = offset.clamp(0, cache.shape[1] - history)
            # Bounded index generation: no full cache or full state copy.
            positions = self.ordinal[:size] // channels
            column = self.ordinal[:size] % channels
            indices = safe_page * full + (safe_offset + positions) * cache.shape[2] + column
            sample = torch.index_select(cache.view(-1), 0, indices)
            full = history * cache.shape[2]
        if initial is not None:
            sample = torch.where(initial.to(torch.bool), sample, torch.zeros_like(sample))
            self.info[slot, 8].copy_(initial.reshape(()).to(torch.int64))
        else:
            self.info[slot, 8].fill_(1)
        self.values[slot, :size].copy_(sample)
        self.info[slot, 1].copy_(torch.where(valid, 0, 5).reshape(()))
        self.info[slot, 2].fill_(mode)
        self.info[slot, 3].copy_(page.reshape(()))
        self.info[slot, 4].copy_(accepted.reshape(()))
        self.info[slot, 5].copy_(offset.reshape(()))
        self.info[slot, 6].fill_(size)
        self.info[slot, 7].fill_(full)
        self.info[slot, 9].fill_(channels)
        self.info[slot, 10].fill_(history_count)
        self.info[slot, 11].fill_({torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}[cache.dtype])
        if query_length is not None:
            self.info[slot, 12].copy_(query_length.reshape(()))

    def _observe(self, outgoing):
        torch = self.torch
        slots = (1, 3) if outgoing else (0, 2)
        for slot in slots:
            self.info[slot, 0].add_(1)
        self._mark(slots, 1)
        try:
            context = self.context_getter()
            metadata = context.attn_metadata
            if not isinstance(metadata, dict):
                self._mark(slots, 2)
                return
            meta = metadata.get(self.module.prefix)
        except (AttributeError, KeyError, RuntimeError):
            self._mark(slots, 2)
            return
        if meta is None:
            self._mark(slots, 2)
            return
        pcp = getattr(getattr(self.collector.runner, "parallel_config", None),
                      "prefill_context_parallel_size", None)
        if pcp is None:
            config = getattr(self.collector.runner, "vllm_config", None)
            pcp = getattr(getattr(config, "parallel_config", None),
                          "prefill_context_parallel_size", 1)
        if pcp != 1:
            self._mark(slots, 7)
            return
        cache = getattr(self.module, "kv_cache", None)
        if not isinstance(cache, (tuple, list)) or len(cache) != 2:
            self._mark(slots, 4)
            return
        conv, ssm = cache
        prefills, decodes = getattr(meta, "num_prefills", None), getattr(meta, "num_decodes", None)
        spec = getattr(meta, "spec_sequence_masks", None)
        if type(prefills) is not int or type(decodes) is not int:
            self._mark(slots, 3)
            return
        initial = conv_initial = None
        accepted = self.info.new_ones((1,))
        offset = self.info.new_zeros((1,))
        valid = self.info.new_ones((1,), dtype=torch.bool)
        query_length = None
        if prefills == 1 and decodes == 0 and spec is None:
            mode = 1
            page = self._scalar(getattr(meta, "prefill_state_indices", None))
            has_initial = self._scalar(getattr(meta, "prefill_has_initial_state", None))
            if has_initial is None:
                self._mark(slots, 6)
                return
            if not outgoing:
                initial = has_initial != 0
            conv_meta = getattr(getattr(meta, "non_spec_prefill_metadata", None), "causal_conv1d", None)
            conv_init = self._scalar(getattr(conv_meta, "initial_state_mode", None))
            if not outgoing:
                conv_initial = valid.new_zeros((1,)) if conv_init is None else conv_init != 0
        elif prefills == 0 and decodes == 0 and spec is not None:
            mode = 2
            table = getattr(meta, "spec_state_indices_tensor", None)
            conv_meta = getattr(getattr(meta, "spec_decode_metadata", None), "spec_causal_conv1d", None)
            accepted = self._scalar(getattr(conv_meta, "num_accepted_tokens", None))
            if (not self._tensor(table) or table.ndim != 2 or accepted is None
                    or table.shape[1] < 1 or table.device != self.info.device):
                self._mark(slots, 3)
                return
            valid = valid & (accepted >= 1) & (accepted <= table.shape[1])
            column = (accepted - 1).clamp(0, table.shape[1] - 1)
            page = table[0, :1] if outgoing else torch.index_select(table[0], 0, column)
            page = page.to(torch.int64)
            starts = getattr(conv_meta, "query_start_loc", None)
            if (not self._tensor(starts) or starts.numel() < 2
                    or starts.device != self.info.device):
                self._mark(slots, 3)
                return
            query_length = (starts.reshape(-1)[1:2] - starts.reshape(-1)[:1]).to(
                device=self.info.device, dtype=torch.int64)
            valid = valid & (query_length >= 1)
        elif prefills == 0 and decodes >= 1 and spec is None:
            mode = 3
            page = self._scalar(getattr(meta, "non_spec_state_indices_tensor", None))
            conv_meta = getattr(getattr(meta, "non_spec_decode_metadata", None), "causal_conv1d", None)
        else:
            self._mark(slots, 3)
            return
        if page is None:
            self._mark(slots, 3)
            return
        self._capture(slots[0], ssm, page, accepted, offset, mode, initial, valid,
                      query_length=query_length)
        conv_page = self._scalar(getattr(conv_meta, "cache_indices", None))
        width = getattr(self.module, "conv_kernel_size", None)
        if conv_page is None or type(width) is not int or width < 2 or not self._tensor(conv):
            self._mark((slots[1],), 4)
            return
        if mode == 2:
            if conv.ndim != 3 or conv.shape[1] < width - 1:
                self._mark((slots[1],), 4)
                return
            if outgoing:
                # Native width4 writes old[accepted:accepted+2], then each
                # input token. The first three entries are target0's history.
                if width != 4:
                    self._mark((slots[1],), 8)
                    return
                valid = valid & (query_length + width - 2 <= conv.shape[1])
            else:
                # Match native ProcessDefault's bounded accepted-1 offset.
                offset = (accepted - 1).clamp(0, conv.shape[1] - (width - 1))
        self._capture(slots[1], conv, conv_page, accepted, offset, mode,
                      conv_initial, valid, history=width - 1, query_length=query_length)

    def drain(self):
        rows = self.info.detach().cpu().tolist()
        result = []
        for slot, fields in enumerate(rows):
            stamp, code, mode, page, accepted, offset, size, full, initial, channels, history, dtype, qlen = fields
            reason = REASONS.get(code, "unknown GDN observation status")
            if stamp != 1:
                reason = f"GDN hook replay count is {stamp}, expected one"
            commitment = "native incoming effective state" if slot in (0, 2) else "native written state"
            if mode == 2 and slot in (1, 3):
                commitment = "first target candidate; only retained as committed state in forced one-token mode"
            extra = dict(mapping="native metadata, logical request row 0", mode=MODE_NAMES.get(mode, "unknown"),
                         physical_page=page, accepted_tokens=accepted, history_offset=offset,
                         sampled_elements=size, state_elements=full, source_dtype={1: "float16", 2: "bfloat16", 3: "float32"}.get(dtype),
                         captured_dtype="float32", sample_layout=("flattened prefix" if slot < 2 else
                            f"{history} history positions x {channels} leading channels"),
                         initial_state_used=bool(initial), query_length=qlen,
                         commitment=commitment, forced_one_token=self.collector.plan["mode"] == "force",
                         coverage="bounded sample, not full cache/state verification")
            extra["logical_boundary_metadata"] = dict(native_gdn_mode=MODE_NAMES.get(mode, "unknown"),
                accepted_tokens=accepted, initial_state_used=bool(initial),
                query_length=qlen, history_offset=offset, sampled_elements=size,
                state_elements=full, history_positions=history)
            context = getattr(self.collector, "context", None)
            if slot in (0, 2) or mode in (2, 3):
                extra["selected_physical_row"] = 0
            elif mode == 1 and context and context.get("n", 0) > 0:
                extra["selected_physical_row"] = context["n"] - 1
            tensor = None if reason else self.values[slot, :size].detach().cpu().clone()
            result.append(dict(layer=self.layer, boundary=BOUNDARIES[slot], tensor=tensor,
                               reason=reason, extra=extra))
        return result


OSCAR_POINTS = ("query.in", "key.in", "value.in", "query.rotated", "key.centered",
                "key.rotated", "value.rotated", "attention.rotated", "attention.lse",
                "attention.output", "store.key.rotated", "store.value.rotated",
                "store.packed", "store.window.key", "store.window.value")


class OscarObserver:
    """Copies inside OSCAR's opaque attention execution, in actual queue order."""

    def __init__(self, collector, layer, device):
        import torch
        self.torch, self.collector, self.layer = torch, collector, layer
        self.limit = int(collector.plan.get("max_tensor_elements", 4096))
        self.values = torch.empty((len(OSCAR_POINTS) * 2, self.limit), dtype=torch.float32, device=device)
        # stamp, valid, logical position, original row extent, elements,
        # full row elements. Positions are written by native prepare kernels.
        self.info = torch.zeros((len(OSCAR_POINTS) * 2, 6), dtype=torch.int64, device=device)
        self.ordinal = torch.arange(self.limit, dtype=torch.int64, device=device)
        self.cache_format = None

    def reset(self):
        self.info.zero_()

    def _save(self, point, side, values, position, valid, extent, full):
        index = OSCAR_POINTS.index(point) * 2 + side
        size = min(values.numel(), self.limit)
        self.values[index, :size].copy_(values.reshape(-1)[:size])
        self.info[index, 0].add_(1)
        self.info[index, 1].copy_(valid.reshape(()).to(self.torch.int64))
        self.info[index, 2].copy_(position.reshape(()).to(self.torch.int64))
        self.info[index, 3].fill_(extent)
        self.info[index, 4].fill_(size)
        self.info[index, 5].fill_(full)

    def observe(self, point, value, positions, slots=None):
        torch = self.torch
        if (not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] < 1
                or not value.is_contiguous() or value.device != self.info.device
                or value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.uint8)
                or not isinstance(positions, torch.Tensor) or positions.device != value.device
                or positions.numel() < value.shape[0]):
            return
        n = value.shape[0]
        for side, row in enumerate((0, n - 1)):
            position = positions.reshape(-1)[row:row + 1]
            valid = position >= 0
            if slots is not None:
                if slots.device != value.device or slots.numel() < n:
                    continue
                valid = valid & (slots.reshape(-1)[row:row + 1] >= 0)
            sample = value[row].reshape(-1)
            self._save(point, side, sample[:self.limit], position, valid, n, sample.numel())

    def observe_store(self, state, slots, positions, rows):
        """Bind new packed bytes and exact snapshots to writer slot/tag ABI.

        This covers the official page-owned rotated-window format only. It
        does not infer a request-window lease or restore historical KV.
        """
        torch = self.torch
        if (getattr(state, "cache_format", None) != "striped_rotated_fp32_v3"
                or getattr(state, "window_map", None) is not None
                or rows < 1 or slots.device != self.info.device or positions.device != self.info.device
                or slots.numel() < rows or positions.numel() < rows):
            return
        spec, snapshots = state.spec, state.snapshots
        self.cache_format = state.cache_format
        names = ("block_size", "num_kv_heads", "head_size", "conv_bytes", "ssm_bytes")
        if any(type(getattr(spec, name, None)) is not int or getattr(spec, name) <= 0 for name in names):
            return
        block, heads, dim = spec.block_size, spec.num_kv_heads, spec.head_size
        blocks, sink, ring = state.num_blocks, snapshots.sink_tokens, snapshots.ring_tokens
        if type(blocks) is not int or blocks < 1 or type(sink) is not int or sink < 0 or type(ring) is not int or ring < 1:
            return
        raw, tags, wk, wv = state.raw, state.window_tags, state.window_key, state.window_value
        head_bytes = dim // 2 + 16  # source-bound aligned FP32 metadata format
        token_bytes = heads * head_bytes
        if (dim not in (64, 128, 256) or raw.dtype != torch.uint8 or not raw.is_contiguous()
                or raw.device != self.info.device or raw.ndim != 1
                or tags.ndim != 2 or tags.shape[0] != blocks or tags.shape[1] < sink + ring
                or tuple(wk.shape) != tuple(wv.shape) or wk.ndim != 4
                or tuple(wk.shape[:2]) != tuple(tags.shape) or tuple(wk.shape[2:]) != (heads, dim)
                or any(tensor.device != self.info.device for tensor in (tags, wk, wv))
                or token_bytes * block > spec.ssm_bytes
                or blocks * (spec.conv_bytes + spec.ssm_bytes) > raw.numel()):
            return
        for side, row in enumerate((0, rows - 1)):
            slot = slots.reshape(-1)[row:row + 1].to(torch.int64)
            position = positions.reshape(-1)[row:row + 1].to(torch.int64)
            valid = (slot >= 0) & (slot < blocks * block) & (position >= 0)
            safe_slot = slot.clamp(0, blocks * block - 1)
            page, in_page = safe_slot // block, safe_slot % block
            status = getattr(state.workspace, "store_status", None)
            if isinstance(status, torch.Tensor) and status.shape[0] >= rows:
                valid = valid & (status[row].reshape(-1) == 0).all()
            else:
                valid = valid & False
            base = blocks * spec.conv_bytes + page * spec.ssm_bytes + in_page * token_bytes
            size = min(self.limit, token_bytes)
            packed = torch.index_select(raw, 0, base + self.ordinal[:size])
            self._save("store.packed", side, packed, position, valid, rows, token_bytes)
            window_row = torch.where(position < sink, position, sink + in_page % ring)
            valid_window = valid & (window_row >= 0) & (window_row < tags.shape[1])
            safe_row = window_row.clamp(0, tags.shape[1] - 1)
            # The writer publishes an in-page tag, not an absolute position.
            tag = tags[page, safe_row]
            valid_window = valid_window & (tag == in_page)
            # One bounded KV row only; do not flatten/copy the strided arena.
            if heads * dim <= self.limit:
                self._save("store.window.key", side, wk[page, safe_row], position,
                           valid_window, rows, heads * dim)
                self._save("store.window.value", side, wv[page, safe_row], position,
                           valid_window, rows, heads * dim)

    def drain(self):
        context = getattr(self.collector, "context", None) or {}
        positions = context.get("positions", [])
        if positions and isinstance(positions[0], list):
            positions = positions[0]
        positions = positions[:context.get("n", len(positions))]
        result = []
        for index, fields in enumerate(self.info.detach().cpu().tolist()):
            stamp, valid, position, extent, size, full = fields
            point, side = OSCAR_POINTS[index // 2], "first" if index % 2 == 0 else "last"
            reason = None
            if stamp != 1:
                reason = f"OSCAR boundary replay count is {stamp}, expected one; path may be unsupported or not executed"
            elif not valid:
                reason = "OSCAR slot, position, writer status, or exact-window tag is invalid"
            matches = [row for row, candidate in enumerate(positions) if int(candidate) == position]
            if not reason and len(matches) != 1:
                reason = "cannot uniquely bind OSCAR prepared position to this forward's real input"
            extra = dict(logical_position=position, original_row_extent=extent,
                         sampled_elements=size, row_elements=full, captured_dtype="float32",
                         representation="packed uint8 byte values" if point == "store.packed" else "tensor values",
                         scope="bounded diagnostic copy inside opaque attention execution",
                         domain="original" if point in {"query.in", "key.in", "value.in", "attention.output"}
                         else "OSCAR transformed/storage domain; not directly equal to native original-domain tensors")
            extra["logical_boundary_metadata"] = dict(logical_position=position,
                mapping_valid=bool(valid), original_row_extent=extent, sampled_elements=size,
                row_elements=full, format=self.cache_format, point=point)
            if len(matches) == 1:
                extra["selected_physical_row"] = matches[0]
            result.append(dict(layer=self.layer, boundary=f"oscar.{point}.{side}",
                               tensor=None if reason else self.values[index, :size].detach().cpu().clone(),
                               reason=reason, extra=extra))
        return result


def _install_oscar(collector, model, *, provider=None, math_module=None):
    import torch
    if provider is None:
        api = sys.modules.get("oscar_ascend.integration.runtime_api")
        provider = getattr(api, "_provider", None)
    if provider is None:
        return dict(status="not_active", reason="no OSCAR provider installed; native arm has no OSCAR internals")
    if not getattr(provider, "config", {}).get("experimental_official_math", False):
        return dict(status="unsupported", reason="provider does not select official_math")
    math_module = math_module or importlib.import_module("oscar_ascend.integration.official_math")
    originals = {name: getattr(math_module, name, None) for name in ("rotate_inputs", "store_rotated", "finalize_output")}
    if any(not callable(fn) or getattr(fn, "_oscar_trace_boundary", False) for fn in originals.values()):
        raise ValueError("OSCAR diagnostic seams unavailable or already wrapped")
    observers = {}
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn$", name)
        if match and int(match.group(1)) in collector.plan["layer_ids"]:
            parameter = next(module.parameters(), None)
            if parameter is not None:
                layer = int(match.group(1))
                observers[layer] = OscarObserver(collector, layer, parameter.device)
                collector.boundary_observers.append(observers[layer])
    state_observers = {}
    def resolve(state):
        if torch.compiler.is_compiling():
            return None
        found = state_observers.get(id(state))
        if found is not None:
            return found
        for name, candidate in getattr(provider, "layers", {}).items():
            if candidate is state:
                match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
                if match:
                    found = observers.get(int(match.group(1)))
                    if found is not None:
                        found.cache_format = getattr(state, "cache_format", None)
                        state_observers[id(state)] = found
                    return found
        return None
    @functools.wraps(originals["rotate_inputs"])
    def rotate(ops, state, query, key, value, slots, **kwargs):
        observer = resolve(state)
        positions = state.workspace.positions[:query.shape[0]]
        if observer is not None:
            for point, tensor in (("query.in", query), ("key.in", key), ("value.in", value)):
                observer.observe(point, tensor, positions, slots)
        result = originals["rotate_inputs"](ops, state, query, key, value, slots, **kwargs)
        if observer is not None:
            for point, tensor in zip(("query.rotated", "key.rotated", "value.rotated"), result):
                observer.observe(point, tensor, positions, slots)
            centered = (state.workspace.centered_key_bf16[:key.shape[0]]
                        if getattr(state, "key_mean_bf16", None) is not None else key)
            observer.observe("key.centered", centered, positions, slots)
        return result
    @functools.wraps(originals["store_rotated"])
    def store(ops, state, key, value, slots, positions, config, **kwargs):
        result = originals["store_rotated"](ops, state, key, value, slots, positions, config, **kwargs)
        observer = resolve(state)
        if observer is not None:
            rotated = kwargs.get("rotated_kv")
            if rotated is None:
                rotated = (state.workspace.key_rot_bf16[:key.shape[0]], state.workspace.value_rot_bf16[:key.shape[0]])
            for point, tensor in zip(("store.key.rotated", "store.value.rotated"), rotated):
                observer.observe(point, tensor, positions, slots)
            observer.observe_store(state, slots, positions, key.shape[0])
        return result
    @functools.wraps(originals["finalize_output"])
    def finalize(ops, state, rotated_output, lse, output):
        observer = resolve(state)
        positions = state.workspace.positions[:rotated_output.shape[0]]
        if observer is not None:
            observer.observe("attention.rotated", rotated_output, positions)
            observer.observe("attention.lse", lse, positions)
        result = originals["finalize_output"](ops, state, rotated_output, lse, output)
        if observer is not None:
            observer.observe("attention.output", output.view(rotated_output.shape), positions)
        return result
    for name, wrapper in (("rotate_inputs", rotate), ("store_rotated", store), ("finalize_output", finalize)):
        wrapper._oscar_trace_boundary = True
        setattr(math_module, name, wrapper)
    return dict(status="installed", registered_layers=sorted(observers), points=list(OSCAR_POINTS),
                scope="bounded first/last rows; transformed domains remain labeled; device stamps and prepared positions required",
                storage_scope="new-token packed bytes and exact-window snapshots; not full history or kernel-internal accumulators")


def install_boundaries(collector, model, *, context_getter=None):
    """Install before warmup/capture; return JSON-safe, honest coverage metadata."""
    observers = getattr(collector, "boundary_observers", None)
    if observers is None:
        collector.boundary_observers = observers = []
    coverage = getattr(collector, "boundary_coverage", None)
    if coverage is None:
        collector.boundary_coverage = coverage = {}
    wanted = set(collector.plan["layer_ids"])
    registered, unavailable = [], []
    for name, module in model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.linear_attn$", name)
        if not match or int(match.group(1)) not in wanted:
            continue
        layer = int(match.group(1))
        parameter = next(module.parameters(), None)
        if (parameter is None or not isinstance(getattr(module, "prefix", None), str)
                or not callable(getattr(module, "_forward_core", None))):
            unavailable.append(dict(layer=layer, reason="GDN module lacks device parameter, native prefix, or opaque-op core seam"))
            continue
        observer = GDNObserver(collector, module, layer, parameter.device, context_getter=context_getter)
        observers.append(observer)
        registered.append(layer)
    coverage["gdn"] = dict(registered_layers=registered, unavailable=unavailable,
                           boundaries=list(BOUNDARIES),
                           scope="bounded SSM and convolution history; device replay stamps required",
                           unsupported="mixed real requests and prefill context parallel handoff")
    coverage["oscar"] = _install_oscar(collector, model)
    return coverage
