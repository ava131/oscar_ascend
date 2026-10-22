"""Physical snapshot budgeting at the native controller seam.

Archive #27/#34/#36/#37-49/#127-129: keep native grouping, physical IDs,
MTP ownership and rank reconciliation. No native sources or GDN specs change.
"""
import copy
import json
import os
from pathlib import Path

from ..lifecycle import SnapshotLayout


def snapshot_layout(spec):
    return SnapshotLayout(spec.layout, spec.sink_tokens, spec.recent_tokens,
                          spec.speculative_tokens)


def owner_layouts(config):
    """One snapshot per actual native tensor, including target and MTP owners."""
    from .specs import OscarFullAttentionSpec
    specs = {}
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        per_layer = getattr(spec, "kv_cache_specs", None)
        for name in group.layer_names:
            specs[name] = per_layer[name] if per_layer is not None else spec
    owners = []
    for tensor in config.kv_cache_tensors:
        layouts = [snapshot_layout(specs[name]) for name in tensor.shared_by
                   if isinstance(specs[name], OscarFullAttentionSpec)
                   and not specs[name].request_window_storage]
        if layouts and any(layout != layouts[0] for layout in layouts[1:]):
            raise ValueError("shared FULL allocation has incompatible snapshot geometry")
        owners.append(layouts[0] if layouts else None)
    return owners


def report(event, **fields):
    """Startup evidence, independent of timers and optional dispatch tracing."""
    record = dict(event=event, pid=os.getpid(), **fields)
    print("[oscar] " + json.dumps(record, sort_keys=True), flush=True)
    target = os.environ.get("OSCAR_TARGET_CONFIG")
    if target:
        # The fixed entry supplies logs/<run>/effective-target.json.
        directory = Path(target).resolve().parent
        with (directory / f"snapshot-storage-{os.getpid()}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def budget_configs(native, module, vllm_config, kv_cache_specs, available_memory):
    """Pass native-only budgets to the unchanged native planner.

    Use its actual one-block allocation topology, not layer-count guesses.
    Its admission check and final cross-rank minimum then see the affordable
    capacity. Check overrides against measured memory BEFORE native replaces
    available_memory with the override's implied capacity.
    """
    from .specs import OscarFullAttentionSpec
    if not any(isinstance(spec, OscarFullAttentionSpec) and not spec.request_window_storage
               for worker in kv_cache_specs for spec in worker.values()):
        return native(vllm_config, kv_cache_specs, available_memory)
    if len(kv_cache_specs) != len(available_memory):
        raise ValueError("worker specs and memory budgets must have equal length")
    merged = {}
    for worker in kv_cache_specs:
        for name, spec in worker.items():
            if name in merged and merged[name] != spec:
                raise ValueError("inconsistent FULL/GDN specs across ranks")
            merged[name] = spec
    groups = module.get_kv_cache_groups(vllm_config, copy.deepcopy(merged))
    probe_config = copy.copy(vllm_config)
    probe_config.cache_config = copy.copy(vllm_config.cache_config)
    probe_config.cache_config.num_gpu_blocks_override = None
    adjusted, evidence = [], []
    for worker, memory in zip(kv_cache_specs, available_memory):
        if type(memory) is not int or memory < 0 or memory > 2**63 - 1:
            raise ValueError("measured cache budget must be a nonnegative int64")
        projected = module._project_kv_cache_groups_to_worker(groups, worker)
        if not projected:
            adjusted.append(memory)
            evidence.append(None)
            continue
        native_per_block = module._pool_bytes_per_block(projected)
        one = module.get_kv_cache_config_from_groups(probe_config, projected, native_per_block)
        if one.num_blocks != 1 or sum(t.size for t in one.kv_cache_tensors) != native_per_block:
            raise ValueError("unsupported native cache allocation geometry")
        layouts = owner_layouts(one)
        extra = sum(layout.extra_bytes_per_page for layout in layouts if layout is not None)
        capacity = memory // (native_per_block + extra)
        override = vllm_config.cache_config.num_gpu_blocks_override
        if override is not None:
            if type(override) is not int or not 0 < override <= capacity:
                raise ValueError(f"num_gpu_blocks_override={override!r} exceeds measured snapshot budget capacity={capacity}")
            capacity = override
        if capacity <= 0:
            raise ValueError("insufficient memory for one native block plus exact snapshots")
        adjusted.append(capacity * native_per_block)
        evidence.append((memory, native_per_block, extra, capacity))
    result = native(vllm_config, kv_cache_specs, adjusted)
    for rank, (config, details) in enumerate(zip(result, evidence)):
        if details is None:
            continue
        memory, native_bytes, extra, capacity = details
        if config.num_blocks > capacity:
            raise ValueError("native rank reconciliation exceeds affordable snapshot capacity")
        actual_native = sum(t.size for t in config.kv_cache_tensors)
        actual_extra = 0
        for tensor, layout in zip(config.kv_cache_tensors, owner_layouts(config)):
            if layout is not None:
                if tensor.size % layout.page.page_size_bytes:
                    raise ValueError("native snapshot owner is not page aligned")
                actual_extra += tensor.size // layout.page.page_size_bytes * layout.extra_bytes_per_page
        if actual_native + actual_extra > memory:
            raise ValueError("final native and snapshot allocations exceed measured memory")
        report("snapshot_budget", worker=rank, measured_budget_bytes=memory,
               native_bytes=actual_native, separate_snapshot_bytes=actual_extra,
               total_allocated_bytes=actual_native + actual_extra,
               affordable_blocks=capacity, physical_blocks=config.num_blocks,
               allocation_completed=False,
               owners=[dict(storage_mode=layout.storage_mode,
                            sink_tokens=layout.sink_tokens, recent_tokens=layout.recent_tokens,
                            sink_max=layout.page.block_size,
                            recent_max=layout.page.block_size-layout.speculative_tokens,
                            snapshot_bytes_per_page=layout.required_bytes)
                       for layout in owner_layouts(config) if layout is not None])
    return result
