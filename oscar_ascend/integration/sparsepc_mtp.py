"""Authenticate the shifted MTP input at published SparsePC checkpoints.

Incomplete prefill steps can insert a sampler backup at their last slot. A
later true input at C cannot repair a wrong draft KV already written earlier
in that prefix. Retain one device boolean per unfinished producer, checking
the complete chain before publishing. No host/device wait is needed here.
"""


def observe_first_pass(proposer, bridge, result, next_ids, target_pos, step):
    runner = proposer.runner
    batch = runner.input_batch
    n = batch.num_reqs
    if not n or proposer.needs_extra_input_slots or getattr(runner, "pcp_manager", None) is not None:
        return
    base = batch.num_computed_tokens_cpu[:n]
    prompt_len = batch.num_prompt_tokens[:n]
    if not (base < prompt_len).any():
        return
    num_tokens, selected, cad, _ = result
    starts = cad.query_start_loc_cpu[:n+1].tolist()
    if (len(starts) != n+1 or starts[0] != 0 or starts[-1] > num_tokens
            or len(selected) < n or len(next_ids) < n):
        return
    effective_pos = proposer._get_positions(num_tokens)
    if min(target_pos.shape[-1], effective_pos.shape[-1], len(proposer.input_ids)) < starts[-1]:
        return
    cuts_by_offset = {}
    if step is not None:
        for c in step.captures:
            if c.next_token is not None:
                cuts_by_offset.setdefault(c.token_offset, []).append(c)
    restored = {}
    if step is not None and bridge.plan:
        restored = {rid: c for rid, gen, c, *_ in bridge.plan.restores}
    probes = []
    uses = []
    inherited = []
    for row, (begin, stop) in enumerate(zip(starts, starts[1:])):
        rid = batch.req_ids[row]
        start = int(base[row])
        end = start + stop-begin
        if stop <= begin or start >= int(prompt_len[row]):
            continue
        # Never join a new allocation to a stale request-ID proof. A previous
        # sparse hit has independently authenticated its inherited prefix.
        if start == 0 or restored.get(rid) == start:
            prior = True
        else:
            proved_until, prior = bridge.mtp_prefix.get(rid, (None, False))
            if proved_until != start:
                prior = False
        if prior is False:
            bridge.mtp_prefix.pop(rid, None)
            continue
        # A single end probe can both publish a checkpoint and carry the
        # authentication into the next prefill step.
        targets = {}
        for c in cuts_by_offset.get(begin, ()):
            if c.start == start and c.end == end:
                targets[(c.position, c.next_token)] = (c, None)
        tokens = runner.requests[rid].prompt_token_ids
        if tokens is not None and end < len(tokens):
            boundary = end, int(tokens[end])
            capture, _ = targets.get(boundary, (None, None))
            targets[boundary] = (capture, rid)
        else:
            bridge.mtp_prefix.pop(rid, None)
        for (position, expected), use in targets.items():
            probes.append((row, begin, stop, begin+position-start-1, position-1, expected))
            inherited.append(prior)
            uses.append(use)
    if not probes:
        return
    import torch
    # Batch the gather/compare on device even for 128 simultaneous prefills.
    # Scalar operations or readbacks per checkpoint would serialize the worker.
    dev = next_ids.device
    data = torch.tensor(probes, dtype=torch.int64, device=dev)
    row, begin, stop, i, position, expected = data.unbind(1)
    valid = ((cad.query_start_loc[row] == begin) & (cad.query_start_loc[row+1] == stop)
             & (proposer.input_ids[i] == expected)
             & (target_pos[...,i] == position).reshape(-1, len(probes)).all(0)
             & (effective_pos[...,i] == position).reshape(-1, len(probes)).all(0)
             & ((i+1 != stop) | ((selected[row] == i) & (next_ids[row] == expected))))
    if any(p is not True for p in inherited):
        good = valid.new_ones(())
        valid = valid & torch.stack([good if p is True else p for p in inherited])
    for (capture, rid), ok, probe in zip(uses, valid.unbind(), probes):
        if capture is not None:
            step.record_lookahead(capture, ok)
        if rid is not None:
            bridge.mtp_prefix[rid] = probe[4]+1, ok
