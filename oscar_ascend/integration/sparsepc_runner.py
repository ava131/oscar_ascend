"""Rank-local application of scheduler plans on the engine's model stream."""
import os

from ..sparsepc.ack import AckQueue
from .sparsepc_scheduler import intercept
from .sparsepc_worker import CaptureSpec, RestoreSpec, WorkerStep, precision_counts


class SparseRunner:
    def __init__(self, runner):
        self.runner = runner
        self.queue = None
        self.plan = self.step = self.output = None
        self.payloads = {}
        self.restore_done = None
        self.mtp_prefix = {}
        self.oscar = os.getenv("OSCAR_ENABLED") == "1"
        intercept(runner, "execute_model", self.execute)
        intercept(runner, "_model_forward", self.forward)
        intercept(runner, "sample_tokens", self.sample)
        intercept(runner, "_determine_batch_execution_and_padding", self.dispatch)

    def dispatch(self, original, *args, **kwargs):
        warm = False
        spec = getattr(self.runner, "speculative_config", None)
        if (getattr(spec, "method", None) == "mtp" and self.output is not None
                and kwargs.get("force_uniform_decode") is None
                and kwargs.get("max_num_scheduled_tokens") == spec.num_speculative_tokens + 1):
            n = kwargs["num_reqs"]
            batch = self.runner.input_batch
            q = kwargs["num_scheduled_tokens_np"][:n]
            base = batch.num_computed_tokens_cpu[:n]
            warm = ((q == spec.num_speculative_tokens + 1) &
                    (base > 0) & (base < batch.num_prompt_tokens[:n])).any()
        if warm or (self.plan and (self.plan.captures or self.plan.restores)):
            kwargs["force_eager"] = True
        return original(*args, **kwargs)

    def execute(self, original, scheduler_output, *args, **kwargs):
        for rid in (getattr(scheduler_output, "finished_req_ids", None) or ()):
            self.mtp_prefix.pop(rid, None)
        for rid in (getattr(scheduler_output, "preempted_req_ids", None) or ()):
            self.mtp_prefix.pop(rid, None)
        plan = getattr(scheduler_output, "sparsepc_step", None)
        if plan is None:
            self.output = scheduler_output
            try:
                return original(scheduler_output, *args, **kwargs)
            finally:
                self.output = None
        if self.plan is not None:
            raise RuntimeError("SparsePC worker received two unfinished model steps")
        if self.queue is None:
            from vllm.distributed import get_tensor_model_parallel_rank
            self.rank = get_tensor_model_parallel_rank()
            self.queue = AckQueue.open(plan.ack_path)
        if plan.ack_path != self.queue.path:
            raise RuntimeError("SparsePC worker received a different engine's plan")
        self.output, self.plan = scheduler_output, plan
        try:
            if plan.drops:
                # The drop is ordered after all earlier captures and transfers.
                # It has no dependency on the new step's prefill or sampling.
                self.retire(plan.drops)
            result = original(scheduler_output, *args, **kwargs)
            if getattr(self.runner, "execute_model_state", None) is None:
                self.finish()
            return result
        except BaseException:
            self.plan = self.step = self.output = None
            raise

    def layers(self):
        from vllm.v1.kv_cache_interface import MambaSpec
        groups = self.runner.kv_cache_config.kv_cache_groups
        context = self.runner.compilation_config.static_forward_context
        full, states, indices = {}, {}, {}
        if self.oscar:
            from .runtime_api import require_runtime
            provider = require_runtime()
        for i, group in enumerate(groups):
            spec = group.kv_cache_spec
            for name in group.layer_names:
                indices[name] = i
                if isinstance(spec, MambaSpec):
                    states[name] = context[name]
                elif self.oscar:
                    full[name] = provider.layers[name]
                else:
                    key, value = context[name].kv_cache
                    kernel = self.runner.kernel_block_sizes[i]
                    if isinstance(kernel, (list, tuple)):
                        kernel = kernel[0]
                    full[name] = key, value, kernel, spec.block_size
        return full, states, indices

    def prepare(self):
        runner, plan = self.runner, self.plan
        full, states, indices = self.layers()
        self.sink = self.recent = 0
        if self.oscar:
            snapshots = next(iter(full.values())).snapshots
            self.sink, self.recent = snapshots.sink_tokens, snapshots.recent_tokens
        offsets = {}
        offset = 0
        for rid in runner.input_batch.req_ids[:runner.input_batch.num_reqs]:
            offsets[rid] = offset
            offset += self.output.num_scheduled_tokens[rid]
        def full_pages(rid):
            rows = runner.requests[rid].block_ids
            return {name: rows[indices[name]] for name in full}
        caps = [CaptureSpec(gen, c, start, end, offsets[rid], full_pages(rid),
                            getattr(plan, "expected_tokens", {}).get(gen))
                for rid, gen, c, start, end in plan.captures]
        restores = []
        for rid, gen, c, depth, transfer, producer in plan.restores:
            from .sparsepc_gdn import active_state_pages
            dest = active_state_pages(runner, rid, states, indices, offset=offsets[rid])
            src = {name: producer[indices[name]] for name in full}
            restores.append(RestoreSpec(self.payloads[gen], src, full_pages(rid), dest))
        return WorkerStep(caps, restores, full, states)

    def forward(self, original, *args, **kwargs):
        if self.plan is None or not (self.plan.captures or self.plan.restores or self.plan.replays):
            return original(*args, **kwargs)
        self.step = self.prepare()
        with self.step.activate():
            if self.plan.restores:
                import torch
                self.restore_done = torch.npu.Event()
                self.restore_done.record()
            return original(*args, **kwargs)

    def sample(self, original, *args, **kwargs):
        if self.plan is None:
            return original(*args, **kwargs)
        try:
            if self.step is None:
                result = original(*args, **kwargs)
            else:
                with self.step.activate():
                    result = original(*args, **kwargs)
        except BaseException:
            self.plan = self.step = self.output = None
            raise
        self.finish()
        return result

    def retire(self, generations):
        # Pending capture jobs can be evicted even if they were never ready.
        import torch
        event = torch.npu.Event()
        event.record()
        event.synchronize()
        for gen in generations:
            self.payloads.pop(gen, None)
        self.queue.put_many([("drop", gen, self.rank, 0) for gen in generations])

    def finish(self):
        plan, step = self.plan, self.step
        self.plan = self.step = self.output = None
        if plan.restores and step is None:
            raise RuntimeError("SparsePC restore missed its native model forward")
        payloads = step.finish() if step is not None and plan.captures else {}
        records = []
        self.payloads.update(payloads)
        for _, gen, *_ in plan.captures:
            p = payloads.get(gen)
            records.append(("ready" if p else "miss", gen, self.rank, p.nbytes if p else 0))
        if plan.restores:
            self.restore_done.synchronize()
            self.restore_done = None
        for rid, gen, c, depth, transfer, _ in plan.restores:
            records.append(("used", gen, self.rank, transfer))
            if self.rank == 0:
                print(f"[sparsepc] restore request={rid} checkpoint={c} overlap={depth} rank=0", flush=True)
        if self.rank == 0:
            for rid, c, depth, start, end in plan.replays:
                counts = precision_counts(start, end-start, depth, self.sink, self.recent, oscar=self.oscar)
                print(f"[sparsepc] recompute request={rid} checkpoint={c} span=[{start},{end}) "
                      f"int2_kv_pairs={counts['int2_kv_pairs']} native_kv_pairs={counts['native_kv_pairs']} "
                      "unit=query_kv_pairs_per_full_layer", flush=True)
        self.queue.put_many(records)
