"""Archive #157/#177: host-only observations; never synchronize device work."""
import json
import time


class ServingStats:
    def __init__(self):
        self.batches = {}
        self.count = self.pure = self.tokens = 0
        self.last = time.monotonic()
        self.requests = {}
        self.cohorts = {'logits_only': {'N': 0, 'tpot_n': 0, 'tpot_sum_s': 0.0}}
        self.mtp = {'events': 0, 'drafted': 0, 'accepted': 0}

    def scheduled(self, scheduler, output):
        rows = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        for r in rows:
            if r.request_id not in self.requests:
                remaining = max(r.num_prompt_tokens - r.num_computed_tokens, 0)
                self.requests[r.request_id] = {'start': time.monotonic(), 'first': None,
                    'last': None, 'tokens': 0, 'cohort': 'logits_only' if remaining <= 1 else 'prefill_required',
                    'request': r, 'preemptions': r.num_preemptions}
        pure = bool(rows) and not output.scheduled_encoder_inputs and all(
            r.num_computed_tokens >= max(r.num_prompt_tokens, r.num_tokens - 1)
            for r in rows)
        self.batches[id(output)] = (output, bool(pure), time.monotonic(), len(rows))

    def completed(self, output, results):
        batch = self.batches.pop(id(output), None)
        if batch is None:
            return
        self.count += 1
        now = time.monotonic()
        for result in results.values():
            for row in result.outputs:
                record = self.requests.get(row.request_id)
                if record is None:
                    continue
                if row.new_token_ids:
                    record['first'] = record['first'] if record['first'] is not None else now
                    record['last'] = now
                    record['tokens'] += len(row.new_token_ids)
                if row.finish_reason is not None:
                    self.requests.pop(row.request_id)
                    if record['request'].num_preemptions != record['preemptions']:
                        record['cohort'] = 'preempted'
                    bucket = self.cohorts.setdefault(record['cohort'], {'N': 0, 'tpot_n': 0, 'tpot_sum_s': 0.0})
                    bucket['N'] += 1
                    if record['tokens'] > 1:
                        bucket['tpot_n'] += 1
                        bucket['tpot_sum_s'] += (record['last'] - record['first']) / (record['tokens'] - 1)
        if batch[1]:
            self.pure += 1
            for result in results.values():
                self.tokens += sum(len(row.new_token_ids) for row in result.outputs)
        self.report()

    def report(self, force=False):
        now = time.monotonic()
        if force or now - self.last >= 30:
            print('[oscar-stats] ' + json.dumps({
                'event': 'DECODE_BATCH_SUMMARY', 'completed_batches': self.count,
                'decode_only_batches': self.pure, 'decode_only_emitted_tokens': self.tokens,
                'outstanding_batches': len(self.batches),
                'request_cohorts': {name: {'N': value['N'], 'mean_tpot_s': value['tpot_sum_s'] / value['tpot_n'] if value['tpot_n'] else None}
                                    for name, value in self.cohorts.items()},
                'mtp': self.mtp,
                'scope': 'scheduler batches; not isolated device throughput'}), flush=True)
            self.last = now


def observer(scheduler):
    if not hasattr(scheduler, '_oscar_serving_stats'):
        scheduler._oscar_serving_stats = ServingStats()
    return scheduler._oscar_serving_stats


def install(module, patch):
    def mtp(original):
        def wrapped(scheduler, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                    num_invalid_spec_tokens, request_id):
            result = original(scheduler, spec_decoding_stats, num_draft_tokens,
                              num_accepted_tokens, num_invalid_spec_tokens, request_id)
            if result is not None and num_draft_tokens:
                counts = observer(scheduler).mtp
                counts['events'] += 1
                counts['drafted'] += num_draft_tokens - (num_invalid_spec_tokens or {}).get(request_id, 0)
                counts['accepted'] += num_accepted_tokens
            return result
        return wrapped
    def scheduled(original):
        def wrapped(scheduler, output):
            observer(scheduler).scheduled(scheduler, output)
            return original(scheduler, output)
        return wrapped

    def completed(original):
        def wrapped(scheduler, output, *args, **kwargs):
            results = original(scheduler, output, *args, **kwargs)
            observer(scheduler).completed(output, results)
            return results
        return wrapped

    def shutdown(original):
        def wrapped(scheduler, *args, **kwargs):
            try:
                return original(scheduler, *args, **kwargs)
            finally:
                observer(scheduler).report(force=True)
        return wrapped
    patch(module.Scheduler, '_update_after_schedule', scheduled)
    patch(module.Scheduler, 'update_from_output', completed)
    patch(module.Scheduler, 'shutdown', shutdown)
    patch(module.Scheduler, 'make_spec_decoding_stats', mtp)
