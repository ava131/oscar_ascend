import pickle
from types import SimpleNamespace as NS

from oscar_ascend.integration import sparsepc_scheduler as sched
from oscar_ascend.sparsepc import CheckpointStore, Placement
from oscar_ascend.sparsepc.ack import AckQueue
from oscar_ascend.sparsepc_config import SPARSEPC_DEFAULTS


class Pages:
    def __init__(self):
        self.freed = []
        self.pool = NS(free_blocks=self.freed.extend)
        self.live = True

    def capture(self, rid, c):
        return {0: (9,)}, ((9, 3),)

    def valid(self, epochs):
        return self.live

    def dense_overlap(self, req, limit):
        return 0

    def proposal(self, c, rows):
        return "source"

    def allocate(self, *args):
        return "admitted", [9]


def scheduler(mtp=False, interval=4, block=1):
    s = sched.SparseScheduler.__new__(sched.SparseScheduler)
    s.native = Pages()
    s.place = Placement(dict(SPARSEPC_DEFAULTS, checkpoint_interval=interval,
                             kernel_block_size=block), 100)
    s.store = CheckpointStore(1000, 2)
    s.queue = AckQueue.create()
    s.scheduler = NS(requests={})
    s.hash_block = s.hist_alignment = 1
    s.mtp, s.oscar = int(mtp), True
    s.sink = s.kv_bytes = s.recent = s.serial = 0
    s.states_bytes = 8
    s.seen, s.retry_native = set(), set()
    s.waiting = set()
    s.admitted, s.resident, s.replaying, s.transfers = {}, {}, {}, {}
    s.producer_spans, s.pending = {}, {}
    return s


def request(rid, tokens):
    # Each index represents a chained prefix identity in the native hash list.
    return NS(request_id=rid, all_token_ids=tokens,
              block_hashes=[tuple(tokens[:i+1]) for i in range(len(tokens))],
              num_computed_tokens=0, num_tokens=len(tokens), num_prompt_tokens=len(tokens),
              skip_reading_prefix_cache=False)


def step(s, req, count):
    s.scheduler.requests[req.request_id] = req
    output = NS(num_scheduled_tokens={req.request_id: count}, finished_req_ids=set())
    return s.plan(lambda value: pickle.loads(pickle.dumps(value)), output)


def test_ready_admit_recompute_and_release_on_final_tp_ack():
    s = scheduler(mtp=True)
    try:
        producer = request("first", list(range(11)))
        plan = step(s, producer, 11).sparsepc_step
        gen = next(gen for _, gen, c, *_ in plan.captures if c == 8)
        consumer = request("other", [*range(10), 80])
        native = lambda req: ("native", 0)
        s.queue.put_many([("ready", gen, 0, 8)])
        s.poll()
        assert s.lookup(native, consumer) == ("native", 0)
        s.queue.put_many([("ready", gen, 1, 8)])
        s.poll()
        assert s.lookup(native, consumer) == ("source", 8)
        assert s.allocate(None, consumer, 2, num_new_computed_tokens=8) == "admitted"
        consumer.num_computed_tokens = 8
        follow = step(s, consumer, 2).sparsepc_step
        assert follow.replays == [("other", 8, 10, 8, 10)]
        assert follow.restores == [("other", gen, 8, 10, 1, {0:(9,)})]
        for rank in (0, 1):
            s.queue.put_many([("used", gen, rank, 1)])
            s.poll()
            assert s.native.freed == ([9] if rank else [])
        # MTP KV at position 7 already depends on the token at position 8.
        different = request("sibling", [*range(8), 90, 91, 92])
        assert s.lookup(native, different) == ("native", 0)
        s.native.live = False
        assert s.lookup(native, consumer) == ("native", 0)
    finally:
        s.queue.close()


def test_unaligned_interval_across_forward_and_native_pressure_retry():
    s = scheduler(interval=17, block=16)
    try:
        req = request("producer", list(range(50)))
        req.num_computed_tokens = 16
        plan = step(s, req, 17).sparsepc_step
        (_, gen, c, start, end), = plan.captures
        assert (c, start, end) == (32, 16, 33)
        s.queue.put_many([("ready", gen, r, 8) for r in (0, 1)])
        s.poll()
        new = request("consumer", list(range(49)))
        native = lambda req: ("native", 0)
        assert s.lookup(native, new) == ("source", 32)
        s.native.allocate = lambda *args: (None, ())
        assert s.allocate(None, new, 2, num_new_computed_tokens=32) is None
        assert s.lookup(native, new) == ("native", 0)
        assert s.lookup(native, new) == ("source", 32)
    finally:
        s.queue.close()
