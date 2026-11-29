"""Scheduler-side ownership of SparsePC's per-rank checkpoint memory budget.

Every generation is a single GDN/conv/K/V transaction. Workers own the
physical payload. A rank acknowledges capture only after its device event
completes, and acknowledges deletion only after its device storage can be
reused. The scheduler drives this class from its serialized engine loop.
"""

from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, field
from itertools import count


@dataclass
class _Checkpoint:
    key: Hashable
    position: int
    cohort: Hashable
    reservation: int
    charged: list[int]
    deferred: list[int]
    ready_ranks: set[int] = field(default_factory=set)
    deleted_ranks: set[int] = field(default_factory=set)
    readers: int = 0
    owners: set[Hashable] = field(default_factory=set)
    retiring: bool = False
    drop_sent: bool = False


class CheckpointStore:
    """FIFO by producing prefix, retaining deeper cuts of an oversized prefix."""

    def __init__(self, budget_bytes: int, tp_size: int):
        if budget_bytes < 0 or tp_size < 1:
            raise ValueError("SparsePC requires a nonnegative budget and at least one rank")
        self.budget_bytes = budget_bytes
        self.tp_size = tp_size
        self._bytes = [0] * tp_size
        self._serial = count(1)
        self._entries: dict[int, _Checkpoint] = {}
        self._by_key: dict[Hashable, int] = {}
        self._fifo: OrderedDict[Hashable, dict[int, int]] = OrderedDict()
        self._drop_queue: dict[int, None] = {}
        self._waiting: list[dict[int, None]] = [{} for _ in range(tp_size)]

    @property
    def used_bytes(self) -> tuple[int, ...]:
        return tuple(self._bytes)

    def contains(self, key: Hashable) -> bool:
        return key in self._by_key

    def present(self, generation: int) -> bool:
        return generation in self._entries

    def position(self, generation: int) -> int:
        return self._entries[generation].position

    def ready(self, key: Hashable) -> int | None:
        gen = self._by_key.get(key)
        if gen is not None and len(self._entries[gen].ready_ranks) == self.tp_size:
            return gen
        return None

    def select_cuts(self, candidates) -> list[int]:
        """Truncate one incoming prefix's batch before any worker allocates it.

        Like the reference store, discard from the smallest position until
        the remaining prefix fits. This avoids staging and evicting shallow
        cuts in the same forward before deeper candidates can be admitted.
        """
        remaining = self.budget_bytes
        selected = []
        for position, size in sorted(candidates, reverse=True):
            if size <= 0:
                raise ValueError("SparsePC capture size must be positive")
            if size > remaining:
                break
            selected.append(position)
            remaining -= size
        return list(reversed(selected))

    def reserve(self, key: Hashable, position: int, cohort: Hashable, rank_bytes: int) -> int | None:
        """Reserve before dispatch. On pressure queue FIFO drops, then retry after ACKs."""
        return self._reserve(key, position, cohort, rank_bytes, ordered=False)

    def reserve_ordered(self, key: Hashable, position: int, cohort: Hashable, rank_bytes: int) -> int | None:
        """Reserve a capture on a worker stream which retires all queued drops first.

        Workers must complete deletions before allocation and reliably report
        each rank's deletions before reporting its new captures. The scheduler
        must omit captures discarded while assembling the same step's batch.
        """
        return self._reserve(key, position, cohort, rank_bytes, ordered=True)

    def _reserve(self, key, position, cohort, rank_bytes, *, ordered):
        if rank_bytes <= 0 or position <= 0:
            raise ValueError("SparsePC position and per-rank reservation must be positive")
        if key in self._by_key or rank_bytes > self.budget_bytes:
            return None
        if max(self._bytes) + rank_bytes > self.budget_bytes:
            self._make_room(cohort, position, rank_bytes)
            if not ordered or max(self._projected(ordered=True)) + rank_bytes > self.budget_bytes:
                return None
        gen = next(self._serial)
        charge = [rank_bytes] * self.tp_size
        deferred = [max(0, b + rank_bytes - self.budget_bytes) for b in self._bytes]
        self._entries[gen] = _Checkpoint(key, position, cohort, rank_bytes, charge, deferred)
        self._by_key[key] = gen
        self._fifo.setdefault(cohort, {})[gen] = position
        for r, debt in enumerate(deferred):
            self._bytes[r] += rank_bytes - debt
            if debt:
                self._waiting[r][gen] = None
        return gen

    def _projected(self, *, ordered):
        result = [0] * self.tp_size
        for gen, entry in self._entries.items():
            if entry.retiring and (not ordered or entry.drop_sent or gen in self._drop_queue):
                continue
            for r, size in enumerate(entry.charged):
                result[r] += size
        return result

    def _fund_waiting(self, rank):
        """Transfer freed physical capacity to ordered replacement reservations."""
        waiting = self._waiting[rank]
        while waiting and self._bytes[rank] < self.budget_bytes:
            gen = next(iter(waiting))
            entry = self._entries[gen]
            n = min(entry.deferred[rank], self.budget_bytes - self._bytes[rank])
            entry.deferred[rank] -= n
            self._bytes[rank] += n
            if not entry.deferred[rank]:
                del waiting[gen]

    def _make_room(self, cohort, position, required):
        # Credit deletions already in flight for eviction planning only. Actual
        # admissions use _bytes, including retiring payloads and live leases.
        projected = self._projected(ordered=False)
        if max(projected) + required <= self.budget_bytes:
            return

        # Trim the incoming prefix itself first if it cannot fit alone. We
        # never remove a deeper cut to make room for a shallower cut of it.
        own = self._fifo.get(cohort, {})
        own_bytes = [sum(self._entries[g].charged[r] for g in own) for r in range(self.tp_size)]
        trim = []
        for gen in sorted(own, key=own.get):
            if max(own_bytes) + required <= self.budget_bytes:
                break
            if own[gen] >= position:
                return
            trim.append(gen)
            for r, size in enumerate(self._entries[gen].charged):
                own_bytes[r] -= size
        for gen in trim:
            for r, size in enumerate(self._entries[gen].charged):
                projected[r] -= size
            self.discard(gen)

        # The reference FIFO evicts whole older prefixes, even if one cut of
        # the victim would be sufficient. Reads do not refresh FIFO order.
        for victim, generations in list(self._fifo.items()):
            if max(projected) + required <= self.budget_bytes:
                break
            if victim == cohort:
                continue
            for gen in tuple(generations):
                for r, size in enumerate(self._entries[gen].charged):
                    projected[r] -= size
                self.discard(gen)

    def prepared(self, generation: int, rank: int, actual_bytes: int) -> bool:
        """Apply a capture ACK; True means all ranks can now serve this generation."""
        self._check_rank(rank)
        entry = self._entries.get(generation)
        if entry is None or entry.retiring:
            return False
        if entry.deferred[rank]:
            raise RuntimeError("SparsePC worker reported capture before its ordered drop acknowledgements")
        if not 0 < actual_bytes <= entry.reservation:
            self.discard(generation)
            return False
        if rank in entry.ready_ranks:
            if actual_bytes != entry.charged[rank]:
                self.discard(generation)
                return False
        else:
            self._bytes[rank] += actual_bytes - entry.charged[rank]
            entry.charged[rank] = actual_bytes
            entry.ready_ranks.add(rank)
            self._fund_waiting(rank)
        return len(entry.ready_ranks) == self.tp_size

    def acquire(self, key: Hashable, owner: Hashable | None = None) -> int | None:
        """Pin a ready generation. Supplying a request owner makes retries idempotent."""
        gen = self.ready(key)
        if gen is not None:
            entry = self._entries[gen]
            if owner is None:
                entry.readers += 1
            else:
                entry.owners.add(owner)
        return gen

    def release(self, generation: int, owner: Hashable | None = None) -> None:
        entry = self._entries.get(generation)
        if entry is None:
            return
        if owner is None:
            if entry.readers == 0:
                return
            entry.readers -= 1
        else:
            entry.owners.discard(owner)
        self._queue_if_unused(generation, entry)

    def discard(self, generation: int) -> None:
        """Hide immediately. Pin tensor storage until leases and device accesses finish."""
        entry = self._entries.get(generation)
        if entry is None or entry.retiring:
            return
        entry.retiring = True
        del self._by_key[entry.key]
        members = self._fifo[entry.cohort]
        del members[generation]
        if not members:
            del self._fifo[entry.cohort]
        self._queue_if_unused(generation, entry)

    def _queue_if_unused(self, generation: int, entry: _Checkpoint):
        if entry.retiring and not entry.readers and not entry.owners and not entry.drop_sent:
            self._drop_queue[generation] = None

    def drain_drops(self) -> tuple[int, ...]:
        """Transfer drop commands to the reliable scheduler -> workers transport."""
        generations = tuple(self._drop_queue)
        for gen in generations:
            self._entries[gen].drop_sent = True
        self._drop_queue.clear()
        return generations

    def dropped(self, generation: int, rank: int) -> bool:
        """True once at final deletion; scheduler can now release native page pins."""
        self._check_rank(rank)
        entry = self._entries.get(generation)
        if entry is None or not entry.drop_sent or rank in entry.deleted_ranks:
            return False
        entry.deleted_ranks.add(rank)
        self._bytes[rank] -= entry.charged[rank] - entry.deferred[rank]
        entry.charged[rank] = 0
        entry.deferred[rank] = 0
        self._waiting[rank].pop(generation, None)
        self._fund_waiting(rank)
        if len(entry.deleted_ranks) != self.tp_size:
            return False
        del self._entries[generation]
        return True

    def _check_rank(self, rank: int) -> None:
        if not 0 <= rank < self.tp_size:
            raise ValueError(f"SparsePC rank {rank} outside TP group of size {self.tp_size}")
