# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend-sparsepc-plugin a3df501, patch.py and coordinator.py.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""EngineCore owns the reference placement policy and sends absolute cuts to TP."""

from bisect import bisect_right
from collections.abc import Mapping

from .strategies import HistogramTracker


class Placement:
    """SparsePC fixed placement or its one warmup/solve/freeze histogram."""

    def __init__(self, settings: Mapping, max_model_len: int):
        self.interval = settings["checkpoint_interval"]
        self.block = settings["kernel_block_size"]
        self.warmup = settings["warmup_requests"]
        self.tracker: HistogramTracker | None = None
        self.frozen: tuple[int, ...] | None = None
        self.solved = False
        if settings["strategy"] == "hist_exp_decay":
            self.tracker = HistogramTracker(
                max_len=max_model_len,
                budget=settings["num_checkpoints"],
                mode="frozen",
                gamma=settings["gamma"],
                replan_interval=settings["replan_interval"],
                alpha=settings["laplace_alpha"],
                bin_size=settings["bin_size"],
                adaptive_backtrack=False,
                attn_weight=settings["recompute_attn_weight"],
            )
        elif settings["strategy"] != "fixed_interval":
            raise ValueError(f"unknown SparsePC placement strategy {settings['strategy']!r}")

    def observe(self, overlap: int) -> None:
        tracker = self.tracker
        if overlap <= 0 or tracker is None or self.solved:
            return
        tracker.observe(overlap)
        if tracker.n_obs < self.warmup:
            return
        tracker.solve()
        self.solved = True
        cuts = {(p // self.block) * self.block for p in tracker._fixed_positions or ()}
        self.frozen = tuple(sorted(cuts - {0})) or None

    def between(self, start: int, end: int) -> list[int]:
        """Exactly the reference positions(end) intersected with (start, end]."""
        if self.frozen is not None:
            lo = bisect_right(self.frozen, start)
            hi = bisect_right(self.frozen, end)
            return list(self.frozen[lo:hi])
        # Each raw multiple of interval is floored to a kernel block. Skip the
        # multiples that can only round back into an already processed range.
        block, interval = self.block, self.interval
        lower = max(1, start // block + 1) * block
        first = (lower + interval - 1) // interval * interval
        cuts = []
        for multiple in range(first, end + 1, interval):
            pos = multiple // block * block
            if not cuts or cuts[-1] != pos:
                cuts.append(pos)
        return cuts

    def positions(self, limit: int) -> list[int]:
        return self.between(0, limit)
