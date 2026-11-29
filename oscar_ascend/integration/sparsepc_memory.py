"""Leave room for rank-local checkpoint tensors when vLLM sizes the KV pool."""

from functools import wraps
import logging

from oscar_ascend.sparsepc_config import feature_config


def install_memory_reservation(worker_cls, patch=None) -> None:
    features = feature_config({})
    budget = int(features["sparsepc"]["budget_gb"] * (1 << 30))
    if not features["enable_sparsepc"] or not budget:
        return
    original = worker_cls.determine_available_memory
    if getattr(original, "_sparsepc_reservation", False):
        return

    def reserve(native):
        @wraps(native)
        def determine_available_memory(self):
            # Ascend's profiled and explicit --kv-cache-memory paths both
            # return the per-device allowance for EngineCore's pool sizer.
            available = native(self)
            if not getattr(getattr(self, "cache_config", None), "enable_prefix_caching", True):
                return available
            remaining = available - budget
            if remaining <= 0:
                raise ValueError(
                    f"SparsePC budget {budget} bytes per rank exhausts the native KV "
                    f"allowance of {available} bytes; lower sparsepc.budget_gb"
                )
            self.available_kv_cache_memory_bytes = remaining
            if self.rank == 0:
                logging.getLogger(__name__).info(
                    "SparsePC reserved %d checkpoint bytes per rank; native KV pool allowance %d bytes",
                    budget, remaining,
                )
            return remaining
        determine_available_memory._sparsepc_reservation = True
        return determine_available_memory

    if patch is None:
        worker_cls.determine_available_memory = reserve(original)
    else:
        patch(worker_cls, "determine_available_memory", reserve)
