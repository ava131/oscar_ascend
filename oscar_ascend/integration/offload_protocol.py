"""OSCAR checkpoint transfer records; no device or engine imports.

Archive #37-49/#127/#128/#171: a hit is a joint FULL/window/GDN checkpoint,
never a count inferred from a packed tensor or a physical source address.
Archive #157/#163/#174: preserve committed MTP state and numerical identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cache_identity(config: dict) -> str:
    """Bind the already prepared model/PT and all mathematical feature flags."""
    from ..rotations import checkpoint_identity, rotation_artifact_path
    _, _, model = checkpoint_identity(config["model"])
    artifact = rotation_artifact_path(config, model)
    h = hashlib.sha256()
    with Path(artifact).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    fields = {k: v for k, v in config.items() if k.startswith(("experimental_", "rotation_", "oscar_dequant"))}
    fields.update({k: config.get(k) for k in (
        "dtype", "quantization", "hf_overrides", "sink_tokens", "recent_tokens",
        "k_clip_ratio", "v_clip_ratio", "tensor_parallel_size", "speculative_config")})
    return digest({"format": "oscar-joint-checkpoint-v1", "model": model,
                   "rotation_sha256": h.hexdigest(), "policy": fields})


@dataclass(frozen=True)
class Page:
    group: int
    logical_index: int
    block_id: int
    key: str

    def rank_key(self, rank: int) -> str:
        return f"{self.key}/r{rank}"


@dataclass(frozen=True)
class Transfer:
    event_id: str
    request_id: str
    operation: str
    endpoint: int
    local_tokens: int
    pages: tuple[Page, ...]
    identity: str
    preemptions: int = 0


@dataclass(frozen=True)
class Receipt:
    event_id: str
    rank: int
    success: bool
    byte_count: int
    error: str = ""
    file_bytes: int = 0


@dataclass(frozen=True)
class Checkpoint:
    endpoint: int
    prefix_hash: str
    pages: tuple[Page, ...]


class ReceiptBarrier:
    """Accept distinct TP receipts exactly once, including across engine steps."""
    def __init__(self, world_size: int):
        if type(world_size) is not int or world_size <= 0:
            raise ValueError("offload world size must be a positive integer")
        self.world_size = world_size
        self.receipts: dict[str, dict[int, Receipt]] = {}

    def add(self, receipt: Receipt) -> tuple[Receipt, ...] | None:
        if not 0 <= receipt.rank < self.world_size:
            raise ValueError("offload receipt has invalid TP rank")
        ranks = self.receipts.setdefault(receipt.event_id, {})
        if receipt.rank in ranks and ranks[receipt.rank] != receipt:
            raise ValueError("offload receipt changed after publication")
        ranks[receipt.rank] = receipt
        if len(ranks) == self.world_size:
            del self.receipts[receipt.event_id]
            return tuple(ranks[r] for r in range(self.world_size))
        return None


def prefix_hash(request, endpoint: int, hash_block_size: int) -> str:
    if (type(endpoint) is not int or type(hash_block_size) is not int
            or endpoint <= 0 or hash_block_size <= 0 or endpoint % hash_block_size):
        raise ValueError("offload endpoint must align to native hash blocks")
    if endpoint // hash_block_size > len(request.block_hashes):
        raise ValueError("offload endpoint exceeds published native hashes")
    value = request.block_hashes[endpoint // hash_block_size - 1]
    if not isinstance(value, bytes):
        raise TypeError("offload requires native byte block hashes")
    return value.hex()
