"""Archive #94/#125/#148/#150: explicit offload selection reaches the service.

Host memory is an explicit TP-wide budget. This module imports neither torch
nor vLLM and does not allocate memory or contact the storage service.
"""
from __future__ import annotations

import os
from pathlib import Path
import re


CONNECTOR_NAME = "OscarAscendStoreConnector"
CONNECTOR_MODULE = "oscar_ascend.integration.store_connector"
GIB = 1 << 30


def offload_enabled(config: dict) -> bool:
    options = config.get("oscar_kv_offload")
    if options is None:
        return False
    if not isinstance(options, dict):
        raise ValueError("oscar_kv_offload must be an object")
    enabled = options.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("oscar_kv_offload.enabled must be an explicit boolean")
    return enabled


def _path(options: dict, name: str, variable: str, *, required: bool) -> str | None:
    value = options.get(name) or os.environ.get(variable)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"enabled KV offload requires {name} or {variable}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return str(path.resolve())


def normalize_offload_config(config: dict, *, cli_host_pool_gib: int | None = None,
                             prefix_override: bool | None = None) -> dict:
    """Return an independent effective config; disabled launches stay unchanged.

    APC=false in the historical target is superseded by explicit offload enable.
    An explicit --no-enable-prefix-caching launch choice is a conflicting request.
    Re-normalizing a generated effective config is idempotent.
    """
    selected = dict(config)
    if cli_host_pool_gib is not None:
        options = selected.get("oscar_kv_offload", {})
        if not isinstance(options, dict):
            raise ValueError("oscar_kv_offload must be an object")
        selected["oscar_kv_offload"] = {**options, "enabled": True,
                                       "host_pool_gib": cli_host_pool_gib}
    options = selected.get("oscar_kv_offload") or {}
    if not isinstance(options, dict):
        raise ValueError("oscar_kv_offload must be an object")
    if type(options.get("load_async", False)) is not bool:
        raise ValueError("oscar_kv_offload.load_async must be a boolean")
    enabled = offload_enabled(selected)
    current = selected.get("kv_transfer_config")
    own_connector = isinstance(current, dict) and current.get("kv_connector") == CONNECTOR_NAME
    if not enabled:
        if own_connector:
            raise ValueError("OscarAscendStoreConnector requires oscar_kv_offload.enabled=true")
        return selected
    if prefix_override is False:
        raise ValueError("KV offload requires prefix caching; --no-enable-prefix-caching conflicts")
    options = dict(selected["oscar_kv_offload"])
    budget = options.get("host_pool_gib")
    if type(budget) is not int or budget <= 0:
        raise ValueError("oscar_kv_offload.host_pool_gib must be an explicit positive integer TOTAL TP4 RAM budget")
    if budget % 4:
        raise ValueError("TOTAL TP4 host_pool_gib must be a multiple of 4 for 1-GiB-aligned per-rank Memcache pools")
    tp = selected.get("tensor_parallel_size")
    if type(tp) is not int or tp != 4 or selected.get("data_parallel_size", 1) != 1:
        raise ValueError("OSCAR KV offload currently requires tensor_parallel_size=4 and data_parallel_size=1")
    if current is not None and not own_connector:
        raise ValueError("OSCAR KV offload conflicts with another kv_transfer_config")
    namespace = options.get("namespace")
    if namespace is not None and (not isinstance(namespace, str) or not namespace.strip()):
        raise ValueError("oscar_kv_offload.namespace must be a nonempty string")
    if not options.get("memcache_config_path") and not os.environ.get("MMC_LOCAL_CONFIG_PATH"):
        options["memcache_config_path"] = str(Path(__file__).resolve().parents[1] / "configs/mmc-local.tp4-host-shm.conf")
    local_path = _path(options, "memcache_config_path", "MMC_LOCAL_CONFIG_PATH", required=True)
    meta_path = _path(options, "memcache_meta_config_path", "MMC_META_CONFIG_PATH", required=False)
    options["memcache_config_path"] = local_path
    if meta_path is not None:
        options["memcache_meta_config_path"] = meta_path
    extra = {"backend": "memcache", "use_layerwise": False, "load_async": options.get("load_async", False),
             "save_decode_cache": False, "host_pool_gib_total": budget,
             "host_pool_bytes_per_rank": budget * GIB // tp,
             "memcache_config_path": local_path}
    for key in ("memcache_properties", "file_cache"):
        if key in options:
            extra[key] = options[key]
    files = extra.get("file_cache")
    if files is not None:
        if not isinstance(files, dict) or not isinstance(files.get("directory"), str) or not Path(files["directory"]).is_absolute():
            raise ValueError("file_cache requires an absolute directory")
        for key in ("capacity_bytes", "headroom_bytes"):
            if type(files.get(key)) is not int or files[key] < (1 if key == "capacity_bytes" else 0):
                raise ValueError(f"file_cache.{key} must be a valid byte budget")
    if meta_path is not None:
        extra["memcache_meta_config_path"] = meta_path
    if namespace is not None:
        extra["namespace"] = namespace
    properties = dict(options.get("memcache_properties") or _read_properties(local_path))
    properties.pop("ock.mmc.ubs_io.enable", None)
    for key in ("ock.mmc.local_service.dram.size", "ock.mmc.local_service.max.dram.size"):
        properties[key] = str(budget * GIB // tp)
    options["memcache_properties"] = properties
    extra["memcache_properties"] = properties
    validate_memcache_config(extra)
    selected["oscar_kv_offload"] = options
    selected["enable_prefix_caching"] = True
    selected["kv_transfer_config"] = {"kv_connector": CONNECTOR_NAME,
                                      "kv_connector_module_path": CONNECTOR_MODULE,
                                      "kv_role": "kv_both",
                                      "kv_load_failure_policy": "fail",
                                      "kv_connector_extra_config": extra}
    return selected


def _read_properties(path: str) -> dict[str, str]:
    values = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.strip() or key.strip() in values:
            raise ValueError(f"invalid or duplicate Memcache setting at {path}:{number}")
        values[key.strip()] = value.strip()
    return values


def _memory_bytes(value: str, key: str) -> int:
    match = re.fullmatch(r"([0-9]+)\s*(GiB|GB|G|MiB|MB|M|KiB|KB|K|B)?", value, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Memcache {key} must be a byte count or binary size")
    unit = (match.group(2) or "B").upper()
    powers = {"B": 0, "K": 1, "KB": 1, "KIB": 1, "M": 2, "MB": 2, "MIB": 2,
              "G": 3, "GB": 3, "GIB": 3}
    return int(match.group(1)) * 1024 ** powers[unit]


def validate_memcache_config(extra: dict) -> dict:
    """Check the stock per-DIE allocation cannot silently exceed the TP budget.

    MetaService is still required even for local DRAM. This validates supplied
    configuration only; connecting to it belongs to the normal backend startup.
    """
    local = dict(extra.get("memcache_properties") or _read_properties(extra["memcache_config_path"]))
    # Archive #176: fail before model loading for direct, unmigrated profiles.
    if "ock.mmc.ubs_io.enable" in local:
        raise ValueError("Remove unsupported Memcache key ock.mmc.ubs_io.enable; "
                         "use ock.mmc.local_service.storage.enabled=false for the OSCAR file tier")
    expected = extra["host_pool_bytes_per_rank"]
    for key in ("ock.mmc.local_service.dram.size", "ock.mmc.local_service.max.dram.size"):
        if key not in local or _memory_bytes(local[key], key) != expected:
            raise ValueError(f"Memcache {key} must equal the explicit per-rank budget {expected} bytes")
    for key in ("ock.mmc.local_service.hbm.size", "ock.mmc.local_service.max.hbm.size"):
        if _memory_bytes(local.get(key, "0"), key) != 0:
            raise ValueError(f"DRAM-only KV offload requires {key}=0; do not reserve an additional HBM pool")
    if local.get("ock.mmc.local_service.protocol") not in {"device_rdma", "host_shm"}:
        raise ValueError("Ascend910B4 Memcache protocol must be host_shm (single node) or device_rdma")
    if local.get("ock.mmc.local_service.storage.enabled", "").lower() != "false":
        raise ValueError("DRAM-only KV offload requires ock.mmc.local_service.storage.enabled=false")
    for key in ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url"):
        if not local.get(key, "").startswith("tcp://"):
            raise ValueError(f"Memcache {key} must specify the existing MetaService TCP endpoint")
    meta = None
    if extra.get("memcache_meta_config_path"):
        meta = _read_properties(extra["memcache_meta_config_path"])
        for local_key, meta_key in (("ock.mmc.meta_service_url", "ock.mmc.meta_service_url"),
                                   ("ock.mmc.local_service.config_store_url", "ock.mmc.meta_service.config_store_url")):
            if local[local_key] != meta.get(meta_key):
                raise ValueError(f"Memcache local/meta endpoint mismatch: {local_key} versus {meta_key}")
    return {"local": local, "meta": meta}


def offload_summary(config: dict) -> dict:
    """Configuration facts only: never claim a completed external cache hit."""
    if not offload_enabled(config):
        return {"enabled": False, "state": "DISABLED"}
    extra = config["kv_transfer_config"]["kv_connector_extra_config"]
    return {"enabled": True, "state": "CONFIGURED", "backend": "memcache",
            "protocol": validate_memcache_config(extra)["local"]["ock.mmc.local_service.protocol"],
            "load_async": extra["load_async"],
            "file_cache": extra.get("file_cache"),
            "connector": CONNECTOR_NAME, "host_pool_gib_total": extra["host_pool_gib_total"],
            "host_pool_bytes_per_rank": extra["host_pool_bytes_per_rank"],
            "reuse_verified": False}


def materialize_offload_config(config, directory):
    """Write only launch-owned properties; source profiles remain read-only."""
    selected = normalize_offload_config(config)
    if not offload_enabled(selected):
        return selected
    options = dict(selected["oscar_kv_offload"])
    path = Path(directory) / "mmc-local.conf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{key} = {value}\n" for key, value in options["memcache_properties"].items()))
    options["memcache_config_path"] = str(path.resolve())
    selected["oscar_kv_offload"] = options
    return normalize_offload_config(selected)
