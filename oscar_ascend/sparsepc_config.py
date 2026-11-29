"""Resolve the two independent feature switches before importing vLLM."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping

PREFIX = "VLLM_ASCEND_SPARSE_PREFIX_CACHE_"
SPARSEPC_DEFAULTS = {
    "strategy": "fixed_interval",
    "checkpoint_interval": 256,
    "kernel_block_size": 16,
    "bin_size": 16,
    "num_checkpoints": 16,
    "warmup_requests": 100,
    "gamma": 0.99,
    "replan_interval": 100,
    "laplace_alpha": 1.0,
    "budget_gb": 1.0,
    "recompute_attn_weight": 0.0,
}


def _switch(config, key, env, env_key, default):
    if key in config:
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a JSON boolean")
        return config[key]
    value = env.get(env_key, str(int(default)))
    if value not in ("0", "1"):
        raise ValueError(f"{env_key} must be 0 or 1")
    return value == "1"


def feature_config(config: Mapping, env: Mapping | None = None, *, native=False) -> dict:
    """Return JSON-serializable effective settings (target > environment > defaults)."""
    env = os.environ if env is None else env
    supplied = config.get("sparsepc", {})
    if not isinstance(supplied, dict):
        raise ValueError("sparsepc must be a JSON object")
    unknown = supplied.keys() - SPARSEPC_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"unknown sparsepc settings: {sorted(unknown)}")
    values = {}
    for key, default in SPARSEPC_DEFAULTS.items():
        env_key = PREFIX + key.upper()
        if key in supplied:
            value = supplied[key]
            allowed_types = (float, int) if type(default) is float else (type(default),)
            if type(value) not in allowed_types:
                raise ValueError(f"sparsepc.{key} must be a {type(default).__name__}")
        else:
            try:
                value = type(default)(env.get(env_key, default))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid {env_key}") from error
        if key == "strategy":
            valid = value in ("fixed_interval", "hist_exp_decay")
        elif key == "gamma":
            valid = 0 <= value <= 1
        elif key in ("laplace_alpha", "budget_gb", "recompute_attn_weight", "warmup_requests", "num_checkpoints"):
            valid = math.isfinite(value) and value >= 0
        else:
            valid = value > 0
        if not valid:
            raise ValueError(f"invalid sparsepc.{key}: {value!r}")
        values[key] = type(default)(value)
    return {
        "enable_oscar": False if native else _switch(config, "enable_oscar", env, "OSCAR_ENABLED", True),
        "enable_sparsepc": False if native else _switch(config, "enable_sparsepc", env, PREFIX + "ENABLED", False),
        "sparsepc": values,
    }


def feature_env(features: dict) -> dict[str, str]:
    return {
        "OSCAR_ENABLED": str(int(features["enable_oscar"])),
        PREFIX + "ENABLED": str(int(features["enable_sparsepc"])),
        **{PREFIX + key.upper(): str(value) for key, value in features["sparsepc"].items()},
    }
