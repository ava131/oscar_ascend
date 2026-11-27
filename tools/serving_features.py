"""Requested serving switches and effective policy, resolved before imports.

Legacy configs retain OSCAR-only behavior. Explicit native diagnostics disable
both plugins. OSCAR's accuracy protection suppresses additional sparsePC
retention while preserving the requested configuration for reporting.
"""
from __future__ import annotations


def requested_features(config: dict, *, native: bool = False) -> dict[str, bool]:
    if type(config.get("enable_prefix_caching", False)) is not bool:
        raise ValueError("enable_prefix_caching must be an explicit boolean")
    values = {}
    for name, default in (("enable_oscar", True), ("enable_sparsepc", False)):
        value = config.get(name, default)
        if type(value) is not bool:
            raise ValueError(f"{name} must be an explicit boolean")
        values[name] = False if native else value
    return values


def resolve_features(config: dict, *, native: bool = False) -> dict[str, bool]:
    values = requested_features(config, native=native)
    # Additional retained checkpoints change the warm-prefix numerical path.
    # Preserve the qualified OSCAR path until combined-mode accuracy is proven.
    values["enable_sparsepc"] = values["enable_sparsepc"] and not values["enable_oscar"]
    if values["enable_sparsepc"] and config.get("enable_prefix_caching", False) is not True:
        raise ValueError("enable_sparsepc requires enable_prefix_caching=true")
    return values


def feature_mode(config: dict, *, native: bool = False) -> str:
    values = resolve_features(config, native=native)
    if values["enable_oscar"]:
        return "oscar"
    return "sparsepc" if values["enable_sparsepc"] else "native"


def feature_report(config: dict, *, native: bool = False) -> dict:
    requested = requested_features(config)
    effective = resolve_features(config, native=native)
    protected = not native and requested["enable_oscar"] and requested["enable_sparsepc"]
    reason = ("native_override" if native else "accuracy_baseline_protection" if protected else
              "sparse_only" if effective["enable_sparsepc"] else "disabled")
    return {**{f"requested_{key}": value for key, value in requested.items()},
            **effective, "mode": feature_mode(config, native=native),
            "sparsepc_policy": {"additional_retention": int(effective["enable_sparsepc"]), "reason": reason}}
