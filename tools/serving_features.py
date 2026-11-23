"""Independent serving switches, resolved before plugin or device imports.

Legacy configs retain OSCAR-only behavior. Explicit native diagnostics disable
both plugins; a candidate preset never overrides an explicit feature choice.
"""
from __future__ import annotations


def resolve_features(config: dict, *, native: bool = False) -> dict[str, bool]:
    if type(config.get("enable_prefix_caching", False)) is not bool:
        raise ValueError("enable_prefix_caching must be an explicit boolean")
    values = {}
    for name, default in (("enable_oscar", True), ("enable_sparsepc", False)):
        value = config.get(name, default)
        if type(value) is not bool:
            raise ValueError(f"{name} must be an explicit boolean")
        values[name] = False if native else value
    if values["enable_sparsepc"] and config.get("enable_prefix_caching", False) is not True:
        raise ValueError("enable_sparsepc requires enable_prefix_caching=true")
    return values


def feature_mode(config: dict, *, native: bool = False) -> str:
    values = resolve_features(config, native=native)
    if values["enable_oscar"]:
        return "oscar_sparsepc" if values["enable_sparsepc"] else "oscar"
    return "sparsepc" if values["enable_sparsepc"] else "native"
