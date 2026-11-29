"""Apply independent service switches around the qualified perf variant presets."""
from oscar_ascend.sparsepc_config import feature_config

from . import serving_variants


def variant_config(config: dict, variant: str | None) -> dict:
    if variant not in (None, "baseline", "candidate", "native"):
        raise ValueError(f"unknown serving variant: {variant}")
    if not isinstance(config, dict):
        raise ValueError("target config must be an object")
    features = feature_config(config, native=variant == "native")
    return serving_variants.variant_config({**config, **features},
                                          variant if features["enable_oscar"] else "native")


def runtime_feature_summary(config: dict, variant: str | None) -> dict:
    features = feature_config(config)
    if features["enable_oscar"]:
        return {**serving_variants.runtime_feature_summary(config, variant), **features}
    return {
        "variant": variant,
        "attention_backend": "native",
        "optimizations": serving_variants.variant_features(config),
        **features,
    }
