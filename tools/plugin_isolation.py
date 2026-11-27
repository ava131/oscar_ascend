"""Exclude the independent auto-patching sparsePC plugin before vLLM imports.

Entry-point metadata is read without importing its targets. No native source
scan or device import is needed; unrelated installed vLLM plugins are retained.
"""
from __future__ import annotations

import importlib.metadata
import re
import sys

REFERENCE_MODULE = "vllm_ascend_sparse_pc"
REFERENCE_NAMES = frozenset({"ascend_sparse_pc"})
REFERENCE_DISTRIBUTIONS = frozenset({"vllm-ascend-sparse-pc", "vllm-ascend-sparsepc",
                                     "vllm-ascend-sparsepc-plugin"})
REQUIRED_PLUGINS = ("ascend", "oscar_ascend")


def _entrypoints():
    entries = importlib.metadata.entry_points()
    if isinstance(entries, dict):  # Python 3.10 compatibility.
        return [entry for group, items in entries.items() if group.startswith("vllm.") for entry in items]
    return [entry for entry in entries if entry.group.startswith("vllm.")]


def _module(entry):
    return entry.value.split(":", 1)[0].strip()


def _reference(entry):
    distribution = getattr(entry, "dist", None)
    name = getattr(distribution, "name", "") if distribution is not None else ""
    if not name and distribution is not None:
        name = distribution.metadata.get("Name", "")
    name = re.sub(r"[-_.]+", "-", name).lower()
    module = _module(entry)
    return (entry.name in REFERENCE_NAMES or name in REFERENCE_DISTRIBUTIONS
            or module == REFERENCE_MODULE or module.startswith(REFERENCE_MODULE + "."))


def assert_no_external_sparsepc(entries=None):
    """An imported reference package may already have patched native classes."""
    entries = _entrypoints() if entries is None else entries
    modules = {REFERENCE_MODULE, *(_module(entry) for entry in entries if _reference(entry))}
    loaded = sorted(name for name, module in sys.modules.copy().items() if module is not None
                    and any(name == prefix or name.startswith(prefix + ".") for prefix in modules if prefix))
    if loaded:
        raise RuntimeError("independent sparsePC plugin already imported; its automatic native patches "
                           "cannot be safely removed in this process; start a fresh process: " + ", ".join(loaded))


def isolate_plugin_environment(environment: dict[str, str]) -> dict[str, str]:
    entries = _entrypoints()
    assert_no_external_sparsepc(entries)
    blocked = REFERENCE_NAMES | {entry.name for entry in entries if _reference(entry)}
    if blocked.intersection(REQUIRED_PLUGINS):
        raise RuntimeError("independent sparsePC plugin occupies a required vLLM plugin name")
    env = dict(environment)
    selected = [name.strip() for name in env.get("VLLM_PLUGINS", "").split(",") if name.strip()]
    if not selected:
        selected = sorted({entry.name for entry in entries})
    selected = [name for name in selected if name not in blocked]
    env["VLLM_PLUGINS"] = ",".join(dict.fromkeys([*selected, *REQUIRED_PLUGINS]))
    env["VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED"] = "0"
    return env
