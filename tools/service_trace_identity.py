"""Archive #85/#175/#180: saved service provenance for numerical tracing.

CPU-only, stdlib-only discovery. A saved launch configuration is not proof of
the current listener's identity. Never substitute today's target defaults or
pick the newest incompatible launch. This module neither imports a backend
nor starts a service, creates a checkout, or changes a saved artifact.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tarfile


OBSERVATION_FIELDS = frozenset({
    "phase_timeout_seconds", "shutdown_timeout_seconds",
    "service_startup_timeout_seconds", "resource_release_tolerance_bytes",
})
PLACEMENT_FIELDS = frozenset({"devices", "port", "host", "device_policy"})
HISTORICAL_REVISIONS = (
    "c87127409da59b0d0b6e70ed3609095353905600",
    "9f29433f46aed58db2089127dcae50fa72f2402e",
    "HEAD",
)
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_MAX_JSON = 4 * 1024 * 1024
_MAX_CANDIDATES = 10000
_MODEL_SCHEMA = "oscar-portable-model-v1"
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _model_stat(path):
    """Local mutation guard; deliberately excluded from portable identity."""
    resolved = path.resolve(strict=True)
    info, link = path.stat(), path.lstat()
    if not resolved.is_file():
        raise ValueError(f"checkpoint input is not a regular file: {path}")
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    return dict(resolved_path=str(resolved), file={k: getattr(info, k) for k in fields},
                directory_entry={k: getattr(link, k) for k in fields})


def _stream_model_file(path):
    before = _model_stat(path)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if any(getattr(opened, key) != value for key, value in before["file"].items()):
            raise ValueError(f"checkpoint input changed while opening: {path}")
        for block in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
            hasher.update(block)
    if _model_stat(path) != before:
        raise ValueError(f"checkpoint input changed while hashing: {path}")
    return hasher.hexdigest(), before


def _model_selection(root):
    """Read filenames only, never import checkpoint code or deserialize weights.

    Include both standard formats when present instead of guessing which one
    the native loader selects. Index entries may name nested shards and file
    symlinks (as in a Hugging Face cache), but not path traversal.
    """
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError(f"checkpoint directory needs config.json: {root}")
    indices = sorted({p for pattern in ("*.safetensors.index.json", "pytorch_model*.bin.index.json")
                      for p in root.glob(pattern) if p.is_file()})
    weights = {p for pattern in ("*.safetensors", "pytorch_model*.bin")
               for p in root.glob(pattern) if p.is_file()}
    index_hashes = {}
    for path in indices:
        before = _model_stat(path)
        _, value, sha = _read(path)
        if _model_stat(path) != before:
            raise ValueError(f"checkpoint index changed while selecting shards: {path}")
        mapping = value.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"checkpoint index needs a nonempty weight_map: {path}")
        for tensor, name in mapping.items():
            if not isinstance(tensor, str) or not tensor or not isinstance(name, str) or not name:
                raise ValueError(f"invalid checkpoint index entry: {path}")
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
                raise ValueError(f"unsafe checkpoint shard name: {name!r}")
            if relative.suffix not in {".bin", ".safetensors"}:
                raise ValueError(f"unsupported checkpoint shard format: {name!r}")
            shard = root / relative
            if not shard.is_file():
                raise ValueError(f"checkpoint shard is missing: {shard}")
            weights.add(shard)
        index_hashes[path.relative_to(root).as_posix()] = sha
    if not weights:
        raise ValueError(f"no safetensors or PyTorch checkpoint weights found: {root}")
    descriptors = {p for pattern in ("*.json", "*.jinja", "*.model", "*.tiktoken", "*.py")
                   for p in root.glob(pattern) if p.is_file()}
    descriptors.update(p for p in (root / "vocab.txt", root / "merges.txt") if p.is_file())
    descriptors.update(p for p in (root / "chat_templates").glob("*.jinja") if p.is_file())
    files = sorted(weights | descriptors | set(indices), key=lambda p: p.relative_to(root).as_posix())
    selected = {p.relative_to(root).as_posix() for p in files}
    excluded = sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir()
                      if p.name not in selected and not any(name.startswith(p.name + "/") for name in selected))
    return dict(files=files, weights=sorted(p.relative_to(root).as_posix() for p in weights),
                descriptors=sorted(p.relative_to(root).as_posix() for p in descriptors - set(indices)),
                indices=index_hashes, excluded_top_level_entries=excluded)


def portable_model_identity(model_dir):
    """Hash complete selected checkpoint bytes once with at most eight readers.

    The portable digest binds relative names and bytes, not mount path, inode,
    timestamps, or physical placement. Keep protected_sha256 separate from a
    per-arm source guard to avoid re-reading all weights for every service.
    """
    from tools.cpu_parallelism import available_cpus
    root = Path(model_dir).expanduser().resolve(strict=True)
    selection = _model_selection(root)
    files = selection["files"]
    workers = min(8, available_cpus(), len(files))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(_stream_model_file, files))
    portable = {p.relative_to(root).as_posix(): value[0] for p, value in zip(files, values)}
    if any(portable[name] != sha for name, sha in selection["indices"].items()):
        raise ValueError("checkpoint index changed between selection and hashing")
    fresh = _model_selection(root)
    if any(fresh[key] != selection[key] for key in ("files", "weights", "descriptors", "indices")):
        raise ValueError("checkpoint input selection changed while hashing")
    stats = {str(p): value[1] for p, value in zip(files, values)}
    if any(_model_stat(Path(path)) != state for path, state in stats.items()):
        raise ValueError("checkpoint input changed during identity collection")
    return dict(schema=_MODEL_SCHEMA, identity_sha256=digest(dict(schema=_MODEL_SCHEMA, files=portable)),
                model_dir=str(root), portable_files=portable,
                protected_sha256={str(p): value[0] for p, value in zip(files, values)}, file_stats=stats,
                weight_files=selection["weights"], descriptor_files=selection["descriptors"],
                index_files=sorted(selection["indices"]), excluded_top_level_entries=selection["excluded_top_level_entries"],
                bytes_hashed=sum(s["file"]["st_size"] for s in stats.values()),
                parallelism=dict(workers=workers, maximum_workers=8, chunk_bytes=_HASH_CHUNK_BYTES),
                scope="Full bytes of discovered safetensors/PyTorch shards and selected config/tokenizer/template/code descriptors; "
                      "unselected files and external runtime packages excluded; file metadata is only a local mutation guard")


def verify_model_identity(receipt, *, full=True):
    """Verify bytes at end of round, or cheap local metadata before each arm.

    full=False is explicitly a mutation guard, not renewed content proof.
    Always check the file inventory, including newly introduced descriptors.
    """
    if not isinstance(receipt, dict) or receipt.get("schema") != _MODEL_SCHEMA:
        raise ValueError("invalid portable checkpoint receipt schema")
    portable = _hash_map(receipt.get("portable_files"), "checkpoint")
    if receipt.get("identity_sha256") != digest(dict(schema=_MODEL_SCHEMA, files=portable)):
        raise ValueError("portable checkpoint receipt identity mismatch")
    root = Path(receipt["model_dir"]).resolve(strict=True)
    selection = _model_selection(root)
    paths = {p.relative_to(root).as_posix(): str(p) for p in selection["files"]}
    if set(paths) != set(portable):
        raise ValueError("checkpoint input selection changed")
    protected = {paths[name]: sha for name, sha in portable.items()}
    if protected != receipt.get("protected_sha256") or set(protected) != set(receipt.get("file_stats", {})):
        raise ValueError("portable checkpoint receipt paths mismatch")
    for path, state in receipt["file_stats"].items():
        if _model_stat(Path(path)) != state:
            raise ValueError(f"checkpoint input changed: {path}")
    if any(portable[name] != sha for name, sha in selection["indices"].items()):
        raise ValueError("checkpoint index content changed")
    if full:
        fresh = portable_model_identity(root)
        if (fresh["identity_sha256"] != receipt["identity_sha256"] or
                fresh["file_stats"] != receipt["file_stats"]):
            raise ValueError("checkpoint content changed")


def _read(path):
    path = Path(path).expanduser().resolve()
    if path.stat().st_size > _MAX_JSON:
        raise ValueError(f"service evidence exceeds 4 MiB: {path}")
    raw = path.read_bytes()
    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant {value}: {path}")
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key}: {path}")
            result[key] = value
        return result
    value = json.loads(raw, parse_constant=invalid_constant, object_pairs_hook=object_pairs)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"service evidence must be a nonempty JSON object: {path}")
    return path, value, hashlib.sha256(raw).hexdigest()


def execution_config(config, *, comparison=False):
    """Remove only observation fields; comparisons additionally omit placement.

    Model and PT paths remain: callers must authenticate their content before
    normalizing those identities. Local selection keeps device IDs and port,
    even though these do not assign a historical old/new environment label.
    """
    omitted = OBSERVATION_FIELDS | (PLACEMENT_FIELDS if comparison else frozenset())
    result = {key: value for key, value in config.items() if key not in omitted}
    # Match compile_cache's documented export-destination-only omission.
    if isinstance(result.get("profiler_config"), dict):
        result["profiler_config"] = {k: v for k, v in result["profiler_config"].items()
                                     if k != "torch_profiler_dir"}
    return result


def _hash_map(value, name):
    if not isinstance(value, dict) or not value or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not _HEX.fullmatch(v)
            for k, v in value.items()):
        raise ValueError(f"invalid {name} source hash map")
    return value


def read_compile_receipt(path, expected_key=None):
    """Verify a saved compile identity against a logged key or its cache dirname."""
    path, value, file_sha256 = _read(path)
    key = expected_key if expected_key is not None else path.parent.name
    if not isinstance(key, str) or not _HEX.fullmatch(key):
        raise ValueError(f"compile receipt needs an authenticated SHA256 key: {path}")
    if digest(value) != key:
        raise ValueError(f"compile receipt key mismatch: {path}")
    if value.get("schema") != "oscar-compile-v1" or value.get("mode") not in {"native", "oscar"}:
        raise ValueError(f"unsupported compile receipt schema/mode: {path}")
    if not isinstance(value.get("config"), dict) or not value["config"]:
        raise ValueError(f"compile receipt lacks configuration: {path}")
    source = value.get("source")
    if not isinstance(source, dict):
        raise ValueError(f"compile receipt lacks Python source identity: {path}")
    files = _hash_map(source.get("files"), "Python")
    if digest(files) != source.get("sha256"):
        raise ValueError(f"compile receipt Python source aggregate mismatch: {path}")
    return dict(status="verified", path=str(path), file_sha256=file_sha256,
                key=key, identity=value,
                scope="saved compiler identity; not live server or loaded PT confirmation")


def _receipt_paths():
    roots = set()
    for name in ("VLLM_CACHE_ROOT", "OSCAR_COMPILE_CACHE_BASE", "OSCAR_COMPILE_CACHE_ROOT"):
        if os.environ.get(name):
            roots.add(Path(os.environ[name]).expanduser().resolve())
    roots.add((Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "vllm")
              .expanduser().resolve())
    found = set()
    for root in roots:
        for path in (root / "identity.json",):
            if path.is_file():
                found.add(path.resolve())
        for pattern in ("oscar-compile-v1/*/identity.json", "*/identity.json"):
            for path in root.glob(pattern):
                if len(found) >= _MAX_CANDIDATES:
                    raise ValueError("compile receipt discovery exceeds 10000 files")
                if path.is_file() and _HEX.fullmatch(path.parent.name):
                    found.add(path.resolve())
    return sorted(found)


def _matching_receipts(config):
    verified, rejected = [], []
    wanted = execution_config(config)
    for path in _receipt_paths():
        try:
            # Read only candidate configs before full validation. A damaged
            # matching receipt remains rejected; it never supplies provenance.
            _, raw, _ = _read(path)
            if not isinstance(raw.get("config"), dict) or execution_config(raw["config"]) != wanted:
                continue
            verified.append(read_compile_receipt(path))
        except (OSError, ValueError) as error:
            rejected.append(dict(path=str(path), error=str(error)))
    return verified, rejected


def matching_compile_receipts(config):
    """Public saved-receipt lookup for an explicitly reconstructed config.

    Matching preserves all execution settings (including device/port for local
    selection). Returned receipts authenticate saved sources, not a live
    listener. A caller must still resolve any conflicting Python identities.
    """
    return _matching_receipts(config)


def _status_candidates(repo):
    candidates, rejected = [], []
    statuses = sorted((repo / "logs").glob("*/status.json"))
    if len(statuses) > _MAX_CANDIDATES:
        raise ValueError("saved service discovery exceeds 10000 launch status files")
    for status_path in statuses:
        try:
            status_path, status, status_sha = _read(status_path)
            # install_serve persists this state immediately before foreground
            # exec. Other deployment/probe/failed-build statuses are not it.
            if status.get("status") != "serving" or status.get("probes") != "none":
                continue
            source = status.get("effective_config")
            if not isinstance(source, str) or not source:
                raise ValueError(f"saved serving status lacks effective_config: {status_path}")
            config_path = Path(source).expanduser()
            if not config_path.is_absolute():
                config_path = repo / config_path
            config_path, config, config_sha = _read(config_path)
            for field, value in (("target_devices", config.get("devices")), ("port", config.get("port"))):
                if field in status and status[field] != value:
                    raise ValueError(f"saved status/config disagree on {field}: {status_path}")
            candidates.append(dict(path=config_path, config=config, config_sha256=config_sha,
                                   status_path=str(status_path), status_sha256=status_sha,
                                   startup_policy=status.get("cpu_parallelism")))
        except (OSError, ValueError) as error:
            rejected.append(dict(path=str(status_path), error=str(error)))
    return candidates, rejected


def discover_service_config(repo, explicit=None):
    """Return (Path, exact config dict, provenance), without importing torch.

    Automatic discovery requires a single execution-equivalent configuration
    among saved install_serve launches. Timeout differences do not choose an
    environment. Ambiguity is an error, never a newest-file heuristic. The
    caller still validates this config using target_env and serve_argv.
    """
    repo = Path(repo).expanduser().resolve()
    rejected = []
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = repo / path
        path, config, config_sha = _read(path)
        selected = dict(path=path, config=config, config_sha256=config_sha)
        candidates = [selected]
        selection = "explicit_config"
    else:
        candidates, rejected = _status_candidates(repo)
        # A broken saved record must not silently remove a possible competing
        # launch and turn an ambiguous discovery into an apparent unique one.
        if rejected:
            names = "; ".join(r["path"] + ": " + r["error"][:180] for r in rejected[:5])
            raise ValueError("invalid saved launch evidence; specify --service-config explicitly: " + names)
        if not candidates:
            raise ValueError("no saved install_serve serving configuration; pass --service-config with its effective-target.json")
        groups = {}
        for row in candidates:
            groups.setdefault(digest(execution_config(row["config"])), []).append(row)
        if len(groups) != 1:
            names = sorted({str(r["path"]) for r in candidates})
            raise ValueError(f"ambiguous saved service configurations ({len(groups)} identities); "
                             "pass --service-config explicitly: " + "; ".join(names[:8]))
        selected = sorted(candidates, key=lambda r: str(r["path"]))[0]
        path, config = selected["path"], selected["config"]
        selection = "unique_execution_configuration"
    receipts, rejected_receipts = _matching_receipts(config)
    protected = {str(r["path"]): r["config_sha256"] for r in candidates}
    for row in candidates:
        if "status_path" in row:
            protected[row["status_path"]] = row["status_sha256"]
    protected.update({r["path"]: r["file_sha256"] for r in receipts})
    provenance = dict(selection=selection, config_path=str(path), config_sha256=selected["config_sha256"],
                      execution_config_sha256=digest(execution_config(config)),
                      comparison_config_sha256=digest(execution_config(config, comparison=True)),
                      equivalent_launches=[{k: str(v) if isinstance(v, Path) else v
                                            for k, v in row.items() if k != "config"} for row in candidates],
                      protected_sha256=protected, compile_receipts=receipts,
                      compile_receipt_status="verified_saved_identity" if receipts else "unavailable",
                      rejected_compile_receipts=rejected_receipts,
                      live_service_identity="not_established",
                      scope="explicit or saved install_serve configuration; not authentication of the benchmark listener")
    return path, config, provenance


def source_revision_evidence(repo, manifest_path, receipt, revisions=HISTORICAL_REVISIONS):
    """Match complete CANN and Python source maps; create no checkout.

    Returns all matching commits. Equal source trees across several commits
    establish source equivalence, not which commit launched a past process.
    Runtime loader remains responsible for verifying the binary files.
    """
    if receipt is None:
        return dict(status="unavailable", reason="no authenticated compile receipt", matching_revisions=[])
    if not isinstance(receipt, dict) or receipt.get("status") != "verified":
        raise ValueError("source verification needs an authenticated compile receipt")
    # Reopen it so a stale in-memory verification cannot conceal later edits.
    fresh = read_compile_receipt(receipt["path"], receipt["key"])
    if fresh != receipt:
        raise ValueError("compile receipt changed after discovery")
    manifest_path, manifest, manifest_sha = _read(manifest_path)
    state_path, state, state_sha = _read(manifest_path.with_name("oscar_build_signature.json"))
    configuration = state.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("build signature lacks configuration")
    signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    if (state.get("build") != "passed" or manifest.get("build") != "passed" or
            state.get("signature") != signature or manifest.get("signature") != signature):
        raise ValueError("build signature mismatch or incomplete build")
    identity = receipt["identity"]
    saved_build = identity.get("build", {})
    if saved_build.get("status") != "passed" or saved_build.get("signature") != signature:
        raise ValueError("compile receipt and retained build differ")
    hashes = manifest.get("sha256", {})
    artifacts = saved_build.get("artifacts", {})
    for kind in ("extension", "kernel_library"):
        expected = hashes.get(manifest.get(kind)) if isinstance(hashes, dict) else None
        if (not isinstance(expected, str) or not _HEX.fullmatch(expected) or
                not isinstance(artifacts, dict) or artifacts.get(kind) != expected):
            raise ValueError(f"compile receipt and retained build differ for {kind}")
    wanted_cann = _hash_map(configuration.get("source"), "CANN")
    wanted_python = identity["source"]["files"]
    repo = Path(repo).resolve()
    matches, checked, unavailable = [], [], []
    seen = set()
    for revision in revisions:
        if not isinstance(revision, str) or not revision or revision.startswith("-"):
            raise ValueError("invalid source revision")
        resolved = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
                                  capture_output=True, text=True, timeout=30)
        if resolved.returncode:
            unavailable.append(revision)
            continue
        commit = resolved.stdout.strip()
        if commit in seen:
            continue
        seen.add(commit)
        archive = subprocess.run(["git", "-C", str(repo), "archive", commit, "csrc", "oscar_ascend"],
                                 capture_output=True, check=True, timeout=120).stdout
        cann, python = {}, {}
        with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
            for member in tree.getmembers():
                if not member.isfile():
                    continue
                raw = tree.extractfile(member).read()
                sha = hashlib.sha256(raw).hexdigest()
                if member.name.startswith("csrc/"):
                    cann[member.name.removeprefix("csrc/")] = sha
                elif member.name.startswith("oscar_ascend/") and member.name.endswith(".py"):
                    python[member.name.removeprefix("oscar_ascend/")] = sha
        row = dict(revision=commit, cann_match=cann == wanted_cann, python_match=python == wanted_python)
        checked.append(row)
        if row["cann_match"] and row["python_match"]:
            matches.append(commit)
    return dict(status="matched" if matches else "unavailable", matching_revisions=matches,
                revision=matches[0] if len(matches) == 1 else None,
                checked=checked, unavailable_revisions=unavailable,
                protected_sha256={str(manifest_path): manifest_sha, str(state_path): state_sha,
                                  receipt["path"]: receipt["file_sha256"]},
                scope="complete saved CANN/Python source equivalence; not live-process or binary execution proof")
