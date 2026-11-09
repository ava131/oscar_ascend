"""Archive #85/#175: compare saved launch evidence without importing torch.

Reads both historical logs and, if available, their hash-bound compiler cache
receipts. Never substitutes today's build/config for a missing historical one.
Run once in each original container: evidence is saved on the shared mount and
combined automatically, bound to the exact same pair of service-log hashes.
No subprocess, service, model, PT loading, device query, or network operation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import tempfile
import uuid

OLD = "c87127409da59b0d0b6e70ed3609095353905600"
NEW = "9f29433f46aed58db2089127dcae50fa72f2402e"
SHARED = Path("/softwarePlatform/l00918739")
MARKERS = ("CPU_PARALLELISM", "MODEL_SELECTION", "PERF_RUNTIME_CONFIG", "COMPILE_CACHE")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EVIDENCE_SCHEMA = "oscar-saved-service-evidence-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def json_objects(text):
    decoder = json.JSONDecoder()
    offset = 0
    while (start := text.find("{", offset)) >= 0:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            offset = start + 1
            continue
        offset = end
        if isinstance(value, dict):
            yield value


def fields(text):
    """Split native repr fields at top-level commas, without eval/imports."""
    parts, begin, depth, quote, escaped = [], 0, 0, None, False
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[begin:index].strip())
            begin = index + 1
    parts.append(text[begin:].strip())
    if depth != 0 or quote:
        return {"unparsed": text}
    result = {}
    for part in parts:
        key, sep, value = part.partition("=")
        if not sep or key in result:
            return {"unparsed": text}
        result[key] = value
    return result


def differences(old, new, prefix=""):
    result = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in old or key not in new:
                result.append(dict(field=path, old=old.get(key), new=new.get(key),
                                   old_present=key in old, new_present=key in new))
            else:
                result.extend(differences(old[key], new[key], path))
    elif old != new:
        result.append(dict(field=prefix, old=old, new=new))
    return result


def receipt(record):
    key = record.get("key", "")
    result = dict(key=key, status="missing", attempted=[])
    if not re.fullmatch("[0-9a-f]{64}", key):
        result["status"] = "invalid_logged_key"
        return result
    candidates = [record.get("identity_file")]
    if record.get("root"):
        candidates.append(str(Path(record["root"]) / "identity.json"))
    candidates.append(str(Path.home() / ".cache/vllm/oscar-compile-v1" / key / "identity.json"))
    for name in dict.fromkeys(p for p in candidates if p):
        result["attempted"].append(name)
        try:
            if Path(name).stat().st_size > 4 * 1024 * 1024:
                raise ValueError("receipt exceeds 4 MiB")
            value = json.loads(Path(name).read_text())
            calculated = digest(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=True, allow_nan=False).encode())
            if calculated != key:
                result.setdefault("rejected", []).append(dict(path=name, reason="key_mismatch"))
                continue
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            result.setdefault("rejected", []).append(dict(path=name, reason=str(exc)))
            continue
        result.update(status="verified", path=name, identity=value)
        return result
    return result


def discover_phase_logs(text, service_path, search_roots):
    """Locate only the launch directories named in this saved service log."""
    directories = {Path(p) for p in re.findall(r"\blogs=(/[^\s\"']+)", text)}
    directories.update(Path(p).parent for p in re.findall(
        r"\bconfig=(/[^\s\"']+/effective-target\.json)", text))
    stamps = {p.name for p in directories if re.fullmatch(r"\d{8}T\d{6}\.\d+Z", p.name)}
    candidates = {p / "build-ops.log" for p in directories}
    candidates.update(service_path.parent / stamp / "build-ops.log" for stamp in stamps)
    found = sorted(p for p in candidates if p.is_file())
    if found or not stamps:
        return found
    # An archived launch directory may have moved to a shared mount. Search
    # directory names only; never open another project's source or today's build.
    visited = 0
    for root in dict.fromkeys(Path(p) for p in search_roots):
        if not root.is_dir():
            continue
        for parent, dirs, files in os.walk(root, followlinks=False):
            visited += 1
            if visited > 20000:
                raise RuntimeError("launch-log discovery exceeded 20000 directories; narrow --search-root")
            base = Path(parent)
            depth = len(base.relative_to(root).parts)
            dirs[:] = [d for d in dirs if depth < 5 and d not in {
                '.git', '__pycache__', '.venv', 'node_modules', 'models_directory', 'artifacts', 'csrc',
                'references', 'site-packages', 'build'} and not (base / d).is_symlink()]
            if base.name in stamps and "build-ops.log" in files:
                found.append(base / "build-ops.log")
                dirs[:] = []
    return sorted(set(found))


def collect(path, search_roots=()):
    raw = path.read_bytes()
    text = ANSI.sub("", raw.decode(errors="replace"))
    lines = text.splitlines()
    result = dict(path=str(path), file_sha256=digest(raw), markers={}, builds=[], build_sources=[],
                  engine_configs=[], startup_notes=[], receipts=[])
    for marker in MARKERS:
        values = []
        for line in lines:
            tag = "[oscar] " + marker + " "
            if tag in line:
                try:
                    values.append(json.JSONDecoder().raw_decode(line.split(tag, 1)[1])[0])
                except ValueError:
                    values.append(dict(parse_error=line))
        result["markers"][marker] = values
    def extract_builds(body, source_path, source_digest):
        count = 0
        for obj in json_objects(body):
            if not {"configuration", "signature", "build", "sha256"} <= obj.keys():
                continue
            expected = digest(json.dumps(obj["configuration"], sort_keys=True).encode())
            obj = dict(obj, signature_verified=expected == obj["signature"])
            if obj not in result["builds"]:
                result["builds"].append(obj)
            count += 1
        result["build_sources"].append(dict(path=str(source_path), file_sha256=source_digest,
                                            build_records=count))
    extract_builds(text, path, result["file_sha256"])
    if not result["builds"]:
        for phase in discover_phase_logs(text, path, search_roots):
            phase_raw = phase.read_bytes()
            extract_builds(ANSI.sub("", phase_raw.decode(errors="replace")), phase, digest(phase_raw))
    for line in lines:
        if "Initializing a V1 LLM engine" in line and "with config: " in line:
            result["engine_configs"].append(fields(line.split("with config: ", 1)[1]))
        # Retain startup facts, not periodic throughput or post-test shutdown.
        if re.search(r"Avg prompt throughput|POST /v1/(?:chat/)?completions", line):
            break
        if re.search(r"Mamba cache mode|mamba page|mamba_cache_mode|GPU KV cache size|"
                     r"Available KV cache memory|Maximum concurrency|compiler identification|"
                     r"Found Torch|\bCANN[ /-].*version|bisheng.*version|PERF_SAMPLER_FIX|"
                     r"PREFILL_STATE_FIX|PREFIX_CHECKPOINT_FIX", line, re.I):
            note = re.sub(r"^.*?(?:\[[^\]]+\.py:\d+\]\s*)", "", line)
            if note not in result["startup_notes"]:
                result["startup_notes"].append(note)
    result["route_marker_counts"] = {
        marker: sum(marker in line for line in lines)
        for marker in ("PREFILL_STATE_FIX", "PREFIX_CHECKPOINT_FIX", "PERF_SAMPLER_FIX")}
    for item in result["markers"]["COMPILE_CACHE"]:
        if isinstance(item, dict) and item.get("mode") == "oscar":
            result["receipts"].append(receipt(item))
    return result


def comparison(old, new):
    result = {}
    for marker in MARKERS:
        a, b = old["markers"][marker], new["markers"][marker]
        result[marker] = (differences(a[0], b[0]) if len(a) == len(b) == 1
                          else dict(status="missing_or_multiple", old=a, new=b))
    a, b = old["builds"], new["builds"]
    if len(a) == len(b) == 1 and a[0]["signature_verified"] and b[0]["signature_verified"]:
        a, b = a[0], b[0]
        ca, cb = a["configuration"], b["configuration"]
        source = differences(ca.get("source", {}), cb.get("source", {}))
        result["BUILD"] = dict(
            production_source_changes=[d for d in source if not d["field"].startswith("experiments/")],
            experimental_source_changes=[d for d in source if d["field"].startswith("experiments/")],
            environment_changes=differences({k: v for k, v in ca.items() if k != "source"},
                                            {k: v for k, v in cb.items() if k != "source"}),
            signatures=[a["signature"], b["signature"]],
            artifact_sha256={kind: [x["sha256"].get(x.get(kind, "")) for x in (a, b)]
                             for kind in ("extension", "kernel_library")})
    else:
        result["BUILD"] = dict(status="missing_multiple_or_invalid_signature", counts=[len(a), len(b)])
    a, b = old["engine_configs"], new["engine_configs"]
    result["ENGINE"] = (differences(a[0], b[0]) if len(a) == len(b) == 1
                        else dict(status="missing_or_multiple", old=a, new=b))
    a, b = old["receipts"], new["receipts"]
    if len(a) == len(b) == 1 and a[0]["status"] == b[0]["status"] == "verified":
        result["COMPILE_IDENTITY"] = differences(a[0]["identity"], b[0]["identity"])
    else:
        result["COMPILE_IDENTITY"] = dict(status="not_both_verified",
            old=[x["status"] for x in a], new=[x["status"] for x in b])
    return result


def environment_identity():
    try:
        mount_namespace = os.readlink('/proc/self/ns/mnt')
    except OSError:
        mount_namespace = None
    return dict(hostname=platform.node(), mount_namespace=mount_namespace)


def merge_shared_evidence(old, new, directory):
    """Publish local findings and combine only snapshots of these exact logs.

    The two containers can have the same absolute private file paths. Imported
    evidence keeps its collection origin; paths are never reopened in the other
    container and treated as the original files. Missing local receipts do not
    erase hash-verified peer findings. Current sources/builds are never sampled.
    """
    pair = {label: row['file_sha256'] for label, row in (('old', old), ('new', new))}
    pair_key = digest(canonical(pair))
    collection = dict(schema=EVIDENCE_SCHEMA, pair=pair,
                      environment=environment_identity(),
                      collected_at=datetime.now(timezone.utc).isoformat(), old=old, new=new)
    envelope = dict(payload=collection, payload_sha256=digest(canonical(collection)))
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / f'oscar-service-evidence-{pair_key}-{uuid.uuid4().hex}.json'
    # Atomic publication: another container must never consume a partial write.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.oscar-evidence-',
                                         mode='w', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(envelope, handle, sort_keys=True)
            handle.write('\n')
        temporary.replace(snapshot)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    merged = {label: json.loads(json.dumps(row)) for label, row in (('old', old), ('new', new))}
    summary = dict(snapshot=str(snapshot), pair_sha256=pair_key, accepted=[], rejected=[])
    candidates = sorted(directory.glob(f'oscar-service-evidence-{pair_key}-*.json'))
    if len(candidates) > 128:
        raise RuntimeError('more than 128 matching collections; use a separate --evidence-dir')
    for path in candidates:
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                raise ValueError('snapshot exceeds 8 MiB')
            saved = json.loads(path.read_text())
            value = saved['payload']
            if saved['payload_sha256'] != digest(canonical(value)):
                raise ValueError('snapshot checksum mismatch')
            if value['schema'] != EVIDENCE_SCHEMA or value['pair'] != pair:
                raise ValueError('snapshot schema/log-pair mismatch')
            for label in ('old', 'new'):
                row = value[label]
                if row['file_sha256'] != pair[label]:
                    raise ValueError('snapshot input log mismatch')
                for build in row['builds']:
                    actual = digest(json.dumps(build['configuration'], sort_keys=True).encode())
                    if (actual == build['signature']) != build['signature_verified']:
                        raise ValueError('snapshot build verification inconsistent')
                logged_keys = {item.get('key') for item in merged[label]['markers']['COMPILE_CACHE']
                               if isinstance(item, dict) and item.get('mode') == 'oscar'}
                for entry in row['receipts']:
                    if entry.get('status') == 'verified':
                        if (entry['key'] not in logged_keys or
                                digest(canonical(entry['identity'])) != entry['key']):
                            raise ValueError('snapshot receipt does not match logged cache key')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            summary['rejected'].append(dict(path=str(path), reason=str(exc)))
            continue
        origin = dict(path=str(path), environment=value['environment'], collected_at=value['collected_at'])
        summary['accepted'].append(origin)
        for label in ('old', 'new'):
            target, row = merged[label], value[label]
            for field in ('builds', 'build_sources'):
                for entry in row[field]:
                    if entry not in target[field]:
                        target[field].append(entry)
            # Keep a separate association between each originating namespace
            # and the files found there, even when their path strings coincide.
            target.setdefault('collection_origins', []).append(dict(
                **origin, build_sources=row['build_sources'],
                receipts=[{k: v for k, v in entry.items() if k != 'identity'} for entry in row['receipts']]))
            for incoming in row['receipts']:
                if incoming.get('status') != 'verified':
                    continue
                for index, current in enumerate(target['receipts']):
                    if current.get('key') == incoming['key'] and current.get('status') != 'verified':
                        target['receipts'][index] = incoming
    summary['environments'] = list({canonical(x['environment']): x['environment']
                                   for x in summary['accepted']}.values())
    return merged['old'], merged['new'], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-log", type=Path, default=SHARED / f"sink1024_recent2048_vllm_{OLD}.log")
    parser.add_argument("--new-log", type=Path, default=SHARED / f"sink1024_recent2048_vllm_{NEW}.log")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evidence-dir", type=Path,
                        help="shared directory for automatic cross-container evidence exchange")
    parser.add_argument("--search-root", type=Path, action="append", default=[],
                        help="additional mounted directory for relocated historical launch logs")
    args = parser.parse_args()
    roots = [args.old_log.parent, args.new_log.parent, SHARED, Path.cwd() / "logs",
             Path("/workspace/new_oscar_ascend/logs"), *args.search_root]
    old, new = collect(args.old_log, roots), collect(args.new_log, roots)
    evidence_dir = args.evidence_dir or (args.output.parent if args.output else SHARED)
    old, new, collections = merge_shared_evidence(old, new, evidence_dir)
    report = dict(scope="Saved historical log/receipt evidence only; not loaded-process or numerical proof",
                  old=old, new=new, collections=collections, differences=comparison(old, new))
    output = args.output or SHARED / ("oscar-service-identity-" +
                                    datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f") + ".json")
    with output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    budget = 44000
    for label, value in [("SCOPE", report["scope"]), ("COLLECTIONS", collections),
                         *report["differences"].items(),
                         ("BUILD_EVIDENCE", {"old": old["build_sources"], "new": new["build_sources"]}),
                         ("OLD_STARTUP", old["startup_notes"]), ("NEW_STARTUP", new["startup_notes"]),
                         ("ROUTE_MARKERS", [old["route_marker_counts"], new["route_marker_counts"]])]:
        line = label + " " + json.dumps(value, sort_keys=True, ensure_ascii=True)
        if len(line) > budget:
            print(label + " details_saved_in_report (terminal budget)")
        else:
            print(line)
            budget -= len(line) + 1
    print("DONE report=" + str(output), flush=True)


if __name__ == "__main__":
    main()
