"""Archive #175/#176/#177/#178: bounded TP4 model diagnostic, not a quality benchmark.

Run in each original SERVICE container with its configured four NPUs idle.
Three owned services: old PT, new PT, old PT again. Each runs the same three
synthetic prompts serially and concurrently, with 16 greedy output tokens.
Preserves candidate kernels, sink/recent, clipping, GDN, MTP, graph and budget.
Fresh isolated compiler caches in every arm; production artifacts/configs are
read only. Copies of authenticated combined PTs are repackaged into validated
diagnostic bundles without fitting or changing any tensor. No remote access.
--historical-window explicitly pins only the diagnostic copy to sink1024 /
recent2048, recording today's values separately; never edits target.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import threading
import traceback

OLD = "9aaebb27f754160c56531538e21a4be52944db45edc058000d3f50926dc3b511"
NEW = "dcc7720d726b1e3802ee016181c83b23e92eb06cb13b8d43cb8ebdc317ef530a"
LENGTHS = (128, 8192, 20000)
OUTPUT_TOKENS = 16
ARMS = (("old_first", OLD), ("new", NEW), ("old_repeat", OLD))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def environment(updates, remove=()):
    before = {key: os.environ.get(key) for key in set(updates) | set(remove)}
    try:
        for key in remove:
            os.environ.pop(key, None)
        os.environ.update(updates)
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def config_errors(config):
    expected = dict(soc_version="ascend910b4", tensor_parallel_size=4,
                    data_parallel_size=1, sink_tokens=1024, recent_tokens=2048,
                    k_clip_ratio=.96, v_clip_ratio=.92, max_num_batched_tokens=16384,
                    use_native_token_budget=False, enable_prefix_caching=False,
                    rotation_variant="perhead_center", oscar_dequant_policy="fp32_metadata")
    errors = [f"{key}: expected {value!r}, actual {config.get(key)!r}"
              for key, value in expected.items() if config.get(key) != value]
    devices = config.get("devices")
    if (not isinstance(devices, list) or len(devices) != 4
            or any(type(x) is not int or x < 0 for x in devices) or len(set(devices)) != 4):
        errors.append("target.json must select four distinct physical NPUs")
    if config.get("diagnose_guard", False) or config.get("profiler_config"):
        errors.append("remove explicit guard/profiler diagnostics before this comparison")
    if config.get("gpu_memory_utilization") != .9:
        errors.append(f"gpu_memory_utilization: expected 0.9, actual {config.get('gpu_memory_utilization')!r}")
    for key, minimum in (("max_model_len", max(LENGTHS) + OUTPUT_TOKENS), ("max_num_seqs", len(LENGTHS))):
        if type(config.get(key)) is not int or config[key] < minimum:
            errors.append(f"{key}: expected integer >= {minimum}, actual {config.get(key)!r}")
    return errors


def validate_config(config):
    errors = config_errors(config)
    if errors:
        raise ValueError("diagnostic configuration mismatches: " + "; ".join(errors))


def diagnostic_config(args):
    from tools.serving_variants import variant_config
    target = args.repo / "configs/target.json"
    source = json.loads(target.read_text())
    current = variant_config(source, "candidate")
    config = dict(current)
    overrides = {}
    if getattr(args, "historical_window", False):
        for key, value in (("sink_tokens", 1024), ("recent_tokens", 2048)):
            if config.get(key) != value:
                overrides[key] = {"current": config.get(key), "diagnostic": value}
            config[key] = value
    # Read only the two already identified launch directories. Missing files
    # remain missing evidence; today's target is never called historical proof.
    archived = []
    for stamp in ("20261028T082415.987705Z", "20261030T005604.636392Z"):
        path = args.repo / "logs" / stamp / "effective-target.json"
        row = {"path": str(path)}
        try:
            value = json.loads(path.read_text())
            row.update(status="available", sha256=sha(path), config=value)
        except (OSError, ValueError) as error:
            row.update(status="unavailable", error=str(error))
        archived.append(row)
    evidence = dict(source_path=str(target), source_sha256=sha(target), source=source,
                    current_candidate=current, diagnostic=config, window_overrides=overrides,
                    historical_window_requested=getattr(args, "historical_window", False),
                    archived_configs=archived, errors=config_errors(config))
    save(args.output / "configuration.json", evidence)
    print("MODEL_CONFIG", json.dumps(dict(source=str(target), window_overrides=overrides,
        current_window={k: current.get(k) for k in ("sink_tokens", "recent_tokens")},
        diagnostic_window={k: config.get(k) for k in ("sink_tokens", "recent_tokens")},
        errors=evidence["errors"], report=str(args.output / "configuration.json"))), flush=True)
    validate_config(config)
    return target, config, evidence


def repackage(artifact, destination, config):
    """Derive pair files from verified constants; never claim original pair bytes."""
    from oscar_ascend.rotation_calibration import checkpoint_pair_artifact, publish_checkpoint_pair
    from oscar_ascend.rotations import rotation_matrix_digest, load_active_artifact
    if artifact.get("test_only") or artifact.get("calibration", {}).get("test_only"):
        raise ValueError("test-only rotation/calibration cannot enter the diagnostic service")
    if artifact.get("format_version") != 2 or artifact.get("rotation_variant") != "perhead_center":
        raise ValueError("requires the recovered schema2 centered artifact")
    if artifact["calibration_profile"].get("recipe_version") != 3:
        raise ValueError("requires recipe3; diagnostic does not change clip policy")
    if destination.exists():
        raise ValueError("diagnostic bundle directory must be new")
    states = []
    for field, objective in (("Rk", "qqt_r_h_pbr"), ("Rv", "sst_r_h_pbr")):
        state = {key: artifact[key] for key in ("format_version", "source_grouping", "global_kv_heads", "calibration")}
        state.update(objective=objective, layers={})
        for name, entry in artifact["layers"].items():
            layer = int(name.split(".")[2])
            state["layers"][layer] = dict(layer_id=layer, rotation=entry[field])
            if field == "Rk":
                state["layers"][layer]["k_mean"] = entry["k_mean"]
        states.append(state)
    rebuilt = checkpoint_pair_artifact(*states, layer_names=list(artifact["layers"]),
        head_dim=artifact["head_dim"], model_fingerprint=artifact["model_fingerprint"],
        calibration_profile=artifact["calibration_profile"], testing=False)
    if rotation_matrix_digest(rebuilt) != rotation_matrix_digest(artifact) or rebuilt["calibration"] != artifact["calibration"]:
        raise ValueError("diagnostic repackaging changed constants or calibration identity")
    path = publish_checkpoint_pair(*states, destination, artifact=artifact)
    # This is offline validation of constants, not inference. The CPU switch
    # is explicit here, after the independent production/test-only rejection.
    # Publish the original artifact, never the validator's returned copy.
    verified = load_active_artifact(config, path=path, device="cpu", testing=True)
    if rotation_matrix_digest(verified) != rotation_matrix_digest(artifact):
        raise ValueError("runtime loader did not preserve diagnostic constants")
    save(destination / "diagnostic-provenance.json", {
        "source": "repackaged_authenticated_combined_artifact_not_original_pair_files",
        "matrix_sha256": rotation_matrix_digest(artifact), "fitting_executed": False})
    return path


def payload(config, ids):
    return {"model": config["served_model_name"], "prompt": ids,
            "max_tokens": OUTPUT_TOKENS, "min_tokens": OUTPUT_TOKENS,
            "ignore_eos": True, "temperature": 0, "seed": 175,
            "stream": False, "add_special_tokens": False, "logprobs": 5}


def response_record(body, ids):
    usage, choices = body.get("usage", {}), body.get("choices", [])
    if body.get("error") or len(choices) != 1:
        raise ValueError("missing/failed single completion")
    if usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != OUTPUT_TOKENS:
        raise ValueError("service token counts differ from fixed diagnostic request")
    choice = choices[0]
    lp = choice.get("logprobs") or {}
    tokens, values, top = lp.get("tokens"), lp.get("token_logprobs"), lp.get("top_logprobs")
    if (not isinstance(tokens, list) or len(tokens) != OUTPUT_TOKENS or
            not all(isinstance(t, str) for t in tokens) or
            not isinstance(values, list) or len(values) != len(tokens) or
            not all(type(x) in (float, int) and math.isfinite(x) for x in values) or
            not isinstance(top, list) or len(top) != len(tokens) or
            any(not isinstance(row, dict) or not row or any(not isinstance(k, str) or
                type(v) not in (float, int) or not math.isfinite(v) for k, v in row.items()) for row in top)):
        raise ValueError("service must return finite per-token and top log probabilities")
    if choice.get("finish_reason") != "length" or not isinstance(choice.get("text"), str):
        raise ValueError("service did not finish the fixed diagnostic output budget")
    return dict(prompt_sha256=digest(ids), prompt_tokens=len(ids), completion_tokens=len(tokens),
                text=choice["text"], tokens=tokens, logprobs=values, top_logprobs=top,
                finish_reason=choice["finish_reason"], output_sha256=digest({
                    "text": choice["text"], "tokens": tokens, "logprobs": values, "top_logprobs": top}),
                token_identity_scope="API token strings; raw token IDs unavailable")


def compare(left, right):
    if left["prompt_sha256"] != right["prompt_sha256"]:
        return {"status": "input_mismatch"}
    a, b = left["tokens"], right["tokens"]
    common = 0
    while common < min(len(a), len(b)) and a[common] == b[common]:
        common += 1
    # Step common still has an identical REPORTED token-string prefix, even when its chosen
    # tokens differ. Compare common top candidates only, not conditional scores
    # after autoregressive trajectories have already diverged.
    steps = min(common + 1, len(a), len(b))
    differences, intersections, candidates = [], [], []
    for index in range(steps):
        ltop, rtop = left["top_logprobs"][index], right["top_logprobs"][index]
        keys = ltop.keys() & rtop.keys()
        intersections.append(len(keys))
        differences.extend(abs(ltop[key] - rtop[key]) for key in keys)
        candidates.extend(dict(step=index, token=key, left_logprob=ltop[key], right_logprob=rtop[key],
                               abs_difference=abs(ltop[key] - rtop[key])) for key in sorted(keys))
    chosen = [abs(left["logprobs"][i] - right["logprobs"][i]) for i in range(common)]
    return dict(status="compared", output_fields_equal=left["output_sha256"] == right["output_sha256"],
                text_equal=left["text"] == right["text"], common_token_string_prefix=common,
                first_different_token_string=None if a == b else common,
                common_prefix_steps=steps, top_candidate_intersections=intersections,
                max_common_prefix_logprob_abs=max(differences) if differences else None,
                max_common_chosen_logprob_abs=max(chosen) if chosen else None,
                max_first_step_top_logprob_abs=max((c["abs_difference"] for c in candidates if c["step"] == 0), default=None),
                worst_top_candidate=max(candidates, key=lambda c: c["abs_difference"]) if candidates else None,
                prefix_identity_scope="reported_token_strings_not_raw_token_ids",
                tolerance="descriptive_only_no_model_accuracy_or_pass_threshold")


def comparisons(report):
    arms = {arm["name"]: arm for arm in report.get("arms", []) if arm.get("status") == "completed"}
    rows = []
    for a, b, label in (("old_first", "old_repeat", "repeatability"),
                         ("old_first", "new", "pt_change"),
                         ("old_repeat", "new", "pt_change_repeat_control")):
        if a not in arms or b not in arms:
            continue
        for key in sorted(arms[a]["responses"].keys() & arms[b]["responses"].keys()):
            rows.append(dict(contrast=label, request=key, **compare(arms[a]["responses"][key], arms[b]["responses"][key])))
    for name, arm in arms.items():
        for length in LENGTHS:
            a, b = f"serial_{length}", f"mixed_{length}"
            if a in arm["responses"] and b in arm["responses"]:
                rows.append(dict(contrast="serial_vs_mixed", arm=name, request=str(length),
                    **compare(arm["responses"][a], arm["responses"][b])))
    return rows


def compact(rows):
    grouped = {}
    for row in rows:
        target = grouped.setdefault(row["contrast"], dict(compared=0, exact=0, changed_token_strings=0,
                                                         max_common_prefix_logprob_abs=None,
                                                         max_common_chosen_logprob_abs=None,
                                                         max_first_step_top_logprob_abs=None))
        if row["status"] != "compared":
            target["input_mismatch"] = target.get("input_mismatch", 0) + 1
            continue
        target["compared"] += 1
        target["exact"] += int(row["output_fields_equal"])
        target["changed_token_strings"] += int(row["first_different_token_string"] is not None)
        value = row["max_common_prefix_logprob_abs"]
        if value is not None:
            target["max_common_prefix_logprob_abs"] = max(value, target["max_common_prefix_logprob_abs"] or 0.)
        for field in ("max_common_chosen_logprob_abs", "max_first_step_top_logprob_abs"):
            value = row.get(field)
            if value is not None:
                target[field] = max(value, target[field] or 0.)
        worst = row.get("worst_top_candidate")
        if worst and ("worst_top_candidate" not in target or
                      worst["abs_difference"] > target["worst_top_candidate"]["abs_difference"]):
            target["worst_top_candidate"] = {**worst, "request": row.get("request")}
    return grouped


def cross_reports(shared, report):
    result = []
    for path in sorted(shared.glob("oscar-model-regression-*/report.json")):
        try:
            other = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (other.get("status") != "completed" or other.get("run_id") == report["run_id"] or
                other.get("comparison_identity") != report["comparison_identity"]):
            continue
        rows = []
        other_arms = {a["name"]: a for a in other["arms"]}
        for arm in report["arms"]:
            match = other_arms.get(arm["name"])
            if not match or match["matrix_sha256"] != arm["matrix_sha256"]:
                continue
            for key in sorted(arm["responses"].keys() & match["responses"].keys()):
                rows.append(dict(contrast="same_pt_across_environments", arm=arm["name"], request=key,
                    **compare(match["responses"][key], arm["responses"][key])))
        result.append(dict(other_report=str(path), other_devices=other.get("devices"),
                           other_build=other.get("artifact_signature"), summary=compact(rows), details=rows))
    return result


def allocation_records(directory):
    rows = {}
    def accept(record, source):
        if record.get("event") not in {"snapshot_allocation", "snapshot_budget"}:
            return
        key = digest(record)
        if key not in rows:
            rows[key] = {**record, "_evidence_sources": []}
        rows[key]["_evidence_sources"].append(source)
    for path in sorted(Path(directory).glob("snapshot-storage-*.jsonl")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.strip():
                accept(json.loads(line), f"{path}:{number}")
    # target_cli can resolve model options into a TemporaryDirectory. Receipts
    # beside that config disappear at shutdown, but report() also prints the
    # exact same JSON to the owned server log. Recover it without remote reads.
    path = Path(directory) / "server.log"
    if path.is_file():
        with path.open(errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                if "snapshot_allocation" not in line and "snapshot_budget" not in line:
                    continue
                line = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
                if "[oscar] " not in line:
                    continue
                raw = line.split("[oscar] ", 1)[1].strip()
                if raw.startswith("{"):
                    record = json.loads(raw)
                    if isinstance(record, dict):
                        accept(record, f"{path}:{number}")
    return list(rows.values())


def check_snapshot_allocations(records, allocations, config):
    """#178: validate separate slabs, not snapshot <= native-page bytes.

    This diagnostic is restricted to the authenticated D256/global-KV4 PTs,
    TP4 and physical-page windows. It is not a generic layout acceptance gate.
    Allocation telemetry is evidence of reported geometry, not memory contents.
    """
    errors, summaries, evidence = [], [], []
    if (config.get("tensor_parallel_size") != 4 or config.get("sink_tokens") != 1024 or
            config.get("recent_tokens") != 2048 or config.get("experimental_request_windows", False) or
            config.get("speculative_config", {}).get("num_speculative_tokens") != 3):
        return dict(status="failed", errors=["unsupported snapshot diagnostic geometry"], ranks=[])
    rows = 1024 + 2048 + 3
    component = rows * 256 * 2  # one local KV head, BF16 K and V
    required = 2 * component + rows * 8
    stride = (required + 31) // 32 * 32
    positive = lambda x: type(x) is int and x > 0
    for rank in range(4):
        layouts = [r for r in records if r.get("event") == "cache_layout" and r.get("rank") == rank]
        try:
            if not layouts or len({r.get("pid") for r in layouts}) != 1:
                raise ValueError("missing or ambiguous worker layouts")
            pid = layouts[0].get("pid")
            if not positive(pid):
                raise ValueError("missing worker PID")
            matches = [r for r in allocations if r.get("event") == "snapshot_allocation" and r.get("pid") == pid]
            evidence.append(dict(rank=rank, pid=pid, layout_count=len(layouts),
                allocation_receipts=len(matches), allocation_sources=[r.get("_evidence_sources", []) for r in matches],
                first_layout={k: layouts[0].get(k) for k in ("gdn_reshape", "physical_blocks", "physical_block_tokens",
                    "page_bytes", "snapshot_bytes_per_page", "request_window_sidecar_bytes", "cache_format")}))
            if len(matches) != 1:
                raise ValueError("missing or ambiguous snapshot allocation receipt")
            receipt = matches[0]
            if receipt.get("allocation_completed") is not True:
                raise ValueError("snapshot allocation did not complete")
            owners = {}
            for r in layouts:
                if (r.get("gdn_reshape") != "native" or
                        any(not positive(r.get(k)) for k in ("physical_blocks", "physical_block_tokens", "page_bytes", "raw_storage_ptr")) or
                        r["physical_block_tokens"] < 2051 or r["page_bytes"] % 32 or
                        r.get("snapshot_bytes_per_page") != required or
                        r.get("request_window_sidecar_bytes", 0) != 0 or
                        r.get("cache_format") != "striped_rotated_fp32_v3"):
                    raise ValueError("invalid layout fields: " + str(r.get("layer")))
                key = r["raw_storage_ptr"]
                geometry = (r["physical_blocks"], r["physical_block_tokens"], r["page_bytes"])
                if key in owners and owners[key] != geometry:
                    raise ValueError("aliased FULL owners disagree on geometry")
                owners[key] = geometry
            wanted = Counter((b, n) for b, n, _ in owners.values())
            actual, extra = Counter(), 0
            for owner in receipt.get("owners", []):
                b, n = owner.get("physical_blocks"), owner.get("sink_max")
                if (not positive(b) or not positive(n) or owner.get("storage_mode") != "separate" or
                        owner.get("sink_tokens") != 1024 or owner.get("recent_tokens") != 2048 or
                        owner.get("speculative_tokens") != 3 or owner.get("recent_max") != n - 3 or
                        owner.get("snapshot_bytes_per_page") != required or
                        owner.get("snapshot_stride_bytes") != stride or
                        owner.get("snapshot_storage_layout") != "component_slabs" or
                        owner.get("key_page_stride_bytes") != component or
                        owner.get("value_page_stride_bytes") != component or
                        owner.get("tag_page_stride_bytes") != rows * 8):
                    raise ValueError("invalid separate snapshot owner/stride")
                actual[(b, n)] += 1
                extra += b * stride
            if actual != wanted:
                raise ValueError("FULL physical owners do not match allocation receipt")
            native, total = receipt.get("native_bytes"), receipt.get("total_allocated_bytes")
            if (not positive(native) or not positive(total) or
                    native < sum(b * p for b, _, p in owners.values()) or
                    receipt.get("separate_snapshot_bytes") != extra or total != native + extra):
                raise ValueError("native/separate/total byte accounting differs")
            summaries.append(dict(rank=rank, layers=len(layouts), owners=len(owners),
                snapshot_bytes_per_page=required, snapshot_stride_bytes=stride,
                native_page_bytes=sorted({p for _, _, p in owners.values()}),
                physical_blocks=sorted({b for b, _, _ in owners.values()}),
                separate_snapshot_bytes=extra, storage_mode="separate"))
        except (TypeError, KeyError, ValueError) as error:
            errors.append(f"rank {rank}: {error}")
    return dict(status="passed" if not errors else "failed", errors=errors, ranks=summaries, evidence=evidence)


def evaluate_model_routes(records, allocations, config, expected_layers):
    from tools.service_probe import evaluate_telemetry
    legacy = evaluate_telemetry(records, tensor_parallel_size=4, expected_layers=expected_layers, require_mtp=True)
    snapshots = check_snapshot_allocations(records, allocations, config)
    # Replace only the obsolete predicate, after independent verification of
    # every owner. All FULL/MTP/rank/graph failures remain failures.
    obsolete = {f"rank {r.get('rank')} has invalid native cache layout: {r.get('layer')}"
                for r in records if r.get("event") == "cache_layout"}
    errors = [e for e in legacy["errors"] if not (snapshots["status"] == "passed" and e in obsolete)]
    errors += snapshots["errors"]
    return {**legacy, "status": "passed" if not errors else "failed", "errors": errors,
            "original_validator_errors": legacy["errors"], "snapshot_allocation": snapshots}


def inspect_saved(args):
    """Read-only reassessment, including partial runs; never resumes services."""
    from tools.service_probe import read_telemetry
    sources, observations = [], []
    protected = {}
    def read(path):
        protected[str(path)] = sha(path)
        return json.loads(path.read_text())
    for path in sorted(args.shared_dir.glob("oscar-model-regression-*/report.json")):
        report = read(path)
        item = dict(run=path.parent.name, original_status=report.get("status"), devices=report.get("devices"), arms=[])
        sources.append(item)
        cfg_path = path.parent / "configuration.json"
        if cfg_path.exists():
            cfg = read(cfg_path)
            window = lambda c: {k: c.get(k) for k in ("sink_tokens", "recent_tokens", "devices", "port")}
            item["windows"] = dict(current=window(cfg["current_candidate"]), diagnostic=window(cfg["diagnostic"]),
                archived=[dict(path=r["path"], status=r["status"], window=window(r.get("config", {})))
                          for r in cfg.get("archived_configs", [])])
        if not report.get("arms"):
            item["preparation_error"] = report.get("error", "")[:240]
            continue
        for arm in report["arms"]:
            row = dict(name=arm["name"], matrix_sha256=arm["matrix_sha256"], responses=len(arm.get("responses", {})),
                       cleanup_complete=arm.get("server", {}).get("cleanup_complete", False),
                       release_status=arm.get("release", {}).get("status"))
            item["arms"].append(row)
            try:
                if arm["matrix_sha256"] not in (OLD, NEW):
                    raise ValueError("unexpected PT identity")
                directory = path.parent / arm["name"]
                traces = sorted(directory.glob("trace-*"))
                if len(traces) != 1:
                    raise ValueError("no unique retained trace directory")
                for source in [*traces[0].glob("worker-*.jsonl"), *directory.glob("snapshot-storage-*.jsonl"),
                               *directory.glob("server.log")]:
                    protected[str(source)] = sha(source)
                records = read_telemetry(traces[0])
                # Both authenticated PTs cover these sixteen FULL layers.
                expected = [f"model.layers.{i}.self_attn.attn" for i in range(3, 64, 4)]
                routes = evaluate_model_routes(records, allocation_records(directory), report["config"], expected)
                row["routes"] = routes
                prompts = read(path.parent / "prompt-token-ids.json")
                verified = {}
                for key, recorded in arm.get("responses", {}).items():
                    mode, length = key.rsplit("_", 1)
                    if mode not in ("serial", "mixed") or int(length) not in LENGTHS:
                        raise ValueError("unexpected request key")
                    matches = sorted((directory / "requests").glob(key + "-*"))
                    if len(matches) != 1:
                        raise ValueError("missing or ambiguous raw HTTP evidence: " + key)
                    request = read(matches[0] / "request.json")
                    response = read(matches[0] / "response.json")
                    ids = prompts[length]
                    if (len(ids) != int(length) or request["payload"] != payload(report["config"], ids) or
                            response.get("status") != "passed"):
                        raise ValueError("raw request/response contract differs: " + key)
                    actual = response_record(response["body"], ids)
                    if actual != recorded:
                        raise ValueError("saved response differs from original HTTP response: " + key)
                    verified[key] = actual
                row["verified_responses"] = len(verified)
                row["serial_vs_mixed"] = [dict(contrast="serial_vs_mixed", request=str(n),
                    **compare(verified[f"serial_{n}"], verified[f"mixed_{n}"])) for n in LENGTHS
                    if f"serial_{n}" in verified and f"mixed_{n}" in verified]
                # Comparing verified HTTP observations is useful independently
                # of route acceptance. Keep its status explicit; never promote
                # failed route/cleanup evidence to passed to enable a contrast.
                observations.append((report, arm, verified, dict(route_status=routes["status"],
                    cleanup_complete=row["cleanup_complete"], release_status=row["release_status"])))
            except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                row["inspection_error"] = f"{type(error).__name__}: {error}"
    paired = []
    for i, (a, aa, ar, aq) in enumerate(observations):
        for b, ba, br, bq in observations[i + 1:]:
            if a.get("comparison_identity") != b.get("comparison_identity") or aa["matrix_sha256"] != ba["matrix_sha256"]:
                continue
            details = [dict(contrast="same_pt_saved_observations", request=k, **compare(ar[k], br[k])) for k in sorted(ar.keys() & br.keys())]
            paired.append(dict(left=a["run_id"] + "/" + aa["name"], right=b["run_id"] + "/" + ba["name"],
                left_build=a["artifact_signature"], right_build=b["artifact_signature"], matrix_sha256=aa["matrix_sha256"],
                left_evidence=aq, right_evidence=bq, scope="verified HTTP observations; route status reported separately",
                summary=compact(details), details=details))
    unchanged = all(sha(p) == value for p, value in protected.items())
    result = dict(scope="Saved observations and geometry only; no model execution or accuracy measurement",
                  original_failures_preserved=True, inputs_unchanged=unchanged, input_sha256=protected,
                  runs=sources, pairs=paired)
    destination = args.shared_dir / ("oscar-model-inspection-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + ".json")
    save(destination, result)
    for item in sources:
        # Only compact summaries go to the terminal; full rank/layer detail is saved.
        summary = {k: v for k, v in item.items() if k != "arms"}
        summary["arms"] = [{k: v for k, v in row.items() if k not in ("routes", "serial_vs_mixed")} | dict(
            route_status=row.get("routes", {}).get("status"),
            route_errors=row.get("routes", {}).get("errors", [])[:2],
            allocation_errors=row.get("routes", {}).get("snapshot_allocation", {}).get("errors", []),
            allocation_evidence=row.get("routes", {}).get("snapshot_allocation", {}).get("evidence", [])[:1],
            snapshots=row.get("routes", {}).get("snapshot_allocation", {}).get("ranks", [])[:1],
            serial_vs_mixed=compact(row.get("serial_vs_mixed", []))) for row in item["arms"]]
        print("SAVED_MODEL", json.dumps(summary), flush=True)
    for pair in paired:
        print("SAVED_PAIR", json.dumps({k: v for k, v in pair.items() if k != "details"}), flush=True)
    print("SAVED_DONE", json.dumps(dict(inputs_unchanged=unchanged, runs=len(sources), pairs=len(paired), report=str(destination))), flush=True)
    return 0 if unchanged else 1


def worker(args):
    from tools.target_cli import serve_argv
    from tools.service_probe import (managed_server, load_tokenizer, exact_prompt,
                                     request_with_deadline, read_telemetry)
    from tools.npu_resources import read_npu_resources, wait_for_release
    from oscar_ascend.rotations import rotation_matrix_digest, checkpoint_identity
    from oscar_ascend.ops.loader import validate_build_artifacts

    target, config, configuration_evidence = diagnostic_config(args)
    for key in ("OSCAR_GUARD_HOST_SYNC", "OSCAR_DEBUG_SYNC", "OSCAR_TIMER_CONTROL",
                "OSCAR_PASSIVE_TIMING_CONTROL", "OSCAR_C16_BREAKDOWN_DIR", "OSCAR_DEVICE_TIMING_CONTROL"):
        if os.environ.get(key, "0").lower() not in {"0", "false", ""}:
            raise ValueError("inherited diagnostic changes execution: " + key)
    selected = ",".join(map(str, config["devices"]))
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", selected) != selected:
        raise ValueError("inherited device selection conflicts with target.json")
    paths = [args.shared_dir / f"oscar-{matrix}.pt" for matrix in (OLD, NEW)]
    protected = {str(p): sha(p) for p in [target, *paths]}
    import torch
    torch.set_num_threads(1)
    artifacts = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if [rotation_matrix_digest(a) for a in artifacts] != [OLD, NEW]:
        raise ValueError("recovered PT identities differ from the tested services")
    for key in ("model_fingerprint", "calibration_profile", "head_dim", "global_kv_heads"):
        if artifacts[0].get(key) != artifacts[1].get(key):
            raise ValueError("PT pair geometry/profile differs: " + key)
    build = validate_build_artifacts()
    for path in build["sha256"]:
        if Path(path).is_file():
            protected[str(Path(path).resolve())] = sha(path)
    bundles = {matrix: repackage(artifact, args.output / ("bundle-" + matrix), config)
               for matrix, artifact in zip((OLD, NEW), artifacts)}
    layers, _, fingerprint = checkpoint_identity(config["model"])
    tokenizer = load_tokenizer(config["model"])
    prompts = {n: exact_prompt(tokenizer, n) for n in LENGTHS}
    save(args.output / "prompt-token-ids.json", prompts)
    comparable_config = {k: v for k, v in config.items()
                         if k not in {"devices", "port", "host", "device_policy", "rotation_artifact", "model"}}
    report = dict(status="running", run_id=args.output.name, scope=__doc__, devices=config["devices"],
        script_sha256=sha(__file__), artifact_signature=build["signature"], artifact_sha256=build["sha256"],
        protected_sha256=protected, config=config, configuration_evidence=configuration_evidence,
        arms=[], model_accuracy="not_measured", performance="not_measured",
        limitations=["Synthetic prompts, not the original 127 questions",
                     "No per-layer activations or raw logits; API top5 log probabilities only",
                     "Scheduler token partitions are not forced or recorded by this probe",
                     "Fresh compile caches; historical reused-cache behavior is not reproduced",
                     "Current environment execution, not proof of historical loaded binaries"],
        comparison_identity=dict(script_sha256=sha(__file__), model_fingerprint=fingerprint,
            config=comparable_config, prompts={str(n): digest(ids) for n, ids in prompts.items()},
            request_policy=dict(output_tokens=OUTPUT_TOKENS, temperature=0, seed=175, logprobs=5)))
    save(args.output / "report.json", report)
    try:
        for name, matrix in ARMS:
            directory = args.output / name
            directory.mkdir()
            arm_config = {**config, "rotation_artifact": str(bundles[matrix])}
            config_path = directory / "target.json"
            save(config_path, arm_config)
            if serve_argv(arm_config) != serve_argv(config):
                raise ValueError("diagnostic altered native serving argv")
            arm = dict(name=name, matrix_sha256=matrix, status="running", responses={}, server={})
            report["arms"].append(arm)
            save(args.output / "report.json", report)
            print("MODEL_ARM_START", json.dumps(dict(arm=name, matrix_sha256=matrix, devices=config["devices"])), flush=True)
            before = read_npu_resources(config, log_dir=directory)
            arm["memory_before"] = before["memory"]
            save(args.output / "report.json", report)
            print("MODEL_MEMORY", json.dumps(dict(arm=name, devices=before["memory"])), flush=True)
            # Do not contend with an existing model or kill someone else's job.
            if any(row["free_bytes"] < row["total_bytes"] * .90 for row in before["memory"]):
                raise RuntimeError("configured cards are not idle enough for the unchanged 0.9 memory budget")
            with environment({"VLLM_CACHE_ROOT": str(directory / "compile-cache")},
                    remove=("OSCAR_COMPILE_CACHE_ROOT", "OSCAR_COMPILE_CACHE_BASE")):
                executor = None
                try:
                    with managed_server(arm_config, config_path, log_dir=directory,
                                        lifecycle=arm["server"], quiet=True) as server:
                        def request(mode, length, barrier=None):
                            if barrier is not None:
                                barrier.wait(timeout=30)
                            ids = prompts[length]
                            body = request_with_deadline(server, payload(arm_config, ids),
                                label=f"{mode}_{length}", timeout=300)
                            return f"{mode}_{length}", response_record(body, ids)
                        for length in LENGTHS:
                            key, record = request("serial", length)
                            arm["responses"][key] = record
                            save(args.output / "report.json", report)
                        barrier = threading.Barrier(len(LENGTHS))
                        executor = ThreadPoolExecutor(max_workers=len(LENGTHS))
                        try:
                            futures = [executor.submit(request, "mixed", n, barrier) for n in LENGTHS]
                            for future in futures:
                                key, record = future.result()
                                arm["responses"][key] = record
                                save(args.output / "report.json", report)
                        except BaseException:
                            executor.shutdown(wait=False, cancel_futures=True)
                            raise
                        arm["route_evidence"] = evaluate_model_routes(read_telemetry(server.trace_dir),
                            allocation_records(directory), arm_config, layers)
                finally:
                    # managed_server has now stopped its process group, so any
                    # outstanding HTTP threads can observe the exit and finish.
                    if executor is not None:
                        executor.shutdown(wait=True, cancel_futures=True)
                    arm["release"] = wait_for_release(config, before, log_dir=directory, timeout=30)
                    save(args.output / "report.json", report)
            if not arm["server"].get("cleanup_complete") or arm["release"]["status"] != "passed":
                raise RuntimeError("owned service cleanup/resource release failed")
            if arm["route_evidence"]["status"] != "passed":
                errors = arm["route_evidence"]["errors"]
                raise RuntimeError(f"route validation failed ({len(errors)} errors; full details in report.json): {errors[:2]}")
            arm["status"] = "completed"
            save(args.output / "report.json", report)
            print("MODEL_ARM_DONE", json.dumps(dict(arm=name, requests=len(arm["responses"]),
                route_evidence=arm["route_evidence"]["status"], cleanup_complete=True)), flush=True)
        if any(sha(path) != expected for path, expected in protected.items()):
            raise RuntimeError("production config/build or source PT changed during diagnostic")
        report.update(status="completed", inputs_unchanged=True)
        report["contrasts"] = comparisons(report)
        report["cross_environment"] = cross_reports(args.shared_dir, report)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(args.output / "report.json", report)
        print("MODEL_DONE", json.dumps(dict(status=report["status"], devices=report["devices"],
            artifact_signature=report["artifact_signature"], contrasts=compact(report.get("contrasts", [])),
            cross_environment=[{k: v for k, v in row.items() if k != "details"} for row in report.get("cross_environment", [])],
            error=report.get("error"), report=str(args.output / "report.json"))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-saved", action="store_true",
                        help="CPU-only inspection of all saved runs; no service launch or NPU access")
    parser.add_argument("--historical-window", action="store_true",
                        help="use sink1024/recent2048 in a diagnostic copy; report current values; never edit target.json")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.repo = args.repo.resolve(strict=True)
    args.shared_dir = args.shared_dir.resolve(strict=True)
    sys.path.insert(0, str(args.repo))
    if args.inspect_saved:
        return inspect_saved(args)
    if args.worker:
        previous = {}
        def interrupted(signum, _frame):
            # A phase deadline must unwind the separately owned server context;
            # default SIGTERM would orphan that server's process group.
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            raise KeyboardInterrupt(f"diagnostic interrupted by signal {signum}")
        try:
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, interrupted)
            try:
                worker(args)
            except BaseException as error:
                # Early preparation used to omit MODEL_DONE entirely. Keep an
                # explicit failed report even when no service was ever created.
                if not (args.output / "report.json").exists():
                    record = dict(status="failed", stage="preparation", service_started=False,
                                  error=f"{type(error).__name__}: {error}", model_accuracy="not_measured")
                    save(args.output / "report.json", record)
                    print("MODEL_DONE", json.dumps({**record, "report": str(args.output / "report.json")}), flush=True)
                raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return 0
    args.output = (args.output or args.shared_dir / ("oscar-model-regression-" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from tools.phase import run_phase
    command = [sys.executable, str(Path(__file__).resolve()), "--repo", str(args.repo),
               "--shared-dir", str(args.shared_dir), "--output", str(args.output), "--worker"]
    if args.historical_window:
        command.append("--historical-window")
    result = run_phase("model_regression", command, cwd=args.repo, log_dir=args.output,
        timeout=10800, env=dict(os.environ, PYTHONUNBUFFERED="1"), grace=180)
    print("MODEL_RUN", json.dumps(dict(returncode=result.returncode, timed_out=result.timed_out,
        cleanup_complete=result.cleanup_complete, output=str(args.output), log=str(result.log))), flush=True)
    return 0 if result.returncode == 0 and result.cleanup_complete and not result.timed_out else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
