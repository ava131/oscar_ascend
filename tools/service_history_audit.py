"""Archive #175/#180/#181/#182: hash-bound historical output behavior, CPU only.

The original collector and scorer remain unchanged. This versioned receipt
records syntax and stored metadata, never a replacement accuracy or inferred
thinking switch. JSONL is framed by LF bytes, including Unicode separators.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import uuid

from tools import collect_benchmark_regression as collector
from tools import service_output_audit as output_audit
from tools.probe_model_regression import digest, save, sha


SCHEMA = "oscar_historical_output_behavior_v1"
MAX_FILE_BYTES = 256 * 1024 * 1024


def _read(path, protected, expected=None, *, json_lines=False):
    path = Path(path).resolve(strict=True)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("historical evidence exceeds read bound: " + str(path))
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError("historical input hash mismatch: " + str(path))
    protected[str(path)] = actual
    def parse(data, physical_record=None):
        try:
            return json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            location = "" if physical_record is None else f" physical record {physical_record}"
            raise ValueError(f"invalid historical JSON evidence {path}{location}: {error}") from error
    if json_lines:
        return [parse(line, number) for number, line in enumerate(raw.split(b"\n"), 1)
                if line.strip(b" \t\r")]
    return parse(raw)


def separate_reasoning_fields(row, pred_key):
    """Inspect recorded response fields only, without searching user prompts."""
    fields = []

    def inspect(value, path, depth=0):
        if depth > 5:
            raise ValueError("response nesting exceeds reasoning-field audit bound")
        if isinstance(value, list) and len(value) == 1:
            inspect(value[0], path + "[0]", depth + 1)
        if not isinstance(value, dict):
            return
        for key in ("reasoning_content", "reasoning"):
            if key in value:
                text = value[key]
                fields.append(dict(path=path + "." + key,
                    status="null" if text is None else "nonempty" if isinstance(text, str) and text.strip()
                        else "empty" if isinstance(text, str) else "unsupported_type",
                    chars=len(text) if isinstance(text, str) else None,
                    sha256=collector.digest(text)))
        choices = value.get("choices")
        if isinstance(choices, list):
            for index, choice in enumerate(choices):
                if index >= 8:
                    raise ValueError("too many response choices for reasoning-field audit")
                inspect(choice, f"{path}.choices[{index}]", depth + 1)
        for key in ("message", "delta"):
            if key in value:
                inspect(value[key], path + "." + key, depth + 1)

    inspect({key: row[key] for key in ("reasoning_content", "reasoning") if key in row}, "record")
    inspect(row[pred_key], "record." + pred_key)
    return fields


def _observations(path, expected_sha, history, protected, normalized_expected=None):
    values = _read(path, protected, expected_sha, json_lines=path.suffix == ".jsonl")
    records = list(collector.records(values))
    normalized = [collector.normalize(*record) for record in records]
    if normalized_expected is not None and normalized != normalized_expected:
        raise ValueError("raw prediction normalization differs from collection: " + str(path))
    keys = [row["prompt_sha256"] for row in normalized]
    if len(keys) != 127 or len(set(keys)) != 127 or set(keys) != set(history["cases"]):
        raise ValueError("historical behavior audit requires the same 127 unique questions")
    result = []
    for (_, row, pred_key), norm in zip(records, normalized):
        key = norm["prompt_sha256"]
        gold = row.get("gold")
        if isinstance(gold, list) and len(gold) == 1:
            gold = gold[0]
        if gold != history["cases"][key]["gold"]:
            raise ValueError("historical prediction gold differs from retained question")
        text = collector.response_text(row[pred_key])
        observation = output_audit.observe(text, norm, cap=1024)
        observation["separate_reasoning_fields"] = separate_reasoning_fields(row, pred_key)
        result.append(observation)
    # Detect concurrent changes even when only a short CPU audit is requested.
    if sha(path) != expected_sha:
        raise ValueError("historical prediction changed during audit: " + str(path))
    return result


def _historical_sources(shared, history, protected):
    scored = {}
    for path, expected in history["sources"].items():
        value = _read(path, protected, expected)
        for row in value["runs"]:
            if row.get("status") == "reproduced":
                key = row["run"]
                fingerprint = (row["prediction_sha256"], row["source_profile"])
                if key in scored and scored[key] != fingerprint:
                    raise ValueError("conflicting original score receipts: " + key)
                scored[key] = fingerprint
    runs = {}
    for path in sorted(shared.glob("oscar-benchmark-evidence-*.json")):
        value = _read(path, protected)
        if value.get("schema") != 1 or value.get("plan_sha256") != collector.PLAN:
            continue
        for row in value.get("runs", []):
            if row["run"] not in scored:
                continue
            bundle = collector.digest([(f["path"], f["sha256"]) for f in row["files"]])
            if bundle != row["bundle_sha256"]:
                raise ValueError("historical collection bundle hash mismatch")
            selected = collector.select_predictions(row)
            if selected is None or (selected["sha256"], history["profile_id"]) != scored[row["run"]]:
                raise ValueError("historical raw selection differs from original scoring receipt")
            key = row["run"]
            candidate = dict(path=str(Path(row["folder"]) / selected["path"]),
                             sha256=selected["sha256"], normalized=selected["records"])
            runs.setdefault(key, {})[digest(candidate)] = candidate
    expected = {}
    for side, names in collector.RUNS.items():
        for name in names:
            if name not in scored or name not in runs:
                raise ValueError("missing original historical source identity: " + name)
            variants = list(runs[name].values())
            if len({row["sha256"] for row in variants}) != 1:
                raise ValueError("conflicting original raw sources: " + name)
            expected[name] = dict(cohort=side, prediction_sha256=scored[name][0], candidates=variants)
    return expected


def _latest_sources(report_path, history, protected):
    report_path = Path(report_path).resolve(strict=True)
    report = _read(report_path, protected)
    plan = _read(report_path.parent / "plan.json", protected)
    if (report.get("status") != "completed" or report.get("planned_runs") != 10
            or len(report.get("runs", [])) != 10 or report.get("questions_per_run") != 127
            or report.get("max_out_len") != 1024 or plan.get("max_out_len") != 1024):
        raise ValueError("latest behavior cohort requires completed 10 x 127 / 1024 evidence")
    for field in ("client_config_sha256", "question_set_sha256"):
        if report.get(field) != plan.get(field):
            raise ValueError("latest report/plan identity mismatch: " + field)
    if {key: plan["profile"][key] for key in history["profile"]} != history["profile"]:
        raise ValueError("latest original scoring profile differs")
    expected, seen = {}, set()
    for index, row in enumerate(report["runs"], 1):
        path = Path(row["prediction"])
        if not path.is_file():
            indices = [i for i, value in enumerate(path.parts) if value == report_path.parent.name]
            if len(indices) == 1:
                candidate = (report_path.parent / Path(*path.parts[indices[0] + 1:])).resolve()
                if not candidate.is_relative_to(report_path.parent):
                    raise ValueError("latest prediction escapes selected rerun")
                path = candidate
        if str(path) in seen:
            raise ValueError("duplicate latest prediction path")
        seen.add(str(path))
        expected["latest:" + str(index)] = dict(cohort="latest", prediction_sha256=row["prediction_sha256"],
            candidates=[dict(path=str(path), sha256=row["prediction_sha256"])])
    return expected, dict(report_sha256=protected[str(report_path)],
        question_set_sha256=report["question_set_sha256"], client_config_sha256=report["client_config_sha256"])


def _summary(rows):
    summary = output_audit.summarize(rows)
    fields = [field for row in rows for field in row["separate_reasoning_fields"]]
    summary["separate_reasoning"] = dict(records_with_field=sum(bool(row["separate_reasoning_fields"]) for row in rows),
        records_with_nonempty_field=sum(any(f["status"] == "nonempty" for f in row["separate_reasoning_fields"]) for row in rows),
        field_states=dict(Counter(field["status"] for field in fields)))
    summary["thinking_mode"] = "not_established_from_saved_output"
    summary["scope"] = "saved output behavior and recorded termination only; no rescoring, retokenization, wire-setting proof or accuracy acceptance"
    return summary


def audit_history(shared, history, latest_report_path, output_dir):
    """Return report/protected hashes; merge fresh, versioned behavior receipts.

    Each visible raw file is checked again before receipt reuse. A stale good
    receipt cannot conceal a changed local input. A missing mount is reported
    separately and may use matching evidence produced in the other container.
    """
    shared, output_dir = Path(shared), Path(output_dir)
    protected = {}
    expected = _historical_sources(shared, history, protected)
    latest, latest_identity = _latest_sources(latest_report_path, history, protected)
    expected.update(latest)
    implementation = {Path(__file__).name: sha(__file__), "service_output_audit.py": sha(output_audit.__file__)}
    contract = dict(schema=SCHEMA, implementation=implementation, profile_id=history["profile_id"],
        question_set=sorted(history["cases"]), latest=latest_identity,
        predictions={key: {k: row[k] for k in ("cohort", "prediction_sha256")} for key, row in expected.items()})
    identity = digest(contract)
    local, unavailable = {}, []
    for key, spec in expected.items():
        visible = [row for row in spec["candidates"] if Path(row["path"]).is_file()]
        if not visible:
            unavailable.append(key)
            continue
        observations = None
        for candidate in visible:
            current = _observations(Path(candidate["path"]), spec["prediction_sha256"], history,
                                    protected, candidate.get("normalized"))
            if observations is not None and current != observations:
                raise ValueError("same prediction identity has conflicting output observations")
            observations = current
        local[key] = dict(cohort=spec["cohort"], prediction_sha256=spec["prediction_sha256"], observations=observations)
    receipt = dict(schema=SCHEMA, identity=identity, contract=contract, runs=local)
    receipt["payload_sha256"] = digest(receipt)
    destination = shared / ("oscar-output-behavior-" + uuid.uuid4().hex + ".json")
    save(destination, receipt)
    merged, sources, ignored = {}, {}, 0
    for path in sorted(shared.glob("oscar-output-behavior-*.json")):
        value = _read(path, protected)
        if value.get("schema") != SCHEMA or value.get("identity") != identity:
            ignored += 1
            continue
        payload = {k: v for k, v in value.items() if k != "payload_sha256"}
        if (digest(payload) != value.get("payload_sha256") or value.get("contract") != contract
                or digest(value["contract"]) != value["identity"]):
            raise ValueError("historical behavior receipt content hash mismatch: " + str(path))
        for key, row in value["runs"].items():
            spec = expected.get(key)
            if (spec is None or row.get("cohort") != spec["cohort"]
                    or row.get("prediction_sha256") != spec["prediction_sha256"]
                    or len(row.get("observations", [])) != 127):
                raise ValueError("historical behavior receipt source identity mismatch")
            keys = [r["example"]["prompt_sha256"] for r in row["observations"]]
            if len(set(keys)) != 127 or set(keys) != set(history["cases"]):
                raise ValueError("historical behavior receipt question identities differ")
            if key in merged and merged[key] != row:
                raise ValueError("conflicting historical behavior receipts: " + key)
            merged[key] = row
        sources[str(path)] = protected[str(path)]
    cohorts = {}
    for side in ("old", "new", "latest"):
        rows = [r for r in merged.values() if r["cohort"] == side]
        cohorts[side] = dict(runs=len(rows), **_summary([o for r in rows for o in r["observations"]]))
    for path, expected_sha in protected.items():
        if sha(path) != expected_sha:
            raise ValueError("historical audit input changed: " + path)
    missing = sorted(set(expected) - set(merged))
    report = dict(status="completed", comparison_status="partial" if missing else "completed",
        identity=identity, cohorts=cohorts, local_verified_runs=len(local), namespace_missing=unavailable,
        missing_runs=missing, inputs_unchanged=True, receipt=str(destination), sources=sources,
        ignored_receipts=ignored, original_scores="unchanged; not recalculated by behavior audit",
        scope="CPU only; OLD/NEW/latest cohorts separate, no mode inferred from absent markers; no model run or quality acceptance")
    output_dir.mkdir(parents=True, exist_ok=True)
    report["report"] = str(output_dir / "historical-output-audit.json")
    save(Path(report["report"]), dict(**report, runs=merged))
    compact = dict(report)
    compact["cohorts"] = {side: {key: row[key] for key in (
        "runs", "n", "finish_reasons", "token_count_vs_cap", "recorded_token_count_coverage",
        "marker_counts", "output_forms", "reasoning_marker_states", "empty_think_tags",
        "nonempty_region_before_end", "separate_reasoning", "thinking_mode")}
        for side, row in cohorts.items()}
    compact.pop("sources")
    return dict(report=compact, protected=protected)
