"""Archive #180: CPU inspection of retained six-arm HTTP evidence.

No services, PT writes, or model inference. Original route/status
receipts remain separately reported; HTTP agreement does not recertify them.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from tools import probe_model_regression as probe

ARMS = dict(native_first=None, native_repeat=None, old_first=probe.OLD,
            old_repeat=probe.OLD, new_first=probe.NEW, new_repeat=probe.NEW)


def matched_points(records):
    """Two observations per arm, descriptive ranges, not confidence bounds."""
    if set(records) != set(ARMS):
        raise ValueError("matched points require all six arms")
    if len({r["prompt_sha256"] for r in records.values()}) != 1:
        raise ValueError("matched point input mismatch")
    points = []
    for step, tokens in enumerate(zip(*(r["tokens"] for r in records.values()))):
        if len(set(tokens)) != 1:
            break  # Subsequent scores condition on different generated prefixes.
        values = {k: r["logprobs"][step] for k, r in records.items()}
        pairs = {side: [values[side + suffix] for suffix in ("_first", "_repeat")]
                 for side in ("native", "old", "new")}
        old, new = pairs["old"], pairs["new"]
        gap = max(min(old) - max(new), min(new) - max(old), 0.)
        points.append(dict(step=step, token=tokens[0], chosen_logprobs=values,
            restart_abs={s: abs(v[0] - v[1]) for s, v in pairs.items()},
            pt_first=new[0] - old[0], pt_repeat=new[1] - old[1],
            pt_mean=(sum(new) - sum(old))/2, observed_range_gap=gap,
            pt_probability_mean=(sum(math.exp(v) for v in new) - sum(math.exp(v) for v in old))/2))
    return points


def inspect(shared, output):
    protected, runs, skipped = {}, [], []
    def read(path):
        raw = path.read_bytes()
        protected[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for path in sorted(shared.glob("oscar-accuracy-diagnosis-*/model-controls.json")):
        try:
            report = read(path)
            if not any(a.get("responses") for a in report.get("arms", [])):
                skipped.append(dict(report=str(path), original_status=report.get("status"), reason="no saved responses"))
                continue
            row = dict(report=str(path), original_status=report.get("status"), devices=report.get("devices"),
                       build=report.get("artifact_signature"), model=report.get("config", {}).get("model"),
                       service_revision=report.get("service_checkout", {}).get("revision"), arms=[], points={},
                       rejected_prompts=report.get("rejected_prompts", []))
            runs.append(row)
            prompts = read(path.parent / "prompt-token-ids.json")
            for key, ids in prompts.items():
                if (not isinstance(ids, list) or not all(type(i) is int and i >= 0 for i in ids)
                        or report["prompts"][key] != dict(tokens=len(ids), sha256=probe.digest(ids))):
                    raise ValueError("saved prompt identity differs: " + key)
            verified = {}
            seen = set()
            for arm in report["arms"]:
                name = arm["name"]
                evidence = dict(name=name, original_status=arm.get("status"), verified_responses=0,
                    matrix_sha256=arm.get("matrix_sha256"), saved_route_status=arm.get("route_evidence", {}).get("status"),
                    saved_cleanup=arm.get("server", {}).get("cleanup_complete"),
                    saved_release=arm.get("release", {}).get("status"))
                row["arms"].append(evidence)
                try:
                    if (name not in ARMS or name in seen or arm.get("matrix_sha256") != ARMS[name]
                            or arm.get("native") is not (ARMS[name] is None)):
                        raise ValueError("saved arm/PT assignment differs")
                    seen.add(name)
                    responses = {}
                    allowed = {f"{mode}_{case}": ids for case, ids in prompts.items()
                               for mode in ("serial_a", "serial_b", "mixed")}
                    for key, record in arm.get("responses", {}).items():
                        if key not in allowed:
                            raise ValueError("unexpected request key: " + key)
                        matches = sorted((path.parent / name / "requests").glob(key + "-*"))
                        if len(matches) != 1:
                            raise ValueError("missing/ambiguous raw HTTP evidence: " + key)
                        request, response = (read(matches[0] / f) for f in ("request.json", "response.json"))
                        ids = allowed[key]
                        if request["payload"] != probe.payload(report["config"], ids) or response.get("status") != "passed":
                            raise ValueError("raw HTTP contract differs: " + key)
                        actual = probe.response_record(response["body"], ids)
                        if actual != record:
                            raise ValueError("saved record differs from raw HTTP: " + key)
                        responses[key] = actual
                    evidence["verified_responses"] = len(responses)
                    # A partial arm is still described above, but does not
                    # silently become a completed control in paired statistics.
                    if arm.get("status") == "completed":
                        if set(responses) != set(allowed):
                            raise ValueError("completed arm is missing requests")
                        verified[name] = responses
                except (OSError, ValueError, KeyError, TypeError) as error:
                    evidence["inspection_error"] = f"{type(error).__name__}: {error}"
            if set(verified) == set(ARMS):
                for key in sorted(verified["old_first"]):
                    row["points"][key] = matched_points({n: r[key] for n, r in verified.items()})
        except (OSError, ValueError, KeyError, TypeError) as error:
            skipped.append(dict(report=str(path), reason=f"{type(error).__name__}: {error}"))
    unchanged = all(probe.sha(Path(p)) == value for p, value in protected.items())
    if not unchanged:
        raise ValueError("saved inputs changed during inspection")
    full = dict(runs=runs, skipped=skipped, input_sha256=protected, inputs_unchanged=unchanged,
                scope="verified saved HTTP observations; route/cleanup receipts reported, not re-executed",
                statistics="two observations per arm; range separation is descriptive, not significance or model accuracy")
    probe.save(output / "saved-controls.json", full)
    summaries = []
    for row in runs:
        points = [dict(request=k, **p) for k, ps in row["points"].items() for p in ps]
        summaries.append(dict(run=Path(row["report"]).parent.name, devices=row["devices"],
            original_status=row["original_status"], service_revision=row["service_revision"], arms=row["arms"],
            matched_requests=len(row["points"]), matched_steps=len(points),
            rejected_prompt_reasons=dict(Counter(p.get("reason", "missing reason") for p in row["rejected_prompts"])),
            rejection_examples=row["rejected_prompts"][:2],
            worst_matched_points=sorted(points, key=lambda p: (-p["observed_range_gap"], -abs(p["pt_mean"])))[:3]))
    return dict(status="completed" if runs and all(r["points"] for r in runs) and
                not any("inspection_error" in a for r in runs for a in r["arms"]) and
                not any(r["reason"] != "no saved responses" for r in skipped) else "partial",
                runs=summaries[-4:], runs_total=len(summaries),
                skipped_without_responses=sum(r["reason"] == "no saved responses" for r in skipped),
                inspection_errors=[r for r in skipped if r["reason"] != "no saved responses"][:3],
                inputs_unchanged=True, model_accuracy="not_measured", report=str(output / "saved-controls.json"))


def prompt_shape(value, depth=0):
    """Structure only; do not print full benchmark questions into the terminal."""
    if isinstance(value, str):
        return dict(type="str", chars=len(value))
    if depth >= 4:
        return dict(type=type(value).__name__)
    if isinstance(value, list):
        return dict(type="list", length=len(value), first=[prompt_shape(v, depth+1) for v in value[:2]])
    if isinstance(value, dict):
        return dict(type="dict", fields={str(k): (v if k == "role" and isinstance(v, str) and len(v) < 40
                                                 else prompt_shape(v, depth+1)) for k, v in value.items()})
    return dict(type=type(value).__name__)


def audit_prompts(cases, shared, output):
    from tools.accuracy_diagnosis import prompt_messages
    shapes, rows, messages = {}, [], {}
    for key, case in sorted(cases.items()):
        shape = prompt_shape(case["prompt"])
        shapes.setdefault(probe.digest(shape), shape)
        row = dict(prompt_sha256=key, shape=shape)
        rows.append(row)
        try:
            messages[key] = prompt_messages(case["prompt"])
            row["adaptation"] = "accepted"
        except (ValueError, TypeError, KeyError) as error:
            row["adaptation"] = str(error)
    tokenization = dict(status="not_run")
    if messages:
        try:
            models = set()
            for path in shared.glob("oscar-accuracy-diagnosis-*/model-controls.json"):
                model = json.loads(path.read_text()).get("config", {}).get("model")
                if isinstance(model, str) and Path(model).is_dir():
                    models.add(str(Path(model).resolve()))
            if len(models) != 1:
                raise ValueError("no unique locally retained model tokenizer directory")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(next(iter(models)), local_files_only=True, trust_remote_code=False)
            for row in rows:
                key = row["prompt_sha256"]
                if key not in messages:
                    continue
                try:
                    # Compare the previous default and the explicit ID contract
                    # without launching a model or changing retained input files.
                    default = tokenizer.apply_chat_template(messages[key], tokenize=True, add_generation_prompt=True)
                    ids = tokenizer.apply_chat_template(messages[key], tokenize=True, add_generation_prompt=True, return_dict=False)
                    row["default_return_type"] = type(default).__name__
                    if not isinstance(ids, list) or not all(type(n) is int and n >= 0 for n in ids):
                        raise ValueError("explicit return_dict=False did not produce IDs")
                    row.update(tokens=len(ids), token_sha256=probe.digest(ids), eligible=1024 <= len(ids) <= 32768)
                except (ValueError, TypeError, KeyError) as error:
                    row["tokenization_error"] = str(error)
            tokenization = dict(status="completed", model=next(iter(models)), model_forward_executed=False,
                                adaptation="current local chat template, not historical wire tokenization")
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            tokenization = dict(status="unavailable", error=f"{type(error).__name__}: {error}")
    probe.save(output / "prompt-audit.json", dict(rows=rows, tokenization=tokenization))
    return dict(status="completed" if cases else "partial", cases=len(cases),
                adaptation_counts=dict(Counter(r["adaptation"] for r in rows)), shape_examples=list(shapes.values())[:2],
                tokenization=tokenization, default_return_types=dict(Counter(r["default_return_type"] for r in rows if "default_return_type" in r)),
                eligible=sum(r.get("eligible", False) for r in rows),
                tokenization_errors=dict(Counter(r["tokenization_error"] for r in rows if "tokenization_error" in r).most_common(3)),
                report=str(output / "prompt-audit.json"))
