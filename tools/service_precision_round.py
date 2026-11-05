"""Archive #175/#180/#181/#182: one opt-in service diagnostic round, not a benchmark.

Preserves saved install_serve argv; six sequential services compare native and
authenticated OLD/NEW PTs with restart controls. Selected saved continuations
are tokenized once and forced identically for a bounded diagnostic prefix.
No production files, installed native sources, PT constants or scorer change.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback
import uuid

from tools import probe_model_regression as probe
from tools import accuracy_question_controls as questions
from tools import accuracy_saved_benchmark as scorer
from tools import collect_benchmark_regression as collector
from tools.phase import atomic_json
from tools.service_trace_identity import discover_service_config, execution_config, source_revision_evidence

ROOT = Path(__file__).resolve().parents[1]
ARMS = (("native_a", None), ("old_a", probe.OLD), ("new_a", probe.NEW),
        ("new_b", probe.NEW), ("old_b", probe.OLD), ("native_b", None))
STEPS = [0, 1, 7, 15, 31, 63, 127]
LAYERS = [0, 3, 4, 7, 8, 15, 23, 31, 35, 47, 55, 63]


class EvidenceJSONError(ValueError):
    """A malformed source stays an error, with its file/record identity."""

    def __init__(self, path, error, record=None):
        self.context = dict(path=str(path), format="JSONL" if record is not None else "JSON",
            record=record, line=getattr(error, "lineno", None), column=getattr(error, "colno", None),
            offset=getattr(error, "pos", getattr(error, "start", None)),
            reason=getattr(error, "msg", str(error)))
        location = f"{path}" + (f" JSONL physical record {record}" if record is not None else " JSON")
        super().__init__(f"{location}: {error}")


def parse_evidence_json(raw, path, json_lines=False):
    """Frame JSONL on LF bytes, preserving Unicode separators inside strings.

    JSON whitespace permits a trailing CR, so CRLF files need no rewriting.
    str.splitlines() also splits U+0085/U+2028/U+2029, which are legal string
    contents. Do not strip or repair those input characters or relax parsing.
    """
    def parse(record_bytes, number=None):
        try:
            return json.loads(record_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise EvidenceJSONError(path, error, number) from error
    if json_lines:
        return [parse(line, number) for number, line in enumerate(raw.split(b"\n"), 1)
                if line.strip(b" \t\r")]
    return parse(raw)


def read_json(path, protected):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    protected[str(path)] = hashlib.sha256(raw).hexdigest()
    return parse_evidence_json(raw, path)


def checkpoint(report, output, phase):
    report["phase"] = phase
    atomic_json(output / "report.json", report)
    print("SERVICE_CHECK_PHASE " + phase, flush=True)


def verify(protected):
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(protected)))) as pool:
        actual = list(pool.map(probe.sha, protected))
    if any(value != protected[path] for path, value in zip(protected, actual)):
        raise ValueError("protected input changed; later services withheld")


def record_failure(target, error, stage):
    """Keep the first failure; missing downstream evidence must not replace it."""
    message = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    target.setdefault("error", message)
    target.setdefault("failed_stage", stage)
    target.setdefault("errors", []).append(dict(stage=stage, error=message))
    target["status"] = "failed"


def phase_control(path, phase, epoch):
    atomic_json(path, dict(phase=phase, epoch=epoch))


def current_controls(server, arm, cases, config, client_plan, client_evidence, phase_path, numerical=True):
    """Ordinary AISBench transport first; instrumentation enabled only afterwards."""
    from tools.service_client_wire import run_client_controls
    from tools.service_probe import request_with_deadline
    stages = arm.setdefault("stages", {})
    stages["ordinary"] = dict(status="running")
    phase_control(phase_path, "ordinary", 0)
    try:
        result = run_client_controls(client_plan, cases, config, Path(arm["directory"]))
        arm["client_controls"] = result
        stages["ordinary"] = dict(status=result.get("status", "failed"), report=result.get("report"))
        if result.get("status") != "completed":
            raise RuntimeError("ordinary AISBench controls incomplete; see client-controls report")
    except Exception as error:
        stages["ordinary"].update(status="failed", error=str(error))
        stages["numerical"] = dict(status="blocked", reason="ordinary controls failed")
        record_failure(arm, error, "ordinary")
        raise
    if not numerical:
        stages["numerical"] = dict(status="blocked", reason="prior numerical capture failed; ordinary evidence retained")
        return
    phase_control(phase_path, "numerical", 1)
    stages["numerical"] = dict(status="running")
    try:
        for case in cases:
            body = request_with_deadline(server, request_payload(config, case, client_evidence),
                label=case["case"], timeout=config.get("phase_timeout_seconds", 1800), quiet=True)
            if body.get("error") or len(body.get("choices", [])) != 1:
                raise ValueError("diagnostic HTTP response failed")
            usage, choice = body.get("usage", {}), body["choices"][0]
            tokens = usage.get("completion_tokens")
            if (usage.get("prompt_tokens") != len(case["prompt_token_ids"])
                    or type(tokens) is not int or not 0 < tokens <= 1024
                    or choice.get("finish_reason") not in {"length", "stop"}):
                raise ValueError("diagnostic response token/termination contract differs")
            arm["responses"][case["case"]] = dict(completion_tokens=tokens,
                finish_reason=choice["finish_reason"], scope="forced-prefix diagnostic, not benchmark evidence")
        stages["numerical"] = dict(status="responses_completed", scope="worker capture coverage checked separately")
    except Exception as error:
        stages["numerical"] = dict(status="failed", error=str(error))
        record_failure(arm, error, "numerical")
        raise


def ordinary_bindings(values, controls, expected_ranks):
    """Require every rank to have observed the same unforced request set."""
    ids = {r: set(v.get("metadata", {}).get("ordinary_request_ids", [])) for r, v in values.items()}
    count = controls.get("forwarded_requests")
    valid = (type(count) is int and count > 0 and set(ids) == {str(i) for i in range(expected_ranks)}
             and all(len(x) == count for x in ids.values())
             and len({tuple(sorted(x)) for x in ids.values()}) == 1)
    return dict(status="passed" if valid else "failed", expected_requests=count,
        observed_counts={r: len(x) for r, x in ids.items()},
        request_set_sha256={r: probe.digest(sorted(x)) for r, x in ids.items()},
        scope="phase-gated unforced worker request counts and cross-rank identities; HTTP evidence saved separately")


def rendered_suffixes(controls, tokenizer):
    """Decode only server-returned token suffixes, never re-render as evidence."""
    rows = []
    for mode, result in controls.get("modes", {}).items():
        for request in result.get("requests", []):
            render = request.get("render") or {}
            row = dict(mode=mode, request_sha256=request.get("request_sha256"),
                status=render.get("status", "unavailable"), fields=[])
            rows.append(row)
            for field in render.get("fields", []):
                item = dict(field)
                if field.get("kind") == "tokens":
                    try:
                        suffix = tokenizer.decode(field["tail"], skip_special_tokens=False)
                        item.update(decoded_suffix=suffix, ends_with_open_think=suffix.rstrip().endswith("<think>"),
                            ends_with_empty_think=bool(re.search(r"<think>\s*</think>\s*$", suffix)),
                            decoding_scope="server-rendered token suffix, decoded by the recorded local model tokenizer")
                    except Exception as error:
                        item["decoding_error"] = str(error)
                row["fields"].append(item)
    return rows


def remap_prediction(path, report_dir):
    """Accept a shared mount rename only below this exact unique rerun name."""
    path = Path(path)
    if path.is_file():
        return path.resolve()
    indices = [i for i, value in enumerate(path.parts) if value == report_dir.name]
    if len(indices) != 1:
        raise ValueError("saved prediction unavailable: " + str(path))
    candidate = (report_dir / Path(*path.parts[indices[0]+1:])).resolve(strict=True)
    if not candidate.is_relative_to(report_dir):
        raise ValueError("prediction escapes selected rerun")
    return candidate


def benchmark_evidence(report_path, history):
    """Use original scores and saved text, never the alternative scorer."""
    from tools.service_output_audit import observe, summarize
    protected = {}
    report_path = Path(report_path).resolve(strict=True)
    report = read_json(report_path, protected)
    plan = read_json(report_path.parent / "plan.json", protected)
    if (report.get("status") != "completed" or report.get("planned_runs") != 10
            or len(report.get("runs", [])) != 10 or report.get("max_out_len") != 1024
            or plan.get("max_out_len") != 1024 or report.get("questions_per_run") != 127):
        raise ValueError("requires completed original ten-run / 127-question / 1024 evidence")
    if any(report.get(k) != plan.get(k) for k in ("client_config_sha256", "question_set_sha256")):
        raise ValueError("rerun report and plan identities differ")
    if {k: plan["profile"][k] for k in questions.PROFILE_FIELDS} != history["profile"]:
        raise ValueError("original scoring profile differs from historical comparison")
    counts, texts, seen_rounds, output_rows = Counter(), {}, set(), []
    for row in report["runs"]:
        path = remap_prediction(row["prediction"], report_path.parent)
        raw = path.read_bytes()
        if path in seen_rounds or hashlib.sha256(raw).hexdigest() != row["prediction_sha256"]:
            raise ValueError("duplicate or changed benchmark predictions")
        seen_rounds.add(path)
        protected[str(path)] = row["prediction_sha256"]
        values = parse_evidence_json(raw, path, json_lines=path.suffix == ".jsonl")
        rows, seen, correct = list(collector.records(values)), set(), 0
        if len(rows) != 127:
            raise ValueError("selected rerun has missing raw responses")
        for record in rows:
            normalized = collector.normalize(*record)
            key = normalized["prompt_sha256"]
            if key in seen or key not in history["cases"]:
                raise ValueError("duplicate or unknown question in rerun")
            seen.add(key)
            source, field = record[1:]
            text = collector.response_text(source[field])
            gold = source.get("gold")
            if isinstance(gold, list) and len(gold) == 1:
                gold = gold[0]
            if gold != history["cases"][key]["gold"] or not isinstance(text, str):
                raise ValueError("raw answer/gold missing or inconsistent")
            output_rows.append(observe(text, normalized, cap=1024))
            value = int(scorer.extract(text, plan["profile"])["answer"] == gold)
            counts[key] += value
            correct += value
            # Deterministic source text across containers and execution orders.
            if text:
                candidate = (probe.digest(text), text)
                if key not in texts or (-len(text), candidate[0]) < (-len(texts[key][1]), texts[key][0]):
                    texts[key] = candidate
        if abs(100*correct/127 - row["original_metrics"]["accuracy"]) > 1e-6:
            raise ValueError("original AISBench score does not reproduce")
    return dict(plan=plan, report=str(report_path), counts=dict(counts), texts=texts,
                protected=protected, endpoint=report.get("endpoint"), output_audit=summarize(output_rows))


def prepare_cases(tokenizer, history, evidence, config):
    from tools.accuracy_diagnosis import prompt_messages
    from tools.service_output_audit import thinking_setting
    thinking = thinking_setting(evidence.get("plan", {}))["enable_thinking"]
    template_options = {} if thinking is None else {"enable_thinking": thinking}
    old = {r["prompt_sha256"]: r["old"] for r in history["changes"]}
    ranked = [dict(key=k, old=old[k], new=v, change=v-old[k]) for k, v in evidence["counts"].items()]
    pools = [("drop", 2, sorted((r for r in ranked if r["change"] < 0), key=lambda r: (r["change"], r["key"]))),
             ("gain", 1, sorted((r for r in ranked if r["change"] > 0), key=lambda r: (-r["change"], r["key"]))),
             ("stable", 1, sorted((r for r in ranked if r["change"] == 0), key=lambda r: (-r["old"], r["key"])))]
    cases, rejected = [], []
    for category, count, rows in pools:
        selected = 0
        for row in rows:
            key = row["key"]
            try:
                prompt = tokenizer.apply_chat_template(prompt_messages(history["cases"][key]["prompt"]),
                    tokenize=True, add_generation_prompt=True, return_dict=False, **template_options)
                text_sha, text = evidence["texts"][key]
                prefix = tokenizer.encode(text, add_special_tokens=False)[:128]
                if (not isinstance(prompt, list) or not prompt or not isinstance(prefix, list) or not prefix
                        or any(type(i) is not int or i < 0 for i in prompt + prefix)):
                    raise ValueError("tokenizer did not return valid raw IDs")
                if len(prompt) + 1024 > config["max_model_len"]:
                    raise ValueError("does not fit unchanged model context; not truncated")
                if tokenizer.eos_token_id in prefix:
                    raise ValueError("forced continuation contains EOS")
                cases.append(dict(case=category + "_" + key[:16], prompt_token_ids=prompt,
                    forced_token_ids=prefix, gold=history["cases"][key]["gold"], category=category,
                    prompt_sha256=key, source_text_sha256=text_sha, historical_old_correct=row["old"],
                    rerun_correct=row["new"], prefix_scope="retokenized saved text; not historical wire token IDs"))
                selected += 1
                if selected == count:
                    break
            except (KeyError, ValueError, TypeError) as error:
                rejected.append(dict(case=key, category=category, reason=str(error)))
        if selected != count:
            raise ValueError(f"insufficient {category} cases; selection details: {rejected[-3:]}")
    budget = config.get("max_num_batched_tokens")
    if not config.get("use_native_token_budget", True) and type(budget) is int and budget + 4 + 1024 <= config["max_model_len"]:
        seed = tokenizer.encode("A numerical diagnostic checks committed state across prompt chunks. ", add_special_tokens=False)
        if not seed or tokenizer.eos_token_id in seed:
            raise ValueError("invalid synthetic state-control tokens")
        prompt = (seed * ((budget+4)//len(seed)+1))[:budget+4]
        prefix = (seed * (128//len(seed)+1))[:128]
        cases.append(dict(case="synthetic_warm_tail4", category="synthetic_state_control",
            prompt_token_ids=prompt, forced_token_ids=prefix,
            scope="budget+4 input exercises short prefill when scheduled; actual route coverage required"))
    if len({probe.digest(c["prompt_token_ids"]) for c in cases}) != len(cases):
        raise ValueError("diagnostic prompts must be distinct")
    return cases, rejected


def request_payload(config, case, client_plan):
    supported = {"temperature", "top_p", "top_k", "seed", "min_tokens", "ignore_eos", "stop", "stop_token_ids",
                 "repetition_penalty", "presence_penalty", "frequency_penalty"}
    generation = client_plan.get("generation_settings", {})
    unknown = set(generation) - supported - {"max_tokens", "max_new_tokens", "max_out_len", "do_sample", "enable_thinking"}
    from tools.service_output_audit import thinking_setting
    thinking_setting(client_plan)  # Boolean mode was applied when rendering prompt IDs.
    if unknown or generation.get("do_sample") is False:
        raise ValueError("unsupported client generation settings; no guessed adaptation: " + str(sorted(unknown)))
    result = {k: v for k, v in client_plan.get("request_settings", {}).items() if k in supported}
    result.update({k: v for k, v in generation.items() if k in supported})
    result.update(model=config["served_model_name"], prompt=case["prompt_token_ids"],
                  max_tokens=1024, stream=False, add_special_tokens=False)
    return result


def adapt_numerical_client(tokenizer, cases, client_plan, config):
    """Render the actual baseline messages; unsupported options block only capture."""
    supported = {"temperature", "top_p", "top_k", "seed", "min_tokens", "ignore_eos", "stop", "stop_token_ids",
                 "repetition_penalty", "presence_penalty", "frequency_penalty"}
    framing = {"messages", "model", "stream", "stream_options", "max_tokens", "chat_template_kwargs", "n"}
    bodies = client_plan["baseline_bodies_by_case"]
    adapted, sampling = deepcopy(cases), None
    for case in adapted:
        if case["category"] == "synthetic_state_control":
            continue
        body = bodies[case["case"]]
        unknown = set(body) - supported - framing
        if unknown or body.get("max_tokens") != 1024 or body.get("n", 1) != 1:
            raise ValueError("baseline options unsupported by numerical completion adapter: " + str(sorted(unknown)))
        settings = {k: v for k, v in body.items() if k in supported}
        if sampling is not None and sampling != settings:
            raise ValueError("selected baseline requests differ in sampling settings")
        sampling = settings
        kwargs = body.get("chat_template_kwargs", {})
        if not isinstance(kwargs, dict) or {"tokenize", "return_dict", "add_generation_prompt"} & set(kwargs):
            raise ValueError("baseline template overrides conflict with diagnostic token identity")
        prompt = tokenizer.apply_chat_template(body["messages"], tokenize=True,
            add_generation_prompt=True, return_dict=False, **kwargs)
        if not isinstance(prompt, list) or not prompt or any(type(t) is not int or t < 0 for t in prompt):
            raise ValueError("baseline template did not return token IDs")
        if len(prompt) + 1024 > config["max_model_len"]:
            raise ValueError("baseline prompt exceeds unchanged model context; not truncated")
        case["prompt_token_ids"] = prompt
        case["numerical_prompt_scope"] = "local template applied to actual baseline client messages/options; server render evidence separate"
    return adapted, dict(generation_settings=sampling or {}, request_settings={})


def injection_directory(output):
    directory = output / "injection"
    directory.mkdir()
    runtime = ROOT / "tools/service_trace_runtime.py"
    # One isolated startup hook. No installed source files are overwritten.
    source = ("import importlib.util, os, sys\n"
              "if os.environ.get('OSCAR_SERVICE_TRACE_PLAN'):\n"
              f"    spec=importlib.util.spec_from_file_location('oscar_service_trace_runtime', {str(runtime)!r})\n"
              "    module=importlib.util.module_from_spec(spec)\n"
              "    sys.modules[spec.name]=module\n"
              "    spec.loader.exec_module(module)\n"
              "    module.install()\n")
    (directory / "sitecustomize.py").write_text(source)
    return directory


def trace_directories(directory):
    results = {}
    for path in directory.rglob("trace.json"):
        value = json.loads(path.read_text())
        ranks = {r["rank"] for r in value.get("records", [])}
        if not ranks and type(value.get("metadata", {}).get("rank")) is int:
            ranks.add(value["metadata"]["rank"])
        if len(ranks) != 1:
            continue
        rank = next(iter(ranks))
        if rank in results:
            raise ValueError("duplicate real collector for TP rank " + str(rank))
        results[rank] = path.parent
    return results


def numerical_summary(result):
    cross = result.get("cross", result)
    changed = cross.get("earliest_observed_changed_layers", [])
    points = result.get("pointwise", [])
    worst = sorted(points, key=lambda r: -r["cross"]["max_abs"])[:2]
    return dict(compared=cross.get("compared", 0), counts=cross.get("counts", {}),
        earliest_changed=changed[:2], changed_groups=len(changed),
        worst_matched_points=worst, scope="bounded sampled records; difference is not a defect verdict")


def comparisons(arms, output):
    from tools.service_trace_compare import compare_with_repeats
    groups = {a["name"]: trace_directories(Path(a["directory"]) / "numerical") for a in arms}
    rows = []
    for left, right in (("native", "old"), ("native", "new"), ("old", "new")):
        names = [left+"_a", right+"_a", left+"_b", right+"_b"]
        ranks = set.intersection(*(set(groups.get(n, {})) for n in names))
        for rank in sorted(ranks):
            paths = [groups[n][rank] for n in names]
            result = compare_with_repeats(paths[0], paths[1], left_repeat=paths[2], right_repeat=paths[3])
            path = output / f"comparison-{left}-{right}-rank{rank}.json"
            atomic_json(path, result)
            rows.append(dict(contrast=left+"_vs_"+right, rank=rank,
                status=result["status"], report=str(path), **numerical_summary(result)))
    return rows


def ordinary_comparisons(arms, peer=None):
    """Describe selected output equality without introducing another scorer."""
    def responses(arm, mode):
        if arm.get("stages", {}).get("ordinary", {}).get("status") != "completed":
            return {}
        if arm.get("route_identity", {}).get("ordinary_bindings", {}).get("status") != "passed":
            return {}
        if arm.get("route_identity", {}).get("status") != "passed":
            return {}
        result = arm.get("client_controls", {}).get("modes", {}).get(mode, {})
        if result.get("status") != "completed":
            return {}
        return {row["case"]: row for row in result.get("client", {}).get("rows", []) if row.get("success") is True}

    def contrast(left, right, left_mode, right_mode):
        lrows, rrows = responses(left, left_mode), responses(right, right_mode)
        keys = sorted(lrows.keys() & rrows.keys())
        pairs = []
        for key in keys:
            a, b = lrows[key], rrows[key]
            if a.get("prompt_sha256") != b.get("prompt_sha256"):
                continue
            pairs.append(dict(case=key,
                prediction_equal=a.get("prediction") == b.get("prediction"),
                postprocessed_equal=a.get("model_postprocessed_text") == b.get("model_postprocessed_text")))
        return dict(left=left["name"], right=right["name"], left_mode=left_mode, right_mode=right_mode,
            compared=len(pairs), status="completed" if len(pairs) == 4 else "partial",
            prediction_changes=sum(not p["prediction_equal"] for p in pairs),
            postprocessed_changes=sum(not p["postprocessed_equal"] for p in pairs), pairs=pairs,
            scope="selected client text equality; no scoring or quality acceptance")

    rows, by_name = [], {a["name"]: a for a in arms}
    if peer is not None:
        for other in peer:
            if other["name"] in by_name:
                if other.get("matrix_sha256") != by_name[other["name"]].get("matrix_sha256"):
                    rows.append(dict(left=other["name"], right=other["name"], status="failed",
                                     compared=0, reason="saved PT arm identity mismatch"))
                    continue
                for mode in ("as_configured", "disabled", "enabled"):
                    rows.append(contrast(other, by_name[other["name"]], mode, mode))
        return rows
    for arm in arms:
        for mode in ("disabled", "enabled"):
            rows.append(contrast(arm, arm, "as_configured", mode))
    for left, right in (("native_a", "old_a"), ("native_a", "new_a"), ("old_a", "new_a"),
                        ("native_a", "native_b"), ("old_a", "old_b"), ("new_a", "new_b")):
        if left in by_name and right in by_name:
            for mode in ("as_configured", "disabled", "enabled"):
                rows.append(contrast(by_name[left], by_name[right], mode, mode))
    return rows


def compact(report):
    rows = []
    for arm in report.get("arms", []):
        rows.append({k: arm[k] for k in ("name", "matrix_sha256", "status", "error", "failed_stage", "stages", "coverage", "route_identity") if k in arm} |
                    dict(cleanup=arm.get("server", {}).get("cleanup_complete"),
                         release=arm.get("release", {}).get("status"),
                         client_controls={k: arm.get("client_controls", {}).get(k) for k in
                             ("status", "report", "forwarded_requests", "by_mode")},
                         natural_output={k: arm.get("natural_output_audit", {}).get(k) for k in
                             ("n", "finish_reasons", "recorded_completion_tokens", "output_forms", "reasoning_marker_states")}))
        rows[-1]["client_controls"]["by_mode"] = {mode: {
            "status": data.get("status"), "finish_reasons": data.get("finish_reasons"),
            "termination": data.get("termination"), "render_statuses": data.get("render_statuses"),
            "first_wire_thinking_controls": (data.get("requests") or [{}])[0].get("thinking_controls"),
            "output_audit": {k: data.get("output_audit", {}).get(k) for k in
                ("n", "token_count_vs_cap", "recorded_completion_tokens", "output_forms", "reasoning_marker_states")}}
            for mode, data in arm.get("client_controls", {}).get("modes", {}).items()}
        for mode, data in rows[-1]["client_controls"]["by_mode"].items():
            suffixes = [r for r in arm.get("server_rendered_suffixes", []) if r["mode"] == mode]
            data["server_prompt_suffixes"] = dict(observed=sum(r["status"] == "observed" for r in suffixes),
                open_think=sum(any(f.get("ends_with_open_think") is True for f in r["fields"]) for r in suffixes),
                empty_think=sum(any(f.get("ends_with_empty_think") is True for f in r["fields"]) for r in suffixes))
    value = {k: deepcopy(report[k]) for k in ("status", "phase", "error", "error_context", "error_traceback", "service_checkout", "devices", "port", "benchmark_endpoint",
        "comparison_identity", "comparisons", "cross_environment", "cross_environment_status", "inputs_unchanged", "report", "output_audit",
        "historical_output_audit", "numerical_circuit_breaker", "withheld_arms", "input_verification", "missing_details") if k in report}
    if "contract_review" in report:
        value["contract_review_report"] = str(Path(report["report"]).with_name("contract-review.json"))
        review = report["contract_review"]
        value["contract_review"] = {k: review.get(k) for k in ("compatible", "incompatible", "invalid")}
        value["contract_review"]["differences"] = [dict(report=r["report"], status=r["status"],
            fields=[d["path"] for d in r.get("differences", [])[:8]]) for r in review.get("reports", [])[-8:]]
    if "ordinary_comparisons" in report:
        value["ordinary_comparisons"] = [{k: v for k, v in r.items() if k not in {"pairs", "scope"}}
                                         for r in report["ordinary_comparisons"]]
    if "cross_environment_ordinary" in report:
        value["cross_environment_ordinary"] = [dict(other_report=row["other_report"],
            comparisons=[{k: v for k, v in r.items() if k not in {"pairs", "scope"}} for r in row["comparisons"]])
            for row in report["cross_environment_ordinary"]]
    if "numerical_preflight" in report:
        value["numerical_preflight"] = report["numerical_preflight"]
    value.update(arms=rows, max_tokens=1024, controlled_prefix_tokens=report.get("trace_budget", 128),
        scope="selected service controls and numerical diagnostic; original benchmark/scorer unchanged; no quality acceptance",
        quality_acceptance="not_measured", performance="not_measured")
    # Never truncate a failure or arrays midway; keep full evidence on disk.
    if len(json.dumps(value)) > 9000:
        value["output_audit"] = {k: v for k, v in value.get("output_audit", {}).items() if k != "examples"}
        value["cross_environment"] = [dict(other_report=r["other_report"], comparisons=len(r.get("comparisons", [])),
            statuses=dict(Counter(c["status"] for c in r.get("comparisons", [])))) for r in report.get("cross_environment", [])]
        for row in value.get("comparisons", []):
            row.pop("worst_matched_points", None)
    if len(json.dumps(value)) > 9000:
        for row in value.get("arms", []):
            row["coverage"] = {k: v for k, v in row.get("coverage", {}).items()
                               if k in {"ranks", "expected_ranks", "trace_statuses"}}
        value["details"] = "Full numerical and coverage records are in report.json."
    # Hard cap includes errors and arbitrarily many previously saved runs.
    # Preserve failure counts; full strings and comparisons stay on disk.
    def bounded(item):
        if isinstance(item, str):
            return item if len(item) <= 700 else item[:650] + " [full value in report.json]"
        if isinstance(item, list):
            return [bounded(v) for v in item[:24]] + ([{"additional_items": len(item)-24}] if len(item) > 24 else [])
        if isinstance(item, dict):
            return {k: bounded(v) for k, v in item.items()}
        return item
    value = bounded(value)
    if len(json.dumps(value, ensure_ascii=True)) > 9000:
        client_counts = []
        for arm in report.get("arms", []):
            modes = {}
            for mode, data in arm.get("client_controls", {}).get("modes", {}).items():
                audit = data.get("output_audit", {})
                finishes = data.get("finish_reasons") or {}
                forms = audit.get("output_forms") or {}
                renders = data.get("render_statuses") or {}
                modes[mode] = dict(status=data.get("status"), n=audit.get("n"),
                    length=finishes.get("length", 0), stop=finishes.get("stop", 0), unknown_finish=finishes.get("unknown", 0),
                    unknown_token_count=(audit.get("token_count_vs_cap") or {}).get("unknown", 0),
                    nonempty_region_before_end=audit.get("nonempty_region_before_end"),
                    required_answer_sentence=forms.get("required_answer_sentence", 0)+forms.get("post_think_required_answer_sentence", 0),
                    render_observed=renders.get("observed", 0),
                    render_missing=sum(count for key, count in renders.items() if key != "observed"))
            client_counts.append(dict(arm=arm["name"], modes=modes))
        contrasts = report.get("ordinary_comparisons", []) + [c for r in report.get("cross_environment_ordinary", []) for c in r["comparisons"]]
        value = dict(status=report.get("status"), phase=report.get("phase"), report=report.get("report"),
            error_traceback=report.get("error_traceback"),
            error=str(report.get("error", ""))[:160], devices=report.get("devices"), port=report.get("port"),
            arms=[{k: (str(r.get(k, ""))[:160] if k == "error" else bounded(r.get(k)))
                   for k in ("name", "status", "error", "cleanup", "release")} for r in rows],
            comparison_status_counts=dict(Counter(r["status"] for r in report.get("comparisons", []))),
            cross_environment_reports=len(report.get("cross_environment", [])),
            inputs_unchanged=report.get("inputs_unchanged"),
            client_mode_counts=bounded(client_counts),
            historical_cohorts={side: {k: row.get(k) for k in ("runs", "n", "recorded_token_count_coverage", "nonempty_region_before_end", "thinking_mode")}
                for side, row in report.get("historical_output_audit", {}).get("cohorts", {}).items()},
            contract_review={k: report.get("contract_review", {}).get(k) for k in ("compatible", "incompatible", "invalid")},
            ordinary_comparisons=dict(contrasts=len(contrasts),
                compared=sum(r.get("compared", 0) for r in contrasts),
                prediction_changes=sum(r.get("prediction_changes", 0) for r in contrasts),
                postprocessed_changes=sum(r.get("postprocessed_changes", 0) for r in contrasts),
                scope="contrast totals overlap; not unique response counts or accuracy"),
            details="Summary reached its size budget; full evidence in report.json.", quality_acceptance="not_measured")
    # Reserve terminal space for the actual worker error and window identity,
    # even when repetitive ordinary-result tables force compact fallback.
    failures = []
    for arm in report.get("arms", [])[:6]:
        grouped = {}
        errors_by_rank = arm.get("coverage", {}).get("errors", {})
        if not isinstance(errors_by_rank, dict):
            errors_by_rank = {"unknown": errors_by_rank}
        for rank, errors in errors_by_rank.items():
            for error in errors:
                grouped.setdefault(str(error), set()).add(str(rank))
        failures.append(dict(arm=arm["name"], worker_errors=[
            dict(error=error[:160], ranks=sorted(ranks)[:8])
            for error, ranks in list(grouped.items())[:2]],
            omitted_error_groups=max(0, len(grouped)-2)))
    value["controlled_prefix_tokens"] = report.get("trace_budget", 128)
    value["max_tokens"] = 1024
    value["worker_failures"] = failures
    value["sink_tokens"] = report.get("comparison_contract", {}).get("config", {}).get("sink_tokens")
    value["window_differences"] = [dict(report=str(row.get("report"))[-180:],
        path=d["path"], left=d.get("left"), right=d.get("right"))
        for row in report.get("contract_review", {}).get("reports", [])[-8:]
        for d in row.get("differences", []) if d.get("path") in {"/config/sink_tokens", "/config/recent_tokens"}]
    return value


def validate_isolated_build(checkout, output, manifest, environment):
    """Hash the actual retained binaries before any costly model starts."""
    from tools.phase import run_phase
    code = ("import sys; sys.path.insert(0,sys.argv[1]); "
            "from oscar_ascend.ops.loader import validate_build_artifacts; "
            "m=validate_build_artifacts(sys.argv[2]); print(m['signature'],flush=True)")
    phase = run_phase("service_build_integrity", [sys.executable, "-c", code, checkout["root"], str(manifest)],
        cwd=Path(checkout["root"]), log_dir=output, env=environment, timeout=120, grace=10, heartbeat=30)
    if phase.returncode or phase.timed_out or not phase.cleanup_complete:
        raise RuntimeError("retained service binary validation failed; see " + str(phase.log))
    return dict(status="passed", log=phase.log, scope="CPU artifact integrity; no NPU execution")


def remap_trace_directory(directory, other_root):
    """Bind a renamed shared mount to the exact saved run, never another run."""
    directory = Path(directory)
    indices = [i for i, value in enumerate(directory.parts) if value == other_root.name]
    if len(indices) != 1:
        raise ValueError("trace directory is not bound to its saved run")
    candidate = (other_root / Path(*directory.parts[indices[0]+1:])).resolve(strict=True)
    if not candidate.is_relative_to(other_root.resolve()):
        raise ValueError("trace directory escapes saved run")
    return candidate


def launch_configuration(args, output):
    if not getattr(args, "install_variant", None):
        return discover_service_config(ROOT, args.service_config)
    from tools.model_config import apply_model_options
    from tools.serving_variants import variant_config
    from tools.service_trace_identity import matching_compile_receipts
    source = ROOT / "configs/target.json"
    protected = {}
    original = read_json(source, protected)
    # Same calls/order as install_serve with --variant candidate and no other
    # options, which the user explicitly confirmed. No install or rebuild.
    config = variant_config(apply_model_options(original, require_model=True), args.install_variant)
    receipts, rejected = matching_compile_receipts(config)
    protected.update({r["path"]: r["file_sha256"] for r in receipts})
    path = output / "requested-service-config.json"
    atomic_json(path, config)
    protected[str(path)] = probe.sha(path)
    return path, config, dict(selection="user_confirmed_install_command", command="bash scripts/install_serve.sh --variant " + args.install_variant,
        source_config=str(source), protected_sha256=protected, compile_receipts=receipts,
        rejected_compile_receipts=rejected,
        live_service_identity="not_established", scope="same configuration resolution as confirmed install command")


def execute(args, output, report):
    """Verify protected inputs even when a service/capture stage raises."""
    context = {}
    try:
        _execute(args, output, report, context)
    finally:
        primary = sys.exc_info()[1]
        if context.get("protected") is not None:
            try:
                verify(context["protected"])
                if context.get("model_identity") is not None:
                    from tools.service_trace_identity import verify_model_identity
                    verify_model_identity(context["model_identity"], full=True)
                report["inputs_unchanged"] = True
                report["input_verification"] = dict(status="completed", scope="all inputs registered before failure/completion")
            except Exception as error:
                report["inputs_unchanged"] = False
                report["input_verification"] = dict(status="failed", error=str(error))
                if primary is not None:
                    record_failure(report, primary, report.get("phase"))
                record_failure(report, error, "final_input_verification")
                if primary is None:
                    raise
            finally:
                atomic_json(output / "report.json", report)


def _execute(args, output, report, context):
    from tools.accuracy_diagnosis import service_checkout, service_pythonpath, service_command, check_service_imports
    from tools.service_probe import managed_server, load_tokenizer, request_with_deadline, _assert_port_free
    from tools.target_cli import serve_argv, target_env
    from tools.npu_resources import read_npu_resources, wait_for_release
    from oscar_ascend.rotations import rotation_matrix_digest
    from tools.service_trace_identity import portable_model_identity, verify_model_identity
    checkpoint(report, output, "configuration")
    config_path, config, provenance = launch_configuration(args, output)
    report.update(devices=config["devices"], port=config["port"], configuration_provenance=provenance)
    target_env(config)
    expected_argv = serve_argv(config)
    _assert_port_free(config["host"], config["port"])
    if config.get("diagnose_guard") or os.environ.get("OSCAR_STARTUP_CPU_THREADS"):
        raise ValueError("unset inherited startup/trap diagnostic overrides before this symmetric comparison")
    protected = dict(provenance["protected_sha256"])
    context["protected"] = protected
    report["protected_sha256"] = protected
    comprehensive = bool(getattr(args, "client_model_config", None))
    helpers = [ROOT / "tools" / name for name in ("service_precision_round.py", "service_trace_runtime.py",
        "service_trace_boundaries.py", "service_trace_identity.py", "service_trace_compare.py", "service_output_audit.py")]
    if comprehensive:
        helpers += [ROOT / "tools" / name for name in ("service_client_wire.py", "service_history_audit.py", "service_contract_audit.py")]
    protected.update({str(p): probe.sha(p) for p in helpers})
    reused_helpers = ("accuracy_diagnosis.py", "accuracy_question_controls.py", "probe_model_regression.py",
        "collect_benchmark_regression.py", "accuracy_saved_benchmark.py", "service_probe.py", "target_cli.py",
        "model_config.py", "serving_variants.py", "compile_cache.py")
    protected.update({str(ROOT / "tools" / name): probe.sha(ROOT / "tools" / name) for name in reused_helpers})
    checkpoint(report, output, "historical_receipts")
    history = questions.historical(args.shared_dir)
    checkpoint(report, output, "benchmark_evidence")
    evidence = benchmark_evidence(args.benchmark_report, history)
    protected.update(history["sources"])
    protected.update(evidence["protected"])
    report["benchmark_endpoint"] = evidence["endpoint"]
    if comprehensive:
        from tools.service_history_audit import audit_history
        checkpoint(report, output, "historical_output_behavior")
        historical_audit = audit_history(args.shared_dir, history, args.benchmark_report, output)
        report["historical_output_audit"] = historical_audit["report"]
        protected.update(historical_audit["protected"])
    checkpoint(report, output, "tokenizer_and_cases")
    tokenizer = load_tokenizer(config["model"])
    cases, rejected = prepare_cases(tokenizer, history, evidence, config)
    client_plan = None
    numerical_client = evidence["plan"]
    if comprehensive:
        from tools.service_client_wire import prepare_client
        checkpoint(report, output, "actual_client_cpu_preflight")
        client_plan = prepare_client(args.client_model_config, args.shared_dir, history, cases, output, config)
        report["client_preflight"] = {k: v for k, v in client_plan.items() if k not in {"protected_sha256", "cases"}}
        protected.update(client_plan.get("protected_sha256", {}))
        try:
            cases, numerical_client = adapt_numerical_client(tokenizer, cases, client_plan, config)
            report["numerical_preflight"] = dict(status="completed", source="actual baseline request bodies")
        except (KeyError, ValueError, TypeError) as error:
            report["numerical_preflight"] = dict(status="blocked", reason=str(error),
                action="ordinary streaming checks remain enabled; no guessed completion adaptation")
    trace_budget = min(128, *(len(c["forced_token_ids"]) for c in cases))
    steps = [s for s in STEPS if s < trace_budget]
    # Short direct answers remain usable; never force missing saved tokens or
    # start six services with an unattainable 128-token completion predicate.
    from tools.service_trace_runtime import validate_plan
    plan = dict(mode="force", cases=cases, max_steps=trace_budget, selected_steps=steps,
        layer_ids=LAYERS, max_tensor_elements=4096, requests_budget=1024, allow_natural_repeat=True)
    validate_plan(plan)
    report["trace_budget"] = trace_budget
    from tools.service_output_audit import config_evidence
    output_audit = evidence.get("output_audit", {})
    configuration_audit = config_evidence(evidence["plan"], Path(evidence["report"]), tokenizer, cases, config, protected)
    from tools.accuracy_diagnosis import prompt_messages
    prompt_tails = ["\n".join(m["content"] for m in prompt_messages(c["prompt"]))[-1500:]
                    for c in history["cases"].values()]
    prompt_flags = dict(questions=len(prompt_tails),
        step_by_step_instruction_in_tail=sum("think step by step" in t.lower() for t in prompt_tails),
        requested_answer_sentence_in_tail=sum("the correct answer is" in t.lower() for t in prompt_tails),
        scope="saved prompt suffix wording; does not establish chat-template thinking mode")
    configuration_audit["saved_prompt_instructions"] = prompt_flags
    atomic_json(output / "thinking-output-audit.json", dict(observations=output_audit, configuration=configuration_audit))
    report["output_audit"] = dict(output_audit, thinking_control=configuration_audit["thinking_control"],
        thinking_review=configuration_audit.get("diagnostic_thinking_consistency"),
        rendered_prompt=configuration_audit.get("diagnostic_prompt_suffix"),
        prompt_instructions=prompt_flags, configuration_report=str(output / "thinking-output-audit.json"))
    atomic_json(output / "cases.json", dict(cases=cases, rejected=rejected))
    protected[str(output / "cases.json")] = probe.sha(output / "cases.json")
    if report.get("numerical_preflight", {}).get("status") != "blocked":
        for case in cases:
            request_payload(config, case, numerical_client)
    checkpoint(report, output, "service_build_and_imports")
    manifest = Path(os.environ.get("OSCAR_BUILD_MANIFEST", ROOT / "build/ascendc/build_manifest.json")).resolve(strict=True)
    build = read_json(manifest, protected)
    checkout = service_checkout(ROOT, output, manifest)
    report["service_checkout"] = checkout
    receipts = [r for r in provenance.get("compile_receipts", [])
                if r["identity"].get("build", {}).get("signature") == build.get("signature")]
    report["historical_python_identity"] = [source_revision_evidence(ROOT, manifest, r) for r in receipts]
    report["service_identity_scope"] = "recorded diagnostic checkout; latest benchmark server identity not inferred"
    pythonpath = service_pythonpath(checkout)
    report["build_integrity"] = validate_isolated_build(checkout, output, manifest,
        target_env(config, dict(os.environ, PYTHONPATH=pythonpath, OSCAR_BUILD_MANIFEST=str(manifest))))
    report["imports"] = check_service_imports(checkout, output,
        target_env(config, dict(os.environ, PYTHONPATH=pythonpath, OSCAR_BUILD_MANIFEST=str(manifest))))
    protected.update({str(p): probe.sha(p) for p in (manifest, manifest.with_name("oscar_build_signature.json"))})
    protected.update({p: value for p, value in build["sha256"].items() if Path(p).is_file()})
    checkpoint(report, output, "rotation_artifacts")
    source_paths = [args.shared_dir / f"oscar-{matrix}.pt" for matrix in (probe.OLD, probe.NEW)]
    import torch
    bundles = {}
    for matrix, path in zip((probe.OLD, probe.NEW), source_paths):
        protected[str(path)] = probe.sha(path)
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if rotation_matrix_digest(artifact) != matrix:
            raise ValueError("saved PT constants identity differs")
        bundles[matrix] = probe.repackage(artifact, output / ("bundle-"+matrix), config)
        protected.update({str(p): probe.sha(p) for p in (output / ("bundle-"+matrix)).rglob("*") if p.is_file()})
    checkpoint(report, output, "model_content_identity")
    model_identity = portable_model_identity(config["model"])
    context["model_identity"] = model_identity
    atomic_json(output / "model-content-identity.json", model_identity)
    report["model_content_identity"] = dict(identity_sha256=model_identity["identity_sha256"],
        report=str(output / "model-content-identity.json"), scope=model_identity["scope"])
    identity_config = execution_config(config, comparison=True)
    identity_config.pop("rotation_artifact", None)
    identity_config.pop("model", None)
    if isinstance(identity_config.get("model_resolution"), dict):
        identity_config["model_resolution"] = {k: v for k,v in identity_config["model_resolution"].items() if k != "model"}
    comparison_identity = dict(config=identity_config, model=model_identity["identity_sha256"],
        cases=[dict(case=c["case"], prompt=probe.digest(c["prompt_token_ids"]), prefix=probe.digest(c["forced_token_ids"])) for c in cases],
        request_settings=numerical_client.get("request_settings"), generation_settings=numerical_client.get("generation_settings"),
        steps=steps, trace_budget=trace_budget, layers=LAYERS, arms=dict(ARMS),
        helper_sha256={p.name: protected[str(p)] for p in helpers})
    report["comparison_identity"] = probe.digest(comparison_identity)
    report["comparison_contract"] = comparison_identity
    if comprehensive:
        from tools.service_contract_audit import compare_previous_contracts
        comparison_identity["client"] = client_plan["comparison_contract"]
        comparison_identity["stage_order"] = ["ordinary", "numerical"]
        report["comparison_identity"] = probe.digest(comparison_identity)
        report["contract_review"] = compare_previous_contracts(args.shared_dir, comparison_identity,
            report["comparison_identity"], exclude_report=output / "report.json")
        atomic_json(output / "contract-review.json", report["contract_review"])
    report["instrumentation_policy"] = dict(
        startup_threads="symmetric historical native defaults; install_serve OSCAR-only CPU boost omitted",
        requests=("actual AISBench streaming chat controls followed by token-ID numerical controls; selected serial requests, not full benchmark"
                  if comprehensive else "serial token-ID completions; not original AISBench chat/concurrency replay"),
        sampler=("ordinary baseline/false/true controls first, then forced saved-token prefix; graph/MTP retained"
                 if comprehensive else "one forced saved-token prefix then ordinary repeat; graph/MTP settings retained"),
        graph_cache="isolated per arm to record new diagnostic device copies",
        scope="unchanged serve argv/config apart from explicit native/PT arms; diagnostic execution interventions disclosed")
    report["protected_sha256"] = protected
    injection = injection_directory(output)
    protected[str(injection / "sitecustomize.py")] = probe.sha(injection / "sitecustomize.py")
    numerical_enabled = report.get("numerical_preflight", {}).get("status") != "blocked"
    ordinary_completed = set()
    for name, matrix in ARMS:
        if comprehensive and not numerical_enabled and matrix in ordinary_completed:
            report.setdefault("withheld_arms", []).append(dict(name=name, reason="prior capture failed; distinct ordinary arm already collected"))
            continue
        checkpoint(report, output, "service_" + name)
        verify(protected)
        verify_model_identity(model_identity, full=False)
        directory = output / name
        directory.mkdir()
        arm_config = dict(config)
        if matrix:
            arm_config["rotation_artifact"] = str(bundles[matrix])
        if serve_argv(arm_config) != expected_argv:
            raise ValueError("diagnostic arm changed saved service argv")
        effective = directory / "effective-config.json"
        atomic_json(effective, arm_config)
        trace_plan = directory / "trace-plan.json"
        arm_plan = dict(plan)
        phase_path = directory / "phase-control.json"
        if comprehensive:
            arm_plan["phase_file"] = str(phase_path)
            phase_control(phase_path, "ordinary", 0)
        atomic_json(trace_plan, arm_plan)
        protected.update({str(p): probe.sha(p) for p in (effective, trace_plan)})
        arm = dict(name=name, matrix_sha256=matrix, directory=str(directory), status="running", server={}, responses={})
        report.setdefault("arms", []).append(arm)
        atomic_json(output / "report.json", report)
        print("SERVICE_CHECK_ARM " + json.dumps(dict(arm=name, devices=config["devices"], port=config["port"])), flush=True)
        before = read_npu_resources(config, log_dir=directory)
        try:
            updates = {"PYTHONPATH": str(injection)+os.pathsep+pythonpath,
                "OSCAR_BUILD_MANIFEST": str(manifest), "OSCAR_SERVICE_TRACE_PLAN": str(trace_plan),
                "OSCAR_SERVICE_TRACE_DIR": str(directory / "numerical"),
                "VLLM_CACHE_ROOT": str(directory / "compile-cache")}
            with probe.environment(updates, remove=("OSCAR_COMPILE_CACHE_ROOT", "OSCAR_COMPILE_CACHE_BASE", "TORCH_DEVICE_BACKEND_AUTOLOAD")):
                with managed_server(arm_config, effective, log_dir=directory, lifecycle=arm["server"],
                    native=matrix is None, quiet=True,
                    command=service_command(checkout, effective, matrix is None, expected_argv)) as server:
                    if comprehensive:
                        current_controls(server, arm, cases, arm_config, client_plan, numerical_client, phase_path,
                                         numerical=numerical_enabled)
                    for case in ([] if comprehensive else cases):
                        payload = request_payload(config, case, evidence["plan"])
                        body = request_with_deadline(server, payload, label=case["case"],
                            timeout=config.get("phase_timeout_seconds", 1800), quiet=True)
                        if body.get("error") or len(body.get("choices", [])) != 1:
                            raise ValueError("diagnostic HTTP response failed")
                        usage, choice = body.get("usage", {}), body["choices"][0]
                        tokens = usage.get("completion_tokens")
                        if (usage.get("prompt_tokens") != len(case["prompt_token_ids"])
                                or type(tokens) is not int or not 0 < tokens <= 1024
                                or choice.get("finish_reason") not in {"length", "stop"}):
                            raise ValueError("diagnostic response token/termination contract differs")
                        arm["responses"][case["case"]] = dict(completion_tokens=tokens,
                            finish_reason=choice["finish_reason"],
                            scope="forced-prefix diagnostic; not historical truncation evidence")
                    # Run ordinary sampler requests only after numerical
                    # collection, so these cannot seed its prefix cache.
                    from tools.service_output_audit import observe, summarize
                    natural_rows = []
                    for case in ([] if comprehensive else cases):
                        if case["category"] == "synthetic_state_control":
                            continue
                        body = request_with_deadline(server, request_payload(config, case, evidence["plan"]),
                            label="natural_"+case["case"], timeout=config.get("phase_timeout_seconds", 1800), quiet=True)
                        if body.get("error") or len(body.get("choices", [])) != 1:
                            raise ValueError("ordinary output control HTTP response failed")
                        usage, choice = body.get("usage", {}), body["choices"][0]
                        text = choice.get("text")
                        tokens = usage.get("completion_tokens")
                        if (not isinstance(text, str) or usage.get("prompt_tokens") != len(case["prompt_token_ids"])
                                or type(tokens) is not int or not 0 <= tokens <= 1024
                                or choice.get("finish_reason") not in {"stop", "length"}):
                            raise ValueError("ordinary output control response contract differs")
                        normalized = dict(prompt_sha256=case.get("prompt_sha256"), response_sha256=probe.digest(text),
                            finish_reason=choice["finish_reason"], completion_tokens=tokens)
                        natural_rows.append(observe(text, normalized, cap=1024))
                    if not comprehensive:
                        arm["natural_output_audit"] = dict(summarize(natural_rows),
                            scope="unforced selected requests, same rendered prompts/settings; not historical wire replay or full benchmark")
            arm["status"] = "completed"
        except Exception as error:
            record_failure(arm, error, arm.get("failed_stage", "startup_or_request"))
            trace = traceback.format_exc()
            (directory / "error-traceback.log").write_text(trace)
            print(trace, file=sys.stderr, flush=True)
        finally:
            arm["release"] = wait_for_release(config, before, log_dir=directory, timeout=30)
        traces = trace_directories(directory / "numerical")
        values = {str(r): json.loads((p / "trace.json").read_text()) for r, p in traces.items()}
        flags = {r: v.get("metadata", {}).get("oscar_enabled") for r,v in values.items()}
        arm["route_identity"] = dict(expected_oscar=matrix is not None, observed_by_rank=flags,
            status="passed" if len(flags) == config["tensor_parallel_size"] and
                all(v is (matrix is not None) for v in flags.values()) else "failed",
            scope="worker enable flag; active boundary captures establish execution coverage separately")
        if arm["route_identity"]["status"] != "passed":
            record_failure(arm, "worker OSCAR enable identity is missing or differs from arm", "route_identity")
        natural_cases = {c["case"] for c in cases if c["category"] != "synthetic_state_control"}
        natural_observed = {r: set(v.get("metadata", {}).get("natural_repeat_cases", {})) for r,v in values.items()}
        if comprehensive:
            binding = ordinary_bindings(values, arm.get("client_controls", {}), config["tensor_parallel_size"])
            arm["route_identity"]["ordinary_bindings"] = binding
            if binding["status"] != "passed":
                record_failure(arm, "ordinary controls lack complete unforced worker bindings", "ordinary_bindings")
        else:
            arm["route_identity"]["natural_repeat"] = "passed" if len(natural_observed) == config["tensor_parallel_size"] and all(
                names == natural_cases for names in natural_observed.values()) else "failed"
            if arm["route_identity"]["natural_repeat"] != "passed":
                record_failure(arm, "natural output controls lack verified unforced worker request bindings", "natural_repeat")
        arm["coverage"] = dict(ranks=sorted(traces), expected_ranks=config["tensor_parallel_size"],
            trace_statuses={r: v.get("status") for r,v in values.items()},
            families={r: v.get("metadata", {}).get("boundary_coverage", {}) for r,v in values.items()},
            errors={r: v.get("errors", v.get("metadata", {}).get("errors", [])) for r,v in values.items()})
        if len(traces) != config["tensor_parallel_size"] or any(
                v != "completed" for v in arm["coverage"]["trace_statuses"].values()):
            if arm["status"] == "completed":
                arm["status"] = "partial"
        if comprehensive:
            stages = arm.setdefault("stages", {})
            arm["server_rendered_suffixes"] = rendered_suffixes(arm.get("client_controls", {}), tokenizer)
            for mode, result in arm.get("client_controls", {}).get("modes", {}).items():
                for status, count in result.get("render_statuses", {}).items():
                    if status != "observed" and count:
                        report.setdefault("missing_details", []).append(dict(arm=name, mode=mode,
                            detail="server rendered prompt", status=status, count=count))
                unknown = result.get("output_audit", {}).get("token_count_vs_cap", {}).get("unknown", 0)
                if unknown:
                    report.setdefault("missing_details", []).append(dict(arm=name, mode=mode,
                        detail="API completion token count", count=unknown, status="unknown"))
            numeric_stage = stages.setdefault("numerical", dict(status="not_run"))
            if numeric_stage["status"] == "responses_completed":
                numeric_stage["status"] = ("completed" if len(traces) == config["tensor_parallel_size"]
                    and all(v.get("status") == "completed" for v in values.values()) else "failed")
                if numeric_stage["status"] == "failed":
                    record_failure(arm, "numerical capture coverage incomplete; see per-rank errors", "numerical")
            if stages.get("ordinary", {}).get("status") == "completed" and binding["status"] == "passed":
                ordinary_completed.add(matrix)
            if numeric_stage["status"] == "failed":
                numerical_enabled = False
                report["numerical_circuit_breaker"] = dict(arm=name, reason=arm.get("error"),
                    action="skip remaining numerical captures; collect only missing distinct ordinary arms after cleanup")
        atomic_json(output / "report.json", report)
        if not arm["server"].get("cleanup_complete") or arm["release"]["status"] != "passed":
            raise RuntimeError("owned service cleanup/resource release failed; later arms withheld")
        if comprehensive:
            # Only a failed numerical stage may continue with distinct ordinary
            # arms. Startup/client/route failure is not an instrumentation diagnosis.
            if (arm.get("failed_stage") not in {None, "numerical"}
                    or arm["route_identity"]["status"] != "passed"
                    or binding["status"] != "passed"):
                raise RuntimeError("service/client identity failure; later services withheld: " + arm.get("error", "unknown"))
            continue
        if not traces:
            raise RuntimeError("no numerical capture; later expensive arms withheld")
        if arm["status"] == "failed" or any(v == "failed" for v in arm["coverage"]["trace_statuses"].values()):
            raise RuntimeError("service/capture failed; later expensive arms withheld")
    checkpoint(report, output, "final_input_verification")
    # execute() verifies these in its finally block, including failures.
    checkpoint(report, output, "numerical_comparisons")
    report["comparisons"] = comparisons(report["arms"], output)
    if comprehensive:
        report["ordinary_comparisons"] = ordinary_comparisons(report["arms"])
    statuses = [a["status"] for a in report["arms"]] + [c["status"] for c in report["comparisons"]]
    report["status"] = ("failed" if "failed" in statuses else "completed" if all(s == "completed" for s in statuses)
        and len(report["comparisons"]) == 3*config["tensor_parallel_size"] else "partial")
    if report.get("missing_details") and report["status"] == "completed":
        report["status"] = "partial"
    cross = []
    from tools.service_trace_compare import compare_traces
    for other_path in sorted(args.shared_dir.glob("oscar-service-check-*/report.json")):
        if other_path.parent == output:
            continue
        raw = other_path.read_bytes()
        other = json.loads(raw)
        if other.get("comparison_identity") != report["comparison_identity"] or other.get("status") not in {"completed", "partial", "failed"}:
            continue
        if other.get("status") == "failed" and not comprehensive:
            continue
        if other.get("inputs_unchanged") is not True or probe.digest(other.get("comparison_contract")) != other["comparison_identity"]:
            raise ValueError("matching saved diagnostic report has invalid comparison identity/input receipt")
        old_arms = {a["name"]: a for a in other.get("arms", [])}
        if comprehensive:
            report.setdefault("cross_environment_ordinary", []).append(dict(other_report=str(other_path),
                comparisons=ordinary_comparisons(report["arms"], other.get("arms", [])),
                source_report_sha256=hashlib.sha256(raw).hexdigest()))
            source_sha = hashlib.sha256(raw).hexdigest()
            if probe.sha(other_path) != source_sha:
                raise ValueError("saved cross-environment report changed during ordinary comparison")
            protected[str(other_path)] = source_sha
        if other.get("status") == "failed":
            continue  # Ordinary successes retained; failed capture never paired numerically.
        rows = []
        for arm in report["arms"]:
            if arm["name"] not in old_arms:
                continue
            if old_arms[arm["name"]].get("matrix_sha256") != arm["matrix_sha256"]:
                rows.append(dict(arm=arm["name"], status="failed", reason="saved PT arm identity mismatch"))
                continue
            try:
                left = trace_directories(remap_trace_directory(old_arms[arm["name"]]["directory"], other_path.parent) / "numerical")
            except (OSError, ValueError) as error:
                rows.append(dict(arm=arm["name"], status="partial", reason=str(error)))
                continue
            right = trace_directories(Path(arm["directory"]) / "numerical")
            for rank in sorted(left.keys() & right.keys()):
                result = compare_traces(left[rank], right[rank])
                dest = output / f"cross-{other_path.parent.name}-{arm['name']}-rank{rank}.json"
                atomic_json(dest, result)
                rows.append(dict(arm=arm["name"], rank=rank, status=result["status"], report=str(dest), **numerical_summary(result)))
        expected_cross = len(ARMS)*config["tensor_parallel_size"]
        source_sha = hashlib.sha256(raw).hexdigest()
        if probe.sha(other_path) != source_sha:
            raise ValueError("saved cross-environment report changed during comparison")
        cross.append(dict(other_report=str(other_path), source_sha256=source_sha, comparisons=rows,
            status="failed" if any(r["status"] == "failed" for r in rows) else
                "completed" if len(rows) == expected_cross and all(r["status"] == "completed" for r in rows) else "partial",
            service_checkout=other.get("service_checkout"), expected_comparisons=expected_cross))
    report["cross_environment"] = cross
    report["cross_environment_status"] = ("awaiting_compatible_peer" if not cross else
        "failed" if any(r["status"] == "failed" for r in cross) else
        "partial" if any(r["status"] == "partial" for r in cross) else "completed")
    if report["cross_environment_status"] == "failed":
        report["status"] = "failed"
    elif report["cross_environment_status"] == "partial" and report["status"] == "completed":
        report["status"] = "partial"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--benchmark-report", type=Path, required=True)
    parser.add_argument("--client-model-config", type=Path,
        help="local AISBench model config; enables actual streaming client and all historical output checks")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--service-config", type=Path)
    selection.add_argument("--install-variant", choices=("candidate", "baseline"),
        help="resolve this confirmed install_serve command against the local target config")
    args = parser.parse_args(argv)
    args.shared_dir = args.shared_dir.resolve(strict=True)
    if not args.shared_dir.is_dir():
        parser.error("--shared-dir must be an existing directory")
    output = args.shared_dir / ("oscar-service-check-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-"+uuid.uuid4().hex[:8])
    output.mkdir()
    report = dict(status="running", phase="acquire_shared_lock", report=str(output / "report.json"), inputs_unchanged=None, arms=[])
    with (args.shared_dir / ".oscar-service-check.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(args, output, report)
        except BaseException as error:
            record_failure(report, error, report.get("phase"))
            if isinstance(error, EvidenceJSONError):
                report["error_context"] = error.context
            trace_path = output / "error-traceback.log"
            trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            trace_path.write_text(trace)
            report["error_traceback"] = str(trace_path)
            print(trace, file=sys.stderr, flush=True)
        finally:
            atomic_json(output / "report.json", report)
            line = "SERVICE_CHECK_DONE " + json.dumps(compact(report), allow_nan=False)
            (output / "summary.txt").write_text(line+"\n")
            print(line, flush=True)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
