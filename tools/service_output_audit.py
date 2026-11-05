"""Archive #180: CPU-only thinking-control and output-limit evidence.

Reads saved output metadata and hash-bound configuration literals. It neither
executes archived Python nor tokenizes saved responses, changes the scorer,
or treats absent reasoning markers as proof of disabled thinking/truncation.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re


MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_FINDINGS = 64
MAX_CONFIG_FILES = 16
EXAMPLE_CHARS = 160
MAX_EXAMPLES = 6
THINKING_FIELDS = frozenset({"enable_thinking", "disable_thinking", "enable_reasoning",
    "thinking_budget", "thinking_token_budget", "reasoning_budget", "reasoning_max_tokens",
    "reasoning_effort", "thinking_mode", "thinking"})
CONTAINERS = frozenset({"extra_body", "chat_template_kwargs", "generation_kwargs"})
SAFE_WORDS = frozenset({"low", "medium", "high", "minimal", "none", "auto", "on", "off",
                        "enabled", "disabled", "vllm"})
ANSWER_SENTENCE = re.compile(r"[Tt]he correct answer is:?\s+\([ABCD]\)\.?")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode())


def _explicit_settings(value, path, depth=0):
    if not isinstance(value, dict) or depth > 4:
        return
    if "enable_thinking" in value:
        setting = value["enable_thinking"]
        if type(setting) is not bool:
            raise ValueError("enable_thinking must be an explicit boolean at " + path)
        yield dict(path=path + ".enable_thinking", value=setting)
    for key in sorted(CONTAINERS):
        if key in value:
            yield from _explicit_settings(value[key], path + "." + key, depth + 1)


def thinking_setting(plan):
    """Resolve only explicit saved booleans; conflicting controls fail closed."""
    sources = []
    for key in ("request_settings", "generation_settings"):
        sources.extend(_explicit_settings(plan.get(key, {}), key))
    values = {row["value"] for row in sources}
    if len(values) > 1:
        raise ValueError("conflicting explicit enable_thinking settings in saved client plan")
    return dict(status="explicit" if sources else "unknown", enable_thinking=next(iter(values), None),
                sources=sources, scope="saved client settings; absent means unknown/default, not disabled; not wire proof")


def _output_form(text, starts, ends):
    """Classify syntax only. There is deliberately no gold input or score."""
    region, prefix = text.strip(), ""
    state, nonempty, empty_tags = "no_markers", None, False
    if starts > 1 or ends > 1 or (starts and ends and text.find("<think>") > text.find("</think>")):
        return dict(output_form="ambiguous_reasoning_markers", reasoning_marker_state="ambiguous",
                    reasoning_region_nonempty=None, empty_think_tags=False)
    if ends == 1:
        before, region = text.split("</think>", 1)
        prefix = "post_think_"
        if starts:
            reasoning = before.split("<think>", 1)[1]
            empty_tags = not reasoning.strip()
            state = "empty_think_block" if empty_tags else "nonempty_think_block"
        else:
            reasoning = before
            state = "end_only_nonempty_prefix" if reasoning.strip() else "end_only_empty_prefix"
        nonempty = bool(reasoning.strip())
        region = region.strip()
    elif starts:
        state = "unclosed_think_block"
    form = "empty" if not region else "bare_choice_letter" if re.fullmatch(r"[ABCD]", region) else "required_answer_sentence" if ANSWER_SENTENCE.fullmatch(region) else "other_or_prose"
    return dict(output_form=prefix + form, reasoning_marker_state=state,
                reasoning_region_nonempty=nonempty, empty_think_tags=empty_tags)


def observe(text, normalized, cap=1024):
    """Describe one raw response using recorded API counts, never re-tokenization."""
    if not isinstance(text, str):
        raise TypeError("output audit requires raw response text")
    if type(cap) is not int or cap < 1:
        raise ValueError("output cap must be a positive integer")
    finish = normalized.get("finish_reason")
    if not isinstance(finish, str) or not finish or len(finish) >= 40 or finish == "unknown":
        finish = None
    kind = finish if finish in {"length", "stop"} else "other" if finish else "unknown"
    tokens = normalized.get("completion_tokens")
    if type(tokens) is not int or tokens < 0:
        tokens = None
    relation = "unknown" if tokens is None else "below" if tokens < cap else "at" if tokens == cap else "above"
    starts, ends = text.count("<think>"), text.count("</think>")
    flags = []
    if kind == "length":
        flags.append("recorded_length_termination")
    if relation == "at":
        flags.append("recorded_count_at_cap_not_alone_truncation_proof")
    if relation == "above":
        flags.append("recorded_count_exceeds_expected_cap")
    if ends == 0:
        flags.append("no_end_marker_not_alone_thinking_or_truncation_proof")
    if starts > ends:
        flags.append("unclosed_start_marker")
    if starts > 1 or ends > 1:
        flags.append("multiple_reasoning_markers")
    identifiers = {key: normalized[key] for key in ("prompt_sha256", "response_sha256")
                   if isinstance(normalized.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", normalized[key])}
    return dict(finish_reason=finish, finish_kind=kind, output_cap=cap,
        recorded_completion_tokens=tokens, token_count_vs_cap=relation,
        think_start_count=starts, think_end_count=ends, no_end_marker=ends == 0,
        evidence_flags=flags, example=dict(**identifiers, tail=text[-EXAMPLE_CHARS:]),
        **_output_form(text, starts, ends))


def summarize(rows):
    """Aggregate evidence without assigning answers or excluding responses."""
    rows = list(rows)
    caps = {row["output_cap"] for row in rows}
    if len(caps) > 1:
        raise ValueError("cannot aggregate observations with different output caps")
    counts = [row["recorded_completion_tokens"] for row in rows if row["recorded_completion_tokens"] is not None]
    examples, seen = [], set()
    for row in rows:
        key = (row["finish_kind"], row["token_count_vs_cap"], row["output_form"], row["reasoning_marker_state"])
        if key in seen or len(examples) == MAX_EXAMPLES:
            continue
        seen.add(key)
        examples.append({key: row[key] for key in ("finish_kind", "token_count_vs_cap", "think_start_count", "think_end_count", "output_form", "reasoning_marker_state")} |
                        dict(example=row["example"]))
    return dict(status="completed", n=len(rows), output_cap=next(iter(caps), None),
        finish_reasons=dict(Counter(row["finish_reason"] or "unknown" for row in rows)),
        finish_kinds=dict(Counter(row["finish_kind"] for row in rows)),
        token_count_vs_cap=dict(Counter(row["token_count_vs_cap"] for row in rows)),
        recorded_token_count_coverage=len(counts),
        recorded_completion_tokens=dict(min=min(counts), max=max(counts), mean=sum(counts)/len(counts)) if counts else None,
        marker_counts=dict(no_end=sum(row["no_end_marker"] for row in rows),
            with_start=sum(row["think_start_count"] > 0 for row in rows),
            with_end=sum(row["think_end_count"] > 0 for row in rows)),
        output_forms=dict(Counter(row["output_form"] for row in rows)),
        reasoning_marker_states=dict(Counter(row["reasoning_marker_state"] for row in rows)),
        empty_think_tags=sum(row["empty_think_tags"] for row in rows),
        nonempty_region_before_end=sum(row["reasoning_region_nonempty"] is True for row in rows),
        evidence_flags=dict(Counter(flag for row in rows for flag in row["evidence_flags"])), examples=examples,
        scope="recorded metadata and literal markers only; no retokenization, rescoring or proof that disabling thinking fits the cap")


def _safe_literal(value):
    if value is None or type(value) in (bool, int):
        return dict(literal=True, value=value)
    if type(value) is float and math.isfinite(value):
        return dict(literal=True, value=value)
    if isinstance(value, str) and value in SAFE_WORDS:
        return dict(literal=True, value=value)
    # Do not dump arbitrary strings/nested payloads from configuration files.
    return dict(literal=True, value_type=type(value).__name__, value_redacted=True)


def _python_findings(raw):
    tree = ast.parse(raw.decode("utf-8"))
    findings, seen, visited = [], set(), 0
    truncated = False

    def field(key, value, path):
        nonlocal truncated
        identity = (getattr(value, "lineno", None), getattr(value, "col_offset", None), key)
        if key not in THINKING_FIELDS or identity in seen:
            return
        seen.add(identity)
        if len(findings) >= MAX_FINDINGS:
            truncated = True
            return
        try:
            literal = _safe_literal(ast.literal_eval(value))
        except (ValueError, TypeError, SyntaxError, RecursionError):
            literal = dict(literal=False, expression_kind=type(value).__name__)
        findings.append(dict(path=path, key=key, line=getattr(value, "lineno", None), **literal))

    def visit(node, path="module", depth=0):
        nonlocal visited, truncated
        visited += 1
        if visited > 20000 or depth > 40:
            truncated = True
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    child_path = path + "." + target.id
                    field(target.id, node.value, child_path)
                    visit(node.value, child_path, depth + 1)
            return
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                label = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else "<dynamic-key>"
                child_path = path + "." + label
                field(label, value, child_path)
                visit(value, child_path, depth + 1)
            return
        if isinstance(node, ast.keyword):
            child_path = path + "." + (node.arg or "<dynamic-key>")
            field(node.arg, node.value, child_path)
            visit(node.value, child_path, depth + 1)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, path, depth + 1)
    visit(tree)
    return findings, truncated


def _json_findings(value):
    findings, truncated = [], False
    def visit(node, path="config", depth=0):
        nonlocal truncated
        if depth > 12:
            truncated = True
            return
        if isinstance(node, dict):
            for key, item in node.items():
                child_path = path + "." + str(key)
                if key in THINKING_FIELDS:
                    if len(findings) < MAX_FINDINGS:
                        findings.append(dict(path=child_path, key=key, **_safe_literal(item)))
                    else:
                        truncated = True
                if isinstance(item, (dict, list)):
                    visit(item, child_path, depth + 1)
        elif isinstance(node, list):
            for i, item in enumerate(node[:64]):
                visit(item, path + f"[{i}]", depth + 1)
            truncated |= len(node) > 64
    visit(value)
    return findings, truncated


def _read_config(path, protected, *, expected=None, source):
    result = dict(path=str(path), source=source, scope="saved/current configuration literals; not actual HTTP wire evidence")
    try:
        if path.stat().st_size > MAX_CONFIG_BYTES:
            return dict(result, status="size_limit", max_bytes=MAX_CONFIG_BYTES)
        raw = path.read_bytes()
    except OSError as error:
        return dict(result, status="unavailable", error=type(error).__name__)
    digest = _sha(raw)
    result["sha256"] = digest
    if expected is not None and digest != expected:
        return dict(result, status="hash_mismatch", expected_sha256=expected)
    try:
        findings, truncated = _python_findings(raw) if path.suffix == ".py" else _json_findings(json.loads(raw))
        result.update(status="partial" if truncated else "inspected", findings=findings,
                      literal_enable_thinking_values=sorted({r["value"] for r in findings
                          if r["key"] == "enable_thinking" and type(r.get("value")) is bool}))
    except (SyntaxError, ValueError, UnicodeError, RecursionError) as error:
        result.update(status="parse_error", error=type(error).__name__)
    if _sha(path.read_bytes()) != digest:
        raise ValueError("configuration changed during audit: " + str(path))
    canonical = str(path.resolve())
    if canonical in protected and protected[canonical] != digest:
        raise ValueError("configuration conflicts with protected input identity: " + canonical)
    protected[canonical] = digest
    return result


def _client_configs(plan, report_path, protected):
    root = report_path.resolve().parent
    original = plan.get("model_config")
    bindings = plan.get("protected_sha256", {})
    result = dict(files=[], archive_unbound_files=0, archive_scan_limited=False)
    if not isinstance(original, str) or not original:
        result["files"].append(dict(source="original_model_config", status="unspecified"))
        return result
    path = Path(original)
    if not path.is_absolute():
        path = root / path
    expected = bindings.get(original)
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        result["files"].append(dict(source="original_model_config", path=str(path), status="unbound"))
        return result
    result["files"].append(_read_config(path, protected, expected=expected, source="original_model_config"))
    if result["files"][0]["status"] != "unavailable":
        return result
    # Only archived files beneath this exact report may substitute a lost mount.
    # Their bytes must match an existing plan receipt before AST/JSON inspection.
    allowed_hashes = {value for value in bindings.values() if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)}
    inspected, visited, directories = 0, 0, 0
    for directory, subdirs, files in os.walk(root, followlinks=False):
        directories += 1
        if directories > 2000:
            result["archive_scan_limited"] = True
            return result
        subdirs[:] = sorted(name for name in subdirs if not (Path(directory) / name).is_symlink())
        if len(Path(directory).relative_to(root).parts) >= 8 and subdirs:
            subdirs[:] = []
            result["archive_scan_limited"] = True
        for name in sorted(files):
            candidate = Path(directory) / name
            relative = candidate.relative_to(root)
            if candidate.suffix not in {".py", ".json"} or not (name == path.name or "configs" in relative.parts or "config" in relative.parts):
                continue
            visited += 1
            if visited > 128 or inspected >= MAX_CONFIG_FILES:
                result["archive_scan_limited"] = True
                return result
            if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
                continue
            try:
                if candidate.stat().st_size > MAX_CONFIG_BYTES:
                    result["archive_unbound_files"] += 1
                    continue
                digest = _sha(candidate.read_bytes())
            except OSError:
                result["archive_unbound_files"] += 1
                continue
            if digest not in allowed_hashes:
                result["archive_unbound_files"] += 1
                continue
            result["files"].append(_read_config(candidate, protected, expected=digest, source="hash_bound_archive"))
            inspected += 1
    return result


def _template_evidence(tokenizer, cases):
    template = getattr(tokenizer, "chat_template", None)
    try:
        template_info = dict(status="observed", sha256=_digest(template), type=type(template).__name__, hash_encoding="canonical UTF-8 JSON") if isinstance(template, (str, dict)) else dict(status="unavailable")
    except (TypeError, ValueError):
        template_info = dict(status="unserializable")
    suffix = dict(status="unavailable", scope="current diagnostic rendering; not historical benchmark wire prompt")
    if cases:
        try:
            rendered = tokenizer.decode(cases[0]["prompt_token_ids"], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
            if not isinstance(rendered, str):
                raise TypeError("decode did not return text")
            tail = rendered[-EXAMPLE_CHARS:]
            instruction_tail = rendered[-2048:]
            suffix.update(status="observed", case=cases[0]["case"], tail_chars=len(tail), tail_sha256=_sha(tail.encode()),
                markers=re.findall(r"</?think>|<\|im_start\|>|<\|im_end\|>|<\|assistant\|>", tail),
                ends_with_open_think=bool(re.search(r"<think>\s*$", tail)),
                ends_with_empty_think=bool(re.search(r"<think>\s*</think>\s*$", tail)),
                instruction_window_chars=len(instruction_tail),
                step_by_step_instruction=bool(re.search(r"think\s+step\s+by\s+step", instruction_tail, re.IGNORECASE)),
                requested_answer_sentence="the correct answer is" in instruction_tail.lower())
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            suffix.update(status="decode_unavailable", error=type(error).__name__)
    return template_info, suffix


def config_evidence(plan, report_path, tokenizer, cases, config, protected):
    """Audit saved client literals and current diagnostic template/config evidence.

    ``protected`` receives hashes of every configuration actually inspected so
    the caller can enforce its existing end-of-round input-immutability check.
    Literal config findings do not resolve Python imports/branches or establish
    which settings AISBench actually transmitted on historical requests.
    """
    thinking = thinking_setting(plan)
    client = _client_configs(plan, Path(report_path), protected)
    template, suffix = _template_evidence(tokenizer, cases)
    service_findings, limited = _json_findings(config)
    generation = dict(service_fields=service_findings, service_fields_limited=limited, files=[],
                      scope="current service/model files; effective request precedence not inferred")
    model = config.get("model")
    paths = []
    if isinstance(model, str):
        paths.append((Path(model) / "generation_config.json", "current_model_generation_config"))
    selection = config.get("generation_config")
    if isinstance(selection, str):
        if selection in SAFE_WORDS:
            generation["selector"] = selection
        else:
            path = Path(selection)
            paths.append((path if path.suffix == ".json" else path / "generation_config.json", "current_service_generation_config"))
    seen = set()
    for path, source in paths:
        canonical = str(path.resolve())
        if canonical in seen:
            continue
        seen.add(canonical)
        generation["files"].append(_read_config(path, protected, source=source))
    literals = sorted({value for entry in client["files"] for value in entry.get("literal_enable_thinking_values", [])})
    consistency = dict(status="not_established", explicit_disabled_but_prompt_ends_open_think=False,
        literal_only_disabled_but_prompt_ends_open_think=False, client_literal_enable_thinking_values=literals,
        scope="saved explicit flag or static literal versus current diagnostic suffix; static literals are not effective settings; neither is historical wire or output proof")
    if thinking["enable_thinking"] is False and suffix.get("status") == "observed":
        mismatch = suffix.get("ends_with_open_think", False)
        consistency.update(status="needs_review" if mismatch else "no_open_marker_observed",
                           explicit_disabled_but_prompt_ends_open_think=mismatch)
    elif thinking["enable_thinking"] is None and literals == [False] and suffix.get("ends_with_open_think"):
        consistency.update(status="needs_review", literal_only_disabled_but_prompt_ends_open_think=True)
    return dict(thinking_control=thinking, client_configs=client,
        tokenizer_template=template, diagnostic_prompt_suffix=suffix, service_generation_config=generation,
        diagnostic_thinking_consistency=consistency,
        scope="CPU read-only evidence; absent enable_thinking is unknown; markers/defaults do not prove wire settings or sufficient output budget")
