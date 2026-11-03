"""Archive #175/#176/#179/#180: source-checked CPU rescoring of saved answers.

Never imports/executes benchmark configuration or benchmark Python. Recognizes
the AISBench evaluator and first-option algorithm structurally, obtains regexes
from its local AST, and withholds correctness claims unless the original score
is reproduced. Reference: github.com/AISBench/benchmark (LongBenchv2 evaluator
and utils/postprocess/text_postprocessors.py). Unknown implementations stay
unsupported; no invented answer parser or model request is substituted.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import uuid

from tools import collect_benchmark_regression as collector
from tools.probe_model_regression import digest, save, sha

ALGORITHMS = {
    "first_option_postprocess": "2ba3c03300a3f31290abf4a18c10c603487cd0e4dd6af7b8d3ad8d27a36f6523",
    "first_option_postprocess_v1": "4d2099cf317476defb4c7e3745db695ea499bbda2d298dcd22afb1dffd8fe19b",
    "score": "a148cb89a796dd75b373d0a0aa2316b3e3ba74d42e0596572eb116555a886b93",
    # AISBench 5a63d936 (2026-10-13 release), also 160b73e4 and current master.
    "extract_non_reasoning_content": "6f6508e3c49b8fae865c895d994787052590e90135eb7e1b285fb4f6e73385ab",
}
LEGACY_MODEL_SHA = "47e0f1f6bb294b26ab7b6a90269b6b82f9aa5f0e4d8f5efdc66b7e16f6a278d0"
LEGACY_LIST_SHA = "73a920f760b0b4d817ef0931c36f6d53d1aeeaba818cdf1be6b272072f0cebce"
# Legacy scalar/list wrapper: AISBench 42bb6858 (2026-01-19 release).


class Algorithm(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        call = node.value
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "logger"):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id in ("patterns", "cushion_patterns") for t in node.targets):
            return None
        return self.generic_visit(node)


def algorithm_digest(node):
    node = Algorithm().visit(copy.deepcopy(node))
    node.decorator_list = []
    # #180: ast.dump omits empty optional fields on tested Python 3.14, unlike
    # service Python 3.12. Serialize semantic fields ourselves across versions.
    def canonical(value):
        if isinstance(value, ast.AST):
            return [type(value).__name__, {key: canonical(item) for key, item in ast.iter_fields(value)
                                         if item is not None and item != []}]
        if isinstance(value, list):
            return [canonical(item) for item in value]
        return value
    return hashlib.sha256(json.dumps(canonical(node), sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def pattern_literal(node, options):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(pattern_literal(v, options) for v in node.values)
    if (isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name)
            and node.value.id == "options" and node.conversion == -1 and node.format_spec is None):
        return options
    raise ValueError("unsupported pattern expression; benchmark code was not executed")


def config_contract(text):
    """#179: model and dataset postprocessors have different schemas/order.

    The old scanner treated every pred_postprocessor container as an eval_cfg,
    then tried to parse the missing evaluator on a perfectly valid model dict.
    Resolve simple top-level aliases without executing any archived statement.
    """
    tree = ast.parse(text)
    bindings = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    def resolve(node, seen=()):
        if isinstance(node, ast.Name) and node.id in bindings:
            if node.id in seen:
                raise ValueError("cyclic archived configuration alias: " + node.id)
            return resolve(bindings[node.id], (*seen, node.id))
        return node
    def mapping(node):
        node = resolve(node)
        if isinstance(node, ast.Dict):
            return {k.value if isinstance(k, ast.Constant) and isinstance(k.value, str) else None: v
                    for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            return {k.arg: k.value for k in node.keywords}
        return {}
    specs, model_specs = set(), set()
    def type_name(node):
        node = resolve(node)
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value.rsplit(".", 1)[-1]
        raise ValueError("nonliteral archived scoring type: " + (ast.dump(node)[:180] if node else "missing type"))
    def literal(node):
        return ast.literal_eval(resolve(node))
    for node in ast.walk(tree):
        fields = mapping(node)
        # Model processing is applied BEFORE dataset answer extraction. Do not
        # silently skip it, and never mistake its missing evaluator for a type.
        abbr = resolve(fields.get("abbr"))
        if isinstance(abbr, ast.Constant) and abbr.value == "vllm-api-stream-chat":
            if None in fields:
                raise ValueError("dynamic archived model mapping")
            post_node = fields.get("pred_postprocessor")
            if post_node is None:
                model_specs.add(("identity", "", ""))
                continue
            post = mapping(post_node)
            name = type_name(post.get("type"))
            if name != "extract_non_reasoning_content" or set(post) - {"type", "think_start_token", "think_end_token"}:
                raise ValueError("unsupported archived model postprocessor: " + name)
            start = literal(post["think_start_token"]) if "think_start_token" in post else "<think>"
            end = literal(post["think_end_token"]) if "think_end_token" in post else "</think>"
            if (start, end) != ("<think>", "</think>"):
                raise ValueError("unsupported archived reasoning delimiters")
            model_specs.add((name, start, end))
            continue
        if "pred_postprocessor" not in fields or "evaluator" not in fields:
            continue
        evaluator = mapping(fields["evaluator"])
        if None in fields or set(evaluator) != {"type"}:
            raise ValueError("unsupported archived evaluator mapping")
        if type_name(evaluator.get("type")) != "LongBenchv2Evaluator":
            raise ValueError("archived evaluator is not LongBenchv2Evaluator")
        post = mapping(fields["pred_postprocessor"])
        name = type_name(post.get("type"))
        if set(post) - {"type", "options", "cushion"}:
            raise ValueError("unrecognized postprocessor options")
        options = literal(post["options"]) if "options" in post else None
        cushion = literal(post["cushion"]) if "cushion" in post else True
        if options != "ABCD" or type(cushion) is not bool:
            raise ValueError("unsupported archived option contract")
        specs.add((name, options, cushion))
    return specs, model_specs


def config_spec(text):
    """Compatibility helper returning only the explicitly scoped dataset spec."""
    return config_contract(text)[0]


def scorer_profile(root, spec, model_spec=("identity", "", "")):
    name, options, cushion = spec
    post = root / "utils/postprocess/text_postprocessors.py"
    evaluator = root / "datasets/longbenchv2.py"
    definitions = {n.name: n for n in ast.parse(post.read_text()).body if isinstance(n, ast.FunctionDef)}
    for key in {name, "first_option_postprocess"}:
        if key not in definitions or algorithm_digest(definitions[key]) != ALGORITHMS.get(key):
            actual = algorithm_digest(definitions[key]) if key in definitions else "missing"
            raise ValueError(f"unrecognized local postprocessor: {key}; canonical_sha256={actual}; source={post}")
    klass = next(n for n in ast.parse(evaluator.read_text()).body
                 if isinstance(n, ast.ClassDef) and n.name == "LongBenchv2Evaluator")
    method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "score")
    if algorithm_digest(method) != ALGORITHMS["score"]:
        raise ValueError("unrecognized local evaluator")
    lists = {}
    for n in definitions["first_option_postprocess"].body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("patterns", "cushion_patterns"):
            if not isinstance(n.value, ast.List):
                raise ValueError("pattern list is not literal")
            lists[n.targets[0].id] = [pattern_literal(x, options) for x in n.value.elts]
    patterns = lists["patterns"] + (lists["cushion_patterns"] if cushion else [])
    if len(patterns) > 100 or any(len(p) > 512 for p in patterns):
        raise ValueError("unexpected regex size")
    for pattern in patterns:
        re.compile(pattern)
    source_files = [post, evaluator]
    model_name, start, end = model_spec
    if model_name != "identity":
        model_source = root / "utils/postprocess/model_postprocessors.py"
        functions = {n.name: n for n in ast.parse(model_source.read_text()).body if isinstance(n, ast.FunctionDef)}
        function = functions[model_name]
        if model_name != "extract_non_reasoning_content" or algorithm_digest(function) not in {ALGORITHMS[model_name], LEGACY_MODEL_SHA}:
            raise ValueError("unrecognized local model postprocessor: " + model_name)
        # January 2026 release uses a list wrapper; scalar-string semantics are
        # the same, but verify the wrapper instead of silently dropping it.
        for decorator in function.decorator_list:
            if isinstance(decorator, ast.Name) and decorator.id == "list_decorator":
                if "list_decorator" not in functions or algorithm_digest(functions["list_decorator"]) != LEGACY_LIST_SHA:
                    raise ValueError("unrecognized local model list wrapper")
            elif not (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                      and decorator.func.attr == "register_module" and isinstance(decorator.func.value, ast.Name)
                      and decorator.func.value.id == "TEXT_POSTPROCESSORS"):
                raise ValueError("unrecognized local model decorator")
        source_files.append(model_source)
    return dict(name=name, options=options, cushion=cushion, patterns=patterns,
                cushion_start=len(lists["patterns"]),
                model_postprocessor=dict(name=model_name, think_start_token=start, think_end_token=end),
                source_sha256={str(p): sha(p) for p in source_files},
                source_scope="currently retained benchmark source, not historical loaded-process proof")


def extract(text, profile):
    model = profile.get("model_postprocessor", {"name": "identity"})
    if model["name"] == "extract_non_reasoning_content":
        start, end = model["think_start_token"], model["think_end_token"]
        if start not in text and end in text:
            text = text.split(end)[-1].strip()
        else:
            text = re.sub(rf'{start}(.*?){end}', '', text, flags=re.DOTALL).strip()
    elif model["name"] != "identity":
        raise ValueError("unsupported model postprocessor")
    if profile["name"] == "first_option_postprocess_v1":
        text = text[-200:]
    text = text.strip()
    for index, pattern in enumerate(profile["patterns"]):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            outputs = match.group(1) if match.group(1) is not None and match.group(1) != "" else match.group(0)
            for option in profile["options"]:
                if option in outputs:
                    return dict(answer=option, pattern_index=index,
                                cushion=index >= profile["cushion_start"], match_span=list(match.span()))
    return dict(answer="", pattern_index=None, cushion=False, match_span=None)


def known_runs(shared):
    runs = {}
    problems = []
    for path in sorted(shared.glob("oscar-benchmark-evidence-*.json")):
        try:
            data = json.loads(path.read_text())
            if data.get("schema") != 1 or data.get("plan_sha256") != collector.PLAN:
                raise ValueError("collection identity mismatch")
            for run in data["runs"]:
                runs.setdefault(run["run"], {})[run["bundle_sha256"]] = run
        except (OSError, ValueError, KeyError) as error:
            problems.append(dict(path=str(path), error=str(error)))
    return runs, problems


def checked_read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("saved file changed since collection: " + str(path))
    return raw


def collect(shared, output):
    runs, problems = known_runs(shared)
    scored, cases, sources = [], {}, {}
    for side, names in collector.RUNS.items():
        for name, expected_score in names.items():
            versions = list(runs.get(name, {}).values())
            row = dict(run=name, side=side, status="unavailable")
            scored.append(row)
            try:
                if len(versions) != 1:
                    raise ValueError("missing/conflicting saved collection")
                run = versions[0]
                selected = collector.select_predictions(run)
                if selected is None:
                    raise ValueError("no unique prediction file")
                folder = Path(run["folder"])
                path = folder / selected["path"]
                data = checked_read(path, selected["sha256"])
                rows = [json.loads(line) for line in data.splitlines() if line.strip()] if path.suffix == ".jsonl" else json.loads(data)
                raw_records = list(collector.records(rows))
                if [collector.normalize(*r) for r in raw_records] != selected["records"]:
                    raise ValueError("raw records differ from authenticated collection")
                parsed = []
                for (_, raw, key), normalized in zip(raw_records, selected["records"]):
                    text = collector.response_text(raw[key])
                    gold = raw.get("gold")
                    if isinstance(gold, list) and len(gold) == 1:
                        gold = gold[0]
                    if not isinstance(text, str) or gold not in ("A", "B", "C", "D"):
                        raise ValueError("unsupported saved prediction/reference shape")
                    prompt = raw[normalized["prompt_field"]]
                    identity = normalized["prompt_sha256"]
                    case = dict(prompt_sha256=identity, prompt=prompt, gold=gold)
                    if identity in cases and cases[identity] != case:
                        raise ValueError("conflicting prompt/gold")
                    cases[identity] = case
                    parsed.append((text, gold, identity))
                specs, model_specs = set(), set()
                configs = {}
                for item in run["files"]:
                    if item["path"].endswith(".py"):
                        file = folder / item["path"]
                        raw = checked_read(file, item["sha256"])
                        try:
                            dataset_specs, file_model_specs = config_contract(raw.decode())
                        except (ValueError, TypeError, SyntaxError) as error:
                            raise ValueError(f"{item['path']}: {error}") from error
                        specs.update(dataset_specs)
                        model_specs.update(file_model_specs)
                        configs[str(file)] = item["sha256"]
                if len(specs) != 1:
                    raise ValueError("no unique supported archived scoring configuration")
                if len(model_specs) != 1:
                    raise ValueError("no unique archived vllm-api-stream-chat model postprocessor")
                roots = [p / "ais_bench/benchmark" for p in folder.parents
                         if (p / "ais_bench/benchmark").is_dir()]
                if not roots:
                    roots = sorted(Path("/workspace").glob("*/ais_bench/benchmark"))
                if len(roots) != 1:
                    raise ValueError("cannot bind unique benchmark source root to run folder")
                profile = scorer_profile(roots[0], next(iter(specs)), next(iter(model_specs)))
                identity = digest({k: profile[k] for k in ("name", "options", "cushion", "patterns", "cushion_start", "model_postprocessor")})
                sources[identity] = profile
                details = [dict(prompt_sha256=key, gold=gold, **extract(text, profile),
                                chars=len(text), open_think="<think>" in text and "</think>" not in text)
                           for text, gold, key in parsed]
                for detail in details:
                    detail["correct"] = int(detail["answer"] == detail["gold"])
                accuracy = 100 * sum(r["correct"] for r in details) / len(details)
                row.update(status="reproduced" if abs(accuracy - expected_score) < 1e-8 else "score_mismatch",
                           source_profile=identity, archived_config_sha256=configs,
                           prediction_sha256=selected["sha256"], accuracy=accuracy,
                           historical_accuracy=expected_score, details=details,
                           cushion_answers=sum(r["cushion"] for r in details),
                           missing_answers=sum(not r["answer"] for r in details),
                           unfinished_think_markers=sum(r["open_think"] for r in details))
                if any(sha(Path(p)) != h for p, h in {str(path): selected["sha256"], **configs,
                                                     **profile["source_sha256"]}.items()):
                    raise ValueError("inputs changed during scoring")
            except (OSError, ValueError, KeyError, TypeError, StopIteration, SyntaxError) as error:
                row.update(status="unavailable", error=f"{type(error).__name__}: {error}")
    snapshot = dict(schema=1, plan_sha256=collector.PLAN, tool_sha256=sha(Path(__file__)), runs=scored, profiles=sources,
                    cases=cases, discovery_problems=problems, scope="offline saved-answer analysis; no inference")
    destination = shared / ("oscar-scored-evidence-" + uuid.uuid4().hex + ".json")
    save(destination, snapshot)
    merged, all_cases = {}, {}
    for file in sorted(shared.glob("oscar-scored-evidence-*.json")):
        value = json.loads(file.read_text())
        if (value.get("schema") != 1 or value.get("plan_sha256") != collector.PLAN
                or value.get("tool_sha256") != snapshot["tool_sha256"]):
            continue
        for key, case in value["cases"].items():
            if collector.digest(case["prompt"]) != key or (key in all_cases and all_cases[key] != case):
                raise ValueError("shared prompt identity conflict")
            all_cases[key] = case
        for row in value["runs"]:
            if row["status"] == "reproduced":
                merged.setdefault(row["run"], {})[digest(row["details"])] = row
    usable = {key: next(iter(values.values())) for key, values in merged.items() if len(values) == 1}
    comparisons = []
    if len(usable) == 20:
        indexed = {key: {r["prompt_sha256"]: r for r in row["details"]} for key, row in usable.items()}
        keysets = [set(v) for v in indexed.values()]
        if any(s != keysets[0] or len(s) != 127 for s in keysets):
            raise ValueError("scored question sets differ")
        for key in sorted(keysets[0]):
            counts = {side: sum(indexed[r][key]["correct"] for r in names) for side, names in collector.RUNS.items()}
            comparisons.append(dict(prompt_sha256=key, **counts, change=counts["new"] - counts["old"]))
    result = dict(snapshot=str(destination), runs=[{k: v for k, v in r.items() if k != "details"} for r in scored],
                  reproduced_runs=len(usable), cases=len(all_cases), per_question=comparisons,
                  scoring_profiles=sorted({r["source_profile"] for r in usable.values()}),
                  note="Per-question claims require reproduced aggregate scores; source availability is namespace-dependent")
    result["by_side"] = {}
    result["local_issues"] = {}
    result["namespace_missing_runs"] = {}
    for side, names in collector.RUNS.items():
        local = [usable[n] for n in names if n in usable]
        result["by_side"][side] = dict(reproduced_runs=len(local),
            mean_accuracy=sum(r["accuracy"] for r in local) / len(local) if local else None,
            cushion_answers=sum(r["cushion_answers"] for r in local),
            missing_answers=sum(r["missing_answers"] for r in local),
            unfinished_think_markers=sum(r["unfinished_think_markers"] for r in local))
        issues = [r for r in scored if r["side"] == side and r["status"] != "reproduced"]
        missing = [r for r in issues if r.get("error", "").startswith("FileNotFoundError:")]
        result["namespace_missing_runs"][side] = len(missing)
        result["local_issues"][side] = [{k: r.get(k) for k in
            ("run", "status", "error", "accuracy", "historical_accuracy")} for r in result["runs"]
            if r["side"] == side and r["status"] != "reproduced"
            and not r.get("error", "").startswith("FileNotFoundError:")][:2]
    save(output / "benchmark.json", result)
    save(output / "retained-prompts.json", all_cases)
    return result, all_cases
