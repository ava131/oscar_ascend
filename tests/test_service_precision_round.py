"""Archive #180/#181: evidence selection, JSONL framing and explicit protocol."""
import json
import os
import re
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import service_precision_round as roundtrip


class Tokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return [int(messages[0]["content"])] * 9

    def encode(self, text, **kwargs):
        return [ord(c) % 80 for c in text] or [1]


def selection_fixture():
    history = {"changes": [], "cases": {}}
    evidence = {"counts": {}, "texts": {}}
    for i, (old, new) in enumerate(((9, 1), (8, 2), (1, 7), (10, 10))):
        key = str(i + 1)
        history["changes"].append(dict(prompt_sha256=key, old=old))
        history["cases"][key] = dict(prompt=[dict(role="HUMAN", prompt=key)], gold="B")
        evidence["counts"][key] = new
        evidence["texts"][key] = (roundtrip.probe.digest("text"), "text" * 40)
    return history, evidence


def test_selection_is_original_score_based_and_order_independent():
    history, evidence = selection_fixture()
    cfg = dict(max_model_len=30000, max_num_batched_tokens=16384, use_native_token_budget=False)
    first, rejected = roundtrip.prepare_cases(Tokenizer(), history, evidence, cfg)
    evidence["counts"] = dict(reversed(list(evidence["counts"].items())))
    second, _ = roundtrip.prepare_cases(Tokenizer(), history, evidence, cfg)
    assert first == second and not rejected
    assert [c["category"] for c in first] == ["drop", "drop", "gain", "stable", "synthetic_state_control"]
    assert len(first[-1]["prompt_token_ids"]) == 16388
    assert all(len(c["forced_token_ids"]) == 128 for c in first)
    assert "not historical wire" in first[0]["prefix_scope"]


def test_no_native_budget_guess_or_context_truncation():
    history, evidence = selection_fixture()
    cases, _ = roundtrip.prepare_cases(Tokenizer(), history, evidence, dict(max_model_len=20000))
    assert len(cases) == 4
    with pytest.raises(ValueError, match="insufficient drop"):
        roundtrip.prepare_cases(Tokenizer(), history, evidence, dict(max_model_len=1024))


def test_eos_in_forced_prefix_refused():
    history, evidence = selection_fixture()
    tokenizer = Tokenizer()
    tokenizer.eos_token_id = ord("t") % 80
    with pytest.raises(ValueError, match="insufficient drop"):
        roundtrip.prepare_cases(tokenizer, history, evidence, dict(max_model_len=20000))


def test_payload_preserves_supported_client_settings_and_1024():
    plan = dict(request_settings={"temperature": .01, "seed": 175, "concurrency": 12},
        generation_settings={"temperature": .02, "top_p": .8, "max_out_len": 1024})
    result = roundtrip.request_payload({"served_model_name": "qwen3.8"}, {"prompt_token_ids": [1, 2]}, plan)
    assert result == dict(model="qwen3.8", prompt=[1, 2], temperature=.02, seed=175, top_p=.8,
                         max_tokens=1024, stream=False, add_special_tokens=False)
    assert "logprobs" not in result


@pytest.mark.parametrize("generation", [{"unknown": True}, {"do_sample": False}])
def test_payload_does_not_guess_unsupported_semantics(generation):
    with pytest.raises(ValueError, match="unsupported"):
        roundtrip.request_payload({"served_model_name": "q"}, {"prompt_token_ids": [1]}, {"generation_settings": generation})


@pytest.mark.parametrize("enabled", [True, False])
def test_explicit_thinking_setting_is_applied_to_template_and_not_raw_id_payload(enabled):
    history, evidence = selection_fixture()
    evidence["plan"] = dict(generation_settings=dict(enable_thinking=enabled))
    calls = []
    tokenizer = Tokenizer()
    original = tokenizer.apply_chat_template
    def template(messages, **kwargs):
        calls.append(kwargs)
        return original(messages, **kwargs)
    tokenizer.apply_chat_template = template
    cases, _ = roundtrip.prepare_cases(tokenizer, history, evidence, dict(max_model_len=30000))
    assert len(calls) == 4 and all(row["enable_thinking"] is enabled for row in calls)
    payload = roundtrip.request_payload(dict(served_model_name="q"), cases[0], evidence["plan"])
    assert "enable_thinking" not in payload and payload["prompt"] == cases[0]["prompt_token_ids"]
    assert payload["max_tokens"] == 1024


def test_evidence_uses_raw_original_predictions(tmp_path, monkeypatch):
    history, _ = selection_fixture()
    history["cases"] = {str(i): dict(gold="B") for i in range(127)}
    history["profile"] = {k: "same" for k in roundtrip.questions.PROFILE_FIELDS}
    plan = dict(profile=history["profile"], max_out_len=1024, client_config_sha256="client", question_set_sha256="questions")
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    rows = [dict(prompt_sha256=str(i), gold="B", prediction="answer " + str(i)) for i in range(127)]
    monkeypatch.setattr(roundtrip.collector, "records", lambda values: ((str(i), r, "prediction") for i, r in enumerate(values)))
    monkeypatch.setattr(roundtrip.collector, "normalize", lambda _, r, field: r)
    monkeypatch.setattr(roundtrip.scorer, "extract", lambda text, profile: dict(answer="B"))
    report = dict(status="completed", planned_runs=10, questions_per_run=127, max_out_len=1024,
        client_config_sha256="client", question_set_sha256="questions", runs=[])
    for i in range(10):
        path = tmp_path / f"raw-{i}.json"
        path.write_text(json.dumps(rows))
        report["runs"].append(dict(prediction=str(path), prediction_sha256=roundtrip.probe.sha(path), original_metrics={"accuracy": 100}))
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report))
    result = roundtrip.benchmark_evidence(source, history)
    assert set(result["counts"].values()) == {10}
    assert len(result["texts"]) == 127
    report["runs"][1] = report["runs"][0]
    source.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicate"):
        roundtrip.benchmark_evidence(source, history)


def unicode_benchmark_fixture(tmp_path, suffix=".jsonl", newline=b"\n"):
    """Real prediction records and original scorer, without a model or NPU."""
    from test_accuracy_score_audit import PROFILE

    profile = deepcopy(PROFILE)
    separators = "NEL\x85LS\u2028PS\u2029escaped\nline\rreturn"
    history = dict(profile=profile, cases={})
    rows, expected_texts, expected_counts = [], {}, {}
    for index in range(127):
        prompt = [dict(role="SYSTEM", prompt="Read " + separators),
                  dict(role="HUMAN", prompt=f"Question {index}: " + separators)]
        text = ("<think>Literal separators " + separators + " in analysis.</think>\n"
                + f"The correct answer is ({'A' if index % 3 == 0 else 'B'})")
        key = roundtrip.collector.digest(prompt)
        history["cases"][key] = dict(prompt=prompt, gold="B")
        rows.append(dict(prompt=prompt, gold=["B"], prediction=text,
                         finish_reason="stop", usage=dict(completion_tokens=64)))
        expected_texts[key] = (roundtrip.probe.digest(text), text)
        expected_counts[key] = 0 if index % 3 == 0 else 10
    plan = dict(profile=profile, max_out_len=1024,
                client_config_sha256="client", question_set_sha256="questions")
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    report = dict(status="completed", planned_runs=10, questions_per_run=127, max_out_len=1024,
                  client_config_sha256="client", question_set_sha256="questions",
                  endpoint=dict(host_ip="127.0.0.1", host_port=9090, model="qwen3.8"), runs=[])
    for index in range(10):
        path = tmp_path / f"raw-{index}{suffix}"
        if suffix == ".jsonl":
            data = newline.join(json.dumps(row, ensure_ascii=False).encode("utf-8") for row in rows) + newline
        else:
            data = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
        path.write_bytes(data)
        report["runs"].append(dict(prediction=str(path), prediction_sha256=roundtrip.probe.sha(path),
                                   original_metrics=dict(accuracy=100 * 84 / 127)))
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report))
    return source, history, report, expected_texts, expected_counts


@pytest.mark.parametrize("suffix,newline", [
    (".jsonl", b"\n"), (".jsonl", b"\r\n"), (".json", b"\n"),
], ids=["jsonl-lf", "jsonl-crlf", "json-document"])
def test_benchmark_unicode_separators_preserve_original_evidence(tmp_path, suffix, newline):
    source, history, report, texts, counts = unicode_benchmark_fixture(tmp_path, suffix, newline)
    protected = {str(path): roundtrip.probe.sha(path) for path in tmp_path.iterdir()}
    result = roundtrip.benchmark_evidence(source, history)
    assert result["protected"] == protected
    assert result["texts"] == texts
    assert result["counts"] == counts
    assert result["endpoint"] == report["endpoint"]
    assert sum(result["counts"].values()) == 840
    audit = result["output_audit"]
    assert audit["n"] == 1270
    assert audit["finish_reasons"] == {"stop": 1270}
    assert audit["recorded_completion_tokens"] == dict(min=64, max=64, mean=64)
    assert audit["output_forms"] == {"post_think_required_answer_sentence": 1270}
    assert audit["marker_counts"] == dict(no_end=0, with_start=1270, with_end=1270)
    assert {str(path): roundtrip.probe.sha(path) for path in tmp_path.iterdir()} == protected
    roundtrip.verify(result["protected"])


@pytest.mark.parametrize("malformed", [
    b'{"padding": "' + b"x" * 115 + b'", "prediction": "truncated',
    b'{"prompt": "valid", "prediction": }',
], ids=["truncated-string", "invalid-value"])
def test_malformed_benchmark_jsonl_reports_physical_record_without_repair(tmp_path, malformed):
    source, history, report, _, _ = unicode_benchmark_fixture(tmp_path)
    path = Path(report["runs"][0]["prediction"])
    records = path.read_bytes().split(b"\n")
    records[6] = malformed
    raw = b"\n".join(records)
    path.write_bytes(raw)
    report["runs"][0]["prediction_sha256"] = roundtrip.probe.sha(path)
    source.write_text(json.dumps(report))
    with pytest.raises(ValueError) as caught:
        roundtrip.benchmark_evidence(source, history)
    message = str(caught.value)
    assert str(path) in message
    assert re.search(r"record\D+7\b", message, re.IGNORECASE)
    assert "line" in message.lower() and "column" in message.lower()
    assert path.read_bytes() == raw


def test_unicode_benchmark_hash_mismatch_is_not_hidden(tmp_path):
    source, history, report, _, _ = unicode_benchmark_fixture(tmp_path)
    path = Path(report["runs"][0]["prediction"])
    raw = path.read_bytes() + b"\n"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="changed benchmark predictions"):
        roundtrip.benchmark_evidence(source, history)
    assert path.read_bytes() == raw


def test_malformed_whole_json_reports_evidence_path(tmp_path):
    source = tmp_path / "report.json"
    raw = b'{"status": "unterminated'
    source.write_bytes(raw)
    with pytest.raises(ValueError) as caught:
        roundtrip.read_json(source, {})
    assert str(source) in str(caught.value)
    assert "line" in str(caught.value).lower() and "column" in str(caught.value).lower()
    assert source.read_bytes() == raw


def test_remapped_shared_mount_retains_unique_run_binding(tmp_path):
    root = tmp_path / "oscar-longbench-rerun-unique"
    root.mkdir()
    (root / "raw.json").write_text("[]")
    assert roundtrip.remap_prediction("/old/mount/oscar-longbench-rerun-unique/raw.json", root) == root / "raw.json"
    with pytest.raises(ValueError, match="unavailable"):
        roundtrip.remap_prediction("/old/other-run/raw.json", root)


def test_input_mutation_is_not_hidden(tmp_path):
    path = tmp_path / "input"
    path.write_text("before")
    protected = {str(path): roundtrip.probe.sha(path)}
    roundtrip.verify(protected)
    path.write_text("after")
    with pytest.raises(ValueError, match="changed"):
        roundtrip.verify(protected)


def test_duplicate_rank_traces_rejected(tmp_path):
    for name in ("pid-a", "pid-b"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "trace.json").write_text(json.dumps(dict(records=[dict(rank=0)])))
    with pytest.raises(ValueError, match="duplicate real collector"):
        roundtrip.trace_directories(tmp_path)


def test_injection_is_opt_in_and_uses_absolute_helper(tmp_path):
    directory = roundtrip.injection_directory(tmp_path)
    source = (directory / "sitecustomize.py").read_text()
    assert "if os.environ.get('OSCAR_SERVICE_TRACE_PLAN')" in source
    assert str(roundtrip.ROOT / "tools/service_trace_runtime.py") in source
    compile(source, "sitecustomize.py", "exec")


def test_failure_prints_machine_readable_summary_without_runtime_prompt(tmp_path, monkeypatch, capsys):
    def fail(args, output, report):
        raise ValueError("saved service config unavailable")
    monkeypatch.setattr(roundtrip, "execute", fail)
    assert roundtrip.main(["--shared-dir", str(tmp_path), "--benchmark-report", str(tmp_path / "source.json")]) == 1
    line = capsys.readouterr().out.strip()
    result = json.loads(line.removeprefix("SERVICE_CHECK_DONE "))
    assert result["status"] == "failed" and "unavailable" in result["error"]
    assert Path(result["report"]).exists()


def test_evidence_failure_preserves_phase_context_traceback_and_compact_summary(tmp_path, monkeypatch, capsys):
    import fcntl

    source = tmp_path / "predictions.jsonl"
    raw = b'{}\n{}\n{"prediction": "truncated'
    source.write_bytes(raw)

    def fail(args, output, report):
        # Main must own the real shared lock before entering preparation.
        with (args.shared_dir / ".oscar-service-check.lock").open("a") as competing:
            with pytest.raises(BlockingIOError):
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roundtrip.checkpoint(report, output, "benchmark_evidence")
        roundtrip.parse_evidence_json(source.read_bytes(), source, json_lines=True)

    monkeypatch.setattr(roundtrip, "execute", fail)
    assert roundtrip.main(["--shared-dir", str(tmp_path), "--benchmark-report", str(source)]) == 1
    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert lines[0] == "SERVICE_CHECK_PHASE benchmark_evidence"
    assert len(lines) == 2 and lines[-1].startswith("SERVICE_CHECK_DONE ")
    assert len(lines[-1]) < 24000
    summary = json.loads(lines[-1].removeprefix("SERVICE_CHECK_DONE "))
    report_path = Path(summary["report"])
    saved = json.loads(report_path.read_bytes())
    assert summary["status"] == saved["status"] == "failed"
    assert summary["phase"] == saved["phase"] == "benchmark_evidence"
    assert summary["error_context"] == saved["error_context"]
    context = saved["error_context"]
    assert context["path"] == str(source) and context["format"] == "JSONL"
    assert context["record"] == 3 and context["line"] == 1 and context["column"] > 0
    assert "Unterminated string" in context["reason"]
    trace_path = Path(summary["error_traceback"])
    assert trace_path == report_path.parent / "error-traceback.log"
    trace = trace_path.read_text()
    assert "JSONDecodeError" in trace and "EvidenceJSONError" in trace
    assert "direct cause" in trace and "JSONL physical record 3" in trace
    assert trace in captured.err
    assert summary["arms"] == [] and summary["quality_acceptance"] == "not_measured"
    assert source.read_bytes() == raw
    # The failed run releases ownership so a corrected rerun can start.
    with (tmp_path / ".oscar-service-check.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_confirmed_install_command_resolves_same_pipeline(tmp_path, monkeypatch):
    from tools import model_config, serving_variants, service_trace_identity
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "configs/target.json").write_text(json.dumps(dict(port=9090, devices=[4, 5, 6, 7])))
    monkeypatch.setattr(roundtrip, "ROOT", root)
    calls = []
    def model(config, require_model):
        calls.append(("model", require_model))
        return dict(config, model="resolved")
    def variant(config, name):
        calls.append(("variant", name))
        return dict(config, variant=name)
    monkeypatch.setattr(model_config, "apply_model_options", model)
    monkeypatch.setattr(serving_variants, "variant_config", variant)
    monkeypatch.setattr(service_trace_identity, "matching_compile_receipts", lambda config: ([], []))
    path, config, provenance = roundtrip.launch_configuration(SimpleNamespace(install_variant="candidate"), tmp_path)
    assert calls == [("model", True), ("variant", "candidate")]
    assert config["port"] == 9090 and config["devices"] == [4, 5, 6, 7]
    assert json.loads(path.read_text()) == config
    assert provenance["selection"] == "user_confirmed_install_command"


@pytest.fixture
def execution_round(tmp_path, monkeypatch):
    """Exercise the controller with CPU tensor files and no service/NPU imports.

    Device lifecycle helpers are replaced at their public boundary; plans,
    configuration protection, payloads and saved numerical comparisons are real.
    """
    import torch
    from oscar_ascend import rotations
    from tools import accuracy_diagnosis, npu_resources, service_probe, target_cli, service_trace_identity
    from tools.service_trace_runtime import validate_plan

    shared = tmp_path / "shared"
    shared.mkdir()
    output = shared / "oscar-service-check-fixture"
    output.mkdir()
    config = dict(devices=[4, 5, 6, 7], tensor_parallel_size=2,
                  host="127.0.0.1", port=9090, model="fixture-model",
                  served_model_name="qwen3.8", max_model_len=30000,
                  max_num_batched_tokens=16, use_native_token_budget=False,
                  enable_prefix_caching=True, num_speculative_tokens=3,
                  model_resolution=dict(model="fixture-model", mode="native"),
                  enforce_eager=False, phase_timeout_seconds=10)
    source = tmp_path / "saved-service-config.json"
    source.write_text(json.dumps(config))
    provenance = dict(protected_sha256={str(source): roundtrip.probe.sha(source)}, compile_receipts=[])
    monkeypatch.setattr(roundtrip, "launch_configuration", lambda args, output: (source, dict(config), provenance))
    monkeypatch.delenv("OSCAR_STARTUP_CPU_THREADS", raising=False)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    manifest = build_dir / "build_manifest.json"
    manifest.write_text(json.dumps(dict(sha256={})))
    (build_dir / "oscar_build_signature.json").write_text("{}")
    monkeypatch.setenv("OSCAR_BUILD_MANIFEST", str(manifest))
    history, evidence = selection_fixture()
    history["sources"] = {}
    evidence.update(protected={}, report=str(tmp_path / "benchmark.json"), endpoint=dict(host_ip="127.0.0.1", host_port=9090),
                    plan=dict(request_settings=dict(seed=175, concurrency=12),
                              generation_settings=dict(max_out_len=1024, temperature=.01, top_p=.9)))
    monkeypatch.setattr(roundtrip.questions, "historical", lambda directory: history)
    monkeypatch.setattr(roundtrip, "benchmark_evidence", lambda path, old: evidence)
    monkeypatch.setattr(service_probe, "load_tokenizer", lambda model: Tokenizer())
    monkeypatch.setattr(service_probe, "_assert_port_free", lambda host, port: None)
    monkeypatch.setattr(accuracy_diagnosis, "service_checkout",
                        lambda root, output, manifest: dict(root=str(root), revision="fixture-revision"))
    monkeypatch.setattr(accuracy_diagnosis, "service_pythonpath", lambda checkout: str(roundtrip.ROOT))
    monkeypatch.setattr(accuracy_diagnosis, "check_service_imports", lambda *args: dict(status="passed"))
    monkeypatch.setattr(roundtrip, "validate_isolated_build", lambda *args: dict(status="passed"))
    monkeypatch.setattr(target_cli, "target_env", lambda config, environment=None: dict(environment or {}))
    monkeypatch.setattr(rotations, "rotation_matrix_digest", lambda value: value["matrix"])
    monkeypatch.setattr(rotations, "checkpoint_identity", lambda model: (None, None, "fixture-checkpoint"))
    for matrix in (roundtrip.probe.OLD, roundtrip.probe.NEW):
        torch.save(dict(matrix=matrix), shared / f"oscar-{matrix}.pt")

    def repackage(artifact, directory, config):
        directory.mkdir()
        path = directory / "rotation.pt"
        torch.save(artifact, path)
        return path
    monkeypatch.setattr(roundtrip.probe, "repackage", repackage)
    state = SimpleNamespace(events=[], launches=[], requests=[], commands=[],
                            fault=None, fault_arm="native_a", source=source,
                            output=output, shared=shared, config=config,
                            evidence=evidence, model_checks=[], model_identity_calls=[])
    def portable_model_identity(model):
        state.model_identity_calls.append(model)
        return dict(identity_sha256="f" * 64, scope="CPU fixture model content", model_dir=model)
    def verify_model_identity(receipt, *, full=True):
        assert receipt["identity_sha256"] == "f" * 64
        state.model_checks.append(full)
    monkeypatch.setattr(service_trace_identity, "portable_model_identity", portable_model_identity)
    monkeypatch.setattr(service_trace_identity, "verify_model_identity", verify_model_identity)

    def argv(current):
        # A PT change is allowed, but every service argument remains frozen.
        result = ["vllm", "serve", current["model"], "--port", str(current["port"]),
                  "--enable-prefix-caching", "--num-speculative-tokens", str(current["num_speculative_tokens"]),
                  "--max-num-batched-tokens", str(current["max_num_batched_tokens"]),
                  "--enforce-eager=" + str(current["enforce_eager"])]
        if state.fault == "argv_drift" and "rotation_artifact" in current:
            result.append("--changed-argument")
        return result
    monkeypatch.setattr(target_cli, "serve_argv", argv)

    def command(checkout, effective, native, expected):
        state.commands.append(dict(native=native, argv=list(expected)))
        return list(expected)
    monkeypatch.setattr(accuracy_diagnosis, "service_command", command)

    def write_trace(directory, name, plan):
        if state.fault == "no_capture" and name == state.fault_arm:
            return
        base = 0 if name.startswith("native") else 1 if name.startswith("old") else 2
        if name.endswith("_b"):
            base += .125
        for rank in range(config["tensor_parallel_size"]):
            root = directory / "numerical" / f"rank-{rank}-pid-fixture"
            root.mkdir(parents=True)
            keys, records = [], []
            for i, case in enumerate(plan["cases"]):
                key = dict(case=case["case"], phase="prefill", step=0, layer=3,
                           boundary="attention_output", rank=rank)
                keys.append(key)
                tensor = torch.tensor([base + i, base + i + 1], dtype=torch.float32)
                if state.fault == "nonfinite" and name == state.fault_arm:
                    tensor[0] = float("nan")
                path = root / f"tensor-{i}.pt"
                torch.save(tensor, path)
                records.append(dict(**key, status="captured",
                    input_token_ids_sha256=roundtrip.probe.digest(case["prompt_token_ids"]),
                    positions_sha256=roundtrip.probe.digest(list(range(len(case["prompt_token_ids"])))),
                    logical_metadata_sha256=roundtrip.probe.digest(dict(qlen=len(case["prompt_token_ids"]))),
                    tensor=dict(path=path.name, sha256=roundtrip.probe.sha(path), shape=[2], dtype="torch.float32")))
            trace_status = state.fault.removeprefix("capture_") if state.fault in {"capture_partial", "capture_failed"} and name == state.fault_arm else "completed"
            natural_cases = {case["case"]: f"natural-request-{i}" for i, case in enumerate(plan["cases"])
                             if case["category"] != "synthetic_state_control"}
            if state.fault == "missing_natural_metadata" and name == state.fault_arm:
                natural_cases = {}
            (root / "trace.json").write_text(json.dumps(dict(schema_version=1, status=trace_status,
                metadata=dict(rank=rank, oscar_enabled=not name.startswith("native"), scope="CPU fixture bounded captures",
                    allow_natural_repeat=True, natural_repeat_cases=natural_cases,
                    ordinary_request_ids=[f"ordinary-{i}" for i in range(12)] if plan.get("phase_file") else []),
                expected_keys=keys, records=records)))

    @contextmanager
    def server(current, effective, *, log_dir, lifecycle, native, quiet, command):
        name = log_dir.name
        plan_path = Path(os.environ["OSCAR_SERVICE_TRACE_PLAN"])
        plan = validate_plan(json.loads(plan_path.read_text()))
        state.events.append((name, "start"))
        state.launches.append(dict(name=name, native=native, config=dict(current),
                                   plan=plan, command=command, trace_dir=os.environ["OSCAR_SERVICE_TRACE_DIR"]))
        try:
            yield SimpleNamespace(name=name)
        finally:
            write_trace(log_dir, name, plan)
            lifecycle["cleanup_complete"] = not (state.fault == "cleanup" and name == state.fault_arm)
            state.events.append((name, "cleanup"))
            if state.fault == "changed_config" and name == state.fault_arm:
                source.write_text("changed during service")
            if state.fault == "changed_plan" and name == state.fault_arm:
                plan_path.write_text("changed during service")
    monkeypatch.setattr(service_probe, "managed_server", server)

    def request(server, payload, *, label, timeout, quiet):
        state.requests.append(dict(arm=server.name, payload=payload, label=label))
        if state.fault == "http" and server.name == state.fault_arm:
            return dict(error="fixture service failed", choices=[])
        text = "The correct answer is (B)" if label.startswith("natural_") else "diagnostic output"
        return dict(choices=[dict(text=text, finish_reason="stop")],
                    usage=dict(prompt_tokens=len(payload["prompt"]), completion_tokens=128))
    monkeypatch.setattr(service_probe, "request_with_deadline", request)

    def resources(config, *, log_dir):
        state.events.append((log_dir.name, "resources"))
        return dict(owner=log_dir.name)
    def release(config, before, *, log_dir, timeout):
        assert before["owner"] == log_dir.name
        state.events.append((log_dir.name, "release"))
        return dict(status="failed" if state.fault == "release" and log_dir.name == state.fault_arm else "passed")
    monkeypatch.setattr(npu_resources, "read_npu_resources", resources)
    monkeypatch.setattr(npu_resources, "wait_for_release", release)
    state.report = dict(status="running", report=str(output / "report.json"), arms=[])
    state.args = SimpleNamespace(shared_dir=shared, benchmark_report=tmp_path / "benchmark.json")
    state.run = lambda: roundtrip.execute(state.args, output, state.report)
    return state


def test_execute_runs_six_sequential_arms_with_real_saved_comparisons(execution_round):
    state = execution_round
    state.run()
    names = [name for name, _ in roundtrip.ARMS]
    assert [r["name"] for r in state.launches] == names
    assert state.events == [(name, event) for name in names for event in ("resources", "start", "cleanup", "release")]
    assert [r["native"] for r in state.launches] == [True, False, False, False, False, True]
    assert len(state.requests) == 54  # Five numerical + four ordinary controls per service.
    assert all(r["payload"]["max_tokens"] == 1024 and r["payload"]["temperature"] == .01
               and r["payload"]["seed"] == 175 and r["payload"]["top_p"] == .9 for r in state.requests)
    assert all("logprobs" not in r["payload"] for r in state.requests)
    assert all(r["argv"] == state.commands[0]["argv"] for r in state.commands)
    for launch in state.launches:
        assert launch["plan"]["mode"] == "force"
        assert launch["plan"]["allow_natural_repeat"] is True
        assert launch["plan"]["max_steps"] == 128 and launch["plan"]["requests_budget"] == 1024
        assert len(launch["plan"]["cases"]) == 5
        assert launch["plan"]["selected_steps"] == [0, 1, 7, 15, 31, 63, 127]
        assert all(len(case["forced_token_ids"]) == 128 for case in launch["plan"]["cases"])
        assert {k: v for k, v in launch["config"].items() if k != "rotation_artifact"} == state.config
        requests = [row for row in state.requests if row["arm"] == launch["name"]]
        labels = [case["case"] for case in launch["plan"]["cases"]]
        assert [row["label"] for row in requests] == labels + ["natural_" + label for label in labels[:4]]
        assert [row["payload"] for row in requests[5:]] == [row["payload"] for row in requests[:4]]
    assert state.report["status"] == "completed" and state.report["inputs_unchanged"] is True
    assert state.model_identity_calls == [state.config["model"]]
    assert state.model_checks == [False] * 6 + [True]
    assert state.report["comparison_contract"]["model"] == "f" * 64
    assert "model" not in state.report["comparison_contract"]["config"]
    assert state.report["comparison_contract"]["config"]["model_resolution"] == {"mode": "native"}
    assert len(state.report["comparisons"]) == 6  # Three contrasts on two ranks.
    for arm in state.report["arms"]:
        assert arm["natural_output_audit"]["n"] == 4
        assert arm["natural_output_audit"]["output_forms"] == {"required_answer_sentence": 4}
    for comparison in state.report["comparisons"]:
        saved = json.loads(Path(comparison["report"]).read_text())
        assert comparison["compared"] == 5 and comparison["status"] == "completed"
        assert saved["quality_acceptance"] == "not_measured"
        assert saved["pointwise"][0]["left_repeat"]["max_abs"] == pytest.approx(.125)
        assert saved["pointwise"][0]["cross"]["max_abs"] in (1., 2.)
    assert roundtrip.compact(state.report)["quality_acceptance"] == "not_measured"


@pytest.mark.parametrize("fault", ["cleanup", "release"])
def test_cleanup_or_resource_failure_withholds_later_services(execution_round, fault):
    state = execution_round
    state.fault = fault
    with pytest.raises(RuntimeError, match="cleanup/resource release failed"):
        state.run()
    assert len(state.launches) == 1
    assert state.events[-2:] == [("native_a", "cleanup"), ("native_a", "release")]


@pytest.mark.parametrize("fault,reason", [("no_capture", "no numerical capture"),
                                         ("capture_failed", "service/capture failed"),
                                         ("http", "service/capture failed")])
def test_missing_or_failed_capture_stops_expensive_services(execution_round, fault, reason):
    state = execution_round
    state.fault = fault
    with pytest.raises(RuntimeError, match=reason):
        state.run()
    assert len(state.launches) == 1
    assert state.report["arms"][0]["release"]["status"] == "passed"
    assert state.report["arms"][0]["server"]["cleanup_complete"] is True
    if fault == "http":
        assert state.report["arms"][0]["status"] == "failed"
        assert "HTTP response failed" in state.report["arms"][0]["error"]


def test_partial_capture_remains_partial_after_all_six_services(execution_round):
    state = execution_round
    state.fault = "capture_partial"
    state.run()
    assert len(state.launches) == 6
    assert state.report["status"] == "partial"
    assert state.report["arms"][0]["status"] == "partial"
    assert any(row["status"] == "partial" for row in state.report["comparisons"])


def test_nonfinite_tensor_fails_summary_even_when_services_complete(execution_round):
    state = execution_round
    state.fault = "nonfinite"
    state.run()
    assert all(arm["status"] == "completed" for arm in state.report["arms"])
    assert state.report["status"] == "failed"
    assert any(row["status"] == "failed" for row in state.report["comparisons"])


@pytest.mark.parametrize("fault", ["changed_config", "changed_plan"])
def test_changed_inputs_or_force_plan_withhold_later_services(execution_round, fault):
    state = execution_round
    state.fault = fault
    with pytest.raises(ValueError, match="protected input changed"):
        state.run()
    assert len(state.launches) == 1
    assert state.events[-1] == ("native_a", "release")


def test_pt_arm_cannot_change_saved_service_argv(execution_round):
    state = execution_round
    state.fault = "argv_drift"
    with pytest.raises(ValueError, match="changed saved service argv"):
        state.run()
    assert [r["name"] for r in state.launches] == ["native_a"]


def test_short_saved_answer_uses_attainable_trace_budget(execution_round):
    state = execution_round
    state.evidence["texts"]["1"] = (roundtrip.probe.digest("B"), "B")
    state.run()
    assert state.report["status"] == "completed"
    assert state.report["trace_budget"] == 1
    assert state.report["comparison_contract"]["trace_budget"] == 1
    assert state.report["comparison_contract"]["steps"] == [0]
    assert roundtrip.compact(state.report)["controlled_prefix_tokens"] == 1
    for launch in state.launches:
        plan = launch["plan"]
        assert plan["max_steps"] == 1 and plan["selected_steps"] == [0]
        short = next(case for case in plan["cases"] if case["case"] == "drop_1")
        assert short["forced_token_ids"] == [ord("B") % 80]
    assert all(request["payload"]["max_tokens"] == 1024 for request in state.requests)


def test_natural_http_success_requires_worker_bypass_evidence(execution_round):
    state = execution_round
    state.fault = "missing_natural_metadata"
    with pytest.raises(RuntimeError):
        state.run()
    assert len(state.launches) == 1
    assert state.report["arms"][0]["status"] == "failed"
    assert "natural" in state.report["arms"][0]["error"].lower()
    assert state.report["arms"][0]["server"]["cleanup_complete"] is True
    assert state.report["arms"][0]["release"]["status"] == "passed"


@pytest.mark.parametrize("letter", ["x", "超"])
def test_compact_giant_errors_stay_bounded_without_mutating_evidence(letter):
    huge = letter * 20000
    report = dict(status="failed", report="/shared/oscar-service-check-test/report.json",
        error=huge, devices=[0, 1, 2, 3], port=9090, inputs_unchanged=False,
        arms=[dict(name=name, status="failed", error=huge,
                   server=dict(cleanup_complete=False), release=dict(status="failed"),
                   coverage=dict(ranks=[0, 1, 2, 3], expected_ranks=4,
                       trace_statuses={str(rank): "failed" for rank in range(4)},
                       errors=[huge] * 20)) for name, _ in roundtrip.ARMS],
        comparisons=[dict(status="failed", contrast="native_vs_new", worst_matched_points=[dict(detail=huge)])] * 50,
        cross_environment=[dict(other_report=f"/shared/run-{i}/report.json", comparisons=[dict(status="failed")]) for i in range(200)])
    before = deepcopy(report)
    summary = roundtrip.compact(report)
    assert len(json.dumps(summary, ensure_ascii=True)) < 24000
    assert summary["status"] == "failed" and summary["inputs_unchanged"] is False
    assert all(arm["status"] == "failed" and arm["release"] == "failed" for arm in summary["arms"])
    assert summary["report"] == report["report"]
    assert report == before


@pytest.fixture
def comprehensive_round(execution_round, monkeypatch):
    from tools import service_client_wire, service_history_audit
    state = execution_round
    state.args.client_model_config = state.shared / "local-client.py"
    state.controls = []
    monkeypatch.setattr(service_history_audit, "audit_history", lambda *args: dict(
        report=dict(status="completed", scope="CPU fixture"), protected={}))

    def prepare(path, shared, history, cases, output, config):
        bodies = {c["case"]: dict(model="qwen3.8", messages=[dict(role="user", content=c["prompt_sha256"])],
                    stream=True, max_tokens=1024, temperature=.01, top_p=.95,
                    chat_template_kwargs=dict(enable_thinking=False))
                  for c in cases if c["category"] != "synthetic_state_control"}
        if state.fault == "client_preflight":
            raise RuntimeError("installed client unsupported")
        if state.fault == "unsupported_numeric":
            for body in bodies.values():
                body["unsupported_sampling_option"] = True
        return dict(status="completed", protected_sha256={}, comparison_contract=dict(client="fixture"),
                    baseline_bodies_by_case=bodies)
    monkeypatch.setattr(service_client_wire, "prepare_client", prepare)

    def controls(plan, cases, config, directory):
        state.controls.append(directory.name)
        state.events.append((directory.name, "ordinary"))
        assert json.loads((directory / "phase-control.json").read_text()) == dict(phase="ordinary", epoch=0)
        assert not any(r["arm"] == directory.name for r in state.requests)
        return dict(status="failed" if state.fault == "client_http" else "completed", forwarded_requests=12,
                    report=str(directory / "ordinary-client/report.json"))
    monkeypatch.setattr(service_client_wire, "run_client_controls", controls)
    return state


def test_comprehensive_ordinary_precedes_numerical_and_preserves_baseline(comprehensive_round):
    state = comprehensive_round
    state.run()
    assert state.report["status"] == "completed"
    assert len(state.controls) == 6 and len(state.requests) == 30
    assert all(r["payload"]["max_tokens"] == 1024 and r["payload"]["top_p"] == .95
               and "seed" not in r["payload"] for r in state.requests)
    assert state.report["comparison_contract"]["client"] == {"client": "fixture"}
    assert state.report["inputs_unchanged"] is True
    for arm in state.report["arms"]:
        assert arm["stages"]["ordinary"]["status"] == "completed"
        assert arm["stages"]["numerical"]["status"] == "completed"
        assert arm["route_identity"]["ordinary_bindings"]["status"] == "passed"


@pytest.mark.parametrize("fault", ["capture_failed", "http"])
def test_numerical_failure_keeps_ordinary_and_collects_distinct_arms(comprehensive_round, fault):
    state = comprehensive_round
    state.fault = fault
    state.run()
    assert state.controls == ["native_a", "old_a", "new_a"]
    assert [a["name"] for a in state.launches] == state.controls
    assert state.report["status"] == "failed" and state.report["inputs_unchanged"] is True
    assert state.report["numerical_circuit_breaker"]["arm"] == "native_a"
    assert len(state.report["withheld_arms"]) == 3
    assert all(r["arm"] == "native_a" for r in state.requests)
    first = state.report["arms"][0]
    assert first["stages"]["ordinary"]["status"] == "completed"
    assert first["failed_stage"] == "numerical"
    if fault == "http":
        assert "HTTP response failed" in first["error"]


def test_ordinary_failure_stops_after_cleanup_without_masking_error(comprehensive_round):
    state = comprehensive_round
    state.fault = "client_http"
    with pytest.raises(RuntimeError, match="service/client identity failure"):
        state.run()
    assert len(state.launches) == 1 and not state.requests
    assert "ordinary AISBench" in state.report["arms"][0]["error"]
    assert state.report["inputs_unchanged"] is True
    assert state.report["arms"][0]["release"]["status"] == "passed"


def test_cpu_client_failure_starts_no_service(comprehensive_round):
    state = comprehensive_round
    state.fault = "client_preflight"
    with pytest.raises(RuntimeError, match="installed client unsupported"):
        state.run()
    assert not state.launches and state.report["inputs_unchanged"] is True


def test_unsupported_numerical_adaptation_does_not_discard_ordinary(comprehensive_round):
    state = comprehensive_round
    state.fault = "unsupported_numeric"
    state.run()
    assert state.controls == ["native_a", "old_a", "new_a"]
    assert not state.requests
    assert state.report["numerical_preflight"]["status"] == "blocked"
    assert state.report["status"] == "partial"


def test_secondary_identity_error_preserves_primary_failure():
    arm = {}
    roundtrip.record_failure(arm, ValueError("input_ids missing"), "numerical")
    roundtrip.record_failure(arm, "worker request bindings absent", "ordinary_bindings")
    assert arm["error"] == "ValueError: input_ids missing" and arm["failed_stage"] == "numerical"
    assert len(arm["errors"]) == 2


def test_ordinary_bindings_reject_mismatched_rank_request_sets():
    values = {str(i): dict(metadata=dict(ordinary_request_ids=["a", "b"])) for i in range(4)}
    assert roundtrip.ordinary_bindings(values, {"forwarded_requests": 2}, 4)["status"] == "passed"
    values["3"]["metadata"]["ordinary_request_ids"] = ["a", "c"]
    assert roundtrip.ordinary_bindings(values, {"forwarded_requests": 2}, 4)["status"] == "failed"
    values["3"]["metadata"]["ordinary_request_ids"] = ["a", "b"]
    values["4"] = values.pop("0")
    assert roundtrip.ordinary_bindings(values, {"forwarded_requests": 2}, 4)["status"] == "failed"


def test_startup_failure_keeps_primary_and_verifies_inputs(comprehensive_round, monkeypatch):
    from tools import service_probe
    state = comprehensive_round
    @contextmanager
    def failed_server(*args, **kwargs):
        kwargs["lifecycle"]["cleanup_complete"] = True
        raise RuntimeError("fixture model startup failed before health")
        yield
    monkeypatch.setattr(service_probe, "managed_server", failed_server)
    with pytest.raises(RuntimeError, match="startup failed before health"):
        state.run()
    assert not state.controls and not state.requests
    assert len(state.report["arms"]) == 1
    assert state.report["arms"][0]["error"] == "RuntimeError: fixture model startup failed before health"
    assert state.report["inputs_unchanged"] is True


def test_final_verification_failure_retains_original_error(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_text("before")
    report = {"status": "running"}
    def failing_execute(args, output, target, context):
        context["protected"] = {str(source): roundtrip.probe.sha(source)}
        source.write_text("after")
        raise RuntimeError("first HTTP failure")
    monkeypatch.setattr(roundtrip, "_execute", failing_execute)
    with pytest.raises(RuntimeError, match="first HTTP failure"):
        roundtrip.execute(None, tmp_path, report)
    assert report["inputs_unchanged"] is False
    assert report["error"] == "RuntimeError: first HTTP failure"
    assert "protected input changed" in report["errors"][-1]["error"]


def test_ordinary_comparison_reports_text_changes_without_rescoring():
    def arm(name, text):
        rows = [dict(case=str(i), prompt_sha256=str(i), success=True, prediction=text,
                     model_postprocessed_text="The correct answer is (B)") for i in range(4)]
        return dict(name=name, stages=dict(ordinary=dict(status="completed")),
                    route_identity=dict(status="passed", ordinary_bindings=dict(status="passed")),
                    client_controls=dict(modes={mode: dict(status="completed", client=dict(rows=rows))
                        for mode in ("as_configured", "disabled", "enabled")}))
    rows = roundtrip.ordinary_comparisons([arm("native_a", "long thinking"), arm("old_a", "different thinking")])
    contrast = next(r for r in rows if r["left"] == "native_a" and r["right"] == "old_a")
    assert contrast["compared"] == 4 and contrast["prediction_changes"] == 4 and contrast["postprocessed_changes"] == 0
    assert "accuracy" not in contrast


def test_compact_budget_keeps_client_results_when_detailed_comparisons_are_large():
    modes = {mode: dict(status="completed", finish_reasons={"length": 1, "stop": 3},
        render_statuses={"observed": 4}, output_audit=dict(n=4, nonempty_region_before_end=2,
            token_count_vs_cap={"unknown": 0}, output_forms={"required_answer_sentence": 2}))
        for mode in ("as_configured", "disabled", "enabled")}
    report = dict(status="failed", inputs_unchanged=True, report="/shared/report.json",
        arms=[dict(name=name, status="completed", coverage={}, client_controls=dict(modes=modes)) for name, _ in roundtrip.ARMS],
        ordinary_comparisons=[dict(status="completed", compared=4, prediction_changes=2,
            postprocessed_changes=0, reason="x"*1000) for _ in range(100)])
    result = roundtrip.compact(report)
    assert len(json.dumps(result, ensure_ascii=True)) < 24000
    assert result["client_mode_counts"][0]["modes"]["as_configured"]["length"] == 1
    assert result["ordinary_comparisons"]["compared"] == 400


def test_compact_keeps_worker_cause_and_exact_window_values():
    report = dict(status='failed', report='/saved/report.json',
        comparison_contract={'config': {'sink_tokens': 2024}},
        arms=[dict(name='native_a', coverage={'errors': {'0': ['worker failure'], '1': ['worker failure']}},
                   error='x' * 40000)],
        contract_review={'reports': [dict(report='/peer/report.json', status='verified',
            differences=[dict(path='/config/sink_tokens', left=2024, right=1024)])]})
    result = roundtrip.compact(report)
    assert result['sink_tokens'] == 2024
    assert result['window_differences'][0]['right'] == 1024
    assert result['worker_failures'][0]['worker_errors'] == [dict(error='worker failure', ranks=['0', '1'])]
    assert len(json.dumps(result)) < 24000
