"""Archive #180: full denominators, no request overrides, bounded client failures."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools import rerun_longbenchv2 as runner
from tools import collect_benchmark_regression as collector


PROFILE = dict(name="first_option_postprocess", options="ABCD", cushion=True,
    patterns=[r"[Tt]he correct answer is:?\s+\(?([ABCD])\)?", r"([ABCD])"],
    cushion_start=1, model_postprocessor=dict(name="extract_non_reasoning_content",
                                             think_start_token="<think>", think_end_token="</think>"))


def fixture(tmp_path):
    rows, metadata = [], {}
    for i in range(127):
        prompt = [dict(role="HUMAN", prompt=f"question {i}")]
        key = collector.digest(prompt)
        metadata[key] = dict(gold="A", difficulty="easy" if i % 2 else "hard", length="short")
        rows.append(dict(origin_prompt=prompt, gold="A",
                         prediction="Reason</think>The correct answer is (A)" if i % 2 else "Article"))
    model = tmp_path / "model.py"
    model.write_text("max_out_len=1024\n")
    return dict(model_config=str(model), metadata=metadata, profile=PROFILE,
        protected_sha256={str(model): runner.sha(model)}, client_root=str(tmp_path),
        client_config_sha256="config", question_set_sha256="questions",
        service_identity="unknown"), rows


def write_run(directory, plan, rows):
    pred = directory / "aisbench/stamp/predictions/model/LongBenchv2.jsonl"
    pred.parent.mkdir(parents=True)
    pred.write_text("\n".join(json.dumps(r) for r in rows))
    cfg = directory / "aisbench/stamp/configs/config.py"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("models = [dict(max_out_len=1024)]\n")
    details = [dict(**meta, original=dict(correct=1)) for meta in plan["metadata"].values()]
    result = directory / "aisbench/stamp/results/model/LongBenchv2.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps(runner.metrics(details, "original")))
    return pred, cfg, result


def test_whole_set_keeps_missing_final_answers_and_four_denominators(tmp_path):
    plan, rows = fixture(tmp_path)
    pred, _, _ = write_run(tmp_path / "round", plan, rows)
    before = pred.read_bytes()
    result = runner.score_run(tmp_path / "round", plan)
    assert result["n"] == 127
    assert result["original_metrics"]["accuracy"] == 100
    assert result["corrected_metrics"]["accuracy"] == pytest.approx(63/127*100)
    assert result["corrected_metrics"]["accuracy_easy"] == 100
    assert result["corrected_metrics"]["accuracy_hard"] == 0
    assert result["accepted_answers"] == 63 and result["invalid_or_missing_answers"] == 64
    assert result["finish_reasons"] == {"unknown": 127}
    assert pred.read_bytes() == before


@pytest.mark.parametrize("fault", ["missing", "duplicate", "gold", "cap", "metric", "finish"])
def test_incomplete_or_changed_data_fails_without_credit_invention(tmp_path, fault):
    plan, rows = fixture(tmp_path)
    if fault == "missing": rows.pop()
    if fault == "duplicate": rows[-1] = rows[0]
    if fault == "gold": rows[-1]["gold"] = "B"
    if fault == "finish": rows[1]["finish_reason"] = "length"
    _, cfg, result = write_run(tmp_path / "round", plan, rows)
    if fault == "cap": cfg.write_text("models=[dict(max_out_len=4096)]\n")
    if fault == "metric": result.write_text(json.dumps(dict.fromkeys(runner.METRICS, 50)))
    if fault == "finish":
        scored = runner.score_run(tmp_path / "round", plan)
        assert scored["accepted_answers"] == 62
        assert scored["statuses"]["incomplete_response"] == 1
    else:
        with pytest.raises(ValueError): runner.score_run(tmp_path / "round", plan)


def test_dataset_binding_uses_all_exact_prompts_and_real_metadata(tmp_path):
    plan, rows = fixture(tmp_path)
    samples = [dict(question=f"question {i}", answer="A", difficulty=meta["difficulty"], length="short")
               for i, meta in enumerate(plan["metadata"].values())]
    dataset = dict(infer_cfg=dict(prompt_template=dict(template=dict(round=[dict(role="HUMAN", prompt="{question}")]))))
    assert runner.metadata_from_dataset(dataset, samples, plan["metadata"]) == plan["metadata"]
    with pytest.raises(ValueError): runner.metadata_from_dataset(dataset, samples[:5], plan["metadata"])
    samples[-1]["answer"] = "B"
    with pytest.raises(ValueError): runner.metadata_from_dataset(dataset, samples, plan["metadata"])


def test_ten_real_owned_client_processes_and_partial_progress(tmp_path, monkeypatch):
    plan, rows = fixture(tmp_path)
    fake = tmp_path / "fake_client.py"
    fake.write_text("import pathlib,sys,json\n"
        "assert sys.argv[1:6] == ['--models','vllm_api_stream_chat','--datasets','longbenchv2_gen','--debug']\n"
        "assert sys.argv[6] == '--work-dir' and len(sys.argv)==8\n"
        "root=pathlib.Path(sys.argv[7]); p=root/'stamp/predictions/model/LongBenchv2.jsonl'; p.parent.mkdir(parents=True)\n"
        "p.write_text(" + repr("\n".join(json.dumps(r) for r in rows)) + ")\n"
        "c=root/'stamp/configs/config.py';c.parent.mkdir(parents=True);c.write_text('models=[dict(max_out_len=1024)]')\n"
        "r=root/'stamp/results/model/LongBenchv2.json';r.parent.mkdir(parents=True);r.write_text(" + repr(json.dumps(dict.fromkeys(runner.METRICS, 100))) + ")\n")
    wrapper = tmp_path / "ais_bench"
    import shlex
    wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " " + shlex.quote(str(fake)) + ' "$@"\n')
    wrapper.chmod(0o755)
    plan["command"] = str(wrapper)
    output = tmp_path / "output"; output.mkdir()
    assert runner.execute(plan, output) == 0
    report = json.loads((output / "report.json").read_text())
    assert len(report["runs"]) == 10
    assert report["quality_acceptance"] == "not_established"
    assert report["summary"]["corrected_metrics"]["top3_by_accuracy_runs"] == [1, 2, 3]
    assert len((output / "summary.txt").read_text()) < 10000
    output2 = tmp_path / "failed"; output2.mkdir()
    wrapper.write_text("#!/bin/sh\nexit 17\n")
    assert runner.execute(plan, output2) == 1
    failed = json.loads((output2 / "report.json").read_text())
    assert failed["status"] == "failed" and not failed["runs"]
    assert not (output2 / "round-02").exists()


def test_config_change_stops_before_any_client_request(tmp_path):
    plan, _ = fixture(tmp_path)
    Path(plan["model_config"]).write_text("max_out_len=4096\n")
    output = tmp_path / "output"; output.mkdir()
    assert runner.execute(plan, output) == 1
    assert not (output / "round-01").exists()
    assert json.loads((output / "report.json").read_text())["inputs_unchanged"] is False


def test_shell_missing_arguments_fails_without_interaction():
    result = subprocess.run(["bash", "scripts/rerun_longbenchv2.sh"],
        stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=15)
    assert result.returncode == 2
    assert "required" in result.stderr


def test_preflight_uses_actual_cli_config_and_exact_full_dataset(tmp_path, monkeypatch):
    import types
    import os
    plan, rows = fixture(tmp_path)
    root = tmp_path / "client"
    package = root / "ais_bench/benchmark"
    config = package / "configs/models/vllm_api/vllm_api_stream_chat.py"
    config.parent.mkdir(parents=True)
    config.write_text("models=[dict(abbr='vllm-api-stream-chat',pred_postprocessor=dict(type=extract_non_reasoning_content),max_out_len=1024)]")
    data = root / "data.json"; data.write_text("[]")
    model = dict(max_out_len=1024, generation_kwargs=dict(temperature=.01, ignore_eos=False))
    dataset = dict(abbr="LongBenchv2", path=str(data),
        infer_cfg=dict(prompt_template=dict(template=dict(round=[dict(role="HUMAN", prompt="{question}")]))),
        eval_cfg=dict(pred_postprocessor=dict(type="first_option_postprocess", options="ABCD")))
    samples = [dict(question=f"question {i}", answer="A", difficulty=meta["difficulty"], length="short")
               for i, meta in enumerate(plan["metadata"].values())]
    cfg = types.SimpleNamespace(models=[model], datasets=[dataset])
    modules = {
        "mmengine.config": dict(Config=types.SimpleNamespace(fromfile=lambda path: cfg)),
        "ais_bench.benchmark.cli.argument_parser": dict(ArgumentParser=lambda: types.SimpleNamespace(parse_args=lambda: None)),
        "ais_bench.benchmark.cli.config_manager": dict(ConfigManager=lambda args: types.SimpleNamespace(_get_config_from_arg=lambda: cfg)),
        "ais_bench.benchmark.utils.config": dict(build_dataset_from_cfg=lambda config: types.SimpleNamespace(test=samples)),
        "ais_bench.benchmark.datasets.utils.datasets": dict(get_data_path=lambda p: p)}
    for name, values in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    cli = root / "ais_bench_cmd"; cli.write_text("#!/bin/sh\n")
    monkeypatch.setattr(runner.shutil, "which", lambda name: str(cli))
    calls = []
    def search(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0, stdout=str(config), stderr="")
    monkeypatch.setattr(runner.subprocess, "run", search)
    monkeypatch.setattr(runner.questions, "historical", lambda shared: dict(cases=plan["metadata"], profile=PROFILE))
    monkeypatch.setattr(runner.historical, "scorer_profile", lambda *args: dict(PROFILE, source_sha256={}))
    # The fixture profile's source-independent fields mirror the real contract.
    monkeypatch.setattr(runner.questions, "PROFILE_FIELDS", tuple(PROFILE))
    cwd, path = Path.cwd(), list(sys.path)
    try:
        prepared = runner.prepare(config, tmp_path)
        assert prepared["metadata"] == plan["metadata"]
        assert prepared["max_out_len"] == 1024
        assert calls[0][-1] == "--search" and len(calls) == 1
        assert prepared["client_root"] == str(root)
        model["max_out_len"] = 4096
        with pytest.raises(ValueError, match="1024"):
            runner.prepare(config, tmp_path)
    finally:
        os.chdir(cwd); sys.path[:] = path


def test_background_entry_detaches_real_worker_and_status_is_cpu_only(tmp_path):
    plan, _ = fixture(tmp_path)
    plan["command"] = "/bin/false"
    output = tmp_path / "oscar-longbench-rerun-test"; output.mkdir()
    (output / "plan.json").write_text(json.dumps(plan))
    # Real worker module fails its owned client process and still saves a summary.
    process = subprocess.Popen([sys.executable, "-m", "tools.rerun_longbenchv2", "--worker-plan", str(output / "plan.json")],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    stdout, stderr = process.communicate(timeout=20)
    assert process.returncode == 1 and "LONGBENCH_DONE" in stdout, stderr
    assert (output / "summary.txt").is_file()
    result = subprocess.run([sys.executable, "-m", "tools.rerun_longbenchv2", "--status", "--shared-dir", str(tmp_path)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    status = json.loads(result.stdout.split(" ", 1)[1])
    assert status["runs"][0]["status"] == "failed"


def test_disabled_protocol_scores_original_without_post_think_requirement(tmp_path):
    plan, rows = fixture(tmp_path)
    plan.update(max_out_len=4096, disable_thinking=True)
    for row in rows:
        row['prediction'] = 'The correct answer is (A)'
    _, cfg, _ = write_run(tmp_path / 'round', plan, rows)
    cfg.write_text('models=[dict(max_out_len=4096)]')
    result = runner.score_run(tmp_path / 'round', plan)
    assert result['original_metrics']['accuracy'] == 100
    assert result['corrected_metrics'] is None
    assert 'answer_coverage' not in result
    assert set(runner.summarize([result])) == {'original_metrics'}
