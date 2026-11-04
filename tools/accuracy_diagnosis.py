"""Archive #175–#180: one-command saved evidence + repeated native/PT controls.

No production edits or rebuild. Both containers use this repository entry after
git pull; shared reports merge automatically. Model runs are diagnostics only,
not AISBench, accuracy acceptance, or performance measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import importlib.metadata
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import threading

from tools import probe_model_regression as probe

ARMS = (("native_first", None), ("old_first", probe.OLD), ("new_first", probe.NEW),
        ("new_repeat", probe.NEW), ("old_repeat", probe.OLD), ("native_repeat", None))
HISTORICAL_REVISIONS = ("c87127409da59b0d0b6e70ed3609095353905600",
                        "9f29433f46aed58db2089127dcae50fa72f2402e")


def service_pythonpath(checkout):
    """#179: put historical Python first without losing the CANN/ACL paths.

    Relative and empty inherited entries refer to the original working
    directory, so freeze that meaning before the service changes directory.
    """
    paths = [str(Path(checkout["root"]).absolute())]
    inherited = os.environ.get("PYTHONPATH")
    if inherited is not None:
        paths.extend(str(Path(p or ".").absolute()) for p in inherited.split(os.pathsep))
    return os.pathsep.join(dict.fromkeys(paths))


def check_service_imports(checkout, output, environment,
                          required=("acl", "torch", "torch_npu", "vllm", "vllm_ascend", "transformers", "numpy")):
    """Check the actual child environment before six costly model starts."""
    from tools.phase import run_phase
    path = output / "service-imports.json"
    code = '''import importlib, importlib.util, json, pathlib, sys, traceback
root, destination = sys.argv[1:3]
sys.path.insert(0, root)
record = dict(status="passed", modules={}, service_root=root)
spec = importlib.util.find_spec("oscar_ascend")
if spec is None or not spec.origin or not spec.origin.startswith(root + "/"):
    record.update(status="failed", error="wrong historical service package")
for name in sys.argv[3:]:
    try:
        module = importlib.import_module(name)
        record["modules"][name] = dict(status="passed", origin=getattr(module, "__file__", None))
    except Exception as error:
        record["status"] = "failed"
        record["modules"][name] = dict(status="failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
pathlib.Path(destination).write_text(json.dumps(record, indent=2) + "\\n")
raise SystemExit(0 if record["status"] == "passed" else 1)
'''
    phase = run_phase("service_imports", [sys.executable, "-c", code, checkout["root"], str(path), *required],
                      cwd=Path(checkout["root"]), log_dir=output, env=environment, timeout=90, grace=10, heartbeat=30)
    record = json.loads(path.read_text()) if path.is_file() else dict(status="failed", modules={})
    record["phase"] = dict(returncode=phase.returncode, timed_out=phase.timed_out,
                           cleanup_complete=phase.cleanup_complete, log=phase.log)
    passed = (record["status"] == "passed" and phase.returncode == 0
              and not phase.timed_out and phase.cleanup_complete)
    if not passed:
        record["status"] = "failed"
    probe.save(path, record)
    print("[oscar] PERF_ACCURACY IMPORTS", json.dumps(dict(status=record["status"],
        failed_modules=[n for n, r in record["modules"].items() if r["status"] != "passed"], report=str(path))), flush=True)
    if not passed:
        errors = [name + ": " + row.get("error", "failed")[:160]
                  for name, row in record["modules"].items() if row["status"] != "passed"]
        reason = "; ".join(errors) or record.get("error", "import process failed or timed out")
        raise RuntimeError("service import check failed before model startup: " + reason + "; see " + str(path))
    return record


def dependency_identity(output):
    """Current on-disk native stack identity, not historical loaded-map proof."""
    packages = {}
    for name in ("torch", "torch_npu", "vllm", "vllm_ascend"):
        try:
            spec = importlib.util.find_spec(name)
            roots = list(spec.submodule_search_locations or []) if spec else []
            if len(roots) != 1:
                raise ValueError("no unique package root")
            root = Path(roots[0])
            try:
                version = importlib.metadata.version(name.replace("_", "-"))
            except importlib.metadata.PackageNotFoundError:
                version = "distribution metadata unavailable"
            files = {}
            # torch's distribution version is recorded; native provider/runtime
            # Python and libraries are content-hashed without importing them.
            for path in sorted(root.rglob("*")) if name != "torch" else []:
                if not path.is_file() or any(p in {".git", "__pycache__"} for p in path.relative_to(root).parts):
                    continue
                if path.suffix != ".py" and ".so" not in path.name:
                    continue
                before = path.stat()
                hasher = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b""):
                        hasher.update(block)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                    raise ValueError("dependency file changed while hashing")
                files[str(path.relative_to(root))] = hasher.hexdigest()
            packages[name] = dict(status="recorded", version=version, root=str(root), files=files,
                                  source_sha256=probe.digest(files) if files else None, files_hashed=len(files))
        except (OSError, ValueError, ImportError) as error:
            packages[name] = dict(status="unavailable", error=str(error))
    record = dict(scope="current on-disk identities; not historical or loaded-process proof", packages=packages,
                  environment={k: os.environ.get(k) for k in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH",
                      "ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH", "ASCEND_RT_VISIBLE_DEVICES",
                      "ASCEND_LAUNCH_BLOCKING", "HCCL_DETERMINISTIC", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    probe.save(output / "dependencies.json", record)
    return {k: {f: v for f, v in row.items() if f not in ("root", "files")} for k, row in packages.items()}


def service_checkout(repo, output, manifest, revisions=HISTORICAL_REVISIONS):
    """Match retained binary to its exact CANN tree, then use that Git revision.

    Pulling diagnostics must not replace the historical service Python or make
    its old binary fail the unchanged loader's complete-source identity gate.
    No copies into native trees, no rebuilding, no relaxed loader validation.
    """
    state = json.loads(manifest.with_name("oscar_build_signature.json").read_text())
    wanted = state["configuration"]["source"]
    selected = None
    for revision in revisions:
        archive = subprocess.run(["git", "-C", str(repo), "archive", revision, "csrc"],
                                 capture_output=True, check=True, timeout=60).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
            actual = {m.name.removeprefix("csrc/"): hashlib.sha256(tree.extractfile(m).read()).hexdigest()
                      for m in tree.getmembers() if m.isfile()}
        if actual == wanted:
            selected = revision
            break
    if selected is None:
        raise ValueError("retained build does not match either historical source tree; no rebuild attempted")
    root = output / "service-source"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(root), selected],
                   capture_output=True, text=True, check=True, timeout=120)
    from tools.environment import file_fingerprint
    if file_fingerprint(root / "csrc") != wanted:
        raise ValueError("isolated checkout does not match signed build source")
    return dict(root=str(root), revision=selected, manifest=str(manifest),
                source_fingerprint_sha256=probe.digest(wanted))


def service_command(checkout, config_path, native, expected_argv):
    # This fresh interpreter changes cwd/sys.path before importing project code.
    # Spawned workers inherit the same historical cwd and PYTHONPATH.
    code = ("import os,sys,json,importlib.util; root=sys.argv[1]; os.chdir(root); sys.path.insert(0,root); "
            "from tools.target_cli import main,serve_argv; "
            "assert importlib.util.find_spec('oscar_ascend').origin.startswith(root+os.sep), 'wrong service package'; "
            "assert serve_argv(json.load(open(sys.argv[2]))) == json.loads(sys.argv[3]), 'historical argv drift'; "
            "print('DIAG_SERVICE_SOURCE '+root,flush=True); "
            "raise SystemExit(main(['--config',sys.argv[2]]+sys.argv[4:]))")
    return [sys.executable, "-c", code, checkout["root"], str(config_path), json.dumps(expected_argv),
            *(["--native"] if native else [])]


def pointwise(old, new, repeat):
    """Observed control range, NOT a confidence interval or a pass threshold."""
    if len({r["prompt_sha256"] for r in (old, new, repeat)}) != 1:
        raise ValueError("pointwise input mismatch")
    points = []
    for step, tokens in enumerate(zip(old["tokens"], new["tokens"], repeat["tokens"])):
        if step and len({tuple(r["tokens"][:step]) for r in (old, new, repeat)}) != 1:
            break
        if len(set(tokens)) != 1:
            break
        a, b, c = (r["logprobs"][step] for r in (old, new, repeat))
        low, high = sorted((a, c))
        points.append(dict(step=step, token=tokens[0], old_first=a, new=b, old_repeat=c,
                           old_restart_abs=abs(a-c), new_minus_old_mean=b-(a+c)/2,
                           outside_observed_old_range=max(low-b, b-high, 0),
                           probabilities=[math.exp(v) for v in (a, b, c)]))
    return points


def saved_models(shared, output):
    rows = []
    for path in sorted(shared.glob("oscar-model-regression-*/report.json")):
        value = json.loads(path.read_text())
        if value.get("status") != "completed":
            continue
        arms = {a["name"]: a for a in value["arms"]}
        if set(arms) != {"old_first", "new", "old_repeat"}:
            continue
        if any(arms[k]["matrix_sha256"] != v for k, v in probe.ARMS):
            raise ValueError("saved model PT assignment differs")
        points = {}
        for key in sorted(arms["old_first"]["responses"]):
            points[key] = pointwise(*(arms[k]["responses"][key] for k in ("old_first", "new", "old_repeat")))
        rows.append(dict(report=str(path), sha256=probe.sha(path), devices=value["devices"],
                         build=value["artifact_signature"], points=points,
                         scope="saved score reports; not new inference or raw-logit verification"))
    probe.save(output / "saved-model-points.json", rows)
    return rows


def prompt_messages(value):
    """Explicit supported archive forms; never truncate or guess unknown roles."""
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if not isinstance(value, list) or not value:
        raise ValueError("unsupported archived prompt shape")
    messages = []
    roles = {"HUMAN": "user", "BOT": "assistant", "SYSTEM": "system",
             "user": "user", "assistant": "assistant", "system": "system"}
    for item in value:
        if not isinstance(item, dict) or item.get("role") not in roles:
            raise ValueError("unsupported archived prompt role")
        text = item.get("content", item.get("prompt"))
        if not isinstance(text, str):
            raise ValueError("archived prompt content is not text")
        messages.append(dict(role=roles[item["role"]], content=text))
    return messages


def make_prompts(tokenizer, cases):
    from tools.service_probe import exact_prompt
    prompts = {f"synthetic_{n}": exact_prompt(tokenizer, n) for n in probe.LENGTHS}
    evidence, rejected = {}, []
    for key, case in sorted(cases.items()):
        try:
            messages = prompt_messages(case["prompt"])
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
            if not isinstance(ids, list) or not all(type(n) is int and n >= 0 for n in ids):
                raise ValueError("tokenizer did not return token IDs: " + type(ids).__name__)
            if not 1024 <= len(ids) <= 32768:
                rejected.append(dict(prompt_sha256=key, reason="outside diagnostic 1024..32768 token selection", tokens=len(ids)))
                continue
            label = "retained_" + key[:16]
            prompts[label] = ids
            evidence[label] = dict(prompt_sha256=key, gold=case["gold"], tokens=len(ids),
                adaptation="current local chat template; historical wire tokenization is not established")
            if len(evidence) == 2:
                break
        except (ValueError, TypeError, KeyError) as error:
            rejected.append(dict(prompt_sha256=key, reason=str(error)))
    return prompts, evidence, rejected


def comparison_rows(report):
    arms = {a["name"]: a for a in report["arms"] if a["status"] == "completed"}
    rows = []
    for a, b, contrast in (("old_first", "old_repeat", "old_restart"),
                          ("new_first", "new_repeat", "new_restart"),
                          ("native_first", "native_repeat", "native_restart"),
                          ("old_first", "new_first", "pt_first"),
                          ("old_repeat", "new_repeat", "pt_repeat"),
                          ("native_first", "old_first", "native_vs_old"),
                          ("native_first", "new_first", "native_vs_new")):
        if a in arms and b in arms:
            for key in sorted(arms[a]["responses"].keys() & arms[b]["responses"].keys()):
                rows.append(dict(contrast=contrast, request=key,
                    **probe.compare(arms[a]["responses"][key], arms[b]["responses"][key])))
    for name, arm in arms.items():
        for case in report["prompts"]:
            if report.get("completion_protocol"):
                a, b = f"mixed_a_{case}", f"mixed_b_{case}"
                if a in arm["responses"] and b in arm["responses"]:
                    rows.append(dict(contrast="within_service_mixed_repeat", arm=name, request=case,
                        **probe.compare(arm["responses"][a], arm["responses"][b])))
            for right, contrast in (("serial_b", "within_service_repeat"), ("mixed", "serial_vs_mixed")):
                a, b = f"serial_a_{case}", f"{right}_{case}"
                if a in arm["responses"] and b in arm["responses"]:
                    rows.append(dict(contrast=contrast, arm=name, request=case,
                        **probe.compare(arm["responses"][a], arm["responses"][b])))
    return rows


def cross_controls(shared, report):
    pairs = []
    filename = ("completion-controls.json" if report.get("completion_protocol") else
                "question-controls.json" if report.get("question_protocol") else "model-controls.json")
    for path in sorted(shared.glob("oscar-accuracy-diagnosis-*/" + filename)):
        other = json.loads(path.read_text())
        if other.get("run_id") == report["run_id"]:
            continue
        if other.get("comparison_identity") != report["comparison_identity"]:
            pairs.append(dict(other_report=str(path), status="comparison_identity_mismatch", details=[]))
            continue
        arms = {a["name"]: a for a in other.get("arms", []) if a["status"] == "completed"}
        rows = []
        for arm in report["arms"]:
            match = arms.get(arm["name"])
            if arm["status"] != "completed" or not match or match["matrix_sha256"] != arm["matrix_sha256"]:
                continue
            for key in sorted(arm["responses"].keys() & match["responses"].keys()):
                rows.append(dict(contrast="same_arm_across_environments", arm=arm["name"], request=key,
                    **probe.compare(match["responses"][key], arm["responses"][key])))
        pairs.append(dict(other_report=str(path), other_build=other["artifact_signature"],
                          other_devices=other["devices"], summary=probe.compact(rows), details=rows))
    return pairs


def model_controls(args, cases):
    import torch
    from oscar_ascend.ops.loader import validate_build_artifacts
    from oscar_ascend.rotations import rotation_matrix_digest, checkpoint_identity
    from tools.target_cli import serve_argv, target_env
    from tools.service_probe import (managed_server, load_tokenizer, request_with_deadline,
        read_telemetry, _http, parse_mtp_metrics, evaluate_mtp_metrics)
    from tools.npu_resources import read_npu_resources, wait_for_release
    from tools import accuracy_question_controls as questions

    target, config, _ = probe.diagnostic_config(args)
    completion_mode = getattr(args, "completion_controls", False)
    if completion_mode:
        from tools import accuracy_completion_controls as questions
    question_mode = getattr(args, "question_controls", False) or completion_mode
    arms = questions.ARMS if completion_mode else ARMS
    question_evidence = questions.historical(args.shared_dir) if question_mode else None
    tokenizer = load_tokenizer(config["model"])
    if question_mode:
        prompts, provenance, rejected = questions.prepare(tokenizer, question_evidence, args.output)
        if completion_mode and any(len(ids) + questions.PROTOCOL["max_tokens"] > config["max_model_len"] for ids in prompts.values()):
            raise ValueError("completion diagnostic exceeds model context; no prompt truncation or server limit change")
        print("[oscar] PERF_ACCURACY QUESTIONS", json.dumps(dict(
            selected=provenance, historical_categories=question_evidence["categories"],
            net_correct_change=question_evidence["net_correct_change"],
            question_changes=question_evidence["question_changes"], protocol=questions.PROTOCOL)), flush=True)
    else:
        prompts, provenance, rejected = make_prompts(tokenizer, cases)
    for key in ("OSCAR_GUARD_HOST_SYNC", "OSCAR_DEBUG_SYNC", "OSCAR_TIMER_CONTROL", "OSCAR_PASSIVE_TIMING_CONTROL",
                "OSCAR_C16_BREAKDOWN_DIR", "OSCAR_DEVICE_TIMING_CONTROL"):
        if os.environ.get(key, "0").lower() not in {"0", "false", ""}:
            raise ValueError("inherited diagnostic changes execution: " + key)
    if completion_mode and os.environ.get("OSCAR_STARTUP_CPU_THREADS"):
        raise ValueError("completion controls require an unset OSCAR_STARTUP_CPU_THREADS: historical native/PT hooks differ")
    selected = ",".join(map(str, config["devices"]))
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", selected) != selected:
        raise ValueError("inherited devices conflict with target config")
    torch.set_num_threads(1)
    build = validate_build_artifacts()
    manifest = Path(os.environ.get("OSCAR_BUILD_MANIFEST", args.repo / "build/ascendc/build_manifest.json")).resolve()
    checkout = service_checkout(args.repo, args.output, manifest)
    pythonpath = service_pythonpath(checkout)
    imports = check_service_imports(checkout, args.output,
        target_env(config, dict(os.environ, PYTHONPATH=pythonpath, OSCAR_BUILD_MANIFEST=str(manifest))))
    source_paths = [args.shared_dir / f"oscar-{matrix}.pt" for matrix in (probe.OLD, probe.NEW)]
    protected_paths = [target, *source_paths, manifest, manifest.with_name("oscar_build_signature.json"),
                       *(Path(p).resolve() for p in build["sha256"] if Path(p).is_file())]
    hash_files = questions.hashes if completion_mode else lambda paths: {str(p): probe.sha(p) for p in paths}
    protected = hash_files(protected_paths)
    if question_mode:
        protected.update(question_evidence["sources"])
    bundles = {}
    for matrix, path in zip((probe.OLD, probe.NEW), source_paths):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if rotation_matrix_digest(artifact) != matrix:
            raise ValueError("PT identity mismatch: " + str(path))
        bundles[matrix] = probe.repackage(artifact, args.output / ("bundle-" + matrix), config)
    layers, _, fingerprint = checkpoint_identity(config["model"])
    probe.save(args.output / "prompt-token-ids.json", prompts)
    identity_config = {k: v for k, v in config.items() if k not in {"devices", "port", "host", "device_policy", "rotation_artifact", "model"}}
    revision = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    report = dict(status="running", run_id=args.output.name, source_revision=revision,
                  devices=config["devices"], artifact_signature=build["signature"],
                  service_checkout=checkout,
                  service_imports=imports, service_pythonpath=pythonpath,
                  config=config, prompts={k: dict(tokens=len(v), sha256=probe.digest(v)) for k, v in prompts.items()},
                  retained_provenance=provenance, rejected_prompts=rejected, arms=[],
                  comparison_identity=dict(model=fingerprint, config=identity_config,
                      prompts={k: probe.digest(v) for k, v in prompts.items()},
                      output_tokens=questions.PROTOCOL if question_mode else probe.OUTPUT_TOKENS,
                      scripts={p.name: probe.sha(p) for p in (Path(__file__), Path(probe.__file__),
                               Path(__file__).with_name("accuracy_saved_benchmark.py"))}),
                  model_accuracy="not_measured", performance="not_measured",
                  protected_sha256=protected, limitations=[("Selected questions, up to 4096 output tokens; same-trajectory 1024 prefix" if completion_mode else
                      "Selected questions, up to 1024 output tokens" if question_mode else "Only 16 generated tokens per request"),
                      "Raw token IDs/logits/per-layer activations not collected", "Native graph replay has no OSCAR telemetry",
                      "Real-prompt replay uses the current local chat template", "Build and physical devices are confounded across containers"])
    if question_mode:
        report["question_protocol"] = questions.PROTOCOL
        report["question_history"] = {k: question_evidence[k] for k in
            ("profile", "profile_id", "categories", "net_correct_change", "question_changes")}
        report["comparison_identity"]["question_profile"] = question_evidence["profile_id"]
        report["comparison_identity"]["scripts"][Path(questions.__file__).name] = probe.sha(Path(questions.__file__))
    if completion_mode:
        from tools.cpu_parallelism import available_cpus
        report["completion_protocol"] = questions.PROTOCOL
        report["preparation_parallelism"] = dict(available_cpus=available_cpus(),
            evidence_read_workers=min(2, available_cpus()), hash_workers=min(len(protected), available_cpus()),
            startup_threads="historical native defaults; no new boost", request_threads="native defaults")
        report["limitations"].extend(["Three startups; no new independent restart control",
            "Unreconstructable API-string prefixes remain unavailable and are not scored",
            "Named OLD/NEW PT identities verified; highest-accuracy-run PT provenance is not established here"])
        for filename in ("accuracy_score_audit.py", "accuracy_score_breakdown.py", "accuracy_saved_questions.py"):
            report["comparison_identity"]["scripts"][filename] = probe.sha(Path(__file__).with_name(filename))
    path = args.output / ("completion-controls.json" if completion_mode else "question-controls.json" if question_mode else "model-controls.json")
    probe.save(path, report)
    try:
        for name, matrix in arms:
            directory = args.output / name
            directory.mkdir()
            arm_config = dict(config)
            if matrix:
                arm_config["rotation_artifact"] = str(bundles[matrix])
            if serve_argv(arm_config) != serve_argv(config):
                raise ValueError("native argv drift")
            config_path = directory / "target.json"
            probe.save(config_path, arm_config)
            arm = dict(name=name, matrix_sha256=matrix, native=matrix is None, status="running", responses={}, server={})
            report["arms"].append(arm)
            probe.save(path, report)
            print("[oscar] PERF_ACCURACY ARM_START", json.dumps(dict(arm=name, native=matrix is None, matrix_sha256=matrix)), flush=True)
            before = read_npu_resources(config, log_dir=directory)
            arm["memory_before"] = before["memory"]
            if any(r["free_bytes"] < .90*r["total_bytes"] for r in before["memory"]):
                raise RuntimeError("configured cards need 90% free memory; existing jobs were not stopped")
            executor = None
            try:
                with probe.environment({"VLLM_CACHE_ROOT": str(directory / "compile-cache"),
                        "OSCAR_BUILD_MANIFEST": str(manifest), "PYTHONPATH": pythonpath},
                        remove=("OSCAR_COMPILE_CACHE_ROOT", "OSCAR_COMPILE_CACHE_BASE")):
                    try:
                        with managed_server(arm_config, config_path, log_dir=directory,
                                            lifecycle=arm["server"], native=matrix is None, quiet=True,
                                            command=service_command(checkout, config_path, matrix is None, serve_argv(config))) as server:
                            metrics_before = parse_mtp_metrics(_http(server.base_url + "/metrics", timeout=10))
                            def request(mode, case, barrier=None):
                                if barrier is not None:
                                    barrier.wait(timeout=30)
                                ids = prompts[case]
                                request_payload = questions.payload(config, ids) if question_mode else probe.payload(config, ids)
                                body = request_with_deadline(server, request_payload,
                                    label=f"{mode}_{case}", timeout=2400 if completion_mode else 1200 if question_mode else 600, quiet=True)
                                value = (questions.response_record(body, ids, provenance[case]["gold"], question_evidence["profile"])
                                         if question_mode else probe.response_record(body, ids))
                                return f"{mode}_{case}", value
                            for mode in (() if completion_mode else ("serial_a",) if question_mode else ("serial_a", "serial_b")):
                                for case in prompts:
                                    key, result = request(mode, case)
                                    arm["responses"][key] = result
                                    probe.save(path, report)
                            executor = ThreadPoolExecutor(max_workers=len(prompts))
                            for mode in (questions.PROTOCOL["modes"] if completion_mode else ("mixed",)):
                                barrier = threading.Barrier(len(prompts))
                                futures = [executor.submit(request, mode, case, barrier) for case in prompts]
                                for future in futures:
                                    key, result = future.result()
                                    arm["responses"][key] = result
                                    probe.save(path, report)
                            arm["mtp"] = evaluate_mtp_metrics(metrics_before, parse_mtp_metrics(_http(server.base_url + "/metrics", timeout=10)))
                            records = read_telemetry(server.trace_dir)
                            if matrix:
                                arm["route_evidence"] = probe.evaluate_model_routes(records, probe.allocation_records(directory), config, layers)
                            else:
                                routed = [r for r in records if r.get("event") in ("cache_layout", "attention_dispatched")]
                                arm["route_evidence"] = dict(status="failed" if routed else "passed",
                                    errors=["native arm produced OSCAR cache/attention events"] if routed else [],
                                    scope="explicit --native launch, no OSCAR cache/attention trace; graph replay not independently measured")
                    finally:
                        if executor is not None:
                            executor.shutdown(wait=True, cancel_futures=True)
                        arm["release"] = wait_for_release(config, before, log_dir=directory, timeout=30)
                if arm["route_evidence"]["status"] != "passed" or arm["mtp"]["status"] != "passed":
                    raise RuntimeError("route/MTP evidence failed; see " + str(path))
                arm["status"] = "completed"
            except Exception as error:
                arm.update(status="failed", error=f"{type(error).__name__}: {error}")
                print("[oscar] PERF_ACCURACY ARM_FAILED", json.dumps(dict(arm=name, error=arm["error"][:400])), flush=True)
            finally:
                probe.save(path, report)
            if not arm["server"].get("cleanup_complete") or arm.get("release", {}).get("status") != "passed":
                raise RuntimeError("owned cleanup/release failed; later arms withheld")
            if hash_files(protected) != protected:
                raise RuntimeError("protected PT/config/build changed; later arms withheld")
            print("[oscar] PERF_ACCURACY ARM_DONE", json.dumps(dict(arm=name, status=arm["status"], responses=len(arm["responses"]), cleanup=True)), flush=True)
        report["status"] = "completed" if all(a["status"] == "completed" for a in report["arms"]) and len(provenance) == (questions.PROTOCOL["questions"] if question_mode else 2) else "partial"
        if completion_mode and any(r["cutoff"]["status"] != "verified" for a in report["arms"] for r in a["responses"].values()):
            report["status"] = "partial"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["comparisons"] = comparison_rows(report)
        report["inputs_unchanged"] = hash_files(protected) == protected
        if not report["inputs_unchanged"]:
            report["status"] = "failed"
        probe.save(path, report)
        report["cross_environment"] = cross_controls(args.shared_dir, report)
        probe.save(path, report)
    return report


def worker(args):
    if getattr(args, "completion_controls", False):
        import traceback
        from tools.accuracy_completion_controls import summary
        result = dict(status="failed", phases={})
        try:
            model = model_controls(args, {})
            value = summary(model)
            value["report"] = str(args.output / "completion-controls.json")
            # Keep all cross-run details on disk; bound the hand-copy overview.
            cross = model["cross_environment"]
            value["cross_environment_reports"] = len(cross)
            value["cross_environment_identity_mismatches"] = sum(p.get("status") == "comparison_identity_mismatch" for p in cross)
            value["cross_environment_latest"] = [{k: v for k, v in p.items() if k != "details"} for p in cross[-2:]]
            if len(json.dumps(value, ensure_ascii=True)) > 24000:
                raise ValueError("completion summary exceeds two-container copy budget; full report saved")
            result.update(status=value["status"], phases={"completion": value})
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        probe.save(args.output / "report.json", result)
        return 0 if result["status"] == "completed" else 1
    if any(getattr(args, mode, False) for mode in ("inspect_questions", "question_details", "score_audit", "score_breakdown", "inspect_completions", "final_score")):
        from tools.accuracy_saved_questions import inspect, details
        result = dict(status="failed", phases={})
        try:
            if getattr(args, "final_score", False):
                from tools.accuracy_final_score import score
                key, handler = "final_score", score
            elif getattr(args, "inspect_completions", False):
                from tools.accuracy_completion_inspection import inspect as inspect_completions
                key, handler = "completion_inspection", inspect_completions
            elif getattr(args, "score_breakdown", False):
                from tools.accuracy_score_breakdown import breakdown
                key, handler = "score_breakdown", breakdown
            elif getattr(args, "score_audit", False):
                from tools.accuracy_score_audit import audit
                key, handler = "score_audit", audit
            elif getattr(args, "question_details", False):
                key, handler = "question_details", details
            else:
                key, handler = "question_inspection", inspect
            summary = handler(args.shared_dir, args.output)
            result.update(status=summary["status"], phases={key: summary})
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        probe.save(args.output / "report.json", result)
        return 0 if result["status"] == "completed" else 1
    from tools.accuracy_saved_benchmark import collect
    from tools import accuracy_saved_controls
    result = dict(status="running", output=str(args.output), phases={})
    try:
        try:
            saved = saved_models(args.shared_dir, args.output)
            result["phases"]["saved_models"] = dict(status="completed", runs=len(saved))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            probe.save(args.output / "saved-model-error.json", dict(error=str(error)))
            result["phases"]["saved_models"] = dict(status="partial", error=str(error)[:600])
        print("DIAG_SAVED", json.dumps(result["phases"]["saved_models"]), flush=True)
        try:
            result["phases"]["saved_controls"] = accuracy_saved_controls.inspect(args.shared_dir, args.output)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            result["phases"]["saved_controls"] = dict(status="partial", error=str(error)[:600])
        packages = dependency_identity(args.output)
        result["phases"]["dependencies"] = dict(status="completed" if all(r["status"] == "recorded" for r in packages.values()) else "partial",
                                                packages=packages)
        cases = {}
        try:
            benchmark, cases = collect(args.shared_dir, args.output)
            result["phases"]["benchmark"] = dict(status="completed" if benchmark["reproduced_runs"] == 20 else "partial",
                reproduced_runs=benchmark["reproduced_runs"], retained_questions=len(cases),
                by_side=benchmark["by_side"], scoring_profiles=benchmark["scoring_profiles"],
                local_issues=benchmark["local_issues"],
                namespace_missing_runs=benchmark["namespace_missing_runs"],
                largest_drops=sorted(benchmark["per_question"], key=lambda r: (r["change"], r["prompt_sha256"]))[:5])
        except (OSError, ValueError, KeyError, TypeError) as error:
            probe.save(args.output / "benchmark-error.json", dict(error=str(error)))
            result["phases"]["benchmark"] = dict(status="partial", error=str(error)[:600])
        print("DIAG_BENCH", json.dumps(result["phases"]["benchmark"]), flush=True)
        try:
            with probe.environment({"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}):
                result["phases"]["prompts"] = accuracy_saved_controls.audit_prompts(cases, args.shared_dir, args.output)
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            result["phases"]["prompts"] = dict(status="partial", error=str(error)[:600])
        try:
            with probe.environment({"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}):
                import torch
                from tools import inspect_accuracy_pipeline as inspection
                pipeline = inspection.inspect(torch, args.shared_dir, args.repo)
                probe.save(args.output / "saved-pipeline.json", inspection.json_finite(pipeline))
            result["phases"]["pipeline"] = dict(status="completed", cross_build=pipeline["cross_build"],
                original_failures_remain_failures=True,
                original_writer_failures=[len(r["writer_failures"]) for r in pipeline["runs"]])
        except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
            probe.save(args.output / "pipeline-inspection-error.json", dict(error=str(error)))
            result["phases"]["pipeline"] = dict(status="partial", error=str(error)[:600])
        if not args.saved_only:
            model = model_controls(args, cases)
            if getattr(args, "question_controls", False):
                from tools.accuracy_question_controls import summary
                result["phases"]["questions"] = dict(**summary(model), build=model["artifact_signature"],
                    historical_categories=model["question_history"]["categories"],
                    question_changes=model["question_history"]["question_changes"],
                    net_correct_change=model["question_history"]["net_correct_change"],
                    contrasts=probe.compact(model["comparisons"]),
                    cross_environment=[{k: v for k, v in p.items() if k != "details"} for p in model["cross_environment"]],
                    report=str(args.output / "question-controls.json"))
                print("DIAG_QUESTIONS", json.dumps(result["phases"]["questions"]), flush=True)
            else:
                result["phases"]["model"] = dict(status=model["status"], devices=model["devices"],
                    build=model["artifact_signature"], retained_cases=len(model["retained_provenance"]),
                    service_revision=model["service_checkout"]["revision"],
                    contrasts=probe.compact(model["comparisons"]),
                    cross_environment=[{k: v for k, v in p.items() if k != "details"} for p in model["cross_environment"]])
                print("DIAG_MODEL", json.dumps(result["phases"]["model"]), flush=True)
        result["status"] = "completed" if all(p["status"] == "completed" for p in result["phases"].values()) else "partial"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        probe.save(args.output / "report.json", result)
        print("DIAG_DONE", json.dumps(dict(status=result["status"], error=result.get("error"), report=str(args.output / "report.json"))), flush=True)
    return 0 if result["status"] == "completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, required=True,
                        help="required shared path visible in this container; no runtime prompt")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved-only", action="store_true", help="CPU-only saved analysis; no model services")
    mode.add_argument("--question-controls", action="store_true",
                      help="six historical services; four selected real questions, serial/mixed, up to 1024 output tokens")
    mode.add_argument("--inspect-questions", action="store_true",
                      help="CPU-only audit of both saved question runs and HTTP/scoring evidence; no model startup")
    mode.add_argument("--question-details", action="store_true",
                      help="export answer contexts/tails for all responses from the latest completed saved inspection")
    mode.add_argument("--score-audit", action="store_true",
                      help="CPU audit of historical scorer matches and saved controls; collect local runs and merge shared receipts")
    mode.add_argument("--score-breakdown", action="store_true",
                      help="CPU marker/pattern/question breakdown of the latest complete shared score audit; no model startup")
    mode.add_argument("--completion-controls", action="store_true",
                      help="CPU + NPU; three services, five questions twice, up to 4096 tokens with same-response 1024-prefix audit")
    mode.add_argument("--inspect-completions", action="store_true",
                      help="CPU-only; verify shared completion HTTP, cutoff matches and exact post-think answers once in either container")
    mode.add_argument("--final-score", action="store_true",
                      help="CPU-only corrected final-answer scoring of raw historical predictions; each container once, either order")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.repo = Path(__file__).resolve().parents[1]
    args.shared_dir = args.shared_dir.resolve(strict=True)
    if not args.shared_dir.is_dir():
        parser.error("--shared-dir must name an existing directory")
    args.historical_window = True
    if args.worker:
        def interrupted(signum, _):
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, signal.SIG_IGN)
            raise KeyboardInterrupt(f"diagnosis interrupted by signal {signum}")
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, interrupted)
        return worker(args)
    args.output = (args.output or args.shared_dir / ("oscar-accuracy-diagnosis-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))).resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    from tools.discover_python import discover
    from tools.phase import run_phase
    cpu_only = args.saved_only or args.inspect_questions or args.question_details or args.score_audit or args.score_breakdown or args.inspect_completions or args.final_score
    required = ["json"] if cpu_only else ["torch", "torch_npu", "vllm", "vllm_ascend", "transformers", "numpy"]
    try:
        python = discover(args.repo, required, os.environ.get("OSCAR_PYTHON"))["executable"]
    except (OSError, ValueError, RuntimeError) as error:
        record = dict(status="failed", stage="python_discovery", service_started=False, error=str(error), phases={})
        probe.save(args.output / "report.json", record)
        print("DIAG_DONE", json.dumps({**record, "report": str(args.output / "report.json")}), flush=True)
        return 1
    command = [python, "-m", "tools.accuracy_diagnosis", "--shared-dir", str(args.shared_dir), "--output", str(args.output), "--worker"]
    if args.saved_only:
        command.append("--saved-only")
    if args.question_controls:
        command.append("--question-controls")
    if args.inspect_questions:
        command.append("--inspect-questions")
    if args.question_details:
        command.append("--question-details")
    if args.score_audit:
        command.append("--score-audit")
    if args.score_breakdown:
        command.append("--score-breakdown")
    if args.completion_controls:
        command.append("--completion-controls")
    if args.inspect_completions:
        command.append("--inspect-completions")
    if args.final_score:
        command.append("--final-score")
    phase = run_phase("accuracy_diagnosis", command, cwd=args.repo, log_dir=args.output,
        timeout=600 if cpu_only else 21600,
        env=dict(os.environ, PYTHONUNBUFFERED="1", OSCAR_TERMINAL_LOG_MODE="compact"), grace=180, heartbeat=60)
    report_path = args.output / "report.json"
    if report_path.is_file():
        summary = json.loads(report_path.read_text())
        lines = ["DIAG_" + key.upper() + " " + json.dumps(value) for key, value in summary["phases"].items()]
        lines.append("DIAG_DONE " + json.dumps(dict(status=summary["status"], error=summary.get("error"), report=str(report_path))))
        (args.output / "summary.txt").write_text("\n".join(lines) + "\n")
        for line in lines:
            print(line, flush=True)
    print("DIAG_RUN", json.dumps(dict(returncode=phase.returncode, timed_out=phase.timed_out,
        cleanup_complete=phase.cleanup_complete, output=str(args.output))), flush=True)
    return 0 if phase.returncode == 0 and phase.cleanup_complete and not phase.timed_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
