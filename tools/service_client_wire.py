"""Archive #182: live AISBench transport observation (extends #180/#181).

The executable's own interpreter loads its trusted configuration, dataset,
retriever, model and postprocessors in a child process. A CPU-only stub validates
that seam before service startup. Ordinary controls use the same adapter through
an owned loopback recording proxy; only the diagnostic endpoint and the two
explicit thinking controls differ. This is a selected diagnostic, not a full
AISBench run or a replacement scorer.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from urllib.parse import urlsplit

from tools.phase import atomic_json, cleanup_group
from tools.rerun_longbenchv2 import canonical, metadata_from_dataset, sha, CLIENT_ARGS
from tools.service_output_audit import observe, summarize

ROOT = Path(__file__).resolve().parents[1]
MODES = ("as_configured", "disabled", "enabled")
MAX_BODY = 32 * 1024**2
MAX_RESPONSE = 64 * 1024**2
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
               "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def endpoint_metadata(model):
    """Placement evidence never contains URL credentials, query, or API keys."""
    result = {k: canonical(model.get(k)) for k in ("host_ip", "host_port", "model")}
    url = model.get("url")
    if isinstance(url, str) and url:
        parsed = urlsplit(url if "://" in url else "http://" + url)
        result["url"] = dict(scheme=parsed.scheme, host=parsed.hostname, port=parsed.port, path=parsed.path)
    return result


def thinking_controls(value, path="body"):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            where = path + "." + key
            if "thinking" in key or "reasoning" in key:
                found.append(dict(path=where, value=canonical(item)))
            if isinstance(item, (dict, list)):
                found.extend(thinking_controls(item, where))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(thinking_controls(item, f"{path}[{index}]"))
    return found


def mode_config(model, mode):
    """Never flatten nested kwargs or remove configured sampling parameters."""
    # Work with plain mappings after native config dump/reload. ConfigDict's
    # setdefault can wrap/copy a newly supplied mapping, so mutating the returned
    # default may otherwise fail to update the effective configuration.
    result = canonical(model)
    if mode not in MODES:
        raise ValueError("unknown client control mode: " + mode)
    if mode != "as_configured":
        kwargs = result.setdefault("generation_kwargs", {})
        # Preserve the installed client's chosen nesting. A raw extra_body is
        # not flattened here: its actual wire behavior is part of the audit.
        nested = kwargs.get("extra_body")
        if nested is not None and not isinstance(nested, dict):
            raise ValueError("generation_kwargs.extra_body must be a mapping")
        targets = [kwargs]
        if isinstance(nested, dict) and "chat_template_kwargs" in nested:
            targets.append(nested)
        for target in targets:
            template = target.setdefault("chat_template_kwargs", {})
            if not isinstance(template, dict):
                raise ValueError("chat_template_kwargs must be a mapping")
            template["enable_thinking"] = mode == "enabled"
    return result


def parse_sse(raw):
    """Independent byte-preserving observer, not the benchmark's parser."""
    # SSE delimiters are ASCII CR/LF, never Unicode splitlines(). Decode only
    # after complete bytes have arrived, including split multibyte characters.
    text = raw.decode("utf-8", errors="strict").replace("\r\n", "\n").replace("\r", "\n")
    result = dict(content="", reasoning_content="", finish_reasons=[], usage=None,
                  done=False, errors=[], response_ids=[], event_count=0,
                  trailing_unterminated_event=bool(text and not text.endswith("\n\n")))
    for event in text.split("\n\n"):
        data = "\n".join(line[5:].lstrip(" ") for line in event.split("\n") if line.startswith("data:"))
        if not data:
            continue
        result["event_count"] += 1
        if data.strip() == "[DONE]":
            result["done"] = True
            continue
        if result["done"]:
            result["errors"].append("data_after_DONE")
        try:
            obj = json.loads(data)
        except (ValueError, TypeError) as error:
            result["errors"].append(type(error).__name__ + ": " + str(error))
            continue
        if not isinstance(obj, dict):
            result["errors"].append("non_object_SSE_event")
            continue
        if obj.get("error"):
            result["errors"].append(str(obj["error"]))
        if isinstance(obj.get("id"), str) and obj["id"] not in result["response_ids"]:
            result["response_ids"].append(obj["id"])
        if isinstance(obj.get("usage"), dict):
            if result["usage"] is not None and result["usage"] != obj["usage"]:
                result["errors"].append("conflicting_usage_events")
            result["usage"] = obj["usage"]
        for choice in obj.get("choices", []):
            if choice.get("index", 0) != 0:
                result["errors"].append("multiple_choice_stream")
                continue
            delta = choice.get("delta", {})
            for field in ("content", "reasoning_content"):
                val = delta.get(field)
                if field == "reasoning_content" and val is None:
                    val = delta.get("reasoning")
                if isinstance(val, str):
                    result[field] += val
                elif val is not None:
                    result["errors"].append("non_text_" + field)
            finish = choice.get("finish_reason")
            if finish is not None:
                result["finish_reasons"].append(finish)
    result["finish_reason"] = (result["finish_reasons"][0] if len(set(map(str, result["finish_reasons"]))) == 1 else None)
    result["completion_tokens"] = (result["usage"] or {}).get("completion_tokens")
    result["termination"] = ("verified" if result["done"] and result["finish_reason"] is not None
                             and not result["errors"] and not result["trailing_unterminated_event"] else "incomplete_or_unknown")
    return result


def compare_client(wire, client):
    """Compare the adapter's fields directly; no invented reasoning concatenation."""
    comparisons = {name: client.get(name) == wire.get(name) for name in ("content", "reasoning_content")}
    comparisons["completion_tokens"] = (None if wire.get("completion_tokens") is None else
                                          client.get("output_tokens") == wire["completion_tokens"])
    return dict(status="passed" if all(v is not False for v in comparisons.values()) else "failed",
                fields=comparisons, usage_status="recorded" if wire.get("usage") is not None else "unknown")


def _stub_bytes():
    events = [dict(id="chatcmpl-cpu-preflight", choices=[dict(index=0, delta={"reasoning_content": "检查\u2028reason"}, finish_reason=None)]),
              dict(id="chatcmpl-cpu-preflight", choices=[dict(index=0, delta={"content": "The correct answer is (B)"}, finish_reason=None)]),
              dict(id="chatcmpl-cpu-preflight", choices=[dict(index=0, delta={}, finish_reason="stop")]),
              dict(id="chatcmpl-cpu-preflight", choices=[], usage=dict(prompt_tokens=100, completion_tokens=17, total_tokens=117))]
    return b"".join(b"data: " + json.dumps(e, ensure_ascii=False).encode() + b"\r\n\r\n" for e in events) + b"data: [DONE]\r\n\r\n"


def render_summary(payload):
    """Describe a server render result, without mistaking local rendering for it."""
    found = []
    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"prompt", "text", "prompt_token_ids", "token_ids", "input_ids"}:
                    if isinstance(item, str):
                        found.append(dict(path=path + "." + key, kind="text", sha256=hashlib.sha256(item.encode()).hexdigest(),
                                          tail=item[-160:], ends_with_open_think=item.rstrip().endswith("<think>"),
                                          ends_with_empty_think=item.rstrip().endswith("<think>\n\n</think>")))
                    elif isinstance(item, list) and all(type(i) is int for i in item):
                        found.append(dict(path=path + "." + key, kind="tokens", count=len(item), sha256=digest(item), tail=item[-16:]))
                if isinstance(item, (dict, list)):
                    visit(item, path + "." + key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
    visit(payload, "response")
    return dict(status="observed" if found else "unsupported_response_shape", fields=found,
                scope="server render endpoint response for the captured request; not a historical wire prompt")


class RecordingProxy:
    """Owned loopback proxy; generation bytes are forwarded unchanged exactly once."""
    def __init__(self, directory, target=None, expected=None, model="qwen3.8", timeout=1800, benchmark_cap=None, disable_thinking=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.target, self.expected, self.model, self.timeout = target, expected, model, timeout
        self.benchmark_cap, self.disable_thinking = benchmark_cap, disable_thinking
        self.records, self.rejected, self.seen = [], [], set()
        self.lock = threading.Lock()
        self.connections = set()
        self.server = None

    def __enter__(self):
        owner = self
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def setup(self):
                super().setup()
                self.connection.settimeout(owner.timeout)
                with owner.lock:
                    owner.connections.add(self.connection)
            def finish(self):
                try:
                    super().finish()
                finally:
                    with owner.lock:
                        owner.connections.discard(self.connection)
            def log_message(self, *args):
                pass
            def do_GET(self):
                if self.path.rstrip("/") != "/v1/models":
                    return self.fail(404, "diagnostic proxy only supports models and chat completions")
                if owner.target:
                    conn = http.client.HTTPConnection(*owner.target, timeout=owner.timeout)
                    try:
                        conn.request("GET", self.path)
                        reply = conn.getresponse()
                        data = reply.read(MAX_BODY + 1)
                        if len(data) > MAX_BODY:
                            raise ValueError("models response too large")
                        self.reply(reply.status, data, "application/json")
                    except Exception as error:
                        self.fail(502, str(error))
                    finally:
                        conn.close()
                else:
                    self.reply(200, json.dumps({"data": [{"id": owner.model}]}).encode(), "application/json")
            def reply(self, status, data, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def fail(self, status, message):
                self.reply(status, json.dumps({"error": {"message": message}}).encode(), "application/json")
            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "-1"))
                    if self.path != "/v1/chat/completions" or not 0 < length <= MAX_BODY:
                        raise ValueError("unsupported endpoint/body size")
                    body = self.rfile.read(length)
                    obj = json.loads(body)
                    key = digest(obj.get("messages"))
                    with owner.lock:
                        if owner.benchmark_cap is None and (len(owner.seen) >= 4 or key in owner.seen):
                            raise ValueError("generation retry/duplicate/budget blocked; no upstream request")
                        if obj.get("max_tokens") != (owner.benchmark_cap or 1024) or obj.get("stream") is not True or obj.get("n", 1) != 1:
                            raise ValueError("actual wire output budget/stream/choice count mismatch")
                        if owner.expected is not None and (key not in owner.expected or obj != owner.expected[key]):
                            raise ValueError("wire payload changed since CPU preflight")
                        if owner.disable_thinking and obj.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
                            raise ValueError("thinking=false missing from actual wire request")
                        owner.seen.add(key)
                        index = len(owner.records)
                        record = dict(index=index, messages_sha256=key, request_sha256=hashlib.sha256(body).hexdigest(),
                                      request=owner.directory.joinpath(f"request-{index}.json").as_posix(),
                                      stream=bool(obj["stream"]), stream_options=obj.get("stream_options"),
                                      thinking_controls=thinking_controls(obj), max_tokens=obj["max_tokens"], forwarded=False)
                        owner.records.append(record)
                    Path(record["request"]).write_bytes(body)
                    if owner.target:
                        if owner.benchmark_cap is None or index == 0:
                            record["render"] = owner.render(body, index)
                        owner.forward(self, body, record)
                    else:
                        data = _stub_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        # Intentionally fragment UTF-8 and SSE delimiters. The
                        # installed adapter, not this observer, parses it.
                        for offset in range(0, len(data), 7):
                            self.wfile.write(data[offset:offset + 7])
                            self.wfile.flush()
                        record.update(http_status=200, wire=parse_sse(data), response_sha256=hashlib.sha256(data).hexdigest())
                        response = owner.directory / f"response-{index}.sse"
                        response.write_bytes(data)
                        record["response"] = str(response)
                except Exception as error:
                    with owner.lock:
                        owner.rejected.append(dict(error=type(error).__name__ + ": " + str(error), path=self.path))
                    try:
                        self.fail(409, str(error))
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    owner.persist()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def port(self):
        return self.server.server_port

    def persist(self):
        with self.lock:
            atomic_json(self.directory / "wire.json", dict(records=self.records, rejected=self.rejected))

    def render(self, body, index):
        conn = http.client.HTTPConnection(*self.target, timeout=min(self.timeout, 120))
        result = dict(status="unsupported", scope="server render endpoint only; no local-tokenizer fallback")
        path = self.directory / f"render-{index}.json"
        try:
            conn.request("POST", "/v1/chat/completions/render", body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise ValueError("render response too large")
            path.write_bytes(raw)
            result.update(http_status=response.status, report=str(path), sha256=hashlib.sha256(raw).hexdigest())
            if response.status == 200:
                result.update(render_summary(json.loads(raw)))
            else:
                result["reason"] = "render endpoint rejected request; generation is checked independently"
        except Exception as error:
            result.update(status="failed", error=type(error).__name__ + ": " + str(error))
        finally:
            conn.close()
        return result

    def forward(self, handler, body, record):
        conn = http.client.HTTPConnection(*self.target, timeout=self.timeout)
        response_path = self.directory / f"response-{record['index']}.sse"
        total, chunks = 0, []
        try:
            headers = {k: v for k, v in handler.headers.items() if k.lower() not in HOP_HEADERS}
            record["forwarded"] = True  # Include attempts that fail after dispatch.
            conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
            upstream_socket = conn.sock
            with self.lock:
                self.connections.add(upstream_socket)
            response = conn.getresponse()
            record["http_status"] = response.status
            handler.send_response(response.status)
            for name, val in response.getheaders():
                if name.lower() not in HOP_HEADERS:
                    handler.send_header(name, val)
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            with response_path.open("wb") as saved:
                while True:
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_RESPONSE:
                        raise ValueError("service response exceeded diagnostic evidence bound")
                    chunks.append(len(chunk))
                    saved.write(chunk)
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
            raw = response_path.read_bytes()
            record.update(response=str(response_path), response_sha256=hashlib.sha256(raw).hexdigest(),
                          response_chunk_bytes=chunks, wire=parse_sse(raw))
        except Exception as error:
            record.update(error=type(error).__name__ + ": " + str(error), response=str(response_path))
        finally:
            with self.lock:
                if "upstream_socket" in locals():
                    self.connections.discard(upstream_socket)
            conn.close()

    def __exit__(self, *args):
        with self.lock:
            connections = list(self.connections)
        for connection in connections:
            if connection is not None:
                try:
                    connection.shutdown(2)
                except OSError:
                    pass
                connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.persist()


def _normal_interpreter(command):
    first = Path(command).read_bytes().split(b"\n", 1)[0].decode("utf-8")
    if not first.startswith("#!"):
        raise ValueError("ais_bench entrypoint has no Python shebang; use its normal Python entrypoint")
    words = shlex.split(first[2:].strip())
    if not words:
        raise ValueError("empty ais_bench interpreter")
    if Path(words[0]).name == "env":
        if len(words) != 2:
            raise ValueError("unsupported ais_bench env interpreter arguments")
        selected = shutil.which(words[1])
    else:
        if len(words) != 1:
            raise ValueError("unsupported ais_bench interpreter arguments")
        selected = words[0]
    if not selected or "python" not in Path(selected).name.lower():
        raise ValueError("ais_bench entrypoint must use an identifiable Python interpreter")
    chosen = Path(selected).absolute()
    if not chosen.is_file():
        raise ValueError("ais_bench Python interpreter does not exist")
    # Preserve a venv interpreter symlink: resolving it to the system binary
    # would silently select a different environment from the real entrypoint.
    return str(chosen)


def _child(python, job, directory, timeout):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    job_path, result_path = directory / "job.json", directory / "client.json"
    atomic_json(job_path, {**job, "result": str(result_path)})
    log_path = directory / "client.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The subprocess uses the AISBench executable's interpreter; it never
    # installs packages or falls back to another environment.
    command = [python, "-u", "-m", "tools.service_client_wire", "--worker", str(job_path)]
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    def pump():
        with log_path.open("wb") as log:
            for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                log.write(chunk)
                log.flush()
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    timed_out = False
    cleaned = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Only the process group created above is terminated, also for stray
        # descendants after a normally exiting adapter.
        cleaned = cleanup_group(proc, grace=5)
        thread.join(timeout=5)
        proc.stdout.close()
    result = json.loads(result_path.read_bytes()) if result_path.exists() else dict(status="failed", error="client subprocess produced no report")
    result.update(returncode=proc.returncode, timed_out=timed_out, cleanup_complete=cleaned,
                  log=str(log_path), report=str(result_path))
    if proc.returncode or timed_out or not cleaned or thread.is_alive():
        result["status"] = "failed"
    return result


def _source_hashes(client_root, model_config, command, data_file):
    paths = set(Path(client_root).joinpath("ais_bench").rglob("*.py"))
    paths.update((Path(model_config), Path(command), Path(data_file), Path(__file__)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(map(str, sorted(paths)), pool.map(sha, sorted(paths))))


def verify_inputs(plan):
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(plan["protected_sha256"])
        actual = list(pool.map(sha, paths))
    if any(plan["protected_sha256"][p] != value for p, value in zip(paths, actual)):
        raise ValueError("live AISBench source/config/dataset changed after preflight")


def _mode_result(proxy, client):
    rows, comparisons = [], []
    client_rows = {r["case"]: r for r in client.get("rows", [])}
    by_key = {r.get("messages_sha256"): r for r in client_rows.values()}
    for record in proxy.records:
        wire = record.get("wire", {})
        row = by_key.get(record["messages_sha256"], {})
        comparison = compare_client(wire, row)
        comparison["case"] = row.get("case")
        comparisons.append(comparison)
        # Observe the *actual adapter's* concatenation and postprocessing, not
        # a guessed reconstruction of separate reasoning/content streams.
        prediction = row.get("prediction")
        if isinstance(prediction, str):
            rows.append(observe(prediction, dict(finish_reason=wire.get("finish_reason"),
                                                completion_tokens=wire.get("completion_tokens")), cap=1024))
    passed = (client.get("status") == "completed" and client.get("cleanup_complete", True)
              and len(proxy.records) == 4 and not proxy.rejected
              and len(client_rows) == 4 and all(r.get("success") is True for r in client_rows.values())
              and all(c["status"] == "passed" for c in comparisons)
              and all(r.get("http_status") == 200 and not r.get("error") and
                      r.get("wire", {}).get("termination") == "verified" for r in proxy.records))
    return dict(status="completed" if passed else "failed", client=client,
                forwarded_requests=sum(r.get("forwarded", False) for r in proxy.records),
                recorded_requests=len(proxy.records), rejected_requests=proxy.rejected,
                client_wire_comparisons=comparisons, output_audit=summarize(rows) if rows else {},
                response_ids=sorted({i for r in proxy.records for i in r.get("wire", {}).get("response_ids", [])}),
                finish_reasons=dict(Counter(r.get("wire", {}).get("finish_reason") or "unknown" for r in proxy.records)),
                termination=dict(Counter(r.get("wire", {}).get("termination", "unknown") for r in proxy.records)),
                render_statuses=dict(Counter(r.get("render", {}).get("status", "cpu_stub") for r in proxy.records)),
                requests=[{k: r.get(k) for k in ("request", "request_sha256", "messages_sha256", "response", "response_sha256", "render", "thinking_controls", "stream_options")} for r in proxy.records],
                report=str(proxy.directory / "wire.json"))


def prepare_client(model_config, shared_dir, history, cases, output_dir, service_config):
    """CPU-only actual-client compatibility preflight; raises before any NPU arm."""
    Path(shared_dir).resolve(strict=True)
    model_config = Path(model_config).resolve(strict=True)
    if model_config.parts[-5:] != ("benchmark", "configs", "models", "vllm_api", "vllm_api_stream_chat.py"):
        raise ValueError("model config must be the live installed vllm_api_stream_chat.py")
    command = shutil.which("ais_bench")
    if not command:
        raise ValueError("ais_bench is not on PATH in this service container")
    python = _normal_interpreter(command)
    selected = [c for c in cases if c.get("category") != "synthetic_state_control"]
    if len(selected) != 4:
        raise ValueError("actual client controls require exactly four distinct real questions")
    root = Path(output_dir) / "client-preflight"
    job = dict(action="inspect", command=command, model_config=str(model_config), client_root=str(model_config.parents[5]),
               expected_questions={k: {"gold": v["gold"]} for k, v in history["cases"].items()},
               cases=[{"case": c["case"], "prompt_sha256": c["prompt_sha256"]} for c in selected])
    inspected = _child(python, job, root / "inspect", 300)
    if inspected.get("status") != "completed":
        raise RuntimeError("actual AISBench CPU inspection failed: " + str(inspected.get("error")) + "; report=" + inspected["report"])
    plan = dict(inspected["plan"], python=python, command=command, model_config=str(model_config), client_root=job["client_root"],
                cases=job["cases"], case_prompts=inspected["case_prompts"], timeout_seconds=service_config.get("phase_timeout_seconds", 1800))
    preflights, expected = {}, {}
    model = plan["endpoint"].get("model") or service_config.get("served_model_name")
    if not isinstance(model, str) or not model:
        raise ValueError("cannot bind CPU client model discovery to the service model name")
    if model != service_config.get("served_model_name"):
        raise ValueError("actual client model name differs from configured service served_model_name")
    for mode in MODES:
        print(f"CLIENT_PREFLIGHT mode={mode} resource=CPU-only requests=4", flush=True)
        with RecordingProxy(root / mode, model=model) as proxy:
            result = _child(python, dict(action="generate", plan=plan, mode=mode, proxy_port=proxy.port), root / mode, 300)
            preflights[mode] = _mode_result(proxy, result)
            expected[mode] = {r["messages_sha256"]: json.loads(Path(r["request"]).read_bytes()) for r in proxy.records}
            if mode != "as_configured" and any(body.get("chat_template_kwargs", {}).get("enable_thinking") is not (mode == "enabled")
                                                for body in expected[mode].values()):
                preflights[mode].update(status="failed", error="actual client wire lacks the explicit top-level thinking control")
    plan.update(preflight=preflights, expected_bodies=expected)
    baseline_rows = preflights["as_configured"]["client"].get("rows", [])
    plan["baseline_bodies_by_case"] = {row["case"]: expected["as_configured"][row["messages_sha256"]]
                                       for row in baseline_rows if row.get("messages_sha256") in expected["as_configured"]}
    plan["comparison_contract"]["wire_bodies_sha256"] = digest(expected)
    plan["protected_sha256"] = inspected["plan"]["protected_sha256"]
    verify_inputs(plan)
    plan["status"] = "completed" if all(p["status"] == "completed" for p in preflights.values()) else "failed"
    plan["report"] = str(root / "plan.json")
    atomic_json(root / "plan.json", plan)
    if plan["status"] != "completed":
        raise RuntimeError("actual AISBench CPU serializer/SSE preflight failed; report=" + plan["report"])
    return plan


def run_client_controls(plan, cases, arm_config, arm_dir):
    """Use a running managed NPU service, max 12 generation forwards per arm."""
    root = Path(arm_dir) / "ordinary-client"
    root.mkdir(parents=True, exist_ok=True)
    selected = {c["case"]: c["prompt_sha256"] for c in cases if c.get("category") != "synthetic_state_control"}
    if selected != {c["case"]: c["prompt_sha256"] for c in plan["cases"]}:
        raise ValueError("client case selection changed after preflight")
    verify_inputs(plan)
    result = dict(status="running", modes={}, forwarded_requests=0, max_forwarded_requests=12,
                  source_identity=plan["comparison_contract"], inputs_unchanged=None,
                  endpoint_substitution=dict(configured=plan["endpoint"], diagnostic=dict(host="127.0.0.1", port=arm_config["port"])),
                  scope="actual AISBench adapter, selected requests; serial diagnostic rather than original concurrent benchmark",
                  report=str(root / "report.json"))
    for mode in MODES:
        print(f"CLIENT_CONTROL mode={mode} resource=CPU+NPU requests_at_most=4 port={arm_config['port']}", flush=True)
        try:
            verify_inputs(plan)
            with RecordingProxy(root / mode, target=("127.0.0.1", arm_config["port"]), expected=plan["expected_bodies"][mode],
                                timeout=plan["timeout_seconds"]) as proxy:
                child = _child(plan["python"], dict(action="generate", plan=plan, mode=mode, proxy_port=proxy.port),
                               root / mode, 4 * plan["timeout_seconds"] + 120)
                result["modes"][mode] = _mode_result(proxy, child)
        except Exception as error:
            result["modes"][mode] = dict(status="failed", error=type(error).__name__ + ": " + str(error),
                                         traceback=traceback.format_exc())
        result["forwarded_requests"] = sum(m.get("forwarded_requests", 0) for m in result["modes"].values())
        atomic_json(root / "report.json", result)
        print(f"CLIENT_CONTROL_DONE mode={mode} status={result['modes'][mode]['status']}", flush=True)
    verify_inputs(plan)
    result["inputs_unchanged"] = True
    result["status"] = "completed" if all(m["status"] == "completed" for m in result["modes"].values()) else "failed"
    result["response_ids"] = sorted({i for m in result["modes"].values() for i in m.get("response_ids", [])})
    # HTTP IDs are kept verbatim. Mapping chatcmpl IDs to worker request IDs
    # requires actual worker evidence and is intentionally not guessed here.
    result["worker_request_ids"] = []
    atomic_json(root / "report.json", result)
    return result


def _load_live(job, temporary_directory):
    root = Path(job["client_root"])
    os.chdir(root)
    sys.path.insert(0, str(root))
    from mmengine.config import Config
    from ais_bench.benchmark.cli.argument_parser import ArgumentParser
    from ais_bench.benchmark.cli.config_manager import ConfigManager
    if not Path(inspect.getfile(ConfigManager)).resolve().is_relative_to(root.resolve()):
        raise ValueError("AISBench imported from a different installed package than the explicit model config")
    old = sys.argv
    try:
        sys.argv = [job["command"], *CLIENT_ARGS]
        cfg = ConfigManager(ArgumentParser().parse_args())._get_config_from_arg()
    finally:
        sys.argv = old
    if len(cfg.models) != 1 or len(cfg.datasets) != 1:
        raise ValueError("live AISBench must resolve one model and one dataset")
    if canonical(cfg.models) != canonical(Config.fromfile(job["model_config"]).models):
        raise ValueError("AISBench resolved model differs from explicit live model config")
    if cfg.models[0].get("max_out_len") != 1024:
        raise ValueError("configured max_out_len must remain 1024")
    if cfg.models[0].get("generation_kwargs", {}).get("num_return_sequences", 1) != 1:
        raise ValueError("one answer per question required")
    if cfg.models[0].get("generation_kwargs", {}).get("n", 1) != 1:
        raise ValueError("one choice per question required")
    # Follow ConfigManager._dump_and_reload_config from the Jan-19 client:
    # mmengine preserves lazy import information when dumping and returns the
    # serialized types expected by its build helper. Do not depend on newer
    # AISBench-only conversion helpers or stringify callables ourselves.
    with tempfile.TemporaryDirectory(prefix="live-client-config-", dir=temporary_directory) as directory:
        snapshot = Path(directory) / "config.py"
        cfg.dump(str(snapshot))
        loaded = Config.fromfile(str(snapshot), format_python_code=False)
    return loaded.models[0], loaded.datasets[0]


def _inspect_worker(job):
    searched = subprocess.run([job["command"], *CLIENT_ARGS[:-1], "--search"], cwd=job["client_root"],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if searched.returncode or job["model_config"] not in searched.stdout + searched.stderr:
        raise ValueError("ais_bench --search did not resolve explicit live model config")
    model, dataset = _load_live(job, Path(job["result"]).parent)
    from ais_bench.benchmark.utils.config import build_dataset_from_cfg
    from ais_bench.benchmark.datasets.utils.datasets import get_data_path
    from ais_bench.benchmark.registry import ICL_RETRIEVERS
    loaded = build_dataset_from_cfg(copy.deepcopy(dataset))
    samples = list(loaded.test)
    metadata = metadata_from_dataset(dataset, samples, job["expected_questions"])
    rounds = dataset["infer_cfg"]["prompt_template"]["template"]["round"]
    index_by_sha = {digest([dict(role=rounds[0]["role"], prompt=rounds[0]["prompt"].format(**sample))]): index
                    for index, sample in enumerate(samples)}
    retriever_config = copy.deepcopy(dataset["infer_cfg"]["retriever"])
    retriever_config.update(dataset=loaded, prompt_template=dataset["infer_cfg"].get("prompt_template"),
                            ice_template=dataset["infer_cfg"].get("ice_template"))
    retriever = ICL_RETRIEVERS.build(retriever_config)
    indices = retriever.retrieve()
    reader = getattr(retriever, "dataset_reader", None)
    if not callable(getattr(reader, "get_max_out_len", None)):
        raise ValueError("cannot inspect live dataset output-budget override; unsupported reader seam")
    dataset_limits = reader.get_max_out_len()
    prompts, selected_limits = {}, {}
    for case in job["cases"]:
        index = index_by_sha[case["prompt_sha256"]]
        limit = dataset_limits[index] if dataset_limits is not None else None
        effective_limit = limit if limit else model["max_out_len"]
        if effective_limit != 1024:
            raise ValueError("selected question has a dataset output-budget override different from 1024")
        selected_limits[case["case"]] = effective_limit
        ice = retriever.generate_ice(indices[index])
        prompt = retriever.generate_prompt_for_generate_task(index, ice, gen_field_replace_token="")
        prompts[case["case"]] = dict(prompt=canonical(prompt), dataset_index=index,
                                    prompt_sha256=case["prompt_sha256"])
    data_file = Path(get_data_path(dataset["path"])).resolve(strict=True)
    hashes = _source_hashes(job["client_root"], job["model_config"], job["command"], data_file)
    cfg_hash = digest(canonical(dict(model=model, dataset=dataset)))
    relative_hashes = {str(Path(p).relative_to(job["client_root"])): value for p, value in hashes.items()
                       if Path(p).is_relative_to(job["client_root"]) and
                       "configs" not in Path(p).relative_to(job["client_root"]).parts}
    comparison_model = {k: v for k, v in canonical(model).items()
                        if k not in {"host_ip", "host_port", "url", "enable_ssl", "api_key", "path"}}
    comparison_dataset = {k: v for k, v in canonical(dataset).items() if k != "path"}
    plan = dict(endpoint=endpoint_metadata(model),
                request_settings={k: v for k, v in canonical(model).items() if k not in {"api_key", "url"}},
                generation_settings=canonical(model.get("generation_kwargs", {})),
                chat_template_kwargs=canonical(model.get("generation_kwargs", {}).get("chat_template_kwargs")),
                config_sha256=cfg_hash, protected_sha256=hashes,
                selected_output_caps=selected_limits,
                comparison_contract=dict(client_source_sha256=digest(relative_hashes),
                                         scientific_config_sha256=digest(dict(model=comparison_model, dataset=comparison_dataset)),
                                         question_set_sha256=digest(metadata),
                                         max_out_len=1024, modes=list(MODES)),
                dataset=canonical(dataset), interpreter=sys.executable,
                scope="live trusted client configuration and retriever; archived Python never executed")
    return dict(status="completed", plan=plan, case_prompts=prompts)


async def _generate_worker(job):
    plan = job["plan"]
    verify_inputs(plan)
    model_config, dataset = _load_live(plan, Path(job["result"]).parent)
    if digest(canonical(dict(model=model_config, dataset=dataset))) != plan["config_sha256"]:
        raise ValueError("resolved live config changed since preparation")
    from ais_bench.benchmark.utils.config import build_model_from_cfg
    from ais_bench.benchmark.models.output import RequestOutput
    from ais_bench.benchmark.utils.prompt import PromptList
    from ais_bench.benchmark.registry import TEXT_POSTPROCESSORS
    import ais_bench.benchmark.utils.postprocess.model_postprocessors  # registration
    modified = mode_config(model_config, job["mode"])
    # Endpoint-only substitution is recorded. The adapter's native HTTP stack,
    # sampling, retries and stream options are not patched or reimplemented.
    modified.update(host_ip="127.0.0.1", host_port=job["proxy_port"], url="", enable_ssl=False)
    model = build_model_from_cfg(modified)
    if not inspect.iscoroutinefunction(model.generate) or not getattr(model, "is_chat_api", True):
        raise ValueError("installed AISBench generate seam unsupported; no emulated transport fallback")
    signature = inspect.signature(model.generate)
    signature.bind(None, 1024, RequestOutput())
    if not Path(inspect.getfile(type(model))).resolve().is_relative_to(Path(plan["client_root"]).resolve()):
        raise ValueError("actual adapter class is outside the verified live AISBench source tree")
    # This is the installed implementation used by normal evaluation. Keep its
    # source identity in evidence so a supported signature alone is not mistaken
    # for cross-version semantic equivalence.
    result = dict(status="running", rows=[], adapter=type(model).__module__ + "." + type(model).__name__,
                  generate_signature=str(signature), mode=job["mode"],
                  adapter_source=str(Path(inspect.getfile(type(model))).resolve()),
                  generate_source=str(Path(inspect.getfile(model.generate)).resolve()))
    for case in plan["cases"]:
        row = dict(case=case["case"], prompt_sha256=case["prompt_sha256"])
        try:
            prompt_data = plan["case_prompts"][case["case"]]
            template = prompt_data["prompt"]
            prompt = model.parse_template(PromptList(template) if isinstance(template, list) else template, mode="gen")
            output = RequestOutput()
            output.data_id = prompt_data["dataset_index"]
            await asyncio.wait_for(model.generate(prompt, 1024, output), timeout=plan.get("timeout_seconds", 1800))
            row.update({k: canonical(getattr(output, k, None)) for k in
                        ("success", "content", "reasoning_content", "input_tokens", "output_tokens", "error_info")})
            prediction = output.get_prediction()
            if not isinstance(prediction, str):
                raise ValueError("actual client returned non-text prediction for one-choice diagnostic")
            row["prediction"] = canonical(prediction)
            row["messages_sha256"] = digest(getattr(output, "input", None))
            post = model_config.get("pred_postprocessor")
            processed = prediction
            if post:
                kwargs = copy.deepcopy(post)
                proc = kwargs.pop("type")
                if isinstance(proc, str):
                    proc = TEXT_POSTPROCESSORS.get(proc)
                if not callable(proc):
                    raise ValueError("live model postprocessor is not callable")
                processed = proc(prediction, **kwargs)
            row["model_postprocessed_text"] = canonical(processed)
        except Exception as error:
            row.update(success=False, error=type(error).__name__ + ": " + str(error))
            traceback.print_exc()
        result["rows"].append(row)
        atomic_json(Path(job["result"]), result)
    verify_inputs(plan)
    result["status"] = "completed" if all(r.get("success") is True for r in result["rows"]) else "failed"
    result["inputs_unchanged"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    args = parser.parse_args()
    job = json.loads(Path(args.worker).read_bytes())
    try:
        result = _inspect_worker(job) if job["action"] == "inspect" else asyncio.run(_generate_worker(job))
    except BaseException as error:
        traceback.print_exc()
        result = dict(status="failed", error=type(error).__name__ + ": " + str(error), traceback=traceback.format_exc())
    atomic_json(Path(job["result"]), result)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
