"""Archive #182 (extends #180/#181): CPU contracts for the live-client seam."""
import asyncio
import copy
import http.client
import json
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools import service_client_wire as wire


def request(port, obj=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode()
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def body(index=0):
    return dict(model="qwen3.8", stream=True, max_tokens=1024,
                messages=[dict(role="user", content="问题" + str(index))],
                stream_options={"include_usage": True}, temperature=0.01,
                chat_template_kwargs={"enable_thinking": False})


def test_sse_fragmented_utf8_crlf_and_unicode_separator():
    original = wire._stub_bytes()
    reassembled = b"".join(original[i:i+1] for i in range(len(original)))
    parsed = wire.parse_sse(reassembled)
    assert parsed["reasoning_content"] == "检查\u2028reason"
    assert parsed["content"] == "The correct answer is (B)"
    assert parsed["finish_reason"] == "stop"
    assert parsed["completion_tokens"] == 17
    assert parsed["termination"] == "verified"
    assert parsed["response_ids"] == ["chatcmpl-cpu-preflight"]


def test_missing_usage_is_unknown_not_zero_and_mismatch_is_preserved():
    raw = b'data: {"choices":[{"delta":{"content":"B"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
    parsed = wire.parse_sse(raw)
    assert parsed["completion_tokens"] is None
    assert parsed["finish_reason"] == "length"
    assert parsed["termination"] == "verified"
    good = wire.compare_client(parsed, dict(content="B", reasoning_content="", output_tokens=0))
    assert good == dict(status="passed", fields=dict(content=True, reasoning_content=True, completion_tokens=None), usage_status="unknown")
    assert wire.compare_client(parsed, dict(content="", reasoning_content=""))["status"] == "failed"


@pytest.mark.parametrize("raw", [
    b'data: {"choices":[]}\n\n',
    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]',
    b'data: [DONE]\n\ndata: {"choices":[]}\n\n',
    b'data: {bad}\n\ndata: [DONE]\n\n',
])
def test_incomplete_or_invalid_sse_is_not_success(raw):
    assert wire.parse_sse(raw)["termination"] == "incomplete_or_unknown"


def test_deep_kwargs_preserved_and_modes_only_change_thinking():
    original = dict(generation_kwargs=dict(temperature=.01, top_k=20, extra_body=dict(
        chat_template_kwargs=dict(enable_thinking=True, another=[1, {"nested": "value"}]),
        custom={"keep": True}), stream_options={"include_usage": False}))
    saved = copy.deepcopy(original)
    assert wire.mode_config(original, "as_configured") == original
    changed = wire.mode_config(original, "disabled")
    assert original == saved
    assert changed["generation_kwargs"]["extra_body"]["custom"] == {"keep": True}
    assert changed["generation_kwargs"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert changed["generation_kwargs"]["extra_body"]["chat_template_kwargs"] == dict(enable_thinking=False, another=[1, {"nested": "value"}])
    assert changed["generation_kwargs"]["stream_options"] == {"include_usage": False}


def test_proxy_stub_counts_requests_blocks_retries_and_preserves_raw_bytes(tmp_path):
    with wire.RecordingProxy(tmp_path) as proxy:
        raw = json.dumps(body(), ensure_ascii=False, indent=2).encode()
        status, response = request(proxy.port, raw=raw)
        assert status == 200 and wire.parse_sse(response)["done"]
        assert request(proxy.port, raw=raw)[0] == 409
        for index in range(1, 4):
            assert request(proxy.port, body(index))[0] == 200
        assert request(proxy.port, body(4))[0] == 409
    assert len(proxy.records) == 4
    assert len(proxy.rejected) == 2
    assert Path(proxy.records[0]["request"]).read_bytes() == raw
    assert proxy.server.socket.fileno() == -1


def test_proxy_rejects_changed_sampling_before_forward(tmp_path):
    expected = body()
    changed = body()
    changed["temperature"] = .5
    with wire.RecordingProxy(tmp_path, target=("127.0.0.1", 1), expected={wire.digest(expected["messages"]): expected}) as proxy:
        assert request(proxy.port, changed)[0] == 409
    assert not proxy.records
    assert "changed since CPU preflight" in proxy.rejected[0]["error"]


@pytest.fixture
def upstream():
    received = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, raw))
            if self.path.endswith("/render"):
                data = json.dumps({"prompt_token_ids": [1, 2, 3], "prompt": "text<think>"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                data = wire._stub_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                for i in range(0, len(data), 3):
                    self.wfile.write(data[i:i+3])
                    self.wfile.flush()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, received
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_proxy_forwards_original_bytes_and_observes_server_render(tmp_path, upstream):
    server, received = upstream
    raw = json.dumps(body(), ensure_ascii=False, indent=2).encode()
    with wire.RecordingProxy(tmp_path, target=("127.0.0.1", server.server_port)) as proxy:
        status, output = request(proxy.port, raw=raw)
    assert status == 200
    assert received == [("/v1/chat/completions/render", raw), ("/v1/chat/completions", raw)]
    assert output == wire._stub_bytes()
    record = proxy.records[0]
    assert record["forwarded"] is True
    assert record["render"]["status"] == "observed"
    assert record["render"]["fields"][1]["ends_with_open_think"] is True
    assert record["wire"]["completion_tokens"] == 17


def test_render_unsupported_is_not_local_template_proof():
    assert wire.render_summary({"strange": 5})["status"] == "unsupported_response_shape"


def test_endpoint_metadata_never_includes_credentials_or_query():
    data = wire.endpoint_metadata(dict(host_ip="127.0.0.1", host_port=9090, model="model", api_key="secret",
                                       url="https://name:password@localhost:9090/v1?key=secret"))
    assert data["url"] == dict(scheme="https", host="localhost", port=9090, path="/v1")
    assert "password" not in json.dumps(data)
    assert "secret" not in json.dumps(data)


def test_interpreter_comes_from_live_entrypoint(tmp_path):
    path = tmp_path / "ais_bench"
    path.write_text("#!" + sys.executable + "\npass\n")
    assert wire._normal_interpreter(path) == str(Path(sys.executable).absolute())
    alias = tmp_path / "venv" / "bin" / "python"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(sys.executable)
    path.write_text("#!" + str(alias) + "\npass\n")
    assert wire._normal_interpreter(path) == str(alias)
    path.write_text("#!/bin/sh\nexit 0\n")
    with pytest.raises(ValueError, match="Python"):
        wire._normal_interpreter(path)


@pytest.fixture
def live_client(tmp_path, monkeypatch):
    """Installed-client stand-in; this tests the seam, not a real AISBench release."""
    root = tmp_path / "client"
    root.mkdir()
    def write(name, text):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path
    write("mmengine/config.py", '''import runpy
class Config:
    def __init__(self, data): self.__dict__.update(data)
    @staticmethod
    def fromfile(path, **kwargs):
        data=runpy.run_path(path)
        return Config({k:data[k] for k in ('models','datasets')})
    def dump(self, path):
        def value(obj):
            if isinstance(obj,dict): return {k:value(v) for k,v in obj.items()}
            if isinstance(obj,list): return [value(v) for v in obj]
            if isinstance(obj,type): return obj.__module__+'.'+obj.__name__
            return obj
        with open(path,'w') as stream:
            for k in ('models','datasets'): stream.write(k+'='+repr(value(getattr(self,k)))+'\\n')
''')
    write("ais_bench/benchmark/cli/argument_parser.py", '''class ArgumentParser:
    def parse_args(self): return None
''')
    write("ais_bench/benchmark/cli/config_manager.py", '''from mmengine.config import Config
class ConfigManager:
    def __init__(self, parsed): pass
    def _get_config_from_arg(self):
        return Config.fromfile('ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py')
''')
    write("ais_bench/benchmark/registry.py", '''class Retriever:
    def __init__(self, cfg):
        self.cfg=cfg
        self.dataset_reader=type('Reader',(),dict(get_max_out_len=lambda self:None))()
    def retrieve(self): return [[] for _ in range(127)]
    def generate_ice(self, ids): return ''
    def generate_prompt_for_generate_task(self, index, ice, **kwargs):
        return [dict(role='HUMAN', prompt='Question '+str(index))]
class Registry:
    def build(self, cfg): return Retriever(cfg)
    def get(self, key): return lambda text, **kwargs: text.split('</think>')[-1].strip()
ICL_RETRIEVERS=Registry()
TEXT_POSTPROCESSORS=Registry()
''')
    write("ais_bench/benchmark/utils/prompt.py", "class PromptList(list): pass\n")
    write("ais_bench/benchmark/datasets/utils/datasets.py", "def get_data_path(path): return path\n")
    write("ais_bench/benchmark/utils/postprocess/model_postprocessors.py", "# live registration module\n")
    write("ais_bench/benchmark/models/output.py", '''class RequestOutput:
    def __init__(self):
        self.content=''; self.reasoning_content=''; self.input_tokens=0; self.output_tokens=0
        self.success=False; self.error_info=''; self.input=None
    def get_prediction(self):
        return self.reasoning_content+'</think>'+self.content if self.reasoning_content else self.content
''')
    write("ais_bench/benchmark/utils/config.py", '''import copy, json, urllib.request, asyncio
from ais_bench.benchmark.models.output import RequestOutput
def build_dataset_from_cfg(cfg):
    samples=[dict(i=i, answer='B', difficulty='easy' if i%2 else 'hard', length='short') for i in range(127)]
    return type('Dataset', (), dict(test=samples))()
class LiveAdapter:
    is_chat_api=True
    def __init__(self, cfg): self.cfg=cfg
    def parse_template(self, prompt, mode): return prompt
    async def generate(self, prompt, max_out_len, output):
        output.input=[dict(role='user', content=item['prompt']) for item in prompt]
        body=dict(stream=True, messages=output.input, stream_options=dict(include_usage=True))
        body.update(copy.deepcopy(self.cfg['generation_kwargs']))
        body.update(model=self.cfg['model'], max_tokens=max_out_len)
        url='http://127.0.0.1:'+str(self.cfg['host_port'])+'/v1/chat/completions'
        def fetch():
            req=urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type':'application/json'})
            return urllib.request.urlopen(req, timeout=10).read()
        raw=await asyncio.to_thread(fetch)
        for line in raw.decode().replace('\\r\\n','\\n').split('\\n'):
            if not line.startswith('data: ') or line=='data: [DONE]': continue
            obj=json.loads(line[6:])
            for choice in obj.get('choices', []):
                output.content+=choice['delta'].get('content','')
                output.reasoning_content+=choice['delta'].get('reasoning_content','')
            if obj.get('usage'):
                output.input_tokens=obj['usage']['prompt_tokens']; output.output_tokens=obj['usage']['completion_tokens']
        output.success=True
def build_model_from_cfg(cfg):
    cfg['type'].split('.') # Like the installed helper, require post-dump string types.
    return LiveAdapter(cfg)
''')
    data = write("dataset.json", "[]")
    config = write("ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py", f'''from ais_bench.benchmark.utils.config import LiveAdapter
models=[dict(type=LiveAdapter, max_out_len=1024, host_ip='127.0.0.1', host_port=9090, model='qwen3.8',
generation_kwargs=dict(temperature=.01, top_p=.95, extra_body={{'custom':{{'keep':True}}}}),
pred_postprocessor=dict(type='extract-non-reasoning-content'))]
datasets=[dict(abbr='LongBenchv2', path={str(data)!r}, infer_cfg=dict(
prompt_template=dict(template=dict(round=[dict(role='HUMAN', prompt='Question {{i}}')])),
retriever=dict(type='ZeroRetriever')), eval_cfg={{}})]
''')
    command = write("bin/ais_bench", "#!" + sys.executable + "\nprint(" + repr(str(config)) + ")\n")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", str(command.parent) + ":" + __import__('os').environ["PATH"])
    history = {"cases": {wire.digest([dict(role="HUMAN", prompt="Question " + str(i))]): dict(gold="B") for i in range(127)}}
    cases = [dict(case="case" + str(i), prompt_sha256=wire.digest([dict(role="HUMAN", prompt="Question " + str(i))]), category="drop") for i in range(4)]
    return root, config, history, cases


def test_live_subprocess_preflight_and_service_modes(tmp_path, live_client, upstream):
    root, config, history, cases = live_client
    server, received = upstream
    plan = wire.prepare_client(config, tmp_path, history, cases, tmp_path / "out", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))
    assert plan["status"] == "completed"
    assert len(plan["baseline_bodies_by_case"]) == 4
    assert plan["generation_settings"]["extra_body"]["custom"]["keep"] is True
    assert plan["preflight"]["as_configured"]["forwarded_requests"] == 0
    assert all(r["model_postprocessed_text"] == "The correct answer is (B)" for r in plan["preflight"]["as_configured"]["client"]["rows"])
    baseline = plan["baseline_bodies_by_case"]["case0"]
    assert "chat_template_kwargs" not in baseline
    assert plan["expected_bodies"]["disabled"][wire.digest(baseline["messages"])]["chat_template_kwargs"]["enable_thinking"] is False
    report = wire.run_client_controls(plan, cases, {"port": server.server_port}, tmp_path / "arm")
    assert report["status"] == "completed"
    assert report["forwarded_requests"] == 12
    assert len(received) == 24  # render + generation, never a hidden retry
    assert report["inputs_unchanged"] is True
    assert report["worker_request_ids"] == []
    assert report["modes"]["disabled"]["output_audit"]["recorded_completion_tokens"]["max"] == 17


def test_preflight_rejects_model_name_mismatch_before_npu(tmp_path, live_client):
    root, config, history, cases = live_client
    with pytest.raises(ValueError, match="model name differs"):
        wire.prepare_client(config, tmp_path, history, cases, tmp_path / "out", {"served_model_name": "different"})


def test_source_drift_stops_generation(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("original")
    plan = dict(protected_sha256={str(source): wire.sha(source)})
    wire.verify_inputs(plan)
    source.write_text("changed")
    with pytest.raises(ValueError, match="changed after preflight"):
        wire.verify_inputs(plan)


def test_one_control_mode_failure_does_not_erase_other_modes(tmp_path, live_client, upstream, monkeypatch):
    root, config, history, cases = live_client
    server, received = upstream
    plan = wire.prepare_client(config, tmp_path, history, cases, tmp_path / "out", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))
    original = wire._child
    def child(python, job, directory, timeout):
        if job.get("mode") == "disabled":
            return dict(status="failed", error="unsupported client mode", rows=[])
        return original(python, job, directory, timeout)
    monkeypatch.setattr(wire, "_child", child)
    report = wire.run_client_controls(plan, cases, {"port": server.server_port}, tmp_path / "arm")
    assert report["status"] == "failed"
    assert report["modes"]["as_configured"]["status"] == "completed"
    assert report["modes"]["disabled"]["status"] == "failed"
    assert report["modes"]["enabled"]["status"] == "completed"
    assert report["forwarded_requests"] == 8
    assert json.loads(Path(report["report"]).read_bytes())["status"] == "failed"


def test_preflight_rejects_serializer_that_drops_explicit_thinking(tmp_path, live_client):
    root, config, history, cases = live_client
    adapter = root / "ais_bench/benchmark/utils/config.py"
    source = adapter.read_text()
    adapter.write_text(source.replace("body.update(model=self.cfg['model'], max_tokens=max_out_len)",
                                      "body.pop('chat_template_kwargs',None)\n        body.update(model=self.cfg['model'], max_tokens=max_out_len)"))
    with pytest.raises(RuntimeError, match="serializer/SSE preflight failed"):
        wire.prepare_client(config, tmp_path, history, cases, tmp_path / "out", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))
    report = json.loads((tmp_path / "out/client-preflight/plan.json").read_bytes())
    assert report["preflight"]["as_configured"]["status"] == "completed"
    assert "lacks the explicit" in report["preflight"]["disabled"]["error"]
    assert "lacks the explicit" in report["preflight"]["enabled"]["error"]


def test_dataset_output_override_refused_in_cpu_inspection(tmp_path, live_client):
    root, config, history, cases = live_client
    registry = root / "ais_bench/benchmark/registry.py"
    registry.write_text(registry.read_text().replace("get_max_out_len=lambda self:None", "get_max_out_len=lambda self:[2048]*127"))
    with pytest.raises(RuntimeError, match="dataset output-budget override"):
        wire.prepare_client(config, tmp_path, history, cases, tmp_path / "out", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))


def test_portable_comparison_excludes_only_transport_placement(tmp_path, live_client):
    root, config, history, cases = live_client
    one = wire.prepare_client(config, tmp_path, history, cases, tmp_path / "one", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))
    config.write_text(config.read_text().replace("host_port=9090", "host_port=1010"))
    two = wire.prepare_client(config, tmp_path, history, cases, tmp_path / "two", dict(served_model_name="qwen3.8", phase_timeout_seconds=10))
    assert one["config_sha256"] != two["config_sha256"]
    assert one["endpoint"] != two["endpoint"]
    assert one["comparison_contract"] == two["comparison_contract"]


def test_full_benchmark_proxy_allows_concurrency_retries_and_checks_protocol(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with wire.RecordingProxy(tmp_path, benchmark_cap=4096, disable_thinking=True) as proxy:
        bodies = [dict(body(i), max_tokens=4096) for i in range(8)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda b: request(proxy.port, b), bodies))
        assert all(code == 200 for code, _ in results)
        assert request(proxy.port, bodies[0])[0] == 200
        assert len(proxy.records) == 9 and len(proxy.seen) == 8
        wrong = dict(body(9), max_tokens=4096, chat_template_kwargs={'enable_thinking': True})
        assert request(proxy.port, wrong)[0] == 409
        assert request(proxy.port, body(10))[0] == 409
