"""Archive #94/#95/#125/#148/#150: visible, durable offload evidence.

No torch/vLLM imports, device timers, synchronization, or trace opt-in. The
scheduler supplies verified completion; lookup/configuration is not success.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import threading
import time


class OffloadStatus:
    """One process/scope reporter; summaries are polled from connector callbacks."""

    def __init__(self, log_dir=None, *, enabled=True, scope="scheduler", rank=None,
                 emit_terminal=True, summary_interval=30.0):
        if not isinstance(scope, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", scope):
            raise ValueError("offload reporter scope must be a simple identifier")
        if summary_interval != 30.0:
            raise ValueError("offload summaries use the fixed 30-second interval")
        directory = log_dir if log_dir is not None else os.environ.get("OSCAR_OFFLOAD_LOG_DIR")
        self.directory = Path(directory) if directory else None
        self.scope, self.rank = scope, rank
        self.enabled, self.emit_terminal = bool(enabled), bool(emit_terminal)
        self.pid = os.getpid()
        self.state = "INITIALIZING" if enabled else "DISABLED"
        self.reuse_verified = False
        self.counters: dict[str, int] = {}
        self._last_summary = time.monotonic()
        self._lock = threading.RLock()
        self._last_record = None

    def record_counter(self, name, delta=1):
        if not isinstance(name, str) or not name or type(delta) is not int or delta < 0:
            raise ValueError("offload counters require a name and nonnegative integer delta")
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + delta

    def emit(self, event, *, terminal=None, **fields):
        if not isinstance(event, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", event):
            raise ValueError("offload event must be an uppercase identifier")
        if event == "WORKING" and (self.scope != "scheduler" or fields.get("verified") is not True):
            raise ValueError("WORKING requires scheduler verified=True after restored-prefix consumption")
        if any(key in fields for key in ("event", "pid", "scope", "rank", "wall_time", "counters", "state", "reuse_verified")):
            raise ValueError("offload event fields cannot override reporter identity or state")
        with self._lock:
            next_state = event if event in {"DISABLED", "INITIALIZING", "READY", "WORKING", "DEGRADED", "ERROR", "STOPPED"} else self.state
            verified = self.reuse_verified or event == "WORKING"
            record = {"event": event, "pid": self.pid, "scope": self.scope, "rank": self.rank,
                      "wall_time": time.time(), "state": next_state, "reuse_verified": verified,
                      "counters": dict(self.counters), **fields}
            serialized = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
            # Terminal evidence comes first, so a disk error cannot hide the cause.
            visible = self.emit_terminal if terminal is None else terminal
            if visible or event in {"ERROR", "DEGRADED"}:
                print("[oscar-offload] " + serialized,
                      file=sys.stderr if event == "ERROR" else sys.stdout, flush=True)
            if self.directory is not None:
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    stem = f"{self.scope}-{self.pid}"
                    with (self.directory / f"{stem}.jsonl").open("a", encoding="utf-8") as output:
                        output.write(serialized + "\n")
                    status = self.directory / f"{stem}-status.json"
                    temporary = status.with_suffix(".tmp")
                    temporary.write_text(serialized + "\n", encoding="utf-8")
                    temporary.replace(status)
                except OSError as error:
                    print(f"[oscar-offload] ERROR event=LOG_WRITE_FAILED scope={self.scope} "
                          f"error={type(error).__name__}: {error}", file=sys.stderr, flush=True)
                    raise
            self.state, self.reuse_verified = next_state, verified
            self._last_record = record
            return record

    def maybe_summary(self, *, force=False, **fields):
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_summary < 30.0:
                return False
            total = self.counters.get("completed_prompt_tokens", 0)
            requests = self.counters.get("completed_requests", 0)
            fields["request_reuse_fraction"] = (self.counters.get("completed_reuse_requests", 0) / requests if requests else None)
            fields["combined_token_reuse_fraction"] = (1 - self.counters.get("completed_prefill_tokens", 0) / total if total else None)
            self.emit("SUMMARY", **fields)
            self._last_summary = now
            return True
