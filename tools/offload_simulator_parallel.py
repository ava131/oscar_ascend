"""Archive #94/#95/#125/#128: bounded, owned simulator case processes.

This supervisor does not load a simulator or alter a kernel. Each command gets
its own session, working directory and log; callers supply isolated TMPDIRs.
Only the main thread owns signals and lifecycle. Log mirroring uses live_log's
existing reader thread, which never launches or supervises a case.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

from tools.phase import PhaseResult, atomic_json, cleanup_group, live_log, terminal_line


@dataclass
class _Running:
    spec: dict
    started: float
    log: Path
    context: object
    stream: object
    process: subprocess.Popen | None = None
    next_heartbeat: float = 0.0


def _validate(specs, timeout, jobs, grace):
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("case supervision must run in the main thread")
    if type(jobs) is not int or not 1 <= jobs <= 4:
        raise ValueError("case jobs must be an integer in [1, 4]")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("case timeout must be finite and positive")
    if not math.isfinite(grace) or grace < 0:
        raise ValueError("case cleanup grace must be finite and nonnegative")
    if not isinstance(specs, list) or not specs:
        raise ValueError("at least one case specification is required")
    normalized, names, directories = [], set(), set()
    for spec in specs:
        name = spec["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("case names must be safe nonempty log filenames")
        cwd = Path(spec["cwd"]).resolve()
        if name in names or cwd in directories:
            raise ValueError("case names and working directories must be unique")
        if not cwd.is_dir():
            raise ValueError(f"case working directory does not exist: {cwd}")
        command = spec["command"]
        if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
            raise ValueError("case command must be a nonempty list of strings")
        environment = dict(spec["env"])
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in environment.items()):
            raise ValueError("case environment must contain string keys and values")
        environment["PYTHONUNBUFFERED"] = "1"
        normalized.append({"name": name, "command": list(command), "cwd": cwd, "env": environment})
        names.add(name)
        directories.add(cwd)
    return normalized


def _open_case(spec, log_dir):
    logfile = log_dir / (spec["name"] + ".log")
    context = live_log(logfile, mode=spec["env"].get("OSCAR_TERMINAL_LOG_MODE"))
    stream = context.__enter__()
    started = time.monotonic()
    return _Running(spec, started, logfile, context, stream, next_heartbeat=started + 15)


def _finish(case, log_dir, returncode, *, timed_out=False, interrupted=False, reason=None):
    """Clean a single owned group, close its log, and write its final receipt."""
    errors, cleaned = [], True
    if reason:
        try:
            case.stream.write(reason + "\n")
        except Exception as error:
            errors.append(f"log write: {error}")
    if case.process is not None:
        try:
            cleaned = cleanup_group(case.process, case.spec["grace"])
        except BaseException as error:
            cleaned = False
            errors.append(f"cleanup: {type(error).__name__}: {error}")
        try:
            case.stream.write(f"CHILD_RETURN_CODE {case.process.returncode}\n")
        except Exception as error:
            errors.append(f"log write: {error}")
    try:
        case.context.__exit__(None, None, None)
    except BaseException as error:
        errors.append(f"log forwarding: {type(error).__name__}: {error}")
    if errors:
        cleaned = False
        terminal_line(f"[oscar-offload-sim] CLEANUP_ERROR phase={case.spec['name']} {'; '.join(errors)}", stderr=True)
    if not cleaned and returncode == 0:
        returncode = 125
    result = PhaseResult(case.spec["name"], case.spec["command"], returncode,
                         round(time.monotonic() - case.started, 6) if case.process is not None else 0.0,
                         timed_out, interrupted, str(case.log), cleaned)
    # live_log has drained before this final parent line; write and mirror once.
    with case.log.open("a", encoding="utf-8") as stream:
        for error in errors:
            stream.write("CLEANUP_ERROR " + error + "\n")
        stream.write("RESULT " + json.dumps(asdict(result)) + "\n")
    atomic_json(log_dir / (case.spec["name"] + ".json"), asdict(result))
    terminal_line(f"[oscar-offload-sim] {'PASSED' if returncode == 0 else 'FAILED'} "
                  f"phase={result.phase} rc={returncode} log={case.log}")
    return result


def run_cases(specs: list[dict], *, log_dir: Path, timeout: float, jobs: int = 2,
              grace: float = 5) -> list[PhaseResult]:
    """Run up to ``jobs`` independent cases and stop admission on first failure.

    Results use observation/completion order, so the initiating nonzero exit
    precedes cancellation receipts. Cancellation is rc=130/interrupted=True;
    the terminated child's actual exit is retained in its log. Never-started
    cases also receive receipts. Normal child exits are not rewritten. Signals
    stop admission and cleanup all owned groups before restoring the caller's
    handlers. Unexpected supervisor exceptions are re-raised after cleanup.
    """
    specs = _validate(specs, timeout, jobs, grace)
    for spec in specs:
        spec["grace"] = grace
    log_dir = Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    results, active, previous = [], {}, {}
    cursor, received_signal = 0, None
    stop_reason = None

    def on_signal(signum, _frame):
        nonlocal received_signal
        received_signal = signum

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, on_signal)
        while cursor < len(specs) or active:
            if received_signal is not None:
                stop_reason = f"CANCELED signal={received_signal}"
                break
            now = time.monotonic()
            for name, case in list(active.items()):
                code = case.process.poll()
                expired = code is None and now - case.started >= timeout
                if code is not None or expired:
                    result = _finish(case, log_dir, 124 if expired else code, timed_out=expired,
                                     reason=f"TIMEOUT phase={name} limit={timeout}s" if expired else None)
                    del active[name]
                    results.append(result)
                    if result.returncode:
                        stop_reason = f"CANCELED after phase={name} rc={result.returncode}"
                        break
                elif now >= case.next_heartbeat:
                    terminal_line(f"[oscar-offload-sim] phase={name} running "
                                  f"seconds={now-case.started:.1f} log={case.log}")
                    case.next_heartbeat = now + 15
            if stop_reason:
                break
            while cursor < len(specs) and len(active) < jobs and received_signal is None:
                spec = specs[cursor]
                case = _open_case(spec, log_dir)
                cursor += 1
                active[spec["name"]] = case
                case.stream.write(f"START phase={spec['name']} cwd={spec['cwd']} "
                                  f"command={json.dumps(spec['command'])}\n")
                try:
                    case.process = subprocess.Popen(spec["command"], cwd=spec["cwd"], env=spec["env"],
                                                    stdin=subprocess.DEVNULL, stdout=case.stream,
                                                    stderr=subprocess.STDOUT, start_new_session=True)
                except OSError as error:
                    result = _finish(case, log_dir, 127, reason=f"EXEC_ERROR {error}")
                    del active[spec["name"]]
                    results.append(result)
                    stop_reason = f"CANCELED after phase={spec['name']} rc=127"
                    break
            if stop_reason:
                break
            if active:
                time.sleep(0.05)
    except BaseException as error:
        stop_reason = f"CANCELED supervisor exception={type(error).__name__}: {error}"
        raise
    finally:
        # No signal handler raises inside cleanup: a second signal cannot skip
        # reaping another case's owned process group.
        cleanup_errors = []
        try:
            for name, case in list(active.items()):
                try:
                    results.append(_finish(case, log_dir, 130, interrupted=True,
                                           reason=stop_reason or "CANCELED supervisor shutdown"))
                except BaseException as error:
                    cleanup_errors.append(error)
                finally:
                    del active[name]
            for spec in specs[cursor:]:
                try:
                    case = _open_case(spec, log_dir)
                    results.append(_finish(case, log_dir, 130, interrupted=True,
                                           reason=(stop_reason or "CANCELED supervisor shutdown") + " before launch"))
                except BaseException as error:
                    cleanup_errors.append(error)
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        if cleanup_errors:
            raise RuntimeError("parallel case cleanup/reporting failed: " + "; ".join(map(str, cleanup_errors)))
    return results
