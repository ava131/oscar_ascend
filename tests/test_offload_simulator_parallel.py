"""HOST process-supervision tests; no SDK, simulator or NPU is executed."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from tools import offload_simulator_parallel as parallel


def spec(tmp_path, name, program, *arguments):
    cwd = tmp_path / name
    cwd.mkdir()
    temporary = cwd / "tmp"
    temporary.mkdir()
    return {"name": name, "command": [sys.executable, "-c", textwrap.dedent(program), *map(str, arguments)],
            "cwd": cwd, "env": dict(os.environ, TMPDIR=str(temporary), OSCAR_TERMINAL_LOG_MODE="full")}


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def wait_file(path, process=None, timeout=5):
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise AssertionError(f"child exited {process.returncode} before {path}")
        time.sleep(.01)
    assert path.exists(), f"missing {path}"


def test_cases_overlap_with_bounded_concurrency_and_isolated_cwd_logs(tmp_path):
    state = tmp_path / "concurrency.json"
    state.write_text('{"active":0,"peak":0}')
    program = """
        import fcntl,json,os,pathlib,sys,time
        state=pathlib.Path(sys.argv[1]); name=sys.argv[2]
        with state.open('r+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            v=json.load(f); v['active']+=1; v['peak']=max(v['peak'],v['active'])
            f.seek(0); json.dump(v,f); f.truncate(); f.flush()
        pathlib.Path('owner.json').write_text(json.dumps({'name':name,'cwd':os.getcwd(),'tmp':os.environ['TMPDIR']}))
        print('ONLY_'+name,flush=True)
        time.sleep(.2)
        with state.open('r+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            v=json.load(f); v['active']-=1
            f.seek(0); json.dump(v,f); f.truncate(); f.flush()
    """
    specs = [spec(tmp_path, f"case{i}", program, state, f"case{i}") for i in range(4)]
    old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    results = parallel.run_cases(specs, log_dir=tmp_path / "logs", timeout=5, jobs=2, grace=.2)
    assert len(results) == 4 and all(result.returncode == 0 and result.cleanup_complete for result in results)
    assert json.loads(state.read_text()) == {"active": 0, "peak": 2}
    assert {sig: signal.getsignal(sig) for sig in old} == old
    for result in results:
        cwd = tmp_path / result.phase
        assert json.loads((cwd / "owner.json").read_text()) == {
            "name": result.phase, "cwd": str(cwd), "tmp": str(cwd / "tmp")}
        log = Path(result.log).read_text()
        assert "ONLY_" + result.phase in log
        for other in {item.phase for item in results} - {result.phase}:
            assert "ONLY_" + other not in log
        assert json.loads((tmp_path / "logs" / (result.phase + ".json")).read_text()) == asdict(result)


def test_first_real_exit_is_preserved_and_active_group_and_queue_are_canceled(tmp_path):
    parent_pid, descendant_pid = tmp_path / "parent.pid", tmp_path / "descendant.pid"
    sleeper = spec(tmp_path, "active", """
        import pathlib,signal,subprocess,sys,time,os
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])
        def stop(signum, frame):
            child.terminate(); child.wait(timeout=2); raise SystemExit(0)
        signal.signal(signal.SIGTERM,stop)
        pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
        pathlib.Path(sys.argv[2]).write_text(str(child.pid))
        while True: time.sleep(.1)
    """, parent_pid, descendant_pid)
    failure = spec(tmp_path, "failure", """
        import pathlib,sys,time
        deadline=time.monotonic()+3
        while not pathlib.Path(sys.argv[1]).exists() and time.monotonic()<deadline: time.sleep(.01)
        assert pathlib.Path(sys.argv[1]).exists()
        print('EXPECTED_EXIT_17',flush=True)
        raise SystemExit(17)
    """, descendant_pid)
    marker = tmp_path / "must-not-start"
    queued = spec(tmp_path, "queued", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()", marker)
    results = parallel.run_cases([sleeper, failure, queued], log_dir=tmp_path / "logs",
                                 timeout=5, jobs=2, grace=.5)
    assert results[0].phase == "failure" and results[0].returncode == 17
    by_name = {result.phase: result for result in results}
    assert by_name["active"].returncode == by_name["queued"].returncode == 130
    assert by_name["active"].interrupted and by_name["queued"].interrupted
    assert all(result.cleanup_complete for result in results)
    assert by_name["queued"].elapsed_seconds == 0 and not marker.exists()
    assert gone(int(parent_pid.read_text())) and gone(int(descendant_pid.read_text()))
    assert "CHILD_RETURN_CODE" in Path(by_name["active"].log).read_text()


def test_deadline_records_timeout_and_reaps_owned_child(tmp_path):
    pidfile = tmp_path / "pid"
    child = spec(tmp_path, "deadline", """
        import os,pathlib,sys,time
        pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
        print('BEFORE_TIMEOUT',flush=True)
        time.sleep(30)
    """, pidfile)
    results = parallel.run_cases([child], log_dir=tmp_path / "logs", timeout=.2, jobs=1, grace=.2)
    assert len(results) == 1
    result = results[0]
    assert result.returncode == 124 and result.timed_out and not result.interrupted
    assert result.cleanup_complete and gone(int(pidfile.read_text()))
    assert "BEFORE_TIMEOUT" in Path(result.log).read_text() and "TIMEOUT" in Path(result.log).read_text()


def test_exec_error_keeps_127_and_does_not_launch_pending_case(tmp_path):
    invalid = spec(tmp_path, "missing-executable", "pass")
    invalid["command"] = [str(tmp_path / "absent-executable")]
    marker = tmp_path / "unexpected"
    queued = spec(tmp_path, "pending", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()", marker)
    results = parallel.run_cases([invalid, queued], log_dir=tmp_path / "logs", timeout=1, jobs=2, grace=.1)
    assert [result.returncode for result in results] == [127, 130]
    assert all(result.cleanup_complete for result in results) and not marker.exists()


def test_unexpected_supervisor_exception_still_cleans_started_group(tmp_path, monkeypatch):
    specs = [spec(tmp_path, name, "import time; time.sleep(30)") for name in ("started", "raises")]
    popen = parallel.subprocess.Popen
    children = []
    def launch(*args, **kwargs):
        if children:
            raise RuntimeError("injected supervisor exception")
        child = popen(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(parallel.subprocess, "Popen", launch)
    old = signal.getsignal(signal.SIGTERM)
    with pytest.raises(RuntimeError, match="injected supervisor exception"):
        parallel.run_cases(specs, log_dir=tmp_path / "logs", timeout=5, jobs=2, grace=.2)
    assert len(children) == 1 and children[0].poll() is not None and gone(children[0].pid)
    assert signal.getsignal(signal.SIGTERM) == old
    for name in ("started", "raises"):
        receipt = json.loads((tmp_path / "logs" / (name + ".json")).read_text())
        assert receipt["returncode"] == 130 and receipt["cleanup_complete"]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signals_cancel_children_and_restore_supervisor_handlers(tmp_path, signum):
    pidfile = tmp_path / "child.pid"
    item = spec(tmp_path, "signal-child", """
        import pathlib,os,sys,time
        pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
        time.sleep(30)
    """, pidfile)
    config = tmp_path / "spec.json"
    config.write_text(json.dumps(dict(item, cwd=str(item["cwd"]))))
    resultfile = tmp_path / "results.json"
    program = """
        import json,pathlib,signal,sys
        from dataclasses import asdict
        from tools.offload_simulator_parallel import run_cases
        old={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
        result=run_cases([json.loads(pathlib.Path(sys.argv[1]).read_text())],
                         log_dir=pathlib.Path(sys.argv[2]),timeout=10,jobs=1,grace=.2)
        assert all(signal.getsignal(sig)==handler for sig,handler in old.items())
        pathlib.Path(sys.argv[3]).write_text(json.dumps([asdict(item) for item in result]))
    """
    root = Path(__file__).resolve().parents[1]
    with (tmp_path / "supervisor.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-c", textwrap.dedent(program), str(config),
                                    str(tmp_path / "logs"), str(resultfile)], cwd=root,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_file(pidfile, process)
            os.kill(process.pid, signum)
            assert process.wait(timeout=5) == 0
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
    result = json.loads(resultfile.read_text())[0]
    assert result["returncode"] == 130 and result["interrupted"] and result["cleanup_complete"]
    assert gone(int(pidfile.read_text()))


@pytest.mark.parametrize("jobs", [0, 5, -1, True, 1.5])
def test_invalid_parallelism_rejected_before_any_process(tmp_path, jobs):
    item = spec(tmp_path, "unused", "pass")
    with pytest.raises(ValueError, match="case jobs"):
        parallel.run_cases([item], log_dir=tmp_path / "logs", timeout=1, jobs=jobs)
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("change", ["duplicate-name", "duplicate-cwd", "unsafe-name", "missing-cwd", "empty-command"])
def test_invalid_or_colliding_specs_are_rejected(tmp_path, change):
    a, b = spec(tmp_path, "a", "pass"), spec(tmp_path, "b", "pass")
    if change == "duplicate-name":
        b["name"] = a["name"]
    elif change == "duplicate-cwd":
        b["cwd"] = a["cwd"]
    elif change == "unsafe-name":
        b["name"] = "../escape"
    elif change == "missing-cwd":
        b["cwd"] = tmp_path / "absent"
    else:
        b["command"] = []
    with pytest.raises(ValueError):
        parallel.run_cases([a, b], log_dir=tmp_path / "logs", timeout=1)
    assert not (tmp_path / "logs").exists()
