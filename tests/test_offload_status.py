"""Archive #94/#95/#125/#148/#150: terminal evidence is not a lookup promise."""
import json

import pytest

from oscar_ascend.offload_status import OffloadStatus
from tools.phase import _compact_should_mirror


def test_ready_and_saves_do_not_claim_external_reuse(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("OSCAR_TRACE_DIR", raising=False)
    reporter = OffloadStatus(tmp_path)
    reporter.emit("INITIALIZING")
    reporter.emit("READY", backend="memcache")
    reporter.record_counter("saved_bundles")
    record = reporter.emit("SAVE_COMPLETE", saved_tokens=2304)
    assert record["state"] == "READY" and record["reuse_verified"] is False
    assert "[oscar-offload]" in capsys.readouterr().out
    status = json.loads(next(tmp_path.glob("*-status.json")).read_text())
    assert status["reuse_verified"] is False
    assert status["counters"]["saved_bundles"] == 1
    assert len(next(tmp_path.glob("*.jsonl")).read_text().splitlines()) == 3


def test_only_scheduler_verified_consumption_can_report_working(tmp_path):
    reporter = OffloadStatus(tmp_path)
    with pytest.raises(ValueError, match="verified=True"):
        reporter.emit("WORKING", matched_tokens=2304)
    worker = OffloadStatus(tmp_path, scope="worker", rank=1)
    with pytest.raises(ValueError, match="scheduler"):
        worker.emit("WORKING", verified=True)
    record = reporter.emit("WORKING", verified=True, restored_prefix_tokens=2304)
    assert record["reuse_verified"] is True
    assert worker.state == "INITIALIZING"


def test_summary_is_host_poll_throttled_and_aggregates_counts(tmp_path, monkeypatch):
    now = [10.0]
    monkeypatch.setattr("oscar_ascend.offload_status.time.monotonic", lambda: now[0])
    reporter = OffloadStatus(tmp_path)
    reporter.record_counter("restored_tokens", 2304)
    assert not reporter.maybe_summary()
    now[0] = 39.9
    assert not reporter.maybe_summary()
    now[0] = 40.0
    assert reporter.maybe_summary()
    status = json.loads(next(tmp_path.glob("*-status.json")).read_text())
    assert status["counters"]["restored_tokens"] == 2304
    assert status["reuse_verified"] is False
    assert not reporter.maybe_summary()


def test_worker_error_visible_without_trace_or_terminal_optin(tmp_path, capsys):
    reporter = OffloadStatus(tmp_path, scope="worker", rank=3, emit_terminal=False)
    reporter.emit("ERROR", error="backend unavailable")
    assert "backend unavailable" in capsys.readouterr().err
    assert json.loads(next(tmp_path.glob("*-status.json")).read_text())["state"] == "ERROR"


def test_different_process_scopes_do_not_overwrite_status(tmp_path):
    OffloadStatus(tmp_path, scope="scheduler").emit("READY")
    OffloadStatus(tmp_path, scope="worker_0").emit("INITIALIZING")
    assert len(list(tmp_path.glob("*-status.json"))) == 2


def test_compact_terminal_preserves_worker_prefixed_offload_receipts():
    assert _compact_should_mirror('(Worker_TP0 pid=1) [oscar-offload] {"event":"READY"}', {})


def test_disk_failure_still_prints_original_error(tmp_path, capsys):
    path = tmp_path / "not-a-directory"
    path.write_text("occupied")
    with pytest.raises(OSError):
        OffloadStatus(path).emit("ERROR", error="original failure")
    output = capsys.readouterr().err
    assert "original failure" in output and "LOG_WRITE_FAILED" in output


def test_quiet_receipts_are_durable_but_errors_always_visible(tmp_path, capsys):
    reporter = OffloadStatus(tmp_path)
    reporter.emit("SAVE_COMPLETE", terminal=False, saved_tokens=2304)
    reporter.emit("WORKING", terminal=False, verified=True, restored_prefix_tokens=2304)
    assert capsys.readouterr().out == ""
    records = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert [record["event"] for record in records] == ["SAVE_COMPLETE", "WORKING"]
    assert all("terminal" not in record for record in records)
    reporter.emit("DEGRADED", terminal=False, error="save unavailable")
    reporter.emit("ERROR", terminal=False, error="load failed")
    output = capsys.readouterr()
    assert "save unavailable" in output.out and "load failed" in output.err


def test_summary_forwards_inflight_gauges(tmp_path):
    reporter = OffloadStatus(tmp_path)
    assert reporter.maybe_summary(force=True, in_flight_loads=2, in_flight_saves=1,
                                  retained_checkpoints=3)
    status = json.loads(next(tmp_path.glob("*-status.json")).read_text())
    assert (status["in_flight_loads"], status["in_flight_saves"], status["retained_checkpoints"]) == (2, 1, 3)
