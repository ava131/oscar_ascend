import pytest
from oscar_ascend.integration import offload_diagnostics as diagnostic
from oscar_ascend.integration import flight_recorder


def test_phase_preserves_failure_and_transfer_identity(monkeypatch):
    rows = []
    monkeypatch.setattr(flight_recorder, "record", lambda event, **fields: rows.append(fields))
    token = diagnostic.context.set({"event_id": "original-job", "rank": 2})
    error = ValueError("original failure")
    try:
        with pytest.raises(ValueError) as caught:
            with diagnostic.phase("test"):
                raise error
        assert caught.value is error
        assert rows[0]["event_id"] == "original-job"
        assert rows[0]["success"] is False
        assert rows[0]["host_elapsed_s"] >= 0
    finally:
        diagnostic.context.reset(token)
