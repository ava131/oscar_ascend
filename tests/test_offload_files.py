import pytest
from oscar_ascend.integration.offload_files import FileCache


def test_streamed_roundtrip_and_corruption(tmp_path):
    cache = FileCache(tmp_path, 1024, 0)
    key = "oscar/model/session/event/g0/b0/r0"
    cache.put(key, [b"abc", b"defgh"], 8)
    assert cache.exists([key, "missing"]) == (True, False)
    assert b"".join(bytes(c) for c in cache.read(key, bytearray(3))) == b"abcdefgh"
    cache.path(key).write_bytes(b"abcxefgh")
    with pytest.raises(OSError, match="checksum"):
        list(cache.read(key, bytearray(3)))


def test_eviction_is_whole_checkpoint_and_respects_lease(tmp_path):
    cache = FileCache(tmp_path, 12, 0)
    keys = [f"oscar/m/s/first/g0/b0/r{r}" for r in range(2)]
    for key in keys:
        cache.put(key, [b"1234"], 4)
    cache.lease(keys, 1)
    new = "oscar/m/s/second/g0/b0/r0"
    with pytest.raises(OSError, match="capacity"):
        cache.put(new, [b"12345678"], 8)
    cache.lease(keys, -1)
    cache.put(new, [b"12345678"], 8)
    assert cache.exists(keys) == (False, False)
    assert cache.exists([new]) == (True,)


def test_failed_save_never_publishes_and_releases_reservation(tmp_path):
    cache = FileCache(tmp_path, 8, 0)
    with pytest.raises(ValueError, match="length"):
        cache.put("bad", [b"123"], 8)
    assert cache.exists(["bad"]) == (False,)
    cache.put("good", [b"12345678"], 8)


def test_session_lock_and_owned_cleanup(tmp_path):
    cache = FileCache(tmp_path, 100, 0)
    unrelated = cache.root / "user-notes.txt"
    unrelated.write_text("keep")
    cache.put("old", [b"abc"], 3)
    with cache.engine_session():
        assert cache.exists(["old"]) == (False,)
        with pytest.raises(BlockingIOError):
            with FileCache(tmp_path, 100, 0).engine_session():
                pass
    assert unrelated.read_text() == "keep"


def test_staged_bytes_cross_components_and_chunks(tmp_path, monkeypatch):
    import contextlib
    import torch
    from types import SimpleNamespace
    from oscar_ascend.integration import offload_files
    from oscar_ascend.integration.offload_payload import TransferRange
    monkeypatch.setattr(offload_files, "CHUNK_BYTES", 4)
    empty = torch.empty
    def host_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", host_empty)
    syncs = []
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        Stream=lambda: SimpleNamespace(synchronize=lambda: syncs.append(True)),
        stream=lambda stream: contextlib.nullcontext()), raising=False)
    cache = FileCache(tmp_path, 100, 0)
    source = torch.arange(17, dtype=torch.uint8)
    target = torch.zeros_like(source)
    cache.transfer("object", [TransferRange(source, 0, 7), TransferRange(source, 7, 10)], "save")
    cache.transfer("object", [TransferRange(target, 0, 12), TransferRange(target, 12, 5)], "load")
    assert torch.equal(source, target)
    assert len(syncs) >= 10
