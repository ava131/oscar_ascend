"""Bounded ordinary-file backing for immutable checkpoint objects (#125/#171).

SQLite serializes capacity reservations and leases across TP workers. Payload
files are private to this cache; device copies are supplied by the connector.
"""
import hashlib
import os
from pathlib import Path
import sqlite3
import time
import threading
from contextlib import contextmanager
from .offload_diagnostics import phase, observed

CHUNK_BYTES = 64 << 20


@contextmanager
def copy_stream(torch, stream):
    with torch.npu.stream(stream):
        try:
            yield
        finally:
            stream.synchronize()


class FileCache:
    def __init__(self, root, capacity=1 << 40, headroom=256 << 30):
        self.root = Path(root) / "oscar-files-v1"
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity, self.headroom = capacity, headroom
        self._buffers = threading.local()
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS objects (key TEXT PRIMARY KEY, checkpoint TEXT, size INTEGER, checksum TEXT, touched REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS leases (checkpoint TEXT PRIMARY KEY, count INTEGER)")

    @contextmanager
    def engine_session(self):
        import fcntl
        with (self.root / "engine.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Session-only reuse: remove indexed objects of the stopped engine.
            with self.transaction() as db:
                for (key,) in db.execute("SELECT key FROM objects").fetchall():
                    self.path(key).unlink(missing_ok=True)
                    self.path(key).with_suffix(".tmp").unlink(missing_ok=True)
                db.execute("DELETE FROM objects")
                db.execute("DELETE FROM leases")
            yield

    @observed("file_transfer_total")
    def transfer(self, key, ranges, operation):
        """Synchronous raw-byte copies; caller retains native page references."""
        import torch
        size = sum(r.size_bytes for r in ranges)
        if not hasattr(self._buffers, "tensor"):
            self._buffers.tensor = torch.empty(CHUNK_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
            self._buffers.stream = torch.npu.Stream()
        buffer = self._buffers.tensor
        host = memoryview(buffer.numpy())
        stream = self._buffers.stream
        views = [r.byte_view() for r in ranges]
        with copy_stream(torch, stream):
            if operation == "save":
                def chunks():
                    filled = 0
                    for view in views:
                        offset = 0
                        while offset < view.numel():
                            n = min(buffer.numel() - filled, view.numel() - offset)
                            buffer[filled:filled+n].copy_(view[offset:offset+n], non_blocking=True)
                            filled, offset = filled+n, offset+n
                            if filled == buffer.numel():
                                stream.synchronize()
                                yield host[:filled]
                                filled = 0
                    if filled:
                        stream.synchronize()
                        yield host[:filled]
                self.put(key, chunks(), size)
            else:
                index = offset = copied = 0
                for chunk in self.read(key, host):
                    start = 0
                    while start < len(chunk):
                        if index >= len(views):
                            raise ValueError("file payload exceeds destination")
                        n = min(len(chunk)-start, views[index].numel()-offset)
                        views[index][offset:offset+n].copy_(buffer[start:start+n], non_blocking=True)
                        start, offset, copied = start+n, offset+n, copied+n
                        if offset == views[index].numel():
                            index, offset = index+1, 0
                    stream.synchronize()
                if copied != size:
                    raise ValueError("file payload shorter than destination")
        return size

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.root / "index.sqlite", timeout=60)
        try:
            with phase("sqlite_lock_wait"):
                db.execute("BEGIN IMMEDIATE")
            with phase("sqlite_transaction"):
                yield db
                db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def path(self, key):
        return self.root / (hashlib.sha256(key.encode()).hexdigest() + ".kv")

    @staticmethod
    def checkpoint(key):
        return key.split("/g", 1)[0]

    def lease(self, keys, delta):
        with self.transaction() as db:
            for group in {self.checkpoint(k) for k in keys}:
                db.execute("INSERT OR IGNORE INTO leases VALUES (?,0)", (group,))
                db.execute("UPDATE leases SET count=count+? WHERE checkpoint=?", (delta, group))
                if db.execute("SELECT count FROM leases WHERE checkpoint=?", (group,)).fetchone()[0] < 0:
                    raise RuntimeError("unbalanced file-cache lease")

    def exists(self, keys):
        db = sqlite3.connect(self.root / "index.sqlite", timeout=60)
        try:
            return tuple(bool(db.execute("SELECT checksum FROM objects WHERE key=? AND checksum IS NOT NULL", (k,)).fetchone()) and self.path(k).is_file() for k in keys)
        finally:
            db.close()

    @observed("file_put_including_staging")
    def put(self, key, chunks, size):
        group = self.checkpoint(key)
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone():
                raise RuntimeError("duplicate immutable file-cache object")
            while True:
                used = db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0]
                pending = db.execute("SELECT COALESCE(SUM(size),0) FROM objects WHERE checksum IS NULL").fetchone()[0]
                fs = os.statvfs(self.root)
                if used + size <= self.capacity and fs.f_bavail * fs.f_frsize >= self.headroom + pending + size:
                    break
                victim = db.execute("SELECT o.checkpoint FROM objects o LEFT JOIN leases l ON o.checkpoint=l.checkpoint WHERE o.checkpoint!=? AND COALESCE(l.count,0)=0 GROUP BY o.checkpoint HAVING COUNT(*)=COUNT(checksum) ORDER BY MIN(touched) LIMIT 1", (group,)).fetchone()
                if not victim:
                    raise OSError("file cache capacity/headroom exhausted; all candidates leased")
                for (old,) in db.execute("SELECT key FROM objects WHERE checkpoint=?", victim).fetchall():
                    self.path(old).unlink(missing_ok=True)
                db.execute("DELETE FROM objects WHERE checkpoint=?", victim)
            db.execute("INSERT INTO objects VALUES (?,?,?,NULL,?)", (key, group, size, time.time()))
        target = self.path(key)
        temporary = target.with_suffix(".tmp")
        try:
            h, count = hashlib.sha256(), 0
            with temporary.open("xb") as out:
                for chunk in chunks:
                    h.update(chunk)
                    count += len(chunk)
                    if out.write(chunk) != len(chunk):
                        raise OSError("short cache write")
                if count != size:
                    raise ValueError("cache payload length mismatch")
                out.flush()
                with phase("file_fsync"):
                    os.fsync(out.fileno())
            temporary.replace(target)
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with phase("directory_fsync"):
                    os.fsync(directory)
            finally:
                os.close(directory)
            with self.transaction() as db:
                db.execute("UPDATE objects SET checksum=? WHERE key=?", (h.hexdigest(), key))
        except BaseException:
            temporary.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            with self.transaction() as db:
                db.execute("DELETE FROM objects WHERE key=?", (key,))
            raise

    def read(self, key, buffer):
        with self.transaction() as db:
            row = db.execute("SELECT size,checksum FROM objects WHERE key=?", (key,)).fetchone()
            if row is None or row[1] is None:
                raise OSError("missing committed file-cache object")
            db.execute("UPDATE objects SET touched=? WHERE key=?", (time.time(), key))
        h, count = hashlib.sha256(), 0
        with self.path(key).open("rb", buffering=0) as stream:
            while (n := stream.readinto(buffer)):
                data = buffer[:n]
                h.update(data)
                count += n
                yield data
        if (count, h.hexdigest()) != row:
            raise OSError("file-cache checksum/length mismatch")
