"""Single-host, engine-private mailbox for worker completion notifications."""

import sqlite3
import tempfile
import threading
from pathlib import Path


class AckQueue:
    def __init__(self, path: Path, connection: sqlite3.Connection, directory=None):
        self.path = str(path)
        self._connection = connection
        self._directory = directory
        self._lock = threading.Lock()

    @classmethod
    def create(cls):
        directory = tempfile.TemporaryDirectory(prefix="oscar-sparsepc-")
        path = Path(directory.name, "acks.db")
        connection = sqlite3.connect(path, check_same_thread=False)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(
                "CREATE TABLE ack (kind TEXT NOT NULL, generation INTEGER NOT NULL, "
                "rank INTEGER NOT NULL, size INTEGER NOT NULL)"
            )
        except BaseException:
            connection.close()
            directory.cleanup()
            raise
        return cls(path, connection, directory)

    @classmethod
    def open(cls, path: str):
        # mode=rw prevents a late worker from creating an empty database after
        # the scheduler for its engine has already shut down.
        file = Path(path).absolute()
        connection = sqlite3.connect(file.as_uri() + "?mode=rw", uri=True, check_same_thread=False)
        connection.execute("PRAGMA synchronous=NORMAL")
        return cls(file, connection)

    def put_many(self, records):
        if not records:
            return
        with self._lock, self._connection:
            self._connection.executemany("INSERT INTO ack VALUES (?, ?, ?, ?)", records)

    def take(self) -> list[tuple[str, int, int, int]]:
        with self._lock, self._connection:
            if self._connection.execute("SELECT 1 FROM ack LIMIT 1").fetchone() is None:
                return []
            self._connection.execute("BEGIN IMMEDIATE")
            rows = self._connection.execute(
                "SELECT kind, generation, rank, size FROM ack ORDER BY rowid"
            ).fetchall()
            self._connection.execute("DELETE FROM ack")
            return rows

    def close(self):
        with self._lock:
            self._connection.close()
            if self._directory is not None:
                self._directory.cleanup()
                self._directory = None
