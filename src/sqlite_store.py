"""SQLite storage for Condition E: the same records and interface as IrysBlackboard."""

import json
import os
from pathlib import Path
import sqlite3
import tempfile

DIR_ENV = "SQLITE_STATE_DIR"


class SQLiteBlackboard:
    """One database file per trial run. Files are kept only if SQLITE_STATE_DIR is set."""

    backend = "sqlite"
    server = f"sqlite@{sqlite3.sqlite_version}"

    def __init__(self, key):
        directory = os.getenv(DIR_ENV, "").strip()
        self._temporary = None if directory else tempfile.TemporaryDirectory(prefix="deal15-")
        root = Path(directory or self._temporary.name)
        root.mkdir(parents=True, exist_ok=True)
        self._path = root / f"{key.replace('/', '_')}.sqlite3"
        self.location = self._path.name
        if self._path.exists():
            raise ValueError("trial database already exists")
        self._db = sqlite3.connect(self._path)
        with self._db:
            self._db.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, "
                             "kind TEXT NOT NULL, content TEXT NOT NULL)")

    def append(self, record):
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO records (kind, content) VALUES (?, ?)",
                (record["kind"], json.dumps(record, ensure_ascii=False)))
        return f"r{cursor.lastrowid}"

    def records(self):
        return [(f"r{i}", json.loads(content)) for i, content in
                self._db.execute("SELECT id, content FROM records ORDER BY id")]

    def restart(self):
        """Close the connection and reopen the existing file."""
        self._db.close()
        self._db = None
        # mode=rw: fail rather than silently create an empty database.
        self._db = sqlite3.connect(f"{self._path.resolve().as_uri()}?mode=rw", uri=True)

    def close(self):
        if self._db is not None:
            self._db.close()
        if self._temporary is not None:
            self._temporary.cleanup()
