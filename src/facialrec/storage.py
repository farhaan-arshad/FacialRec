"""Thread-safe SQLite storage for face embeddings and attendance logs."""

from __future__ import annotations

import csv
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class FaceDatabase:
    """Thread-safe SQLite database for people, face embeddings, and attendance logs."""

    def __init__(self, db_path: str | Path = "data/facialrec.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                encoding BLOB NOT NULL,
                source_path TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                liveness_verified INTEGER NOT NULL DEFAULT 0,
                timestamp TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def add_person_embedding(
        self,
        name: str,
        encoding: np.ndarray,
        source_path: str | None = None,
    ) -> int:
        """Insert a face embedding for a person, creating the person if needed."""
        now = self._now_iso()
        blob = np.asarray(encoding, dtype=np.float32).tobytes()

        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO people (name, created_at) VALUES (?, ?)",
                (name, now),
            )
            row = self._conn.execute(
                "SELECT id FROM people WHERE name = ?",
                (name,),
            ).fetchone()
            person_id = int(row["id"])

            cursor = self._conn.execute(
                """
                INSERT INTO embeddings (person_id, encoding, source_path, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (person_id, blob, source_path, now),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def get_all_embeddings(self) -> tuple[list[np.ndarray], list[str]]:
        """Return all stored face encodings and their corresponding person names."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.encoding, p.name
                FROM embeddings e
                JOIN people p ON e.person_id = p.id
                ORDER BY e.id ASC
                """
            ).fetchall()

        encodings = [
            np.frombuffer(row["encoding"], dtype=np.float32).copy() for row in rows
        ]
        names = [str(row["name"]) for row in rows]
        return encodings, names

    def has_source_path(self, source_path: str) -> bool:
        """Return True if an embedding with the given source_path already exists."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM embeddings WHERE source_path = ? LIMIT 1",
                (source_path,),
            ).fetchone()
        return row is not None

    def list_people(self) -> list[dict[str, Any]]:
        """List all enrolled people with their embedding sample counts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.id, p.name, COUNT(e.id) AS sample_count, p.created_at
                FROM people p
                LEFT JOIN embeddings e ON e.person_id = p.id
                GROUP BY p.id
                ORDER BY p.name ASC
                """
            ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "name": str(row["name"]),
                "sample_count": int(row["sample_count"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def rename_person(self, old_name: str, new_name: str) -> bool:
        """Rename an enrolled person. Returns True if a record was updated."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE people SET name = ? WHERE name = ?",
                (new_name, old_name),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def delete_person(self, name: str) -> bool:
        """Delete a person and their cascaded embeddings. Returns True if deleted."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM people WHERE name = ?",
                (name,),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def log_attendance(
        self,
        person_name: str,
        confidence: float,
        liveness_verified: bool = False,
        cooldown_seconds: float = 300.0,
    ) -> bool:
        """Log an attendance event unless Unknown or within the cooldown window."""
        if person_name == "Unknown":
            return False

        now = datetime.now(timezone.utc)

        with self._lock:
            last_row = self._conn.execute(
                """
                SELECT timestamp
                FROM attendance_logs
                WHERE person_name = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (person_name,),
            ).fetchone()

            if last_row is not None:
                last_ts = datetime.fromisoformat(last_row["timestamp"])
                if (now - last_ts).total_seconds() < cooldown_seconds:
                    return False

            self._conn.execute(
                """
                INSERT INTO attendance_logs (person_name, confidence, liveness_verified, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (person_name, float(confidence), int(liveness_verified), now.isoformat()),
            )
            self._conn.commit()
            return True

    def get_attendance_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent attendance logs ordered most recent first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, person_name, confidence, liveness_verified, timestamp
                FROM attendance_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "person_name": str(row["person_name"]),
                "confidence": float(row["confidence"]),
                "liveness_verified": bool(row["liveness_verified"]),
                "timestamp": str(row["timestamp"]),
            }
            for row in rows
        ]

    def export_attendance_csv(self, filepath: str) -> int:
        """Export all attendance logs to a CSV file and return the exported row count."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, person_name, confidence, liveness_verified, timestamp
                FROM attendance_logs
                ORDER BY id ASC
                """
            ).fetchall()

        with open(filepath, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["id", "person_name", "confidence", "liveness_verified", "timestamp"]
            )
            for row in rows:
                writer.writerow(
                    [
                        row["id"],
                        row["person_name"],
                        row["confidence"],
                        row["liveness_verified"],
                        row["timestamp"],
                    ]
                )

        return len(rows)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
