"""Unit tests for facialrec.storage.FaceDatabase."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from facialrec.storage import FaceDatabase


def _make_encoding(seed: float) -> np.ndarray:
    vec = np.full(128, seed, dtype=np.float32)
    return vec


def test_add_and_get_all_embeddings() -> None:
    db = FaceDatabase(":memory:")
    try:
        enc1 = _make_encoding(0.25)
        enc2 = _make_encoding(0.75)

        id1 = db.add_person_embedding("Alice", enc1, source_path="images/alice_1.jpg")
        id2 = db.add_person_embedding("Alice", enc2, source_path="images/alice_2.jpg")

        assert isinstance(id1, int)
        assert isinstance(id2, int)
        assert id2 > id1

        encodings, names = db.get_all_embeddings()
        assert names == ["Alice", "Alice"]
        assert len(encodings) == 2
        assert encodings[0].dtype == np.float32
        assert np.allclose(encodings[0], enc1)
        assert np.allclose(encodings[1], enc2)
    finally:
        db.close()


def test_has_source_path() -> None:
    db = FaceDatabase(":memory:")
    try:
        assert db.has_source_path("images/bob.jpg") is False
        db.add_person_embedding("Bob", _make_encoding(0.1), source_path="images/bob.jpg")
        assert db.has_source_path("images/bob.jpg") is True
        assert db.has_source_path("images/other.jpg") is False
    finally:
        db.close()


def test_list_people_rename_and_delete_cascade() -> None:
    db = FaceDatabase(":memory:")
    try:
        db.add_person_embedding("Charlie", _make_encoding(0.1))
        db.add_person_embedding("Charlie", _make_encoding(0.2))
        db.add_person_embedding("Alice", _make_encoding(0.3))

        people = db.list_people()
        assert [p["name"] for p in people] == ["Alice", "Charlie"]
        assert people[0]["sample_count"] == 1
        assert people[1]["sample_count"] == 2
        assert all("id" in p and "created_at" in p for p in people)

        assert db.rename_person("Charlie", "Chuck") is True
        assert db.rename_person("NonExistent", "Nobody") is False
        assert [p["name"] for p in db.list_people()] == ["Alice", "Chuck"]

        assert db.delete_person("Chuck") is True
        assert db.delete_person("Chuck") is False

        encodings, names = db.get_all_embeddings()
        assert names == ["Alice"]
        assert len(encodings) == 1
        assert [p["name"] for p in db.list_people()] == ["Alice"]
    finally:
        db.close()


def test_log_attendance_and_cooldown_and_unknown_skip() -> None:
    db = FaceDatabase(":memory:")
    try:
        assert db.log_attendance("Unknown", 0.0, liveness_verified=False) is False

        assert db.log_attendance("Alice", 95.5, liveness_verified=True, cooldown_seconds=300.0) is True
        # Within cooldown window -> deduplicated
        assert db.log_attendance("Alice", 96.0, liveness_verified=True, cooldown_seconds=300.0) is False
        # Zero cooldown allows immediate re-log
        assert db.log_attendance("Alice", 97.0, liveness_verified=False, cooldown_seconds=0.0) is True
        # Different person is unaffected by Alice's cooldown
        assert db.log_attendance("Bob", 88.0, liveness_verified=True, cooldown_seconds=300.0) is True

        logs = db.get_attendance_logs(limit=10)
        assert len(logs) == 3
        # Ordered most recent first
        assert [entry["person_name"] for entry in logs] == ["Bob", "Alice", "Alice"]
        assert logs[0]["liveness_verified"] is True
        assert logs[1]["liveness_verified"] is False
        assert logs[2]["confidence"] == 95.5

        limited = db.get_attendance_logs(limit=2)
        assert len(limited) == 2
        assert [entry["person_name"] for entry in limited] == ["Bob", "Alice"]
    finally:
        db.close()


def test_export_attendance_csv(tmp_path: Path) -> None:
    db = FaceDatabase(":memory:")
    try:
        db.log_attendance("Alice", 91.2, liveness_verified=True, cooldown_seconds=0.0)
        db.log_attendance("Bob", 84.5, liveness_verified=False, cooldown_seconds=0.0)

        out_csv = tmp_path / "exports" / "attendance.csv"
        count = db.export_attendance_csv(str(out_csv))
        assert count == 2
        assert out_csv.exists()

        with open(out_csv, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))

        assert rows[0] == ["id", "person_name", "confidence", "liveness_verified", "timestamp"]
        assert len(rows) == 3
        assert rows[1][1] == "Alice"
        assert rows[1][3] == "1"
        assert rows[2][1] == "Bob"
        assert rows[2][3] == "0"
    finally:
        db.close()
