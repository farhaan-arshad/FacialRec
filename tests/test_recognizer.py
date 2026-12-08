"""Unit tests for facialrec.recognizer."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from facialrec.recognizer import FaceRecognizer, calculate_confidence
from facialrec.storage import FaceDatabase


def _unit_vec(index: int) -> np.ndarray:
    vec = np.zeros(128, dtype=np.float64)
    vec[index] = 1.0
    return vec


def test_calculate_confidence_boundaries() -> None:
    assert calculate_confidence(0.0, tolerance=0.5) == pytest.approx(100.0)
    assert calculate_confidence(0.5, tolerance=0.5) == pytest.approx(50.0)
    assert calculate_confidence(0.51, tolerance=0.5) == 0.0


def test_match_encoding_with_synthetic_embeddings() -> None:
    db = FaceDatabase(":memory:")
    try:
        alice_enc = _unit_vec(0)
        bob_enc = _unit_vec(1)
        db.add_person_embedding("Alice", alice_enc)
        db.add_person_embedding("Bob", bob_enc)

        recognizer = FaceRecognizer(db=db, tolerance=0.5)

        # Exact match
        name, conf = recognizer.match_encoding(alice_enc)
        assert name == "Alice"
        assert conf == pytest.approx(100.0)

        # Close match within tolerance (distance = 0.2)
        near_bob = bob_enc.copy()
        near_bob[2] = 0.2
        name, conf = recognizer.match_encoding(near_bob)
        assert name == "Bob"
        assert conf == pytest.approx(80.0)

        # Farther than tolerance (distance = sqrt(0.6^2 + 1^2) > 0.5) -> Unknown
        stranger = _unit_vec(5)
        name, conf = recognizer.match_encoding(stranger)
        assert name == "Unknown"
        assert conf == 0.0
    finally:
        db.close()


def test_match_encoding_empty_db() -> None:
    db = FaceDatabase(":memory:")
    try:
        recognizer = FaceRecognizer(db=db, tolerance=0.5)
        name, conf = recognizer.match_encoding(_unit_vec(0))
        assert name == "Unknown"
        assert conf == 0.0
    finally:
        db.close()


def test_sync_images_dir_with_real_image(tmp_path: Path) -> None:
    sample_image = Path(__file__).resolve().parent.parent / "images" / "Elon Musk.jpg"
    assert sample_image.exists()

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    shutil.copy2(sample_image, images_dir / "Elon Musk.jpg")
    (images_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    db = FaceDatabase(":memory:")
    try:
        recognizer = FaceRecognizer(db=db, images_dir=str(images_dir))
        indexed = recognizer.sync_images_dir()
        assert indexed == 1
        assert recognizer.known_face_names == ["Elon Musk"]
        assert db.has_source_path(str(images_dir / "Elon Musk.jpg")) is True

        # Second sync skips already-indexed source_path
        assert recognizer.sync_images_dir() == 0

        # Non-existent directory returns 0
        missing_recognizer = FaceRecognizer(db=db, images_dir=str(tmp_path / "missing"))
        assert missing_recognizer.sync_images_dir() == 0
    finally:
        db.close()
