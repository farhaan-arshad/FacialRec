"""Unit tests for facialrec.pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from facialrec.liveness import BlinkLivenessDetector
from facialrec.pipeline import DetectionResult, RecognitionPipeline
from facialrec.storage import FaceDatabase


class _StubRecognizer:
    """Deterministic recognizer stub returning preconfigured matches."""

    def __init__(self, matches: list[dict]) -> None:
        self._matches = matches

    def recognize_frame(self, bgr_frame: np.ndarray) -> list[dict]:
        return list(self._matches)


def test_process_frame_logs_attendance() -> None:
    db = FaceDatabase(":memory:")
    try:
        stub = _StubRecognizer(
            [
                {
                    "location": (10, 60, 60, 10),
                    "name": "Alice",
                    "confidence": 92.5,
                }
            ]
        )
        liveness = BlinkLivenessDetector()
        pipeline = RecognitionPipeline(
            recognizer=stub,  # type: ignore[arg-type]
            liveness=liveness,
            db=db,
            enable_alerts=False,
            attendance_cooldown=300.0,
        )

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        results = pipeline.process_frame(frame, now=10.0)

        assert len(results) == 1
        det = results[0]
        assert isinstance(det, DetectionResult)
        assert det.name == "Alice"
        assert det.confidence == 92.5
        assert det.location == (10, 60, 60, 10)
        assert det.liveness_verified is False

        logs = db.get_attendance_logs()
        assert len(logs) == 1
        assert logs[0]["person_name"] == "Alice"
        assert logs[0]["confidence"] == 92.5
        assert logs[0]["liveness_verified"] is False
    finally:
        db.close()


def test_process_frame_unknown_alert_and_cooldown(tmp_path: Path) -> None:
    db = FaceDatabase(":memory:")
    try:
        stub = _StubRecognizer(
            [
                {
                    "location": (5, 45, 45, 5),
                    "name": "Unknown",
                    "confidence": 0.0,
                }
            ]
        )
        alerts_dir = tmp_path / "alerts"
        pipeline = RecognitionPipeline(
            recognizer=stub,  # type: ignore[arg-type]
            liveness=None,
            db=db,
            alerts_dir=str(alerts_dir),
            enable_alerts=True,
            alert_cooldown=30.0,
        )

        frame = np.zeros((80, 80, 3), dtype=np.uint8)

        # First unknown detection triggers snapshot
        pipeline.process_frame(frame, now=100.0)
        snapshots = list(alerts_dir.glob("unknown_*.jpg"))
        assert len(snapshots) == 1

        # Within cooldown -> no new snapshot
        pipeline.process_frame(frame, now=110.0)
        snapshots = list(alerts_dir.glob("unknown_*.jpg"))
        assert len(snapshots) == 1

        # After cooldown -> new snapshot created
        pipeline.process_frame(frame, now=131.0)
        snapshots = list(alerts_dir.glob("unknown_*.jpg"))
        assert len(snapshots) == 2

        # Unknown faces are never logged to attendance
        assert db.get_attendance_logs() == []
    finally:
        db.close()


def test_process_frame_empty_returns_empty() -> None:
    pipeline = RecognitionPipeline(recognizer=_StubRecognizer([]))  # type: ignore[arg-type]
    assert pipeline.process_frame(np.empty((0, 0, 3), dtype=np.uint8)) == []


def test_annotate_frame_shape_dtype_and_immutability() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detections = [
        DetectionResult((10, 60, 60, 10), "Alice", 94.0, liveness_verified=True),
        DetectionResult((15, 110, 65, 70), "Bob", 81.0, liveness_verified=False),
        DetectionResult((70, 120, 110, 80), "Unknown", 0.0, liveness_verified=False),
    ]

    annotated = RecognitionPipeline.annotate_frame(frame, detections, fps=29.9)

    assert annotated.shape == frame.shape
    assert annotated.dtype == frame.dtype
    assert annotated is not frame
    # Original frame remains unmodified
    assert np.all(frame == 0)
    # Annotated frame has drawn pixels
    assert np.any(annotated != 0)
