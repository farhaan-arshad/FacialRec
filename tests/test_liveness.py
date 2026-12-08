"""Unit tests for facialrec.liveness."""

from __future__ import annotations

import pytest

from facialrec.liveness import BlinkLivenessDetector, compute_ear


OPEN_EYE = [(0.0, 0.0), (1.0, 1.5), (3.0, 1.5), (4.0, 0.0), (3.0, -1.5), (1.0, -1.5)]
CLOSED_EYE = [(0.0, 0.0), (1.0, 0.2), (3.0, 0.2), (4.0, 0.0), (3.0, -0.2), (1.0, -0.2)]


def test_compute_ear_open_vs_closed_and_degenerate() -> None:
    open_ear = compute_ear(OPEN_EYE)
    closed_ear = compute_ear(CLOSED_EYE)

    assert open_ear == pytest.approx(0.75)
    assert closed_ear == pytest.approx(0.10)
    assert open_ear > 0.22
    assert closed_ear < 0.22

    # Fewer than 6 points -> 0.0
    assert compute_ear([]) == 0.0
    assert compute_ear(OPEN_EYE[:5]) == 0.0

    # Zero horizontal width (p1 == p4) -> 0.0
    zero_width_eye = [(2.0, 0.0), (2.0, 1.0), (2.0, 1.0), (2.0, 0.0), (2.0, -1.0), (2.0, -1.0)]
    assert compute_ear(zero_width_eye) == 0.0


def test_blink_liveness_detector_sequence_ttl_and_reset() -> None:
    detector = BlinkLivenessDetector(
        ear_threshold=0.22,
        consec_frames=2,
        verified_ttl=10.0,
    )

    # Initially unverified
    assert detector.is_verified("Alice", now=0.0) is False

    # Open eyes -> not verified
    verified, ear = detector.update_from_landmarks("Alice", OPEN_EYE, OPEN_EYE, now=1.0)
    assert verified is False
    assert ear > 0.22

    # Only 1 closed frame (< consec_frames=2) then open -> should NOT verify
    verified, _ = detector.update_from_landmarks("Alice", CLOSED_EYE, CLOSED_EYE, now=2.0)
    assert verified is False
    verified, _ = detector.update_from_landmarks("Alice", OPEN_EYE, OPEN_EYE, now=3.0)
    assert verified is False

    # 2 consecutive closed frames then open -> triggers blink verification
    detector.update_from_landmarks("Alice", CLOSED_EYE, CLOSED_EYE, now=4.0)
    detector.update_from_landmarks("Alice", CLOSED_EYE, CLOSED_EYE, now=5.0)
    verified, _ = detector.update_from_landmarks("Alice", OPEN_EYE, OPEN_EYE, now=6.0)
    assert verified is True
    assert detector.is_verified("Alice", now=6.0) is True

    # Within TTL (10.0s from verification at t=6.0)
    assert detector.is_verified("Alice", now=16.0) is True
    # Past TTL
    assert detector.is_verified("Alice", now=16.01) is False

    # Reset single subject vs all subjects
    detector.update_from_landmarks("Bob", CLOSED_EYE, CLOSED_EYE, now=20.0)
    detector.update_from_landmarks("Bob", CLOSED_EYE, CLOSED_EYE, now=21.0)
    detector.update_from_landmarks("Bob", OPEN_EYE, OPEN_EYE, now=22.0)
    assert detector.is_verified("Bob", now=23.0) is True

    detector.reset("Alice")
    assert detector.is_verified("Alice", now=6.5) is False
    assert detector.is_verified("Bob", now=23.0) is True

    detector.reset()
    assert detector.is_verified("Bob", now=23.0) is False
