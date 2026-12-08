"""Blink-based liveness detection using Eye Aspect Ratio (EAR) and OpenCV fallback."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:  # pragma: no cover - optional runtime dependency
    face_recognition = None  # type: ignore[assignment]


Point2D = tuple[float, float]


def _euclidean_dist(p1: Point2D, p2: Point2D) -> float:
    """Return the Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_ear(eye_points: Sequence[Point2D]) -> float:
    """Compute the 6-point Eye Aspect Ratio (EAR).

    Uses the standard 6-point landmark ordering ``[p1, p2, p3, p4, p5, p6]``:
    ``EAR = (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4))``.
    Returns ``0.0`` if fewer than 6 points are provided or ``dist(p1, p4) == 0``.
    """
    if len(eye_points) < 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points[:6]
    vertical_a = _euclidean_dist(p2, p6)
    vertical_b = _euclidean_dist(p3, p5)
    horizontal_c = _euclidean_dist(p1, p4)
    if horizontal_c == 0.0:
        return 0.0

    return (vertical_a + vertical_b) / (2.0 * horizontal_c)


@dataclass
class _SubjectState:
    """Per-subject blink and liveness verification state."""

    closed_frames: int = 0
    blink_count: int = 0
    last_verified_at: float | None = None
    last_ear: float | None = None
    eyes_seen: bool = False


class BlinkLivenessDetector:
    """Detects eye blinks per subject to verify liveness within a TTL window."""

    def __init__(
        self,
        ear_threshold: float = 0.22,
        consec_frames: int = 2,
        verified_ttl: float = 30.0,
    ) -> None:
        """Initialize the detector with EAR threshold, blink frame count, and TTL."""
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.verified_ttl = verified_ttl
        self._states: dict[str, _SubjectState] = {}
        self._eye_cascade: cv2.CascadeClassifier | None = None

    def _get_state(self, subject_id: str) -> _SubjectState:
        state = self._states.get(subject_id)
        if state is None:
            state = _SubjectState()
            self._states[subject_id] = state
        return state

    def _get_eye_cascade(self) -> cv2.CascadeClassifier:
        if self._eye_cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
            self._eye_cascade = cv2.CascadeClassifier(cascade_path)
        return self._eye_cascade

    def update_from_landmarks(
        self,
        subject_id: str,
        left_eye: Sequence[Point2D],
        right_eye: Sequence[Point2D],
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Update blink state for ``subject_id`` from 6-point eye landmarks.

        Returns ``(is_verified, ear)``.
        """
        current_time = time.monotonic() if now is None else now
        ear = (compute_ear(left_eye) + compute_ear(right_eye)) / 2.0

        state = self._get_state(subject_id)
        state.last_ear = ear
        state.eyes_seen = True

        if ear < self.ear_threshold:
            state.closed_frames += 1
        elif state.closed_frames >= self.consec_frames:
            state.blink_count += 1
            state.last_verified_at = current_time
            state.closed_frames = 0
        else:
            state.closed_frames = 0

        return self.is_verified(subject_id, now=current_time), ear

    def update_from_frame(
        self,
        subject_id: str,
        rgb_frame: np.ndarray,
        face_location: tuple[int, int, int, int],
        now: float | None = None,
    ) -> tuple[bool, float | None]:
        """Update blink state for ``subject_id`` from an RGB frame and face box.

        Uses ``face_recognition.face_landmarks`` when available, falling back to
        OpenCV Haar eye cascade detection on the upper half of the face ROI.
        Returns ``(is_verified, ear_or_none)``.
        """
        current_time = time.monotonic() if now is None else now

        if face_recognition is not None:
            landmarks_list = face_recognition.face_landmarks(rgb_frame, [face_location])
            if landmarks_list:
                landmarks = landmarks_list[0]
                left_eye = landmarks.get("left_eye")
                right_eye = landmarks.get("right_eye")
                if left_eye is not None and right_eye is not None:
                    return self.update_from_landmarks(
                        subject_id, left_eye, right_eye, now=current_time
                    )
            return self.is_verified(subject_id, now=current_time), None

        return self._update_with_haar_fallback(
            subject_id, rgb_frame, face_location, current_time
        )

    def _update_with_haar_fallback(
        self,
        subject_id: str,
        rgb_frame: np.ndarray,
        face_location: tuple[int, int, int, int],
        current_time: float,
    ) -> tuple[bool, float | None]:
        """Fallback blink detection using Haar eye cascade on upper face ROI."""
        height, width = rgb_frame.shape[:2]
        top, right, bottom, left = face_location

        y1 = max(0, min(top, height))
        x2 = max(0, min(right, width))
        y2 = max(0, min(bottom, height))
        x1 = max(0, min(left, width))

        upper_y2 = y1 + max(1, (y2 - y1) // 2) if y2 > y1 else y1
        if upper_y2 <= y1 or x2 <= x1:
            return self.is_verified(subject_id, now=current_time), None

        upper_roi = rgb_frame[y1:upper_y2, x1:x2]
        gray_roi = cv2.cvtColor(upper_roi, cv2.COLOR_RGB2GRAY)

        cascade = self._get_eye_cascade()
        eyes = cascade.detectMultiScale(
            gray_roi,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(15, 15),
        )

        state = self._get_state(subject_id)
        if len(eyes) > 0:
            if state.eyes_seen and state.closed_frames >= self.consec_frames:
                state.blink_count += 1
                state.last_verified_at = current_time
            state.eyes_seen = True
            state.closed_frames = 0
        elif state.eyes_seen:
            state.closed_frames += 1

        return self.is_verified(subject_id, now=current_time), None

    def is_verified(self, subject_id: str, now: float | None = None) -> bool:
        """Return True if ``subject_id`` blinked within ``verified_ttl`` seconds."""
        state = self._states.get(subject_id)
        if state is None or state.last_verified_at is None:
            return False

        current_time = time.monotonic() if now is None else now
        return (current_time - state.last_verified_at) <= self.verified_ttl

    def reset(self, subject_id: str | None = None) -> None:
        """Clear stored liveness state for ``subject_id`` or for all subjects."""
        if subject_id is None:
            self._states.clear()
        else:
            self._states.pop(subject_id, None)
