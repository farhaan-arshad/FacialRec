"""Real-time face recognition pipeline with liveness, logging, alerts, and camera threads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from .liveness import BlinkLivenessDetector
from .recognizer import FaceRecognizer
from .storage import FaceDatabase


@dataclass
class DetectionResult:
    """Single face detection and recognition result for a video frame."""

    location: tuple[int, int, int, int]
    name: str
    confidence: float
    liveness_verified: bool
    ear: float | None = None


class RecognitionPipeline:
    """Orchestrates face recognition, blink liveness, attendance logging, and alerts."""

    def __init__(
        self,
        recognizer: FaceRecognizer,
        liveness: BlinkLivenessDetector | None = None,
        db: FaceDatabase | None = None,
        alerts_dir: str = "alerts",
        enable_alerts: bool = False,
        alert_cooldown: float = 30.0,
        attendance_cooldown: float = 300.0,
    ) -> None:
        """Initialize the recognition pipeline and its threading primitives."""
        self.recognizer = recognizer
        self.liveness = liveness
        self.db = db
        self.alerts_dir = Path(alerts_dir)
        self.enable_alerts = enable_alerts
        self.alert_cooldown = alert_cooldown
        self.attendance_cooldown = attendance_cooldown

        self._state_lock = threading.Lock()
        self._alert_lock = threading.Lock()
        self._last_alert_time: float | None = None

        self._stop_event = threading.Event()
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._capture: cv2.VideoCapture | None = None
        self._capture_thread: threading.Thread | None = None
        self._inference_thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_detections: list[DetectionResult] = []
        self._current_fps: float = 0.0

    def _maybe_save_alert(self, bgr_frame: np.ndarray, current_time: float) -> bool:
        """Save an unknown-face snapshot if the alert cooldown has elapsed."""
        with self._alert_lock:
            if (
                self._last_alert_time is not None
                and (current_time - self._last_alert_time) < self.alert_cooldown
            ):
                return False
            self._last_alert_time = current_time

        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time() * 1000)
        alert_path = self.alerts_dir / f"unknown_{timestamp}.jpg"
        return bool(cv2.imwrite(str(alert_path), bgr_frame))

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        now: float | None = None,
    ) -> list[DetectionResult]:
        """Run recognition, liveness verification, attendance logging, and alerts on one frame."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        current_time = time.monotonic() if now is None else now
        matches = self.recognizer.recognize_frame(bgr_frame)
        if not matches:
            return []

        rgb_frame: np.ndarray | None = None
        if self.liveness is not None:
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        results: list[DetectionResult] = []
        for idx, match in enumerate(matches):
            loc: tuple[int, int, int, int] = match["location"]
            name = str(match["name"])
            confidence = float(match["confidence"])

            if self.liveness is not None and rgb_frame is not None:
                subject_id = name if name != "Unknown" else f"unknown_{idx}"
                verified, ear = self.liveness.update_from_frame(
                    subject_id, rgb_frame, loc, now=current_time
                )
            else:
                verified = False
                ear = None

            if self.db is not None and name != "Unknown":
                self.db.log_attendance(
                    name,
                    confidence,
                    liveness_verified=verified,
                    cooldown_seconds=self.attendance_cooldown,
                )

            if self.enable_alerts and name == "Unknown":
                self._maybe_save_alert(bgr_frame, current_time)

            results.append(
                DetectionResult(
                    location=loc,
                    name=name,
                    confidence=confidence,
                    liveness_verified=verified,
                    ear=ear,
                )
            )

        return results

    def start(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
    ) -> None:
        """Open the camera and start background capture and inference threads."""
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return

        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Failed to open camera at index {camera_index}")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._stop_event.clear()
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

        self._capture = capture
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="facialrec-capture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="facialrec-inference",
            daemon=True,
        )
        self._capture_thread.start()
        self._inference_thread.start()

    def _capture_loop(self) -> None:
        """Continuously grab camera frames and keep only the latest queued frame."""
        while not self._stop_event.is_set():
            capture = self._capture
            if capture is None:
                break

            ret, frame = capture.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            with self._state_lock:
                self._latest_frame = frame.copy()

            # Drop any stale queued frame so inference always runs on the freshest frame.
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def _inference_loop(self) -> None:
        """Consume the latest queued frame, run recognition, and update FPS."""
        last_tick = time.monotonic()
        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            detections = self.process_frame(frame)
            now = time.monotonic()
            dt = now - last_tick
            last_tick = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0

            with self._state_lock:
                self._latest_detections = detections
                if self._current_fps == 0.0:
                    self._current_fps = instant_fps
                else:
                    self._current_fps = 0.8 * self._current_fps + 0.2 * instant_fps

    def stop(self) -> None:
        """Signal worker threads to stop, join them, and release the camera."""
        self._stop_event.set()

        current = threading.current_thread()
        if self._capture_thread is not None and self._capture_thread is not current:
            self._capture_thread.join(timeout=2.0)
        if self._inference_thread is not None and self._inference_thread is not current:
            self._inference_thread.join(timeout=2.0)

        self._capture_thread = None
        self._inference_thread = None

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def get_latest_state(
        self,
    ) -> tuple[np.ndarray | None, list[DetectionResult], float]:
        """Return a thread-safe snapshot of (latest_bgr_frame, detections, fps)."""
        with self._state_lock:
            frame_copy = (
                None if self._latest_frame is None else self._latest_frame.copy()
            )
            detections_copy = list(self._latest_detections)
            fps = self._current_fps
        return frame_copy, detections_copy, fps

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        detections: list[DetectionResult],
        fps: float | None = None,
    ) -> np.ndarray:
        """Draw bounding boxes, labels, liveness badges, and optional FPS onto a copy."""
        annotated = frame.copy()
        height, width = annotated.shape[:2]

        for det in detections:
            top, right, bottom, left = det.location
            if det.name == "Unknown":
                color = (0, 0, 255)  # Red
            elif det.liveness_verified:
                color = (0, 200, 0)  # Green
            else:
                color = (255, 200, 0)  # Cyan/blue

            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)

            badge = "LIVE" if det.liveness_verified else "BLINK"
            if det.name == "Unknown":
                label = f"Unknown [{badge}]"
            else:
                label = f"{det.name} ({det.confidence:.0f}%) [{badge}]"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )

            label_top = max(0, top - text_h - baseline - 8)
            label_bottom = min(height, label_top + text_h + baseline + 8)
            label_right = min(width, max(right, left + text_w + 10))
            cv2.rectangle(
                annotated, (left, label_top), (label_right, label_bottom), color, -1
            )

            text_color = (255, 255, 255) if det.name == "Unknown" else (0, 0, 0)
            cv2.putText(
                annotated,
                label,
                (left + 5, label_bottom - baseline - 4),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )

        if fps is not None:
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        return annotated
