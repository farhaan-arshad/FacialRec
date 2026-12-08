"""Face detection, encoding, and recognition engine with dlib and OpenCV fallback."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from facialrec.database import FaceDatabase

try:
    import face_recognition  # type: ignore[import-not-found]

    HAS_FACE_RECOGNITION = True
except ImportError:
    face_recognition = None
    HAS_FACE_RECOGNITION = False

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def calculate_confidence(distance: float, tolerance: float = 0.5) -> float:
    """Convert an embedding Euclidean distance into a 0-100 confidence score."""
    if distance > tolerance:
        return 0.0
    return float(max(0.0, min(100.0, (1.0 - distance) * 100.0)))


class FaceRecognizer:
    """Face recognition engine wrapping `face_recognition` with an OpenCV fallback."""

    def __init__(
        self,
        db: FaceDatabase,
        images_dir: str = "images",
        tolerance: float = 0.5,
        frame_resizing: float = 0.25,
    ) -> None:
        """Initialize the recognizer with a database, image folder, and matching settings."""
        self.db = db
        self.images_dir = Path(images_dir)
        self.tolerance = tolerance
        self.frame_resizing = frame_resizing
        self.known_face_encodings: list[np.ndarray] = []
        self.known_face_names: list[str] = []

        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self.reload_from_db()

    def reload_from_db(self) -> None:
        """Reload all known face names and encodings from the database."""
        encodings, names = self.db.get_all_embeddings()
        self.known_face_names = list(names)
        self.known_face_encodings = [
            np.asarray(encoding, dtype=np.float64) for encoding in encodings
        ]

    def sync_images_dir(self) -> int:
        """Index any new images from `images_dir` into the database and reload cache."""
        if not self.images_dir.exists() or not self.images_dir.is_dir():
            return 0

        indexed_count = 0
        for img_path in sorted(self.images_dir.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue

            path_str = str(img_path)
            if self.db.has_source_path(path_str):
                continue

            bgr_img = cv2.imread(path_str)
            if bgr_img is None:
                continue

            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            encoding = self.encode_image(rgb_img)
            if encoding is None:
                continue

            self.db.add_person_embedding(img_path.stem, encoding, source_path=path_str)
            indexed_count += 1

        self.reload_from_db()
        return indexed_count

    def _detect_faces_raw(
        self,
        bgr_or_rgb: np.ndarray,
        is_rgb: bool,
        min_face_size: int = 30,
    ) -> list[tuple[int, int, int, int]]:
        """Detect faces on an image at its current resolution as (top, right, bottom, left)."""
        if HAS_FACE_RECOGNITION:
            rgb = bgr_or_rgb if is_rgb else cv2.cvtColor(bgr_or_rgb, cv2.COLOR_BGR2RGB)
            return list(face_recognition.face_locations(rgb))

        code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(bgr_or_rgb, code)
        rects = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_size, min_face_size),
        )
        locations: list[tuple[int, int, int, int]] = []
        for x, y, w, h in rects:
            locations.append((int(y), int(x + w), int(y + h), int(x)))
        return locations

    def detect_faces(self, bgr_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect face bounding boxes in a BGR frame scaled to original coordinates."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        height, width = bgr_frame.shape[:2]
        scale = self.frame_resizing if self.frame_resizing > 0 else 1.0
        if scale != 1.0:
            small_frame = cv2.resize(bgr_frame, (0, 0), fx=scale, fy=scale)
        else:
            small_frame = bgr_frame

        min_size = max(12, int(round(30 * scale)))
        raw_locations = self._detect_faces_raw(
            small_frame, is_rgb=False, min_face_size=min_size
        )
        if not raw_locations and not HAS_FACE_RECOGNITION and scale < 1.0:
            scale = 1.0
            raw_locations = self._detect_faces_raw(
                bgr_frame, is_rgb=False, min_face_size=30
            )
        scaled_locations: list[tuple[int, int, int, int]] = []
        for top, right, bottom, left in raw_locations:
            t = max(0, min(height, int(round(top / scale))))
            r = max(0, min(width, int(round(right / scale))))
            b = max(0, min(height, int(round(bottom / scale))))
            l = max(0, min(width, int(round(left / scale))))
            if b > t and r > l:
                scaled_locations.append((t, r, b, l))

        return scaled_locations

    def _opencv_encode_crop(self, rgb_crop: np.ndarray) -> np.ndarray:
        """Compute a deterministic 128-d L2-normalized grayscale + histogram feature vector."""
        if rgb_crop.size == 0:
            return np.zeros(128, dtype=np.float64)

        gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
        spatial = resized.flatten().astype(np.float64) / 255.0

        hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten().astype(np.float64)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist /= hist_sum

        feature = np.concatenate([spatial, hist])
        norm = float(np.linalg.norm(feature))
        if norm > 0:
            feature /= norm
        return feature

    def encode_faces(
        self,
        rgb_frame: np.ndarray,
        face_locations: list[tuple[int, int, int, int]],
    ) -> list[np.ndarray]:
        """Extract 128-d face embeddings for each given (top, right, bottom, left) box."""
        if not face_locations or rgb_frame is None or rgb_frame.size == 0:
            return []

        if HAS_FACE_RECOGNITION:
            encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            return [np.asarray(enc, dtype=np.float64) for enc in encodings]

        height, width = rgb_frame.shape[:2]
        encodings_out: list[np.ndarray] = []
        for top, right, bottom, left in face_locations:
            t = max(0, min(height, top))
            b = max(0, min(height, bottom))
            l = max(0, min(width, left))
            r = max(0, min(width, right))
            crop = rgb_frame[t:b, l:r]
            encodings_out.append(self._opencv_encode_crop(crop))
        return encodings_out

    def encode_image(self, rgb_img: np.ndarray) -> np.ndarray | None:
        """Detect the primary face in an RGB image and return its 128-d encoding, or None."""
        if rgb_img is None or rgb_img.size == 0:
            return None

        locations = self._detect_faces_raw(rgb_img, is_rgb=True)
        if not locations:
            return None

        largest = max(locations, key=lambda loc: (loc[2] - loc[0]) * (loc[1] - loc[3]))
        encodings = self.encode_faces(rgb_img, [largest])
        return encodings[0] if encodings else None

    def match_encoding(self, face_encoding: np.ndarray) -> tuple[str, float]:
        """Match a face encoding against known embeddings and return (name, confidence)."""
        if not self.known_face_encodings:
            return ("Unknown", 0.0)

        target = np.asarray(face_encoding, dtype=np.float64)
        distances = np.linalg.norm(np.asarray(self.known_face_encodings) - target, axis=1)
        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])

        if best_distance <= self.tolerance:
            return (
                self.known_face_names[best_idx],
                calculate_confidence(best_distance, self.tolerance),
            )
        return ("Unknown", 0.0)

    def recognize_frame(self, bgr_frame: np.ndarray) -> list[dict]:
        """Detect and recognize all faces in a BGR frame."""
        face_locations = self.detect_faces(bgr_frame)
        if not face_locations:
            return []

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        encodings = self.encode_faces(rgb_frame, face_locations)

        results: list[dict] = []
        for location, encoding in zip(face_locations, encodings):
            name, confidence = self.match_encoding(encoding)
            results.append(
                {
                    "location": location,
                    "name": name,
                    "confidence": confidence,
                }
            )
        return results

    def register_face(
        self,
        name: str,
        bgr_frame: np.ndarray,
        save_image: bool = True,
    ) -> tuple[bool, str]:
        """Register a face from a BGR frame into the database and optionally save the image."""
        clean_name = name.strip()
        if not clean_name:
            return (False, "Name cannot be empty")

        face_locations = self.detect_faces(bgr_frame)
        if not face_locations:
            return (False, "No face detected")

        largest_loc = max(
            face_locations,
            key=lambda loc: (loc[2] - loc[0]) * (loc[1] - loc[3]),
        )
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        encodings = self.encode_faces(rgb_frame, [largest_loc])
        if not encodings:
            return (False, "Could not encode face")

        source_path: str | None = None
        if save_image:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            img_path = self.images_dir / f"{clean_name}_{timestamp}.jpg"
            cv2.imwrite(str(img_path), bgr_frame)
            source_path = str(img_path)

        self.db.add_person_embedding(clean_name, encodings[0], source_path=source_path)
        self.reload_from_db()
        return (True, f"Registered face for {clean_name}")
