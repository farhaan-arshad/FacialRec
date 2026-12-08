"""CLI entry point for FacialRec."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facialrec import (  # noqa: E402
    BlinkLivenessDetector,
    FaceDatabase,
    FaceRecognizer,
    RecognitionPipeline,
)
from facialrec.app import FaceRecognitionApp  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="FacialRec — Real-time facial recognition with liveness and attendance."
    )
    parser.add_argument(
        "--image",
        metavar="PATH",
        help="Run recognition on a single image file.",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help="Optional output path to save the annotated image (used with --image).",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Run live recognition in an OpenCV window (press q or Esc to quit).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Tkinter desktop UI (default mode).",
    )
    parser.add_argument(
        "--export-csv",
        metavar="PATH",
        help="Export attendance logs from SQLite DB to CSV and exit.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--db",
        default="data/facialrec.db",
        metavar="PATH",
        help="SQLite database path (default: data/facialrec.db).",
    )
    parser.add_argument(
        "--images",
        default="images",
        metavar="PATH",
        help="Directory of known face images (default: images).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Face matching distance tolerance (default: 0.5).",
    )
    return parser


def run_image_mode(args: argparse.Namespace) -> int:
    """Process a single image, print detections, and optionally save annotated output."""
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: could not read image '{args.image}'", file=sys.stderr)
        return 1

    db = FaceDatabase(db_path=args.db)
    try:
        recognizer = FaceRecognizer(
            db=db,
            images_dir=args.images,
            tolerance=args.tolerance,
        )
        recognizer.sync_images_dir()
        liveness = BlinkLivenessDetector()
        pipeline = RecognitionPipeline(
            recognizer=recognizer,
            liveness=liveness,
            db=db,
        )

        detections = pipeline.process_frame(frame)
        if not detections:
            print("No faces detected.")
        else:
            for idx, det in enumerate(detections, start=1):
                print(
                    f"[{idx}] name={det.name} confidence={det.confidence:.1f}% "
                    f"liveness={det.liveness_verified} location={det.location}"
                )

        if args.output:
            annotated = pipeline.annotate_frame(frame, detections)
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotated)
            print(f"Saved annotated image to {out_path}")
    finally:
        db.close()

    return 0


def run_video_mode(args: argparse.Namespace) -> int:
    """Run live OpenCV imshow loop using RecognitionPipeline."""
    db = FaceDatabase(db_path=args.db)
    recognizer = FaceRecognizer(
        db=db,
        images_dir=args.images,
        tolerance=args.tolerance,
    )
    recognizer.sync_images_dir()
    liveness = BlinkLivenessDetector()
    pipeline = RecognitionPipeline(
        recognizer=recognizer,
        liveness=liveness,
        db=db,
    )

    pipeline.start(camera_index=args.camera)
    try:
        while True:
            frame, detections, fps = pipeline.get_latest_state()
            if frame is not None:
                annotated = pipeline.annotate_frame(frame, detections, fps=fps)
                cv2.imshow("FacialRec", annotated)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        db.close()

    return 0


def run_export_csv(args: argparse.Namespace) -> int:
    """Export attendance logs to CSV and exit."""
    db = FaceDatabase(db_path=args.db)
    try:
        count = db.export_attendance_csv(args.export_csv)
        print(f"Exported {count} attendance record(s) to {args.export_csv}")
    finally:
        db.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.export_csv:
        return run_export_csv(args)
    if args.image:
        return run_image_mode(args)
    if args.video:
        return run_video_mode(args)

    app = FaceRecognitionApp(
        camera_index=args.camera,
        db_path=args.db,
        images_dir=args.images,
        tolerance=args.tolerance,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
