"""Interactive 60-second webcam recorder for evaluation/demo_clip.mp4."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

EVAL_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_PATH = EVAL_DIR / "ground_truth.json"
OUTPUT_VIDEO_PATH = EVAL_DIR / "demo_clip.mp4"


def _open_webcam(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    return cap


def main() -> int:
    segments = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    total_duration = max(float(seg["end_sec"]) for seg in segments)

    cap = _open_webcam(0)
    if not cap.isOpened():
        print("[FAIL] Unable to open webcam (index 0).")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO_PATH), fourcc, fps, (width, height))

    try:
        print("Recording 60s evaluation clip. Follow on-screen cues (press 'q' to abort).")
        start_t = time.monotonic()
        while True:
            elapsed = time.monotonic() - start_t
            if elapsed >= total_duration:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            writer.write(frame)

            cue = next(
                (s for s in segments if float(s["start_sec"]) <= elapsed < float(s["end_sec"])),
                segments[-1],
            )
            remaining = max(0.0, float(cue["end_sec"]) - elapsed)
            preview = cv2.flip(frame, 1)
            cv2.putText(
                preview,
                f"ACT: {cue['state_label']} ({remaining:.1f}s)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Evaluation Demo Recorder", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Recording aborted by user.")
                return 1
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved evaluation clip to {OUTPUT_VIDEO_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
