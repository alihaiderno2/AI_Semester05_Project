"""CLI diagnostic comparing legacy FaceMesh vs. Tasks FaceLandmarker parity."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision.face_tracker import FaceTracker
from backend.vision.focus_classifier import FocusClassifier, normalize_landmarks
from backend.vision.pose_fallback import estimate_pose_solvepnp

DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "parity_report.json"


def _discover_video(explicit_path: str | None) -> Path | None:
    if explicit_path:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None

    demo_clip = REPO_ROOT / "evaluation" / "demo_clip.mp4"
    if demo_clip.is_file():
        return demo_clip

    recorded_dir = REPO_ROOT / "recorded_videos"
    if recorded_dir.is_dir():
        for ext in ("*.mp4", "*.avi"):
            matches = sorted(recorded_dir.glob(ext))
            if matches:
                return matches[0]
    return None


def run_synthetic_smoke() -> int:
    """Verify CLI wiring, extractors, classifiers, and solvePnP without a video file."""
    face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
    try:
        with FaceTracker() as tracker:
            rf = FocusClassifier("rf")
            xgb = FocusClassifier("xgb")

            rng = np.random.default_rng(seed=42)
            synthetic = rng.normal(loc=0.5, scale=0.05, size=(478, 3)).astype(np.float32)
            synthetic[4] = np.array([0.5, 0.5, 0.0], dtype=np.float32)
            synthetic[33] = np.array([0.4, 0.4, 0.0], dtype=np.float32)
            synthetic[263] = np.array([0.6, 0.4, 0.0], dtype=np.float32)

            rf_state, _ = rf.predict(synthetic)
            xgb_state, _ = xgb.predict(synthetic)
            pose_mat, euler = estimate_pose_solvepnp(synthetic, 640, 480)

            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            res = tracker.process_rgb(blank, timestamp_ms=10)
            report = {
                "mode": "synthetic_smoke",
                "verdict": "NEEDS_VIDEO_SAMPLE",
                "rf_state": rf_state,
                "xgb_state": xgb_state,
                "pose_matrix_len": len(pose_mat),
                "euler_deg": euler.model_dump(),
                "blank_face_detected": res.face_detected,
            }
            print(json.dumps(report, indent=2))
            return 0
    finally:
        face_mesh.close()


def run_video_parity(video_path: Path, max_frames: int) -> int:
    """Compare FaceMesh vs. FaceLandmarker across up to max_frames of video_path."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[FAIL] Could not open video: {video_path}")
        return 1

    face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
    rf = FocusClassifier("rf")
    xgb = FocusClassifier("xgb")

    total_frames = 0
    dual_detected = 0
    rf_agree = 0
    xgb_agree = 0
    rf_prob_diffs: list[float] = []
    xgb_prob_diffs: list[float] = []
    l2_diffs: list[float] = []
    z_l2_diffs: list[float] = []
    mesh_ms: list[float] = []
    landmarker_ms: list[float] = []

    try:
        with FaceTracker() as tracker:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_dt_ms = max(1, int(round(1000.0 / fps)))

            while total_frames < max_frames:
                ok, bgr_frame = cap.read()
                if not ok or bgr_frame is None:
                    break
                total_frames += 1
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

                t0 = time.perf_counter()
                mesh_res = face_mesh.process(rgb_frame)
                mesh_ms.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                lm_res = tracker.process_rgb(rgb_frame, timestamp_ms=total_frames * frame_dt_ms)
                landmarker_ms.append((time.perf_counter() - t1) * 1000.0)

                if not mesh_res.multi_face_landmarks or not lm_res.face_detected or lm_res.landmarks_478 is None:
                    continue

                dual_detected += 1
                mesh_lms = np.array(
                    [[lm.x, lm.y, lm.z] for lm in mesh_res.multi_face_landmarks[0].landmark[:478]],
                    dtype=np.float32,
                )
                task_lms = lm_res.landmarks_478

                rf_mesh_state, rf_mesh_probs = rf.predict(mesh_lms)
                rf_task_state, rf_task_probs = rf.predict(task_lms)
                if rf_mesh_state == rf_task_state:
                    rf_agree += 1
                rf_prob_diffs.append(float(np.mean(np.abs(np.array(rf_mesh_probs) - np.array(rf_task_probs)))))

                xgb_mesh_state, xgb_mesh_probs = xgb.predict(mesh_lms)
                xgb_task_state, xgb_task_probs = xgb.predict(task_lms)
                if xgb_mesh_state == xgb_task_state:
                    xgb_agree += 1
                xgb_prob_diffs.append(float(np.mean(np.abs(np.array(xgb_mesh_probs) - np.array(xgb_task_probs)))))

                norm_mesh = normalize_landmarks(mesh_lms).reshape(478, 3)
                norm_task = normalize_landmarks(task_lms).reshape(478, 3)
                diff = norm_mesh - norm_task
                l2_diffs.append(float(np.mean(np.linalg.norm(diff, axis=1))))
                z_l2_diffs.append(float(np.mean(np.abs(diff[:, 2]))))
    finally:
        cap.release()
        face_mesh.close()

    if dual_detected == 0:
        report = {
            "video_path": str(video_path),
            "total_frames": total_frames,
            "dual_detected_frames": 0,
            "verdict": "NEEDS_VIDEO_SAMPLE",
        }
    else:
        rf_agree_pct = (rf_agree / dual_detected) * 100.0
        xgb_agree_pct = (xgb_agree / dual_detected) * 100.0
        verdict = "SINGLE_PASS_OK" if rf_agree_pct >= 95.0 else "USE_SOLVEPNP_FALLBACK"
        report = {
            "video_path": str(video_path),
            "total_frames": total_frames,
            "dual_detected_frames": dual_detected,
            "rf_agreement_pct": round(rf_agree_pct, 2),
            "xgb_agreement_pct": round(xgb_agree_pct, 2),
            "rf_mean_abs_prob_diff": round(float(np.mean(rf_prob_diffs)), 5),
            "xgb_mean_abs_prob_diff": round(float(np.mean(xgb_prob_diffs)), 5),
            "mean_norm_landmark_l2_diff": round(float(np.mean(l2_diffs)), 5),
            "mean_norm_z_abs_diff": round(float(np.mean(z_l2_diffs)), 5),
            "avg_facemesh_ms": round(float(np.mean(mesh_ms)), 2),
            "avg_facelandmarker_ms": round(float(np.mean(landmarker_ms)), 2),
            "verdict": verdict,
        }

    DEFAULT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved parity report to {DEFAULT_REPORT_PATH}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark legacy FaceMesh vs. Tasks FaceLandmarker parity."
    )
    parser.add_argument("--video", type=str, default=None, help="Path to input video file.")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames to process.")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run headless synthetic smoke check without a video file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.synthetic_smoke:
        return run_synthetic_smoke()

    video_path = _discover_video(args.video)
    if video_path is None:
        print(json.dumps({"verdict": "NEEDS_VIDEO_SAMPLE", "reason": "No video found"}, indent=2))
        return 0
    return run_video_parity(video_path, max_frames=args.max_frames)


if __name__ == "__main__":
    raise SystemExit(main())
