"""Live FastAPI + WebSocket telemetry server with FaceMesh+solvePnP and real reasoning."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.reasoning.fol_rules import FOLRuleEngine
from backend.reasoning.markov_smoother import MarkovSmoother
from backend.vision.calibrator import NeutralCalibrator
from backend.vision.face_tracker import FaceTracker
from backend.vision.facemesh_tracker import FaceMeshTracker
from backend.vision.focus_classifier import FocusClassifier, ModelType
from shared.schemas import (
    CLASS_LABELS,
    FOLRuleEngineProtocol,
    StateSmootherProtocol,
    TelemetryPayload,
)

TrackerType = Literal["facemesh", "landmarker"]
PipelineMode = Literal["hybrid", "ml"]
AnyTracker = Union[FaceMeshTracker, FaceTracker]


def _env_source() -> str:
    return os.environ.get("LIVE_SOURCE", "0")


def _env_model() -> ModelType:
    val = os.environ.get("LIVE_MODEL", "rf").lower()
    return "xgb" if val == "xgb" else "rf"


def _env_tracker() -> TrackerType:
    val = os.environ.get("LIVE_TRACKER", "facemesh").lower()
    return "landmarker" if val == "landmarker" else "facemesh"


def _env_mode() -> PipelineMode:
    val = os.environ.get("LIVE_MODE", "hybrid").lower()
    return "ml" if val == "ml" else "hybrid"


def _env_fps() -> float:
    try:
        return max(1.0, float(os.environ.get("LIVE_FPS", "15.0")))
    except ValueError:
        return 15.0


@dataclass
class SessionTimingState:
    """Tracks per-state elapsed durations and live productivity score."""

    stats: dict[str, float] = field(
        default_factory=lambda: {label: 0.0 for label in CLASS_LABELS.values()}
    )
    active_time_sec: float = 0.0
    session_elapsed_sec: float = 0.0
    last_t: float | None = None
    ema_fps: float = 0.0


def to_display_landmarks(landmarks_478: np.ndarray) -> list[list[float]]:
    """Convert raw MediaPipe (478, 3) landmarks to Three.js right-handed space.

    Centers at nose tip (#4), scales by inter-ocular distance (#33, #263),
    and flips Y and Z so +X is right, +Y is up, and +Z points toward the camera
    (nose tip Z >= cheek/ear Z). Does not mutate the input array.
    """
    coords = np.asarray(landmarks_478, dtype=np.float64).copy()
    if coords.shape != (478, 3):
        raise ValueError(f"Expected landmarks shape (478, 3), got {coords.shape}")

    coords -= coords[4].copy()
    dist = float(np.linalg.norm(coords[33] - coords[263]))
    if dist > 1e-8:
        coords /= dist

    coords[:, 1] *= -1.0
    coords[:, 2] *= -1.0
    coords[4] = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    return [
        [round(float(x), 5), round(float(y), 5), round(float(z), 5)]
        for x, y, z in coords
    ]


def process_frame_bgr(
    frame_bgr: np.ndarray,
    ts_ms: int,
    tracker: AnyTracker,
    classifier: FocusClassifier,
    smoother: StateSmootherProtocol,
    fol: FOLRuleEngineProtocol,
    dt: float,
    state_tracker: SessionTimingState,
    fps_override: float | None = None,
    calibrator: NeutralCalibrator | None = None,
    mode: PipelineMode = "hybrid",
) -> TelemetryPayload:
    """Process one BGR frame into a validated TelemetryPayload."""
    safe_dt = max(0.0, float(dt))
    flipped = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)

    face_res = tracker.process_rgb(rgb, ts_ms)
    _, raw_probs_6 = classifier.predict_frame(face_res.landmarks_478)

    if mode == "hybrid" and calibrator is not None:
        cal_res = calibrator.update(
            landmarks_478=face_res.landmarks_478 if face_res.face_detected else None,
            euler=face_res.head_euler_deg,
            blendshapes=face_res.blendshapes,
            dt=safe_dt,
        )
        obs_probs = (
            calibrator.apply_hybrid_bias(raw_probs_6, cal_res)
            if face_res.face_detected
            else raw_probs_6
        )
    else:
        obs_probs = raw_probs_6

    smoothed_state, smoothed_probs = smoother.update(obs_probs, face_res.face_detected)
    state_label = CLASS_LABELS[smoothed_state]

    state_tracker.stats[state_label] += safe_dt
    state_tracker.session_elapsed_sec += safe_dt
    if smoothed_state != 5:
        state_tracker.active_time_sec += safe_dt

    productivity_score = (
        (state_tracker.stats["Focused"] / state_tracker.active_time_sec) * 100.0
        if state_tracker.active_time_sec > 0.0
        else 0.0
    )
    productivity_score = float(np.clip(productivity_score, 0.0, 100.0))

    active_alerts, _ = fol.evaluate(
        smoothed_state=smoothed_state,
        blendshapes=face_res.blendshapes,
        dt=safe_dt,
        session_elapsed_sec=state_tracker.session_elapsed_sec,
        rolling_5min_focus_pct=productivity_score,
    )

    landmarks_3d = (
        to_display_landmarks(face_res.landmarks_478)
        if face_res.face_detected and face_res.landmarks_478 is not None
        else None
    )

    if fps_override is not None:
        fps_val = max(0.0, float(fps_override))
    elif safe_dt > 1e-6:
        inst_fps = 1.0 / safe_dt
        state_tracker.ema_fps = (
            inst_fps
            if state_tracker.ema_fps <= 0.0
            else (0.8 * state_tracker.ema_fps + 0.2 * inst_fps)
        )
        fps_val = state_tracker.ema_fps
    else:
        fps_val = state_tracker.ema_fps

    return TelemetryPayload.model_validate(
        {
            "timestamp": time.time(),
            "model_used": classifier.model_type,
            "face_detected": face_res.face_detected,
            "raw_state": int(np.argmax(raw_probs_6)),
            "smoothed_state": smoothed_state,
            "state_label": state_label,
            "smoothed_probs": smoothed_probs,
            "pose_matrix": face_res.pose_matrix,
            "head_euler_deg": face_res.head_euler_deg,
            "blendshapes": face_res.blendshapes,
            "landmarks_3d": landmarks_3d,
            "active_alerts": active_alerts,
            "productivity_score": round(productivity_score, 2),
            "fps": round(fps_val, 2),
        }
    )


def _open_capture(source: str, width: int, height: int) -> tuple[cv2.VideoCapture, bool]:
    """Open webcam index (trying CAP_DSHOW on Windows) or video file."""
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap, False

    video_path = Path(source)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video source not found: {source}")
    return cv2.VideoCapture(str(video_path)), True


def _create_tracker(tracker_type: TrackerType) -> AnyTracker:
    if tracker_type == "landmarker":
        return FaceTracker()
    return FaceMeshTracker()


class LiveRuntimeConfig:
    """Mutable runtime settings for CLI and uvicorn execution."""

    source: str = _env_source()
    model: ModelType = _env_model()
    tracker: TrackerType = _env_tracker()
    mode: PipelineMode = _env_mode()
    fps: float = _env_fps()
    width: int = 640
    height: int = 480
    is_streaming: bool = False
    calibrator: NeutralCalibrator = NeutralCalibrator()


RUNTIME = LiveRuntimeConfig()
_STREAM_LOCK = asyncio.Lock()

app = FastAPI(title="AI Productivity Tracker - Live Telemetry Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "mode": RUNTIME.mode,
        "tracker": RUNTIME.tracker,
        "source": RUNTIME.source,
        "model": RUNTIME.model,
        "streaming": RUNTIME.is_streaming,
        "calibrated": RUNTIME.calibrator.calibrated,
    }


@app.post("/calibrate")
def trigger_calibrate() -> dict[str, str]:
    """Trigger neutral baseline recalibration."""
    RUNTIME.calibrator.reset()
    return {"status": "calibrating"}


async def _ws_command_listener(websocket: WebSocket) -> None:
    """Listen for incoming WebSocket JSON commands (e.g., {"action": "calibrate"})."""
    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("action") == "calibrate":
                RUNTIME.calibrator.reset()
    except WebSocketDisconnect:
        return
    except Exception:
        return


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream live telemetry over WebSocket with concurrent command handling."""
    if _STREAM_LOCK.locked():
        await websocket.close(code=1013, reason="Camera stream already active")
        return

    await websocket.accept()
    async with _STREAM_LOCK:
        cap: Optional[cv2.VideoCapture] = None
        tracker: Optional[AnyTracker] = None
        listener_task: Optional[asyncio.Task[None]] = None
        RUNTIME.is_streaming = True
        RUNTIME.calibrator.reset()
        try:
            cap, is_video_file = await asyncio.to_thread(
                _open_capture, RUNTIME.source, RUNTIME.width, RUNTIME.height
            )
            if not cap.isOpened():
                await websocket.close(code=1011, reason="Unable to open video source")
                return

            tracker = await asyncio.to_thread(_create_tracker, RUNTIME.tracker)
            classifier = await asyncio.to_thread(FocusClassifier, RUNTIME.model)
            smoother = MarkovSmoother()
            fol = FOLRuleEngine()
            timing = SessionTimingState()

            listener_task = asyncio.create_task(_ws_command_listener(websocket))

            target_interval = 1.0 / max(1.0, RUNTIME.fps)
            last_t = time.monotonic()
            ts_ms = 0
            consecutive_failures = 0

            while True:
                loop_start = time.monotonic()

                def _step() -> Optional[TelemetryPayload]:
                    nonlocal last_t, ts_ms, consecutive_failures
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_video_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                        if not ok or frame is None:
                            consecutive_failures += 1
                            return None

                    consecutive_failures = 0
                    now = time.monotonic()
                    dt = now - last_t
                    last_t = now
                    ts_ms += max(1, int(round(dt * 1000.0)))
                    return process_frame_bgr(
                        frame_bgr=frame,
                        ts_ms=ts_ms,
                        tracker=tracker,
                        classifier=classifier,
                        smoother=smoother,
                        fol=fol,
                        dt=dt,
                        state_tracker=timing,
                        calibrator=RUNTIME.calibrator,
                        mode=RUNTIME.mode,
                    )

                payload = await asyncio.to_thread(_step)
                if payload is None:
                    if consecutive_failures >= 15:
                        await websocket.close(code=1011, reason="Video capture failed")
                        return
                    await asyncio.sleep(0.05)
                    continue

                await websocket.send_text(payload.model_dump_json())
                elapsed = time.monotonic() - loop_start
                sleep_for = target_interval - elapsed
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
        except WebSocketDisconnect:
            return
        finally:
            RUNTIME.is_streaming = False
            if listener_task is not None:
                listener_task.cancel()
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live FastAPI + WebSocket AI Productivity Tracker."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=_env_source(),
        help="Webcam index ('0', '1') or path to video file.",
    )
    parser.add_argument(
        "--model",
        choices=("rf", "xgb"),
        default=_env_model(),
        help="Focus classifier model ('rf' or 'xgb').",
    )
    parser.add_argument(
        "--tracker",
        choices=("facemesh", "landmarker"),
        default=_env_tracker(),
        help="Landmark extractor ('facemesh' default or 'landmarker').",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "ml"),
        default=_env_mode(),
        help="Reasoning mode ('hybrid' with neutral calibration or pure 'ml').",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=_env_fps(),
        help="Target streaming FPS (default: 15.0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Webcam capture width (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Webcam capture height (default: 480).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    RUNTIME.source = args.source
    RUNTIME.model = args.model
    RUNTIME.tracker = args.tracker
    RUNTIME.mode = args.mode
    RUNTIME.fps = max(1.0, args.fps)
    RUNTIME.width = max(160, args.width)
    RUNTIME.height = max(120, args.height)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=args.port, reload=False)
