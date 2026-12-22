"""Live FastAPI + WebSocket telemetry server with FaceMesh+solvePnP and real reasoning."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.reasoning.fol_rules import FOLRuleEngine
from backend.reasoning.markov_smoother import MarkovSmoother
from backend.session_tracker import SessionTracker
from backend.vision.calibrator import NeutralCalibrator
from backend.vision.face_tracker import FaceTracker
from backend.vision.facemesh_tracker import FaceMeshTracker
from backend.vision.focus_classifier import FocusClassifier, ModelType
from shared.schemas import (
    CLASS_LABELS,
    FOLRuleEngineProtocol,
    SessionReport,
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
    session_tracker: SessionTracker | None = None,
    state_lock: threading.Lock | None = None,
) -> TelemetryPayload:
    """Process one BGR frame into a validated TelemetryPayload."""
    safe_dt = max(0.0, float(dt))
    flipped = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)

    face_res = tracker.process_rgb(rgb, ts_ms)

    lock_ctx = state_lock if state_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        _, raw_probs_6 = classifier.predict_frame(face_res.landmarks_478)
        model_used = classifier.model_type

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

        smoothed_state, smoothed_probs = smoother.update(
            obs_probs, face_res.face_detected
        )
        state_label = CLASS_LABELS[smoothed_state]

        state_tracker.stats[state_label] += safe_dt
        state_tracker.session_elapsed_sec += safe_dt
        if smoothed_state != 5:
            state_tracker.active_time_sec += safe_dt

        if session_tracker is not None:
            rolling_pct = session_tracker.get_rolling_5min_focus_pct()
        else:
            rolling_pct = (
                (state_tracker.stats["Focused"] / state_tracker.active_time_sec) * 100.0
                if state_tracker.active_time_sec > 0.0
                else 0.0
            )

        active_alerts, pause_timer = fol.evaluate(
            smoothed_state=smoothed_state,
            blendshapes=face_res.blendshapes,
            dt=safe_dt,
            session_elapsed_sec=state_tracker.session_elapsed_sec,
            rolling_5min_focus_pct=rolling_pct,
        )

        if session_tracker is not None:
            session_tracker.record_frame(smoothed_state, safe_dt, pause_timer)
            productivity_score = session_tracker.get_productivity_score()
        else:
            productivity_score = (
                (state_tracker.stats["Focused"] / state_tracker.active_time_sec) * 100.0
                if state_tracker.active_time_sec > 0.0
                else 0.0
            )
            productivity_score = float(np.clip(productivity_score, 0.0, 100.0))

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
            "model_used": model_used,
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


@dataclass
class LiveRuntimeConfig:
    """Mutable runtime settings and shared session state for CLI/uvicorn."""

    source: str = field(default_factory=_env_source)
    model: ModelType = field(default_factory=_env_model)
    tracker: TrackerType = field(default_factory=_env_tracker)
    mode: PipelineMode = field(default_factory=_env_mode)
    fps: float = field(default_factory=_env_fps)
    width: int = 640
    height: int = 480
    is_streaming: bool = False
    state_lock: threading.Lock = field(default_factory=threading.Lock)
    classifier: Optional[FocusClassifier] = None
    calibrator: NeutralCalibrator = field(default_factory=NeutralCalibrator)
    smoother: MarkovSmoother = field(default_factory=MarkovSmoother)
    fol: FOLRuleEngine = field(default_factory=FOLRuleEngine)
    session_tracker: SessionTracker = field(default_factory=SessionTracker)
    timing: SessionTimingState = field(default_factory=SessionTimingState)
    reports_dir: Optional[Path] = None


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


class ModelSwitchRequest(BaseModel):
    """Request body for POST /model."""

    model: str


def _apply_model_switch(target_raw: str) -> ModelType:
    target = target_raw.strip().lower()
    if target not in ("rf", "xgb"):
        raise ValueError(f"Unsupported model {target_raw!r}; expected 'rf' or 'xgb'.")
    model_key: ModelType = "xgb" if target == "xgb" else "rf"
    with RUNTIME.state_lock:
        RUNTIME.model = model_key
        if RUNTIME.classifier is not None:
            RUNTIME.classifier.switch_model(model_key)
    return model_key


@app.get("/health")
def health() -> dict[str, object]:
    """Health check endpoint."""
    with RUNTIME.state_lock:
        model_val = RUNTIME.model
        calibrated_val = RUNTIME.calibrator.calibrated
    return {
        "status": "ok",
        "mode": RUNTIME.mode,
        "tracker": RUNTIME.tracker,
        "source": RUNTIME.source,
        "model": model_val,
        "streaming": RUNTIME.is_streaming,
        "calibrated": calibrated_val,
    }


@app.post("/calibrate")
def trigger_calibrate() -> dict[str, str]:
    """Trigger neutral baseline recalibration."""
    with RUNTIME.state_lock:
        RUNTIME.calibrator.reset()
    return {"status": "calibrating"}


@app.post("/model")
def switch_model_endpoint(body: ModelSwitchRequest) -> dict[str, str]:
    """Switch active focus classifier between 'rf' and 'xgb' live."""
    try:
        model_key = _apply_model_switch(body.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "model_used": model_key}


@app.get("/session/report", response_model=SessionReport)
def get_session_report() -> SessionReport:
    """Return a live Contract 2 SessionReport snapshot without stopping the session."""
    with RUNTIME.state_lock:
        return RUNTIME.session_tracker.build_report(
            model_used=RUNTIME.model,
            flicker_comparison=RUNTIME.smoother.get_flicker_stats(),
            fol_alerts=RUNTIME.fol.get_triggered_events(),
        )


@app.post("/session/stop")
def stop_session_and_export() -> Response:
    """Build final SessionReport, save to reports/, and return JSON with X-Report-Path."""
    with RUNTIME.state_lock:
        report = RUNTIME.session_tracker.build_report(
            model_used=RUNTIME.model,
            flicker_comparison=RUNTIME.smoother.get_flicker_stats(),
            fol_alerts=RUNTIME.fol.get_triggered_events(),
        )
        saved_path = RUNTIME.session_tracker.save_report(
            report, reports_dir=RUNTIME.reports_dir
        )
    return Response(
        content=report.model_dump_json(),
        media_type="application/json",
        headers={"X-Report-Path": str(saved_path)},
    )


@app.post("/session/reset")
def reset_session() -> dict[str, str]:
    """Reset session durations, MarkovSmoother, FOLRuleEngine, and calibrator."""
    with RUNTIME.state_lock:
        RUNTIME.session_tracker.reset()
        RUNTIME.smoother.reset()
        RUNTIME.fol.reset()
        RUNTIME.calibrator.reset()
        RUNTIME.timing = SessionTimingState()
    return {"status": "reset"}


async def _ws_command_listener(websocket: WebSocket) -> None:
    """Listen for incoming WebSocket JSON commands (calibrate, switch_model)."""
    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            action = msg.get("action")
            if action == "calibrate":
                with RUNTIME.state_lock:
                    RUNTIME.calibrator.reset()
            elif action == "switch_model":
                model_val = msg.get("model")
                if isinstance(model_val, str):
                    with contextlib.suppress(ValueError):
                        _apply_model_switch(model_val)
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
        with RUNTIME.state_lock:
            RUNTIME.calibrator.reset()
        try:
            cap, is_video_file = await asyncio.to_thread(
                _open_capture, RUNTIME.source, RUNTIME.width, RUNTIME.height
            )
            if not cap.isOpened():
                await websocket.close(code=1011, reason="Unable to open video source")
                return

            tracker = await asyncio.to_thread(_create_tracker, RUNTIME.tracker)
            with RUNTIME.state_lock:
                if RUNTIME.classifier is None:
                    RUNTIME.classifier = FocusClassifier(RUNTIME.model)
                elif RUNTIME.classifier.model_type != RUNTIME.model:
                    RUNTIME.classifier.switch_model(RUNTIME.model)
                classifier = RUNTIME.classifier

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
                        smoother=RUNTIME.smoother,
                        fol=RUNTIME.fol,
                        dt=dt,
                        state_tracker=RUNTIME.timing,
                        calibrator=RUNTIME.calibrator,
                        mode=RUNTIME.mode,
                        session_tracker=RUNTIME.session_tracker,
                        state_lock=RUNTIME.state_lock,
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
