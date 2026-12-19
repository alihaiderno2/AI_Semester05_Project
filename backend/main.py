"""Live FastAPI + WebSocket telemetry server wiring FaceTracker and FocusClassifier."""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.vision.face_tracker import FaceTracker
from backend.vision.focus_classifier import FocusClassifier, ModelType
from shared.schemas import (
    CLASS_LABELS,
    FlickerComparison,
    FOLAlertEvent,
    TelemetryPayload,
)

CONFIDENCE_THRESHOLD = 0.70
DROWSY_ALERT_SEC = 3.0


def _env_source() -> str:
    return os.environ.get("LIVE_SOURCE", "0")


def _env_model() -> ModelType:
    val = os.environ.get("LIVE_MODEL", "rf").lower()
    return "xgb" if val == "xgb" else "rf"


def _env_fps() -> float:
    try:
        return max(1.0, float(os.environ.get("LIVE_FPS", "15.0")))
    except ValueError:
        return 15.0


# TODO(M2): swap with Member 3's MarkovSmoother & FOLRuleEngine once merged.
class BaselineGateSmoother:
    """Temporary 70% confidence-gate smoother matching StateSmootherProtocol."""

    def __init__(self, threshold: float = CONFIDENCE_THRESHOLD) -> None:
        self._threshold = threshold
        self._prev_raw_state: int | None = None
        self._prev_gated_state: int = 0
        self._raw_switches = 0
        self._gate70_switches = 0

    def update(
        self, raw_probs: list[float] | None, face_detected: bool
    ) -> tuple[int, list[float]]:
        if not face_detected or raw_probs is None:
            raw_state = 5
            if self._prev_raw_state is not None and raw_state != self._prev_raw_state:
                self._raw_switches += 1
            if self._prev_raw_state is not None and 5 != self._prev_gated_state:
                self._gate70_switches += 1
            self._prev_raw_state = raw_state
            self._prev_gated_state = 5
            return 5, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        probs_6 = [float(np.clip(p, 0.0, 1.0)) for p in raw_probs[:6]]
        while len(probs_6) < 6:
            probs_6.append(0.0)

        raw_state = int(np.argmax(probs_6))
        max_prob = max(probs_6)

        if self._prev_raw_state is not None and raw_state != self._prev_raw_state:
            self._raw_switches += 1

        if max_prob >= self._threshold:
            gated_state = raw_state
        elif self._prev_gated_state == 5:
            gated_state = raw_state
        else:
            gated_state = self._prev_gated_state

        if self._prev_raw_state is not None and gated_state != self._prev_gated_state:
            self._gate70_switches += 1

        self._prev_raw_state = raw_state
        self._prev_gated_state = gated_state
        return gated_state, probs_6

    def get_flicker_stats(self) -> FlickerComparison:
        return FlickerComparison(
            raw_switches=self._raw_switches,
            gate70_switches=self._gate70_switches,
            markov_switches=self._gate70_switches,
        )

    def reset(self) -> None:
        self._prev_raw_state = None
        self._prev_gated_state = 0
        self._raw_switches = 0
        self._gate70_switches = 0


class StubFOLRuleEngine:
    """Temporary FOL rule engine stub matching FOLRuleEngineProtocol."""

    def __init__(self, drowsy_threshold_sec: float = DROWSY_ALERT_SEC) -> None:
        self._drowsy_threshold_sec = drowsy_threshold_sec
        self._drowsy_streak_sec = 0.0
        self._alert_recorded_for_streak = False
        self._events: list[FOLAlertEvent] = []

    def evaluate(
        self,
        smoothed_state: int,
        blendshapes: dict[str, float],
        dt: float,
        session_elapsed_sec: float,
        rolling_5min_focus_pct: float,
    ) -> tuple[list[str], bool]:
        if smoothed_state == 5:
            self._drowsy_streak_sec = 0.0
            self._alert_recorded_for_streak = False
            return [], True

        if smoothed_state == 4:
            self._drowsy_streak_sec += max(0.0, dt)
            if self._drowsy_streak_sec >= self._drowsy_threshold_sec:
                if not self._alert_recorded_for_streak:
                    self._events.append(
                        FOLAlertEvent(
                            minute=round(session_elapsed_sec / 60.0, 2),
                            rule="R1_SUSTAINED_DROWSINESS",
                            duration_sec=round(self._drowsy_streak_sec, 2),
                            focus_window_pct=round(rolling_5min_focus_pct, 2),
                        )
                    )
                    self._alert_recorded_for_streak = True
                return ["R1_SUSTAINED_DROWSINESS"], False
        else:
            self._drowsy_streak_sec = 0.0
            self._alert_recorded_for_streak = False

        return [], False

    def get_triggered_events(self) -> list[FOLAlertEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._drowsy_streak_sec = 0.0
        self._alert_recorded_for_streak = False
        self._events.clear()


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

    # Flip MediaPipe +Y (down) -> Three.js +Y (up) and -Z (toward camera) -> +Z.
    coords[:, 1] *= -1.0
    coords[:, 2] *= -1.0
    coords[4] = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    return [[round(float(x), 5), round(float(y), 5), round(float(z), 5)] for x, y, z in coords]


def process_frame_bgr(
    frame_bgr: np.ndarray,
    ts_ms: int,
    tracker: FaceTracker,
    classifier: FocusClassifier,
    smoother: BaselineGateSmoother,
    fol: StubFOLRuleEngine,
    dt: float,
    state_tracker: SessionTimingState,
    fps_override: float | None = None,
) -> TelemetryPayload:
    """Process one BGR frame into a validated TelemetryPayload."""
    safe_dt = max(0.0, float(dt))
    flipped = cv2.flip(frame_bgr, 1)
    rgb = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)

    face_res = tracker.process_rgb(rgb, ts_ms)
    _, raw_probs_6 = classifier.predict_frame(face_res.landmarks_478)
    smoothed_state, smoothed_probs = smoother.update(raw_probs_6, face_res.face_detected)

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


def _open_capture(source: str) -> tuple[cv2.VideoCapture, bool]:
    """Open webcam index (trying CAP_DSHOW on Windows) or video file."""
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        return cap, False

    video_path = Path(source)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video source not found: {source}")
    return cv2.VideoCapture(str(video_path)), True


class LiveRuntimeConfig:
    """Mutable runtime settings for CLI and uvicorn execution."""

    source: str = _env_source()
    model: ModelType = _env_model()
    fps: float = _env_fps()
    is_streaming: bool = False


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
        "mode": "live",
        "source": RUNTIME.source,
        "model": RUNTIME.model,
        "streaming": RUNTIME.is_streaming,
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream live FaceTracker + FocusClassifier telemetry over WebSocket."""
    if _STREAM_LOCK.locked():
        await websocket.close(code=1013, reason="Camera stream already active")
        return

    await websocket.accept()
    async with _STREAM_LOCK:
        cap: Optional[cv2.VideoCapture] = None
        tracker: Optional[FaceTracker] = None
        RUNTIME.is_streaming = True
        try:
            cap, is_video_file = await asyncio.to_thread(_open_capture, RUNTIME.source)
            if not cap.isOpened():
                await websocket.close(code=1011, reason="Unable to open video source")
                return

            tracker = await asyncio.to_thread(FaceTracker)
            classifier = await asyncio.to_thread(FocusClassifier, RUNTIME.model)
            smoother = BaselineGateSmoother()
            fol = StubFOLRuleEngine()
            timing = SessionTimingState()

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
        "--fps",
        type=float,
        default=_env_fps(),
        help="Target streaming FPS (default: 15.0).",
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
    RUNTIME.fps = max(1.0, args.fps)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=args.port, reload=False)
