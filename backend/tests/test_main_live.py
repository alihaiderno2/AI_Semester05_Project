"""Unit and WebSocket integration tests for backend.main live telemetry server."""

from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

import backend.main as live_main
from backend.main import (
    BaselineGateSmoother,
    SessionTimingState,
    StubFOLRuleEngine,
    app,
    process_frame_bgr,
    to_display_landmarks,
)
from backend.vision.face_tracker import FaceTracker
from backend.vision.focus_classifier import FocusClassifier
from shared.schemas import TelemetryPayload


def test_health_endpoint_live_mode() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] == "live"
    assert "model" in data
    assert "source" in data


def test_to_display_landmarks_orientation_and_immutability() -> None:
    raw = np.zeros((478, 3), dtype=np.float32)
    # MediaPipe convention: +Y down, -Z toward camera (nose tip #4 most negative Z)
    raw[:, 0] = 0.5
    raw[:, 1] = 0.5
    raw[:, 2] = 0.05
    raw[4] = np.array([0.5, 0.5, -0.05], dtype=np.float32)
    raw[33] = np.array([0.4, 0.4, 0.02], dtype=np.float32)
    raw[263] = np.array([0.6, 0.4, 0.02], dtype=np.float32)
    raw[234] = np.array([0.3, 0.5, 0.08], dtype=np.float32)
    raw[454] = np.array([0.7, 0.5, 0.08], dtype=np.float32)
    raw_snapshot = raw.copy()

    display = to_display_landmarks(raw)
    assert np.array_equal(raw, raw_snapshot)
    assert len(display) == 478
    assert all(len(pt) == 3 and all(math.isfinite(c) for c in pt) for pt in display)

    # Nose tip (#4) centered at origin
    assert display[4] == [0.0, 0.0, 0.0]
    # MediaPipe eyes (#33, #263) have smaller Y (higher in image) -> positive Y in Three.js
    assert display[33][1] > display[4][1]
    assert display[263][1] > display[4][1]
    # Nose tip Z (0.0) > mean cheek/ear Z (facing +Z toward camera)
    mean_cheek_z = (display[234][2] + display[454][2]) / 2.0
    assert display[4][2] > mean_cheek_z


def test_process_frame_bgr_blank_frame() -> None:
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceTracker() as tracker:
        classifier = FocusClassifier("rf")
        smoother = BaselineGateSmoother()
        fol = StubFOLRuleEngine()
        timing = SessionTimingState()

        payload = process_frame_bgr(
            frame_bgr=blank_bgr,
            ts_ms=100,
            tracker=tracker,
            classifier=classifier,
            smoother=smoother,
            fol=fol,
            dt=0.066,
            state_tracker=timing,
        )

    assert isinstance(payload, TelemetryPayload)
    assert payload.face_detected is False
    assert payload.smoothed_state == 5
    assert payload.landmarks_3d is None


def test_websocket_live_stream_monkeypatched_cleanup(monkeypatch) -> None:
    state = {"cap_released": False, "tracker_closed": False}

    class DummyCapture:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            state["cap_released"] = True

    class DummyTracker:
        def close(self) -> None:
            state["tracker_closed"] = True

        def process_rgb(self, rgb_frame: np.ndarray, timestamp_ms: int):
            from backend.vision.face_tracker import FaceFrameResult, _IDENTITY_MATRIX_4X4
            from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
            from shared.schemas import HeadEulerDeg

            return FaceFrameResult(
                face_detected=False,
                landmarks_478=None,
                pose_matrix=list(_IDENTITY_MATRIX_4X4),
                head_euler_deg=HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0),
                blendshapes={k: 0.0 for k in ARKIT_BLENDSHAPE_KEYS},
            )

    monkeypatch.setattr(live_main, "_open_capture", lambda _src: (DummyCapture(), False))
    monkeypatch.setattr(live_main, "FaceTracker", DummyTracker)

    client = TestClient(app)
    with client.websocket_connect("/ws/telemetry") as ws:
        for _ in range(3):
            data = ws.receive_json()
            payload = TelemetryPayload.model_validate(data)
            assert payload.face_detected is False
            assert payload.smoothed_state == 5

    assert state["cap_released"] is True
    assert state["tracker_closed"] is True
