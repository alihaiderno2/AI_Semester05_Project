"""Unit and WebSocket integration tests for backend.main live telemetry server."""

from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

import backend.main as live_main
from backend.main import (
    SessionTimingState,
    app,
    process_frame_bgr,
    to_display_landmarks,
)
from backend.reasoning.fol_rules import FOLRuleEngine
from backend.reasoning.markov_smoother import MarkovSmoother
from backend.vision.calibrator import NeutralCalibrator
from backend.vision.facemesh_tracker import FaceMeshTracker
from backend.vision.focus_classifier import FocusClassifier
from shared.schemas import TelemetryPayload


def test_health_and_calibrate_endpoints() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["tracker"] == "facemesh"
    assert data["mode"] in ("hybrid", "ml")
    assert "calibrated" in data

    live_main.RUNTIME.calibrator.calibrated = True
    cal_resp = client.post("/calibrate")
    assert cal_resp.status_code == 200
    assert cal_resp.json() == {"status": "calibrating"}
    assert live_main.RUNTIME.calibrator.calibrated is False


def test_to_display_landmarks_orientation_and_immutability() -> None:
    raw = np.zeros((478, 3), dtype=np.float32)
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

    assert display[4] == [0.0, 0.0, 0.0]
    assert display[33][1] > display[4][1]
    assert display[263][1] > display[4][1]
    mean_cheek_z = (display[234][2] + display[454][2]) / 2.0
    assert display[4][2] > mean_cheek_z


def test_process_frame_bgr_with_real_reasoning_blank_frame() -> None:
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceMeshTracker() as tracker:
        classifier = FocusClassifier("rf")
        smoother = MarkovSmoother()
        fol = FOLRuleEngine()
        calibrator = NeutralCalibrator()
        timing = SessionTimingState()

        for i in range(5):
            payload = process_frame_bgr(
                frame_bgr=blank_bgr,
                ts_ms=(i + 1) * 66,
                tracker=tracker,
                classifier=classifier,
                smoother=smoother,
                fol=fol,
                dt=0.066,
                state_tracker=timing,
                calibrator=calibrator,
                mode="hybrid",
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
            from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
            from backend.vision.face_tracker import FaceFrameResult, _IDENTITY_MATRIX_4X4
            from shared.schemas import HeadEulerDeg

            return FaceFrameResult(
                face_detected=False,
                landmarks_478=None,
                pose_matrix=list(_IDENTITY_MATRIX_4X4),
                head_euler_deg=HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0),
                blendshapes={k: 0.0 for k in ARKIT_BLENDSHAPE_KEYS},
            )

    monkeypatch.setattr(
        live_main, "_open_capture", lambda _src, _w, _h: (DummyCapture(), False)
    )
    monkeypatch.setattr(live_main, "_create_tracker", lambda _t: DummyTracker())

    client = TestClient(app)
    with client.websocket_connect("/ws/telemetry") as ws:
        for _ in range(3):
            data = ws.receive_json()
            payload = TelemetryPayload.model_validate(data)
            assert payload.face_detected is False
            assert payload.smoothed_state == 5

    assert state["cap_released"] is True
    assert state["tracker_closed"] is True


def test_post_model_switch_and_validation() -> None:
    client = TestClient(app)
    live_main.RUNTIME.classifier = FocusClassifier("rf")
    live_main.RUNTIME.model = "rf"

    resp_xgb = client.post("/model", json={"model": "XGB"})
    assert resp_xgb.status_code == 200
    assert resp_xgb.json() == {"status": "ok", "model_used": "xgb"}
    assert client.get("/health").json()["model"] == "xgb"

    resp_rf = client.post("/model", json={"model": "rf"})
    assert resp_rf.status_code == 200
    assert resp_rf.json() == {"status": "ok", "model_used": "rf"}
    assert client.get("/health").json()["model"] == "rf"

    resp_bad = client.post("/model", json={"model": "cnn"})
    assert resp_bad.status_code == 400


def test_ws_switch_model_and_session_endpoints(monkeypatch, tmp_path) -> None:
    from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
    from backend.vision.face_tracker import FaceFrameResult, _IDENTITY_MATRIX_4X4
    from shared.schemas import HeadEulerDeg, SessionReport

    class DummyCapture:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    class DummyTracker:
        def close(self) -> None:
            return None

        def process_rgb(self, rgb_frame: np.ndarray, timestamp_ms: int):
            return FaceFrameResult(
                face_detected=False,
                landmarks_478=None,
                pose_matrix=list(_IDENTITY_MATRIX_4X4),
                head_euler_deg=HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0),
                blendshapes={k: 0.0 for k in ARKIT_BLENDSHAPE_KEYS},
            )

    monkeypatch.setattr(
        live_main, "_open_capture", lambda _src, _w, _h: (DummyCapture(), False)
    )
    monkeypatch.setattr(live_main, "_create_tracker", lambda _t: DummyTracker())
    monkeypatch.setattr(live_main.RUNTIME, "reports_dir", tmp_path)

    client = TestClient(app)
    client.post("/session/reset")
    client.post("/model", json={"model": "rf"})

    with client.websocket_connect("/ws/telemetry") as ws:
        first = TelemetryPayload.model_validate(ws.receive_json())
        assert first.model_used == "rf"

        ws.send_json({"action": "switch_model", "model": "xgb"})
        # Also send invalid command to verify WS stays open & emits only TelemetryPayload
        ws.send_text("not-json")

        seen_xgb = False
        for _ in range(10):
            frame = TelemetryPayload.model_validate(ws.receive_json())
            if frame.model_used == "xgb":
                seen_xgb = True
                break
        assert seen_xgb is True

    # Live report snapshot
    rep_resp = client.get("/session/report")
    assert rep_resp.status_code == 200
    live_report = SessionReport.model_validate(rep_resp.json())
    assert live_report.total_duration_sec >= 0.0

    # Stop & export to tmp_path
    stop_resp = client.post("/session/stop")
    assert stop_resp.status_code == 200
    saved_path = stop_resp.headers.get("X-Report-Path")
    assert saved_path is not None
    exported = SessionReport.model_validate(stop_resp.json())
    assert exported.model_used == "xgb"

    # Reset clears session counters
    reset_resp = client.post("/session/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"status": "reset"}
    after_reset = SessionReport.model_validate(client.get("/session/report").json())
    assert after_reset.total_duration_sec == 0.0

    # Restore default rf model cleanly
    client.post("/model", json={"model": "rf"})

