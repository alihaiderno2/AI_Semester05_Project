"""Tests for the synthetic WebSocket telemetry streamer."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.mock_stream import app
from shared.schemas import TelemetryPayload


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "mode": "mock_stream"}


def test_websocket_telemetry_stream_5_frames() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws/telemetry") as ws:
        for _ in range(5):
            data = ws.receive_json()
            payload = TelemetryPayload.model_validate(data)
            assert len(payload.pose_matrix) == 16
            assert len(payload.blendshapes) == 52
            assert payload.landmarks_3d is not None
            assert len(payload.landmarks_3d) == 478
            assert abs(sum(payload.smoothed_probs) - 1.0) < 1e-4
