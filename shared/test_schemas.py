"""Unit tests for frozen Contract 1 and Contract 2 Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shared.schemas import (
    CLASS_LABELS,
    FlickerComparison,
    FOLAlertEvent,
    HeadEulerDeg,
    SessionReport,
    TelemetryPayload,
    TimelineBin,
)


def _valid_telemetry_kwargs() -> dict:
    return {
        "timestamp": 1734000000.125,
        "model_used": "rf",
        "face_detected": True,
        "raw_state": 0,
        "smoothed_state": 0,
        "state_label": CLASS_LABELS[0],
        "smoothed_probs": [0.85, 0.05, 0.04, 0.03, 0.02, 0.01],
        "pose_matrix": [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
        "head_euler_deg": HeadEulerDeg(yaw=1.5, pitch=-2.0, roll=0.3),
        "blendshapes": {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.04},
        "landmarks_3d": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        "active_alerts": [],
        "productivity_score": 92.5,
        "fps": 29.8,
    }


def _valid_session_report_kwargs() -> dict:
    return {
        "session_id": "sess-20261212-001",
        "model_used": "xgb",
        "started_at": "2026-12-12T16:00:00+05:00",
        "ended_at": "2026-12-12T16:15:00+05:00",
        "total_duration_sec": 900.0,
        "productivity_score": 84.2,
        "class_durations_sec": {
            "Focused": 757.8,
            "Head Turned": 60.0,
            "Looking Down": 42.2,
            "Eyes Distracted": 20.0,
            "Drowsy": 10.0,
            "Not Present": 10.0,
        },
        "flicker_comparison": FlickerComparison(
            raw_switches=42,
            gate70_switches=18,
            markov_switches=6,
        ),
        "fol_alerts_triggered": [
            FOLAlertEvent(
                minute=4.5,
                rule="prolonged_drowsiness",
                duration_sec=12.0,
                focus_window_pct=68.0,
            )
        ],
        "timeline_bins_5min": [
            TimelineBin(
                interval="00:00-05:00",
                focus_pct=88.0,
                dominant_distraction="Head Turned",
            )
        ],
    }


def test_telemetry_payload_json_roundtrip() -> None:
    payload = TelemetryPayload(**_valid_telemetry_kwargs())
    raw_json = payload.model_dump_json()
    restored = TelemetryPayload.model_validate_json(raw_json)
    assert restored == payload


def test_session_report_json_roundtrip() -> None:
    report = SessionReport(**_valid_session_report_kwargs())
    raw_json = report.model_dump_json()
    restored = SessionReport.model_validate_json(raw_json)
    assert restored == report


def test_telemetry_rejects_wrong_pose_matrix_length() -> None:
    kwargs = _valid_telemetry_kwargs()
    kwargs["pose_matrix"] = [1.0, 0.0, 0.0]
    with pytest.raises(ValidationError):
        TelemetryPayload(**kwargs)


def test_telemetry_rejects_wrong_smoothed_probs_length() -> None:
    kwargs = _valid_telemetry_kwargs()
    kwargs["smoothed_probs"] = [0.5, 0.5]
    with pytest.raises(ValidationError):
        TelemetryPayload(**kwargs)


def test_telemetry_rejects_invalid_raw_state() -> None:
    kwargs = _valid_telemetry_kwargs()
    kwargs["raw_state"] = 7
    with pytest.raises(ValidationError):
        TelemetryPayload(**kwargs)


def test_telemetry_rejects_invalid_model_used() -> None:
    kwargs = _valid_telemetry_kwargs()
    kwargs["model_used"] = "cnn"
    with pytest.raises(ValidationError):
        TelemetryPayload(**kwargs)


def test_telemetry_rejects_invalid_landmark_point_length() -> None:
    kwargs = _valid_telemetry_kwargs()
    kwargs["landmarks_3d"] = [[0.1, 0.2]]
    with pytest.raises(ValidationError):
        TelemetryPayload(**kwargs)
