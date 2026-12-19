"""Unit tests for backend.vision.face_tracker."""

from __future__ import annotations

import math

import numpy as np

from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
from backend.vision.face_tracker import (
    DEFAULT_MODEL_PATH,
    FaceTracker,
    matrix_to_euler_deg,
)


def _make_rotation_matrix_4x4(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build 4x4 matrix with R = Rz(roll) @ Ry(yaw) @ Rx(pitch) matching RQDecomp3x3."""
    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    mat_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    mat_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mat_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = mat_z @ mat_y @ mat_x
    return mat


def test_matrix_to_euler_deg_recovers_known_angles() -> None:
    mat = _make_rotation_matrix_4x4(yaw_deg=15.0, pitch_deg=-10.0, roll_deg=5.0)
    euler = matrix_to_euler_deg(mat)
    assert abs(euler.yaw - 15.0) < 0.5
    assert abs(euler.pitch - (-10.0)) < 0.5
    assert abs(euler.roll - 5.0) < 0.5


def test_face_tracker_blank_frame_and_monotonic_timestamps() -> None:
    assert DEFAULT_MODEL_PATH.is_file()
    blank_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    with FaceTracker(DEFAULT_MODEL_PATH) as tracker:
        res1 = tracker.process_rgb(blank_rgb, timestamp_ms=100)
        res2 = tracker.process_rgb(blank_rgb, timestamp_ms=100)

    for res in (res1, res2):
        assert res.face_detected is False
        assert res.landmarks_478 is None
        assert len(res.pose_matrix) == 16
        assert res.pose_matrix == [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        assert res.head_euler_deg.yaw == 0.0
        assert res.head_euler_deg.pitch == 0.0
        assert res.head_euler_deg.roll == 0.0
        assert set(res.blendshapes.keys()) == set(ARKIT_BLENDSHAPE_KEYS)
        assert all(v == 0.0 for v in res.blendshapes.values())
