"""Unit tests for backend.vision.pose_fallback."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.vision.pose_fallback import estimate_pose_solvepnp


def _make_canonical_frontal_landmarks(
    frame_width: int = 640,
    frame_height: int = 480,
) -> np.ndarray:
    """Project canonical 6-point frontal face into normalized (478, 3) landmarks."""
    pts = np.zeros((478, 3), dtype=np.float32)
    fx = float(frame_width)
    cx = frame_width / 2.0
    cy = frame_height / 2.0
    z_offset = 600.0

    canonical = {
        1: (0.0, 0.0, 0.0),
        152: (0.0, 330.0, -65.0),
        33: (-225.0, -170.0, -135.0),
        263: (225.0, -170.0, -135.0),
        61: (-150.0, 150.0, -125.0),
        291: (150.0, 150.0, -125.0),
    }
    for idx, (x, y, z) in canonical.items():
        u = fx * (x / (z + z_offset)) + cx
        v = fx * (y / (z + z_offset)) + cy
        pts[idx] = [u / frame_width, v / frame_height, z / 1000.0]
    return pts


def test_estimate_pose_solvepnp_frontal_projection() -> None:
    lms = _make_canonical_frontal_landmarks(640, 480)
    pose_matrix, euler = estimate_pose_solvepnp(lms, 640, 480)

    assert len(pose_matrix) == 16
    assert all(math.isfinite(v) for v in pose_matrix)

    # Reconstruct row-major 4x4 from column-major list and verify orthonormal 3x3 block
    mat_row_major = np.array(pose_matrix, dtype=np.float64).reshape(4, 4).T
    rot = mat_row_major[:3, :3]
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)

    assert math.isfinite(euler.yaw)
    assert math.isfinite(euler.pitch)
    assert math.isfinite(euler.roll)
    assert abs(euler.yaw) < 5.0
    assert abs(euler.pitch) < 5.0
    assert abs(euler.roll) < 5.0


def test_estimate_pose_solvepnp_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        estimate_pose_solvepnp(np.zeros((468, 3)), 640, 480)

    with pytest.raises(ValueError):
        estimate_pose_solvepnp(np.zeros((478, 3)), 0, 480)
