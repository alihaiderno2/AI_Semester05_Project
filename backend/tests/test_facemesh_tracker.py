"""Unit tests for backend.vision.facemesh_tracker."""

from __future__ import annotations

import numpy as np

from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
from backend.vision.facemesh_tracker import (
    LEFT_EYE_EAR_INDICES,
    FaceMeshTracker,
    compute_ear,
    ear_to_blink_score,
)


def test_facemesh_tracker_blank_frame() -> None:
    blank_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceMeshTracker() as tracker:
        res = tracker.process_rgb(blank_rgb, timestamp_ms=10)

    assert res.face_detected is False
    assert res.landmarks_478 is None
    assert len(res.pose_matrix) == 16
    assert res.pose_matrix == [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    assert set(res.blendshapes.keys()) == set(ARKIT_BLENDSHAPE_KEYS)
    assert all(v == 0.0 for v in res.blendshapes.values())


def test_ear_blink_mapping_open_and_closed() -> None:
    pts_open = np.zeros((478, 3), dtype=np.float32)
    # p1(left), p2(top-l), p3(top-r), p4(right), p5(bot-r), p6(bot-l)
    open_coords = [
        (0.0, 0.0),
        (0.3, 0.16),
        (0.7, 0.16),
        (1.0, 0.0),
        (0.7, -0.16),
        (0.3, -0.16),
    ]
    for idx, (x, y) in zip(LEFT_EYE_EAR_INDICES, open_coords):
        pts_open[idx] = [x, y, 0.0]

    open_score = ear_to_blink_score(compute_ear(pts_open, LEFT_EYE_EAR_INDICES))
    assert open_score < 0.3

    pts_closed = np.zeros((478, 3), dtype=np.float32)
    closed_coords = [
        (0.0, 0.0),
        (0.3, 0.04),
        (0.7, 0.04),
        (1.0, 0.0),
        (0.7, -0.04),
        (0.3, -0.04),
    ]
    for idx, (x, y) in zip(LEFT_EYE_EAR_INDICES, closed_coords):
        pts_closed[idx] = [x, y, 0.0]

    closed_score = ear_to_blink_score(compute_ear(pts_closed, LEFT_EYE_EAR_INDICES))
    assert closed_score > 0.7
