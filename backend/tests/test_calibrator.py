"""Unit tests for backend.vision.calibrator."""

from __future__ import annotations

import numpy as np

from backend.vision.calibrator import MAX_DYAW_DEG, NeutralCalibrator
from shared.schemas import HeadEulerDeg


def _make_centered_eye_landmarks(iris_offset: float = 0.5) -> np.ndarray:
    pts = np.zeros((478, 3), dtype=np.float32)
    pts[33] = [0.3, 0.4, 0.0]
    pts[133] = [0.4, 0.4, 0.0]
    pts[468] = [0.3 + iris_offset * 0.1, 0.4, 0.0]
    pts[362] = [0.6, 0.4, 0.0]
    pts[263] = [0.7, 0.4, 0.0]
    pts[473] = [0.6 + iris_offset * 0.1, 0.4, 0.0]
    return pts


def test_calibrator_locks_median_and_evaluates_comfort_zone() -> None:
    cal = NeutralCalibrator(target_frames=5)
    lms = _make_centered_eye_landmarks(0.5)
    open_bs = {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}

    for i in range(5):
        res = cal.update(
            lms,
            HeadEulerDeg(yaw=2.0 + i * 0.1, pitch=-1.0, roll=0.0),
            open_bs,
            dt=0.066,
        )
    assert res.calibrated is True
    assert res.in_comfort_zone is True

    # Inside comfort envelope
    res_in = cal.update(lms, HeadEulerDeg(yaw=5.0, pitch=2.0, roll=1.0), open_bs, dt=0.066)
    assert res_in.in_comfort_zone is True

    # Exceeding MAX_DYAW_DEG
    res_out = cal.update(
        lms,
        HeadEulerDeg(yaw=cal.neutral_yaw + MAX_DYAW_DEG + 5.0, pitch=0.0, roll=0.0),
        open_bs,
        dt=0.066,
    )
    assert res_out.in_comfort_zone is False

    # Sustained eye closure >= 0.5s
    closed_bs = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.9}
    res_closed = cal.update(lms, HeadEulerDeg(yaw=cal.neutral_yaw, pitch=0.0, roll=0.0), closed_bs, dt=0.6)
    assert res_closed.in_comfort_zone is False

    # Reset restarts calibration
    cal.reset()
    assert cal.calibrated is False
