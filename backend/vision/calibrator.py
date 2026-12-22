"""Neutral baseline calibration and comfort dead-zone for hybrid focus mode."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shared.schemas import HeadEulerDeg

CALIBRATION_TARGET_FRAMES = 25
MAX_DYAW_DEG = 14.0
MAX_DPITCH_DEG = 12.0
MAX_DROLL_DEG = 12.0
MAX_DGAZE_RATIO = 0.22
BLINK_MAX_SEC = 0.5
BLINK_CLOSED_THRESHOLD = 0.65
EXIT_FOCUS_DWELL_SEC = 1.5


def compute_gaze_ratio(landmarks_478: np.ndarray) -> float:
    """Estimate horizontal iris offset ratio from refined iris landmarks #468 and #473."""
    if landmarks_478.shape != (478, 3):
        return 0.5

    def _eye_ratio(iris_idx: int, corner_a: int, corner_b: int) -> float:
        x_min = float(min(landmarks_478[corner_a, 0], landmarks_478[corner_b, 0]))
        x_max = float(max(landmarks_478[corner_a, 0], landmarks_478[corner_b, 0]))
        span = max(1e-6, x_max - x_min)
        return float(np.clip((landmarks_478[iris_idx, 0] - x_min) / span, 0.0, 1.0))

    left_ratio = _eye_ratio(468, 33, 133)
    right_ratio = _eye_ratio(473, 362, 263)
    return 0.5 * (left_ratio + right_ratio)


@dataclass
class CalibrationResult:
    """Per-frame output of NeutralCalibrator."""

    calibrated: bool
    in_comfort_zone: bool
    eyes_closed_sec: float
    outside_comfort_sec: float


class NeutralCalibrator:
    """Auto-calibrates neutral head pose and iris gaze, with comfort dead-zone."""

    def __init__(
        self,
        target_frames: int = CALIBRATION_TARGET_FRAMES,
        max_dyaw_deg: float = MAX_DYAW_DEG,
        max_dpitch_deg: float = MAX_DPITCH_DEG,
        max_droll_deg: float = MAX_DROLL_DEG,
        max_dgaze_ratio: float = MAX_DGAZE_RATIO,
        blink_max_sec: float = BLINK_MAX_SEC,
        exit_dwell_sec: float = EXIT_FOCUS_DWELL_SEC,
    ) -> None:
        self.target_frames = max(1, int(target_frames))
        self.max_dyaw_deg = max_dyaw_deg
        self.max_dpitch_deg = max_dpitch_deg
        self.max_droll_deg = max_droll_deg
        self.max_dgaze_ratio = max_dgaze_ratio
        self.blink_max_sec = blink_max_sec
        self.exit_dwell_sec = exit_dwell_sec

        self._yaw_samples: list[float] = []
        self._pitch_samples: list[float] = []
        self._roll_samples: list[float] = []
        self._gaze_samples: list[float] = []

        self.calibrated: bool = False
        self.neutral_yaw: float = 0.0
        self.neutral_pitch: float = 0.0
        self.neutral_roll: float = 0.0
        self.neutral_gaze: float = 0.5

        self._eyes_closed_sec: float = 0.0
        self._outside_comfort_sec: float = 0.0

    def reset(self) -> None:
        """Clear neutral baseline and restart calibration on subsequent frames."""
        self._yaw_samples.clear()
        self._pitch_samples.clear()
        self._roll_samples.clear()
        self._gaze_samples.clear()
        self.calibrated = False
        self.neutral_yaw = 0.0
        self.neutral_pitch = 0.0
        self.neutral_roll = 0.0
        self.neutral_gaze = 0.5
        self._eyes_closed_sec = 0.0
        self._outside_comfort_sec = 0.0

    def update(
        self,
        landmarks_478: np.ndarray | None,
        euler: HeadEulerDeg,
        blendshapes: dict[str, float],
        dt: float,
    ) -> CalibrationResult:
        """Update calibration state and evaluate whether pose/gaze is in comfort zone."""
        safe_dt = max(0.0, float(dt))
        if landmarks_478 is None:
            self._eyes_closed_sec = 0.0
            self._outside_comfort_sec += safe_dt
            return CalibrationResult(
                calibrated=self.calibrated,
                in_comfort_zone=False,
                eyes_closed_sec=self._eyes_closed_sec,
                outside_comfort_sec=self._outside_comfort_sec,
            )

        blink_l = float(blendshapes.get("eyeBlinkLeft", 0.0))
        blink_r = float(blendshapes.get("eyeBlinkRight", 0.0))
        if blink_l >= BLINK_CLOSED_THRESHOLD and blink_r >= BLINK_CLOSED_THRESHOLD:
            self._eyes_closed_sec += safe_dt
        else:
            self._eyes_closed_sec = 0.0

        gaze_ratio = compute_gaze_ratio(landmarks_478)

        if not self.calibrated:
            self._yaw_samples.append(float(euler.yaw))
            self._pitch_samples.append(float(euler.pitch))
            self._roll_samples.append(float(euler.roll))
            self._gaze_samples.append(gaze_ratio)
            if len(self._yaw_samples) >= self.target_frames:
                self.neutral_yaw = float(np.median(self._yaw_samples))
                self.neutral_pitch = float(np.median(self._pitch_samples))
                self.neutral_roll = float(np.median(self._roll_samples))
                self.neutral_gaze = float(np.median(self._gaze_samples))
                self.calibrated = True
            return CalibrationResult(
                calibrated=self.calibrated,
                in_comfort_zone=True,
                eyes_closed_sec=self._eyes_closed_sec,
                outside_comfort_sec=0.0,
            )

        dyaw = abs(float(euler.yaw) - self.neutral_yaw)
        dpitch = abs(float(euler.pitch) - self.neutral_pitch)
        droll = abs(float(euler.roll) - self.neutral_roll)
        dgaze = abs(gaze_ratio - self.neutral_gaze)

        in_zone = (
            dyaw <= self.max_dyaw_deg
            and dpitch <= self.max_dpitch_deg
            and droll <= self.max_droll_deg
            and dgaze <= self.max_dgaze_ratio
            and self._eyes_closed_sec < self.blink_max_sec
        )

        if in_zone:
            self._outside_comfort_sec = 0.0
        else:
            self._outside_comfort_sec += safe_dt

        return CalibrationResult(
            calibrated=True,
            in_comfort_zone=in_zone,
            eyes_closed_sec=self._eyes_closed_sec,
            outside_comfort_sec=self._outside_comfort_sec,
        )

    def apply_hybrid_bias(
        self, raw_probs_6: list[float], cal_res: CalibrationResult
    ) -> list[float]:
        """Gently bias observation toward Focused while within comfort envelope/dwell."""
        if not cal_res.calibrated:
            return raw_probs_6
        if cal_res.eyes_closed_sec >= self.blink_max_sec:
            return raw_probs_6
        if cal_res.in_comfort_zone or cal_res.outside_comfort_sec < self.exit_dwell_sec:
            # Blend 85% Focused prior with 15% raw ML probabilities so normal posture
            # inside the calibrated dead-zone does not flicker into distractions.
            focused = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            return [0.85 * f + 0.15 * float(p) for f, p in zip(focused, raw_probs_6)]
        return raw_probs_6
