"""Frozen Pydantic v2 contracts and reasoning interfaces for Milestone 1+."""

from __future__ import annotations

from typing import Literal, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

CLASS_LABELS: dict[int, str] = {
    0: "Focused",
    1: "Head Turned",
    2: "Looking Down",
    3: "Eyes Distracted",
    4: "Drowsy",
    5: "Not Present",
}

ModelType = Literal["rf", "xgb"]


class HeadEulerDeg(BaseModel):
    """Head orientation angles in degrees."""

    yaw: float
    pitch: float
    roll: float


class TelemetryPayload(BaseModel):
    """Contract 1: Live WebSocket telemetry frame payload."""

    timestamp: float
    model_used: ModelType
    face_detected: bool
    raw_state: int = Field(..., ge=0, le=5)
    smoothed_state: int = Field(..., ge=0, le=5)
    state_label: str
    smoothed_probs: list[float]
    pose_matrix: list[float]
    head_euler_deg: HeadEulerDeg
    blendshapes: dict[str, float]
    landmarks_3d: Optional[list[list[float]]] = None
    active_alerts: list[str] = Field(default_factory=list)
    productivity_score: float = Field(..., ge=0.0, le=100.0)
    fps: float = Field(..., ge=0.0)

    @field_validator("smoothed_probs")
    @classmethod
    def _validate_smoothed_probs(cls, value: list[float]) -> list[float]:
        if len(value) != 6:
            raise ValueError(f"smoothed_probs must have length 6, got {len(value)}")
        for idx, prob in enumerate(value):
            if not (0.0 <= prob <= 1.0):
                raise ValueError(
                    f"smoothed_probs[{idx}] must be in [0.0, 1.0], got {prob}"
                )
        return value

    @field_validator("pose_matrix")
    @classmethod
    def _validate_pose_matrix(cls, value: list[float]) -> list[float]:
        if len(value) != 16:
            raise ValueError(f"pose_matrix must have length 16, got {len(value)}")
        return value

    @field_validator("landmarks_3d")
    @classmethod
    def _validate_landmarks_3d(
        cls, value: Optional[list[list[float]]]
    ) -> Optional[list[list[float]]]:
        if value is None:
            return None
        for idx, point in enumerate(value):
            if len(point) != 3:
                raise ValueError(
                    f"landmarks_3d[{idx}] must have length 3 [x, y, z], got {len(point)}"
                )
        return value


class FlickerComparison(BaseModel):
    """State-transition counts comparing raw, 70% gate, and Markov smoothing."""

    raw_switches: int = Field(..., ge=0)
    gate70_switches: int = Field(..., ge=0)
    markov_switches: int = Field(..., ge=0)


class FOLAlertEvent(BaseModel):
    """First-order logic alert event recorded during a session."""

    minute: float = Field(..., ge=0.0)
    rule: str
    duration_sec: Optional[float] = Field(default=None, ge=0.0)
    focus_window_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class TimelineBin(BaseModel):
    """Five-minute aggregated productivity bin."""

    interval: str
    focus_pct: float = Field(..., ge=0.0, le=100.0)
    dominant_distraction: str


class SessionReport(BaseModel):
    """Contract 2: Completed session analytics report."""

    session_id: str
    model_used: ModelType
    started_at: str
    ended_at: str
    total_duration_sec: float = Field(..., ge=0.0)
    productivity_score: float = Field(..., ge=0.0, le=100.0)
    class_durations_sec: dict[str, float]
    flicker_comparison: FlickerComparison
    fol_alerts_triggered: list[FOLAlertEvent]
    timeline_bins_5min: list[TimelineBin]


@runtime_checkable
class StateSmootherProtocol(Protocol):
    """Plug-in interface for Member 3's Bayesian Markov State Smoother."""

    def update(
        self, raw_probs: list[float] | None, face_detected: bool
    ) -> tuple[int, list[float]]:
        """Return (smoothed_state, smoothed_probs[6])."""
        ...

    def get_flicker_stats(self) -> FlickerComparison:
        """Return state-switch counts across raw, 70% gate, and Markov smoother."""
        ...

    def reset(self) -> None:
        """Reset smoother state for a new session."""
        ...


@runtime_checkable
class FOLRuleEngineProtocol(Protocol):
    """Plug-in interface for Member 3's First-Order Logic Rule Engine."""

    def evaluate(
        self,
        smoothed_state: int,
        blendshapes: dict[str, float],
        dt: float,
        session_elapsed_sec: float,
        rolling_5min_focus_pct: float,
    ) -> tuple[list[str], bool]:
        """Return (active_alerts, pause_timer)."""
        ...

    def get_triggered_events(self) -> list[FOLAlertEvent]:
        """Return all FOL alert events triggered in the current session."""
        ...

    def reset(self) -> None:
        """Reset rule engine state for a new session."""
        ...
