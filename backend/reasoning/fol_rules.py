"""First-Order Logic (FOL) temporal rule engine aligned with FOLRuleEngineProtocol."""

from __future__ import annotations

from shared.schemas import FOLAlertEvent

DROWSY_DWELL_SEC = 3.0
LOOKING_DOWN_DWELL_SEC = 5.0
ABSENT_PAUSE_DWELL_SEC = 5.0
LOW_FOCUS_MIN_ELAPSED_SEC = 300.0
LOW_FOCUS_THRESHOLD_PCT = 50.0
LOW_FOCUS_COOLDOWN_SEC = 300.0
BLINK_DROWSY_THRESHOLD = 0.65


class FOLRuleEngine:
    """Evaluates temporal FOL rules over smoothed states and ARKit blendshapes."""

    def __init__(
        self,
        drowsy_dwell_sec: float = DROWSY_DWELL_SEC,
        looking_down_dwell_sec: float = LOOKING_DOWN_DWELL_SEC,
        absent_pause_dwell_sec: float = ABSENT_PAUSE_DWELL_SEC,
        low_focus_min_elapsed_sec: float = LOW_FOCUS_MIN_ELAPSED_SEC,
        low_focus_threshold_pct: float = LOW_FOCUS_THRESHOLD_PCT,
        low_focus_cooldown_sec: float = LOW_FOCUS_COOLDOWN_SEC,
    ) -> None:
        self._drowsy_dwell_sec = drowsy_dwell_sec
        self._looking_down_dwell_sec = looking_down_dwell_sec
        self._absent_pause_dwell_sec = absent_pause_dwell_sec
        self._low_focus_min_elapsed_sec = low_focus_min_elapsed_sec
        self._low_focus_threshold_pct = low_focus_threshold_pct
        self._low_focus_cooldown_sec = low_focus_cooldown_sec

        self._drowsy_sec = 0.0
        self._looking_down_sec = 0.0
        self._absent_sec = 0.0

        self._r1_logged = False
        self._r2_logged = False
        self._r3_logged = False
        self._last_r4_logged_sec: float | None = None
        self._events: list[FOLAlertEvent] = []

    def evaluate(
        self,
        smoothed_state: int,
        blendshapes: dict[str, float],
        dt: float,
        session_elapsed_sec: float,
        rolling_5min_focus_pct: float,
    ) -> tuple[list[str], bool]:
        """Evaluate FOL rules and return (active_alerts, pause_timer)."""
        safe_dt = max(0.0, float(dt))
        active_alerts: list[str] = []
        pause_timer = False

        blink_l = float(blendshapes.get("eyeBlinkLeft", 0.0))
        blink_r = float(blendshapes.get("eyeBlinkRight", 0.0))
        is_drowsy = smoothed_state == 4 or (
            blink_l >= BLINK_DROWSY_THRESHOLD and blink_r >= BLINK_DROWSY_THRESHOLD
        )

        # R1: Sustained Drowsiness (>= 3.0s)
        if is_drowsy:
            self._drowsy_sec += safe_dt
            if self._drowsy_sec >= self._drowsy_dwell_sec:
                active_alerts.append("R1_SUSTAINED_DROWSINESS")
                if not self._r1_logged:
                    self._events.append(
                        FOLAlertEvent(
                            minute=round(session_elapsed_sec / 60.0, 2),
                            rule="R1_SUSTAINED_DROWSINESS",
                            duration_sec=round(self._drowsy_sec, 2),
                        )
                    )
                    self._r1_logged = True
        else:
            self._drowsy_sec = 0.0
            self._r1_logged = False

        # R2: Prolonged Looking Down (>= 5.0s)
        if smoothed_state == 2:
            self._looking_down_sec += safe_dt
            if self._looking_down_sec >= self._looking_down_dwell_sec:
                active_alerts.append("R2_PROLONGED_LOOKING_DOWN")
                if not self._r2_logged:
                    self._events.append(
                        FOLAlertEvent(
                            minute=round(session_elapsed_sec / 60.0, 2),
                            rule="R2_PROLONGED_LOOKING_DOWN",
                            duration_sec=round(self._looking_down_sec, 2),
                        )
                    )
                    self._r2_logged = True
        else:
            self._looking_down_sec = 0.0
            self._r2_logged = False

        # R3: User Absent Pause (>= 5.0s)
        if smoothed_state == 5:
            self._absent_sec += safe_dt
            if self._absent_sec >= self._absent_pause_dwell_sec:
                pause_timer = True
                active_alerts.append("R3_USER_ABSENT_PAUSE")
                if not self._r3_logged:
                    self._events.append(
                        FOLAlertEvent(
                            minute=round(session_elapsed_sec / 60.0, 2),
                            rule="R3_USER_ABSENT_PAUSE",
                            duration_sec=round(self._absent_sec, 2),
                        )
                    )
                    self._r3_logged = True
        else:
            self._absent_sec = 0.0
            self._r3_logged = False

        # R4: Low Focus Window (< 50% rolling 5-min focus after 300s)
        if (
            session_elapsed_sec >= self._low_focus_min_elapsed_sec
            and smoothed_state != 5
            and rolling_5min_focus_pct < self._low_focus_threshold_pct
        ):
            active_alerts.append("R4_LOW_FOCUS_WINDOW")
            if (
                self._last_r4_logged_sec is None
                or (session_elapsed_sec - self._last_r4_logged_sec)
                >= self._low_focus_cooldown_sec
            ):
                self._events.append(
                    FOLAlertEvent(
                        minute=round(session_elapsed_sec / 60.0, 2),
                        rule="R4_LOW_FOCUS_WINDOW",
                        focus_window_pct=round(rolling_5min_focus_pct, 2),
                    )
                )
                self._last_r4_logged_sec = session_elapsed_sec

        return active_alerts, pause_timer

    def get_triggered_events(self) -> list[FOLAlertEvent]:
        """Return all FOL alert events triggered in the current session."""
        return list(self._events)

    def reset(self) -> None:
        """Reset all dwell timers, events, and cooldowns."""
        self._drowsy_sec = 0.0
        self._looking_down_sec = 0.0
        self._absent_sec = 0.0
        self._r1_logged = False
        self._r2_logged = False
        self._r3_logged = False
        self._last_r4_logged_sec = None
        self._events.clear()
