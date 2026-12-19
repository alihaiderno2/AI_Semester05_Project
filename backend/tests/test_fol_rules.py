"""Unit tests for backend.reasoning.fol_rules aligned with FOLRuleEngineProtocol."""

from __future__ import annotations

from backend.reasoning.fol_rules import FOLRuleEngine
from shared.schemas import FOLAlertEvent, FOLRuleEngineProtocol


def test_fol_protocol_compliance() -> None:
    engine = FOLRuleEngine()
    assert isinstance(engine, FOLRuleEngineProtocol)


def test_r1_sustained_drowsiness_threshold_and_reset() -> None:
    engine = FOLRuleEngine()
    # 2.9s -> not triggered
    alerts, pause = engine.evaluate(4, {}, dt=2.9, session_elapsed_sec=10.0, rolling_5min_focus_pct=80.0)
    assert alerts == []
    assert pause is False

    # Exiting state 4 resets dwell timer
    engine.evaluate(0, {}, dt=0.1, session_elapsed_sec=10.1, rolling_5min_focus_pct=80.0)
    alerts, _ = engine.evaluate(4, {}, dt=2.9, session_elapsed_sec=13.0, rolling_5min_focus_pct=80.0)
    assert alerts == []

    # Crossing 3.0s triggers R1 once
    alerts, _ = engine.evaluate(4, {}, dt=0.1, session_elapsed_sec=13.1, rolling_5min_focus_pct=80.0)
    assert alerts == ["R1_SUSTAINED_DROWSINESS"]
    events = engine.get_triggered_events()
    assert len(events) == 1
    assert isinstance(events[0], FOLAlertEvent)
    assert events[0].rule == "R1_SUSTAINED_DROWSINESS"


def test_r2_prolonged_looking_down_threshold() -> None:
    engine = FOLRuleEngine()
    alerts, _ = engine.evaluate(2, {}, dt=4.9, session_elapsed_sec=20.0, rolling_5min_focus_pct=80.0)
    assert alerts == []

    alerts, _ = engine.evaluate(2, {}, dt=0.1, session_elapsed_sec=20.1, rolling_5min_focus_pct=80.0)
    assert alerts == ["R2_PROLONGED_LOOKING_DOWN"]
    assert len(engine.get_triggered_events()) == 1


def test_r3_user_absent_pause_and_resume() -> None:
    engine = FOLRuleEngine()
    alerts, pause = engine.evaluate(5, {}, dt=4.9, session_elapsed_sec=30.0, rolling_5min_focus_pct=80.0)
    assert alerts == []
    assert pause is False

    alerts, pause = engine.evaluate(5, {}, dt=0.1, session_elapsed_sec=30.1, rolling_5min_focus_pct=80.0)
    assert alerts == ["R3_USER_ABSENT_PAUSE"]
    assert pause is True

    # Returning to Focused clears pause_timer
    alerts, pause = engine.evaluate(0, {}, dt=0.1, session_elapsed_sec=30.2, rolling_5min_focus_pct=80.0)
    assert alerts == []
    assert pause is False


def test_r4_low_focus_window_guard_and_cooldown() -> None:
    engine = FOLRuleEngine()
    # Before 300s -> no R4
    alerts, _ = engine.evaluate(0, {}, dt=1.0, session_elapsed_sec=299.0, rolling_5min_focus_pct=30.0)
    assert alerts == []

    # At 300s -> triggers R4 and logs event
    alerts, _ = engine.evaluate(0, {}, dt=1.0, session_elapsed_sec=300.0, rolling_5min_focus_pct=40.0)
    assert alerts == ["R4_LOW_FOCUS_WINDOW"]
    assert len(engine.get_triggered_events()) == 1

    # Within 300s cooldown -> active alert stays on, but no duplicate event logged
    alerts, _ = engine.evaluate(0, {}, dt=1.0, session_elapsed_sec=450.0, rolling_5min_focus_pct=40.0)
    assert alerts == ["R4_LOW_FOCUS_WINDOW"]
    assert len(engine.get_triggered_events()) == 1

    # After 300s cooldown -> logs second event
    alerts, _ = engine.evaluate(0, {}, dt=1.0, session_elapsed_sec=600.0, rolling_5min_focus_pct=40.0)
    assert len(engine.get_triggered_events()) == 2


def test_negative_dt_ignored_and_reset_clears_state() -> None:
    engine = FOLRuleEngine()
    engine.evaluate(4, {}, dt=-5.0, session_elapsed_sec=10.0, rolling_5min_focus_pct=80.0)
    alerts, _ = engine.evaluate(4, {}, dt=2.9, session_elapsed_sec=12.9, rolling_5min_focus_pct=80.0)
    assert alerts == []

    engine.evaluate(4, {}, dt=0.2, session_elapsed_sec=13.1, rolling_5min_focus_pct=80.0)
    assert len(engine.get_triggered_events()) == 1

    engine.reset()
    assert engine.get_triggered_events() == []
    alerts, _ = engine.evaluate(4, {}, dt=2.9, session_elapsed_sec=16.0, rolling_5min_focus_pct=80.0)
    assert alerts == []
