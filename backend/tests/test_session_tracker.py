"""Unit tests for backend.session_tracker."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.session_tracker import SessionTracker
from shared.schemas import CLASS_LABELS, FlickerComparison, FOLAlertEvent, SessionReport


def test_session_tracker_durations_and_pause_exclusion() -> None:
    tracker = SessionTracker()
    tracker.record_frame(0, dt=60.0, pause_timer=False)  # Focused
    tracker.record_frame(1, dt=40.0, pause_timer=False)  # Head Turned
    tracker.record_frame(5, dt=50.0, pause_timer=True)   # Not Present (excluded)
    tracker.record_frame(4, dt=20.0, pause_timer=True)   # Paused (excluded)

    report = tracker.build_report(
        model_used="rf",
        flicker_comparison=FlickerComparison(raw_switches=10, gate70_switches=4, markov_switches=2),
        fol_alerts=[FOLAlertEvent(minute=1.5, rule="R1_SUSTAINED_DROWSINESS", duration_sec=4.0)],
    )

    assert set(report.class_durations_sec.keys()) == set(CLASS_LABELS.values())
    assert report.total_duration_sec == pytest.approx(170.0)
    assert sum(report.class_durations_sec.values()) == pytest.approx(report.total_duration_sec)
    # Active time = 60 + 40 = 100s; Focused = 60s -> 60.0%
    assert report.productivity_score == pytest.approx(60.0)
    assert len(report.timeline_bins_5min) == 1
    assert report.timeline_bins_5min[0].interval == "00:00-05:00"
    assert report.timeline_bins_5min[0].dominant_distraction == "Head Turned"


def test_session_tracker_multi_bins_save_and_reset(tmp_path: Path) -> None:
    tracker = SessionTracker()
    tracker.record_frame(0, dt=300.0, pause_timer=False)
    tracker.record_frame(2, dt=120.0, pause_timer=False)

    report = tracker.build_report(
        model_used="xgb",
        flicker_comparison=FlickerComparison(raw_switches=5, gate70_switches=2, markov_switches=1),
        fol_alerts=[],
    )
    assert len(report.timeline_bins_5min) == 2
    assert report.timeline_bins_5min[0].interval == "00:00-05:00"
    assert report.timeline_bins_5min[1].interval == "05:00-10:00"

    saved = tracker.save_report(report, reports_dir=tmp_path)
    assert saved.is_file()
    restored = SessionReport.model_validate_json(saved.read_text(encoding="utf-8"))
    assert restored == report

    tracker.reset()
    empty_report = tracker.build_report(
        model_used="rf",
        flicker_comparison=FlickerComparison(raw_switches=0, gate70_switches=0, markov_switches=0),
        fol_alerts=[],
    )
    assert empty_report.total_duration_sec == 0.0
    assert empty_report.productivity_score == 0.0
    assert len(empty_report.timeline_bins_5min) == 1
