"""Validation test for shared/mock_session_report.json against Contract 2."""

from __future__ import annotations

from pathlib import Path

from shared.schemas import CLASS_LABELS, SessionReport

REPORT_PATH = Path(__file__).resolve().parents[2] / "shared" / "mock_session_report.json"


def test_mock_session_report_validates_contract2() -> None:
    raw = REPORT_PATH.read_text(encoding="utf-8")
    report = SessionReport.model_validate_json(raw)

    assert report.total_duration_sec == 1800.0
    assert set(report.class_durations_sec.keys()) == set(CLASS_LABELS.values())
    assert sum(report.class_durations_sec.values()) == 1800.0
    assert len(report.timeline_bins_5min) == 6
    assert (
        report.flicker_comparison.raw_switches
        > report.flicker_comparison.gate70_switches
        > report.flicker_comparison.markov_switches
    )
