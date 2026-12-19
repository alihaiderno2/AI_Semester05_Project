"""Unit tests for backend.reasoning.markov_smoother aligned with StateSmootherProtocol."""

from __future__ import annotations

import pytest

from backend.reasoning.markov_smoother import MarkovSmoother
from shared.schemas import FlickerComparison, StateSmootherProtocol


def test_protocol_compliance_and_initialization() -> None:
    smoother = MarkovSmoother()
    assert isinstance(smoother, StateSmootherProtocol)
    assert len(smoother.posterior) == 6
    stats = smoother.get_flicker_stats()
    assert stats == FlickerComparison(raw_switches=0, gate70_switches=0, markov_switches=0)


def test_transition_matrix_is_valid() -> None:
    smoother = MarkovSmoother()
    assert len(smoother.transition_matrix) == 6
    for row in smoother.transition_matrix:
        assert len(row) == 6
        assert sum(row) == pytest.approx(1.0)


def test_update_returns_tuple_and_handles_5_or_6_probs() -> None:
    smoother = MarkovSmoother()
    state, probs = smoother.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], face_detected=True)
    assert state == 0
    assert len(probs) == 6
    assert sum(probs) == pytest.approx(1.0)

    state5, probs5 = smoother.update([0.85, 0.05, 0.04, 0.03, 0.03], face_detected=True)
    assert state5 == 0
    assert len(probs5) == 6
    assert sum(probs5) == pytest.approx(1.0)


def test_face_not_detected_or_none_maps_to_not_present() -> None:
    smoother = MarkovSmoother()
    for _ in range(5):
        state, probs = smoother.update(None, face_detected=False)
    assert state == 5
    assert sum(probs) == pytest.approx(1.0)
    assert probs[5] > 0.9


def test_switch_counters_and_reset() -> None:
    smoother = MarkovSmoother()
    smoother.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], face_detected=True)
    smoother.update([0.02, 0.9, 0.02, 0.02, 0.02, 0.02], face_detected=True)

    stats = smoother.get_flicker_stats()
    assert stats.raw_switches >= 1
    assert stats.gate70_switches >= 1

    smoother.reset()
    assert smoother.get_flicker_stats() == FlickerComparison(
        raw_switches=0, gate70_switches=0, markov_switches=0
    )


def test_invalid_probability_length_raises() -> None:
    smoother = MarkovSmoother()
    with pytest.raises(ValueError):
        smoother.update([0.5, 0.5], face_detected=True)


def test_blink_spike_suppression_and_sustained_drift() -> None:
    focused = [0.85, 0.05, 0.02, 0.05, 0.03, 0.00]
    blink = [0.10, 0.00, 0.00, 0.10, 0.80, 0.00]

    # 1-frame blink spike suppressed
    smoother = MarkovSmoother()
    for _ in range(10):
        smoother.update(focused, face_detected=True)
    spike_state, _ = smoother.update(blink, face_detected=True)
    assert spike_state == 0
    assert smoother.get_flicker_stats().markov_switches == 0

    # Sustained 45% Eyes Distracted drift converges to state 3
    drift_smoother = MarkovSmoother()
    for _ in range(10):
        drift_smoother.update(focused, face_detected=True)
    drift = [0.19, 0.23, 0.03, 0.45, 0.10, 0.00]
    final_state = 0
    for _ in range(50):
        final_state, _ = drift_smoother.update(drift, face_detected=True)
    assert final_state == 3
