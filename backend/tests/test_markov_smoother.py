
import pytest

from backend.reasoning.markov_smoother import MarkovSmoother


def test_initialization():
    smoother = MarkovSmoother()

    assert len(smoother.posterior) == 6
    assert smoother.raw_switches == 0
    assert smoother.gate70_switches == 0
    assert smoother.markov_switches == 0


def test_transition_matrix_is_valid():
    smoother = MarkovSmoother()

    assert len(smoother.transition_matrix) == 6

    for row in smoother.transition_matrix:
        assert len(row) == 6
        assert sum(row) == pytest.approx(1.0)


def test_update_returns_all_predictions():
    smoother = MarkovSmoother()

    result = smoother.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])

    assert result["raw_state"] == 0
    assert result["gate70_state"] == 0
    assert result["markov_state"] in range(6)


def test_posterior_probabilities_sum_to_one():
    smoother = MarkovSmoother()

    result = smoother.update([0.7, 0.1, 0.05, 0.05, 0.05, 0.05])

    assert sum(result["posterior"]) == pytest.approx(1.0)


def test_switch_counters():
    smoother = MarkovSmoother()

    smoother.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    smoother.update([0.02, 0.9, 0.02, 0.02, 0.02, 0.02])

    assert smoother.raw_switches >= 1
    assert smoother.gate70_switches >= 1


def test_invalid_probability_length():
    smoother = MarkovSmoother()

    with pytest.raises(ValueError):
        smoother.update([0.5, 0.5])


def test_reset():
    smoother = MarkovSmoother()

    smoother.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    smoother.reset()

    assert smoother.raw_switches == 0
    assert smoother.gate70_switches == 0
    assert smoother.markov_switches == 0
