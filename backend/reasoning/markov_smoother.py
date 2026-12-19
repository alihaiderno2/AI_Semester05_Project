"""Six-state recursive Bayesian Markov smoother aligned with StateSmootherProtocol."""

from __future__ import annotations

import math
from typing import Sequence

from shared.schemas import CLASS_LABELS, FlickerComparison

STATE_NAMES = CLASS_LABELS

LAPLACE_FLOOR = 0.01
GATE_THRESHOLD = 0.70

# Each row represents P(next_state = j | current_state = i).
DEFAULT_TRANSITION_MATRIX: list[list[float]] = [
    [0.82, 0.05, 0.04, 0.04, 0.02, 0.03],
    [0.08, 0.78, 0.06, 0.04, 0.02, 0.02],
    [0.06, 0.05, 0.80, 0.04, 0.03, 0.02],
    [0.08, 0.04, 0.04, 0.78, 0.04, 0.02],
    [0.03, 0.02, 0.04, 0.06, 0.82, 0.03],
    [0.03, 0.02, 0.02, 0.02, 0.03, 0.88],
]


class MarkovSmoother:
    """Smooth six-state predictions using a recursive Bayesian filter."""

    def __init__(self, transition_matrix: list[list[float]] | None = None) -> None:
        self.transition_matrix = (
            transition_matrix
            if transition_matrix is not None
            else DEFAULT_TRANSITION_MATRIX
        )
        self._validate_transition_matrix()

        self.posterior: list[float] = [1.0 / 6.0] * 6
        self.previous_raw_state: int | None = None
        self.previous_gate70_state: int | None = None
        self.previous_markov_state: int | None = None

        self.raw_switches: int = 0
        self.gate70_switches: int = 0
        self.markov_switches: int = 0
        self._last_details: dict[str, object] = {}

    def _validate_transition_matrix(self) -> None:
        matrix = self.transition_matrix
        if len(matrix) != 6 or any(len(row) != 6 for row in matrix):
            raise ValueError("Transition matrix must be 6x6.")
        for row in matrix:
            if any(not math.isfinite(value) or value < 0.0 for value in row):
                raise ValueError("Transition probabilities must be finite and non-negative.")
            if abs(sum(row) - 1.0) > 1e-6:
                raise ValueError("Each transition matrix row must sum to 1.")

    @staticmethod
    def _normalize(values: Sequence[float]) -> list[float]:
        total = float(sum(values))
        if total <= 0.0 or not math.isfinite(total):
            raise ValueError("Probability values must have a positive finite sum.")
        return [float(value) / total for value in values]

    @staticmethod
    def _count_switch(previous_state: int | None, current_state: int) -> int:
        if previous_state is not None and previous_state != current_state:
            return 1
        return 0

    def update(
        self, raw_probs: list[float] | None, face_detected: bool
    ) -> tuple[int, list[float]]:
        """Process one frame and return (smoothed_state, smoothed_probs[6])."""
        if not face_detected or raw_probs is None:
            likelihoods = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        else:
            if len(raw_probs) == 5:
                probs_6 = [*raw_probs, 0.0]
            elif len(raw_probs) == 6:
                probs_6 = list(raw_probs)
            else:
                raise ValueError(
                    f"Expected 5 or 6 state probabilities, got {len(raw_probs)}."
                )

            if any(not math.isfinite(value) or value < 0.0 for value in probs_6):
                raise ValueError("Probabilities must be finite and non-negative.")

            likelihoods = self._normalize(probs_6)

        raw_state = max(range(6), key=lambda i: likelihoods[i])
        confidence = likelihoods[raw_state]

        if self.previous_gate70_state is None or confidence >= GATE_THRESHOLD:
            gate70_state = raw_state
        else:
            gate70_state = self.previous_gate70_state

        floored_likelihoods = [max(value, LAPLACE_FLOOR) for value in likelihoods]

        predicted = [
            sum(
                self.posterior[i] * self.transition_matrix[i][j]
                for i in range(6)
            )
            for j in range(6)
        ]

        unnormalized = [floored_likelihoods[i] * predicted[i] for i in range(6)]
        self.posterior = self._normalize(unnormalized)
        markov_state = max(range(6), key=lambda i: self.posterior[i])

        self.raw_switches += self._count_switch(self.previous_raw_state, raw_state)
        self.gate70_switches += self._count_switch(
            self.previous_gate70_state, gate70_state
        )
        self.markov_switches += self._count_switch(
            self.previous_markov_state, markov_state
        )

        self.previous_raw_state = raw_state
        self.previous_gate70_state = gate70_state
        self.previous_markov_state = markov_state

        probs_out = [float(p) for p in self.posterior]
        self._last_details = {
            "raw_state": raw_state,
            "raw_label": STATE_NAMES[raw_state],
            "gate70_state": gate70_state,
            "gate70_label": STATE_NAMES[gate70_state],
            "markov_state": markov_state,
            "markov_label": STATE_NAMES[markov_state],
            "posterior": probs_out.copy(),
            "raw_switches": self.raw_switches,
            "gate70_switches": self.gate70_switches,
            "markov_switches": self.markov_switches,
        }
        return int(markov_state), probs_out

    def get_flicker_stats(self) -> FlickerComparison:
        """Return state-switch counts across raw, 70% gate, and Markov smoother."""
        return FlickerComparison(
            raw_switches=self.raw_switches,
            gate70_switches=self.gate70_switches,
            markov_switches=self.markov_switches,
        )

    def get_last_details(self) -> dict[str, object]:
        """Optional debugging snapshot of the latest update."""
        return dict(self._last_details)

    def reset(self) -> None:
        """Reset filter history and switch counters."""
        self.posterior = [1.0 / 6.0] * 6
        self.previous_raw_state = None
        self.previous_gate70_state = None
        self.previous_markov_state = None
        self.raw_switches = 0
        self.gate70_switches = 0
        self.markov_switches = 0
        self._last_details = {}
