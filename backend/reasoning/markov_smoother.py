
"""
Six-state recursive Bayesian Markov smoother.

States:
0 = Focused
1 = Head Turned
2 = Looking Down
3 = Eyes Distracted
4 = Drowsy
5 = Not Present

The default transition matrix is an initial assumption.
Replace it if the team provides approved values.
"""

STATE_NAMES = {
    0: "Focused",
    1: "Head Turned",
    2: "Looking Down",
    3: "Eyes Distracted",
    4: "Drowsy",
    5: "Not Present",
}

LAPLACE_FLOOR = 0.01
GATE_THRESHOLD = 0.70

# Each row represents the probability of moving FROM one state
# TO each of the six states.
DEFAULT_TRANSITION_MATRIX = [
    [0.82, 0.05, 0.04, 0.04, 0.02, 0.03],
    [0.08, 0.78, 0.06, 0.04, 0.02, 0.02],
    [0.06, 0.05, 0.80, 0.04, 0.03, 0.02],
    [0.08, 0.04, 0.04, 0.78, 0.04, 0.02],
    [0.03, 0.02, 0.04, 0.06, 0.82, 0.03],
    [0.03, 0.02, 0.02, 0.02, 0.03, 0.88],
]


class MarkovSmoother:
    """Smooth six-state predictions using a recursive Bayesian filter."""

    def __init__(self, transition_matrix=None):
        self.transition_matrix = (
            transition_matrix
            if transition_matrix is not None
            else DEFAULT_TRANSITION_MATRIX
        )

        self._validate_transition_matrix()

        self.posterior = [1.0 / 6] * 6

        self.previous_raw_state = None
        self.previous_gate70_state = None
        self.previous_markov_state = None

        self.raw_switches = 0
        self.gate70_switches = 0
        self.markov_switches = 0

    def _validate_transition_matrix(self):
        matrix = self.transition_matrix

        if len(matrix) != 6 or any(len(row) != 6 for row in matrix):
            raise ValueError("Transition matrix must be 6x6.")

        for row in matrix:
            if any(value < 0 for value in row):
                raise ValueError("Transition probabilities cannot be negative.")

            if abs(sum(row) - 1.0) > 1e-6:
                raise ValueError("Each transition matrix row must sum to 1.")

    @staticmethod
    def _normalize(values):
        total = sum(values)

        if total <= 0:
            raise ValueError("Probability values must have a positive sum.")

        return [value / total for value in values]

    @staticmethod
    def _count_switch(previous_state, current_state):
        if previous_state is not None and previous_state != current_state:
            return 1
        return 0

    def update(self, probabilities):
        """
        Process one frame of model probabilities.

        Args:
            probabilities: Six non-negative class scores/probabilities.

        Returns:
            Dictionary containing raw, gate70 and Markov predictions.
        """

        if len(probabilities) != 6:
            raise ValueError("Exactly six state probabilities are required.")

        if any(value < 0 for value in probabilities):
            raise ValueError("Probabilities cannot be negative.")

        if sum(probabilities) <= 0:
            raise ValueError("At least one probability must be positive.")

        # Normalize incoming model probabilities.
        likelihoods = self._normalize(probabilities)

        # Raw prediction: direct model output.
        raw_state = max(range(6), key=lambda i: likelihoods[i])

        # 70% confidence gate.
        confidence = likelihoods[raw_state]

        if self.previous_gate70_state is None:
            gate70_state = raw_state
        elif confidence >= GATE_THRESHOLD:
            gate70_state = raw_state
        else:
            gate70_state = self.previous_gate70_state

        # Apply the 0.01 Laplace floor to observation likelihoods.
        floored_likelihoods = [
            max(value, LAPLACE_FLOOR)
            for value in likelihoods
        ]

        # Predict next state distribution:
        # predicted = previous posterior × transition matrix.
        predicted = [
            sum(
                self.posterior[i] * self.transition_matrix[i][j]
                for i in range(6)
            )
            for j in range(6)
        ]

        # Bayesian update:
        # posterior ∝ likelihood × predicted probability.
        unnormalized = [
            floored_likelihoods[i] * predicted[i]
            for i in range(6)
        ]

        self.posterior = self._normalize(unnormalized)

        markov_state = max(range(6), key=lambda i: self.posterior[i])

        # Track switches independently for all three methods.
        self.raw_switches += self._count_switch(
            self.previous_raw_state, raw_state
        )

        self.gate70_switches += self._count_switch(
            self.previous_gate70_state, gate70_state
        )

        self.markov_switches += self._count_switch(
            self.previous_markov_state, markov_state
        )

        # Save current states for the next frame.
        self.previous_raw_state = raw_state
        self.previous_gate70_state = gate70_state
        self.previous_markov_state = markov_state

        return {
            "raw_state": raw_state,
            "raw_label": STATE_NAMES[raw_state],
            "gate70_state": gate70_state,
            "gate70_label": STATE_NAMES[gate70_state],
            "markov_state": markov_state,
            "markov_label": STATE_NAMES[markov_state],
            "posterior": self.posterior.copy(),
            "raw_switches": self.raw_switches,
            "gate70_switches": self.gate70_switches,
            "markov_switches": self.markov_switches,
        }

    def reset(self):
        """Reset filter history and switch counters."""

        self.posterior = [1.0 / 6] * 6

        self.previous_raw_state = None
        self.previous_gate70_state = None
        self.previous_markov_state = None

        self.raw_switches = 0
        self.gate70_switches = 0
        self.markov_switches = 0
