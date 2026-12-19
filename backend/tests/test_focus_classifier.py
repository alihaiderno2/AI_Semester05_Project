"""Unit tests for backend.vision.focus_classifier."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from backend.vision.focus_classifier import FocusClassifier, normalize_landmarks
from run_v1 import normalize_landmarks as run_v1_normalize


def _make_synthetic_landmarks(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    pts = rng.normal(loc=0.5, scale=0.05, size=(478, 3))
    pts[4] = np.array([0.5, 0.5, 0.0])
    pts[33] = np.array([0.4, 0.4, 0.0])
    pts[263] = np.array([0.6, 0.4, 0.0])
    return pts


def test_models_load_without_inconsistent_version_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = FocusClassifier("rf")
        clf.switch_model("xgb")
    inconsistent = [
        w for w in caught if w.category.__name__ == "InconsistentVersionWarning"
    ]
    assert inconsistent == []


def test_normalize_landmarks_shape_and_invariance() -> None:
    pts = _make_synthetic_landmarks(seed=7)
    base = normalize_landmarks(pts)
    assert base.shape == (1, 1434)
    assert base.dtype == np.float32

    translated = normalize_landmarks(pts + np.array([10.0, -5.0, 3.0]))
    assert np.allclose(base, translated, atol=1e-5)

    scaled = normalize_landmarks(pts * 2.5)
    assert np.allclose(base, scaled, atol=1e-5)


def test_normalize_landmarks_zero_input_safe_and_rejects_bad_shape() -> None:
    zeros = np.zeros((478, 3), dtype=np.float32)
    out = normalize_landmarks(zeros)
    assert out.shape == (1, 1434)
    assert np.all(np.isfinite(out))
    assert np.all(out == 0.0)

    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((468, 3)))


@pytest.mark.parametrize("model_type", ["rf", "xgb"])
def test_classifier_matches_run_v1_outputs(model_type: str) -> None:
    pts = _make_synthetic_landmarks(seed=42)
    clf = FocusClassifier(model_type)  # type: ignore[arg-type]

    state, probs_5 = clf.predict(pts)
    v1_features = run_v1_normalize(pts.flatten())
    assert v1_features is not None

    model = clf._cache[model_type]  # noqa: SLF001
    v1_probs = [float(p) for p in model.predict_proba(v1_features)[0]]
    v1_state = int(np.argmax(v1_probs))

    assert state == v1_state
    assert np.allclose(probs_5, v1_probs, atol=1e-5)


def test_predict_frame_handles_none_and_present() -> None:
    clf = FocusClassifier("rf")
    state_none, probs_none = clf.predict_frame(None)
    assert state_none == 5
    assert probs_none == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    pts = _make_synthetic_landmarks(seed=42)
    state_face, probs_face = clf.predict_frame(pts)
    assert 0 <= state_face <= 4
    assert len(probs_face) == 6
    assert probs_face[5] == 0.0
    assert abs(sum(probs_face) - 1.0) < 1e-5
