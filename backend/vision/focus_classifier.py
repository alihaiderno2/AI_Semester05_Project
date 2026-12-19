"""Modular dual classifier supporting Random Forest and XGBoost baseline models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import joblib
import numpy as np

ModelType = Literal["rf", "xgb"]

MODEL_RELATIVE_PATHS: dict[ModelType, Path] = {
    "rf": Path("RandomForest") / "Random_forest_focus_model.pkl",
    "xgb": Path("XGBOOST") / "XGBoost_focus_model.pkl",
}


def normalize_landmarks(
    landmarks_478: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    """Zero-center 478x3 landmarks at nose tip (#4) and scale by inter-ocular distance."""
    coords = np.asarray(landmarks_478, dtype=np.float32)
    if coords.shape != (478, 3):
        raise ValueError(
            f"Expected landmarks shape (478, 3), got {coords.shape}"
        )

    centered = coords - coords[4]
    dist = float(np.linalg.norm(centered[33] - centered[263]))
    if dist > 1e-8:
        centered = centered / dist
    return centered.reshape(1, 1434)


class FocusClassifier:
    """Dual-model focus state classifier with lazy caching for RF and XGBoost."""

    def __init__(
        self,
        model_type: ModelType = "rf",
        repo_root: Path | None = None,
    ) -> None:
        self._repo_root = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self._cache: dict[ModelType, Any] = {}
        self._model_type: ModelType = model_type
        self.switch_model(model_type)

    @property
    def model_type(self) -> ModelType:
        """Return currently active model key ('rf' or 'xgb')."""
        return self._model_type

    def switch_model(self, model_type: ModelType) -> None:
        """Switch active model ('rf' or 'xgb'), loading and caching lazily."""
        if model_type not in MODEL_RELATIVE_PATHS:
            raise ValueError(
                f"Unsupported model_type {model_type!r}; expected 'rf' or 'xgb'"
            )
        if model_type not in self._cache:
            model_path = self._repo_root / MODEL_RELATIVE_PATHS[model_type]
            if not model_path.is_file():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            self._cache[model_type] = joblib.load(model_path)
        self._model_type = model_type

    def predict(
        self,
        landmarks_478: np.ndarray | Sequence[Sequence[float]],
    ) -> tuple[int, list[float]]:
        """Normalize landmarks and return (raw_state, probs_5)."""
        features = normalize_landmarks(landmarks_478)
        model = self._cache[self._model_type]
        probs = model.predict_proba(features)[0]
        probs_5 = [float(p) for p in probs]
        raw_state = int(np.argmax(probs_5))
        return raw_state, probs_5

    def predict_frame(
        self,
        landmarks_478: np.ndarray | Sequence[Sequence[float]] | None,
    ) -> tuple[int, list[float]]:
        """Return 6-class (state, probs_6), handling None as 5 ('Not Present')."""
        if landmarks_478 is None:
            return 5, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        raw_state, probs_5 = self.predict(landmarks_478)
        return raw_state, [*probs_5, 0.0]
