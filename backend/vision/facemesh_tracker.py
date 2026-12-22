"""Lightweight MediaPipe FaceMesh tracker with solvePnP pose and EAR blink proxy."""

from __future__ import annotations

import mediapipe as mp
import numpy as np

from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
from backend.vision.face_tracker import FaceFrameResult, _IDENTITY_MATRIX_4X4
from backend.vision.pose_fallback import estimate_pose_solvepnp
from shared.schemas import HeadEulerDeg

LEFT_EYE_EAR_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)


def compute_ear(landmarks_478: np.ndarray, indices: tuple[int, ...]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmark indices."""
    p1, p2, p3, p4, p5, p6 = (landmarks_478[i, :2] for i in indices)
    horiz = float(np.linalg.norm(p1 - p4))
    if horiz <= 1e-8:
        return 0.0
    vert_a = float(np.linalg.norm(p2 - p6))
    vert_b = float(np.linalg.norm(p3 - p5))
    return (vert_a + vert_b) / (2.0 * horiz)


def ear_to_blink_score(
    ear: float,
    closed_ear: float = 0.16,
    open_ear: float = 0.30,
) -> float:
    """Map Eye Aspect Ratio smoothly into [0.0 (open), 1.0 (closed)]."""
    if ear <= closed_ear:
        return 1.0
    if ear >= open_ear:
        return 0.0
    return float((open_ear - ear) / (open_ear - closed_ear))


def _empty_blendshapes() -> dict[str, float]:
    return {key: 0.0 for key in ARKIT_BLENDSHAPE_KEYS}


class FaceMeshTracker:
    """Legacy mp.solutions.face_mesh wrapper emitting FaceFrameResult."""

    def __init__(self) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def __enter__(self) -> FaceMeshTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release MediaPipe FaceMesh resources."""
        if getattr(self, "_face_mesh", None) is not None:
            self._face_mesh.close()
            self._face_mesh = None

    def process_rgb(
        self, rgb_frame: np.ndarray, timestamp_ms: int = 0
    ) -> FaceFrameResult:
        """Process one RGB uint8 frame and return FaceFrameResult."""
        if self._face_mesh is None:
            raise RuntimeError("FaceMeshTracker is closed")

        h, w = rgb_frame.shape[:2]
        results = self._face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return FaceFrameResult(
                face_detected=False,
                landmarks_478=None,
                pose_matrix=list(_IDENTITY_MATRIX_4X4),
                head_euler_deg=HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0),
                blendshapes=_empty_blendshapes(),
            )

        raw_lms = results.multi_face_landmarks[0].landmark
        landmarks_478 = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_lms[:478]],
            dtype=np.float32,
        )

        pose_matrix, head_euler = estimate_pose_solvepnp(landmarks_478, w, h)

        left_ear = compute_ear(landmarks_478, LEFT_EYE_EAR_INDICES)
        right_ear = compute_ear(landmarks_478, RIGHT_EYE_EAR_INDICES)
        blendshapes = _empty_blendshapes()
        blendshapes["eyeBlinkLeft"] = round(ear_to_blink_score(left_ear), 4)
        blendshapes["eyeBlinkRight"] = round(ear_to_blink_score(right_ear), 4)

        return FaceFrameResult(
            face_detected=True,
            landmarks_478=landmarks_478,
            pose_matrix=pose_matrix,
            head_euler_deg=head_euler,
            blendshapes=blendshapes,
        )
