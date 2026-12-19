"""MediaPipe Tasks FaceLandmarker 3D tracker for landmarks, pose matrix, and blendshapes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from backend.mock_stream import ARKIT_BLENDSHAPE_KEYS
from shared.schemas import HeadEulerDeg

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

_IDENTITY_MATRIX_4X4: tuple[float, ...] = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


@dataclass
class FaceFrameResult:
    """Structured 3D facial tracking output for one video frame."""

    face_detected: bool
    landmarks_478: Optional[np.ndarray]
    pose_matrix: list[float]
    head_euler_deg: HeadEulerDeg
    blendshapes: dict[str, float]


def matrix_to_euler_deg(mat_4x4: np.ndarray) -> HeadEulerDeg:
    """Extract (yaw, pitch, roll) in degrees from a 4x4 row-major transform matrix."""
    mat = np.asarray(mat_4x4, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {mat.shape}")
    rot_3x3 = np.ascontiguousarray(mat[:3, :3], dtype=np.float64)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_3x3)
    pitch = float(np.clip(angles[0], -180.0, 180.0))
    yaw = float(np.clip(angles[1], -180.0, 180.0))
    roll = float(np.clip(angles[2], -180.0, 180.0))
    return HeadEulerDeg(yaw=yaw, pitch=pitch, roll=roll)


def _empty_blendshapes() -> dict[str, float]:
    return {key: 0.0 for key in ARKIT_BLENDSHAPE_KEYS}


class FaceTracker:
    """MediaPipe Tasks FaceLandmarker wrapper in VIDEO mode."""

    def __init__(self, model_path: Path | None = None) -> None:
        resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model bundle not found: {resolved_path}"
            )

        base_options = mp.tasks.BaseOptions(model_asset_buffer=resolved_path.read_bytes())
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms: int = -1

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release MediaPipe FaceLandmarker resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def process_rgb(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceFrameResult:
        """Run FaceLandmarker on an RGB uint8 frame with strictly monotonic timestamp."""
        if self._landmarker is None:
            raise RuntimeError("FaceTracker is closed")

        ts_ms = int(timestamp_ms)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        contiguous_rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return FaceFrameResult(
                face_detected=False,
                landmarks_478=None,
                pose_matrix=list(_IDENTITY_MATRIX_4X4),
                head_euler_deg=HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0),
                blendshapes=_empty_blendshapes(),
            )

        raw_lms = result.face_landmarks[0]
        landmarks_478 = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_lms[:478]],
            dtype=np.float32,
        )

        if result.facial_transformation_matrixes:
            mat_row_major = np.asarray(
                result.facial_transformation_matrixes[0], dtype=np.float64
            )
            head_euler = matrix_to_euler_deg(mat_row_major)
            # MediaPipe emits a row-major 4x4 matrix; transpose to column-major for Three.js Matrix4.fromArray().
            pose_matrix = [float(v) for v in mat_row_major.T.flatten().tolist()]
        else:
            head_euler = HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0)
            pose_matrix = list(_IDENTITY_MATRIX_4X4)

        # MediaPipe's bundle emits 52 categories including '_neutral' (omitting one ARKit key or
        # differing in '_neutral'); map into mock_stream.py's exact 52 ARKit keys (defaulting missing to 0.0).
        blendshapes = _empty_blendshapes()
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                name = getattr(category, "category_name", "")
                if name in blendshapes:
                    blendshapes[name] = float(category.score)

        return FaceFrameResult(
            face_detected=True,
            landmarks_478=landmarks_478,
            pose_matrix=pose_matrix,
            head_euler_deg=head_euler,
            blendshapes=blendshapes,
        )
