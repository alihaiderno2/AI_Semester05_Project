"""OpenCV solvePnP 6-point head-pose fallback for Three.js Matrix4 alignment."""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.face_tracker import _IDENTITY_MATRIX_4X4, matrix_to_euler_deg
from shared.schemas import HeadEulerDeg

# MediaPipe 478-landmark indices: nose tip, chin, left/right eye outer, left/right mouth
_PNP_LANDMARK_INDICES: tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Canonical 3D face model aligned with OpenCV camera coordinates (+X right, +Y down, -Z toward camera)
_CANONICAL_3D_MODEL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],        # Nose tip (#1)
        [0.0, 330.0, -65.0],    # Chin (#152)
        [-225.0, -170.0, -135.0],  # Left eye outer corner (#33)
        [225.0, -170.0, -135.0],   # Right eye outer corner (#263)
        [-150.0, 150.0, -125.0],   # Left mouth corner (#61)
        [150.0, 150.0, -125.0],    # Right mouth corner (#291)
    ],
    dtype=np.float64,
)


def estimate_pose_solvepnp(
    landmarks_478: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[list[float], HeadEulerDeg]:
    """Estimate 4x4 column-major pose matrix and Euler angles via cv2.solvePnP."""
    coords = np.asarray(landmarks_478, dtype=np.float64)
    if coords.shape != (478, 3):
        raise ValueError(f"Expected landmarks shape (478, 3), got {coords.shape}")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"frame_width and frame_height must be positive, got ({frame_width}, {frame_height})"
        )

    image_points = np.array(
        [
            [coords[idx, 0] * frame_width, coords[idx, 1] * frame_height]
            for idx in _PNP_LANDMARK_INDICES
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(image_points)):
        return list(_IDENTITY_MATRIX_4X4), HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0)

    focal_length = float(frame_width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, frame_width / 2.0],
            [0.0, focal_length, frame_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        _CANONICAL_3D_MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        return list(_IDENTITY_MATRIX_4X4), HeadEulerDeg(yaw=0.0, pitch=0.0, roll=0.0)

    rot_3x3, _ = cv2.Rodrigues(rvec)
    mat_4x4 = np.eye(4, dtype=np.float64)
    mat_4x4[:3, :3] = rot_3x3
    mat_4x4[:3, 3] = tvec.reshape(3)

    head_euler = matrix_to_euler_deg(mat_4x4)
    # Transpose row-major 4x4 matrix to column-major for Three.js Matrix4.fromArray().
    pose_matrix = [float(v) for v in mat_4x4.T.flatten().tolist()]
    return pose_matrix, head_euler
