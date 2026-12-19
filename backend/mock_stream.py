"""Standalone synthetic WebSocket telemetry streamer for 3D frontend development."""

from __future__ import annotations

import argparse
import asyncio
import math
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from shared.schemas import CLASS_LABELS, HeadEulerDeg, TelemetryPayload

ARKIT_BLENDSHAPE_KEYS: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

STREAM_FPS: float = 18.0


def _build_face_template() -> np.ndarray:
    """Create a deterministic 478x3 face-shaped landmark template centered at #4."""
    pts = np.zeros((478, 3), dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(478):
        # Distribute points across an ellipsoidal facial shell
        y = 1.0 - (i / 477.0) * 2.0
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        x = math.cos(theta) * radius * 0.72
        z = abs(math.sin(theta)) * radius * 0.45

        # Subtle depth sculpting for eye sockets, nose bridge, and mouth region
        if 0.15 < y < 0.45 and 0.15 < abs(x) < 0.45:
            z -= 0.08
        if abs(x) < 0.12 and -0.15 < y < 0.25:
            z += 0.16
        if -0.55 < y < -0.25 and abs(x) < 0.28:
            z += 0.05

        pts[i] = [x, y * 0.95, z]

    # Pin landmark #4 (nose tip) at the origin
    nose_offset = pts[4].copy()
    pts -= nose_offset
    pts[4] = np.array([0.0, 0.0, 0.0])
    return pts


_BASE_FACE_TEMPLATE = _build_face_template()


def _rotation_matrix_3x3(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Compute 3x3 rotation matrix R = Ry(yaw) @ Rx(pitch) @ Rz(roll)."""
    ry = math.radians(yaw_deg)
    rx = math.radians(pitch_deg)
    rz = math.radians(roll_deg)

    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    cz, sz = math.cos(rz), math.sin(rz)

    mat_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mat_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    mat_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mat_y @ mat_x @ mat_z


def euler_to_column_major_matrix4(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> list[float]:
    """Convert Euler angles (deg) to a 16-float column-major 4x4 homogeneous matrix."""
    rot = _rotation_matrix_3x3(yaw_deg, pitch_deg, roll_deg)
    return [
        float(rot[0, 0]), float(rot[1, 0]), float(rot[2, 0]), 0.0,
        float(rot[0, 1]), float(rot[1, 1]), float(rot[2, 1]), 0.0,
        float(rot[0, 2]), float(rot[1, 2]), float(rot[2, 2]), 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def generate_synthetic_frame(elapsed_sec: float, fps: float = STREAM_FPS) -> TelemetryPayload:
    """Generate one validated synthetic TelemetryPayload frame."""
    state_idx = int((elapsed_sec // 4.0) % 6)
    face_detected = state_idx != 5

    yaw = 25.0 * math.sin(elapsed_sec * 0.8)
    pitch = 18.0 * math.sin(elapsed_sec * 0.5 + 0.7)
    roll = 8.0 * math.sin(elapsed_sec * 0.4 + 1.4)

    pose_matrix = euler_to_column_major_matrix4(yaw, pitch, roll)

    blendshapes = {key: 0.0 for key in ARKIT_BLENDSHAPE_KEYS}
    blink_phase = elapsed_sec % 3.5
    blink_val = (
        math.sin(math.pi * blink_phase / 0.22) * 0.90
        if blink_phase < 0.22
        else 0.0
    )
    if state_idx == 4:
        blink_val = max(blink_val, 0.65)
    blendshapes["eyeBlinkLeft"] = round(blink_val, 4)
    blendshapes["eyeBlinkRight"] = round(blink_val, 4)

    if state_idx == 2:
        blendshapes["eyeLookDownLeft"] = 0.78
        blendshapes["eyeLookDownRight"] = 0.78

    jaw_base = 0.14 if state_idx == 4 else 0.03
    blendshapes["jawOpen"] = round(
        jaw_base + 0.04 * (0.5 + 0.5 * math.sin(elapsed_sec * 1.2)),
        4,
    )

    probs = [0.03] * 6
    probs[state_idx] = 0.85

    rot = _rotation_matrix_3x3(yaw * 0.5, pitch * 0.5, roll * 0.5)
    rotated_pts = (_BASE_FACE_TEMPLATE @ rot.T).tolist()
    landmarks_3d = [[round(c, 5) for c in pt] for pt in rotated_pts]

    active_alerts = ["R1_SUSTAINED_DROWSINESS"] if state_idx == 4 else []
    productivity_score = round(82.0 + 10.0 * math.cos(elapsed_sec * 0.15), 2)

    return TelemetryPayload.model_validate(
        {
            "timestamp": time.time(),
            "model_used": "rf",
            "face_detected": face_detected,
            "raw_state": state_idx,
            "smoothed_state": state_idx,
            "state_label": CLASS_LABELS[state_idx],
            "smoothed_probs": probs,
            "pose_matrix": pose_matrix,
            "head_euler_deg": HeadEulerDeg(
                yaw=round(yaw, 3),
                pitch=round(pitch, 3),
                roll=round(roll, 3),
            ),
            "blendshapes": blendshapes,
            "landmarks_3d": landmarks_3d,
            "active_alerts": active_alerts,
            "productivity_score": productivity_score,
            "fps": round(fps, 2),
        }
    )


app = FastAPI(title="AI Productivity Tracker - Mock Telemetry Stream")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "mode": "mock_stream"}


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    """Stream synthetic TelemetryPayload JSON frames at STREAM_FPS."""
    await websocket.accept()
    start_t = time.monotonic()
    interval = 1.0 / max(1.0, STREAM_FPS)
    try:
        while True:
            elapsed = time.monotonic() - start_t
            payload = generate_synthetic_frame(elapsed, fps=STREAM_FPS)
            await websocket.send_text(payload.model_dump_json())
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        return


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic WebSocket telemetry streamer.")
    parser.add_argument("--fps", type=float, default=18.0, help="Target stream FPS (default: 18.0)")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    STREAM_FPS = args.fps
    uvicorn.run("backend.mock_stream:app", host="0.0.0.0", port=args.port, reload=False)
