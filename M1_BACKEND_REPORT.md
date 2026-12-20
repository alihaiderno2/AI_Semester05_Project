# Milestone 1 Backend & Vision Verification and Handoff Report

## 1. Milestone 1 Exit Gate Verdict

- **Verdict:** **PASS**
- **Branch:** `feat/backend-vision` (branched from `main`; nothing pushed to GitHub)
- **Commits (`main..feat/backend-vision`):**
  - `0a13ba5` — `feat(m1): add FaceMesh vs FaceLandmarker parity benchmark and solvePnP fallback`
  - `ffc1ce3` — `feat(m1): add MediaPipe FaceLandmarker 3D tracker and model bundle`
  - `fe333e6` — `feat(m1): add modular dual FocusClassifier supporting RF and XGBoost`
  - `9aa28d2` — `feat(m1): add validated synthetic WebSocket streamer for 3D frontend development`
  - `9b3edf6` — `feat(m1): add frozen Contract 1 and Contract 2 Pydantic schemas and reasoning protocols`
  - `d097cae` — `chore(m1): add constraints.txt and pin FastAPI backend dependencies`

---

## 2. Dependency & Constraint Audit

- **`pip check`:** `No broken requirements found.`

### Locked Day 0 Core Stack (`constraints.txt` & `requirements.txt`)

| Package | Version |
| :--- | :--- |
| `numpy` | `1.26.4` |
| `protobuf` | `4.25.8` |
| `mediapipe` | `0.10.18` |
| `scikit-learn` | `1.7.2` |
| `xgboost` | `3.2.0` |
| `opencv-python` | `4.11.0.86` |
| `joblib` | `1.5.3` |
| `pandas` | `2.3.3` |

### Milestone 1 Backend & Testing Additions (`requirements.txt`)

| Package | Version |
| :--- | :--- |
| `fastapi` | `0.162.5` |
| `uvicorn[standard]` | `0.54.0` |
| `websockets` | `16.1.1` |
| `pydantic` | `2.14.4` |
| `pytest` | `9.2.0` |
| `httpx` | `0.29.0` |

---

## 3. Deliverables Inventory

| File | Status | Purpose |
| :--- | :--- | :--- |
| `constraints.txt` | Added | Pins Day 0 runtime versions to block NumPy 2.x / Protobuf 5.x upgrades |
| `requirements.txt` | Modified | Appends pinned Milestone 1 FastAPI, Uvicorn, WebSockets, Pydantic, Pytest, HTTPX |
| `shared/__init__.py` | Added | Re-exports frozen Contract 1 & 2 schemas and reasoning protocols |
| `shared/schemas.py` | Added | Frozen `TelemetryPayload`, `SessionReport`, `StateSmootherProtocol`, `FOLRuleEngineProtocol` |
| `shared/test_schemas.py` | Added | 7 unit tests for schema round-trips and validation errors |
| `backend/__init__.py` | Added | Backend package marker |
| `backend/mock_stream.py` | Added | Standalone ~18 Hz synthetic WebSocket streamer (`GET /health`, `WS /ws/telemetry`) |
| `backend/tests/__init__.py` | Added | Backend tests package marker |
| `backend/tests/test_mock_stream.py` | Added | 2 tests validating `/health` and 5 consecutive WS frames via `TestClient` |
| `backend/vision/__init__.py` | Added | Exports `FocusClassifier` and `normalize_landmarks` |
| `backend/vision/focus_classifier.py` | Added | Path-safe dual RF + XGBoost classifier with lazy caching and 6-class `predict_frame` |
| `backend/tests/test_focus_classifier.py` | Added | 6 tests for zero-warning loading, invariance, and `run_v1.py` parity |
| `backend/vision/models/face_landmarker.task` | Added | Pre-trained Google MediaPipe FaceLandmarker float16 bundle (`3,758,596` bytes) |
| `backend/vision/face_tracker.py` | Added | MediaPipe `FaceLandmarker` (`VIDEO` mode), column-major `pose_matrix`, Euler & 52 blendshapes |
| `backend/tests/test_face_tracker.py` | Added | 2 tests for Euler recovery, blank-frame `Not Present`, and monotonic timestamps |
| `backend/vision/pose_fallback.py` | Added | 6-point `cv2.solvePnP` fallback emitting column-major `pose_matrix` + `HeadEulerDeg` |
| `backend/tests/test_pose_fallback.py` | Added | 2 tests for frontal pose recovery and input shape validation |
| `backend/vision/test_parity.py` | Added | CLI benchmark comparing legacy `FaceMesh` vs. `FaceLandmarker` |

Protected Day 0 files (`RandomForest/`, `XGBOOST/`, `run_v1.py`, `verify_before_day1.py`) are completely untouched.

---

## 4. Verbatim Test Results

### `.\.venv\Scripts\python.exe verify_before_day1.py`

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
W0000 00:00:1797676453.309757   21572 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
W0000 00:00:1797676453.359743   22244 inference_feedback_manager.cc:114] Feedback manager requires a model with a single signature inference. Disabling support for feedback tensors.
[PASS] Python version: 3.10.11
[PASS] Import cv2: 4.11.0
[PASS] Import mediapipe: 0.10.18
[PASS] Import joblib: 1.5.3
[PASS] Import sklearn: 1.7.2
[PASS] Import xgboost: 3.2.0
[PASS] Import numpy: 1.26.4
[PASS] Import pandas: 2.3.3
[PASS] Import matplotlib: 3.10.8
[PASS] Random Forest loaded cleanly (Random_forest_focus_model.pkl); dummy pred=4, proba shape=(1, 5)
[PASS] XGBoost loaded cleanly (XGBoost_focus_model.pkl); dummy pred=4, proba shape=(1, 5)
[PASS] MediaPipe legacy mp.solutions.face_mesh.FaceMesh(refine_landmarks=True) initialized
[PASS] MediaPipe Tasks FaceLandmarker is importable (Week-1 ready)
[WARN] Webcam unavailable (cv2.VideoCapture(0) did not open)

PRE-FLIGHT CHECK PASSED: All required Day 0 checks succeeded.
```

### `.\.venv\Scripts\python.exe run_v1.py --smoke-test` & `--model xgb --smoke-test`

```text
[PASS] Smoke test succeeded for model=rf (Random_forest_focus_model.pkl)
       Normalized shape : (1, 1434)
       Predicted state  : Focused (prob=0.3800, gated=False)
       JSON report bytes: 288
[PASS] Smoke test succeeded for model=xgb (XGBoost_focus_model.pkl)
       Normalized shape : (1, 1434)
       Predicted state  : Drowsy (prob=0.8907, gated=True)
       JSON report bytes: 287
```

### `.\.venv\Scripts\python.exe -m pytest shared/ backend/tests/ -v`

```text
============================= test session starts =============================
platform win32 -- Python 3.10.11, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\User\Desktop\AI_Project_Semester05\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\User\Desktop\AI_Project_Semester05
plugins: anyio-4.16.0, platformdirs-4.12.4
collecting ... collected 19 items

shared/test_schemas.py::test_telemetry_payload_json_roundtrip PASSED     [  5%]
shared/test_schemas.py::test_session_report_json_roundtrip PASSED        [ 10%]
shared/test_schemas.py::test_telemetry_rejects_wrong_pose_matrix_length PASSED [ 15%]
shared/test_schemas.py::test_telemetry_rejects_wrong_smoothed_probs_length PASSED [ 21%]
shared/test_schemas.py::test_telemetry_rejects_invalid_raw_state PASSED  [ 26%]
shared/test_schemas.py::test_telemetry_rejects_invalid_model_used PASSED [ 31%]
shared/test_schemas.py::test_telemetry_rejects_invalid_landmark_point_length PASSED [ 36%]
backend/tests/test_face_tracker.py::test_matrix_to_euler_deg_recovers_known_angles PASSED [ 42%]
backend/tests/test_face_tracker.py::test_face_tracker_blank_frame_and_monotonic_timestamps PASSED [ 47%]
backend/tests/test_focus_classifier.py::test_models_load_without_inconsistent_version_warning PASSED [ 52%]
backend/tests/test_focus_classifier.py::test_normalize_landmarks_shape_and_invariance PASSED [ 57%]
backend/tests/test_focus_classifier.py::test_normalize_landmarks_zero_input_safe_and_rejects_bad_shape PASSED [ 63%]
backend/tests/test_focus_classifier.py::test_classifier_matches_run_v1_outputs[rf] PASSED [ 68%]
backend/tests/test_focus_classifier.py::test_classifier_matches_run_v1_outputs[xgb] PASSED [ 73%]
backend/tests/test_focus_classifier.py::test_predict_frame_handles_none_and_present PASSED [ 78%]
backend/tests/test_mock_stream.py::test_health_endpoint PASSED           [ 84%]
backend/tests/test_mock_stream.py::test_websocket_telemetry_stream_5_frames PASSED [ 89%]
backend/tests/test_pose_fallback.py::test_estimate_pose_solvepnp_frontal_projection PASSED [ 94%]
backend/tests/test_pose_fallback.py::test_estimate_pose_solvepnp_rejects_bad_shape PASSED [100%]

======================= 19 passed, 2 warnings in 9.35s ========================
```

---

## 5. Landmark Parity Verdict & M2 Architectural Pivot

### Initial Calm-Clip Baseline (`recorded_videos/Drowsy_1772695315.avi`, 200 frames)

| Metric | Value |
| :--- | :--- |
| Total / Dual-Detected Frames | `200 / 200` |
| RF Label Agreement | **`100.0%`** (mean abs prob diff `0.0239`) |
| XGBoost Label Agreement | **`100.0%`** (mean abs prob diff `0.00209`) |
| Mean Normalized Landmark L2 Diff | `0.04341` |
| Mean Normalized Z-Axis Abs Diff | `0.01354` |
| Avg `FaceMesh` CPU Latency | `18.05 ms` |
| Avg `FaceLandmarker` CPU Latency | `50.79 ms` |
| **Calm-Clip Verdict** | **`SINGLE_PASS_OK`** |

### Authoritative Full 60-Second Multi-State Benchmark (`evaluation/demo_clip.mp4`)

Measured across all 6 behavioral states (`backend/vision/parity_report.json`):

| Metric | Value |
| :--- | :--- |
| Total / Dual-Detected Frames | `916 / 897` |
| RF Label Agreement | **`74.92%`** (mean abs prob diff `0.09021`) |
| XGBoost Label Agreement | **`39.46%`** (mean abs prob diff `0.17256`) |
| Mean Normalized Landmark L2 Diff | `0.04376` |
| Mean Normalized Z-Axis Abs Diff | `0.02138` |
| Avg `FaceMesh` CPU Latency | `12.69 ms` |
| Avg `FaceLandmarker` CPU Latency | `36.21 ms` (~2.9× slower) |
| **Authoritative Verdict** | **`USE_SOLVEPNP_FALLBACK`** |

- **Milestone 2 Architectural Pivot:** Because `FaceLandmarker`'s Z-coordinate drift across dynamic head poses dropped RF/XGBoost parity to `74.92%` / `39.46%`, `backend/main.py` defaults to **`FaceMesh` + `cv2.solvePnP` + EAR blink proxy** (restoring exact `.pkl` parity and ~2.9× faster CPU throughput at `12.69 ms/frame`), while retaining `--tracker landmarker` as an optional CLI flag.
- **M2 Latency Budget:** Target **15 FPS** streaming in Milestone 2 (`backend/main.py`) to leave CPU headroom for classifiers, Markov/FOL reasoning, JSON serialization, and Chrome WebGL on 8 GB RAM laptops.
- **Evaluation Clip Note:** The initial `evaluation/demo_clip.mp4` only contained `19` frames (~1.2 s) without a face, which is shorter than the `5.0s` `R3_USER_ABSENT_PAUSE` threshold. A clean re-record of the final 10-second `Not Present` window is recommended for Member 3's full evaluation run.

---

## 6. Teammate Handoff Instructions

### Member 2 (Frontend — 3D Digital Twin)

Start the synthetic telemetry stream from the repo root:

```powershell
.\.venv\Scripts\python.exe -m backend.mock_stream --port 8000
```

- Connect Three.js to `ws://localhost:8000/ws/telemetry`.
- `pose_matrix` is a 16-float **column-major** 4×4 matrix (`THREE.Matrix4().fromArray(data.pose_matrix)`). Extract the rotation quaternion (`_targetQuat.setFromRotationMatrix(_poseMatrix)`) rather than applying translation columns `[12..14]`.

### Member 3 (Reasoning & Evaluation)

Implement against the frozen protocols in `shared/schemas.py`:

```python
@runtime_checkable
class StateSmootherProtocol(Protocol):
    """Plug-in interface for Member 3's Bayesian Markov State Smoother."""

    def update(
        self, raw_probs: list[float] | None, face_detected: bool
    ) -> tuple[int, list[float]]:
        """Return (smoothed_state, smoothed_probs[6])."""
        ...

    def get_flicker_stats(self) -> FlickerComparison:
        """Return state-switch counts across raw, 70% gate, and Markov smoother."""
        ...

    def reset(self) -> None:
        """Reset smoother state for a new session."""
        ...


@runtime_checkable
class FOLRuleEngineProtocol(Protocol):
    """Plug-in interface for Member 3's First-Order Logic Rule Engine."""

    def evaluate(
        self,
        smoothed_state: int,
        blendshapes: dict[str, float],
        dt: float,
        session_elapsed_sec: float,
        rolling_5min_focus_pct: float,
    ) -> tuple[list[str], bool]:
        """Return (active_alerts, pause_timer)."""
        ...

    def get_triggered_events(self) -> list[FOLAlertEvent]:
        """Return all FOL alert events triggered in the current session."""
        ...

    def reset(self) -> None:
        """Reset rule engine state for a new session."""
        ...
```

- Reminder: commit `shared/mock_session_report.json` and `evaluation/demo_clip.mp4` + `evaluation/ground_truth.json` for Milestone 1/2 integration.

---

## 7. User Sign-Off Commands

```powershell
# 1. Push Milestone 1 backend branch
git push -u origin feat/backend-vision

# 2. (Optional) Push patched frontend branch if ready
git push origin feat/frontend-3d

# 3. Merge approved Milestone 1 branches into main and verify
git checkout main
git merge --no-ff feat/backend-vision -m "Merge feat/backend-vision: Milestone 1 backend & vision"
.\.venv\Scripts\python.exe verify_before_day1.py
```
