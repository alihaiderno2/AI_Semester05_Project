import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
HEAD
import faceTopology from "./face_topology.json";

import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js"; fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)

const WS_URL = "ws://localhost:8000/ws/telemetry";
const API_BASE = "http://localhost:8000";
const AVATAR_URL = "/avatar.glb";

const STATE_LABELS = [
  "Focused",
  "Head Turned",
  "Looking Down",
  "Eyes Distracted",
  "Drowsy",
  "Not Present",
];

const STATE_COLORS = {
  0: 0x22c55e,
  1: 0xf59e0b,
  2: 0xf59e0b,
  3: 0xf59e0b,
  4: 0xef4444,
  5: 0x64748b,
};

const STATE_BAR_COLORS = [
  "#22c55e",
  "#f59e0b",
  "#f59e0b",
  "#f59e0b",
  "#ef4444",
  "#64748b",
];

// --- 1. Three.js Scene, Camera & Renderer ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070b12);
scene.fog = new THREE.FogExp2(0x070b12, 0.075);

const camera = new THREE.PerspectiveCamera(
  48,
  window.innerWidth / window.innerHeight,
  0.01,
  100
);
const defaultCameraPos = new THREE.Vector3(0, 0.08, 2.35);
camera.position.copy(defaultCameraPos);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: "high-performance",
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
document.body.style.margin = "0";
document.body.style.overflow = "hidden";
document.body.appendChild(renderer.domElement);

const ambientLight = new THREE.AmbientLight(0xffffff, 0.75);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0x93c5fd, 1.15);
dirLight.position.set(2, 3, 4);
scene.add(dirLight);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.1;
controls.maxDistance = 5.5;
controls.target.set(0, 0, 0);

const grid = new THREE.GridHelper(5, 24, 0x1e293b, 0x0f172a);
grid.position.y = -0.95;
scene.add(grid);

// --- 2. 3D Face Landmarks Group, Avatar, Points & Direction Arrow ---
const faceGroup = new THREE.Group();
scene.add(faceGroup);

const avatarAnchor = new THREE.Group();
faceGroup.add(avatarAnchor);

let avatarLoaded = false;
const gltfLoader = new GLTFLoader();
gltfLoader.load(
  AVATAR_URL,
  (gltf) => {
    const model = gltf.scene;
    const box = new THREE.Box3().setFromObject(model);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z) || 1;
    const targetScale = 0.95 / maxDim;
    model.scale.setScalar(targetScale);
    model.position.set(
      -center.x * targetScale,
      -center.y * targetScale,
      -center.z * targetScale
    );

    avatarAnchor.clear();
    avatarAnchor.add(model);
    avatarLoaded = true;
  },
  undefined,
  () => {
    avatarLoaded = false;
  }
);

const LANDMARK_COUNT = 478;
const landmarkPositions = new Float32Array(LANDMARK_COUNT * 3);
for (let i = 0; i < LANDMARK_COUNT; i++) {
  const angle = (i / LANDMARK_COUNT) * Math.PI * 2;
  landmarkPositions[i * 3] = Math.cos(angle) * 0.4;
  landmarkPositions[i * 3 + 1] = Math.sin(angle) * 0.5;
  landmarkPositions[i * 3 + 2] = 0;
}

const geometry = new THREE.BufferGeometry();
const positionAttr = new THREE.BufferAttribute(landmarkPositions, 3);
geometry.setAttribute("position", positionAttr);

<<<<<<< HEAD
// 1. Soft translucent wireframe tesselation sharing positionAttr
const tesselationGeometry = new THREE.BufferGeometry();
tesselationGeometry.setAttribute("position", positionAttr);
tesselationGeometry.setIndex(faceTopology.tesselation.flat());
const tesselationMaterial = new THREE.LineBasicMaterial({
  color: 0x38bdf8,
  transparent: true,
  opacity: 0.22,
});
const faceTesselation = new THREE.LineSegments(tesselationGeometry, tesselationMaterial);
faceGroup.add(faceTesselation);

// 2. Brighter facial feature outlines (contours + irises) sharing positionAttr
const contourGeometry = new THREE.BufferGeometry();
contourGeometry.setAttribute("position", positionAttr);
contourGeometry.setIndex([
  ...faceTopology.contours.flat(),
  ...faceTopology.irises.flat(),
]);
const contourMaterial = new THREE.LineBasicMaterial({
  color: 0x22c55e,
  transparent: true,
  opacity: 0.85,
});
const faceContours = new THREE.LineSegments(contourGeometry, contourMaterial);
faceGroup.add(faceContours);

const STATE_BAR_COLORS = [
  "#22c55e", // 0: Focused
  "#f59e0b", // 1: Head Turned
  "#f59e0b", // 2: Looking Down
  "#f59e0b", // 3: Eyes Distracted
  "#ef4444", // 4: Drowsy
  "#64748b", // 5: Not Present
];

=======
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)
function createCircleSpriteTexture() {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const center = size / 2;
    const grad = ctx.createRadialGradient(center, center, 2, center, center, center - 2);
    grad.addColorStop(0, "rgba(255, 255, 255, 1.0)");
    grad.addColorStop(0.75, "rgba(255, 255, 255, 0.95)");
    grad.addColorStop(1, "rgba(255, 255, 255, 0.0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(center, center, center - 2, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

const pointsMaterial = new THREE.PointsMaterial({
  color: 0x38bdf8,
  size: 0.028,
  map: createCircleSpriteTexture(),
  transparent: true,
  alphaTest: 0.25,
  depthWrite: false,
});

const facePoints = new THREE.Points(geometry, pointsMaterial);
faceGroup.add(facePoints);

// Gaze arrow originates near eye/nose bridge center and points +Z out the FRONT
const dir = new THREE.Vector3(0, 0, 1);
const origin = new THREE.Vector3(0, 0, 0);
const headArrow = new THREE.ArrowHelper(dir, origin, 0.62, 0x38bdf8, 0.14, 0.08);
headArrow.position.set(0, 0.08, 0.12);
faceGroup.add(headArrow);

const _originTarget = new THREE.Vector3(0, 0, 0);
const _poseMatrix = new THREE.Matrix4();
const _targetQuat = new THREE.Quaternion();
const _fallbackEuler = new THREE.Euler(0, 0, 0, "YXZ");

let resetCameraRequested = false;
let isLiveFace = false;
let lastProductivityPct = null;

// --- Controls & Session State ---
let selectedModel = "rf";
let modelSyncStatus = "local";
let calibrateStatus = "Idle";
let calibrationCount = 0;
let calibrateFlashTimer = null;
let isCalibrating = false;
let isSwitchingModel = false;
let showSummaryPanel = true;
let backendSummary = null;
let lastReportPath = "";

const sessionStats = {
  startedAt: Date.now(),
  samples: 0,
  focusedSamples: 0,
  productivitySum: 0,
  alertsCount: 0,
  lastAlertKey: "",
};

let hudState = {
  dotColor: "#f59e0b",
  statusText: "Connecting...",
  stateText: "--",
  productivityText: "--",
  alertsText: "None",
  metaText: "--",
  probs: null,
};

// --- 3. Static-DOM HUD (Buttons never recreated on frame updates) ---
const hud = document.createElement("div");
hud.style.cssText = `
  position: fixed;
  top: 16px;
  left: 16px;
  z-index: 30;
  width: 300px;
  max-height: calc(100vh - 32px);
  overflow-y: auto;
  padding: 14px 16px;
  border-radius: 14px;
  background: rgba(10, 15, 26, 0.86);
  backdrop-filter: blur(10px);
  color: #f1f5f9;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
  line-height: 1.45;
  border: 1px solid rgba(148, 163, 184, 0.2);
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
  user-select: none;
  pointer-events: auto;
`;
hud.innerHTML = `
  <div id="hud-header" style="display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;"></div>
  <div id="hud-metrics" style="display:grid; grid-template-columns: 1fr auto; row-gap:5px; column-gap:12px; font-size:12.5px;"></div>
  <div style="display:flex; gap:8px; margin-top:11px;">
    <button id="btn-calibrate" type="button" style="flex:1; padding:7px 9px; border-radius:8px; border:1px solid rgba(56,189,248,0.4); background:rgba(56,189,248,0.16); color:#e0f2fe; font-size:12px; font-weight:600; cursor:pointer; pointer-events:auto;">Calibrate</button>
    <button id="btn-model-toggle" type="button" style="flex:1; padding:7px 9px; border-radius:8px; border:1px solid rgba(148,163,184,0.35); background:rgba(30,41,59,0.85); color:#f8fafc; font-size:12px; font-weight:600; cursor:pointer; pointer-events:auto;">Switch: XGB</button>
  </div>
  <div id="hud-sync-row" style="margin-top:5px; font-size:11px; color:#94a3b8; display:flex; justify-content:space-between;"></div>
  <div id="hud-probs"></div>
  <div id="hud-summary"></div>
  <div id="hud-footer" style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.14); display:flex; justify-content:space-between; align-items:center; font-size:11.5px; color:#94a3b8;"></div>
`;
document.body.appendChild(hud);

const hudHeaderEl = hud.querySelector("#hud-header");
const hudMetricsEl = hud.querySelector("#hud-metrics");
const btnCalibrate = hud.querySelector("#btn-calibrate");
const btnModelToggle = hud.querySelector("#btn-model-toggle");
const hudSyncRowEl = hud.querySelector("#hud-sync-row");
const hudProbsEl = hud.querySelector("#hud-probs");
const hudSummaryEl = hud.querySelector("#hud-summary");
const hudFooterEl = hud.querySelector("#hud-footer");

function toPct(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return 0;
  return num > 1 ? Math.min(100, Math.max(0, num)) : Math.min(100, Math.max(0, num * 100));
}

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function sendWsAction(payload) {
  if (typeof socket !== "undefined" && socket && socket.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify(payload));
    } catch {
      // Ignore transient socket send failures
    }
  }
}

async function syncHealthState() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) return;
    const data = await res.json();
    if (data?.model === "rf" || data?.model === "xgb") {
      selectedModel = data.model;
      modelSyncStatus = "API";
    }
    if (Number.isFinite(Number(data?.calibration_count))) {
      calibrationCount = Number(data.calibration_count);
    }
    if (typeof data?.calibrated === "boolean" && !calibrateFlashTimer) {
      calibrateStatus = data.calibrated
        ? calibrationCount > 0
          ? `Calibrated #${calibrationCount} (API)`
          : "Calibrated (API)"
        : "Uncalibrated";
    }
    renderHud();
  } catch {
    // Keep local state if backend is not reachable yet
  }
}

async function fetchSessionSummary() {
  try {
    const res = await fetch(`${API_BASE}/session/report`);
    if (res.ok) {
      backendSummary = await res.json();
      renderHud();
      return;
    }
  } catch {
    // Fallback to live session stats
  }
  renderHud();
}

async function handleCalibrate() {
  if (isCalibrating) return;
  isCalibrating = true;
  calibrateStatus = "Calibrating...";
  renderHud();

  let apiOk = false;
  try {
    const res = await fetch(`${API_BASE}/calibrate`, { method: "POST" });
    apiOk = res.ok;
    if (res.ok) {
      const data = await res.json().catch(() => ({}));
      calibrationCount = Number.isFinite(Number(data?.calibration_count))
        ? Number(data.calibration_count)
        : calibrationCount + 1;
      calibrateStatus = `Calibrated #${calibrationCount} (API) · Just now`;
    }
  } catch {
    apiOk = false;
  } finally {
    sendWsAction({ action: "calibrate" });
    if (!apiOk) {
      calibrationCount += 1;
      calibrateStatus = `Calibrated #${calibrationCount} (local) · Just now`;
    }

    sessionStats.startedAt = Date.now();
    sessionStats.samples = 0;
    sessionStats.focusedSamples = 0;
    sessionStats.productivitySum = 0;
    sessionStats.alertsCount = 0;
    sessionStats.lastAlertKey = "";
    backendSummary = null;
    lastReportPath = "";
    lastProductivityPct = null;

    clearTimeout(calibrateFlashTimer);
    calibrateFlashTimer = setTimeout(() => {
      calibrateFlashTimer = null;
      calibrateStatus = apiOk
        ? `Calibrated #${calibrationCount} (API)`
        : `Calibrated #${calibrationCount} (local)`;
      renderHud();
    }, 2200);

    isCalibrating = false;
    renderHud({ alertsText: "None" });
  }
}

async function handleToggleModel() {
  if (isSwitchingModel) return;
  isSwitchingModel = true;
  const nextModel = selectedModel === "rf" ? "xgb" : "rf";
  renderHud();

  let confirmedModel = nextModel;
  let apiOk = false;

  try {
    const res = await fetch(`${API_BASE}/model`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: nextModel }),
    });
    if (res.ok) {
      apiOk = true;
      const data = await res.json().catch(() => ({}));
      if (data?.model_used === "rf" || data?.model_used === "xgb") {
        confirmedModel = data.model_used;
      }
    }
  } catch {
    apiOk = false;
  } finally {
    sendWsAction({ action: "switch_model", model: nextModel });
    selectedModel = confirmedModel;
    modelSyncStatus = apiOk ? "API" : "local";
    isSwitchingModel = false;
    renderHud();
    if (apiOk) {
      await syncHealthState();
    }
  }
}

async function handleStopSession() {
  try {
    const res = await fetch(`${API_BASE}/session/stop`, { method: "POST" });
    if (res.ok) {
      lastReportPath = res.headers.get("X-Report-Path") || "";
      backendSummary = await res.json();
      calibrateStatus = "Stopped & Saved";
      renderHud();
      return;
    }
  } catch {
    // Fallback if offline
  }
  calibrateStatus = "Stopped (local)";
  renderHud();
}

async function handleResetSession() {
  try {
    await fetch(`${API_BASE}/session/reset`, { method: "POST" });
  } catch {
    // Local reset fallback
  }

  sessionStats.startedAt = Date.now();
  sessionStats.samples = 0;
  sessionStats.focusedSamples = 0;
  sessionStats.productivitySum = 0;
  sessionStats.alertsCount = 0;
  sessionStats.lastAlertKey = "";
  backendSummary = null;
  lastReportPath = "";
  calibrateStatus = "Reset";
  renderHud();
}

function renderHud(partial = null) {
  if (partial && typeof partial === "object") {
    hudState = { ...hudState, ...partial };
  }

  const {
    dotColor,
    statusText,
    stateText,
    productivityText,
    alertsText,
    metaText,
    probs,
  } = hudState;

  const activeModelLabel = selectedModel === "xgb" ? "XGBoost (XGB)" : "Random Forest (RF)";

  hudHeaderEl.innerHTML = `
    <span style="font-weight:600; font-size:13px; letter-spacing:0.02em;">3D Digital Twin</span>
    <span style="display:inline-flex; align-items:center; gap:6px; font-size:11.5px; color:#cbd5e1;">
      <span style="width:8px; height:8px; border-radius:50%; background:${dotColor}; display:inline-block;"></span>
      ${statusText}
    </span>
  `;

  hudMetricsEl.innerHTML = `
    <span style="color:#94a3b8;">State</span>
    <span style="font-weight:600;">${stateText}</span>

    <span style="color:#94a3b8;">Productivity</span>
    <span style="font-weight:600;">${productivityText}</span>

    <span style="color:#94a3b8;">Alerts</span>
    <span style="color:${alertsText === "None" ? "#cbd5e1" : "#fca5a5"}; font-weight:500;">${alertsText}</span>

    <span style="color:#94a3b8;">Model</span>
    <span style="font-weight:600; color:#7dd3fc;">${activeModelLabel}</span>
  `;

  btnCalibrate.disabled = isCalibrating;
  btnCalibrate.textContent = isCalibrating ? "Calibrating..." : "Calibrate";

  btnModelToggle.disabled = isSwitchingModel;
  btnModelToggle.textContent = `Switch: ${selectedModel === "rf" ? "XGB" : "RF"}`;

  const calibColor = calibrateFlashTimer ? "#4ade80" : "#94a3b8";
  hudSyncRowEl.innerHTML = `
    <span style="color:${calibColor}; font-weight:${calibrateFlashTimer ? "600" : "400"};">${calibrateStatus}</span>
    <span>Mode: ${modelSyncStatus}</span>
  `;

  let probsHtml = "";
  if (probs && (Array.isArray(probs) || typeof probs === "object")) {
    const entries = Array.isArray(probs)
      ? probs
          .map((v, idx) => [STATE_LABELS[idx] ?? `State ${idx}`, v])
          .filter(([, v]) => Number.isFinite(Number(v)))
      : Object.entries(probs).filter(([, v]) => Number.isFinite(Number(v)));

    if (entries.length > 0) {
      let maxPct = -1;
      for (const [, v] of entries) {
        const p = toPct(v);
        if (p > maxPct) maxPct = p;
      }

      probsHtml = `
        <div style="margin-top: 10px; padding-top: 10px; border-top: 1px solid rgba(148,163,184,0.14);">
          <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-bottom: 6px;">
            Smoothed Probs
          </div>
          ${entries
            .map(([k, v], idx) => {
              const pct = toPct(v);
              const isTop = pct === maxPct && pct > 0;
              const barColor = STATE_BAR_COLORS[idx] ?? "#38bdf8";
              const barOpacity = isTop ? "1" : "0.45";
              const labelWeight = isTop ? "600" : "400";
              const labelColor = isTop ? "#f8fafc" : "#cbd5e1";

              return `
                <div style="margin-bottom: 6px;">
                  <div style="display:flex; justify-content:space-between; font-size:12px; color:${labelColor}; font-weight:${labelWeight}; margin-bottom:2px;">
                    <span>${k}</span>
                    <span>${pct.toFixed(0)}%</span>
                  </div>
                  <div style="height:5px; border-radius:999px; background:rgba(148,163,184,0.16); overflow:hidden;">
                    <div style="width:${pct.toFixed(1)}%; height:100%; background:${barColor}; opacity:${barOpacity}; border-radius:999px;"></div>
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      `;
    }
  }
  hudProbsEl.innerHTML = probsHtml;

  const elapsedStr = formatDuration(Date.now() - sessionStats.startedAt);
  const avgProd =
    sessionStats.samples > 0
      ? `${(sessionStats.productivitySum / sessionStats.samples).toFixed(1)}%`
      : "--";
  const focusPct =
    sessionStats.samples > 0
      ? `${((sessionStats.focusedSamples / sessionStats.samples) * 100).toFixed(0)}%`
      : "--";

  const summarySource = backendSummary && typeof backendSummary === "object" ? backendSummary : null;
  const summaryDuration =
    summarySource?.duration ??
    (typeof summarySource?.duration_sec === "number"
      ? formatDuration(summarySource.duration_sec * 1000)
      : elapsedStr);
  const summaryAvgProd =
    summarySource?.avg_productivity !== undefined
      ? `${toPct(summarySource.avg_productivity).toFixed(1)}%`
      : avgProd;
  const summaryFocus =
    summarySource?.focus_ratio !== undefined
      ? `${toPct(summarySource.focus_ratio).toFixed(0)}%`
      : focusPct;
  const summaryAlerts = summarySource?.alerts_count ?? sessionStats.alertsCount;

<<<<<<< HEAD
      <span style="color:#94a3b8;">Alerts</span>
      <span style="color:${alertsText === "None" ? "#cbd5e1" : "#fca5a5"}; font-weight:500;">${alertsText}</span>
    </div>
    ${probsHtml}
    <div style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.14); display:flex; justify-content:space-between; align-items:center; font-size:11.5px; color:#94a3b8;">
      <span>${metaText}</span>
      <span style="opacity:0.85;">[C] Calibrate · [R] Reset</span>
    </div>
=======
  hudSummaryEl.innerHTML = showSummaryPanel
    ? `
      <div style="margin-top:10px; padding-top:10px; border-top:1px solid rgba(148,163,184,0.14);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <span style="font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:#94a3b8;">
            Session Summary ${summarySource ? "(API)" : "(Live)"}
          </span>
          <div style="display:flex; gap:5px;">
            <button id="btn-refresh-summary" type="button" style="background:rgba(148,163,184,0.14); color:#e2e8f0; border:1px solid rgba(148,163,184,0.22); border-radius:6px; padding:2px 7px; font-size:10.5px; cursor:pointer;">
              Sync
            </button>
            <button id="btn-stop-session" type="button" style="background:rgba(239,68,68,0.16); color:#fecaca; border:1px solid rgba(239,68,68,0.32); border-radius:6px; padding:2px 7px; font-size:10.5px; cursor:pointer;">
              Stop
            </button>
            <button id="btn-reset-session" type="button" style="background:rgba(148,163,184,0.14); color:#e2e8f0; border:1px solid rgba(148,163,184,0.22); border-radius:6px; padding:2px 7px; font-size:10.5px; cursor:pointer;">
              Reset
            </button>
          </div>
        </div>
        <div style="display:grid; grid-template-columns: 1fr auto; row-gap:4px; column-gap:10px; font-size:12px;">
          <span style="color:#94a3b8;">Duration</span>
          <span style="font-weight:600;">${summaryDuration}</span>
          <span style="color:#94a3b8;">Avg Productivity</span>
          <span style="font-weight:600;">${summaryAvgProd}</span>
          <span style="color:#94a3b8;">Focused Time</span>
          <span style="font-weight:600;">${summaryFocus}</span>
          <span style="color:#94a3b8;">Alerts Triggered</span>
          <span style="font-weight:600;">${summaryAlerts}</span>
        </div>
        ${
          lastReportPath
            ? `<div style="margin-top:5px; font-size:10.5px; color:#86efac; word-break:break-all;">Report: ${lastReportPath}</div>`
            : ""
        }
      </div>
    `
    : "";

  hudFooterEl.innerHTML = `
    <span>${metaText}</span>
    <span style="display:flex; gap:8px;">
      <button id="btn-toggle-summary" type="button" style="background:none; border:none; color:#94a3b8; font-size:11px; padding:0; cursor:pointer; text-decoration:underline;">
        ${showSummaryPanel ? "Hide Summary" : "Summary"}
      </button>
      <span style="opacity:0.85;">[R] Reset</span>
    </span>
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)
  `;
}

btnCalibrate.onclick = () => handleCalibrate();
btnModelToggle.onclick = () => handleToggleModel();

hudSummaryEl.addEventListener("click", (e) => {
  const target = e.target instanceof Element ? e.target : null;
  const btn = target?.closest("button");
  if (!btn) return;
  if (btn.id === "btn-refresh-summary") fetchSessionSummary();
  else if (btn.id === "btn-stop-session") handleStopSession();
  else if (btn.id === "btn-reset-session") handleResetSession();
});

hudFooterEl.addEventListener("click", (e) => {
  const target = e.target instanceof Element ? e.target : null;
  const btn = target?.closest("button");
  if (btn?.id === "btn-toggle-summary") {
    showSummaryPanel = !showSummaryPanel;
    renderHud();
  }
});

renderHud();
syncHealthState();

// --- 4. Helper: Extract & Update Landmarks (Out-of-frame safe) ---
function updateLandmarks(landmarks3d) {
  if (!Array.isArray(landmarks3d) || landmarks3d.length !== LANDMARK_COUNT) return;

  let cx = 0;
  let cy = 0;
  let cz = 0;
  let validCount = 0;

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const pt = landmarks3d[i];
    if (!pt) continue;
    const x = Number(Array.isArray(pt) ? pt[0] : pt.x);
    const y = Number(Array.isArray(pt) ? pt[1] : pt.y);
    const z = Number(Array.isArray(pt) ? pt[2] : pt.z);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    cx += x;
    cy += y;
    cz += z;
    validCount += 1;
  }

  if (validCount === 0) return;

  cx /= validCount;
  cy /= validCount;
  cz /= validCount;

  const arr = positionAttr.array;
  const scale = 0.55;
<<<<<<< HEAD
  // Auto-detect MediaPipe (-Z nose, +Y down) vs Three.js (+Z nose, +Y up)
  const nosePt = landmarks3d[4];
  const noseZ = Array.isArray(nosePt) ? nosePt[2] : nosePt.z;
  const flipYZ = noseZ < cz;
  const ySign = flipYZ ? -1 : 1;
  const zSign = flipYZ ? -1 : 1;

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const pt = landmarks3d[i];
    const x = Array.isArray(pt) ? pt[0] : pt.x;
    const y = Array.isArray(pt) ? pt[1] : pt.y;
    const z = Array.isArray(pt) ? pt[2] : pt.z;
    arr[i * 3] = (x - cx) * scale;
    arr[i * 3 + 1] = (y - cy) * scale * ySign;
    arr[i * 3 + 2] = (z - cz) * scale * zSign;
=======
  let lastValidX = 0;
  let lastValidY = 0;
  let lastValidZ = 0;

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const pt = landmarks3d[i];
    const x = Number(Array.isArray(pt) ? pt[0] : pt?.x);
    const y = Number(Array.isArray(pt) ? pt[1] : pt?.y);
    const z = Number(Array.isArray(pt) ? pt[2] : pt?.z);

    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      lastValidX = (x - cx) * scale;
      lastValidY = -(y - cy) * scale;
      lastValidZ = -(z - cz) * scale;
    }

    arr[i * 3] = lastValidX;
    arr[i * 3 + 1] = lastValidY;
    arr[i * 3 + 2] = lastValidZ;
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)
  }

  positionAttr.needsUpdate = true;

  // Anchor gaze arrow cleanly between the eyes (#33 and #263) pointing +Z
  const eyeLx = arr[33 * 3];
  const eyeLy = arr[33 * 3 + 1];
  const eyeLz = arr[33 * 3 + 2];
  const eyeRx = arr[263 * 3];
  const eyeRy = arr[263 * 3 + 1];
  const eyeRz = arr[263 * 3 + 2];
  headArrow.position.set(
    (eyeLx + eyeRx) * 0.5,
    (eyeLy + eyeRy) * 0.5,
    Math.max(eyeLz, eyeRz) + 0.08
  );
}

// --- 5. Helper: Apply Head Pose, Score & State Color ---
function applyTelemetry(data) {
  if (!data || typeof data !== "object") return;

  try {
    if (
      modelSyncStatus === "API" &&
      (data.model_used === "rf" || data.model_used === "xgb")
    ) {
      selectedModel = data.model_used;
    }

    const fpsStr = Number.isFinite(Number(data.fps))
      ? `${Number(data.fps).toFixed(1)} FPS`
      : "-- FPS";
    const modelStr =
      modelSyncStatus === "local"
        ? selectedModel.toUpperCase()
        : (data.model_used ?? selectedModel.toUpperCase());
    const rawSmoothed = Number(data.smoothed_state);
    const stateIdx =
      data.face_detected === false
        ? 5
        : Number.isInteger(rawSmoothed) && rawSmoothed >= 0 && rawSmoothed <= 5
          ? rawSmoothed
          : 5;
    const safeProbs =
      Array.isArray(data.smoothed_probs) && data.smoothed_probs.length === 6
        ? data.smoothed_probs
        : null;

    if (data.face_detected === false || stateIdx === 5) {
      isLiveFace = false;
      pointsMaterial.color.setHex(STATE_COLORS[5]);
      headArrow.setColor(STATE_COLORS[5]);
      _targetQuat.identity();

      const pausedProd =
        lastProductivityPct !== null
          ? `<span style="color:#64748b">${lastProductivityPct.toFixed(1)}% (paused)</span>`
          : "--";

      renderHud({
        dotColor: "#f59e0b",
        statusText: "No Face",
        stateText: data.state_label ?? STATE_LABELS[5],
        productivityText: pausedProd,
        alertsText: "None",
        metaText: `${modelStr} · ${fpsStr}`,
        probs: safeProbs,
      });
      return;
    }

    isLiveFace = true;
    if (Array.isArray(data.landmarks_3d) && data.landmarks_3d.length === LANDMARK_COUNT) {
      updateLandmarks(data.landmarks_3d);
    }

    if (
      Array.isArray(data.pose_matrix) &&
      data.pose_matrix.length === 16 &&
      data.pose_matrix.every(Number.isFinite)
    ) {
      _poseMatrix.fromArray(data.pose_matrix);
      _targetQuat.setFromRotationMatrix(_poseMatrix);
    } else if (data.head_euler_deg && typeof data.head_euler_deg === "object") {
      const euler = data.head_euler_deg;
      const pitch = THREE.MathUtils.degToRad(Number(euler.pitch ?? euler.x ?? 0) || 0);
      const yaw = THREE.MathUtils.degToRad(Number(euler.yaw ?? euler.y ?? 0) || 0);
      const roll = THREE.MathUtils.degToRad(Number(euler.roll ?? euler.z ?? 0) || 0);
      _fallbackEuler.set(pitch * 0.75, yaw * 0.75, -roll * 0.75, "YXZ");
      _targetQuat.setFromEuler(_fallbackEuler);
    }

    const rawScore = Number(data.productivity_score ?? 0);
    const pct = rawScore > 1 ? rawScore : rawScore * 100;
    if (Number.isFinite(pct)) {
      lastProductivityPct = pct;
      sessionStats.samples += 1;
      sessionStats.productivitySum += pct;
      if (stateIdx === 0) sessionStats.focusedSamples += 1;
    }

    const hexColor = STATE_COLORS[stateIdx] ?? 0xf59e0b;
    pointsMaterial.color.setHex(hexColor);
    headArrow.setColor(hexColor);

    const activeAlerts = Array.isArray(data.active_alerts) ? data.active_alerts : [];
    const alertsText = activeAlerts.length > 0 ? activeAlerts.join(", ") : "None";
    const alertKey = activeAlerts.join("|");
    if (alertKey && alertKey !== sessionStats.lastAlertKey) {
      sessionStats.alertsCount += 1;
    }
    sessionStats.lastAlertKey = alertKey;

<<<<<<< HEAD
  if (data.face_detected === false || stateIdx === 5) {
    isLiveFace = false;
    pointsMaterial.color.setHex(STATE_COLORS[5]);
    tesselationMaterial.color.setHex(STATE_COLORS[5]);
    contourMaterial.color.setHex(STATE_COLORS[5]);
    tesselationMaterial.opacity = 0.1;
    contourMaterial.opacity = 0.25;
    headArrow.setColor(STATE_COLORS[5]);
    _targetQuat.identity();
    const pausedProd =
      lastProductivityPct !== null
        ? `<span style="color:#64748b">${lastProductivityPct.toFixed(1)}% (paused)</span>`
        : "--";
=======
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)
    renderHud({
      dotColor: "#22c55e",
      statusText: "Live",
      stateText: data.state_label ?? STATE_LABELS[stateIdx] ?? "Unknown",
      productivityText: Number.isFinite(pct) ? `${pct.toFixed(1)}%` : "--",
      alertsText,
      metaText: `${modelStr} · ${fpsStr}`,
      probs: safeProbs,
    });
  } catch {
    // Prevent out-of-frame/malformed telemetry from triggering console errors
  }
<<<<<<< HEAD

  isLiveFace = true;
  if (
    data.face_detected !== false &&
    Array.isArray(data.landmarks_3d) &&
    data.landmarks_3d.length === LANDMARK_COUNT
  ) {
    updateLandmarks(data.landmarks_3d);
  }

  if (
    Array.isArray(data.pose_matrix) &&
    data.pose_matrix.length === 16 &&
    data.pose_matrix.every(Number.isFinite)
  ) {
    _poseMatrix.fromArray(data.pose_matrix);
    // Convert OpenCV camera basis (+Y down, +Z forward) to Three.js (+Y up, +Z toward camera)
    // via S * R * S where S = diag(1, -1, -1) for live solvePnP/FaceTracker matrices.
    const el = _poseMatrix.elements;
    el[1] = -el[1];
    el[2] = -el[2];
    el[4] = -el[4];
    el[8] = -el[8];
    _targetQuat.setFromRotationMatrix(_poseMatrix);
  } else if (data.head_euler_deg && typeof data.head_euler_deg === "object") {
    const euler = data.head_euler_deg;
    const pitch = THREE.MathUtils.degToRad(Number(euler.pitch ?? euler.x ?? 0) || 0);
    const yaw = THREE.MathUtils.degToRad(Number(euler.yaw ?? euler.y ?? 0) || 0);
    const roll = THREE.MathUtils.degToRad(Number(euler.roll ?? euler.z ?? 0) || 0);
    _fallbackEuler.set(pitch * 0.75, yaw * 0.75, -roll * 0.75, "YXZ");
    _targetQuat.setFromEuler(_fallbackEuler);
  }

  const rawScore = Number(data.productivity_score ?? 0);
  const pct = rawScore > 1 ? rawScore : rawScore * 100;
  if (Number.isFinite(pct)) {
    lastProductivityPct = pct;
  }
  const hexColor = STATE_COLORS[stateIdx] ?? 0xf59e0b;

  pointsMaterial.color.setHex(hexColor);
  tesselationMaterial.color.setHex(hexColor);
  contourMaterial.color.setHex(hexColor);
  tesselationMaterial.opacity = 0.22;
  contourMaterial.opacity = 0.85;
  headArrow.setColor(hexColor);

  const alertsText =
    Array.isArray(data.active_alerts) && data.active_alerts.length > 0
      ? data.active_alerts.join(", ")
      : "None";

  renderHud({
    dotColor: "#22c55e",
    statusText: "Live",
    stateText: data.state_label ?? STATE_LABELS[stateIdx] ?? "Unknown",
    productivityText: Number.isFinite(pct) ? `${pct.toFixed(1)}%` : "--",
    alertsText,
    metaText: `${modelStr} · ${fpsStr}`,
    probs: safeProbs,
  });
=======
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)
}

// --- 6. WebSocket Connection with Auto-Reconnect ---
let socket = null;
let reconnectTimer = null;
let retryCount = 0;

function connectTelemetry() {
  socket = new WebSocket(WS_URL);

  socket.onopen = () => {
    retryCount = 0;
    renderHud({
      dotColor: "#22c55e",
      statusText: "Connected",
      stateText: "Waiting for frame...",
    });
    syncHealthState();
  };

  socket.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      applyTelemetry(data);
    } catch {
      // Ignore non-JSON frames
    }
  };

  socket.onclose = () => {
    isLiveFace = false;
    retryCount += 1;
    renderHud({
      dotColor: "#ef4444",
      statusText: `Reconnecting (#${retryCount})`,
      stateText: "Stream Offline",
    });
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connectTelemetry, 2000);
  };

  socket.onerror = () => {
    // Handled cleanly by onclose reconnect flow
  };
}

connectTelemetry();

window.addEventListener("error", (event) => {
  if (event?.message && /landmark|face|pose|webgl/i.test(event.message)) {
    event.preventDefault();
  }
});
window.addEventListener("unhandledrejection", (event) => {
  event.preventDefault();
});

// --- 7. Keyboard Shortcuts, Render Loop & Resize ---
window.addEventListener("keydown", (e) => {
  if (e.key === "r" || e.key === "R") {
    resetCameraRequested = true;
  } else if (e.key === "c" || e.key === "C") {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ action: "calibrate" }));
    }
  }
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);

  const elapsed = clock.getElapsedTime();
  faceGroup.position.y = isLiveFace ? Math.sin(elapsed * 2.2) * 0.015 : 0;
<<<<<<< HEAD

  // Keep faceGroup at identity rotation so 3D landmarks do not double-rotate;
  // slerp only the gaze arrow quaternion from pose_matrix.
  headArrow.quaternion.slerp(_targetQuat, 0.15);
=======
  faceGroup.quaternion.slerp(_targetQuat, 0.15);
  avatarAnchor.visible = avatarLoaded;
>>>>>>> fd35fd4 (feat(hud): static-DOM controls, calibration count flash, and session summary)

  if (resetCameraRequested) {
    camera.position.lerp(defaultCameraPos, 0.12);
    controls.target.lerp(_originTarget, 0.12);
    if (camera.position.distanceTo(defaultCameraPos) < 0.01) {
      camera.position.copy(defaultCameraPos);
      controls.target.copy(_originTarget);
      resetCameraRequested = false;
    }
  }

  controls.update();
  renderer.render(scene, camera);
}
animate();