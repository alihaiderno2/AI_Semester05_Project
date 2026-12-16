import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const WS_URL = "ws://localhost:8000/ws/telemetry";

// Readable class labels for 6-class smoothed_probs array (adjust order if backend differs)
const STATE_LABELS = [
  "Focused",
  "Head Turned",
  "Drowsy",
  "Distracted",
  "Looking Away",
  "Other",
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

// Lighting for depth
const ambientLight = new THREE.AmbientLight(0xffffff, 0.75);
scene.add(ambientLight);
const dirLight = new THREE.DirectionalLight(0x93c5fd, 1.15);
dirLight.position.set(2, 3, 4);
scene.add(dirLight);

// Mouse orbit & zoom controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.1;
controls.maxDistance = 5.5;
controls.target.set(0, 0, 0);

// Ground reference grid
const grid = new THREE.GridHelper(5, 24, 0x1e293b, 0x0f172a);
grid.position.y = -0.95;
scene.add(grid);

// --- 2. 3D Face Landmarks Group, Points & Direction Arrow ---
const faceGroup = new THREE.Group();
scene.add(faceGroup);

const initialCount = 468;
const positions = new Float32Array(initialCount * 3);
for (let i = 0; i < initialCount; i++) {
  const angle = (i / initialCount) * Math.PI * 2;
  positions[i * 3] = Math.cos(angle) * 0.4;
  positions[i * 3 + 1] = Math.sin(angle) * 0.5;
  positions[i * 3 + 2] = 0;
}

const geometry = new THREE.BufferGeometry();
geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));

const pointsMaterial = new THREE.PointsMaterial({
  color: 0x38bdf8,
  size: 0.042,
});

const facePoints = new THREE.Points(geometry, pointsMaterial);
faceGroup.add(facePoints);

const dir = new THREE.Vector3(0, 0, 1);
const origin = new THREE.Vector3(0, 0, 0);
const headArrow = new THREE.ArrowHelper(dir, origin, 0.68, 0x38bdf8, 0.15, 0.09);
faceGroup.add(headArrow);

const targetRotation = new THREE.Euler(0, 0, 0, "YXZ");
let resetCameraRequested = false;
let isLiveFace = false;

// --- 3. Clean Professional HUD ---
const hud = document.createElement("div");
hud.style.cssText = `
  position: fixed;
  top: 16px;
  left: 16px;
  width: 275px;
  padding: 14px 16px;
  border-radius: 14px;
  background: rgba(10, 15, 26, 0.84);
  backdrop-filter: blur(10px);
  color: #f1f5f9;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
  line-height: 1.45;
  border: 1px solid rgba(148, 163, 184, 0.2);
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
  user-select: none;
`;
document.body.appendChild(hud);

function toPct(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return 0;
  return num > 1 ? Math.min(100, Math.max(0, num)) : Math.min(100, Math.max(0, num * 100));
}

function renderHud({
  dotColor = "#f59e0b",
  statusText = "Connecting...",
  stateText = "--",
  productivityText = "--",
  alertsText = "None",
  metaText = "--",
  probs = null,
}) {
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
            .map(([k, v]) => {
              const pct = toPct(v);
              const isTop = pct === maxPct && pct > 0;
              const barColor = isTop ? "#22c55e" : "#38bdf8";
              const labelWeight = isTop ? "600" : "400";
              const labelColor = isTop ? "#f8fafc" : "#cbd5e1";

              return `
                <div style="margin-bottom: 6px;">
                  <div style="display:flex; justify-content:space-between; font-size:12px; color:${labelColor}; font-weight:${labelWeight}; margin-bottom:2px;">
                    <span>${k}</span>
                    <span>${pct.toFixed(0)}%</span>
                  </div>
                  <div style="height:5px; border-radius:999px; background:rgba(148,163,184,0.16); overflow:hidden;">
                    <div style="width:${pct.toFixed(1)}%; height:100%; background:${barColor}; border-radius:999px;"></div>
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      `;
    }
  }

  hud.innerHTML = `
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;">
      <span style="font-weight:600; font-size:13px; letter-spacing:0.02em;">3D Digital Twin</span>
      <span style="display:inline-flex; align-items:center; gap:6px; font-size:11.5px; color:#cbd5e1;">
        <span style="width:8px; height:8px; border-radius:50%; background:${dotColor}; display:inline-block;"></span>
        ${statusText}
      </span>
    </div>
    <div style="display:grid; grid-template-columns: 1fr auto; row-gap:5px; column-gap:12px; font-size:12.5px;">
      <span style="color:#94a3b8;">State</span>
      <span style="font-weight:600;">${stateText}</span>

      <span style="color:#94a3b8;">Productivity</span>
      <span style="font-weight:600;">${productivityText}</span>

      <span style="color:#94a3b8;">Alerts</span>
      <span style="color:${alertsText === "None" ? "#cbd5e1" : "#fca5a5"}; font-weight:500;">${alertsText}</span>
    </div>
    ${probsHtml}
    <div style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.14); display:flex; justify-content:space-between; align-items:center; font-size:11.5px; color:#94a3b8;">
      <span>${metaText}</span>
      <span style="opacity:0.85;">[R] Reset</span>
    </div>
  `;
}

renderHud({ dotColor: "#f59e0b", statusText: "Connecting..." });

// --- 4. Helper: Extract & Update Landmarks ---
function updateLandmarks(landmarks3d) {
  if (!Array.isArray(landmarks3d) || landmarks3d.length === 0) return;

  const pts = landmarks3d.map((pt) =>
    Array.isArray(pt) ? { x: pt[0], y: pt[1], z: pt[2] ?? 0 } : pt
  );

  let cx = 0,
    cy = 0,
    cz = 0;
  for (const p of pts) {
    cx += p.x ?? 0;
    cy += p.y ?? 0;
    cz += p.z ?? 0;
  }
  cx /= pts.length;
  cy /= pts.length;
  cz /= pts.length;

  const nextPositions = new Float32Array(pts.length * 3);
  const scale = 0.25;

  for (let i = 0; i < pts.length; i++) {
    nextPositions[i * 3] = (pts[i].x - cx) * scale;
    nextPositions[i * 3 + 1] = -(pts[i].y - cy) * scale;
    nextPositions[i * 3 + 2] = -(pts[i].z - cz) * scale;
  }

  geometry.setAttribute("position", new THREE.BufferAttribute(nextPositions, 3));
  geometry.attributes.position.needsUpdate = true;
}

// --- 5. Helper: Apply Head Pose, Score & State Color ---
function applyTelemetry(data) {
  const fpsStr = data.fps ? `${Number(data.fps).toFixed(1)} FPS` : "-- FPS";
  const modelStr = data.model_used ?? "--";

  if (data.face_detected === false) {
    isLiveFace = false;
    pointsMaterial.color.setHex(0x64748b);
    headArrow.setColor(0x64748b);
    targetRotation.set(0, 0, 0, "YXZ");
    renderHud({
      dotColor: "#f59e0b",
      statusText: "No Face",
      stateText: "No Face Detected",
      productivityText: "--",
      alertsText: "None",
      metaText: `${modelStr} · ${fpsStr}`,
      probs: data.smoothed_probs ?? null,
    });
    return;
  }

  isLiveFace = true;
  if (data.landmarks_3d) {
    updateLandmarks(data.landmarks_3d);
  }

  const euler = data.head_euler_deg;
  if (euler) {
    const pitch = THREE.MathUtils.degToRad(euler.pitch ?? euler.x ?? 0);
    const yaw = THREE.MathUtils.degToRad(euler.yaw ?? euler.y ?? 0);
    const roll = THREE.MathUtils.degToRad(euler.roll ?? euler.z ?? 0);
    targetRotation.set(pitch * 0.75, yaw * 0.75, -roll * 0.75, "YXZ");
  }

  const rawScore = Number(data.productivity_score ?? 0);
  const pct = rawScore > 1 ? rawScore : rawScore * 100;
  const normalizedScore = rawScore > 1 ? rawScore / 100 : rawScore;
  const label = String(data.state_label ?? "").toLowerCase();

  let hexColor = 0xf59e0b; // Amber
  if (
    label.includes("focus") ||
    label.includes("attentive") ||
    normalizedScore >= 0.65
  ) {
    hexColor = 0x22c55e; // Green
  } else if (
    label.includes("distract") ||
    label.includes("drowsy") ||
    normalizedScore < 0.35
  ) {
    hexColor = 0xef4444; // Red
  }

  pointsMaterial.color.setHex(hexColor);
  headArrow.setColor(hexColor);

  const alertsText =
    Array.isArray(data.active_alerts) && data.active_alerts.length > 0
      ? data.active_alerts.join(", ")
      : "None";

  renderHud({
    dotColor: "#22c55e",
    statusText: "Live",
    stateText: data.state_label ?? data.smoothed_state ?? "Active",
    productivityText: Number.isFinite(pct) ? `${pct.toFixed(1)}%` : "--",
    alertsText,
    metaText: `${modelStr} · ${fpsStr}`,
    probs: data.smoothed_probs ?? null,
  });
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

// --- 7. Keyboard Shortcuts, Render Loop & Resize ---
window.addEventListener("keydown", (e) => {
  if (e.key === "r" || e.key === "R") {
    resetCameraRequested = true;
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

  faceGroup.rotation.x = THREE.MathUtils.lerp(
    faceGroup.rotation.x,
    targetRotation.x,
    0.15
  );
  faceGroup.rotation.y = THREE.MathUtils.lerp(
    faceGroup.rotation.y,
    targetRotation.y,
    0.15
  );
  faceGroup.rotation.z = THREE.MathUtils.lerp(
    faceGroup.rotation.z,
    targetRotation.z,
    0.15
  );

  if (resetCameraRequested) {
    camera.position.lerp(defaultCameraPos, 0.12);
    controls.target.lerp(new THREE.Vector3(0, 0, 0), 0.12);
    if (camera.position.distanceTo(defaultCameraPos) < 0.01) {
      camera.position.copy(defaultCameraPos);
      controls.target.set(0, 0, 0);
      resetCameraRequested = false;
    }
  }

  controls.update();
  renderer.render(scene, camera);
}
animate();