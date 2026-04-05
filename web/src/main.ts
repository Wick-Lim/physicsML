import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ParticleRenderer } from "./renderer.js";
import { createSharedBuffer, getPositions, setNParticles } from "./bridge.js";

// --- Scene setup ---
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0a0f);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.001, 100);

scene.add(new THREE.AmbientLight(0xffffff, 0.4));
const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
dirLight.position.set(1, 2, 3);
scene.add(dirLight);

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// --- UI elements ---
const fpsEl = document.getElementById("fps")!;
const partEl = document.getElementById("particles")!;
const stepMsEl = document.getElementById("step-ms")!;

// --- Load model + config in parallel ---
const [modelResp, configResp] = await Promise.all([
  fetch("/gns_model.onnx"),
  fetch("/model_config.json"),
]);
if (!modelResp.ok) throw new Error(`Model fetch failed: ${modelResp.status}`);
if (!configResp.ok) throw new Error(`Config fetch failed: ${configResp.status}`);

const modelBytes = await modelResp.arrayBuffer();
const configText = await configResp.text();
const configJson = JSON.parse(configText);
// Re-encode as bytes for Rust (avoids a second JSON serialization round-trip)
const configBytes = new TextEncoder().encode(configText).buffer as ArrayBuffer;

// --- Simulation parameters from config ---
const dim: number = configJson.dim;
const bounds: [number, number][] = configJson.bounds; // [[lo, hi], ...]
const N = 50; // particles to simulate (model is particle-count-agnostic)

// --- Random initial positions within bounds (packed blob for fluid sims) ---
const initialPositions = new Float32Array(N * dim);
const cx = (bounds[0][0] + bounds[0][1]) / 2;
const cy = (bounds[1][0] + bounds[1][1]) / 2;
const spread = 0.15;
for (let i = 0; i < N; i++) {
  initialPositions[i * dim + 0] = cx + (Math.random() - 0.5) * spread;
  initialPositions[i * dim + 1] = cy + (Math.random() - 0.5) * spread;
  if (dim === 3) {
    const cz = (bounds[2][0] + bounds[2][1]) / 2;
    initialPositions[i * dim + 2] = cz + (Math.random() - 0.5) * spread;
  }
}
const particleTypes = new Uint32Array(N); // type 0 (synthetic training data)

// --- SharedArrayBuffer: always 3D for renderer ---
const sab = createSharedBuffer(N, 3);
setNParticles(sab, N);
const positions = getPositions(sab, N, 3);

// Camera: 비스듬히 내려다보는 각도 — z 방향 운동이 수직 이동으로 보임
if (dim === 2) {
  camera.position.set(0.5, 0.5, 1.8);
  camera.lookAt(0.5, 0.5, 0.5);
} else {
  camera.position.set(1.8, 1.4, 1.8);
  camera.lookAt(0.5, 0.5, 0.5);
}

// --- Three.js particle renderer ---
const particleRenderer = new ParticleRenderer(scene, N);

// --- OrbitControls (마우스로 회전/줌) ---
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0.5, 0.5, 0.5);
controls.update();

// --- Web Worker ---
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });

let stepPending = false;
let lastTime = performance.now();
let frameCount = 0;
let totalSteps = 0;

// Steps dispatched per animation frame — compensates for small dt
const STEPS_PER_FRAME = 10;
let pendingSteps = 0;

function animate(): void {
  requestAnimationFrame(animate);

  if (!stepPending) {
    stepPending = true;
    pendingSteps = STEPS_PER_FRAME;
    worker.postMessage({ type: "step" });
  }

  controls.update();
  particleRenderer.update(positions, N);
  renderer.render(scene, camera);

  frameCount++;
  const now = performance.now();
  if (now - lastTime >= 1000) {
    fpsEl.textContent = `FPS: ${frameCount}`;
    partEl.textContent = `Particles: ${N}  Steps: ${totalSteps}`;
    frameCount = 0;
    lastTime = now;
  }
}

const statusEl = document.getElementById("status")!;

worker.onmessage = (e: MessageEvent) => {
  const msg = e.data;
  if (msg.type === "ready") {
    statusEl.textContent = "Running";
    statusEl.style.color = "#4ade80";
    animate();
  } else if (msg.type === "step_done") {
    totalSteps++;
    stepMsEl.textContent = `Step: ${(msg.stepMs as number).toFixed(1)}ms`;
    pendingSteps--;
    if (pendingSteps > 0) {
      // Fire next step in the same frame burst
      worker.postMessage({ type: "step" });
    } else {
      stepPending = false;
    }
  } else if (msg.type === "error") {
    statusEl.textContent = `Error: ${msg.message}`;
    statusEl.style.color = "#f87171";
    console.error("Worker error:", msg.message);
  }
};

// Transfer large buffers so the worker owns them (zero-copy, no structuredClone)
worker.postMessage(
  {
    type: "init",
    modelBytes,
    configBytes,
    config: { initialPositions, particleTypes, dim },
    sab,
  },
  [modelBytes, configBytes],
);
