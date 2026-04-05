/**
 * Web Worker: feature 계산은 Rust WASM, ONNX 추론은 onnxruntime-web.
 *
 * Message protocol (host → worker):
 *   { type: "init", modelBytes: ArrayBuffer, configBytes: ArrayBuffer,
 *     config: { initialPositions: Float32Array, particleTypes: Uint32Array, dim: number },
 *     sab: SharedArrayBuffer }
 *   { type: "step" }
 *
 * Message protocol (worker → host):
 *   { type: "ready" }
 *   { type: "step_done", stepMs: number }
 *   { type: "error", message: string }
 */

import * as ort from "onnxruntime-web/wasm";
import init, { PhysicsEngine } from "./wasm/physics_infer.js";
import { markStepComplete, getPositions } from "./bridge.js";

// proxy worker 비활성화 (이미 Web Worker 안에서 실행 중)
ort.env.wasm.proxy = false;
// 멀티스레드 SIMD — scatter/matmul 병렬화
ort.env.wasm.numThreads = 4;

let engine: PhysicsEngine | null = null;
let ortSession: ort.InferenceSession | null = null;
let sab: SharedArrayBuffer | null = null;
let simDim = 3;
let debugStepCount = 0;

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;

  if (msg.type === "init") {
    try {
      await init();

      simDim = msg.config.dim ?? 3;

      // ort WASM 바이너리를 직접 pre-fetch → wasmPaths 설정 불필요
      // (bundle의 embedded Emscripten JS 사용 → .mjs dynamic import 없음)
      const wasmBin = await (await fetch("/ort-wasm-simd-threaded.wasm")).arrayBuffer();
      ort.env.wasm.wasmBinary = new Uint8Array(wasmBin);

      // ort InferenceSession 초기화 (WASM provider)
      ortSession = await ort.InferenceSession.create(msg.modelBytes as ArrayBuffer, {
        executionProviders: ["wasm"],
      });

      // Rust 피직스 엔진 초기화 (모델 추론 없음)
      engine = new PhysicsEngine(
        new Uint8Array(msg.configBytes as ArrayBuffer),
        msg.config.initialPositions as Float32Array,
        msg.config.particleTypes as Uint32Array,
      );
      sab = msg.sab as SharedArrayBuffer;

      syncPositionsToSab();

      console.log(
        `[worker] engine ready: n=${engine.get_n_particles()} dim=${engine.get_dim()} radius=${engine.get_connectivity_radius()}`,
      );
      self.postMessage({ type: "ready" });
    } catch (e) {
      self.postMessage({ type: "error", message: String(e) });
    }
    return;
  }

  if (msg.type === "step" && engine && ortSession && sab) {
    const t0 = performance.now();
    try {
      await runStep();
    } catch (e) {
      console.error("[worker] step threw:", e);
      self.postMessage({ type: "error", message: String(e) });
      return;
    }

    syncPositionsToSab();

    debugStepCount++;
    if (debugStepCount % 5 === 0) {
      const n = engine.get_n_particles();
      const sabPos = getPositions(sab, n, 3);
      console.log(
        `[worker] step ${debugStepCount}: pos[0]=(${sabPos[0].toFixed(7)}, ${sabPos[1].toFixed(7)}, ${sabPos[2].toFixed(7)})`,
      );
    }

    const stepMs = performance.now() - t0;
    markStepComplete(sab);
    self.postMessage({ type: "step_done", stepMs });
    return;
  }
};

async function runStep(): Promise<void> {
  const e = engine!;
  const sess = ortSession!;
  const n = e.get_n_particles();
  const dim = e.get_dim();

  // 1. 반경 그래프 구성 + 피처 계산
  const nEdges = e.prepare_step();

  const nodeFeat = e.get_node_features(); // Float32Array (N × node_feat_dim)
  const edgeIdxI32 = e.get_edge_index_i32(); // Int32Array [senders…, receivers…]
  const edgeFeat = e.get_edge_features(); // Float32Array (E × edge_feat_dim)

  const nodeFeatDim = nodeFeat.length / n;
  const edgeFeatDim = nEdges > 0 ? edgeFeat.length / nEdges : 1;

  // 2. edge_index → BigInt64Array (ONNX INT64 필요)
  const edgeIdxBig = new BigInt64Array(edgeIdxI32.length);
  for (let i = 0; i < edgeIdxI32.length; i++) {
    edgeIdxBig[i] = BigInt(edgeIdxI32[i]);
  }

  // 3. ORT 텐서 생성
  const nodeFeatures = new ort.Tensor("float32", nodeFeat, [n, nodeFeatDim]);
  const edgeIndex = new ort.Tensor("int64", edgeIdxBig, [2, nEdges]);
  const edgeFeatures = new ort.Tensor("float32", edgeFeat, [nEdges, edgeFeatDim]);

  // 4. 추론
  const results = await sess.run({
    node_features: nodeFeatures,
    edge_index: edgeIndex,
    edge_features: edgeFeatures,
  });

  // 5. 역정규화 + Euler 적분
  const normAcc = results["accelerations"].data as Float32Array;
  e.step_with_acc(normAcc);
}

function syncPositionsToSab(): void {
  if (!engine || !sab) return;
  const n = engine.get_n_particles();
  const wasmPos = engine.get_positions_copy();
  const sabPos = getPositions(sab, n, 3);
  if (simDim === 3) {
    sabPos.set(wasmPos);
  } else {
    for (let i = 0; i < n; i++) {
      sabPos[i * 3 + 0] = wasmPos[i * 2 + 0];
      sabPos[i * 3 + 1] = wasmPos[i * 2 + 1];
      sabPos[i * 3 + 2] = 0.5;
    }
  }
}
