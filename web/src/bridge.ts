/**
 * SharedArrayBuffer protocol for host <-> Web Worker communication.
 *
 * Layout (Int32Array view):
 *   [0]: control flag   — 0=idle, 1=step_requested, 2=step_complete
 *   [1]: n_particles    — particle count (set once at init)
 *
 * Layout (Float32Array view, byte offset 8):
 *   [0..n_particles*3): flat f32 positions, row-major (x0,y0,z0, x1,y1,z1, ...)
 *
 * Requires COOP: same-origin + COEP: require-corp HTTP headers.
 */

export const CTRL_IDLE = 0;
export const CTRL_STEP_REQUESTED = 1;
export const CTRL_STEP_COMPLETE = 2;

const CTRL_IDX = 0;   // Int32Array index
const NPART_IDX = 1;  // Int32Array index
const POS_BYTE_OFFSET = 8;

export function createSharedBuffer(nParticles: number, dim: number = 3): SharedArrayBuffer {
  const posBytes = nParticles * dim * 4; // f32 = 4 bytes
  return new SharedArrayBuffer(POS_BYTE_OFFSET + posBytes);
}

export function requestStep(sab: SharedArrayBuffer): void {
  const ctrl = new Int32Array(sab);
  Atomics.store(ctrl, CTRL_IDX, CTRL_STEP_REQUESTED);
  Atomics.notify(ctrl, CTRL_IDX, 1);
}

export function waitForStepComplete(sab: SharedArrayBuffer): void {
  const ctrl = new Int32Array(sab);
  // Spin-wait until flag is no longer CTRL_STEP_REQUESTED
  Atomics.wait(ctrl, CTRL_IDX, CTRL_STEP_REQUESTED);
}

export function markStepComplete(sab: SharedArrayBuffer): void {
  const ctrl = new Int32Array(sab);
  Atomics.store(ctrl, CTRL_IDX, CTRL_STEP_COMPLETE);
  Atomics.notify(ctrl, CTRL_IDX, 1);
}

export function getPositions(sab: SharedArrayBuffer, nParticles: number, dim: number = 3): Float32Array {
  return new Float32Array(sab, POS_BYTE_OFFSET, nParticles * dim);
}

export function setNParticles(sab: SharedArrayBuffer, n: number): void {
  const ctrl = new Int32Array(sab);
  Atomics.store(ctrl, NPART_IDX, n);
}

export function getNParticles(sab: SharedArrayBuffer): number {
  return Atomics.load(new Int32Array(sab), NPART_IDX);
}
