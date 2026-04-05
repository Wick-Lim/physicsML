import * as THREE from "three";

/**
 * Renders N particles as a Three.js InstancedMesh.
 * Reads positions directly from a Float32Array (zero-copy from SharedArrayBuffer).
 */
export class ParticleRenderer {
  private mesh: THREE.InstancedMesh;
  private dummy = new THREE.Object3D();

  constructor(
    scene: THREE.Scene,
    nParticles: number,
    particleRadius: number = 0.012,
  ) {
    const geo = new THREE.SphereGeometry(particleRadius, 6, 6);
    const mat = new THREE.MeshPhongMaterial({ color: 0x4488ff });
    this.mesh = new THREE.InstancedMesh(geo, mat, nParticles);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(this.mesh);
  }

  /** Update instance matrices from flat positions array (N*3 floats). */
  update(positions: Float32Array, nParticles: number): void {
    for (let i = 0; i < nParticles; i++) {
      this.dummy.position.set(
        positions[i * 3],
        positions[i * 3 + 1],
        positions[i * 3 + 2],
      );
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  dispose(): void {
    this.mesh.geometry.dispose();
    (this.mesh.material as THREE.Material).dispose();
  }
}
