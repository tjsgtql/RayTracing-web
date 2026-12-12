import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export class ModelLoader {
  private gltfLoader: GLTFLoader;

  constructor() {
    this.gltfLoader = new GLTFLoader();
  }

  public async loadFromFile(file: File): Promise<THREE.Group> {
    const buffer = await file.arrayBuffer();
    const gltf = await this.gltfLoader.parseAsync(buffer, '');

    const root = new THREE.Group();
    root.name = file.name.replace(/\.(gltf|glb)$/i, '') || 'ImportedModel';
    root.userData.isImported = true;
    root.userData.selectable = true;

    const model = gltf.scene;
    model.updateMatrixWorld(true);

    // Normalize scale so imported models fit comfortably inside the room (~1.8 units)
    const box = new THREE.Box3().setFromObject(model);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.001);
    const targetSize = 1.8;
    const scale = targetSize / maxDim;

    model.scale.multiplyScalar(scale);
    model.position.set(
      -center.x * scale,
      -box.min.y * scale,
      -center.z * scale
    );

    model.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        // Ensure vertex normals exist for BVH & shading
        if (mesh.geometry && !mesh.geometry.attributes.normal) {
          mesh.geometry.computeVertexNormals();
        }
      }
    });

    root.add(model);
    root.position.set(0, 0, 0.6);
    root.updateMatrixWorld(true);

    return root;
  }
}
