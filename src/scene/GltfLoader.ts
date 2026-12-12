import * as THREE from 'three';
import { GLTFLoader, GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';

export interface LoadModelOptions {
  /**
   * When set to a positive number (e.g. 1.8 for the small indoor studio), scales the model
   * so its largest bounding-box dimension equals this size and places its base at y = 0.
   * When null/undefined, preserves exact 1:1 real-world scale (meters) from the glTF file.
   */
  normalizeToSize?: number | null;
  /** Optional world-space offset applied to the returned root group. */
  position?: THREE.Vector3;
  /** Whether the root group should be marked selectable for TransformControls. */
  selectable?: boolean;
  /** Display name override. */
  name?: string;
}

export interface LoadedModelResult {
  root: THREE.Group;
  size: THREE.Vector3;
  center: THREE.Vector3;
  box: THREE.Box3;
}

export class ModelLoader {
  private gltfLoader: GLTFLoader;
  private urlBufferCache = new Map<string, ArrayBuffer>();

  constructor() {
    this.gltfLoader = new GLTFLoader();
  }

  public async loadFromFile(
    file: File,
    options: LoadModelOptions = {}
  ): Promise<LoadedModelResult> {
    const buffer = await file.arrayBuffer();
    const gltf = await this.gltfLoader.parseAsync(buffer, '');
    const defaultName = file.name.replace(/\.(gltf|glb)$/i, '') || 'ImportedModel';
    return this.finalizeGltf(gltf, {
      ...options,
      name: options.name ?? defaultName,
    });
  }

  public async loadFromUrl(
    url: string,
    options: LoadModelOptions = {}
  ): Promise<LoadedModelResult> {
    let buffer = this.urlBufferCache.get(url);
    if (!buffer) {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      buffer = await resp.arrayBuffer();
      this.urlBufferCache.set(url, buffer);
    }

    const gltf = await this.gltfLoader.parseAsync(buffer.slice(0), '');
    const filename = url.split('/').pop()?.split('?')[0] ?? 'Model';
    const defaultName = filename.replace(/\.(gltf|glb)$/i, '') || 'Model';
    return this.finalizeGltf(gltf, {
      ...options,
      name: options.name ?? defaultName,
    });
  }

  private finalizeGltf(
    gltf: GLTF,
    options: LoadModelOptions
  ): LoadedModelResult {
    const root = new THREE.Group();
    root.name = options.name || 'ImportedModel';
    root.userData.isImported = true;
    root.userData.selectable = options.selectable ?? true;

    const model = gltf.scene;
    model.updateMatrixWorld(true);

    const rawBox = new THREE.Box3().setFromObject(model);
    const rawSize = new THREE.Vector3();
    const rawCenter = new THREE.Vector3();
    rawBox.getSize(rawSize);
    rawBox.getCenter(rawCenter);

    const normalizeToSize = options.normalizeToSize ?? null;
    if (normalizeToSize !== null && normalizeToSize > 0) {
      const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z, 0.001);
      const scale = normalizeToSize / maxDim;
      model.scale.multiplyScalar(scale);
      model.position.set(
        -rawCenter.x * scale,
        -rawBox.min.y * scale,
        -rawCenter.z * scale
      );
    }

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
    if (options.position) {
      root.position.copy(options.position);
    }
    root.updateMatrixWorld(true);

    const finalBox = new THREE.Box3().setFromObject(root);
    const finalSize = new THREE.Vector3();
    const finalCenter = new THREE.Vector3();
    finalBox.getSize(finalSize);
    finalBox.getCenter(finalCenter);

    return {
      root,
      size: finalSize,
      center: finalCenter,
      box: finalBox,
    };
  }
}
