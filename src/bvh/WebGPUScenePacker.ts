import * as THREE from 'three';
import { MeshBVH, SAH, StaticGeometryGenerator } from 'three-mesh-bvh';

export interface WebGPUPackedScene {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  bvhNodeBuffer: GPUBuffer;
  materialBuffer: GPUBuffer;
  albedoAtlasTexture: GPUTexture;
  albedoAtlasView: GPUTextureView;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  focusBoundsMin: [number, number, number];
  focusBoundsMax: [number, number, number];
  vertexCount: number;
  indexCount: number;
  triangleCount: number;
  nodeCount: number;
  materialCount: number;
  buildTimeMs: number;
  dispose(): void;
}

interface AtlasEntry {
  u0: number;
  v0: number;
  uScale: number;
  vScale: number;
}

const BYTES_PER_BVH_NODE = 32; // 6 floats (boundsMin, boundsMax) + 2 uint32

/**
 * Merges all Three.js meshes under `root`, builds a single-root SAH MeshBVH,
 * and uploads Vertex, Index, BVHNode, Material StorageBuffers and Albedo Atlas GPUTexture.
 *
 * Vertex layout (48 bytes / vertex, 16-byte aligned, shared by G-Buffer Raster & RT Compute):
 *   vec4 pos_u    : position.xyz, uv.x
 *   vec4 norm_v   : normal.xyz,   uv.y
 *   vec4 mat_pad  : matIndex,     0, 0, 0
 *
 * BVHNode layout (32 bytes / node, 16-byte aligned):
 *   vec3 boundsMin, u32 data0 (if leaf: 0xffff0000 | triCount, else: splitAxis)
 *   vec3 boundsMax, u32 data1 (if leaf: triOffset,             else: rightChildIndex)
 *
 * Material layout (48 bytes / material, 16-byte aligned):
 *   vec4 albedoRoughness   : albedo.rgb,   roughness
 *   vec4 emissiveMetalness : emissive.rgb, metalness
 *   vec4 atlasRect         : u0, v0, uScale, vScale (uScale == 0 => no texture map)
 */
export function buildWebGPUScene(
  device: GPUDevice,
  root: THREE.Object3D
): WebGPUPackedScene {
  const t0 = performance.now();
  root.updateMatrixWorld(true);

  // Compute scene AABB and a focused AABB excluding massive horizon ground planes (e.g., 1400m apron)
  const fullBox = new THREE.Box3();
  const focusBox = new THREE.Box3();
  const tmpBox = new THREE.Box3();
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    if (!mesh.geometry) return;
    if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
    if (!mesh.geometry.boundingBox) return;
    tmpBox.copy(mesh.geometry.boundingBox).applyMatrix4(mesh.matrixWorld);
    fullBox.union(tmpBox);
    if (mesh.name !== 'CampusHorizonGround') {
      focusBox.union(tmpBox);
    }
  });
  if (fullBox.isEmpty()) {
    fullBox.set(new THREE.Vector3(-4, 0, -4), new THREE.Vector3(4, 5, 4));
  }
  if (focusBox.isEmpty()) {
    focusBox.copy(fullBox);
  }
  const boundsMin: [number, number, number] = [fullBox.min.x, fullBox.min.y, fullBox.min.z];
  const boundsMax: [number, number, number] = [fullBox.max.x, fullBox.max.y, fullBox.max.z];
  const focusBoundsMin: [number, number, number] = [focusBox.min.x, focusBox.min.y, focusBox.min.z];
  const focusBoundsMax: [number, number, number] = [focusBox.max.x, focusBox.max.y, focusBox.max.z];

  const generator = new StaticGeometryGenerator(root);
  generator.useGroups = true;
  generator.applyWorldTransforms = true;
  generator.attributes = ['position', 'normal', 'uv'];

  const mergedGeometry = generator.generate();
  const materials = generator.getMaterials();

  if (!mergedGeometry.index) {
    const vCount = mergedGeometry.attributes.position.count;
    const idx = new Uint32Array(vCount);
    for (let i = 0; i < vCount; i++) idx[i] = i;
    mergedGeometry.setIndex(new THREE.BufferAttribute(idx, 1));
  }

  if (!mergedGeometry.attributes.normal) {
    mergedGeometry.computeVertexNormals();
  }
  const vertexCount = mergedGeometry.attributes.position.count;
  if (!mergedGeometry.attributes.uv) {
    mergedGeometry.setAttribute(
      'uv',
      new THREE.BufferAttribute(new Float32Array(vertexCount * 2), 2)
    );
  }

  // Record per-vertex material index BEFORE MeshBVH reorders the index buffer
  const rawIndexArray = mergedGeometry.index!.array;
  const matIndices = new Float32Array(vertexCount);
  const groups = mergedGeometry.groups;
  if (groups.length > 0) {
    for (let g = 0; g < groups.length; g++) {
      const group = groups[g];
      const matIdx = group.materialIndex ?? 0;
      const start = group.start;
      const end = Math.min(group.start + group.count, rawIndexArray.length);
      for (let i = start; i < end; i++) {
        matIndices[rawIndexArray[i]] = matIdx;
      }
    }
  }

  // Clear groups so MeshBVH produces a single-root BVH
  mergedGeometry.clearGroups();

  const bvh = new MeshBVH(mergedGeometry, {
    strategy: SAH,
    maxLeafTris: 8,
  });

  // --- Pack Interleaved Vertices (12 floats = 48 bytes per vertex) ---
  const posAttr = mergedGeometry.attributes.position as THREE.BufferAttribute;
  const normAttr = mergedGeometry.attributes.normal as THREE.BufferAttribute;
  const uvAttr = mergedGeometry.attributes.uv as THREE.BufferAttribute;

  const vertexData = new Float32Array(vertexCount * 12);
  for (let i = 0; i < vertexCount; i++) {
    const o = i * 12;
    vertexData[o + 0] = posAttr.getX(i);
    vertexData[o + 1] = posAttr.getY(i);
    vertexData[o + 2] = posAttr.getZ(i);
    vertexData[o + 3] = uvAttr.getX(i);

    vertexData[o + 4] = normAttr.getX(i);
    vertexData[o + 5] = normAttr.getY(i);
    vertexData[o + 6] = normAttr.getZ(i);
    vertexData[o + 7] = uvAttr.getY(i);

    vertexData[o + 8] = matIndices[i];
    vertexData[o + 9] = 0;
    vertexData[o + 10] = 0;
    vertexData[o + 11] = 0;
  }

  // --- Pack Uint32 Indices (reordered by MeshBVH) ---
  const bvhIndexArray = mergedGeometry.index!.array;
  const indexCount = bvhIndexArray.length;
  const indexData = new Uint32Array(indexCount);
  for (let i = 0; i < indexCount; i++) {
    indexData[i] = bvhIndexArray[i];
  }
  const triangleCount = Math.floor(indexCount / 3);

  // --- Pack Single-Root BVH Nodes into 32-byte WGSL structs ---
  // Accessing MeshBVH internal root ArrayBuffer (same layout as MeshBVHUniformStruct)
  const roots = (bvh as unknown as { _roots: ArrayBuffer[] })._roots;
  if (!roots || roots.length !== 1) {
    throw new Error('WebGPUScenePacker: Expected a single-root MeshBVH.');
  }
  const rootBuf = roots[0];
  const nodeCount = rootBuf.byteLength / BYTES_PER_BVH_NODE;
  const srcF32 = new Float32Array(rootBuf);
  const srcU32 = new Uint32Array(rootBuf);
  const srcU16 = new Uint16Array(rootBuf);

  const bvhOutBuf = new ArrayBuffer(Math.max(nodeCount, 1) * 32);
  const dstF32 = new Float32Array(bvhOutBuf);
  const dstU32 = new Uint32Array(bvhOutBuf);

  for (let i = 0; i < nodeCount; i++) {
    const n32 = i * 8;
    const n16 = n32 * 2;

    // boundsMin
    dstF32[n32 + 0] = srcF32[n32 + 0];
    dstF32[n32 + 1] = srcF32[n32 + 1];
    dstF32[n32 + 2] = srcF32[n32 + 2];

    // boundsMax
    dstF32[n32 + 4] = srcF32[n32 + 3];
    dstF32[n32 + 5] = srcF32[n32 + 4];
    dstF32[n32 + 6] = srcF32[n32 + 5];

    const isLeaf = srcU16[n16 + 15] === 0xffff;
    if (isLeaf) {
      const count = srcU16[n16 + 14];
      const offset = srcU32[n32 + 6];
      dstU32[n32 + 3] = (0xffff0000 | count) >>> 0;
      dstU32[n32 + 7] = offset >>> 0;
    } else {
      const rightNodeIndex = Math.floor(srcU32[n32 + 6] / 8);
      const splitAxis = srcU32[n32 + 7];
      dstU32[n32 + 3] = splitAxis >>> 0;
      dstU32[n32 + 7] = rightNodeIndex >>> 0;
    }
  }

  // --- Pack Albedo Atlas & Material StorageBuffer ---
  const { canvas: atlasCanvas, entries: atlasEntries } = packAlbedoAtlasCanvas(materials);
  const albedoAtlasTexture = device.createTexture({
    size: [atlasCanvas.width, atlasCanvas.height, 1],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture(
    { source: atlasCanvas, flipY: false },
    { texture: albedoAtlasTexture },
    [atlasCanvas.width, atlasCanvas.height]
  );
  const albedoAtlasView = albedoAtlasTexture.createView();

  const materialCount = Math.max(materials.length, 1);
  const matData = new Float32Array(materialCount * 12);
  for (let i = 0; i < materialCount; i++) {
    const mat = materials[i] as THREE.MeshStandardMaterial | undefined;
    const base = i * 12;

    const color =
      mat && 'color' in mat && mat.color ? mat.color : new THREE.Color(0.8, 0.8, 0.8);
    const roughness =
      mat && typeof mat.roughness === 'number'
        ? THREE.MathUtils.clamp(mat.roughness, 0.04, 1.0)
        : 0.7;
    const metalness =
      mat && typeof mat.metalness === 'number'
        ? THREE.MathUtils.clamp(mat.metalness, 0.0, 1.0)
        : 0.0;
    const emissive =
      mat && 'emissive' in mat && mat.emissive ? mat.emissive : new THREE.Color(0, 0, 0);
    const emissiveIntensity =
      mat && typeof mat.emissiveIntensity === 'number' ? mat.emissiveIntensity : 0.0;

    matData[base + 0] = color.r;
    matData[base + 1] = color.g;
    matData[base + 2] = color.b;
    matData[base + 3] = roughness;

    matData[base + 4] = emissive.r * emissiveIntensity;
    matData[base + 5] = emissive.g * emissiveIntensity;
    matData[base + 6] = emissive.b * emissiveIntensity;
    matData[base + 7] = metalness;

    const entry = atlasEntries.get(i);
    if (entry) {
      matData[base + 8] = entry.u0;
      matData[base + 9] = entry.v0;
      matData[base + 10] = entry.uScale;
      matData[base + 11] = entry.vScale;
    }
  }

  // --- Upload GPU Buffers ---
  const vertexBuffer = createAndUploadBuffer(
    device,
    vertexData,
    GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );
  const indexBuffer = createAndUploadBuffer(
    device,
    indexData,
    GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );
  const bvhNodeBuffer = createAndUploadBuffer(
    device,
    new Uint8Array(bvhOutBuf),
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );
  const materialBuffer = createAndUploadBuffer(
    device,
    matData,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  );

  mergedGeometry.dispose();
  const buildTimeMs = performance.now() - t0;

  return {
    vertexBuffer,
    indexBuffer,
    bvhNodeBuffer,
    materialBuffer,
    albedoAtlasTexture,
    albedoAtlasView,
    boundsMin,
    boundsMax,
    focusBoundsMin,
    focusBoundsMax,
    vertexCount,
    indexCount,
    triangleCount,
    nodeCount,
    materialCount,
    buildTimeMs,
    dispose() {
      vertexBuffer.destroy();
      indexBuffer.destroy();
      bvhNodeBuffer.destroy();
      materialBuffer.destroy();
      albedoAtlasTexture.destroy();
    },
  };
}

function createAndUploadBuffer(
  device: GPUDevice,
  data: ArrayBufferView,
  usage: GPUBufferUsageFlags
): GPUBuffer {
  const byteSize = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buffer = device.createBuffer({
    size: byteSize,
    usage,
  });
  device.queue.writeBuffer(
    buffer,
    0,
    data.buffer,
    data.byteOffset,
    data.byteLength
  );
  return buffer;
}

function packAlbedoAtlasCanvas(materials: THREE.Material[]): {
  canvas: HTMLCanvasElement;
  entries: Map<number, AtlasEntry>;
} {
  const entries = new Map<number, AtlasEntry>();
  const textured: Array<{ matIdx: number; image: CanvasImageSource }> = [];

  for (let i = 0; i < materials.length; i++) {
    const mat = materials[i] as THREE.MeshStandardMaterial;
    if (mat?.map && mat.map.image) {
      textured.push({ matIdx: i, image: mat.map.image as CanvasImageSource });
    }
  }

  const canvas = document.createElement('canvas');
  if (textured.length === 0) {
    canvas.width = 4;
    canvas.height = 4;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 4, 4);
  } else {
    const grid = Math.ceil(Math.sqrt(textured.length));
    const atlasSize = Math.min(2048, Math.max(512, grid * 512));
    const cellSize = Math.floor(atlasSize / grid);
    canvas.width = cellSize * grid;
    canvas.height = cellSize * grid;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    textured.forEach(({ matIdx, image }, idx) => {
      const gx = idx % grid;
      const gy = Math.floor(idx / grid);
      const x = gx * cellSize;
      const y = gy * cellSize;
      try {
        ctx.drawImage(image, x, y, cellSize, cellSize);
        entries.set(matIdx, {
          u0: x / canvas.width,
          v0: y / canvas.height,
          uScale: cellSize / canvas.width,
          vScale: cellSize / canvas.height,
        });
      } catch {
        // Ignore un-drawable sources
      }
    });
  }

  return { canvas, entries };
}
