import * as THREE from 'three';
import {
  MeshBVH,
  MeshBVHUniformStruct,
  SAH,
  StaticGeometryGenerator,
  FloatVertexAttributeTexture,
} from 'three-mesh-bvh';

export interface PackedBVHScene {
  bvhUniform: MeshBVHUniformStruct;
  normalTex: FloatVertexAttributeTexture;
  uvTex: FloatVertexAttributeTexture;
  materialIndexTex: FloatVertexAttributeTexture;
  materialsTex: THREE.DataTexture;
  albedoAtlasTex: THREE.CanvasTexture;
  triangleCount: number;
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

/**
 * Merges all meshes under a Three.js Object3D into world-space geometry,
 * builds a SAH MeshBVH, and packs normals, UVs, material IDs, material PBR parameters,
 * and a baseColor texture atlas into WebGL2 textures.
 */
export function buildSceneBVH(root: THREE.Object3D): PackedBVHScene {
  const t0 = performance.now();

  root.updateMatrixWorld(true);

  const generator = new StaticGeometryGenerator(root);
  generator.useGroups = true;
  generator.applyWorldTransforms = true;
  generator.attributes = ['position', 'normal', 'uv'];

  const mergedGeometry = generator.generate();
  const materials = generator.getMaterials();

  // Ensure geometry is indexed (MeshBVH expects indexed geometry for GPU uniform struct)
  if (!mergedGeometry.index) {
    const vertCount = mergedGeometry.attributes.position.count;
    const indices = new Uint32Array(vertCount);
    for (let i = 0; i < vertCount; i++) {
      indices[i] = i;
    }
    mergedGeometry.setIndex(new THREE.BufferAttribute(indices, 1));
  }

  // Ensure normal and uv attributes exist
  if (!mergedGeometry.attributes.normal) {
    mergedGeometry.computeVertexNormals();
  }
  const vertCount = mergedGeometry.attributes.position.count;
  if (!mergedGeometry.attributes.uv) {
    mergedGeometry.setAttribute(
      'uv',
      new THREE.BufferAttribute(new Float32Array(vertCount * 2), 2)
    );
  }

  // Assign per-vertex materialIndex BEFORE MeshBVH reorders the index buffer.
  // StaticGeometryGenerator copies each mesh's vertices separately, so groups never share vertices.
  const indexArray = mergedGeometry.index!.array;
  const matIndices = new Float32Array(vertCount);
  const groups = mergedGeometry.groups;

  if (groups.length > 0) {
    for (let g = 0; g < groups.length; g++) {
      const group = groups[g];
      const matIdx = group.materialIndex ?? 0;
      const start = group.start;
      const end = Math.min(group.start + group.count, indexArray.length);
      for (let i = start; i < end; i++) {
        matIndices[indexArray[i]] = matIdx;
      }
    }
  }
  const matIndexAttr = new THREE.BufferAttribute(matIndices, 1);

  // Clear groups so MeshBVH builds a single-root BVH required by MeshBVHUniformStruct
  mergedGeometry.clearGroups();

  // Build single-root SAH BVH
  const bvh = new MeshBVH(mergedGeometry, {
    strategy: SAH,
    maxLeafTris: 10,
  });

  const bvhUniform = new MeshBVHUniformStruct();
  bvhUniform.updateFrom(bvh);

  const normalTex = new FloatVertexAttributeTexture();
  normalTex.updateFrom(mergedGeometry.attributes.normal as THREE.BufferAttribute);

  const uvTex = new FloatVertexAttributeTexture();
  uvTex.updateFrom(mergedGeometry.attributes.uv as THREE.BufferAttribute);

  const materialIndexTex = new FloatVertexAttributeTexture();
  materialIndexTex.updateFrom(matIndexAttr);

  // Pack albedo maps from materials (e.g. imported glTF textures) into a simple grid atlas
  const { atlasTexture, atlasEntries } = packAlbedoAtlas(materials);

  // Pack PBR material table: 3 RGBA float texels per material
  // Texel 0: (albedo.r, albedo.g, albedo.b, roughness)
  // Texel 1: (emissive.r, emissive.g, emissive.b, metalness)
  // Texel 2: (atlasU0, atlasV0, atlasUScale, atlasVScale) -- atlasUScale == 0 means no map
  const matCount = Math.max(materials.length, 1);
  const texelsPerMat = 3;
  const matData = new Float32Array(matCount * texelsPerMat * 4);

  for (let i = 0; i < matCount; i++) {
    const mat = materials[i] as THREE.MeshStandardMaterial | undefined;
    const base = i * texelsPerMat * 4;

    const color = mat && 'color' in mat && mat.color ? mat.color : new THREE.Color(0.8, 0.8, 0.8);
    const roughness =
      mat && typeof mat.roughness === 'number' ? THREE.MathUtils.clamp(mat.roughness, 0.04, 1.0) : 0.7;
    const metalness =
      mat && typeof mat.metalness === 'number' ? THREE.MathUtils.clamp(mat.metalness, 0.0, 1.0) : 0.0;

    const emissive =
      mat && 'emissive' in mat && mat.emissive ? mat.emissive : new THREE.Color(0, 0, 0);
    const emissiveIntensity =
      mat && typeof mat.emissiveIntensity === 'number' ? mat.emissiveIntensity : 0.0;

    // Texel 0
    matData[base + 0] = color.r;
    matData[base + 1] = color.g;
    matData[base + 2] = color.b;
    matData[base + 3] = roughness;

    // Texel 1
    matData[base + 4] = emissive.r * emissiveIntensity;
    matData[base + 5] = emissive.g * emissiveIntensity;
    matData[base + 6] = emissive.b * emissiveIntensity;
    matData[base + 7] = metalness;

    // Texel 2
    const entry = atlasEntries.get(i);
    if (entry) {
      matData[base + 8] = entry.u0;
      matData[base + 9] = entry.v0;
      matData[base + 10] = entry.uScale;
      matData[base + 11] = entry.vScale;
    } else {
      matData[base + 8] = 0;
      matData[base + 9] = 0;
      matData[base + 10] = 0;
      matData[base + 11] = 0;
    }
  }

  const materialsTex = new THREE.DataTexture(
    matData,
    texelsPerMat,
    matCount,
    THREE.RGBAFormat,
    THREE.FloatType
  );
  materialsTex.minFilter = THREE.NearestFilter;
  materialsTex.magFilter = THREE.NearestFilter;
  materialsTex.generateMipmaps = false;
  materialsTex.needsUpdate = true;

  const triangleCount = mergedGeometry.index!.count / 3;
  mergedGeometry.dispose();

  const buildTimeMs = performance.now() - t0;

  return {
    bvhUniform,
    normalTex,
    uvTex,
    materialIndexTex,
    materialsTex,
    albedoAtlasTex: atlasTexture,
    triangleCount,
    materialCount: matCount,
    buildTimeMs,
    dispose() {
      bvhUniform.dispose();
      normalTex.dispose();
      uvTex.dispose();
      materialIndexTex.dispose();
      materialsTex.dispose();
      atlasTexture.dispose();
    },
  };
}

function packAlbedoAtlas(materials: THREE.Material[]): {
  atlasTexture: THREE.CanvasTexture;
  atlasEntries: Map<number, AtlasEntry>;
} {
  const atlasEntries = new Map<number, AtlasEntry>();
  const texturedIndices: Array<{ matIdx: number; image: CanvasImageSource }> = [];

  for (let i = 0; i < materials.length; i++) {
    const mat = materials[i] as THREE.MeshStandardMaterial;
    const map = mat?.map;
    if (map && map.image) {
      texturedIndices.push({ matIdx: i, image: map.image as CanvasImageSource });
    }
  }

  const canvas = document.createElement('canvas');
  if (texturedIndices.length === 0) {
    canvas.width = 4;
    canvas.height = 4;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 4, 4);
  } else {
    const grid = Math.ceil(Math.sqrt(texturedIndices.length));
    const atlasSize = Math.min(2048, Math.max(512, grid * 512));
    const cellSize = Math.floor(atlasSize / grid);
    canvas.width = cellSize * grid;
    canvas.height = cellSize * grid;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    texturedIndices.forEach(({ matIdx, image }, idx) => {
      const gx = idx % grid;
      const gy = Math.floor(idx / grid);
      const x = gx * cellSize;
      const y = gy * cellSize;
      try {
        ctx.drawImage(image, x, y, cellSize, cellSize);
        atlasEntries.set(matIdx, {
          u0: x / canvas.width,
          // Canvas top-left maps to V = 1 when flipY = true
          v0: 1.0 - (y + cellSize) / canvas.height,
          uScale: cellSize / canvas.width,
          vScale: cellSize / canvas.height,
        });
      } catch {
        // Skip un-drawable image sources safely
      }
    });
  }

  const atlasTexture = new THREE.CanvasTexture(canvas);
  atlasTexture.colorSpace = THREE.SRGBColorSpace;
  atlasTexture.minFilter = THREE.LinearFilter;
  atlasTexture.magFilter = THREE.LinearFilter;
  atlasTexture.generateMipmaps = false;
  atlasTexture.flipY = true;
  atlasTexture.needsUpdate = true;

  return { atlasTexture, atlasEntries };
}
