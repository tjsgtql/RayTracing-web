import * as THREE from 'three';
import { MainLightConfig } from '../../scene/SceneManager';
import {
  ddgiDebugProbesWGSL,
  ddgiRelocateWGSL,
  ddgiSampleScreenWGSL,
  ddgiTraceWGSL,
  ddgiUpdateWGSL,
} from './ddgiShaders';

export type DDGIGridPreset = 'low' | 'medium' | 'high';
export type DDGIProbeDebugMode = 'irradiance' | 'visibility' | 'state';
export type DDGIShadowMode = 'raster' | 'rt' | 'off';
export type DDGISpecularMode = 'raster_env' | 'rt' | 'off';

export interface DDGIConfig {
  gridPreset: DDGIGridPreset;
  shadowMode: DDGIShadowMode;
  specularMode: DDGISpecularMode;
  enableAO: boolean;
  raysPerProbe: number;
  hysteresis: number;
  normalBias: number;
  viewBias: number;
  chebyshevBias: number;
  bounceFeedback: number;
  giIntensity: number;
  infiniteBounces: boolean;
  enableRelocation: boolean;
  showProbes: boolean;
  probeRadiusScale: number;
  probeDebugMode: DDGIProbeDebugMode;
}

const IRR_TILE = 8;
const VIS_TILE = 16;

const DEBUG_MODE_TO_INT: Record<DDGIProbeDebugMode, number> = {
  irradiance: 0,
  visibility: 1,
  state: 2,
};

export function createDefaultDDGIConfig(): DDGIConfig {
  return {
    gridPreset: 'medium',
    shadowMode: 'raster',
    specularMode: 'raster_env',
    enableAO: false,
    raysPerProbe: 64,
    hysteresis: 0.96,
    normalBias: 0.14,
    viewBias: 0.22,
    chebyshevBias: 0.002,
    bounceFeedback: 0.88,
    giIntensity: 1.15,
    infiniteBounces: true,
    enableRelocation: true,
    showProbes: false,
    probeRadiusScale: 1.0,
    probeDebugMode: 'irradiance',
  };
}

export class DDGIVolume {
  public readonly config: DDGIConfig;

  private device: GPUDevice;
  private swapChainFormat: GPUTextureFormat;
  private rtSceneBGL: GPUBindGroupLayout;
  private linearSampler: GPUSampler;

  // Bind Group Layouts
  private traceBGL!: GPUBindGroupLayout;
  private updateBGL!: GPUBindGroupLayout;
  private relocateBGL!: GPUBindGroupLayout;
  private sampleBGL!: GPUBindGroupLayout;
  private debugBGL!: GPUBindGroupLayout;

  // Pipelines
  private tracePipeline!: GPUComputePipeline;
  private updateIrrPipeline!: GPUComputePipeline;
  private updateVisPipeline!: GPUComputePipeline;
  private relocatePipeline!: GPUComputePipeline;
  private samplePipeline!: GPUComputePipeline;
  private debugPipeline!: GPURenderPipeline;

  // Uniform Buffers
  private ddgiUniformBuf: GPUBuffer;
  private debugUniformBuf: GPUBuffer;

  // Debug Sphere Mesh
  private sphereVertexBuf!: GPUBuffer;
  private sphereIndexBuf!: GPUBuffer;
  private sphereIndexCount = 0;

  // Dynamic Grid & Atlas Resources
  private counts: [number, number, number] = [10, 6, 10];
  private allocatedRays = 0;
  private gridOrigin: [number, number, number] = [-3.85, 0.25, -3.85];
  private gridSpacing: [number, number, number] = [0.85, 0.9, 0.85];
  private maxRayDist = 3.0;
  private isCampusScale = false;
  private sceneBoundsMin: [number, number, number] = [-4, 0, -4];
  private sceneBoundsMax: [number, number, number] = [4, 5, 4];

  private irrTex: [GPUTexture, GPUTexture] | null = null;
  private irrViews: [GPUTextureView, GPUTextureView] | null = null;
  private visTex: [GPUTexture, GPUTexture] | null = null;
  private visViews: [GPUTextureView, GPUTextureView] | null = null;
  private rayDataBuf: GPUBuffer | null = null;
  private probeStateBuf: GPUBuffer | null = null;

  // Full-resolution output irradiance texture for Composite
  private outWidth = 0;
  private outHeight = 0;
  private outputTex: GPUTexture | null = null;
  private outputView: GPUTextureView | null = null;

  // Lazy swapchain-sized depth texture for 3D debug probe spheres (only allocated when showProbes is on)
  private debugDepthW = 0;
  private debugDepthH = 0;
  private debugDepthTex: GPUTexture | null = null;
  private debugDepthView: GPUTextureView | null = null;

  // Temporal Ping-Pong & Warmup State
  private atlasIdx = 0;
  private frameCounter = 0;
  private warmupFrames = 0;
  private needsReset = true;
  private lightColorLinear = new THREE.Color();
  private rotQuat = new THREE.Quaternion();
  private rotMat = new THREE.Matrix4();

  constructor(
    device: GPUDevice,
    swapChainFormat: GPUTextureFormat,
    rtSceneBGL: GPUBindGroupLayout,
    sharedConfig?: DDGIConfig
  ) {
    this.config = sharedConfig ?? createDefaultDDGIConfig();
    this.device = device;
    this.swapChainFormat = swapChainFormat;
    this.rtSceneBGL = rtSceneBGL;

    this.linearSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const uUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    // DDGIUniforms = 12 * 16 = 192 bytes
    this.ddgiUniformBuf = device.createBuffer({ size: 192, usage: uUsage });
    // DebugUniforms = 64 + 16 + 16 = 96 bytes
    this.debugUniformBuf = device.createBuffer({ size: 96, usage: uUsage });

    this.createSphereGeometry();
    this.createPipelines();
  }

  private createSphereGeometry(): void {
    const segU = 14;
    const segV = 10;
    const verts: number[] = [];
    const indices: number[] = [];

    for (let y = 0; y <= segV; y++) {
      const v = y / segV;
      const theta = v * Math.PI;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);
      for (let x = 0; x <= segU; x++) {
        const u = x / segU;
        const phi = u * Math.PI * 2;
        verts.push(Math.cos(phi) * sinT, cosT, Math.sin(phi) * sinT);
      }
    }

    const row = segU + 1;
    for (let y = 0; y < segV; y++) {
      for (let x = 0; x < segU; x++) {
        const a = y * row + x;
        const b = a + row;
        const c = a + 1;
        const d = b + 1;
        indices.push(a, b, c, c, b, d);
      }
    }

    const vData = new Float32Array(verts);
    const iData = new Uint16Array(indices);
    this.sphereIndexCount = iData.length;

    this.sphereVertexBuf = this.device.createBuffer({
      size: Math.ceil(vData.byteLength / 4) * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.sphereVertexBuf, 0, vData);

    this.sphereIndexBuf = this.device.createBuffer({
      size: Math.ceil(iData.byteLength / 4) * 4,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.sphereIndexBuf, 0, iData);
  }

  private createPipelines(): void {
    const dev = this.device;

    // 1. DDGI Trace Pipeline (Group 0 = Shared Scene BVH, Group 1 = DDGI Trace)
    this.traceBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const traceMod = dev.createShaderModule({ code: ddgiTraceWGSL });
    this.tracePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.rtSceneBGL, this.traceBGL] }),
      compute: { module: traceMod, entryPoint: 'ddgiTraceRays' },
    });

    // 2. DDGI Update Pipelines (Irradiance & Visibility share same BGL)
    this.updateBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const updateMod = dev.createShaderModule({ code: ddgiUpdateWGSL });
    const updateLayout = dev.createPipelineLayout({ bindGroupLayouts: [this.updateBGL] });
    this.updateIrrPipeline = dev.createComputePipeline({
      layout: updateLayout,
      compute: { module: updateMod, entryPoint: 'ddgiUpdateIrradiance' },
    });
    this.updateVisPipeline = dev.createComputePipeline({
      layout: updateLayout,
      compute: { module: updateMod, entryPoint: 'ddgiUpdateVisibility' },
    });

    // 3. DDGI Probe Relocation Pipeline
    this.relocateBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const relocMod = dev.createShaderModule({ code: ddgiRelocateWGSL });
    this.relocatePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.relocateBGL] }),
      compute: { module: relocMod, entryPoint: 'ddgiRelocateProbes' },
    });

    // 4. DDGI Full-Resolution Screen Sampling Pipeline
    this.sampleBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const sampleMod = dev.createShaderModule({ code: ddgiSampleScreenWGSL });
    this.samplePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.sampleBGL] }),
      compute: { module: sampleMod, entryPoint: 'ddgiSampleScreen' },
    });

    // 5. Instanced 3D Debug Probe Overlay Pipeline
    this.debugBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const debugMod = dev.createShaderModule({ code: ddgiDebugProbesWGSL });
    this.debugPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.debugBGL] }),
      vertex: {
        module: debugMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          },
        ],
      },
      fragment: {
        module: debugMod,
        entryPoint: 'fs_main',
        targets: [{ format: this.swapChainFormat }],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'back',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });
  }

  public setSceneBounds(
    min: [number, number, number],
    max: [number, number, number]
  ): void {
    this.sceneBoundsMin = [...min];
    this.sceneBoundsMax = [...max];
    const spanX = max[0] - min[0];
    const spanZ = max[2] - min[2];
    this.isCampusScale = Math.max(spanX, spanZ) > 40.0;

    // Auto-scale surface biases to match real-world scene scale
    if (this.isCampusScale) {
      this.config.normalBias = 0.85;
      this.config.viewBias = 1.25;
      this.config.chebyshevBias = 0.05;
    } else {
      this.config.normalBias = 0.14;
      this.config.viewBias = 0.22;
      this.config.chebyshevBias = 0.002;
    }

    this.recomputeGridLayout();
    this.resetProbes();
  }

  public resetProbes(): void {
    this.needsReset = true;
    this.warmupFrames = 0;
  }

  public getTotalProbeCount(): number {
    return this.counts[0] * this.counts[1] * this.counts[2];
  }

  public getGridCounts(): [number, number, number] {
    return [...this.counts];
  }

  public getOutputView(): GPUTextureView | null {
    return this.outputView;
  }

  private getTargetCounts(): [number, number, number] {
    if (this.isCampusScale) {
      if (this.config.gridPreset === 'low') return [10, 4, 10];
      if (this.config.gridPreset === 'high') return [18, 7, 18];
      return [14, 6, 14];
    }
    if (this.config.gridPreset === 'low') return [8, 5, 8];
    if (this.config.gridPreset === 'high') return [12, 8, 12];
    return [10, 6, 10];
  }

  private recomputeGridLayout(): void {
    const target = this.getTargetCounts();
    const bMin = this.sceneBoundsMin;
    const bMax = this.sceneBoundsMax;

    let minX = bMin[0];
    let minY = bMin[1];
    let minZ = bMin[2];
    let maxX = bMax[0];
    let maxY = bMax[1];
    let maxZ = bMax[2];

    if (this.isCampusScale) {
      // Pad slightly outward around the campus building cluster; keep bottom above ground slab
      minX -= 6.0;
      maxX += 6.0;
      minZ -= 6.0;
      maxZ += 6.0;
      minY = Math.max(minY + 1.2, 0.8);
      maxY += 6.0;
    } else {
      // Inset slightly inside studio room walls (wall thickness is ~0.2m) so outer probes sit cleanly inside
      const insetX = Math.min(0.32, (maxX - minX) * 0.08);
      const insetY = Math.min(0.32, (maxY - minY) * 0.08);
      const insetZ = Math.min(0.32, (maxZ - minZ) * 0.08);
      minX += insetX;
      maxX -= insetX;
      minY += insetY;
      maxY -= insetY;
      minZ += insetZ;
      maxZ -= insetZ;
    }

    const sx = Math.max(maxX - minX, 0.5) / Math.max(target[0] - 1, 1);
    const sy = Math.max(maxY - minY, 0.5) / Math.max(target[1] - 1, 1);
    const sz = Math.max(maxZ - minZ, 0.5) / Math.max(target[2] - 1, 1);

    this.gridOrigin = [minX, minY, minZ];
    this.gridSpacing = [sx, sy, sz];
    this.maxRayDist = Math.hypot(sx, sy, sz) * 1.5;
  }

  private ensureProbeResources(): void {
    const target = this.getTargetCounts();
    const targetRays = Math.max(16, Math.floor(this.config.raysPerProbe));
    const countsChanged =
      !this.irrTex ||
      target[0] !== this.counts[0] ||
      target[1] !== this.counts[1] ||
      target[2] !== this.counts[2];
    const raysChanged = targetRays !== this.allocatedRays;

    if (!countsChanged && !raysChanged) {
      return;
    }

    this.counts = target;
    this.allocatedRays = targetRays;
    this.recomputeGridLayout();

    const [cx, cy, cz] = this.counts;
    const totalProbes = cx * cy * cz;

    if (countsChanged) {
      this.irrTex?.[0].destroy();
      this.irrTex?.[1].destroy();
      this.visTex?.[0].destroy();
      this.visTex?.[1].destroy();
      this.probeStateBuf?.destroy();

      const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
      const irrW = cx * cz * IRR_TILE;
      const irrH = cy * IRR_TILE;
      const visW = cx * cz * VIS_TILE;
      const visH = cy * VIS_TILE;

      const irr0 = this.device.createTexture({ size: [irrW, irrH], format: 'rgba16float', usage });
      const irr1 = this.device.createTexture({ size: [irrW, irrH], format: 'rgba16float', usage });
      this.irrTex = [irr0, irr1];
      this.irrViews = [irr0.createView(), irr1.createView()];

      const vis0 = this.device.createTexture({ size: [visW, visH], format: 'rgba16float', usage });
      const vis1 = this.device.createTexture({ size: [visW, visH], format: 'rgba16float', usage });
      this.visTex = [vis0, vis1];
      this.visViews = [vis0.createView(), vis1.createView()];

      this.probeStateBuf = this.device.createBuffer({
        size: Math.max(16, totalProbes * 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(this.probeStateBuf, 0, new Float32Array(totalProbes * 4));
    }

    this.rayDataBuf?.destroy();
    this.rayDataBuf = this.device.createBuffer({
      size: Math.max(16, totalProbes * targetRays * 16),
      usage: GPUBufferUsage.STORAGE,
    });

    this.resetProbes();
  }

  private ensureOutputSize(width: number, height: number): void {
    if (this.outputTex && this.outWidth === width && this.outHeight === height) {
      return;
    }
    this.outputTex?.destroy();
    this.outWidth = width;
    this.outHeight = height;
    this.outputTex = this.device.createTexture({
      size: [width, height],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.outputView = this.outputTex.createView();
  }

  private computeRandomRotationRows(): [number, number, number, number, number, number, number, number, number] {
    // Low-discrepancy Halton-like random SO(3) rotation per frame (Shoemake uniform quaternion)
    const f = this.frameCounter + 1;
    const u1 = (f * 0.7548776662466927) % 1;
    const u2 = (f * 0.5698402909980532) % 1;
    const u3 = (f * 0.3819660112501051) % 1;

    const sq1 = Math.sqrt(1 - u1);
    const sq2 = Math.sqrt(u1);
    const t1 = 2 * Math.PI * u2;
    const t2 = 2 * Math.PI * u3;

    this.rotQuat.set(
      sq1 * Math.sin(t1),
      sq1 * Math.cos(t1),
      sq2 * Math.sin(t2),
      sq2 * Math.cos(t2)
    );
    this.rotMat.makeRotationFromQuaternion(this.rotQuat);
    const e = this.rotMat.elements;
    // Column-major Matrix4 -> row-major 3x3 rows
    return [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]];
  }

  private writeUniforms(
    camera: THREE.PerspectiveCamera,
    light: MainLightConfig,
    fullWidth: number,
    fullHeight: number,
    lightMoving: boolean,
    exposure: number
  ): void {
    const ab = new ArrayBuffer(192);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);

    // Effective hysteresis: fast convergence during warmup or dynamic light movement
    let effHyst = this.config.hysteresis;
    if (this.needsReset) {
      effHyst = 0.0;
    } else if (this.warmupFrames < 14) {
      effHyst = Math.min(effHyst, 0.5 + (this.warmupFrames / 14) * 0.42);
    } else if (lightMoving) {
      effHyst = Math.min(effHyst, 0.72);
    }

    // 0: gridOrigin_hysteresis
    f32[0] = this.gridOrigin[0];
    f32[1] = this.gridOrigin[1];
    f32[2] = this.gridOrigin[2];
    f32[3] = effHyst;

    // 1: gridSpacing_maxDist
    f32[4] = this.gridSpacing[0];
    f32[5] = this.gridSpacing[1];
    f32[6] = this.gridSpacing[2];
    f32[7] = this.maxRayDist;

    // 2: gridCounts_rays
    u32[8] = this.counts[0];
    u32[9] = this.counts[1];
    u32[10] = this.counts[2];
    u32[11] = this.allocatedRays;

    // 3: bias_flags
    f32[12] = this.config.normalBias;
    f32[13] = this.config.viewBias;
    f32[14] = this.config.chebyshevBias;
    f32[15] = this.config.bounceFeedback;

    // 4: lightPos_radius
    const isSun = light.type === 'sun';
    if (isSun) {
      const azim = THREE.MathUtils.degToRad(light.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunElevation, 2, 89));
      const cosE = Math.cos(elev);
      f32[16] = cosE * Math.sin(azim);
      f32[17] = Math.sin(elev);
      f32[18] = cosE * Math.cos(azim);
      f32[19] = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunAngularRadius, 0.15, 12));
    } else {
      f32[16] = light.x;
      f32[17] = light.y;
      f32[18] = light.z;
      f32[19] = light.radius;
    }

    // 5: lightColor_intensity
    this.lightColorLinear.set(light.color);
    f32[20] = this.lightColorLinear.r;
    f32[21] = this.lightColorLinear.g;
    f32[22] = this.lightColorLinear.b;
    f32[23] = light.intensity;

    // 6: cameraPos_frame
    f32[24] = camera.position.x;
    f32[25] = camera.position.y;
    f32[26] = camera.position.z;
    f32[27] = this.frameCounter;

    // 7, 8, 9: random rotation rows + envIntensity + energyPreserve + exposure
    const rot = this.computeRandomRotationRows();
    f32[28] = rot[0];
    f32[29] = rot[1];
    f32[30] = rot[2];
    f32[31] = light.skyIntensity;

    f32[32] = rot[3];
    f32[33] = rot[4];
    f32[34] = rot[5];
    f32[35] = 1.0;

    f32[36] = rot[6];
    f32[37] = rot[7];
    f32[38] = rot[8];
    f32[39] = exposure;

    // 10: sceneFlags
    const bitmask =
      (this.config.infiniteBounces ? 1 : 0) |
      (this.config.enableRelocation ? 2 : 0);
    u32[40] = isSun ? 1 : 0;
    u32[41] = light.skyMode === 'daylight' ? 1 : 0;
    u32[42] = Math.round(THREE.MathUtils.clamp(light.cloudCoverage, 0, 1) * 1000);
    u32[43] = bitmask;

    // 11: screenRes_extra
    u32[44] = fullWidth;
    u32[45] = fullHeight;
    u32[46] = DEBUG_MODE_TO_INT[this.config.probeDebugMode];
    u32[47] = this.needsReset ? 1 : 0;

    this.device.queue.writeBuffer(this.ddgiUniformBuf, 0, ab);
  }

  /**
   * Executes the full DDGI probe update + full-resolution screen sampling passes.
   * Returns the number of compute dispatches executed.
   */
  public updateAndSample(
    encoder: GPUCommandEncoder,
    rtSceneBindGroup: GPUBindGroup,
    gPosDepthView: GPUTextureView,
    gNormalRoughView: GPUTextureView,
    camera: THREE.PerspectiveCamera,
    lightConfig: MainLightConfig,
    fullWidth: number,
    fullHeight: number,
    lightMoving: boolean,
    exposure: number
  ): number {
    this.ensureProbeResources();
    this.ensureOutputSize(fullWidth, fullHeight);

    if (
      !this.irrViews ||
      !this.visViews ||
      !this.rayDataBuf ||
      !this.probeStateBuf ||
      !this.outputView
    ) {
      return 0;
    }

    const totalProbes = this.getTotalProbeCount();
    if (this.needsReset) {
      // Clear probe relocation offsets cleanly on reset
      this.device.queue.writeBuffer(
        this.probeStateBuf,
        0,
        new Float32Array(totalProbes * 4)
      );
    }

    this.frameCounter++;
    this.writeUniforms(camera, lightConfig, fullWidth, fullHeight, lightMoving, exposure);

    const prevIdx = this.atlasIdx;
    const currIdx = 1 - this.atlasIdx;
    let dispatches = 0;

    // Pass 1: Trace probe rays against shared BVH (with optional recursive multi-bounce)
    const traceBG = this.device.createBindGroup({
      layout: this.traceBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: { buffer: this.probeStateBuf } },
        { binding: 2, resource: this.irrViews[prevIdx] },
        { binding: 3, resource: this.visViews[prevIdx] },
        { binding: 4, resource: this.linearSampler },
        { binding: 5, resource: { buffer: this.rayDataBuf } },
      ],
    });
    const tracePass = encoder.beginComputePass();
    tracePass.setPipeline(this.tracePipeline);
    tracePass.setBindGroup(0, rtSceneBindGroup);
    tracePass.setBindGroup(1, traceBG);
    tracePass.dispatchWorkgroups(Math.ceil(this.allocatedRays / 64), totalProbes);
    tracePass.end();
    dispatches++;

    // Pass 2: Update Irradiance Atlas (8x8 per probe with 1px octahedral border copy)
    const irrBG = this.device.createBindGroup({
      layout: this.updateBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: { buffer: this.rayDataBuf } },
        { binding: 2, resource: this.irrViews[prevIdx] },
        { binding: 3, resource: this.irrViews[currIdx] },
      ],
    });
    const irrPass = encoder.beginComputePass();
    irrPass.setPipeline(this.updateIrrPipeline);
    irrPass.setBindGroup(0, irrBG);
    irrPass.dispatchWorkgroups(totalProbes);
    irrPass.end();
    dispatches++;

    // Pass 3: Update Chebyshev Visibility Atlas (16x16 per probe with 1px octahedral border copy)
    const visBG = this.device.createBindGroup({
      layout: this.updateBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: { buffer: this.rayDataBuf } },
        { binding: 2, resource: this.visViews[prevIdx] },
        { binding: 3, resource: this.visViews[currIdx] },
      ],
    });
    const visPass = encoder.beginComputePass();
    visPass.setPipeline(this.updateVisPipeline);
    visPass.setBindGroup(0, visBG);
    visPass.dispatchWorkgroups(totalProbes);
    visPass.end();
    dispatches++;

    // Pass 4: Probe Relocation (keep probes out of solid walls)
    const relocBG = this.device.createBindGroup({
      layout: this.relocateBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: { buffer: this.rayDataBuf } },
        { binding: 2, resource: { buffer: this.probeStateBuf } },
      ],
    });
    const relocPass = encoder.beginComputePass();
    relocPass.setPipeline(this.relocatePipeline);
    relocPass.setBindGroup(0, relocBG);
    relocPass.dispatchWorkgroups(Math.ceil(totalProbes / 64));
    relocPass.end();
    dispatches++;

    // Pass 5: Full-Resolution Screen DDGI Sampling (no SVGF needed!)
    const sampleBG = this.device.createBindGroup({
      layout: this.sampleBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: gPosDepthView },
        { binding: 2, resource: gNormalRoughView },
        { binding: 3, resource: this.irrViews[currIdx] },
        { binding: 4, resource: this.visViews[currIdx] },
        { binding: 5, resource: this.linearSampler },
        { binding: 6, resource: { buffer: this.probeStateBuf } },
        { binding: 7, resource: this.outputView },
      ],
    });
    const samplePass = encoder.beginComputePass();
    samplePass.setPipeline(this.samplePipeline);
    samplePass.setBindGroup(0, sampleBG);
    samplePass.dispatchWorkgroups(Math.ceil(fullWidth / 8), Math.ceil(fullHeight / 8));
    samplePass.end();
    dispatches++;

    this.atlasIdx = currIdx;
    this.needsReset = false;
    this.warmupFrames++;
    return dispatches;
  }

  private ensureDebugDepthSize(swapW: number, swapH: number): GPUTextureView {
    if (this.debugDepthTex && this.debugDepthView && this.debugDepthW === swapW && this.debugDepthH === swapH) {
      return this.debugDepthView;
    }
    this.debugDepthTex?.destroy();
    this.debugDepthW = swapW;
    this.debugDepthH = swapH;
    this.debugDepthTex = this.device.createTexture({
      size: [swapW, swapH],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.debugDepthView = this.debugDepthTex.createView();
    return this.debugDepthView;
  }

  /**
   * Renders depth-tested 3D debug spheres at every DDGI probe location onto the swapchain.
   */
  public renderDebugProbes(
    encoder: GPUCommandEncoder,
    swapView: GPUTextureView,
    gPosDepthView: GPUTextureView,
    swapWidth: number,
    swapHeight: number,
    gbufWidth: number,
    gbufHeight: number,
    currViewProj: THREE.Matrix4,
    exposure: number
  ): void {
    if (!this.config.showProbes || !this.irrViews || !this.visViews || !this.probeStateBuf) {
      return;
    }

    const debugDepthView = this.ensureDebugDepthSize(swapWidth, swapHeight);
    const minSpacing = Math.min(this.gridSpacing[0], this.gridSpacing[1], this.gridSpacing[2]);
    const radius = Math.max(0.05, minSpacing * 0.13 * this.config.probeRadiusScale);

    const ab = new ArrayBuffer(96);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);
    f32.set(currViewProj.elements, 0);
    f32[16] = radius;
    u32[17] = DEBUG_MODE_TO_INT[this.config.probeDebugMode];
    f32[18] = exposure;
    f32[19] = 0;
    f32[20] = swapWidth;
    f32[21] = swapHeight;
    f32[22] = gbufWidth;
    f32[23] = gbufHeight;
    this.device.queue.writeBuffer(this.debugUniformBuf, 0, ab);

    const debugBG = this.device.createBindGroup({
      layout: this.debugBGL,
      entries: [
        { binding: 0, resource: { buffer: this.ddgiUniformBuf } },
        { binding: 1, resource: { buffer: this.debugUniformBuf } },
        { binding: 2, resource: { buffer: this.probeStateBuf } },
        { binding: 3, resource: this.irrViews[this.atlasIdx] },
        { binding: 4, resource: this.visViews[this.atlasIdx] },
        { binding: 5, resource: this.linearSampler },
        { binding: 6, resource: gPosDepthView },
      ],
    });

    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          loadOp: 'load',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: debugDepthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(this.debugPipeline);
    pass.setBindGroup(0, debugBG);
    pass.setVertexBuffer(0, this.sphereVertexBuf);
    pass.setIndexBuffer(this.sphereIndexBuf, 'uint16');
    pass.drawIndexed(this.sphereIndexCount, this.getTotalProbeCount());
    pass.end();
  }

  public dispose(): void {
    this.irrTex?.[0].destroy();
    this.irrTex?.[1].destroy();
    this.visTex?.[0].destroy();
    this.visTex?.[1].destroy();
    this.rayDataBuf?.destroy();
    this.probeStateBuf?.destroy();
    this.outputTex?.destroy();
    this.debugDepthTex?.destroy();
    this.ddgiUniformBuf?.destroy();
    this.debugUniformBuf?.destroy();
    this.sphereVertexBuf?.destroy();
    this.sphereIndexBuf?.destroy();
  }
}
