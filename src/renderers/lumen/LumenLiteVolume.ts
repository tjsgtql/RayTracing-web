import * as THREE from 'three';
import { MainLightConfig } from '../../scene/SceneManager';
import { RasterShadowMap } from '../hybrid/RasterShadowMap';
import {
  lumenDebugOverlayWGSL,
  lumenFilterProbesWGSL,
  lumenGatherTemporalWGSL,
  lumenPlaceProbesWGSL,
  lumenProjectSHWGSL,
  lumenTraceProbesWGSL,
} from './lumenShaders';

export type LumenTraceMode = 'hybrid' | 'ssrt_only' | 'bvh_only';
export type LumenShadowMode = 'raster' | 'rt' | 'off';
export type LumenSpecularMode = 'raster_env' | 'rt' | 'off';

export interface LumenLiteConfig {
  shadowMode: LumenShadowMode;
  specularMode: LumenSpecularMode;
  enableAO: boolean;
  traceMode: LumenTraceMode;
  tileSize: number; // 8, 16, or 24 pixels per screen probe
  octRes: number; // 4 (16 dirs/probe) or 8 (64 dirs/probe)
  ssrtSteps: number; // 8..24
  ssrtMaxDist: number; // auto-scaled per scene (indoor ~6m, outdoor ~90m)
  ssrtThickness: number; // auto-scaled per scene
  enableSpatialFilter: boolean;
  spatialFilterStrength: number;
  enableMultiBounce: boolean;
  bounceFeedback: number;
  temporalAlpha: number;
  giIntensity: number;
  showProbes: boolean;
}

const TRACE_MODE_TO_INT: Record<LumenTraceMode, number> = {
  hybrid: 0,
  ssrt_only: 1,
  bvh_only: 2,
};

export function createDefaultLumenLiteConfig(): LumenLiteConfig {
  return {
    shadowMode: 'raster',
    specularMode: 'raster_env',
    enableAO: false,
    traceMode: 'hybrid',
    tileSize: 16,
    octRes: 8,
    ssrtSteps: 14,
    ssrtMaxDist: 6.5,
    ssrtThickness: 0.2,
    enableSpatialFilter: true,
    spatialFilterStrength: 1.0,
    enableMultiBounce: true,
    bounceFeedback: 0.78,
    temporalAlpha: 0.12,
    giIntensity: 1.05,
    showProbes: false,
  };
}

export class LumenLiteVolume {
  public readonly config: LumenLiteConfig;

  private device: GPUDevice;
  private swapChainFormat: GPUTextureFormat;
  private rtSceneBGL: GPUBindGroupLayout;

  // Bind Group Layouts
  private placeBGL!: GPUBindGroupLayout;
  private traceBGL!: GPUBindGroupLayout;
  private filterBGL!: GPUBindGroupLayout;
  private projectBGL!: GPUBindGroupLayout;
  private gatherBGL!: GPUBindGroupLayout;
  private debugBGL!: GPUBindGroupLayout;

  // Pipelines
  private placePipeline!: GPUComputePipeline;
  private tracePipeline!: GPUComputePipeline;
  private filterPipeline!: GPUComputePipeline;
  private projectPipeline!: GPUComputePipeline;
  private gatherPipeline!: GPUComputePipeline;
  private debugPipeline!: GPURenderPipeline;

  // Uniform buffer (336 bytes)
  private uniformBuf: GPUBuffer;

  // Screen-size & probe-grid dependent resources
  private fullWidth = 0;
  private fullHeight = 0;
  private gridW = 0;
  private gridH = 0;
  private allocTileSize = 0;
  private allocOctRes = 0;

  private probeMetaBuf: GPUBuffer | null = null;
  private probeSHBuf: GPUBuffer | null = null;
  private radianceRawTex: GPUTexture | null = null;
  private radianceRawView: GPUTextureView | null = null;
  private radianceFilteredTex: GPUTexture | null = null;
  private radianceFilteredView: GPUTextureView | null = null;
  private lumenGiTex: [GPUTexture, GPUTexture] | null = null;
  private lumenGiViews: [GPUTextureView, GPUTextureView] | null = null;

  private giPingPong = 0;
  private frameCounter = 0;
  private needsReset = true;
  private lightColorLinear = new THREE.Color();

  constructor(
    device: GPUDevice,
    swapChainFormat: GPUTextureFormat,
    rtSceneBGL: GPUBindGroupLayout,
    sharedConfig?: LumenLiteConfig
  ) {
    this.device = device;
    this.swapChainFormat = swapChainFormat;
    this.rtSceneBGL = rtSceneBGL;
    this.config = sharedConfig ?? createDefaultLumenLiteConfig();

    this.uniformBuf = device.createBuffer({
      size: 336,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.createPipelines();
  }

  private createPipelines(): void {
    const dev = this.device;

    // 1. Place Screen Probes
    this.placeBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const placeMod = dev.createShaderModule({ code: lumenPlaceProbesWGSL });
    this.placePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.placeBGL] }),
      compute: { module: placeMod, entryPoint: 'lumenPlaceProbes' },
    });

    // 2. Trace Screen Probes (Group 0 = Shared BVH Scene, Group 1 = Lumen Trace)
    this.traceBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: 'cube' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'comparison' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const traceMod = dev.createShaderModule({ code: lumenTraceProbesWGSL });
    this.tracePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.rtSceneBGL, this.traceBGL] }),
      compute: { module: traceMod, entryPoint: 'lumenTraceProbes' },
    });

    // 3. Spatial Filter Screen Probes
    this.filterBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const filterMod = dev.createShaderModule({ code: lumenFilterProbesWGSL });
    this.filterPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.filterBGL] }),
      compute: { module: filterMod, entryPoint: 'lumenFilterProbes' },
    });

    // 4. Project Octahedral Probe Radiance -> L2 Spherical Harmonics
    this.projectBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const projectMod = dev.createShaderModule({ code: lumenProjectSHWGSL });
    this.projectPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.projectBGL] }),
      compute: { module: projectMod, entryPoint: 'lumenProjectSH' },
    });

    // 5. Full-Res Final Gather + Lightweight Temporal Reprojection
    this.gatherBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const gatherMod = dev.createShaderModule({ code: lumenGatherTemporalWGSL });
    this.gatherPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.gatherBGL] }),
      compute: { module: gatherMod, entryPoint: 'lumenGatherTemporal' },
    });

    // 6. Optional Screen-Space Probe Overlay
    this.debugBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    const debugMod = dev.createShaderModule({ code: lumenDebugOverlayWGSL });
    this.debugPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.debugBGL] }),
      vertex: { module: debugMod, entryPoint: 'vs_main' },
      fragment: {
        module: debugMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: this.swapChainFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  public setSceneScale(isCampus: boolean): void {
    if (isCampus) {
      this.config.ssrtMaxDist = 85.0;
      this.config.ssrtThickness = 1.6;
    } else {
      this.config.ssrtMaxDist = 6.5;
      this.config.ssrtThickness = 0.2;
    }
    this.resetHistory();
  }

  public resetHistory(): void {
    this.needsReset = true;
  }

  public getStats(): { probes: number; octRes: number; tileSize: number; gridW: number; gridH: number } {
    return {
      probes: this.gridW * this.gridH,
      octRes: this.allocOctRes || this.config.octRes,
      tileSize: this.allocTileSize || this.config.tileSize,
      gridW: this.gridW,
      gridH: this.gridH,
    };
  }

  public getOutputView(): GPUTextureView | null {
    return this.lumenGiViews ? this.lumenGiViews[this.giPingPong] : null;
  }

  private ensureResources(fullW: number, fullH: number): void {
    const tileSize = Math.max(8, Math.floor(this.config.tileSize));
    const octRes = this.config.octRes <= 4 ? 4 : 8;
    const gw = Math.max(1, Math.ceil(fullW / tileSize));
    const gh = Math.max(1, Math.ceil(fullH / tileSize));

    const screenChanged = fullW !== this.fullWidth || fullH !== this.fullHeight;
    const gridChanged =
      !this.probeMetaBuf ||
      gw !== this.gridW ||
      gh !== this.gridH ||
      tileSize !== this.allocTileSize ||
      octRes !== this.allocOctRes;

    if (!screenChanged && !gridChanged) {
      return;
    }

    if (screenChanged) {
      this.lumenGiTex?.[0].destroy();
      this.lumenGiTex?.[1].destroy();
      this.fullWidth = fullW;
      this.fullHeight = fullH;
      const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
      const t0 = this.device.createTexture({ size: [fullW, fullH], format: 'rgba16float', usage });
      const t1 = this.device.createTexture({ size: [fullW, fullH], format: 'rgba16float', usage });
      this.lumenGiTex = [t0, t1];
      this.lumenGiViews = [t0.createView(), t1.createView()];
      this.needsReset = true;
    }

    if (gridChanged) {
      this.probeMetaBuf?.destroy();
      this.probeSHBuf?.destroy();
      this.radianceRawTex?.destroy();
      this.radianceFilteredTex?.destroy();

      this.gridW = gw;
      this.gridH = gh;
      this.allocTileSize = tileSize;
      this.allocOctRes = octRes;

      const numProbes = gw * gh;
      this.probeMetaBuf = this.device.createBuffer({
        size: Math.max(32, numProbes * 32), // 2 vec4 per probe
        usage: GPUBufferUsage.STORAGE,
      });
      this.probeSHBuf = this.device.createBuffer({
        size: Math.max(144, numProbes * 9 * 16), // 9 vec4 L2 SH per probe
        usage: GPUBufferUsage.STORAGE,
      });

      const atlasW = gw * octRes;
      const atlasH = gh * octRes;
      const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
      this.radianceRawTex = this.device.createTexture({
        size: [atlasW, atlasH],
        format: 'rgba16float',
        usage,
      });
      this.radianceRawView = this.radianceRawTex.createView();
      this.radianceFilteredTex = this.device.createTexture({
        size: [atlasW, atlasH],
        format: 'rgba16float',
        usage,
      });
      this.radianceFilteredView = this.radianceFilteredTex.createView();
    }
  }

  private writeUniforms(
    camera: THREE.PerspectiveCamera,
    light: MainLightConfig,
    currViewProj: THREE.Matrix4,
    prevViewProj: THREE.Matrix4,
    rasterShadow: RasterShadowMap,
    camMoving: boolean,
    lightMoving: boolean,
    useRasterShadowForSSRT: boolean,
    exposure: number
  ): void {
    const ab = new ArrayBuffer(336);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);

    // 0..15: currViewProj, 16..31: prevViewProj, 32..47: shadowViewProj
    f32.set(currViewProj.elements, 0);
    f32.set(prevViewProj.elements, 16);
    f32.set(rasterShadow.state.dirViewProj.elements, 32);

    // 48..51: cameraPos_frame
    f32[48] = camera.position.x;
    f32[49] = camera.position.y;
    f32[50] = camera.position.z;
    f32[51] = this.frameCounter;

    // 52..55: lightPos_radius
    const isSun = light.type === 'sun';
    if (isSun) {
      const azim = THREE.MathUtils.degToRad(light.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunElevation, 2, 89));
      const cosE = Math.cos(elev);
      f32[52] = cosE * Math.sin(azim);
      f32[53] = Math.sin(elev);
      f32[54] = cosE * Math.cos(azim);
      f32[55] = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunAngularRadius, 0.15, 12));
    } else {
      f32[52] = light.x;
      f32[53] = light.y;
      f32[54] = light.z;
      f32[55] = light.radius;
    }

    // 56..59: lightColor_intensity
    this.lightColorLinear.set(light.color);
    f32[56] = this.lightColorLinear.r;
    f32[57] = this.lightColorLinear.g;
    f32[58] = this.lightColorLinear.b;
    f32[59] = light.intensity;

    // 60..63: resInfo
    u32[60] = this.fullWidth;
    u32[61] = this.fullHeight;
    u32[62] = this.gridW;
    u32[63] = this.gridH;

    // 64..67: probeParams
    u32[64] = this.allocTileSize;
    u32[65] = this.allocOctRes;
    u32[66] = TRACE_MODE_TO_INT[this.config.traceMode];
    u32[67] = Math.max(6, Math.floor(this.config.ssrtSteps));

    // 68..71: sceneFlags
    const bitmask =
      (this.config.enableMultiBounce ? 1 : 0) |
      (this.config.enableSpatialFilter ? 2 : 0) |
      (useRasterShadowForSSRT ? 4 : 0) |
      (camMoving ? 8 : 0) |
      (lightMoving ? 16 : 0);
    u32[68] = isSun ? 1 : 0;
    u32[69] = light.skyMode === 'daylight' ? 1 : 0;
    u32[70] = Math.round(THREE.MathUtils.clamp(light.cloudCoverage, 0, 1) * 1000);
    u32[71] = bitmask;

    // 72..75: tuning0
    f32[72] = light.skyIntensity;
    f32[73] = this.config.ssrtMaxDist;
    f32[74] = this.config.ssrtThickness;
    f32[75] = this.config.bounceFeedback;

    // 76..79: tuning1
    f32[76] = this.config.temporalAlpha;
    f32[77] = this.config.spatialFilterStrength;
    f32[78] = exposure;
    f32[79] = this.needsReset ? 1.0 : 0.0;

    // 80..83: shadowParams
    const rs = rasterShadow.state;
    f32[80] = rs.dirTexelSize;
    f32[81] = rs.dirBias;
    f32[82] = rs.pointNear;
    f32[83] = rs.pointFar;

    this.device.queue.writeBuffer(this.uniformBuf, 0, ab);
  }

  /**
   * Executes all 5 Lumen Lite Screen-Space Probe passes.
   * Returns number of compute dispatches executed.
   */
  public execute(
    encoder: GPUCommandEncoder,
    rtSceneBindGroup: GPUBindGroup,
    currPosDepthView: GPUTextureView,
    currNormalRoughView: GPUTextureView,
    currAlbedoMatView: GPUTextureView,
    prevPosDepthView: GPUTextureView,
    prevNormalRoughView: GPUTextureView,
    rasterShadow: RasterShadowMap,
    camera: THREE.PerspectiveCamera,
    lightConfig: MainLightConfig,
    currViewProj: THREE.Matrix4,
    prevViewProj: THREE.Matrix4,
    fullWidth: number,
    fullHeight: number,
    camMoving: boolean,
    lightMoving: boolean,
    useRasterShadowForSSRT: boolean,
    exposure: number
  ): number {
    this.ensureResources(fullWidth, fullHeight);
    if (
      !this.probeMetaBuf ||
      !this.probeSHBuf ||
      !this.radianceRawView ||
      !this.radianceFilteredView ||
      !this.lumenGiViews
    ) {
      return 0;
    }

    this.frameCounter++;
    this.writeUniforms(
      camera,
      lightConfig,
      currViewProj,
      prevViewProj,
      rasterShadow,
      camMoving,
      lightMoving,
      useRasterShadowForSSRT,
      exposure
    );

    const prevGiIdx = this.giPingPong;
    const currGiIdx = 1 - this.giPingPong;
    let dispatches = 0;

    // Pass 1: Place Screen-Space Probes on visible G-Buffer tiles
    const placeBG = this.device.createBindGroup({
      layout: this.placeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: currPosDepthView },
        { binding: 2, resource: currNormalRoughView },
        { binding: 3, resource: { buffer: this.probeMetaBuf } },
      ],
    });
    const placePass = encoder.beginComputePass();
    placePass.setPipeline(this.placePipeline);
    placePass.setBindGroup(0, placeBG);
    placePass.dispatchWorkgroups(Math.ceil(this.gridW / 8), Math.ceil(this.gridH / 8));
    placePass.end();
    dispatches++;

    // Pass 2: Trace Octahedral Directions per Probe (SSRT -> BVH fallback + PrevGI Multi-Bounce)
    const atlasW = this.gridW * this.allocOctRes;
    const atlasH = this.gridH * this.allocOctRes;
    const traceBG = this.device.createBindGroup({
      layout: this.traceBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.probeMetaBuf } },
        { binding: 2, resource: currPosDepthView },
        { binding: 3, resource: currNormalRoughView },
        { binding: 4, resource: currAlbedoMatView },
        { binding: 5, resource: this.lumenGiViews[prevGiIdx] },
        { binding: 6, resource: rasterShadow.dirView },
        { binding: 7, resource: rasterShadow.pointCubeView },
        { binding: 8, resource: rasterShadow.compSampler },
        { binding: 9, resource: this.radianceRawView },
      ],
    });
    const tracePass = encoder.beginComputePass();
    tracePass.setPipeline(this.tracePipeline);
    tracePass.setBindGroup(0, rtSceneBindGroup);
    tracePass.setBindGroup(1, traceBG);
    tracePass.dispatchWorkgroups(Math.ceil(atlasW / 8), Math.ceil(atlasH / 8));
    tracePass.end();
    dispatches++;

    // Pass 3: 3x3 Edge-Aware Spatial Probe Radiance Reuse
    const filterBG = this.device.createBindGroup({
      layout: this.filterBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.probeMetaBuf } },
        { binding: 2, resource: this.radianceRawView },
        { binding: 3, resource: this.radianceFilteredView },
      ],
    });
    const filterPass = encoder.beginComputePass();
    filterPass.setPipeline(this.filterPipeline);
    filterPass.setBindGroup(0, filterBG);
    filterPass.dispatchWorkgroups(Math.ceil(atlasW / 8), Math.ceil(atlasH / 8));
    filterPass.end();
    dispatches++;

    // Pass 4: Project Filtered Probe Radiance -> L2 Spherical Harmonics
    const numProbes = this.gridW * this.gridH;
    const projectBG = this.device.createBindGroup({
      layout: this.projectBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.probeMetaBuf } },
        { binding: 2, resource: this.radianceFilteredView },
        { binding: 3, resource: { buffer: this.probeSHBuf } },
      ],
    });
    const projectPass = encoder.beginComputePass();
    projectPass.setPipeline(this.projectPipeline);
    projectPass.setBindGroup(0, projectBG);
    projectPass.dispatchWorkgroups(Math.ceil(numProbes / 64));
    projectPass.end();
    dispatches++;

    // Pass 5: Full-Resolution Edge-Aware SH Gather + Lightweight Temporal Reprojection
    const gatherBG = this.device.createBindGroup({
      layout: this.gatherBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.probeMetaBuf } },
        { binding: 2, resource: { buffer: this.probeSHBuf } },
        { binding: 3, resource: currPosDepthView },
        { binding: 4, resource: currNormalRoughView },
        { binding: 5, resource: prevPosDepthView },
        { binding: 6, resource: prevNormalRoughView },
        { binding: 7, resource: this.lumenGiViews[prevGiIdx] },
        { binding: 8, resource: this.lumenGiViews[currGiIdx] },
      ],
    });
    const gatherPass = encoder.beginComputePass();
    gatherPass.setPipeline(this.gatherPipeline);
    gatherPass.setBindGroup(0, gatherBG);
    gatherPass.dispatchWorkgroups(Math.ceil(fullWidth / 8), Math.ceil(fullHeight / 8));
    gatherPass.end();
    dispatches++;

    this.giPingPong = currGiIdx;
    this.needsReset = false;
    return dispatches;
  }

  public renderDebugOverlay(
    encoder: GPUCommandEncoder,
    swapView: GPUTextureView
  ): void {
    if (!this.config.showProbes || !this.probeMetaBuf || !this.probeSHBuf) {
      return;
    }
    const debugBG = this.device.createBindGroup({
      layout: this.debugBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.probeMetaBuf } },
        { binding: 2, resource: { buffer: this.probeSHBuf } },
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
    });
    pass.setPipeline(this.debugPipeline);
    pass.setBindGroup(0, debugBG);
    pass.draw(3);
    pass.end();
  }

  public dispose(): void {
    this.probeMetaBuf?.destroy();
    this.probeSHBuf?.destroy();
    this.radianceRawTex?.destroy();
    this.radianceFilteredTex?.destroy();
    this.lumenGiTex?.[0].destroy();
    this.lumenGiTex?.[1].destroy();
    this.uniformBuf?.destroy();
  }
}
