import * as THREE from 'three';
import {
  buildWebGPUScene,
  WebGPUPackedScene,
} from '../../bvh/WebGPUScenePacker';
import { MainLightConfig } from '../../scene/SceneManager';
import { gbufferWGSL } from './shaders/gbufferShader';
import { raytraceComputeWGSL } from './shaders/raytraceComputeShaders';
import {
  svgfSpatialWGSL,
  svgfTemporalWGSL,
} from './shaders/svgfComputeShaders';
import { hybridCompositeWGSL } from './shaders/compositeShader';
import {
  fsrEasuComputeWGSL,
  fxaaComputeWGSL,
  presentRcasWGSL,
  smaaBlendWeightWGSL,
  smaaEdgeDetectWGSL,
  smaaNeighborBlendWGSL,
  tsrResolveComputeWGSL,
} from './shaders/upscaleShaders';
import {
  createDefaultDDGIConfig,
  DDGIConfig,
  DDGIVolume,
} from '../ddgi/DDGIVolume';
import { RasterShadowMap } from './RasterShadowMap';
import {
  createDefaultLumenLiteConfig,
  LumenLiteConfig,
  LumenLiteVolume,
} from '../lumen/LumenLiteVolume';

export type WebGPUGIBackend = 'hybrid' | 'ddgi' | 'lumen';

export type UpscaleMode = 'none' | 'tsr' | 'fsr1' | 'half_res_rt';

export type AAMode = 'none' | 'fxaa' | 'smaa' | 'taa' | 'taa_smaa';

export type HybridViewMode =
  | 'final'
  | 'rt_shadow'
  | 'rt_ao'
  | 'rt_gi'
  | 'rt_specular'
  | 'gbuffer';

const HYBRID_VIEW_TO_INT: Record<HybridViewMode, number> = {
  final: 0,
  rt_shadow: 1,
  rt_ao: 2,
  rt_gi: 3,
  rt_specular: 4,
  gbuffer: 5,
};

export interface HybridConfig {
  viewMode: HybridViewMode;
  enableShadow: boolean;
  enableAO: boolean;
  enableGI: boolean;
  enableSpecular: boolean;
  enableSVGF: boolean;
  upscaleMode: UpscaleMode;
  aaMode: AAMode;
  specularAA: boolean;
  rcasSharpness: number;
  renderScale: number;
  giScale: number; // 0.5 (half-res + bilateral upsample) or 1.0 (full-res)
  shadowSpp: number;
  aoSpp: number;
  aoRadius: number;
  aoStrength: number;
  giBounces: number;
  giSpp: number;
  giIntensity: number;
  envIntensity: number;
  atrousIterations: number;
  phiColor: number;
  phiNormal: number;
  phiDepth: number;
  temporalAlphaMin: number;
  adaptiveConverge: boolean;
  exposure: number;
}

interface GBufferSet {
  posDepth: GPUTexture;
  posDepthView: GPUTextureView;
  normalRough: GPUTexture;
  normalRoughView: GPUTextureView;
  albedoMat: GPUTexture;
  albedoMatView: GPUTextureView;
  dispose(): void;
}

interface SVGFChannelResources {
  width: number;
  height: number;
  temporalColorVar: [GPUTexture, GPUTexture];
  temporalColorVarViews: [GPUTextureView, GPUTextureView];
  temporalMoments: [GPUTexture, GPUTexture];
  temporalMomentsViews: [GPUTextureView, GPUTextureView];
  atrousPingPong: [GPUTexture, GPUTexture];
  atrousViews: [GPUTextureView, GPUTextureView];
  temporalUniformBuf: GPUBuffer;
  varianceUniformBuf: GPUBuffer;
  atrousUniformBufs: GPUBuffer[];
  dispose(): void;
}

// OpenGL NDC Z [-1, 1] -> WebGPU NDC Z [0, 1]
const OPENGL_TO_WEBGPU_Z = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 0.5, 0.5,
  0, 0, 0, 1
);

function halton(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

export class WebGPUHybridRenderer {
  public giBackend: WebGPUGIBackend = 'hybrid';
  public readonly ddgiConfig: DDGIConfig = createDefaultDDGIConfig();
  public readonly lumenConfig: LumenLiteConfig = createDefaultLumenLiteConfig();
  public readonly config: HybridConfig = {
    viewMode: 'final',
    enableShadow: true,
    enableAO: true,
    enableGI: true,
    enableSpecular: true,
    enableSVGF: true,
    upscaleMode: 'none',
    aaMode: 'taa',
    specularAA: true,
    rcasSharpness: 0.35,
    renderScale: 1.0,
    giScale: 0.5,
    shadowSpp: 2,
    aoSpp: 1,
    aoRadius: 1.5,
    aoStrength: 0.35,
    giBounces: 2,
    giSpp: 1,
    giIntensity: 1.0,
    envIntensity: 0.45,
    atrousIterations: 4,
    phiColor: 3.5,
    phiNormal: 128.0,
    phiDepth: 0.06,
    temporalAlphaMin: 0.06,
    adaptiveConverge: true,
    exposure: 1.0,
  };

  private canvas: HTMLCanvasElement;
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private swapChainFormat!: GPUTextureFormat;
  private initialized = false;
  private initError: string | null = null;
  private adapterName = 'WebGPU';

  private packedScene: WebGPUPackedScene | null = null;
  private atlasSampler!: GPUSampler;
  private linearClampSampler!: GPUSampler;
  private ddgiVolume: DDGIVolume | null = null;
  private lumenVolume: LumenLiteVolume | null = null;
  private rasterShadowMap: RasterShadowMap | null = null;

  // Bind group layouts (explicit so rgba32float uses 'unfilterable-float' cleanly everywhere)
  private gbufBGL!: GPUBindGroupLayout;
  private rtSceneBGL!: GPUBindGroupLayout;
  private rtPassBGL!: GPUBindGroupLayout;
  private svgfTemporalBGL!: GPUBindGroupLayout;
  private svgfSpatialBGL!: GPUBindGroupLayout;
  private compositeBGL!: GPUBindGroupLayout;
  private fsrEasuBGL!: GPUBindGroupLayout;
  private tsrResolveBGL!: GPUBindGroupLayout;
  private fxaaBGL!: GPUBindGroupLayout;
  private smaaEdgeBGL!: GPUBindGroupLayout;
  private smaaWeightBGL!: GPUBindGroupLayout;
  private smaaBlendBGL!: GPUBindGroupLayout;
  private presentRcasBGL!: GPUBindGroupLayout;

  // Pipelines
  private gbufPipeline!: GPURenderPipeline;
  private rtShadowPipeline!: GPUComputePipeline;
  private rtAoPipeline!: GPUComputePipeline;
  private rtGiPipeline!: GPUComputePipeline;
  private rtSpecPipeline!: GPUComputePipeline;
  private svgfTemporalPipeline!: GPUComputePipeline;
  private svgfVariancePipeline!: GPUComputePipeline;
  private svgfAtrousPipeline!: GPUComputePipeline;
  private compositePipeline!: GPURenderPipeline;
  private fsrEasuPipeline!: GPUComputePipeline;
  private tsrResolvePipeline!: GPUComputePipeline;
  private fxaaPipeline!: GPUComputePipeline;
  private smaaEdgePipeline!: GPUComputePipeline;
  private smaaWeightPipeline!: GPUComputePipeline;
  private smaaBlendPipeline!: GPUComputePipeline;
  private presentRcasPipeline!: GPURenderPipeline;

  // Scene-dependent BindGroups
  private gbufBindGroup: GPUBindGroup | null = null;
  private rtSceneBindGroup: GPUBindGroup | null = null;

  // Uniform buffers
  private gbufUniformBuf!: GPUBuffer;
  private rtShadowUniformBuf!: GPUBuffer;
  private rtAoUniformBuf!: GPUBuffer;
  private rtGiUniformBuf!: GPUBuffer;
  private rtSpecUniformBuf!: GPUBuffer;
  private compositeUniformBuf!: GPUBuffer;
  private fsrEasuUniformBuf!: GPUBuffer;
  private tsrUniformBuf!: GPUBuffer;
  private presentUniformBuf!: GPUBuffer;

  // Render target textures
  private outputWidth = 0;
  private outputHeight = 0;
  private fullWidth = 0;
  private fullHeight = 0;
  private shadowAoWidth = 0;
  private shadowAoHeight = 0;
  private giWidth = 0;
  private giHeight = 0;
  private depthTexture: GPUTexture | null = null;
  private depthView: GPUTextureView | null = null;
  private gBuffers: [GBufferSet, GBufferSet] | null = null;
  private compositeTex: GPUTexture | null = null;
  private compositeView: GPUTextureView | null = null;
  private easuOutTex: GPUTexture | null = null;
  private easuOutView: GPUTextureView | null = null;
  private tsrHistoryTex: [GPUTexture, GPUTexture] | null = null;
  private tsrHistoryViews: [GPUTextureView, GPUTextureView] | null = null;
  private lowTaaHistoryTex: [GPUTexture, GPUTexture] | null = null;
  private lowTaaHistoryViews: [GPUTextureView, GPUTextureView] | null = null;
  private aaOutTex: GPUTexture | null = null;
  private aaOutView: GPUTextureView | null = null;
  private smaaEdgesTex: GPUTexture | null = null;
  private smaaEdgesView: GPUTextureView | null = null;
  private smaaWeightsTex: GPUTexture | null = null;
  private smaaWeightsView: GPUTextureView | null = null;
  private lowAaOutTex: GPUTexture | null = null;
  private lowAaOutView: GPUTextureView | null = null;
  private lowSmaaEdgesTex: GPUTexture | null = null;
  private lowSmaaEdgesView: GPUTextureView | null = null;
  private lowSmaaWeightsTex: GPUTexture | null = null;
  private lowSmaaWeightsView: GPUTextureView | null = null;
  private tsrPingPong = 0;
  private lowTaaPingPong = 0;
  private needsTsrReset = true;

  private shadowRawTex: GPUTexture | null = null;
  private shadowRawView: GPUTextureView | null = null;
  private aoRawTex: GPUTexture | null = null;
  private aoRawView: GPUTextureView | null = null;
  private giRawTex: GPUTexture | null = null;
  private giRawView: GPUTextureView | null = null;
  private specRawTex: GPUTexture | null = null;
  private specRawView: GPUTextureView | null = null;

  private shadowAoSvgf: SVGFChannelResources | null = null;
  private giSvgf: SVGFChannelResources | null = null;
  private specSvgf: SVGFChannelResources | null = null;

  // State tracking
  private pingPongIndex = 0;
  private frameCounter = 0;
  private needsHistoryReset = true;
  private lightDirtyUntil = 0;
  private lastDispatchCount = 0;
  private lastRasterDrawCalls = 1;

  private lastCameraWorld = new THREE.Matrix4();
  private lastCameraProj = new THREE.Matrix4();
  private prevViewProj = new THREE.Matrix4();
  private prevUnjitteredViewProj = new THREE.Matrix4();
  private currViewProj = new THREE.Matrix4();
  private currUnjitteredViewProj = new THREE.Matrix4();
  private jitteredProjGL = new THREE.Matrix4();
  private jitteredInvProjGL = new THREE.Matrix4();
  private webgpuProj = new THREE.Matrix4();
  private webgpuUnjitteredProj = new THREE.Matrix4();
  private viewMatrix = new THREE.Matrix4();
  private lightColorLinear = new THREE.Color();

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  public isReady(): boolean {
    return this.initialized;
  }

  public getInitError(): string | null {
    return this.initError;
  }

  public getAdapterName(): string {
    return this.adapterName;
  }

  public async init(): Promise<boolean> {
    if (this.initialized) return true;
    if (!navigator.gpu) {
      this.initError = '当前浏览器不支持 WebGPU（请使用最新版 Chrome / Edge）。';
      return false;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) {
        this.initError = '未能获取可用的 WebGPU GPUAdapter。';
        return false;
      }

      const info = (adapter as unknown as { info?: { device?: string; description?: string; vendor?: string } }).info;
      if (info) {
        this.adapterName = info.description || info.device || info.vendor || 'WebGPU';
      }

      this.device = await adapter.requestDevice();
      this.device.addEventListener('uncapturederror', (event) => {
        console.error('[WebGPU Uncaptured Error]', event.error.message);
      });
      this.device.lost.then((lostInfo) => {
        console.error('WebGPU device lost:', lostInfo.message);
      });

      const ctx = this.canvas.getContext('webgpu');
      if (!ctx) {
        this.initError = '无法获取 WebGPU Canvas 上下文。';
        return false;
      }
      this.context = ctx;
      this.swapChainFormat = navigator.gpu.getPreferredCanvasFormat();
      this.context.configure({
        device: this.device,
        format: this.swapChainFormat,
        alphaMode: 'opaque',
      });

      this.atlasSampler = this.device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'repeat',
        addressModeV: 'repeat',
      });
      this.linearClampSampler = this.device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });

      this.createUniformBuffers();
      this.createPipelines();
      this.ddgiVolume = new DDGIVolume(
        this.device,
        this.swapChainFormat,
        this.rtSceneBGL,
        this.ddgiConfig
      );
      this.lumenVolume = new LumenLiteVolume(
        this.device,
        this.swapChainFormat,
        this.rtSceneBGL,
        this.lumenConfig
      );
      this.rasterShadowMap = new RasterShadowMap(this.device);

      this.initialized = true;
      return true;
    } catch (err) {
      this.initError = `WebGPU 初始化失败: ${(err as Error).message}`;
      console.error(this.initError, err);
      return false;
    }
  }

  private createUniformBuffers(): void {
    const uUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.gbufUniformBuf = this.device.createBuffer({ size: 80, usage: uUsage });
    this.rtShadowUniformBuf = this.device.createBuffer({ size: 112, usage: uUsage });
    this.rtAoUniformBuf = this.device.createBuffer({ size: 112, usage: uUsage });
    this.rtGiUniformBuf = this.device.createBuffer({ size: 112, usage: uUsage });
    this.rtSpecUniformBuf = this.device.createBuffer({ size: 112, usage: uUsage });
    this.compositeUniformBuf = this.device.createBuffer({ size: 304, usage: uUsage });
    this.fsrEasuUniformBuf = this.device.createBuffer({ size: 16, usage: uUsage });
    this.tsrUniformBuf = this.device.createBuffer({ size: 224, usage: uUsage });
    this.presentUniformBuf = this.device.createBuffer({ size: 16, usage: uUsage });
  }

  private createPipelines(): void {
    const dev = this.device;

    // 1. G-Buffer Pipeline
    this.gbufBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const gbufMod = dev.createShaderModule({ code: gbufferWGSL });
    this.gbufPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.gbufBGL] }),
      vertex: {
        module: gbufMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 48,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x4' },
              { shaderLocation: 1, offset: 16, format: 'float32x4' },
              { shaderLocation: 2, offset: 32, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: gbufMod,
        entryPoint: 'fs_main',
        targets: [
          { format: 'rgba32float' },
          { format: 'rgba16float' },
          { format: 'rgba16float' },
        ],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none', // Keep two-sided meshes (e.g., imported glTFs) intact
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    // 2. Ray Tracing Compute Pipelines (shared layouts)
    this.rtSceneBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      ],
    });
    this.rtPassBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const rtLayout = dev.createPipelineLayout({
      bindGroupLayouts: [this.rtSceneBGL, this.rtPassBGL],
    });
    const rtMod = dev.createShaderModule({ code: raytraceComputeWGSL });
    this.rtShadowPipeline = dev.createComputePipeline({
      layout: rtLayout,
      compute: { module: rtMod, entryPoint: 'traceShadows' },
    });
    this.rtAoPipeline = dev.createComputePipeline({
      layout: rtLayout,
      compute: { module: rtMod, entryPoint: 'traceAO' },
    });
    this.rtGiPipeline = dev.createComputePipeline({
      layout: rtLayout,
      compute: { module: rtMod, entryPoint: 'traceGI' },
    });
    this.rtSpecPipeline = dev.createComputePipeline({
      layout: rtLayout,
      compute: { module: rtMod, entryPoint: 'traceSpecular' },
    });

    // 3. SVGF Compute Pipelines
    this.svgfTemporalBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 8, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 9, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 10, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 11, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32float' } },
        { binding: 12, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32float' } },
      ],
    });
    this.svgfSpatialBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });

    const svgfTempMod = dev.createShaderModule({ code: svgfTemporalWGSL });
    const svgfSpatMod = dev.createShaderModule({ code: svgfSpatialWGSL });

    this.svgfTemporalPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.svgfTemporalBGL] }),
      compute: { module: svgfTempMod, entryPoint: 'svgfTemporal' },
    });
    this.svgfVariancePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.svgfSpatialBGL] }),
      compute: { module: svgfSpatMod, entryPoint: 'svgfVarianceInit' },
    });
    this.svgfAtrousPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.svgfSpatialBGL] }),
      compute: { module: svgfSpatMod, entryPoint: 'svgfAtrous' },
    });

    // 4. Hybrid Composite & ACES Display Pipeline
    this.compositeBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth', viewDimension: 'cube' } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
      ],
    });
    const compMod = dev.createShaderModule({ code: hybridCompositeWGSL });
    this.compositePipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.compositeBGL] }),
      vertex: { module: compMod, entryPoint: 'vs_main' },
      fragment: {
        module: compMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // 5A-1. FSR 1.0 EASU Compute Pipeline
    this.fsrEasuBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const easuMod = dev.createShaderModule({ code: fsrEasuComputeWGSL });
    this.fsrEasuPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.fsrEasuBGL] }),
      compute: { module: easuMod, entryPoint: 'fsrEasu' },
    });

    // 5A-2. TSR Temporal Super Resolution Compute Pipeline
    this.tsrResolveBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const tsrMod = dev.createShaderModule({ code: tsrResolveComputeWGSL });
    this.tsrResolvePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.tsrResolveBGL] }),
      compute: { module: tsrMod, entryPoint: 'tsrResolve' },
    });

    // 5C. FXAA 3.11 High Quality Compute Pipeline
    this.fxaaBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const fxaaMod = dev.createShaderModule({ code: fxaaComputeWGSL });
    this.fxaaPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.fxaaBGL] }),
      compute: { module: fxaaMod, entryPoint: 'fxaaMain' },
    });

    // 5D. SMAA 1x (3-Pass Compute Pipeline)
    this.smaaEdgeBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const smaaEdgeMod = dev.createShaderModule({ code: smaaEdgeDetectWGSL });
    this.smaaEdgePipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.smaaEdgeBGL] }),
      compute: { module: smaaEdgeMod, entryPoint: 'smaaEdgeDetect' },
    });

    this.smaaWeightBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const smaaWeightMod = dev.createShaderModule({ code: smaaBlendWeightWGSL });
    this.smaaWeightPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.smaaWeightBGL] }),
      compute: { module: smaaWeightMod, entryPoint: 'smaaBlendWeight' },
    });

    this.smaaBlendBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float' } },
      ],
    });
    const smaaBlendMod = dev.createShaderModule({ code: smaaNeighborBlendWGSL });
    this.smaaBlendPipeline = dev.createComputePipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.smaaBlendBGL] }),
      compute: { module: smaaBlendMod, entryPoint: 'smaaNeighborBlend' },
    });

    // 5B. RCAS Sharpening + Final Presentation Render Pipeline
    this.presentRcasBGL = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const presMod = dev.createShaderModule({ code: presentRcasWGSL });
    this.presentRcasPipeline = dev.createRenderPipeline({
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this.presentRcasBGL] }),
      vertex: { module: presMod, entryPoint: 'vs_main' },
      fragment: {
        module: presMod,
        entryPoint: 'fs_main',
        targets: [{ format: this.swapChainFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  public rebuildBVH(geometryRoot: THREE.Object3D): void {
    if (!this.initialized) return;
    if (this.packedScene) {
      this.packedScene.dispose();
    }
    this.packedScene = buildWebGPUScene(this.device, geometryRoot);

    this.gbufBindGroup = this.device.createBindGroup({
      layout: this.gbufBGL,
      entries: [
        { binding: 0, resource: { buffer: this.gbufUniformBuf } },
        { binding: 1, resource: { buffer: this.packedScene.materialBuffer } },
        { binding: 2, resource: this.packedScene.albedoAtlasView },
        { binding: 3, resource: this.atlasSampler },
      ],
    });

    this.rtSceneBindGroup = this.device.createBindGroup({
      layout: this.rtSceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.packedScene.vertexBuffer } },
        { binding: 1, resource: { buffer: this.packedScene.indexBuffer } },
        { binding: 2, resource: { buffer: this.packedScene.bvhNodeBuffer } },
        { binding: 3, resource: { buffer: this.packedScene.materialBuffer } },
        { binding: 4, resource: this.packedScene.albedoAtlasView },
        { binding: 5, resource: this.atlasSampler },
      ],
    });

    this.ddgiVolume?.setSceneBounds(
      this.packedScene.focusBoundsMin,
      this.packedScene.focusBoundsMax
    );
    const fMin = this.packedScene.focusBoundsMin;
    const fMax = this.packedScene.focusBoundsMax;
    const isCampusScale = Math.max(fMax[0] - fMin[0], fMax[2] - fMin[2]) > 40.0;
    this.lumenVolume?.setSceneScale(isCampusScale);
    this.rasterShadowMap?.setSceneBounds(
      this.packedScene.focusBoundsMin,
      this.packedScene.focusBoundsMax
    );

    this.resetHistory(false);
  }

  public resetLumenHistory(): void {
    this.lumenVolume?.resetHistory();
  }

  public getLumenStats(): { probes: number; octRes: number; tileSize: number; gridW: number; gridH: number } {
    if (!this.lumenVolume) {
      return { probes: 0, octRes: this.lumenConfig.octRes, tileSize: this.lumenConfig.tileSize, gridW: 0, gridH: 0 };
    }
    return this.lumenVolume.getStats();
  }

  public getLastRasterDrawCalls(): number {
    return this.lastRasterDrawCalls;
  }

  public resetDDGIProbes(): void {
    this.ddgiVolume?.resetProbes();
  }

  public getDDGIStats(): { probes: number; raysPerProbe: number; grid: [number, number, number] } {
    if (!this.ddgiVolume) {
      return { probes: 0, raysPerProbe: this.ddgiConfig.raysPerProbe, grid: [0, 0, 0] };
    }
    return {
      probes: this.ddgiVolume.getTotalProbeCount(),
      raysPerProbe: this.ddgiConfig.raysPerProbe,
      grid: this.ddgiVolume.getGridCounts(),
    };
  }

  public resetHistory(lightOnly = false): void {
    if (lightOnly) {
      this.lightDirtyUntil = performance.now() + 240;
      return;
    }
    this.needsHistoryReset = true;
    this.needsTsrReset = true;
    this.lumenVolume?.resetHistory();
  }

  public getBuildTimeMs(): number | null {
    return this.packedScene ? this.packedScene.buildTimeMs : null;
  }

  public getTriangleCount(): number {
    return this.packedScene ? this.packedScene.triangleCount : 0;
  }

  public getActiveResolution(): {
    width: number;
    height: number;
    outputWidth: number;
    outputHeight: number;
    shadowAoWidth: number;
    shadowAoHeight: number;
    giWidth: number;
    giHeight: number;
  } {
    return {
      width: this.fullWidth,
      height: this.fullHeight,
      outputWidth: this.outputWidth,
      outputHeight: this.outputHeight,
      shadowAoWidth: this.shadowAoWidth,
      shadowAoHeight: this.shadowAoHeight,
      giWidth: this.giWidth,
      giHeight: this.giHeight,
    };
  }

  public getLastDispatchCount(): number {
    return this.lastDispatchCount;
  }

  private createGBufferSet(w: number, h: number): GBufferSet {
    const usage =
      GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const posDepth = this.device.createTexture({ size: [w, h], format: 'rgba32float', usage });
    const normalRough = this.device.createTexture({ size: [w, h], format: 'rgba16float', usage });
    const albedoMat = this.device.createTexture({ size: [w, h], format: 'rgba16float', usage });

    return {
      posDepth,
      posDepthView: posDepth.createView(),
      normalRough,
      normalRoughView: normalRough.createView(),
      albedoMat,
      albedoMatView: albedoMat.createView(),
      dispose() {
        posDepth.destroy();
        normalRough.destroy();
        albedoMat.destroy();
      },
    };
  }

  private createSVGFChannel(w: number, h: number): SVGFChannelResources {
    const usage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const mk32 = () =>
      this.device.createTexture({ size: [w, h], format: 'rgba32float', usage });
    const mk16 = () =>
      this.device.createTexture({ size: [w, h], format: 'rgba16float', usage });

    const temporalColorVar: [GPUTexture, GPUTexture] = [mk32(), mk32()];
    const temporalMoments: [GPUTexture, GPUTexture] = [mk32(), mk32()];
    const atrousPingPong: [GPUTexture, GPUTexture] = [mk16(), mk16()];

    const uUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const temporalUniformBuf = this.device.createBuffer({ size: 128, usage: uUsage });
    const varianceUniformBuf = this.device.createBuffer({ size: 128, usage: uUsage });
    const atrousUniformBufs = Array.from({ length: 5 }, () =>
      this.device.createBuffer({ size: 128, usage: uUsage })
    );

    return {
      width: w,
      height: h,
      temporalColorVar,
      temporalColorVarViews: [temporalColorVar[0].createView(), temporalColorVar[1].createView()],
      temporalMoments,
      temporalMomentsViews: [temporalMoments[0].createView(), temporalMoments[1].createView()],
      atrousPingPong,
      atrousViews: [atrousPingPong[0].createView(), atrousPingPong[1].createView()],
      temporalUniformBuf,
      varianceUniformBuf,
      atrousUniformBufs,
      dispose() {
        temporalColorVar[0].destroy();
        temporalColorVar[1].destroy();
        temporalMoments[0].destroy();
        temporalMoments[1].destroy();
        atrousPingPong[0].destroy();
        atrousPingPong[1].destroy();
        temporalUniformBuf.destroy();
        varianceUniformBuf.destroy();
        atrousUniformBufs.forEach((b) => b.destroy());
      },
    };
  }

  private ensureSize(canvasW: number, canvasH: number): void {
    const cw = Math.max(2, Math.floor(canvasW));
    const ch = Math.max(2, Math.floor(canvasH));
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }

    const isHalfResAllRT = this.config.upscaleMode === 'half_res_rt';
    const effectiveMainScale = isHalfResAllRT ? 1.0 : this.config.renderScale;
    const effectiveShadowAoScale = isHalfResAllRT ? 0.5 : 1.0;
    const effectiveGiScale = isHalfResAllRT ? 0.5 : this.config.giScale;

    const fw = Math.max(2, Math.floor(cw * effectiveMainScale));
    const fh = Math.max(2, Math.floor(ch * effectiveMainScale));
    const sw = Math.max(2, Math.floor(fw * effectiveShadowAoScale));
    const sh = Math.max(2, Math.floor(fh * effectiveShadowAoScale));
    const gw = Math.max(2, Math.floor(fw * effectiveGiScale));
    const gh = Math.max(2, Math.floor(fh * effectiveGiScale));

    if (
      cw === this.outputWidth &&
      ch === this.outputHeight &&
      fw === this.fullWidth &&
      fh === this.fullHeight &&
      sw === this.shadowAoWidth &&
      sh === this.shadowAoHeight &&
      gw === this.giWidth &&
      gh === this.giHeight
    ) {
      return;
    }

    this.disposeSizeDependentResources();

    this.outputWidth = cw;
    this.outputHeight = ch;
    this.fullWidth = fw;
    this.fullHeight = fh;
    this.shadowAoWidth = sw;
    this.shadowAoHeight = sh;
    this.giWidth = gw;
    this.giHeight = gh;

    this.depthTexture = this.device.createTexture({
      size: [fw, fh],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();

    this.gBuffers = [
      this.createGBufferSet(fw, fh),
      this.createGBufferSet(fw, fh),
    ];

    this.compositeTex = this.device.createTexture({
      size: [fw, fh],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.compositeView = this.compositeTex.createView();

    const storageUsage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;

    this.easuOutTex = this.device.createTexture({
      size: [cw, ch],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.easuOutView = this.easuOutTex.createView();

    const tsr0 = this.device.createTexture({
      size: [cw, ch],
      format: 'rgba16float',
      usage: storageUsage,
    });
    const tsr1 = this.device.createTexture({
      size: [cw, ch],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.tsrHistoryTex = [tsr0, tsr1];
    this.tsrHistoryViews = [tsr0.createView(), tsr1.createView()];

    const lowTaa0 = this.device.createTexture({
      size: [fw, fh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    const lowTaa1 = this.device.createTexture({
      size: [fw, fh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.lowTaaHistoryTex = [lowTaa0, lowTaa1];
    this.lowTaaHistoryViews = [lowTaa0.createView(), lowTaa1.createView()];

    this.aaOutTex = this.device.createTexture({ size: [cw, ch], format: 'rgba16float', usage: storageUsage });
    this.aaOutView = this.aaOutTex.createView();
    this.smaaEdgesTex = this.device.createTexture({ size: [cw, ch], format: 'rgba16float', usage: storageUsage });
    this.smaaEdgesView = this.smaaEdgesTex.createView();
    this.smaaWeightsTex = this.device.createTexture({ size: [cw, ch], format: 'rgba16float', usage: storageUsage });
    this.smaaWeightsView = this.smaaWeightsTex.createView();

    this.lowAaOutTex = this.device.createTexture({ size: [fw, fh], format: 'rgba16float', usage: storageUsage });
    this.lowAaOutView = this.lowAaOutTex.createView();
    this.lowSmaaEdgesTex = this.device.createTexture({ size: [fw, fh], format: 'rgba16float', usage: storageUsage });
    this.lowSmaaEdgesView = this.lowSmaaEdgesTex.createView();
    this.lowSmaaWeightsTex = this.device.createTexture({ size: [fw, fh], format: 'rgba16float', usage: storageUsage });
    this.lowSmaaWeightsView = this.lowSmaaWeightsTex.createView();

    this.shadowRawTex = this.device.createTexture({
      size: [sw, sh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.shadowRawView = this.shadowRawTex.createView();

    this.aoRawTex = this.device.createTexture({
      size: [sw, sh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.aoRawView = this.aoRawTex.createView();

    this.giRawTex = this.device.createTexture({
      size: [gw, gh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.giRawView = this.giRawTex.createView();

    this.specRawTex = this.device.createTexture({
      size: [gw, gh],
      format: 'rgba16float',
      usage: storageUsage,
    });
    this.specRawView = this.specRawTex.createView();

    this.shadowAoSvgf = this.createSVGFChannel(sw, sh);
    this.giSvgf = this.createSVGFChannel(gw, gh);
    this.specSvgf = this.createSVGFChannel(gw, gh);

    this.needsHistoryReset = true;
    this.needsTsrReset = true;
  }

  private disposeSizeDependentResources(): void {
    this.depthTexture?.destroy();
    this.depthTexture = null;
    this.depthView = null;

    if (this.gBuffers) {
      this.gBuffers[0].dispose();
      this.gBuffers[1].dispose();
      this.gBuffers = null;
    }

    this.compositeTex?.destroy();
    this.compositeTex = null;
    this.compositeView = null;

    this.easuOutTex?.destroy();
    this.easuOutTex = null;
    this.easuOutView = null;

    if (this.tsrHistoryTex) {
      this.tsrHistoryTex[0].destroy();
      this.tsrHistoryTex[1].destroy();
      this.tsrHistoryTex = null;
      this.tsrHistoryViews = null;
    }
    if (this.lowTaaHistoryTex) {
      this.lowTaaHistoryTex[0].destroy();
      this.lowTaaHistoryTex[1].destroy();
      this.lowTaaHistoryTex = null;
      this.lowTaaHistoryViews = null;
    }
    this.aaOutTex?.destroy();
    this.smaaEdgesTex?.destroy();
    this.smaaWeightsTex?.destroy();
    this.lowAaOutTex?.destroy();
    this.lowSmaaEdgesTex?.destroy();
    this.lowSmaaWeightsTex?.destroy();
    this.aaOutTex = null;
    this.aaOutView = null;
    this.smaaEdgesTex = null;
    this.smaaEdgesView = null;
    this.smaaWeightsTex = null;
    this.smaaWeightsView = null;
    this.lowAaOutTex = null;
    this.lowAaOutView = null;
    this.lowSmaaEdgesTex = null;
    this.lowSmaaEdgesView = null;
    this.lowSmaaWeightsTex = null;
    this.lowSmaaWeightsView = null;

    this.shadowRawTex?.destroy();
    this.aoRawTex?.destroy();
    this.giRawTex?.destroy();
    this.specRawTex?.destroy();
    this.shadowRawTex = null;
    this.aoRawTex = null;
    this.giRawTex = null;
    this.specRawTex = null;

    this.shadowAoSvgf?.dispose();
    this.giSvgf?.dispose();
    this.specSvgf?.dispose();
    this.shadowAoSvgf = null;
    this.giSvgf = null;
    this.specSvgf = null;
  }

  private writeRTUniform(
    buf: GPUBuffer,
    camera: THREE.PerspectiveCamera,
    light: MainLightConfig,
    outW: number,
    outH: number
  ): void {
    const ab = new ArrayBuffer(112);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);

    const camPos = camera.position;
    this.lightColorLinear.set(light.color);
    const isSun = light.type === 'sun';

    // cameraPos_frame
    f32[0] = camPos.x;
    f32[1] = camPos.y;
    f32[2] = camPos.z;
    f32[3] = this.frameCounter;

    // lightPos_radius (for sun: normalized direction TO sun + angular radius in radians)
    if (isSun) {
      const azim = THREE.MathUtils.degToRad(light.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunElevation, 2, 89));
      const cosE = Math.cos(elev);
      f32[4] = cosE * Math.sin(azim);
      f32[5] = Math.sin(elev);
      f32[6] = cosE * Math.cos(azim);
      f32[7] = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunAngularRadius, 0.15, 12));
    } else {
      f32[4] = light.x;
      f32[5] = light.y;
      f32[6] = light.z;
      f32[7] = light.radius;
    }

    // lightColor_intensity
    f32[8] = this.lightColorLinear.r;
    f32[9] = this.lightColorLinear.g;
    f32[10] = this.lightColorLinear.b;
    f32[11] = light.intensity;

    // rtParams0: aoRadius, envIntensity, fireflyClamp, giScaleInv
    f32[12] = this.config.aoRadius;
    f32[13] = light.skyIntensity;
    f32[14] = 20.0;
    f32[15] = 1.0 / this.config.giScale;

    // rtCounts: shadowSpp, aoSpp, giBounces, giSpp
    u32[16] = Math.max(1, Math.floor(this.config.shadowSpp));
    u32[17] = Math.max(1, Math.floor(this.config.aoSpp));
    u32[18] = Math.max(1, Math.floor(this.config.giBounces));
    u32[19] = Math.max(1, Math.floor(this.config.giSpp));

    // fullRes_outRes
    u32[20] = this.fullWidth;
    u32[21] = this.fullHeight;
    u32[22] = outW;
    u32[23] = outH;

    // sceneFlags: lightType (0=point, 1=sun), skyMode (0=studio, 1=daylight), cloudCoverage*1000
    u32[24] = isSun ? 1 : 0;
    u32[25] = light.skyMode === 'daylight' ? 1 : 0;
    u32[26] = Math.round(THREE.MathUtils.clamp(light.cloudCoverage, 0, 1) * 1000);
    u32[27] = 0;

    this.device.queue.writeBuffer(buf, 0, ab);
  }

  private writeSVGFUniform(
    buf: GPUBuffer,
    sigW: number,
    sigH: number,
    mode: number,
    reset: boolean,
    camMoving: boolean,
    lightMoving: boolean,
    stepSize: number,
    phiColorOverride?: number
  ): void {
    const ab = new ArrayBuffer(128);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);

    // prevViewProj (16 floats = 64 bytes)
    f32.set(this.prevViewProj.elements, 0);

    // resInfo (uvec4)
    u32[16] = this.fullWidth;
    u32[17] = this.fullHeight;
    u32[18] = sigW;
    u32[19] = sigH;

    // flags (uvec4)
    u32[20] = reset ? 1 : 0;
    u32[21] = camMoving ? 1 : 0;
    u32[22] = lightMoving ? 1 : 0;
    u32[23] = mode;

    // params0 (vec4): temporalAlphaMin, maxHistory, phiColor, phiNormal
    f32[24] = this.config.temporalAlphaMin;
    f32[25] = 512.0;
    f32[26] = phiColorOverride ?? this.config.phiColor;
    f32[27] = this.config.phiNormal;

    // params1 (vec4): phiDepth, stepSize, adaptiveConverge, unused
    f32[28] = this.config.phiDepth;
    f32[29] = stepSize;
    f32[30] = this.config.adaptiveConverge ? 1.0 : 0.0;
    f32[31] = 0.0;

    this.device.queue.writeBuffer(buf, 0, ab);
  }

  private runSVGFChannel(
    encoder: GPUCommandEncoder,
    channel: SVGFChannelResources,
    rawViewA: GPUTextureView,
    rawViewB: GPUTextureView,
    currGBuf: GBufferSet,
    prevGBuf: GBufferSet,
    currIdx: number,
    prevIdx: number,
    mode: number,
    camMoving: boolean,
    lightMoving: boolean,
    iterations: number,
    phiColorOverride?: number
  ): GPUTextureView {
    const wgX = Math.ceil(channel.width / 8);
    const wgY = Math.ceil(channel.height / 8);

    // Temporal Reprojection Pass
    this.writeSVGFUniform(
      channel.temporalUniformBuf,
      channel.width,
      channel.height,
      mode,
      this.needsHistoryReset || !this.config.enableSVGF,
      camMoving,
      lightMoving,
      1,
      phiColorOverride
    );

    const tempBG = this.device.createBindGroup({
      layout: this.svgfTemporalBGL,
      entries: [
        { binding: 0, resource: { buffer: channel.temporalUniformBuf } },
        { binding: 1, resource: rawViewA },
        { binding: 2, resource: rawViewB },
        { binding: 3, resource: currGBuf.posDepthView },
        { binding: 4, resource: currGBuf.normalRoughView },
        { binding: 5, resource: currGBuf.albedoMatView },
        { binding: 6, resource: prevGBuf.posDepthView },
        { binding: 7, resource: prevGBuf.normalRoughView },
        { binding: 8, resource: prevGBuf.albedoMatView },
        { binding: 9, resource: channel.temporalColorVarViews[prevIdx] },
        { binding: 10, resource: channel.temporalMomentsViews[prevIdx] },
        { binding: 11, resource: channel.temporalColorVarViews[currIdx] },
        { binding: 12, resource: channel.temporalMomentsViews[currIdx] },
      ],
    });

    const tempPass = encoder.beginComputePass();
    tempPass.setPipeline(this.svgfTemporalPipeline);
    tempPass.setBindGroup(0, tempBG);
    tempPass.dispatchWorkgroups(wgX, wgY);
    tempPass.end();
    this.lastDispatchCount++;

    if (!this.config.enableSVGF || iterations <= 0) {
      return channel.temporalColorVarViews[currIdx];
    }

    // Spatial Variance Init Pass -> writes into atrousPingPong[0]
    this.writeSVGFUniform(
      channel.varianceUniformBuf,
      channel.width,
      channel.height,
      mode,
      false,
      camMoving,
      lightMoving,
      1,
      phiColorOverride
    );

    const varBG = this.device.createBindGroup({
      layout: this.svgfSpatialBGL,
      entries: [
        { binding: 0, resource: { buffer: channel.varianceUniformBuf } },
        { binding: 1, resource: channel.temporalColorVarViews[currIdx] },
        { binding: 2, resource: channel.temporalMomentsViews[currIdx] },
        { binding: 3, resource: currGBuf.posDepthView },
        { binding: 4, resource: currGBuf.normalRoughView },
        { binding: 5, resource: currGBuf.albedoMatView },
        { binding: 6, resource: channel.atrousViews[0] },
      ],
    });

    const varPass = encoder.beginComputePass();
    varPass.setPipeline(this.svgfVariancePipeline);
    varPass.setBindGroup(0, varBG);
    varPass.dispatchWorkgroups(wgX, wgY);
    varPass.end();
    this.lastDispatchCount++;

    // Atrous Wavelet Iterations (step = 1, 2, 4, 8, 16)
    let readIdx = 0;
    const iters = Math.min(Math.max(Math.floor(iterations), 1), 5);
    for (let i = 0; i < iters; i++) {
      const writeIdx = 1 - readIdx;
      const uBuf = channel.atrousUniformBufs[i];
      this.writeSVGFUniform(
        uBuf,
        channel.width,
        channel.height,
        mode,
        false,
        camMoving,
        lightMoving,
        1 << i,
        phiColorOverride
      );

      const atrousBG = this.device.createBindGroup({
        layout: this.svgfSpatialBGL,
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: channel.atrousViews[readIdx] },
          { binding: 2, resource: channel.temporalMomentsViews[currIdx] },
          { binding: 3, resource: currGBuf.posDepthView },
          { binding: 4, resource: currGBuf.normalRoughView },
          { binding: 5, resource: currGBuf.albedoMatView },
          { binding: 6, resource: channel.atrousViews[writeIdx] },
        ],
      });

      const aPass = encoder.beginComputePass();
      aPass.setPipeline(this.svgfAtrousPipeline);
      aPass.setBindGroup(0, atrousBG);
      aPass.dispatchWorkgroups(wgX, wgY);
      aPass.end();
      this.lastDispatchCount++;

      readIdx = writeIdx;
    }

    return channel.atrousViews[readIdx];
  }

  private runFxaaPass(
    encoder: GPUCommandEncoder,
    inputView: GPUTextureView,
    outputView: GPUTextureView,
    width: number,
    height: number
  ): void {
    const bg = this.device.createBindGroup({
      layout: this.fxaaBGL,
      entries: [
        { binding: 0, resource: inputView },
        { binding: 1, resource: this.linearClampSampler },
        { binding: 2, resource: outputView },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.fxaaPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
    this.lastDispatchCount++;
  }

  private runSmaaPass(
    encoder: GPUCommandEncoder,
    inputView: GPUTextureView,
    edgesView: GPUTextureView,
    weightsView: GPUTextureView,
    outputView: GPUTextureView,
    width: number,
    height: number
  ): void {
    const wgX = Math.ceil(width / 8);
    const wgY = Math.ceil(height / 8);

    const edgeBG = this.device.createBindGroup({
      layout: this.smaaEdgeBGL,
      entries: [
        { binding: 0, resource: inputView },
        { binding: 1, resource: edgesView },
      ],
    });
    const edgePass = encoder.beginComputePass();
    edgePass.setPipeline(this.smaaEdgePipeline);
    edgePass.setBindGroup(0, edgeBG);
    edgePass.dispatchWorkgroups(wgX, wgY);
    edgePass.end();
    this.lastDispatchCount++;

    const weightBG = this.device.createBindGroup({
      layout: this.smaaWeightBGL,
      entries: [
        { binding: 0, resource: edgesView },
        { binding: 1, resource: weightsView },
      ],
    });
    const weightPass = encoder.beginComputePass();
    weightPass.setPipeline(this.smaaWeightPipeline);
    weightPass.setBindGroup(0, weightBG);
    weightPass.dispatchWorkgroups(wgX, wgY);
    weightPass.end();
    this.lastDispatchCount++;

    const blendBG = this.device.createBindGroup({
      layout: this.smaaBlendBGL,
      entries: [
        { binding: 0, resource: inputView },
        { binding: 1, resource: weightsView },
        { binding: 2, resource: this.linearClampSampler },
        { binding: 3, resource: outputView },
      ],
    });
    const blendPass = encoder.beginComputePass();
    blendPass.setPipeline(this.smaaBlendPipeline);
    blendPass.setBindGroup(0, blendBG);
    blendPass.dispatchWorkgroups(wgX, wgY);
    blendPass.end();
    this.lastDispatchCount++;
  }

  private runTsrResolvePass(
    encoder: GPUCommandEncoder,
    camera: THREE.PerspectiveCamera,
    lowColorView: GPUTextureView,
    lowPosDepthView: GPUTextureView,
    prevHistView: GPUTextureView,
    outHistView: GPUTextureView,
    inW: number,
    inH: number,
    outW: number,
    outH: number,
    jitterLowX: number,
    jitterLowY: number,
    resetHistory: boolean,
    cameraMoved: boolean
  ): void {
    const tsrAb = new ArrayBuffer(224);
    const tf32 = new Float32Array(tsrAb);
    const tu32 = new Uint32Array(tsrAb);
    tf32.set(this.prevUnjitteredViewProj.elements, 0);
    tf32.set(camera.projectionMatrixInverse.elements, 16);
    tf32.set(camera.matrixWorld.elements, 32);
    tu32[48] = inW;
    tu32[49] = inH;
    tu32[50] = outW;
    tu32[51] = outH;
    tf32[52] = jitterLowX;
    tf32[53] = jitterLowY;
    tf32[54] = resetHistory ? 1.0 : 0.0;
    tf32[55] = cameraMoved ? 1.0 : 0.0;
    this.device.queue.writeBuffer(this.tsrUniformBuf, 0, tsrAb);

    const tsrBG = this.device.createBindGroup({
      layout: this.tsrResolveBGL,
      entries: [
        { binding: 0, resource: { buffer: this.tsrUniformBuf } },
        { binding: 1, resource: lowColorView },
        { binding: 2, resource: lowPosDepthView },
        { binding: 3, resource: prevHistView },
        { binding: 4, resource: this.linearClampSampler },
        { binding: 5, resource: outHistView },
      ],
    });
    const tsrPass = encoder.beginComputePass();
    tsrPass.setPipeline(this.tsrResolvePipeline);
    tsrPass.setBindGroup(0, tsrBG);
    tsrPass.dispatchWorkgroups(Math.ceil(outW / 8), Math.ceil(outH / 8));
    tsrPass.end();
    this.lastDispatchCount++;
  }

  public render(
    camera: THREE.PerspectiveCamera,
    lightConfig: MainLightConfig,
    canvasWidth: number,
    canvasHeight: number,
    forceLightMoving = false
  ): void {
    if (!this.initialized || !this.packedScene || !this.gbufBindGroup || !this.rtSceneBindGroup) {
      return;
    }

    this.ensureSize(canvasWidth, canvasHeight);
    if (
      !this.gBuffers ||
      !this.depthView ||
      !this.compositeView ||
      !this.easuOutView ||
      !this.tsrHistoryViews ||
      !this.lowTaaHistoryViews ||
      !this.aaOutView ||
      !this.smaaEdgesView ||
      !this.smaaWeightsView ||
      !this.lowAaOutView ||
      !this.lowSmaaEdgesView ||
      !this.lowSmaaWeightsView ||
      !this.shadowRawView ||
      !this.aoRawView ||
      !this.giRawView ||
      !this.specRawView ||
      !this.shadowAoSvgf ||
      !this.giSvgf ||
      !this.specSvgf
    ) {
      return;
    }

    camera.updateMatrixWorld();
    const cameraMoved =
      !this.lastCameraWorld.equals(camera.matrixWorld) ||
      !this.lastCameraProj.equals(camera.projectionMatrix);
    if (cameraMoved) {
      this.lastCameraWorld.copy(camera.matrixWorld);
      this.lastCameraProj.copy(camera.projectionMatrix);
    }

    const lightMoving = forceLightMoving || performance.now() < this.lightDirtyUntil;

    this.frameCounter++;
    const viewMode = this.config.viewMode;
    const isColorView = viewMode !== 'gbuffer';
    const aaMode = this.config.aaMode;
    const useTSR = this.config.upscaleMode === 'tsr' && isColorView;
    const wantsTaa = aaMode === 'taa' || aaMode === 'taa_smaa';
    const useTemporalJitter = isColorView && (useTSR || wantsTaa);

    let jitterLowX = 0;
    let jitterLowY = 0;
    this.jitteredProjGL.copy(camera.projectionMatrix);
    if (useTemporalJitter) {
      const hIdx = (this.frameCounter % 16) + 1;
      jitterLowX = halton(hIdx, 2) - 0.5;
      jitterLowY = halton(hIdx, 3) - 0.5;
      this.jitteredProjGL.elements[8] += (jitterLowX * 2.0) / this.fullWidth;
      this.jitteredProjGL.elements[9] += (-jitterLowY * 2.0) / this.fullHeight;
    }
    this.jitteredInvProjGL.copy(this.jitteredProjGL).invert();

    this.viewMatrix.copy(camera.matrixWorld).invert();
    this.webgpuProj.multiplyMatrices(OPENGL_TO_WEBGPU_Z, this.jitteredProjGL);
    this.currViewProj.multiplyMatrices(this.webgpuProj, this.viewMatrix);

    this.webgpuUnjitteredProj.multiplyMatrices(OPENGL_TO_WEBGPU_Z, camera.projectionMatrix);
    this.currUnjitteredViewProj.multiplyMatrices(this.webgpuUnjitteredProj, this.viewMatrix);

    if (this.needsHistoryReset) {
      this.prevViewProj.copy(this.currViewProj);
      this.prevUnjitteredViewProj.copy(this.currUnjitteredViewProj);
    }

    this.lastDispatchCount = 0;
    this.lastRasterDrawCalls = 1;

    const prevIdx = this.pingPongIndex;
    const currIdx = 1 - this.pingPongIndex;
    const currGBuf = this.gBuffers[currIdx];
    const prevGBuf = this.gBuffers[prevIdx];

    const encoder = this.device.createCommandEncoder();
    const isDDGI = this.giBackend === 'ddgi' && this.ddgiVolume !== null;
    const isLumen = this.giBackend === 'lumen' && this.lumenVolume !== null;
    const shadowModeInt = isDDGI
      ? this.ddgiConfig.shadowMode === 'rt'
        ? 1
        : this.ddgiConfig.shadowMode === 'raster'
          ? 2
          : 0
      : isLumen
        ? this.lumenConfig.shadowMode === 'rt'
          ? 1
          : this.lumenConfig.shadowMode === 'raster'
            ? 2
            : 0
        : this.config.enableShadow
          ? 1
          : 0;
    const aoEnabled = isDDGI
      ? this.ddgiConfig.enableAO
      : isLumen
        ? this.lumenConfig.enableAO
        : this.config.enableAO;
    const specModeInt = isDDGI
      ? this.ddgiConfig.specularMode === 'rt'
        ? 1
        : this.ddgiConfig.specularMode === 'raster_env'
          ? 2
          : 0
      : isLumen
        ? this.lumenConfig.specularMode === 'rt'
          ? 1
          : this.lumenConfig.specularMode === 'raster_env'
            ? 2
            : 0
        : this.config.enableSpecular
          ? 1
          : 0;

    const needGI =
      this.config.enableGI && (viewMode === 'final' || viewMode === 'rt_gi');
    const lumenNeedsRasterShadow =
      isLumen &&
      (needGI || this.lumenConfig.showProbes) &&
      (this.lumenConfig.shadowMode === 'raster' || this.lumenConfig.traceMode === 'ssrt_only');

    // =========================================================================
    // STAGE 0 (Optional): Hardware Rasterized Shadow Map Pass (Zero Ray Tracing)
    // =========================================================================
    if (
      this.rasterShadowMap &&
      ((shadowModeInt === 2 && (viewMode === 'final' || viewMode === 'rt_shadow')) ||
        lumenNeedsRasterShadow)
    ) {
      this.lastRasterDrawCalls += this.rasterShadowMap.render(
        encoder,
        this.packedScene,
        lightConfig
      );
    }

    // =========================================================================
    // STAGE 1: Hardware Rasterization G-Buffer Pass (1 Draw Call)
    // =========================================================================
    const gbufU = new Float32Array(20);
    gbufU.set(this.currViewProj.elements, 0);
    gbufU[16] = camera.position.x;
    gbufU[17] = camera.position.y;
    gbufU[18] = camera.position.z;
    gbufU[19] = this.config.specularAA ? 1.0 : 0.0;
    this.device.queue.writeBuffer(this.gbufUniformBuf, 0, gbufU);

    const gbufPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: currGBuf.posDepthView,
          clearValue: { r: 0, g: 0, b: 0, a: -1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: currGBuf.normalRoughView,
          clearValue: { r: 0, g: 1, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: currGBuf.albedoMatView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    gbufPass.setPipeline(this.gbufPipeline);
    gbufPass.setBindGroup(0, this.gbufBindGroup);
    gbufPass.setVertexBuffer(0, this.packedScene.vertexBuffer);
    gbufPass.setIndexBuffer(this.packedScene.indexBuffer, 'uint32');
    gbufPass.drawIndexed(this.packedScene.indexCount);
    gbufPass.end();

    // =========================================================================
    // STAGE 2: Independent Ray Tracing / DDGI Compute Passes
    // =========================================================================
    const shadowAoWgX = Math.ceil(this.shadowAoWidth / 8);
    const shadowAoWgY = Math.ceil(this.shadowAoHeight / 8);
    const giWgX = Math.ceil(this.giWidth / 8);
    const giWgY = Math.ceil(this.giHeight / 8);

    const needShadow =
      shadowModeInt === 1 && (viewMode === 'final' || viewMode === 'rt_shadow');
    const needAO =
      aoEnabled && (viewMode === 'final' || viewMode === 'rt_ao');
    const needSpec =
      specModeInt === 1 && (viewMode === 'final' || viewMode === 'rt_specular');

    const dispatchRT = (
      pipeline: GPUComputePipeline,
      uBuf: GPUBuffer,
      outView: GPUTextureView,
      outW: number,
      outH: number,
      wgX: number,
      wgY: number
    ) => {
      this.writeRTUniform(uBuf, camera, lightConfig, outW, outH);
      const bg = this.device.createBindGroup({
        layout: this.rtPassBGL,
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: currGBuf.posDepthView },
          { binding: 2, resource: currGBuf.normalRoughView },
          { binding: 3, resource: currGBuf.albedoMatView },
          { binding: 4, resource: outView },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.rtSceneBindGroup!);
      pass.setBindGroup(1, bg);
      pass.dispatchWorkgroups(wgX, wgY);
      pass.end();
      this.lastDispatchCount++;
    };

    if (needShadow) {
      dispatchRT(
        this.rtShadowPipeline,
        this.rtShadowUniformBuf,
        this.shadowRawView,
        this.shadowAoWidth,
        this.shadowAoHeight,
        shadowAoWgX,
        shadowAoWgY
      );
    }

    if (needAO) {
      dispatchRT(
        this.rtAoPipeline,
        this.rtAoUniformBuf,
        this.aoRawView,
        this.shadowAoWidth,
        this.shadowAoHeight,
        shadowAoWgX,
        shadowAoWgY
      );
    }

    if (needGI && !isDDGI && !isLumen) {
      dispatchRT(
        this.rtGiPipeline,
        this.rtGiUniformBuf,
        this.giRawView,
        this.giWidth,
        this.giHeight,
        giWgX,
        giWgY
      );
    }

    if (isDDGI && (needGI || this.ddgiConfig.showProbes)) {
      this.lastDispatchCount += this.ddgiVolume!.updateAndSample(
        encoder,
        this.rtSceneBindGroup,
        currGBuf.posDepthView,
        currGBuf.normalRoughView,
        camera,
        lightConfig,
        this.fullWidth,
        this.fullHeight,
        lightMoving,
        this.config.exposure
      );
    }

    if (isLumen && (needGI || this.lumenConfig.showProbes) && this.rasterShadowMap) {
      this.lastDispatchCount += this.lumenVolume!.execute(
        encoder,
        this.rtSceneBindGroup,
        currGBuf.posDepthView,
        currGBuf.normalRoughView,
        currGBuf.albedoMatView,
        prevGBuf.posDepthView,
        prevGBuf.normalRoughView,
        this.rasterShadowMap,
        camera,
        lightConfig,
        this.currViewProj,
        this.prevViewProj,
        this.fullWidth,
        this.fullHeight,
        cameraMoved,
        lightMoving,
        lumenNeedsRasterShadow,
        this.config.exposure
      );
    }

    if (needSpec) {
      dispatchRT(
        this.rtSpecPipeline,
        this.rtSpecUniformBuf,
        this.specRawView,
        this.giWidth,
        this.giHeight,
        giWgX,
        giWgY
      );
    }

    // =========================================================================
    // STAGE 3: SVGF Spatiotemporal Denoising Compute Passes
    // =========================================================================
    const svgfReproject = cameraMoved || useTemporalJitter;
    let finalShadowAoView: GPUTextureView = this.shadowAoSvgf.temporalColorVarViews[currIdx];
    if (needShadow || needAO) {
      if (this.config.enableSVGF) {
        finalShadowAoView = this.runSVGFChannel(
          encoder,
          this.shadowAoSvgf,
          this.shadowRawView,
          this.aoRawView,
          currGBuf,
          prevGBuf,
          currIdx,
          prevIdx,
          1,
          svgfReproject,
          lightMoving,
          Math.min(this.config.atrousIterations, 4)
        );
      } else {
        finalShadowAoView = this.runSVGFChannel(
          encoder,
          this.shadowAoSvgf,
          this.shadowRawView,
          this.aoRawView,
          currGBuf,
          prevGBuf,
          currIdx,
          prevIdx,
          1,
          true,
          true,
          0
        );
      }
    }

    let finalGiView: GPUTextureView = this.giRawView;
    if (isDDGI) {
      finalGiView = this.ddgiVolume!.getOutputView() ?? this.giRawView;
    } else if (isLumen) {
      finalGiView = this.lumenVolume!.getOutputView() ?? this.giRawView;
    } else if (needGI) {
      if (this.config.enableSVGF) {
        finalGiView = this.runSVGFChannel(
          encoder,
          this.giSvgf,
          this.giRawView,
          this.giRawView,
          currGBuf,
          prevGBuf,
          currIdx,
          prevIdx,
          0,
          svgfReproject,
          lightMoving,
          this.config.atrousIterations,
          this.config.phiColor * 1.25
        );
      } else {
        finalGiView = this.giRawView;
      }
    }

    let finalSpecView: GPUTextureView = this.specRawView;
    if (needSpec) {
      if (this.config.enableSVGF) {
        finalSpecView = this.runSVGFChannel(
          encoder,
          this.specSvgf,
          this.specRawView,
          this.specRawView,
          currGBuf,
          prevGBuf,
          currIdx,
          prevIdx,
          2,
          svgfReproject,
          lightMoving,
          Math.min(this.config.atrousIterations, 3),
          this.config.phiColor * 0.8
        );
      } else {
        finalSpecView = this.specRawView;
      }
    }

    // =========================================================================
    // STAGE 4: PBR Hybrid Composite Render Pass -> compositeTex (rgba16float)
    // =========================================================================
    const compAb = new ArrayBuffer(304);
    const cf32 = new Float32Array(compAb);
    const cu32 = new Uint32Array(compAb);

    cf32.set(camera.matrixWorld.elements, 0);
    cf32.set(this.jitteredInvProjGL.elements, 16);
    if (this.rasterShadowMap) {
      cf32.set(this.rasterShadowMap.state.dirViewProj.elements, 32);
    }

    this.lightColorLinear.set(lightConfig.color);
    const isSun = lightConfig.type === 'sun';
    // lightPos_rad (offset 192 -> f32[48..51])
    if (isSun) {
      const azim = THREE.MathUtils.degToRad(lightConfig.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(lightConfig.sunElevation, 2, 89));
      const cosE = Math.cos(elev);
      cf32[48] = cosE * Math.sin(azim);
      cf32[49] = Math.sin(elev);
      cf32[50] = cosE * Math.cos(azim);
      cf32[51] = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(lightConfig.sunAngularRadius, 0.15, 12));
    } else {
      cf32[48] = lightConfig.x;
      cf32[49] = lightConfig.y;
      cf32[50] = lightConfig.z;
      cf32[51] = lightConfig.radius;
    }

    // lightCol_int (offset 208 -> f32[52..55])
    cf32[52] = this.lightColorLinear.r;
    cf32[53] = this.lightColorLinear.g;
    cf32[54] = this.lightColorLinear.b;
    cf32[55] = lightConfig.intensity;

    // resInfo (offset 224 -> u32[56..59])
    cu32[56] = this.fullWidth;
    cu32[57] = this.fullHeight;
    cu32[58] = this.giWidth;
    cu32[59] = this.giHeight;

    // toggles (offset 240 -> u32[60..63])
    cu32[60] = shadowModeInt;
    cu32[61] = aoEnabled ? 1 : 0;
    cu32[62] = this.config.enableGI ? 1 : 0;
    cu32[63] = specModeInt;

    // view_scene (offset 256 -> u32[64..67])
    cu32[64] = HYBRID_VIEW_TO_INT[this.config.viewMode];
    cu32[65] = isSun ? 1 : 0;
    cu32[66] = lightConfig.skyMode === 'daylight' ? 1 : 0;
    cu32[67] = Math.round(THREE.MathUtils.clamp(lightConfig.cloudCoverage, 0, 1) * 1000);

    // params (offset 272 -> f32[68..71]): aoStrength, giIntensity, envIntensity, exposure
    cf32[68] = this.config.aoStrength;
    cf32[69] = isDDGI
      ? this.ddgiConfig.giIntensity
      : isLumen
        ? this.lumenConfig.giIntensity
        : this.config.giIntensity;
    cf32[70] = lightConfig.skyIntensity;
    cf32[71] = this.config.exposure;

    // shadowParams (offset 288 -> f32[72..75])
    const rs = this.rasterShadowMap!.state;
    cf32[72] = rs.dirTexelSize;
    cf32[73] = rs.dirBias;
    cf32[74] = rs.pointNear;
    cf32[75] = rs.pointFar;

    this.device.queue.writeBuffer(this.compositeUniformBuf, 0, compAb);

    const compBG = this.device.createBindGroup({
      layout: this.compositeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.compositeUniformBuf } },
        { binding: 1, resource: currGBuf.posDepthView },
        { binding: 2, resource: currGBuf.normalRoughView },
        { binding: 3, resource: currGBuf.albedoMatView },
        { binding: 4, resource: { buffer: this.packedScene.materialBuffer } },
        { binding: 5, resource: finalShadowAoView },
        { binding: 6, resource: finalGiView },
        { binding: 7, resource: finalSpecView },
        { binding: 8, resource: this.rasterShadowMap!.dirView },
        { binding: 9, resource: this.rasterShadowMap!.pointCubeView },
        { binding: 10, resource: this.rasterShadowMap!.compSampler },
      ],
    });

    const compPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.compositeView,
          clearValue: { r: 0.04, g: 0.05, b: 0.07, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    compPass.setPipeline(this.compositePipeline);
    compPass.setBindGroup(0, compBG);
    compPass.draw(3);
    compPass.end();

    // =========================================================================
    // STAGE 5: Real-Time Super Resolution + Anti-Aliasing (TAA / SMAA / FXAA) + RCAS
    // =========================================================================
    let presentSourceView: GPUTextureView = this.compositeView;
    let enableRcas = false;
    const outWgX = Math.ceil(this.outputWidth / 8);
    const outWgY = Math.ceil(this.outputHeight / 8);
    const tsrReset = this.needsTsrReset || this.needsHistoryReset;

    if (useTSR) {
      // Mode 1: TSR Temporal Super Resolution (includes fixed-sign Halton subpixel accumulation)
      const tsrPrevIdx = this.tsrPingPong;
      const tsrCurrIdx = 1 - this.tsrPingPong;
      this.runTsrResolvePass(
        encoder,
        camera,
        this.compositeView,
        currGBuf.posDepthView,
        this.tsrHistoryViews[tsrPrevIdx],
        this.tsrHistoryViews[tsrCurrIdx],
        this.fullWidth,
        this.fullHeight,
        this.outputWidth,
        this.outputHeight,
        jitterLowX,
        jitterLowY,
        tsrReset,
        cameraMoved
      );
      this.tsrPingPong = tsrCurrIdx;
      this.needsTsrReset = false;
      presentSourceView = this.tsrHistoryViews[tsrCurrIdx];

      // Optional post-TSR spatial AA polish (SMAA / FXAA) before RCAS
      if (aaMode === 'smaa' || aaMode === 'taa_smaa') {
        this.runSmaaPass(
          encoder,
          presentSourceView,
          this.smaaEdgesView,
          this.smaaWeightsView,
          this.aaOutView,
          this.outputWidth,
          this.outputHeight
        );
        presentSourceView = this.aaOutView;
      } else if (aaMode === 'fxaa') {
        this.runFxaaPass(
          encoder,
          presentSourceView,
          this.aaOutView,
          this.outputWidth,
          this.outputHeight
        );
        presentSourceView = this.aaOutView;
      }
      enableRcas = this.config.rcasSharpness > 0.01;
    } else if (this.config.upscaleMode === 'fsr1' && isColorView) {
      // Mode 2: AMD FSR 1.0 (Per official AMD spec: apply AA BEFORE EASU so EASU never magnifies jaggies!)
      let easuInputView: GPUTextureView = this.compositeView;
      if (wantsTaa) {
        // Render-resolution TAA before EASU (official AMD FSR 1.0 recommended pipeline)
        const lowPrevIdx = this.lowTaaPingPong;
        const lowCurrIdx = 1 - this.lowTaaPingPong;
        this.runTsrResolvePass(
          encoder,
          camera,
          this.compositeView,
          currGBuf.posDepthView,
          this.lowTaaHistoryViews[lowPrevIdx],
          this.lowTaaHistoryViews[lowCurrIdx],
          this.fullWidth,
          this.fullHeight,
          this.fullWidth,
          this.fullHeight,
          jitterLowX,
          jitterLowY,
          tsrReset,
          cameraMoved
        );
        this.lowTaaPingPong = lowCurrIdx;
        this.needsTsrReset = false;
        easuInputView = this.lowTaaHistoryViews[lowCurrIdx];
      } else if (aaMode === 'smaa') {
        this.runSmaaPass(
          encoder,
          this.compositeView,
          this.lowSmaaEdgesView,
          this.lowSmaaWeightsView,
          this.lowAaOutView,
          this.fullWidth,
          this.fullHeight
        );
        easuInputView = this.lowAaOutView;
      } else if (aaMode === 'fxaa') {
        this.runFxaaPass(
          encoder,
          this.compositeView,
          this.lowAaOutView,
          this.fullWidth,
          this.fullHeight
        );
        easuInputView = this.lowAaOutView;
      }

      const easuU = new Uint32Array([
        this.fullWidth,
        this.fullHeight,
        this.outputWidth,
        this.outputHeight,
      ]);
      this.device.queue.writeBuffer(this.fsrEasuUniformBuf, 0, easuU);

      const easuBG = this.device.createBindGroup({
        layout: this.fsrEasuBGL,
        entries: [
          { binding: 0, resource: { buffer: this.fsrEasuUniformBuf } },
          { binding: 1, resource: easuInputView },
          { binding: 2, resource: this.easuOutView },
        ],
      });
      const easuPass = encoder.beginComputePass();
      easuPass.setPipeline(this.fsrEasuPipeline);
      easuPass.setBindGroup(0, easuBG);
      easuPass.dispatchWorkgroups(outWgX, outWgY);
      easuPass.end();
      this.lastDispatchCount++;

      presentSourceView = this.easuOutView;
      // If TAA+SMAA is selected with FSR 1.0, also polish the upscaled output with SMAA before RCAS
      if (aaMode === 'taa_smaa') {
        this.runSmaaPass(
          encoder,
          presentSourceView,
          this.smaaEdgesView,
          this.smaaWeightsView,
          this.aaOutView,
          this.outputWidth,
          this.outputHeight
        );
        presentSourceView = this.aaOutView;
      }
      enableRcas = this.config.rcasSharpness > 0.01;
    } else if (isColorView) {
      // Native 100% ('none') or Mode 3 ('half_res_rt'): apply chosen AA directly!
      if (wantsTaa) {
        const tsrPrevIdx = this.tsrPingPong;
        const tsrCurrIdx = 1 - this.tsrPingPong;
        this.runTsrResolvePass(
          encoder,
          camera,
          this.compositeView,
          currGBuf.posDepthView,
          this.tsrHistoryViews[tsrPrevIdx],
          this.tsrHistoryViews[tsrCurrIdx],
          this.fullWidth,
          this.fullHeight,
          this.outputWidth,
          this.outputHeight,
          jitterLowX,
          jitterLowY,
          tsrReset,
          cameraMoved
        );
        this.tsrPingPong = tsrCurrIdx;
        this.needsTsrReset = false;
        presentSourceView = this.tsrHistoryViews[tsrCurrIdx];

        if (aaMode === 'taa_smaa') {
          this.runSmaaPass(
            encoder,
            presentSourceView,
            this.smaaEdgesView,
            this.smaaWeightsView,
            this.aaOutView,
            this.outputWidth,
            this.outputHeight
          );
          presentSourceView = this.aaOutView;
        }
        enableRcas = this.config.rcasSharpness > 0.01;
      } else if (aaMode === 'smaa') {
        this.runSmaaPass(
          encoder,
          this.compositeView,
          this.lowSmaaEdgesView,
          this.lowSmaaWeightsView,
          this.lowAaOutView,
          this.fullWidth,
          this.fullHeight
        );
        presentSourceView = this.lowAaOutView;
        enableRcas = this.config.upscaleMode === 'half_res_rt' && this.config.rcasSharpness > 0.01;
      } else if (aaMode === 'fxaa') {
        this.runFxaaPass(
          encoder,
          this.compositeView,
          this.lowAaOutView,
          this.fullWidth,
          this.fullHeight
        );
        presentSourceView = this.lowAaOutView;
        enableRcas = this.config.upscaleMode === 'half_res_rt' && this.config.rcasSharpness > 0.01;
      } else {
        presentSourceView = this.compositeView;
        enableRcas = this.config.upscaleMode === 'half_res_rt' && this.config.rcasSharpness > 0.01;
      }
    }

    const presU = new Float32Array([
      enableRcas ? 1.0 : 0.0,
      this.config.rcasSharpness,
      0.0,
      0.5,
    ]);
    this.device.queue.writeBuffer(this.presentUniformBuf, 0, presU);

    const presBG = this.device.createBindGroup({
      layout: this.presentRcasBGL,
      entries: [
        { binding: 0, resource: { buffer: this.presentUniformBuf } },
        { binding: 1, resource: presentSourceView },
        { binding: 2, resource: this.linearClampSampler },
      ],
    });

    const swapView = this.context.getCurrentTexture().createView();
    const presPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          clearValue: { r: 0.04, g: 0.05, b: 0.07, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    presPass.setPipeline(this.presentRcasPipeline);
    presPass.setBindGroup(0, presBG);
    presPass.draw(3);
    presPass.end();

    // STAGE 6: Optional 3D DDGI Debug Probe Spheres / Lumen Screen Probe Overlay
    if (isDDGI && this.ddgiConfig.showProbes && viewMode !== 'gbuffer') {
      this.ddgiVolume!.renderDebugProbes(
        encoder,
        swapView,
        currGBuf.posDepthView,
        this.canvas.width,
        this.canvas.height,
        this.fullWidth,
        this.fullHeight,
        this.currViewProj,
        this.config.exposure
      );
    } else if (isLumen && this.lumenConfig.showProbes && viewMode !== 'gbuffer') {
      this.lumenVolume!.renderDebugOverlay(encoder, swapView);
    }

    this.device.queue.submit([encoder.finish()]);

    this.prevViewProj.copy(this.currViewProj);
    this.prevUnjitteredViewProj.copy(this.currUnjitteredViewProj);
    this.pingPongIndex = currIdx;
    this.needsHistoryReset = false;
  }

  public dispose(): void {
    this.ddgiVolume?.dispose();
    this.lumenVolume?.dispose();
    this.rasterShadowMap?.dispose();
    this.packedScene?.dispose();
    this.disposeSizeDependentResources();
    this.gbufUniformBuf?.destroy();
    this.rtShadowUniformBuf?.destroy();
    this.rtAoUniformBuf?.destroy();
    this.rtGiUniformBuf?.destroy();
    this.rtSpecUniformBuf?.destroy();
    this.compositeUniformBuf?.destroy();
    this.fsrEasuUniformBuf?.destroy();
    this.tsrUniformBuf?.destroy();
    this.presentUniformBuf?.destroy();
  }
}
