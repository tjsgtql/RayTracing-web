import * as THREE from 'three';
import { buildSceneBVH, PackedBVHScene } from '../../bvh/SceneBVHBuilder';
import { MainLightConfig } from '../../scene/SceneManager';
import {
  fullScreenVertexShader,
  pathTraceFragmentShader,
} from './pathTraceShader';
import {
  svgfAtrousFragmentShader,
  svgfDisplayFragmentShader,
  svgfTemporalFragmentShader,
  svgfVarianceInitFragmentShader,
  webglFsrEasuFragmentShader,
  webglFsrRcasFragmentShader,
  webglFxaaFragmentShader,
  webglSmaaBlendFragmentShader,
  webglSmaaEdgeFragmentShader,
  webglSmaaWeightFragmentShader,
} from './svgfShaders';

export type PathTraceRenderMode =
  | 'full'
  | 'rt_shadow'
  | 'rt_ao'
  | 'rt_gi'
  | 'direct_only'
  | 'albedo_normal';

export const RENDER_MODE_TO_INT: Record<PathTraceRenderMode, number> = {
  full: 0,
  rt_shadow: 1,
  rt_ao: 2,
  rt_gi: 3,
  direct_only: 4,
  albedo_normal: 5,
};

export type PathTraceAAMode = 'none' | 'fxaa' | 'smaa';

export interface PathTraceConfig {
  renderMode: PathTraceRenderMode;
  renderScale: number;
  interactiveScale: number;
  samplesPerFrame: number;
  maxSamples: number;
  maxBounces: number;
  aoRadius: number;
  aoBlend: number;
  envIntensity: number;
  exposure: number;
  fireflyClamp: number;
  // SVGF Denoiser settings
  enableSVGF: boolean;
  atrousIterations: number;
  phiColor: number;
  phiNormal: number;
  phiDepth: number;
  temporalAlphaMin: number;
  adaptiveConverge: boolean;
  splitCompare: boolean;
  splitPos: number;
  showVariance: boolean;
  aaMode: PathTraceAAMode;
  enableFsr1: boolean;
  rcasSharpness: number;
}

export class PathTraceRenderer {
  public readonly config: PathTraceConfig = {
    renderMode: 'full',
    renderScale: 1.0,
    interactiveScale: 0.5,
    samplesPerFrame: 1,
    maxSamples: 512,
    maxBounces: 4,
    aoRadius: 1.5,
    aoBlend: 0.0,
    envIntensity: 0.45,
    exposure: 1.0,
    fireflyClamp: 20.0,
    // SVGF defaults tuned for immediate clean output + crisp edges
    enableSVGF: true,
    atrousIterations: 4,
    phiColor: 4.5,
    phiNormal: 128.0,
    phiDepth: 0.06,
    temporalAlphaMin: 0.06,
    adaptiveConverge: true,
    splitCompare: false,
    splitPos: 0.5,
    showVariance: false,
    aaMode: 'smaa',
    enableFsr1: false,
    rcasSharpness: 0.35,
  };

  private renderer: THREE.WebGLRenderer;
  private packedScene: PackedBVHScene | null = null;

  private quadCamera: THREE.OrthographicCamera;
  private traceScene: THREE.Scene;
  private temporalScene: THREE.Scene;
  private varianceScene: THREE.Scene;
  private atrousScene: THREE.Scene;
  private displayScene: THREE.Scene;
  private fxaaScene: THREE.Scene;
  private smaaEdgeScene: THREE.Scene;
  private smaaWeightScene: THREE.Scene;
  private smaaBlendScene: THREE.Scene;
  private easuScene: THREE.Scene;
  private rcasScene: THREE.Scene;

  private traceMaterial: THREE.ShaderMaterial;
  private temporalMaterial: THREE.ShaderMaterial;
  private varianceMaterial: THREE.ShaderMaterial;
  private atrousMaterial: THREE.ShaderMaterial;
  private displayMaterial: THREE.ShaderMaterial;
  private fxaaMaterial: THREE.ShaderMaterial;
  private smaaEdgeMaterial: THREE.ShaderMaterial;
  private smaaWeightMaterial: THREE.ShaderMaterial;
  private smaaBlendMaterial: THREE.ShaderMaterial;
  private easuMaterial: THREE.ShaderMaterial;
  private rcasMaterial: THREE.ShaderMaterial;

  // Ping-pong MRT render targets
  // gBufferTargets[i].textures = [rawIrradiance, normalDepth, albedoMatId]
  private gBufferTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  // temporalTargets[i].textures = [colorVar, momentsHist]
  private temporalTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  // Single-attachment ping-pong buffers for Variance Init + Atrous passes
  private atrousTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private ldrTarget: THREE.WebGLRenderTarget;
  private aaTarget: THREE.WebGLRenderTarget;
  private smaaEdgeTarget: THREE.WebGLRenderTarget;
  private smaaWeightTarget: THREE.WebGLRenderTarget;
  private easuTarget: THREE.WebGLRenderTarget;
  private outWidth = 1;
  private outHeight = 1;

  private pingPongIndex = 0;
  private lastDisplayColorTex: THREE.Texture;

  private frameCounter = 0;
  private sampleCount = 0;
  private needsHardReset = true;
  private needsFilterRefresh = false;
  private lightDirtyUntil = 0;

  private lastCameraWorldMatrix = new THREE.Matrix4();
  private lastCameraProjMatrix = new THREE.Matrix4();
  private prevCameraWorldMatrix = new THREE.Matrix4();
  private prevCameraInvProjMatrix = new THREE.Matrix4();
  private prevViewProjMatrix = new THREE.Matrix4();
  private tempViewMatrix = new THREE.Matrix4();

  private lastCameraMovedTime = 0;
  private isInteractiveRes = false;

  private rtWidth = 1;
  private rtHeight = 1;
  private floatTargetType: THREE.TextureDataType;
  private displayFilter: THREE.MagnificationTextureFilter;

  private lightColorLinear = new THREE.Color();

  constructor(renderer: THREE.WebGLRenderer) {
    this.renderer = renderer;

    const hasFloatRT = !!renderer.extensions.get('EXT_color_buffer_float');
    this.floatTargetType = hasFloatRT ? THREE.FloatType : THREE.HalfFloatType;
    const hasFloatLinear =
      this.floatTargetType === THREE.HalfFloatType
        ? !!renderer.extensions.get('OES_texture_half_float_linear')
        : !!renderer.extensions.get('OES_texture_float_linear');
    this.displayFilter = hasFloatLinear ? THREE.LinearFilter : THREE.NearestFilter;

    this.quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const quadGeo = new THREE.PlaneGeometry(2, 2);

    this.gBufferTargets = [
      this.createMultiTarget(2, 2, 3, THREE.NearestFilter),
      this.createMultiTarget(2, 2, 3, THREE.NearestFilter),
    ];

    this.temporalTargets = [
      this.createMultiTarget(2, 2, 2, this.displayFilter),
      this.createMultiTarget(2, 2, 2, this.displayFilter),
    ];

    this.atrousTargets = [
      this.createSingleTarget(2, 2, this.displayFilter),
      this.createSingleTarget(2, 2, this.displayFilter),
    ];

    this.ldrTarget = new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.aaTarget = new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.smaaEdgeTarget = new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.smaaWeightTarget = new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.easuTarget = new THREE.WebGLRenderTarget(2, 2, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });

    this.lastDisplayColorTex = this.atrousTargets[0].texture;

    // Pass 1: Path Tracing + MRT G-Buffer
    this.traceMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: pathTraceFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uBvh: { value: null },
        uNormalTex: { value: null },
        uUvTex: { value: null },
        uMatIndexTex: { value: null },
        uMaterialsTex: { value: null },
        uAlbedoAtlasTex: { value: null },

        uCameraWorldMatrix: { value: new THREE.Matrix4() },
        uCameraInvProjMatrix: { value: new THREE.Matrix4() },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uFrame: { value: 0 },
        uSamplesPerFrame: { value: 1 },
        uMaxBounces: { value: 4 },
        uRenderMode: { value: 0 },
        uEnableJitter: { value: false },

        uLightPos: { value: new THREE.Vector3() },
        uLightColor: { value: new THREE.Vector3(1, 1, 1) },
        uLightIntensity: { value: 28 },
        uLightRadius: { value: 0.45 },
        uLightType: { value: 0 },
        uSkyMode: { value: 0 },

        uAoRadius: { value: 1.5 },
        uAoBlend: { value: 0.0 },
        uEnvIntensity: { value: 0.45 },
        uCloudCoverage: { value: 0.52 },
        uFireflyClamp: { value: 20.0 },
      },
    });

    // Pass 2: SVGF Temporal Reprojection & Moments Accumulation
    this.temporalMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: svgfTemporalFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uRawIrradianceTex: { value: null },
        uCurrNormalDepthTex: { value: null },
        uCurrAlbedoTex: { value: null },
        uPrevColorVarTex: { value: null },
        uPrevMomentsHistTex: { value: null },
        uPrevNormalDepthTex: { value: null },
        uPrevAlbedoTex: { value: null },

        uResolution: { value: new THREE.Vector2(1, 1) },
        uCameraWorldMatrix: { value: new THREE.Matrix4() },
        uCameraInvProjMatrix: { value: new THREE.Matrix4() },
        uPrevCameraWorldMatrix: { value: new THREE.Matrix4() },
        uPrevCameraInvProjMatrix: { value: new THREE.Matrix4() },
        uPrevViewProjMatrix: { value: new THREE.Matrix4() },

        uEnableSVGF: { value: true },
        uResetHistory: { value: true },
        uCameraMoving: { value: false },
        uLightMoving: { value: false },
        uTemporalAlphaMin: { value: 0.06 },
        uMaxHistory: { value: 512.0 },
      },
    });

    // Pass 3a: Spatial Variance Initialization for low-history disoccluded pixels
    this.varianceMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: svgfVarianceInitFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uColorVarTex: { value: null },
        uMomentsHistTex: { value: null },
        uNormalDepthTex: { value: null },
        uAlbedoTex: { value: null },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uPhiNormal: { value: 128.0 },
        uPhiDepth: { value: 0.06 },
      },
    });

    // Pass 3b: Variance-Guided Atrous Wavelet Spatial Filter
    this.atrousMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: svgfAtrousFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uColorVarTex: { value: null },
        uMomentsHistTex: { value: null },
        uNormalDepthTex: { value: null },
        uAlbedoTex: { value: null },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uStepSize: { value: 1 },
        uPhiColor: { value: 4.5 },
        uPhiNormal: { value: 128.0 },
        uPhiDepth: { value: 0.06 },
        uAdaptiveConverge: { value: true },
      },
    });

    // Pass 4: Remodulation + Split Compare + ACES Display
    this.displayMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: svgfDisplayFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uDenoisedTex: { value: null },
        uRawIrradianceTex: { value: null },
        uAlbedoTex: { value: null },
        uMomentsHistTex: { value: null },
        uExposure: { value: 1.0 },
        uApplyToneMapping: { value: true },
        uSplitCompare: { value: false },
        uSplitPos: { value: 0.5 },
        uShowVariance: { value: false },
      },
    });

    this.traceScene = new THREE.Scene();
    this.traceScene.add(new THREE.Mesh(quadGeo, this.traceMaterial));

    this.temporalScene = new THREE.Scene();
    this.temporalScene.add(new THREE.Mesh(quadGeo, this.temporalMaterial));

    this.varianceScene = new THREE.Scene();
    this.varianceScene.add(new THREE.Mesh(quadGeo, this.varianceMaterial));

    this.atrousScene = new THREE.Scene();
    this.atrousScene.add(new THREE.Mesh(quadGeo, this.atrousMaterial));

    this.displayScene = new THREE.Scene();
    this.displayScene.add(new THREE.Mesh(quadGeo, this.displayMaterial));

    this.fxaaMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglFxaaFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uInputTex: { value: null },
      },
    });
    this.fxaaScene = new THREE.Scene();
    this.fxaaScene.add(new THREE.Mesh(quadGeo, this.fxaaMaterial));

    this.smaaEdgeMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglSmaaEdgeFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uColorTex: { value: null },
      },
    });
    this.smaaEdgeScene = new THREE.Scene();
    this.smaaEdgeScene.add(new THREE.Mesh(quadGeo, this.smaaEdgeMaterial));

    this.smaaWeightMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglSmaaWeightFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uEdgesTex: { value: null },
      },
    });
    this.smaaWeightScene = new THREE.Scene();
    this.smaaWeightScene.add(new THREE.Mesh(quadGeo, this.smaaWeightMaterial));

    this.smaaBlendMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglSmaaBlendFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uColorTex: { value: null },
        uWeightsTex: { value: null },
      },
    });
    this.smaaBlendScene = new THREE.Scene();
    this.smaaBlendScene.add(new THREE.Mesh(quadGeo, this.smaaBlendMaterial));

    this.easuMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglFsrEasuFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uInputTex: { value: null },
        uInputRes: { value: new THREE.Vector2(1, 1) },
        uOutputRes: { value: new THREE.Vector2(1, 1) },
      },
    });
    this.easuScene = new THREE.Scene();
    this.easuScene.add(new THREE.Mesh(quadGeo, this.easuMaterial));

    this.rcasMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: webglFsrRcasFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uInputTex: { value: null },
        uSharpness: { value: 0.55 },
      },
    });
    this.rcasScene = new THREE.Scene();
    this.rcasScene.add(new THREE.Mesh(quadGeo, this.rcasMaterial));
  }

  private createMultiTarget(
    width: number,
    height: number,
    count: number,
    filter: THREE.MagnificationTextureFilter
  ): THREE.WebGLRenderTarget {
    return new THREE.WebGLRenderTarget(width, height, {
      count,
      type: this.floatTargetType,
      format: THREE.RGBAFormat,
      minFilter: filter,
      magFilter: filter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
  }

  private createSingleTarget(
    width: number,
    height: number,
    filter: THREE.MagnificationTextureFilter
  ): THREE.WebGLRenderTarget {
    return new THREE.WebGLRenderTarget(width, height, {
      type: this.floatTargetType,
      format: THREE.RGBAFormat,
      minFilter: filter,
      magFilter: filter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
  }

  public rebuildBVH(geometryRoot: THREE.Object3D): void {
    if (this.packedScene) {
      this.packedScene.dispose();
    }
    this.packedScene = buildSceneBVH(geometryRoot);

    const u = this.traceMaterial.uniforms;
    u.uBvh.value = this.packedScene.bvhUniform;
    u.uNormalTex.value = this.packedScene.normalTex;
    u.uUvTex.value = this.packedScene.uvTex;
    u.uMatIndexTex.value = this.packedScene.materialIndexTex;
    u.uMaterialsTex.value = this.packedScene.materialsTex;
    u.uAlbedoAtlasTex.value = this.packedScene.albedoAtlasTex;

    this.resetAccumulation(false);
  }

  /**
   * Hard reset clears temporal history completely (used for BVH rebuild, mode switch, etc.).
   * When lightOnly = true in SVGF mode, uses fast temporal decay instead of hard flicker reset.
   */
  public resetAccumulation(lightOnly = false): void {
    if (lightOnly && this.config.enableSVGF) {
      this.lightDirtyUntil = performance.now() + 220;
      this.sampleCount = Math.min(this.sampleCount, 4);
      return;
    }
    this.sampleCount = 0;
    this.needsHardReset = true;
    if (lightOnly) {
      this.lastCameraMovedTime = performance.now();
    }
  }

  public invalidateFilter(): void {
    this.needsFilterRefresh = true;
  }

  public getSampleCount(): number {
    return this.sampleCount;
  }

  public getBuildTimeMs(): number | null {
    return this.packedScene ? this.packedScene.buildTimeMs : null;
  }

  public getTriangleCount(): number {
    return this.packedScene ? this.packedScene.triangleCount : 0;
  }

  public getActiveResolution(): { width: number; height: number } {
    return { width: this.rtWidth, height: this.rtHeight };
  }

  private ensureTargetSize(targetWidth: number, targetHeight: number): void {
    const w = Math.max(1, Math.floor(targetWidth));
    const h = Math.max(1, Math.floor(targetHeight));
    if (w === this.rtWidth && h === this.rtHeight) return;

    this.rtWidth = w;
    this.rtHeight = h;
    this.gBufferTargets[0].setSize(w, h);
    this.gBufferTargets[1].setSize(w, h);
    this.temporalTargets[0].setSize(w, h);
    this.temporalTargets[1].setSize(w, h);
    this.atrousTargets[0].setSize(w, h);
    this.atrousTargets[1].setSize(w, h);
    this.ldrTarget.setSize(w, h);
    this.aaTarget.setSize(w, h);
    this.smaaEdgeTarget.setSize(w, h);
    this.smaaWeightTarget.setSize(w, h);
    this.sampleCount = 0;
    this.needsHardReset = true;
  }

  public render(
    camera: THREE.PerspectiveCamera,
    lightConfig: MainLightConfig,
    forceLightMoving = false
  ): void {
    if (!this.packedScene) return;

    camera.updateMatrixWorld();

    const cameraMoved =
      !this.lastCameraWorldMatrix.equals(camera.matrixWorld) ||
      !this.lastCameraProjMatrix.equals(camera.projectionMatrix);

    const now = performance.now();
    if (cameraMoved) {
      this.lastCameraWorldMatrix.copy(camera.matrixWorld);
      this.lastCameraProjMatrix.copy(camera.projectionMatrix);
      this.lastCameraMovedTime = now;
      if (!this.config.enableSVGF) {
        this.sampleCount = 0;
      } else {
        // In SVGF mode, temporal reprojection keeps effective history alive across motion
        this.sampleCount = Math.min(this.sampleCount, 24);
      }
    }

    const isLightMoving = forceLightMoving || now < this.lightDirtyUntil;
    const recentlyInteracted =
      cameraMoved || isLightMoving || now - this.lastCameraMovedTime < 140;

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);

    // Keep stable resolution when SVGF is enabled so temporal history stays 100% intact across motion.
    // Only use dynamic interactive downscaling when SVGF is disabled.
    const activeScale = this.config.enableSVGF
      ? this.config.renderScale
      : recentlyInteracted
        ? Math.min(this.config.renderScale, this.config.interactiveScale)
        : this.config.renderScale;

    if (!this.config.enableSVGF && this.isInteractiveRes && !recentlyInteracted) {
      this.sampleCount = 0;
      this.needsHardReset = true;
    }
    this.isInteractiveRes = recentlyInteracted;

    this.ensureTargetSize(drawSize.x * activeScale, drawSize.y * activeScale);

    const modeInt = RENDER_MODE_TO_INT[this.config.renderMode];
    const shouldDenoise = this.config.enableSVGF && modeInt !== 5;
    const shouldTrace =
      this.needsHardReset ||
      this.needsFilterRefresh ||
      cameraMoved ||
      isLightMoving ||
      this.sampleCount < this.config.maxSamples;

    if (shouldTrace) {
      this.needsFilterRefresh = false;
      this.frameCounter++;
      const sppThisFrame =
        !this.config.enableSVGF && recentlyInteracted
          ? 1
          : this.config.samplesPerFrame;

      this.sampleCount = this.needsHardReset ? 1 : this.sampleCount + 1;

      const prevIdx = this.pingPongIndex;
      const currIdx = 1 - this.pingPongIndex;

      const currGBuf = this.gBufferTargets[currIdx];
      const prevGBuf = this.gBufferTargets[prevIdx];
      const currTemp = this.temporalTargets[currIdx];
      const prevTemp = this.temporalTargets[prevIdx];

      // --- Pass 1: Path Tracing + MRT G-Buffer ---
      const tu = this.traceMaterial.uniforms;
      tu.uCameraWorldMatrix.value.copy(camera.matrixWorld);
      tu.uCameraInvProjMatrix.value.copy(camera.projectionMatrixInverse);
      tu.uResolution.value.set(this.rtWidth, this.rtHeight);
      tu.uFrame.value = this.frameCounter;
      tu.uSamplesPerFrame.value = sppThisFrame;
      tu.uMaxBounces.value = this.config.maxBounces;
      tu.uRenderMode.value = modeInt;
      // Keep pixel centers fixed when SVGF is active so G-Buffer edges stay rock-solid for reprojection
      tu.uEnableJitter.value = !shouldDenoise;

      const isSun = lightConfig.type === 'sun';
      if (isSun) {
        const azim = THREE.MathUtils.degToRad(lightConfig.sunAzimuth);
        const elev = THREE.MathUtils.degToRad(
          THREE.MathUtils.clamp(lightConfig.sunElevation, 2, 89)
        );
        const cosE = Math.cos(elev);
        tu.uLightPos.value.set(
          cosE * Math.sin(azim),
          Math.sin(elev),
          cosE * Math.cos(azim)
        );
        tu.uLightRadius.value = THREE.MathUtils.degToRad(
          THREE.MathUtils.clamp(lightConfig.sunAngularRadius, 0.15, 12)
        );
      } else {
        tu.uLightPos.value.set(lightConfig.x, lightConfig.y, lightConfig.z);
        tu.uLightRadius.value = lightConfig.radius;
      }
      tu.uLightType.value = isSun ? 1 : 0;
      tu.uSkyMode.value = lightConfig.skyMode === 'daylight' ? 1 : 0;
      this.lightColorLinear.set(lightConfig.color);
      tu.uLightColor.value.set(
        this.lightColorLinear.r,
        this.lightColorLinear.g,
        this.lightColorLinear.b
      );
      tu.uLightIntensity.value = lightConfig.intensity;

      tu.uAoRadius.value = this.config.aoRadius;
      tu.uAoBlend.value = this.config.aoBlend;
      tu.uEnvIntensity.value = lightConfig.skyIntensity;
      tu.uCloudCoverage.value = lightConfig.cloudCoverage;
      tu.uFireflyClamp.value = this.config.fireflyClamp;

      this.renderer.setRenderTarget(currGBuf);
      this.renderer.render(this.traceScene, this.quadCamera);

      // --- Pass 2: SVGF Temporal Reprojection & Moments Accumulation ---
      const smu = this.temporalMaterial.uniforms;
      smu.uRawIrradianceTex.value = currGBuf.textures[0];
      smu.uCurrNormalDepthTex.value = currGBuf.textures[1];
      smu.uCurrAlbedoTex.value = currGBuf.textures[2];
      smu.uPrevColorVarTex.value = prevTemp.textures[0];
      smu.uPrevMomentsHistTex.value = prevTemp.textures[1];
      smu.uPrevNormalDepthTex.value = prevGBuf.textures[1];
      smu.uPrevAlbedoTex.value = prevGBuf.textures[2];

      smu.uResolution.value.set(this.rtWidth, this.rtHeight);
      smu.uCameraWorldMatrix.value.copy(camera.matrixWorld);
      smu.uCameraInvProjMatrix.value.copy(camera.projectionMatrixInverse);
      smu.uPrevCameraWorldMatrix.value.copy(this.prevCameraWorldMatrix);
      smu.uPrevCameraInvProjMatrix.value.copy(this.prevCameraInvProjMatrix);
      smu.uPrevViewProjMatrix.value.copy(this.prevViewProjMatrix);

      smu.uEnableSVGF.value = shouldDenoise;
      smu.uResetHistory.value = this.needsHardReset;
      smu.uCameraMoving.value = cameraMoved;
      smu.uLightMoving.value = isLightMoving;
      smu.uTemporalAlphaMin.value = this.config.temporalAlphaMin;
      smu.uMaxHistory.value = this.config.maxSamples;

      this.renderer.setRenderTarget(currTemp);
      this.renderer.render(this.temporalScene, this.quadCamera);

      // --- Pass 3: Variance Init + Multi-Pass Atrous Wavelet Spatial Filter ---
      if (shouldDenoise && this.config.atrousIterations > 0) {
        // Pass 3a: Spatial variance estimation for low-history disoccluded pixels
        const vu = this.varianceMaterial.uniforms;
        vu.uColorVarTex.value = currTemp.textures[0];
        vu.uMomentsHistTex.value = currTemp.textures[1];
        vu.uNormalDepthTex.value = currGBuf.textures[1];
        vu.uAlbedoTex.value = currGBuf.textures[2];
        vu.uResolution.value.set(this.rtWidth, this.rtHeight);
        vu.uPhiNormal.value = this.config.phiNormal;
        vu.uPhiDepth.value = this.config.phiDepth;

        this.renderer.setRenderTarget(this.atrousTargets[0]);
        this.renderer.render(this.varianceScene, this.quadCamera);

        // Pass 3b: Atrous wavelet iterations (step sizes 1, 2, 4, 8, 16)
        const au = this.atrousMaterial.uniforms;
        au.uMomentsHistTex.value = currTemp.textures[1];
        au.uNormalDepthTex.value = currGBuf.textures[1];
        au.uAlbedoTex.value = currGBuf.textures[2];
        au.uResolution.value.set(this.rtWidth, this.rtHeight);
        au.uPhiColor.value = this.config.phiColor;
        au.uPhiNormal.value = this.config.phiNormal;
        au.uPhiDepth.value = this.config.phiDepth;
        au.uAdaptiveConverge.value = this.config.adaptiveConverge;

        let readIdx = 0;
        const iterations = Math.min(Math.max(Math.floor(this.config.atrousIterations), 1), 5);
        for (let i = 0; i < iterations; i++) {
          const writeIdx = 1 - readIdx;
          au.uColorVarTex.value = this.atrousTargets[readIdx].texture;
          au.uStepSize.value = 1 << i;

          this.renderer.setRenderTarget(this.atrousTargets[writeIdx]);
          this.renderer.render(this.atrousScene, this.quadCamera);
          readIdx = writeIdx;
        }
        this.lastDisplayColorTex = this.atrousTargets[readIdx].texture;
      } else {
        this.lastDisplayColorTex = currTemp.textures[0];
      }

      // Save current camera matrices for next frame's temporal reprojection
      this.prevCameraWorldMatrix.copy(camera.matrixWorld);
      this.prevCameraInvProjMatrix.copy(camera.projectionMatrixInverse);
      this.tempViewMatrix.copy(camera.matrixWorld).invert();
      this.prevViewProjMatrix.multiplyMatrices(
        camera.projectionMatrix,
        this.tempViewMatrix
      );

      this.pingPongIndex = currIdx;
      this.needsHardReset = false;
    }

    // --- Pass 4: Remodulation + Split Compare + ACES Tone Mapping ---
    const activeGBuf = this.gBufferTargets[this.pingPongIndex];
    const activeTemp = this.temporalTargets[this.pingPongIndex];
    const applyToneMap = modeInt === 0 || modeInt === 3 || modeInt === 4;

    const du = this.displayMaterial.uniforms;
    du.uDenoisedTex.value = this.lastDisplayColorTex;
    du.uRawIrradianceTex.value = activeGBuf.textures[0];
    du.uAlbedoTex.value = activeGBuf.textures[2];
    du.uMomentsHistTex.value = activeTemp.textures[1];
    du.uExposure.value = this.config.exposure;
    du.uApplyToneMapping.value = applyToneMap;
    du.uSplitCompare.value = this.config.splitCompare && shouldDenoise;
    du.uSplitPos.value = this.config.splitPos;
    du.uShowVariance.value = this.config.showVariance && shouldDenoise;

    const drawW = Math.max(1, Math.floor(drawSize.x));
    const drawH = Math.max(1, Math.floor(drawSize.y));
    const useFsr1 = this.config.enableFsr1 && (this.rtWidth < drawW || this.config.rcasSharpness > 0.01);
    // Apply post-process AA when SVGF is active (which disables primary ray jitter) or when upscaling;
    // un-denoised native 100% Path Tracing already has exact Monte Carlo SSAA via primary ray jitter!
    const useAA =
      this.config.aaMode !== 'none' &&
      !this.config.showVariance &&
      (shouldDenoise || this.rtWidth < drawW || useFsr1);

    if (useFsr1) {
      if (this.outWidth !== drawW || this.outHeight !== drawH) {
        this.outWidth = drawW;
        this.outHeight = drawH;
        this.easuTarget.setSize(drawW, drawH);
      }

      this.renderer.setRenderTarget(this.ldrTarget);
      this.renderer.render(this.displayScene, this.quadCamera);

      // Per AMD FSR 1.0 spec: run AA BEFORE EASU so EASU upscales smooth edges instead of magnifying jaggies
      let easuInputTex: THREE.Texture = this.ldrTarget.texture;
      if (useAA) {
        if (this.config.aaMode === 'smaa') {
          this.smaaEdgeMaterial.uniforms.uColorTex.value = this.ldrTarget.texture;
          this.renderer.setRenderTarget(this.smaaEdgeTarget);
          this.renderer.render(this.smaaEdgeScene, this.quadCamera);

          this.smaaWeightMaterial.uniforms.uEdgesTex.value = this.smaaEdgeTarget.texture;
          this.renderer.setRenderTarget(this.smaaWeightTarget);
          this.renderer.render(this.smaaWeightScene, this.quadCamera);

          this.smaaBlendMaterial.uniforms.uColorTex.value = this.ldrTarget.texture;
          this.smaaBlendMaterial.uniforms.uWeightsTex.value = this.smaaWeightTarget.texture;
          this.renderer.setRenderTarget(this.aaTarget);
          this.renderer.render(this.smaaBlendScene, this.quadCamera);
          easuInputTex = this.aaTarget.texture;
        } else if (this.config.aaMode === 'fxaa') {
          this.fxaaMaterial.uniforms.uInputTex.value = this.ldrTarget.texture;
          this.renderer.setRenderTarget(this.aaTarget);
          this.renderer.render(this.fxaaScene, this.quadCamera);
          easuInputTex = this.aaTarget.texture;
        }
      }

      this.easuMaterial.uniforms.uInputTex.value = easuInputTex;
      this.easuMaterial.uniforms.uInputRes.value.set(this.rtWidth, this.rtHeight);
      this.easuMaterial.uniforms.uOutputRes.value.set(drawW, drawH);
      this.renderer.setRenderTarget(this.easuTarget);
      this.renderer.render(this.easuScene, this.quadCamera);

      this.rcasMaterial.uniforms.uInputTex.value = this.easuTarget.texture;
      this.rcasMaterial.uniforms.uSharpness.value = this.config.rcasSharpness;
      this.renderer.setRenderTarget(null);
      this.renderer.render(this.rcasScene, this.quadCamera);
    } else if (useAA) {
      this.renderer.setRenderTarget(this.ldrTarget);
      this.renderer.render(this.displayScene, this.quadCamera);

      if (this.config.aaMode === 'smaa') {
        this.smaaEdgeMaterial.uniforms.uColorTex.value = this.ldrTarget.texture;
        this.renderer.setRenderTarget(this.smaaEdgeTarget);
        this.renderer.render(this.smaaEdgeScene, this.quadCamera);

        this.smaaWeightMaterial.uniforms.uEdgesTex.value = this.smaaEdgeTarget.texture;
        this.renderer.setRenderTarget(this.smaaWeightTarget);
        this.renderer.render(this.smaaWeightScene, this.quadCamera);

        this.smaaBlendMaterial.uniforms.uColorTex.value = this.ldrTarget.texture;
        this.smaaBlendMaterial.uniforms.uWeightsTex.value = this.smaaWeightTarget.texture;
        this.renderer.setRenderTarget(null);
        this.renderer.render(this.smaaBlendScene, this.quadCamera);
      } else {
        this.fxaaMaterial.uniforms.uInputTex.value = this.ldrTarget.texture;
        this.renderer.setRenderTarget(null);
        this.renderer.render(this.fxaaScene, this.quadCamera);
      }
    } else {
      this.renderer.setRenderTarget(null);
      this.renderer.render(this.displayScene, this.quadCamera);
    }
  }

  public dispose(): void {
    this.packedScene?.dispose();
    this.gBufferTargets[0].dispose();
    this.gBufferTargets[1].dispose();
    this.temporalTargets[0].dispose();
    this.temporalTargets[1].dispose();
    this.atrousTargets[0].dispose();
    this.atrousTargets[1].dispose();
    this.ldrTarget.dispose();
    this.aaTarget.dispose();
    this.smaaEdgeTarget.dispose();
    this.smaaWeightTarget.dispose();
    this.easuTarget.dispose();
    this.traceMaterial.dispose();
    this.temporalMaterial.dispose();
    this.varianceMaterial.dispose();
    this.atrousMaterial.dispose();
    this.displayMaterial.dispose();
    this.fxaaMaterial.dispose();
    this.smaaEdgeMaterial.dispose();
    this.smaaWeightMaterial.dispose();
    this.smaaBlendMaterial.dispose();
    this.easuMaterial.dispose();
    this.rcasMaterial.dispose();
  }
}
