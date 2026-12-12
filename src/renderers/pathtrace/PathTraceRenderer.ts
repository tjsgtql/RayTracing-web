import * as THREE from 'three';
import { buildSceneBVH, PackedBVHScene } from '../../bvh/SceneBVHBuilder';
import { MainLightConfig } from '../../scene/SceneManager';
import {
  displayFragmentShader,
  fullScreenVertexShader,
  pathTraceFragmentShader,
} from './pathTraceShader';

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
  };

  private renderer: THREE.WebGLRenderer;
  private packedScene: PackedBVHScene | null = null;

  private quadCamera: THREE.OrthographicCamera;
  private traceScene: THREE.Scene;
  private displayScene: THREE.Scene;
  private traceMaterial: THREE.ShaderMaterial;
  private displayMaterial: THREE.ShaderMaterial;

  private accumTargets: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private pingPongIndex = 0;

  private frameCounter = 0;
  private sampleCount = 0;
  private lastCameraMatrix = new THREE.Matrix4();
  private lastProjMatrix = new THREE.Matrix4();
  private lastCameraMovedTime = 0;
  private isInteractiveRes = false;

  private rtWidth = 1;
  private rtHeight = 1;
  private floatTargetType: THREE.TextureDataType;

  private lightColorLinear = new THREE.Color();

  constructor(renderer: THREE.WebGLRenderer) {
    this.renderer = renderer;

    const hasFloatRT = !!renderer.extensions.get('EXT_color_buffer_float');
    this.floatTargetType = hasFloatRT ? THREE.FloatType : THREE.HalfFloatType;

    this.quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const quadGeo = new THREE.PlaneGeometry(2, 2);

    this.accumTargets = [
      this.createAccumTarget(2, 2),
      this.createAccumTarget(2, 2),
    ];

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
        uPrevAccumTex: { value: null },

        uCameraWorldMatrix: { value: new THREE.Matrix4() },
        uCameraInvProjMatrix: { value: new THREE.Matrix4() },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uFrame: { value: 0 },
        uSampleCount: { value: 0 },
        uSamplesPerFrame: { value: 1 },
        uMaxBounces: { value: 4 },
        uRenderMode: { value: 0 },

        uLightPos: { value: new THREE.Vector3() },
        uLightColor: { value: new THREE.Vector3(1, 1, 1) },
        uLightIntensity: { value: 28 },
        uLightRadius: { value: 0.45 },

        uAoRadius: { value: 1.5 },
        uAoBlend: { value: 0.0 },
        uEnvIntensity: { value: 0.45 },
        uFireflyClamp: { value: 20.0 },
      },
    });

    this.displayMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: fullScreenVertexShader,
      fragmentShader: displayFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uAccumTex: { value: this.accumTargets[0].texture },
        uExposure: { value: 1.0 },
        uApplyToneMapping: { value: true },
      },
    });

    this.traceScene = new THREE.Scene();
    this.traceScene.add(new THREE.Mesh(quadGeo, this.traceMaterial));

    this.displayScene = new THREE.Scene();
    this.displayScene.add(new THREE.Mesh(quadGeo, this.displayMaterial));
  }

  private createAccumTarget(width: number, height: number): THREE.WebGLRenderTarget {
    return new THREE.WebGLRenderTarget(width, height, {
      type: this.floatTargetType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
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

    this.resetAccumulation();
  }

  public resetAccumulation(markInteractive = false): void {
    this.sampleCount = 0;
    if (markInteractive) {
      this.lastCameraMovedTime = performance.now();
    }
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
    this.accumTargets[0].setSize(w, h);
    this.accumTargets[1].setSize(w, h);
    this.sampleCount = 0;
  }

  public render(
    camera: THREE.PerspectiveCamera,
    lightConfig: MainLightConfig,
    forceInteractive = false
  ): void {
    if (!this.packedScene) return;

    camera.updateMatrixWorld();

    // Detect camera movement
    const cameraMoved =
      !this.lastCameraMatrix.equals(camera.matrixWorld) ||
      !this.lastProjMatrix.equals(camera.projectionMatrix);

    if (cameraMoved) {
      this.lastCameraMatrix.copy(camera.matrixWorld);
      this.lastProjMatrix.copy(camera.projectionMatrix);
      this.lastCameraMovedTime = performance.now();
      this.sampleCount = 0;
    }

    const now = performance.now();
    const recentlyInteracted = forceInteractive || now - this.lastCameraMovedTime < 140;

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);

    const activeScale = recentlyInteracted
      ? Math.min(this.config.renderScale, this.config.interactiveScale)
      : this.config.renderScale;

    if (this.isInteractiveRes && !recentlyInteracted) {
      // Transitioning from interactive scale back to full renderScale -> reset to start clean convergence
      this.sampleCount = 0;
    }
    this.isInteractiveRes = recentlyInteracted;

    this.ensureTargetSize(drawSize.x * activeScale, drawSize.y * activeScale);

    // Only trace new samples if below maxSamples
    const shouldTrace = this.sampleCount < this.config.maxSamples;
    if (shouldTrace) {
      this.frameCounter++;
      const sppThisFrame = recentlyInteracted ? 1 : this.config.samplesPerFrame;
      this.sampleCount += 1;

      const readTarget = this.accumTargets[this.pingPongIndex];
      const writeTarget = this.accumTargets[1 - this.pingPongIndex];

      const u = this.traceMaterial.uniforms;
      u.uPrevAccumTex.value = readTarget.texture;
      u.uCameraWorldMatrix.value.copy(camera.matrixWorld);
      u.uCameraInvProjMatrix.value.copy(camera.projectionMatrixInverse);
      u.uResolution.value.set(this.rtWidth, this.rtHeight);
      u.uFrame.value = this.frameCounter;
      u.uSampleCount.value = this.sampleCount;
      u.uSamplesPerFrame.value = sppThisFrame;
      u.uMaxBounces.value = this.config.maxBounces;
      u.uRenderMode.value = RENDER_MODE_TO_INT[this.config.renderMode];

      u.uLightPos.value.set(lightConfig.x, lightConfig.y, lightConfig.z);
      this.lightColorLinear.set(lightConfig.color);
      u.uLightColor.value.set(
        this.lightColorLinear.r,
        this.lightColorLinear.g,
        this.lightColorLinear.b
      );
      u.uLightIntensity.value = lightConfig.intensity;
      u.uLightRadius.value = lightConfig.radius;

      u.uAoRadius.value = this.config.aoRadius;
      u.uAoBlend.value = this.config.aoBlend;
      u.uEnvIntensity.value = this.config.envIntensity;
      u.uFireflyClamp.value = this.config.fireflyClamp;

      this.renderer.setRenderTarget(writeTarget);
      this.renderer.render(this.traceScene, this.quadCamera);
      this.renderer.setRenderTarget(null);

      this.pingPongIndex = 1 - this.pingPongIndex;
    }

    // Display pass to canvas
    const currentAccum = this.accumTargets[this.pingPongIndex];
    const modeInt = RENDER_MODE_TO_INT[this.config.renderMode];
    const applyToneMap = modeInt === 0 || modeInt === 3 || modeInt === 4;

    this.displayMaterial.uniforms.uAccumTex.value = currentAccum.texture;
    this.displayMaterial.uniforms.uExposure.value = this.config.exposure;
    this.displayMaterial.uniforms.uApplyToneMapping.value = applyToneMap;

    this.renderer.setRenderTarget(null);
    this.renderer.render(this.displayScene, this.quadCamera);
  }

  public dispose(): void {
    this.packedScene?.dispose();
    this.accumTargets[0].dispose();
    this.accumTargets[1].dispose();
    this.traceMaterial.dispose();
    this.displayMaterial.dispose();
  }
}
