import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import GUI, { Controller } from 'lil-gui';
import campusModelUrl from '../models/campus_park.glb?url';
import {
  CAMPUS_CAMERA_PRESETS,
  CameraPreset,
  SceneManager,
  ScenePresetId,
  STUDIO_CAMERA_PRESET,
} from './scene/SceneManager';
import { ModelLoader } from './scene/GltfLoader';
import { SkyBoxGenerator } from './scene/SkyBoxGenerator';
import { PerfHud } from './ui/PerfHud';
import {
  PathTraceAAMode,
  PathTraceRenderer,
  PathTraceRenderMode,
} from './renderers/pathtrace/PathTraceRenderer';
import {
  AAMode,
  HybridViewMode,
  UpscaleMode,
  WebGPUHybridRenderer,
} from './renderers/hybrid/WebGPUHybridRenderer';
import {
  DDGIGridPreset,
  DDGIProbeDebugMode,
  DDGIShadowMode,
  DDGISpecularMode,
} from './renderers/ddgi/DDGIVolume';
import {
  LumenShadowMode,
  LumenSpecularMode,
  LumenTraceMode,
} from './renderers/lumen/LumenLiteVolume';

type ActivePipeline = 'raster' | 'pathtrace' | 'hybrid' | 'ddgi' | 'lumen';

function isWebGPUPipeline(p: ActivePipeline): boolean {
  return p === 'hybrid' || p === 'ddgi' || p === 'lumen';
}

function setVisible(target: GUI | Controller, visible: boolean): void {
  if (visible) target.show();
  else target.hide();
}

function isMobileViewport(): boolean {
  return window.matchMedia('(max-width: 900px)').matches;
}

function isTouchDevice(): boolean {
  return window.matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;
}

class App {
  private appEl: HTMLElement;
  private webglCanvas: HTMLCanvasElement;
  private webgpuCanvas: HTMLCanvasElement;
  private statusBarEl: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private camera: THREE.PerspectiveCamera;
  private orbitControls: OrbitControls;
  private transformControls: TransformControls;
  private gizmoScene: THREE.Scene;

  private sceneManager: SceneManager;
  private modelLoader: ModelLoader;
  private skyBoxGenerator: SkyBoxGenerator;
  private pathTraceRenderer: PathTraceRenderer;
  private hybridRenderer: WebGPUHybridRenderer;
  private perfHud: PerfHud;
  private gui: GUI;

  private activePipeline: ActivePipeline = 'pathtrace';
  private isDraggingGeometry = false;
  private isDraggingLight = false;
  private webglBvhDirty = true;
  private webgpuBvhDirty = true;
  private sceneLoadToken = 0;
  private campusSizeLabel: string | null = null;
  private loadingMessage: string | null = null;
  private wasMobileLayout = isMobileViewport();
  private statusIdleDismissed = false;

  private raycaster = new THREE.Raycaster();
  private pointerDownPos = new THREE.Vector2();
  private activePointers = new Set<number>();
  private hadMultiTouch = false;
  private selectedObject: THREE.Object3D | null = null;
  private selectionInfoEl: HTMLElement;

  // Shared SVGF denoiser configuration synchronized across WebGL2 PathTrace & WebGPU Hybrid
  private sharedSvgf = {
    enableSVGF: true,
    atrousIterations: 4,
    phiColor: 3.5,
    phiNormal: 128.0,
    phiDepth: 0.06,
    temporalAlphaMin: 0.06,
    adaptiveConverge: true,
  };

  private upscaleUi = {
    webgpuMode: 'none' as UpscaleMode,
    qualityPreset: 'native',
    rcasSharpness: 0.35,
  };

  private campusViewState = {
    cameraPreset: CAMPUS_CAMERA_PRESETS[0].id,
  };

  private lightControllers: Controller[] = [];
  private sunLightCtrls: Controller[] = [];
  private pointLightCtrls: Controller[] = [];
  private ptControllers: Controller[] = [];
  private hybridControllers: Controller[] = [];
  private ddgiControllers: Controller[] = [];
  private lumenControllers: Controller[] = [];
  private svgfControllers: Controller[] = [];

  private ptFolder!: GUI;
  private hybridFolder!: GUI;
  private ddgiFolder!: GUI;
  private lumenFolder!: GUI;
  private upscaleFolder!: GUI;
  private svgfFolder!: GUI;
  private lightFolder!: GUI;
  private campusMatFolder!: GUI;

  // Context-dependent controllers toggled by mode, scene, or parent checkboxes
  private ptMoveScaleCtrl!: Controller;
  private ptAoRadiusCtrl!: Controller;
  private upscaleWebGpuModeCtrl!: Controller;
  private upscalePtFsrCtrl!: Controller;
  private upscalePresetCtrl!: Controller;
  private aaWebGpuCtrl!: Controller;
  private aaSpecularCtrl!: Controller;
  private aaPtCtrl!: Controller;
  private upscaleSharpnessCtrl!: Controller;
  private hybridRenderScaleCtrl!: Controller;
  private hybridGiScaleCtrl!: Controller;
  private hybridGiBouncesCtrl!: Controller;
  private hybridGiIntensityCtrl!: Controller;
  private hybridAoRadiusCtrl!: Controller;
  private hybridAoStrengthCtrl!: Controller;
  private ddgiNormalBiasCtrl!: Controller;
  private ddgiViewBiasCtrl!: Controller;
  private ddgiProbeModeCtrl!: Controller;
  private ddgiProbeRadiusCtrl!: Controller;
  private lumenSsrtDistCtrl!: Controller;
  private lumenSsrtStepsCtrl!: Controller;
  private svgfDetailCtrls: Controller[] = [];
  private svgfPtOnlyCtrls: Controller[] = [];
  private svgfSplitPosCtrl!: Controller;
  private rebuildBvhCtrl!: Controller;
  private selectLightCtrl!: Controller;
  private campusCamPresetCtrl!: Controller;

  private btnSceneCampus!: HTMLElement;
  private btnSceneStudio!: HTMLElement;
  private btnModeRaster!: HTMLElement;
  private btnModePT!: HTMLElement;
  private btnModeHybrid!: HTMLElement;
  private btnModeDDGI!: HTMLElement;
  private btnModeLumen!: HTMLElement;

  constructor() {
    this.appEl = document.getElementById('app')!;
    this.webglCanvas = document.getElementById('viewport') as HTMLCanvasElement;
    this.webgpuCanvas = document.getElementById('viewport-webgpu') as HTMLCanvasElement;
    this.statusBarEl = document.getElementById('status-bar')!;
    this.selectionInfoEl = document.getElementById('selection-info')!;

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.webglCanvas,
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.autoClear = false;

    this.camera = new THREE.PerspectiveCamera(
      46,
      window.innerWidth / window.innerHeight,
      0.5,
      2500
    );

    this.sceneManager = new SceneManager();
    this.modelLoader = new ModelLoader();
    this.skyBoxGenerator = new SkyBoxGenerator(this.renderer);
    this.pathTraceRenderer = new PathTraceRenderer(this.renderer);
    this.hybridRenderer = new WebGPUHybridRenderer(this.webgpuCanvas);
    const startMobile = isMobileViewport();
    this.perfHud = new PerfHud({
      initialCollapsed: startMobile,
      onToggle: (collapsed) => {
        if (!collapsed && isMobileViewport() && this.gui && !this.gui._closed) {
          this.gui.close();
        }
      },
    });

    this.syncSharedSvgfToRenderers(false);

    this.orbitControls = new OrbitControls(this.camera, this.webglCanvas);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.08;
    this.applyCameraPreset(CAMPUS_CAMERA_PRESETS[0], false);

    this.gizmoScene = new THREE.Scene();
    this.transformControls = new TransformControls(this.camera, this.webglCanvas);
    this.transformControls.setMode('translate');
    if (isTouchDevice()) {
      this.transformControls.setSize(1.2);
    }
    this.gizmoScene.add(this.transformControls.getHelper());

    this.transformControls.addEventListener('dragging-changed', (event) => {
      const dragging = Boolean(event.value);
      this.orbitControls.enabled = !dragging;

      if (dragging) {
        if (this.selectedObject === this.sceneManager.mainLightGroup) {
          this.isDraggingLight = true;
          this.isDraggingGeometry = false;
        } else if (this.selectedObject) {
          this.isDraggingGeometry = true;
          this.isDraggingLight = false;
        }
      } else {
        const wasDraggingGeo = this.isDraggingGeometry;
        this.isDraggingGeometry = false;
        this.isDraggingLight = false;
        if (wasDraggingGeo) {
          this.markSceneGeometryDirty();
        } else if (this.activePipeline === 'pathtrace') {
          this.pathTraceRenderer.resetAccumulation(false);
        } else if (isWebGPUPipeline(this.activePipeline)) {
          this.hybridRenderer.resetHistory(true);
        }
      }
    });

    this.transformControls.addEventListener('objectChange', () => {
      if (this.selectedObject === this.sceneManager.mainLightGroup) {
        this.sceneManager.syncLightConfigFromTransform();
        this.lightControllers.forEach((c) => c.updateDisplay());
        this.pathTraceRenderer.resetAccumulation(true);
        this.hybridRenderer.resetHistory(true);
      }
      this.updateSelectionLabel();
    });

    this.gui = new GUI({ title: '控制面板', width: 285 });
    this.setupGui();
    if (startMobile) {
      this.gui.close();
    }
    this.appEl.classList.toggle('gui-open', !this.gui._closed);
    this.gui.onOpenClose((changedGui) => {
      if (changedGui === this.gui) {
        const isOpen = !this.gui._closed;
        this.appEl.classList.toggle('gui-open', isOpen);
        if (isOpen && isMobileViewport()) {
          this.perfHud.setCollapsed(true, false);
        }
      }
    });
    this.setupToolbar();
    this.setupInteraction();
    this.setupDragAndDrop();

    // Allow dismissing idle status hint on mobile by tapping the status bar
    this.statusBarEl.addEventListener('click', () => {
      if (isMobileViewport() && !this.loadingMessage && !this.selectedObject) {
        this.statusIdleDismissed = true;
        this.statusBarEl.classList.add('status-dismissed');
      }
    });

    // Activate outdoor real-world-scale campus demo by default and auto-load campus_park.glb
    void this.activateScenePreset('campus');
    void this.initWebGPUAndActivate();

    window.addEventListener('resize', this.onResize);
    window.addEventListener('orientationchange', this.onResize);
    window.visualViewport?.addEventListener('resize', this.onResize);
    this.animate();
  }

  private applyCameraPreset(preset: CameraPreset, resetHistory = true): void {
    this.camera.position.set(...preset.position);
    this.orbitControls.target.set(...preset.target);
    this.orbitControls.update();
    if (resetHistory) {
      this.pathTraceRenderer.resetAccumulation(false);
      this.hybridRenderer.resetHistory(false);
    }
  }

  private configureScaleForPreset(preset: ScenePresetId): void {
    const isCampus = preset === 'campus';

    if (isCampus) {
      this.camera.fov = 46;
      this.camera.near = 0.5;
      this.camera.far = 2500;
      this.orbitControls.minDistance = 2.0;
      this.orbitControls.maxDistance = 950;
      this.orbitControls.maxPolarAngle = Math.PI * 0.495;

      // Outdoor meter-scale AO radius & crisp daylight exposure
      this.hybridRenderer.config.aoRadius = 8.0;
      this.hybridRenderer.config.aoStrength = 0.42;
      this.hybridRenderer.config.giIntensity = 1.0;
      this.hybridRenderer.config.exposure = 1.0;

      this.pathTraceRenderer.config.aoRadius = 8.0;
      this.pathTraceRenderer.config.exposure = 1.0;

      this.hybridAoRadiusCtrl.min(0.5).max(25.0).step(0.5);
      this.ptAoRadiusCtrl.min(0.5).max(25.0).step(0.5);
      this.ddgiNormalBiasCtrl.min(0.05).max(4.0).step(0.05);
      this.ddgiViewBiasCtrl.min(0.05).max(4.0).step(0.05);
      this.lumenSsrtDistCtrl.min(10.0).max(200.0).step(5.0);
    } else {
      this.camera.fov = 50;
      this.camera.near = 0.1;
      this.camera.far = 100;
      this.orbitControls.minDistance = 0.5;
      this.orbitControls.maxDistance = 30;
      this.orbitControls.maxPolarAngle = Math.PI;

      this.hybridRenderer.config.aoRadius = 1.5;
      this.hybridRenderer.config.aoStrength = 0.35;
      this.hybridRenderer.config.giIntensity = 1.0;
      this.hybridRenderer.config.exposure = 1.0;

      this.pathTraceRenderer.config.aoRadius = 1.5;
      this.pathTraceRenderer.config.exposure = 1.0;

      this.hybridAoRadiusCtrl.min(0.2).max(4.0).step(0.05);
      this.ptAoRadiusCtrl.min(0.2).max(4.0).step(0.05);
      this.ddgiNormalBiasCtrl.min(0.01).max(0.8).step(0.01);
      this.ddgiViewBiasCtrl.min(0.01).max(0.8).step(0.01);
      this.lumenSsrtDistCtrl.min(1.5).max(16.0).step(0.5);
    }

    this.camera.updateProjectionMatrix();
    this.hybridControllers.forEach((c) => c.updateDisplay());
    this.ddgiControllers.forEach((c) => c.updateDisplay());
    this.lumenControllers.forEach((c) => c.updateDisplay());
    this.ptControllers.forEach((c) => c.updateDisplay());
  }

  private async activateScenePreset(preset: ScenePresetId): Promise<void> {
    const token = ++this.sceneLoadToken;
    this.selectObject(null);

    this.btnSceneCampus.classList.toggle('active-scene', preset === 'campus');
    this.btnSceneStudio.classList.toggle('active-scene', preset === 'studio');

    this.configureScaleForPreset(preset);

    if (preset === 'studio') {
      this.loadingMessage = null;
      this.campusSizeLabel = null;
      this.sceneManager.buildStudioScene();
      this.applyCameraPreset(STUDIO_CAMERA_PRESET, false);
      this.lightControllers.forEach((c) => c.updateDisplay());
      this.updateGuiVisibility();
      this.markSceneGeometryDirty();
      this.updateSelectionLabel();
      return;
    }

    // Outdoor real-world-scale Campus Park Demo
    this.sceneManager.buildCampusEnvironmentBase();
    this.refreshRasterSkybox();
    this.campusViewState.cameraPreset = CAMPUS_CAMERA_PRESETS[0].id;
    this.campusCamPresetCtrl.updateDisplay();
    this.applyCameraPreset(CAMPUS_CAMERA_PRESETS[0], false);
    this.lightControllers.forEach((c) => c.updateDisplay());
    this.updateGuiVisibility();

    this.loadingMessage = '正在自动载入室外园区模型 campus_park.glb (1:1 真实比例)...';
    this.updateSelectionLabel();
    this.markSceneGeometryDirty();

    try {
      const loaded = await this.modelLoader.loadFromUrl(campusModelUrl, {
        name: 'CampusPark',
        normalizeToSize: null, // Keep exact 1:1 real-world meters (~305m x 38m x 286m)
        selectable: false,
      });

      // Ignore stale load if user switched scenes while fetching
      if (token !== this.sceneLoadToken) return;

      this.sceneManager.setCampusModel(loaded.root);
      this.campusSizeLabel =
        `${loaded.size.x.toFixed(0)}m × ${loaded.size.y.toFixed(1)}m × ${loaded.size.z.toFixed(0)}m`;
      this.loadingMessage = null;
      this.markSceneGeometryDirty();
      this.updateSelectionLabel();
    } catch (err) {
      if (token !== this.sceneLoadToken) return;
      console.error('Failed to auto-load campus_park.glb:', err);
      this.loadingMessage = `园区模型自动载入失败: ${(err as Error).message}（仍可手动拖入 .glb）`;
      this.updateSelectionLabel();
    }
  }

  private syncUpscalePresetLabel(): void {
    const scale = isWebGPUPipeline(this.activePipeline)
      ? this.hybridRenderer.config.renderScale
      : this.pathTraceRenderer.config.renderScale;
    if (scale >= 0.95) this.upscaleUi.qualityPreset = 'native';
    else if (scale >= 0.63) this.upscaleUi.qualityPreset = 'quality';
    else if (scale >= 0.54) this.upscaleUi.qualityPreset = 'balanced';
    else if (scale >= 0.45) this.upscaleUi.qualityPreset = 'performance';
    else this.upscaleUi.qualityPreset = 'ultra_perf';
    this.upscalePresetCtrl?.updateDisplay();
  }

  private syncSharedSvgfToRenderers(resetHistory: boolean): void {
    const s = this.sharedSvgf;
    const pt = this.pathTraceRenderer.config;
    const hy = this.hybridRenderer.config;

    pt.enableSVGF = s.enableSVGF;
    pt.atrousIterations = s.atrousIterations;
    pt.phiColor = s.phiColor;
    pt.phiNormal = s.phiNormal;
    pt.phiDepth = s.phiDepth;
    pt.temporalAlphaMin = s.temporalAlphaMin;
    pt.adaptiveConverge = s.adaptiveConverge;

    hy.enableSVGF = s.enableSVGF;
    hy.atrousIterations = s.atrousIterations;
    hy.phiColor = s.phiColor;
    hy.phiNormal = s.phiNormal;
    hy.phiDepth = s.phiDepth;
    hy.temporalAlphaMin = s.temporalAlphaMin;
    hy.adaptiveConverge = s.adaptiveConverge;

    if (resetHistory) {
      this.pathTraceRenderer.resetAccumulation(false);
      this.hybridRenderer.resetHistory(false);
    } else {
      this.pathTraceRenderer.invalidateFilter();
    }
  }

  private updateGuiVisibility(): void {
    const isHybrid = this.activePipeline === 'hybrid';
    const isDDGI = this.activePipeline === 'ddgi';
    const isLumen = this.activePipeline === 'lumen';
    const isPT = this.activePipeline === 'pathtrace';
    const isRayTraced = isHybrid || isDDGI || isLumen || isPT;
    const dCfg = this.hybridRenderer.ddgiConfig;
    const lCfg = this.hybridRenderer.lumenConfig;
    const ddgiUsesPixelRT =
      isDDGI &&
      (dCfg.shadowMode === 'rt' || dCfg.specularMode === 'rt' || dCfg.enableAO);
    const lumenUsesPixelRT =
      isLumen &&
      (lCfg.shadowMode === 'rt' || lCfg.specularMode === 'rt' || lCfg.enableAO);
    const needsSvgfPanel = isHybrid || isPT || ddgiUsesPixelRT || lumenUsesPixelRT;
    const isSun = this.sceneManager.lightConfig.type === 'sun';
    const isCampus = this.sceneManager.activePreset === 'campus';

    // 1. Top-level pipeline folders: completely hide irrelevant pipelines
    setVisible(this.hybridFolder, isHybrid);
    setVisible(this.ddgiFolder, isDDGI);
    setVisible(this.lumenFolder, isLumen);
    setVisible(this.upscaleFolder, isRayTraced);
    setVisible(this.svgfFolder, needsSvgfPanel);
    setVisible(this.ptFolder, isPT);
    setVisible(this.rebuildBvhCtrl, isRayTraced);

    const isWebGPU = isHybrid || isDDGI || isLumen;
    const isHalfResAllRT = isWebGPU && this.hybridRenderer.config.upscaleMode === 'half_res_rt';
    const webgpuUsesTaa =
      isWebGPU &&
      (this.hybridRenderer.config.upscaleMode === 'tsr' ||
        this.hybridRenderer.config.aaMode === 'taa' ||
        this.hybridRenderer.config.aaMode === 'taa_smaa');
    const webgpuUsesSharp =
      isWebGPU && (this.hybridRenderer.config.upscaleMode !== 'none' || webgpuUsesTaa);
    const ptUsesFsr = isPT && this.pathTraceRenderer.config.enableFsr1;
    setVisible(this.upscaleWebGpuModeCtrl, isWebGPU);
    setVisible(this.upscalePtFsrCtrl, isPT);
    setVisible(this.upscalePresetCtrl, isRayTraced && !isHalfResAllRT);
    setVisible(this.aaWebGpuCtrl, isWebGPU);
    setVisible(this.aaSpecularCtrl, isWebGPU);
    setVisible(this.aaPtCtrl, isPT);
    setVisible(this.upscaleSharpnessCtrl, webgpuUsesSharp || ptUsesFsr);
    setVisible(this.hybridRenderScaleCtrl, isHybrid && !isHalfResAllRT);

    // 2. Shared SVGF denoiser child controls (used by PT, Hybrid, and DDGI's optional Shadow/AO/Spec)
    const svgfOn = this.sharedSvgf.enableSVGF;
    this.svgfDetailCtrls.forEach((c) => setVisible(c, svgfOn));
    this.svgfPtOnlyCtrls.forEach((c) => setVisible(c, isPT && svgfOn));
    setVisible(
      this.svgfSplitPosCtrl,
      isPT && svgfOn && this.pathTraceRenderer.config.splitCompare
    );

    // 3. PathTrace-specific conditional controls (interactiveScale only applies when SVGF is off)
    setVisible(this.ptMoveScaleCtrl, isPT && !svgfOn);

    // 4. Hybrid-specific conditional controls (hide GI/AO sub-sliders when toggled off)
    const hCfg = this.hybridRenderer.config;
    const giOrSpecOn = hCfg.enableGI || hCfg.enableSpecular;
    setVisible(this.hybridGiScaleCtrl, isHybrid && giOrSpecOn && !isHalfResAllRT);
    setVisible(this.hybridGiBouncesCtrl, isHybrid && hCfg.enableGI);
    setVisible(this.hybridGiIntensityCtrl, isHybrid && hCfg.enableGI);
    setVisible(this.hybridAoRadiusCtrl, isHybrid && hCfg.enableAO);
    setVisible(this.hybridAoStrengthCtrl, isHybrid && hCfg.enableAO);

    // 4b. DDGI-specific conditional controls
    const showProbes = this.hybridRenderer.ddgiConfig.showProbes;
    setVisible(this.ddgiProbeModeCtrl, isDDGI && showProbes);
    setVisible(this.ddgiProbeRadiusCtrl, isDDGI && showProbes);

    // 4c. Lumen-specific conditional controls
    const ssrtUsed = isLumen && lCfg.traceMode !== 'bvh_only';
    setVisible(this.lumenSsrtStepsCtrl, ssrtUsed);
    setVisible(this.lumenSsrtDistCtrl, ssrtUsed);

    // 5. Light controls & scene actions (Sun vs Point)
    this.lightFolder.title(isSun ? '日光与天空 (Sun & Sky)' : '主光源 (Main Light)');
    this.sunLightCtrls.forEach((c) => setVisible(c, isSun));
    this.pointLightCtrls.forEach((c) => setVisible(c, !isSun));
    setVisible(this.campusMatFolder, isCampus);
    setVisible(this.selectLightCtrl, !isSun);
    setVisible(this.campusCamPresetCtrl, isCampus);
  }

  private refreshRasterSkybox(): void {
    if (this.sceneManager.lightConfig.type !== 'sun') return;
    const { background, environment } = this.skyBoxGenerator.update(
      this.renderer,
      this.sceneManager.lightConfig
    );
    this.sceneManager.setRasterSkyMaps(background, environment);
  }

  private async initWebGPUAndActivate(): Promise<void> {
    const ok = await this.hybridRenderer.init();
    if (ok) {
      this.setPipeline('hybrid');
      this.updateSelectionLabel();
    } else {
      const err = this.hybridRenderer.getInitError();
      console.warn('WebGPU unavailable, staying on WebGL2 Path Tracing:', err);
      this.btnModeHybrid.setAttribute('title', err || 'WebGPU 不可用');
      this.btnModeDDGI.setAttribute('title', err || 'WebGPU 不可用');
      this.btnModeLumen.setAttribute('title', err || 'WebGPU 不可用');
      this.setPipeline('pathtrace');
    }
  }

  private markSceneGeometryDirty(): void {
    this.webglBvhDirty = true;
    this.webgpuBvhDirty = true;
    this.ensureActiveBVHUpToDate();
  }

  private ensureActiveBVHUpToDate(): void {
    if (this.activePipeline === 'pathtrace' && this.webglBvhDirty) {
      this.pathTraceRenderer.rebuildBVH(this.sceneManager.geometryRoot);
      this.webglBvhDirty = false;
    } else if (
      isWebGPUPipeline(this.activePipeline) &&
      this.webgpuBvhDirty &&
      this.hybridRenderer.isReady()
    ) {
      this.hybridRenderer.rebuildBVH(this.sceneManager.geometryRoot);
      this.ddgiControllers.forEach((c) => c.updateDisplay());
      this.lumenControllers.forEach((c) => c.updateDisplay());
      this.webgpuBvhDirty = false;
    }
  }

  private setPipeline(pipeline: ActivePipeline): void {
    if (isWebGPUPipeline(pipeline) && !this.hybridRenderer.isReady()) {
      const msg = this.hybridRenderer.getInitError() || '正在初始化 WebGPU，请稍候…';
      this.statusBarEl.classList.remove('status-dismissed');
      this.selectionInfoEl.textContent = msg;
      return;
    }

    this.activePipeline = pipeline;
    this.btnModeRaster.classList.toggle('active', pipeline === 'raster');
    this.btnModePT.classList.toggle('active-pt', pipeline === 'pathtrace');
    this.btnModeHybrid.classList.toggle('active-hybrid', pipeline === 'hybrid');
    this.btnModeDDGI.classList.toggle('active-ddgi', pipeline === 'ddgi');
    this.btnModeLumen.classList.toggle('active-lumen', pipeline === 'lumen');

    const isWebGPU = isWebGPUPipeline(pipeline);
    this.webgpuCanvas.style.display = isWebGPU ? 'block' : 'none';

    if (pipeline === 'hybrid') {
      this.hybridRenderer.giBackend = 'hybrid';
      this.hybridFolder.open();
      this.svgfFolder.open();
      this.ensureActiveBVHUpToDate();
      this.hybridRenderer.resetHistory(false);
    } else if (pipeline === 'ddgi') {
      this.hybridRenderer.giBackend = 'ddgi';
      this.ddgiFolder.open();
      this.ensureActiveBVHUpToDate();
      this.hybridRenderer.resetHistory(false);
      this.ddgiControllers.forEach((c) => c.updateDisplay());
    } else if (pipeline === 'lumen') {
      this.hybridRenderer.giBackend = 'lumen';
      this.lumenFolder.open();
      this.ensureActiveBVHUpToDate();
      this.hybridRenderer.resetHistory(false);
      this.lumenControllers.forEach((c) => c.updateDisplay());
    } else if (pipeline === 'pathtrace') {
      this.ptFolder.open();
      this.svgfFolder.open();
      this.ensureActiveBVHUpToDate();
      this.pathTraceRenderer.resetAccumulation(false);
    }

    this.hybridControllers.forEach((c) => c.updateDisplay());
    this.syncUpscalePresetLabel();
    this.updateGuiVisibility();
    this.updateSelectionLabel();
  }

  private setupGui(): void {
    // =========================================================================
    // 1. WebGPU Hybrid Ray Tracing Controls (shown only in Hybrid mode)
    // =========================================================================
    this.hybridFolder = this.gui.addFolder('混合光追 (WebGPU Hybrid)');
    const hCfg = this.hybridRenderer.config;

    const hybridViews: Record<string, HybridViewMode> = {
      '完整混合合成 (Hybrid Final)': 'final',
      '仅光追软阴影 (RT Shadow)': 'rt_shadow',
      '仅光追 AO (RT AO)': 'rt_ao',
      '仅光追间接光 (RT GI)': 'rt_gi',
      '仅光追反射 (RT Specular)': 'rt_specular',
      'G-Buffer 四分屏调试': 'gbuffer',
    };

    const hybridPreset = { preset: '4070s_balanced' };

    const cHView = this.hybridFolder
      .add(hCfg, 'viewMode', hybridViews)
      .name('渲染视图')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cHPreset = this.hybridFolder
      .add(hybridPreset, 'preset', {
        'RTX 4070S 极致 (1.0x + 全分 GI)': '4070s_ultra',
        'RTX 4070S 流畅 (1.0x + 半分 GI)': '4070s_balanced',
        'RTX 2060 流畅 (0.75x + 半分 GI)': '2060',
      })
      .name('显卡预设')
      .onChange((val: string) => {
        if (val === '4070s_ultra') {
          hCfg.renderScale = 1.0;
          hCfg.giScale = 1.0;
          hCfg.giBounces = 2;
          this.sharedSvgf.atrousIterations = 4;
        } else if (val === '4070s_balanced') {
          hCfg.renderScale = 1.0;
          hCfg.giScale = 0.5;
          hCfg.giBounces = 2;
          this.sharedSvgf.atrousIterations = 4;
        } else {
          hCfg.renderScale = 0.75;
          hCfg.giScale = 0.5;
          hCfg.giBounces = 1;
          this.sharedSvgf.atrousIterations = 3;
        }
        this.syncSharedSvgfToRenderers(true);
        this.hybridControllers.forEach((c) => c.updateDisplay());
        this.svgfControllers.forEach((c) => c.updateDisplay());
      });

    const cHShadow = this.hybridFolder
      .add(hCfg, 'enableShadow')
      .name('开启 RT 软阴影')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cHAo = this.hybridFolder
      .add(hCfg, 'enableAO')
      .name('开启 RT AO')
      .onChange(() => {
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cHGi = this.hybridFolder
      .add(hCfg, 'enableGI')
      .name('开启 RT GI 全局光照')
      .onChange(() => {
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cHSpec = this.hybridFolder
      .add(hCfg, 'enableSpecular')
      .name('开启 RT 镜面反射')
      .onChange(() => {
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    this.hybridRenderScaleCtrl = this.hybridFolder
      .add(hCfg, 'renderScale', 0.4, 1.0, 0.01)
      .name('主渲染分辨率比例')
      .onChange(() => {
        this.syncUpscalePresetLabel();
        this.hybridRenderer.resetHistory(false);
      });

    this.hybridGiScaleCtrl = this.hybridFolder
      .add(hCfg, 'giScale', { '半分辨率 0.5x (双边上采样)': 0.5, '全分辨率 1.0x': 1.0 })
      .name('GI/反射 光追分辨率');

    this.hybridGiBouncesCtrl = this.hybridFolder
      .add(hCfg, 'giBounces', 1, 3, 1)
      .name('GI 弹射次数')
      .onChange(() => this.hybridRenderer.resetHistory(true));

    this.hybridGiIntensityCtrl = this.hybridFolder
      .add(hCfg, 'giIntensity', 0.0, 2.5, 0.05)
      .name('GI 间接光强度');

    this.hybridAoRadiusCtrl = this.hybridFolder
      .add(hCfg, 'aoRadius', 0.5, 25.0, 0.5)
      .name('RT AO 半径 (m)')
      .onChange(() => this.hybridRenderer.resetHistory(true));

    this.hybridAoStrengthCtrl = this.hybridFolder
      .add(hCfg, 'aoStrength', 0.0, 1.0, 0.05)
      .name('RT AO 强度');

    const cHExp = this.hybridFolder
      .add(hCfg, 'exposure', 0.2, 3.0, 0.05)
      .name('曝光 (Exposure)');

    this.hybridControllers.push(
      cHView,
      cHPreset,
      cHShadow,
      cHAo,
      cHGi,
      cHSpec,
      this.hybridRenderScaleCtrl,
      this.hybridGiScaleCtrl,
      this.hybridGiBouncesCtrl,
      this.hybridGiIntensityCtrl,
      this.hybridAoRadiusCtrl,
      this.hybridAoStrengthCtrl,
      cHExp
    );

    // =========================================================================
    // 1b. WebGPU DDGI Real-Time Light Probes Controls (shown only in DDGI mode)
    // =========================================================================
    this.ddgiFolder = this.gui.addFolder('DDGI 实时光照探针 (WebGPU)');
    const dCfg = this.hybridRenderer.ddgiConfig;

    const ddgiViews: Record<string, HybridViewMode> = {
      '完整 DDGI 合成 (Final)': 'final',
      '仅 DDGI 间接光 (DDGI GI)': 'rt_gi',
      '仅直接光阴影 (Shadow)': 'rt_shadow',
      '仅镜面反射 (Specular)': 'rt_specular',
      '仅光追 AO (RT AO)': 'rt_ao',
      'G-Buffer 四分屏调试': 'gbuffer',
    };

    const ddgiPipelineState = { preset: 'raster_ddgi' };

    const gridPresets: Record<string, DDGIGridPreset> = {
      '轻量网格 (Low · 最高帧率)': 'low',
      '标准网格 (Medium · 推荐)': 'medium',
      '精细网格 (High · 更高精度)': 'high',
    };

    const shadowModes: Record<string, DDGIShadowMode> = {
      '光栅 Shadow Map (零像素光追)': 'raster',
      '光追软阴影 (RT Shadow)': 'rt',
      '关闭阴影 (Off)': 'off',
    };

    const specModes: Record<string, DDGISpecularMode> = {
      '光栅天空+探针反射 (零像素光追)': 'raster_env',
      '光追精确反射 (RT Specular)': 'rt',
      '关闭反射 (Off)': 'off',
    };

    const probeDebugModes: Record<string, DDGIProbeDebugMode> = {
      '辐照度球 (Irradiance)': 'irradiance',
      '切比雪夫距离 (Visibility)': 'visibility',
      '偏移/卡墙状态 (Relocation)': 'state',
    };

    const syncDdgiPresetLabel = () => {
      if (dCfg.shadowMode === 'raster' && dCfg.specularMode === 'raster_env' && !dCfg.enableAO) {
        ddgiPipelineState.preset = 'raster_ddgi';
      } else if (dCfg.shadowMode === 'rt' && dCfg.specularMode === 'rt' && dCfg.enableAO) {
        ddgiPipelineState.preset = 'hybrid_ddgi';
      }
      cDPreset.updateDisplay();
    };

    const cDPreset = this.ddgiFolder
      .add(ddgiPipelineState, 'preset', {
        '纯光栅化 + DDGI (零像素光追)': 'raster_ddgi',
        '混合光追 + DDGI (RT阴影/AO/反射)': 'hybrid_ddgi',
      })
      .name('管线组合预设')
      .onChange((val: string) => {
        if (val === 'raster_ddgi') {
          dCfg.shadowMode = 'raster';
          dCfg.specularMode = 'raster_env';
          dCfg.enableAO = false;
        } else {
          dCfg.shadowMode = 'rt';
          dCfg.specularMode = 'rt';
          dCfg.enableAO = true;
        }
        this.ddgiControllers.forEach((c) => c.updateDisplay());
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cDView = this.ddgiFolder
      .add(hCfg, 'viewMode', ddgiViews)
      .name('渲染视图')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cDGiOn = this.ddgiFolder
      .add(hCfg, 'enableGI')
      .name('开启 DDGI 全局光照')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cDShadowMode = this.ddgiFolder
      .add(dCfg, 'shadowMode', shadowModes)
      .name('直接光阴影')
      .onChange(() => {
        syncDdgiPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cDSpecMode = this.ddgiFolder
      .add(dCfg, 'specularMode', specModes)
      .name('镜面反射')
      .onChange(() => {
        syncDdgiPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cDAo = this.ddgiFolder
      .add(dCfg, 'enableAO')
      .name('开启 RT AO')
      .onChange(() => {
        syncDdgiPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cDGrid = this.ddgiFolder
      .add(dCfg, 'gridPreset', gridPresets)
      .name('探针网格密度')
      .onChange(() => this.hybridRenderer.resetDDGIProbes());

    const cDRays = this.ddgiFolder
      .add(dCfg, 'raysPerProbe', { '32 射线/探针': 32, '64 射线/探针': 64, '128 射线/探针': 128, '256 射线/探针': 256 })
      .name('每探针射线数');

    const cDHyst = this.ddgiFolder
      .add(dCfg, 'hysteresis', 0.75, 0.99, 0.01)
      .name('时域平滑 (Hysteresis)');

    const cDInf = this.ddgiFolder
      .add(dCfg, 'infiniteBounces')
      .name('递归无限次多反弹')
      .onChange(() => this.hybridRenderer.resetDDGIProbes());

    const cDBounce = this.ddgiFolder
      .add(dCfg, 'bounceFeedback', 0.0, 1.0, 0.02)
      .name('多反弹反馈强度');

    const cDReloc = this.ddgiFolder
      .add(dCfg, 'enableRelocation')
      .name('探针防卡墙偏移')
      .onChange(() => this.hybridRenderer.resetDDGIProbes());

    this.ddgiNormalBiasCtrl = this.ddgiFolder
      .add(dCfg, 'normalBias', 0.05, 4.0, 0.05)
      .name('法线防漏光偏移');

    this.ddgiViewBiasCtrl = this.ddgiFolder
      .add(dCfg, 'viewBias', 0.05, 4.0, 0.05)
      .name('视线防漏光偏移');

    const cDGiInt = this.ddgiFolder
      .add(dCfg, 'giIntensity', 0.0, 2.5, 0.05)
      .name('DDGI 间接光强度');

    const cDShowProbes = this.ddgiFolder
      .add(dCfg, 'showProbes')
      .name('显示 3D 探针球 (Debug)')
      .onChange(() => this.updateGuiVisibility());

    this.ddgiProbeModeCtrl = this.ddgiFolder
      .add(dCfg, 'probeDebugMode', probeDebugModes)
      .name('探针球着色模式');

    this.ddgiProbeRadiusCtrl = this.ddgiFolder
      .add(dCfg, 'probeRadiusScale', 0.3, 3.0, 0.1)
      .name('探针球大小比例');

    const cDScale = this.ddgiFolder
      .add(hCfg, 'renderScale', 0.5, 1.0, 0.05)
      .name('主渲染分辨率比例');

    const cDExp = this.ddgiFolder
      .add(hCfg, 'exposure', 0.2, 3.0, 0.05)
      .name('曝光 (Exposure)');

    const ddgiActions = {
      resetProbes: () => this.hybridRenderer.resetDDGIProbes(),
    };
    this.ddgiFolder.add(ddgiActions, 'resetProbes').name('重置 DDGI 探针缓存');

    this.ddgiControllers.push(
      cDPreset,
      cDView,
      cDGiOn,
      cDShadowMode,
      cDSpecMode,
      cDAo,
      cDGrid,
      cDRays,
      cDHyst,
      cDInf,
      cDBounce,
      cDReloc,
      this.ddgiNormalBiasCtrl,
      this.ddgiViewBiasCtrl,
      cDGiInt,
      cDShowProbes,
      this.ddgiProbeModeCtrl,
      this.ddgiProbeRadiusCtrl,
      cDScale,
      cDExp
    );

    // =========================================================================
    // 1c. WebGPU Lumen Lite Screen-Space Probes Controls (shown only in Lumen mode)
    // =========================================================================
    this.lumenFolder = this.gui.addFolder('Lumen Lite 屏幕探针 (WebGPU)');
    const lCfg = this.hybridRenderer.lumenConfig;

    const lumenViews: Record<string, HybridViewMode> = {
      '完整 Lumen Lite 合成 (Final)': 'final',
      '仅 Lumen 间接光 (Lumen GI)': 'rt_gi',
      '仅直接光阴影 (Shadow)': 'rt_shadow',
      '仅镜面反射 (Specular)': 'rt_specular',
      '仅光追 AO (RT AO)': 'rt_ao',
      'G-Buffer 四分屏调试': 'gbuffer',
    };

    const lumenTraceModes: Record<string, LumenTraceMode> = {
      '混合追踪 (SSRT 步进 + BVH 回退)': 'hybrid',
      '纯屏幕空间 (Pure SSRT · 0 BVH)': 'ssrt_only',
      '纯 BVH 追踪 (高精度)': 'bvh_only',
    };

    const lumenShadowModes: Record<string, LumenShadowMode> = {
      '光栅 Shadow Map (零像素光追)': 'raster',
      '光追软阴影 (RT Shadow)': 'rt',
      '关闭阴影 (Off)': 'off',
    };

    const lumenSpecModes: Record<string, LumenSpecularMode> = {
      '光栅天空+探针反射 (零像素光追)': 'raster_env',
      '光追精确反射 (RT Specular)': 'rt',
      '关闭反射 (Off)': 'off',
    };

    const lumenPresetState = { preset: 'raster_lumen' };

    const syncLumenPresetLabel = () => {
      if (
        lCfg.shadowMode === 'raster' &&
        lCfg.specularMode === 'raster_env' &&
        !lCfg.enableAO &&
        lCfg.traceMode === 'ssrt_only'
      ) {
        lumenPresetState.preset = 'pure_ssrt_lumen';
      } else if (
        lCfg.shadowMode === 'raster' &&
        lCfg.specularMode === 'raster_env' &&
        !lCfg.enableAO &&
        lCfg.traceMode === 'hybrid'
      ) {
        lumenPresetState.preset = 'raster_lumen';
      } else if (lCfg.shadowMode === 'rt' && lCfg.specularMode === 'rt' && lCfg.enableAO) {
        lumenPresetState.preset = 'hybrid_lumen';
      }
      cLPreset.updateDisplay();
    };

    const cLPreset = this.lumenFolder
      .add(lumenPresetState, 'preset', {
        '纯光栅化 + Lumen Lite (SSRT+BVH)': 'raster_lumen',
        '100% 纯光栅 Lumen (Pure SSRT · 0 BVH)': 'pure_ssrt_lumen',
        '混合光追 + Lumen Lite (RT阴影/AO/反射)': 'hybrid_lumen',
      })
      .name('管线组合预设')
      .onChange((val: string) => {
        if (val === 'raster_lumen') {
          lCfg.shadowMode = 'raster';
          lCfg.specularMode = 'raster_env';
          lCfg.enableAO = false;
          lCfg.traceMode = 'hybrid';
        } else if (val === 'pure_ssrt_lumen') {
          lCfg.shadowMode = 'raster';
          lCfg.specularMode = 'raster_env';
          lCfg.enableAO = false;
          lCfg.traceMode = 'ssrt_only';
        } else {
          lCfg.shadowMode = 'rt';
          lCfg.specularMode = 'rt';
          lCfg.enableAO = true;
          lCfg.traceMode = 'hybrid';
        }
        this.lumenControllers.forEach((c) => c.updateDisplay());
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cLView = this.lumenFolder
      .add(hCfg, 'viewMode', lumenViews)
      .name('渲染视图')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cLGiOn = this.lumenFolder
      .add(hCfg, 'enableGI')
      .name('开启 Lumen 全局光照')
      .onChange(() => this.hybridRenderer.resetHistory(false));

    const cLTraceMode = this.lumenFolder
      .add(lCfg, 'traceMode', lumenTraceModes)
      .name('探针追踪后端')
      .onChange(() => {
        syncLumenPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetLumenHistory();
      });

    const cLShadowMode = this.lumenFolder
      .add(lCfg, 'shadowMode', lumenShadowModes)
      .name('直接光阴影')
      .onChange(() => {
        syncLumenPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cLSpecMode = this.lumenFolder
      .add(lCfg, 'specularMode', lumenSpecModes)
      .name('镜面反射')
      .onChange(() => {
        syncLumenPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cLAo = this.lumenFolder
      .add(lCfg, 'enableAO')
      .name('开启 RT AO')
      .onChange(() => {
        syncLumenPresetLabel();
        this.updateGuiVisibility();
        this.hybridRenderer.resetHistory(false);
      });

    const cLTile = this.lumenFolder
      .add(lCfg, 'tileSize', { '8px (高精细探针)': 8, '16px (标准推荐)': 16, '24px (极速低成本)': 24 })
      .name('屏幕探针间距')
      .onChange(() => this.hybridRenderer.resetLumenHistory());

    const cLOct = this.lumenFolder
      .add(lCfg, 'octRes', { '4×4 (16方向/探针 · 极速)': 4, '8×8 (64方向/探针 · 推荐)': 8 })
      .name('探针八面体分辨率')
      .onChange(() => this.hybridRenderer.resetLumenHistory());

    this.lumenSsrtStepsCtrl = this.lumenFolder
      .add(lCfg, 'ssrtSteps', 6, 24, 1)
      .name('SSRT 屏幕步进数');

    this.lumenSsrtDistCtrl = this.lumenFolder
      .add(lCfg, 'ssrtMaxDist', 10.0, 200.0, 5.0)
      .name('SSRT 最大距离 (m)');

    const cLFilter = this.lumenFolder
      .add(lCfg, 'enableSpatialFilter')
      .name('3×3 空间探针共享滤波');

    const cLMulti = this.lumenFolder
      .add(lCfg, 'enableMultiBounce')
      .name('屏幕缓存多反弹 GI')
      .onChange(() => this.hybridRenderer.resetLumenHistory());

    const cLTemp = this.lumenFolder
      .add(lCfg, 'temporalAlpha', 0.04, 0.4, 0.01)
      .name('时域混合速率 (Alpha)');

    const cLGiInt = this.lumenFolder
      .add(lCfg, 'giIntensity', 0.0, 2.5, 0.05)
      .name('Lumen 间接光强度');

    const cLShowProbes = this.lumenFolder
      .add(lCfg, 'showProbes')
      .name('显示屏幕探针 (Debug)');

    const cLScale = this.lumenFolder
      .add(hCfg, 'renderScale', 0.5, 1.0, 0.05)
      .name('主渲染分辨率比例');

    const cLExp = this.lumenFolder
      .add(hCfg, 'exposure', 0.2, 3.0, 0.05)
      .name('曝光 (Exposure)');

    const lumenActions = {
      resetLumen: () => this.hybridRenderer.resetLumenHistory(),
    };
    this.lumenFolder.add(lumenActions, 'resetLumen').name('重置 Lumen 时域缓存');

    this.lumenControllers.push(
      cLPreset,
      cLView,
      cLGiOn,
      cLTraceMode,
      cLShadowMode,
      cLSpecMode,
      cLAo,
      cLTile,
      cLOct,
      this.lumenSsrtStepsCtrl,
      this.lumenSsrtDistCtrl,
      cLFilter,
      cLMulti,
      cLTemp,
      cLGiInt,
      cLShowProbes,
      cLScale,
      cLExp
    );

    // =========================================================================
    // 2. WebGL2 Path Tracing Controls (shown only in PathTrace mode)
    // =========================================================================
    this.ptFolder = this.gui.addFolder('路径追踪 (WebGL2 Path Trace)');
    const ptCfg = this.pathTraceRenderer.config;

    const viewModes: Record<string, PathTraceRenderMode> = {
      '完整路径追踪 (Shadow+AO+GI)': 'full',
      '光追软阴影 (RT Shadow)': 'rt_shadow',
      '光追 AO (RT AO)': 'rt_ao',
      '光追间接光 (RT GI Only)': 'rt_gi',
      '仅直接光 (Direct Only)': 'direct_only',
      'Albedo / Normal 调试': 'albedo_normal',
    };

    const presetState = { preset: '4070s' };
    const onPtParamChange = (interactive = false) => {
      this.pathTraceRenderer.resetAccumulation(interactive);
    };

    const cPtView = this.ptFolder
      .add(ptCfg, 'renderMode', viewModes)
      .name('渲染视图')
      .onChange(() => onPtParamChange(false));

    const cPtPreset = this.ptFolder
      .add(presetState, 'preset', {
        'RTX 4070S 高画质 (1.0x)': '4070s',
        '平衡档位 (0.75x)': 'balanced',
        'RTX 2060 流畅 (0.5x)': '2060',
      })
      .name('显卡预设')
      .onChange((val: string) => {
        if (val === '4070s') {
          ptCfg.renderScale = 1.0;
          ptCfg.interactiveScale = 0.5;
          ptCfg.samplesPerFrame = 1;
          ptCfg.maxBounces = 4;
        } else if (val === 'balanced') {
          ptCfg.renderScale = 0.75;
          ptCfg.interactiveScale = 0.45;
          ptCfg.samplesPerFrame = 1;
          ptCfg.maxBounces = 3;
        } else {
          ptCfg.renderScale = 0.5;
          ptCfg.interactiveScale = 0.35;
          ptCfg.samplesPerFrame = 1;
          ptCfg.maxBounces = 3;
        }
        this.ptControllers.forEach((c) => c.updateDisplay());
        onPtParamChange(false);
      });

    const cPtScale = this.ptFolder
      .add(ptCfg, 'renderScale', 0.25, 1.0, 0.05)
      .name('渲染分辨率比例')
      .onChange(() => onPtParamChange(false));

    this.ptMoveScaleCtrl = this.ptFolder
      .add(ptCfg, 'interactiveScale', 0.25, 1.0, 0.05)
      .name('移动降采样比例')
      .onChange(() => onPtParamChange(false));

    const cPtBounces = this.ptFolder
      .add(ptCfg, 'maxBounces', 1, 8, 1)
      .name('最大弹射 (Bounces)')
      .onChange(() => onPtParamChange(false));

    const cPtSpp = this.ptFolder
      .add(ptCfg, 'samplesPerFrame', 1, 4, 1)
      .name('每帧采样 (SPP/帧)')
      .onChange(() => onPtParamChange(false));

    const cPtMaxSpp = this.ptFolder
      .add(ptCfg, 'maxSamples', 32, 2048, 32)
      .name('最大累积采样');

    this.ptAoRadiusCtrl = this.ptFolder
      .add(ptCfg, 'aoRadius', 0.5, 25.0, 0.5)
      .name('RT AO 采样半径 (m)')
      .onChange(() => onPtParamChange(true));

    const cPtAoBlend = this.ptFolder
      .add(ptCfg, 'aoBlend', 0.0, 1.0, 0.05)
      .name('AO 叠加增强')
      .onChange(() => onPtParamChange(true));

    const cPtExp = this.ptFolder
      .add(ptCfg, 'exposure', 0.2, 3.0, 0.05)
      .name('曝光 (Exposure)');

    this.ptControllers.push(
      cPtView,
      cPtPreset,
      cPtScale,
      this.ptMoveScaleCtrl,
      cPtBounces,
      cPtSpp,
      cPtMaxSpp,
      this.ptAoRadiusCtrl,
      cPtAoBlend,
      cPtExp
    );

    // =========================================================================
    // 2b. Unified Upscaling & Anti-Aliasing Panel (TSR / FSR 1.0 / Half-Res RT + TAA / SMAA / FXAA)
    // =========================================================================
    this.upscaleFolder = this.gui.addFolder('超分辨率与抗锯齿 (Upscaling & AA)');

    const webgpuUpscaleModes: Record<string, UpscaleMode> = {
      '原生 / 双线性对照 (Bilinear)': 'none',
      '方案1 · TSR 时间超分 (类DLSS/FSR2)': 'tsr',
      '方案2 · FSR 1.0 空间超分 (EASU+RCAS)': 'fsr1',
      '方案3 · 全分GBuf + 半分全套光追 (0.5x RT)': 'half_res_rt',
    };

    const qualityPresets: Record<string, string> = {
      '原生 Native (100%)': 'native',
      '质量 Quality (67% · 类DLSS质量)': 'quality',
      '平衡 Balanced (58% · 类DLSS平衡)': 'balanced',
      '性能 Performance (50% · 1/4像素)': 'performance',
      '超性能 Ultra Perf (40%)': 'ultra_perf',
    };

    const presetToScale: Record<string, number> = {
      native: 1.0,
      quality: 0.67,
      balanced: 0.58,
      performance: 0.5,
      ultra_perf: 0.4,
    };

    this.upscaleWebGpuModeCtrl = this.upscaleFolder
      .add(this.upscaleUi, 'webgpuMode', webgpuUpscaleModes)
      .name('超分 / 低分方案')
      .onChange((mode: UpscaleMode) => {
        hCfg.upscaleMode = mode;
        if ((mode === 'tsr' || mode === 'fsr1') && hCfg.renderScale >= 0.99) {
          hCfg.renderScale = 0.67;
          this.upscaleUi.qualityPreset = 'quality';
          this.upscalePresetCtrl.updateDisplay();
          this.hybridControllers.forEach((c) => c.updateDisplay());
        }
        this.hybridRenderer.resetHistory(false);
        this.updateGuiVisibility();
      });

    this.upscalePtFsrCtrl = this.upscaleFolder
      .add(ptCfg, 'enableFsr1')
      .name('开启 FSR 1.0 超分 (EASU+RCAS)')
      .onChange((enabled: boolean) => {
        if (enabled && ptCfg.renderScale >= 0.99) {
          ptCfg.renderScale = 0.67;
          this.upscaleUi.qualityPreset = 'quality';
          this.upscalePresetCtrl.updateDisplay();
          this.ptControllers.forEach((c) => c.updateDisplay());
        }
        this.pathTraceRenderer.resetAccumulation(false);
        this.updateGuiVisibility();
      });

    this.upscalePresetCtrl = this.upscaleFolder
      .add(this.upscaleUi, 'qualityPreset', qualityPresets)
      .name('渲染倍率档位')
      .onChange((preset: string) => {
        const scale = presetToScale[preset] ?? 1.0;
        if (isWebGPUPipeline(this.activePipeline)) {
          hCfg.renderScale = scale;
          this.hybridControllers.forEach((c) => c.updateDisplay());
          this.lumenControllers.forEach((c) => c.updateDisplay());
          this.hybridRenderer.resetHistory(false);
        } else if (this.activePipeline === 'pathtrace') {
          ptCfg.renderScale = scale;
          this.ptControllers.forEach((c) => c.updateDisplay());
          this.pathTraceRenderer.resetAccumulation(false);
        }
      });

    const webgpuAaOptions: Record<string, AAMode> = {
      '关闭 (Off)': 'none',
      'FXAA 3.11 (极速 · 零拖影)': 'fxaa',
      'SMAA 1x (锐利 · 零拖影)': 'smaa',
      'TAA / DLAA (推荐 · 消闪烁)': 'taa',
      'TAA + SMAA (极致平滑)': 'taa_smaa',
    };

    this.aaWebGpuCtrl = this.upscaleFolder
      .add(hCfg, 'aaMode', webgpuAaOptions)
      .name('抗锯齿方案 (AA)')
      .onChange(() => {
        this.hybridRenderer.resetHistory(false);
        this.updateGuiVisibility();
      });

    this.aaSpecularCtrl = this.upscaleFolder
      .add(hCfg, 'specularAA')
      .name('几何高光抗锯齿 (Specular AA)')
      .onChange(() => {
        this.hybridRenderer.resetHistory(false);
      });

    const ptAaOptions: Record<string, PathTraceAAMode> = {
      '关闭 (Off)': 'none',
      'FXAA 3.11 (极速)': 'fxaa',
      'SMAA 1x (推荐 · 锐利)': 'smaa',
    };

    this.aaPtCtrl = this.upscaleFolder
      .add(ptCfg, 'aaMode', ptAaOptions)
      .name('抗锯齿 (SVGF/超分)')
      .onChange(() => {
        this.pathTraceRenderer.invalidateFilter();
      });

    this.upscaleSharpnessCtrl = this.upscaleFolder
      .add(this.upscaleUi, 'rcasSharpness', 0.0, 1.0, 0.05)
      .name('RCAS 锐化强度')
      .onChange((val: number) => {
        hCfg.rcasSharpness = val;
        ptCfg.rcasSharpness = val;
      });

    this.upscaleFolder.open();

    // =========================================================================
    // 3. Unified SVGF Real-Time Denoiser Panel (shared by Hybrid & PathTrace, hidden in Raster)
    // =========================================================================
    this.svgfFolder = this.gui.addFolder('SVGF 实时降噪 (Denoiser)');
    const s = this.sharedSvgf;

    const cEnableSvgf = this.svgfFolder
      .add(s, 'enableSVGF')
      .name('开启 SVGF 降噪')
      .onChange(() => {
        this.syncSharedSvgfToRenderers(true);
        this.updateGuiVisibility();
      });

    const cAtrous = this.svgfFolder
      .add(s, 'atrousIterations', 1, 5, 1)
      .name('À-Trous 迭代轮数')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cPhiColor = this.svgfFolder
      .add(s, 'phiColor', 0.5, 12.0, 0.1)
      .name('方差亮度阈值 (φ_l)')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cPhiNorm = this.svgfFolder
      .add(s, 'phiNormal', 16, 256, 4)
      .name('法线边缘保护 (φ_n)')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cPhiDepth = this.svgfFolder
      .add(s, 'phiDepth', 0.01, 0.25, 0.005)
      .name('深度边缘保护 (φ_z)')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cTempAlpha = this.svgfFolder
      .add(s, 'temporalAlphaMin', 0.02, 0.25, 0.01)
      .name('移动历史权重下限')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cAdaptive = this.svgfFolder
      .add(s, 'adaptiveConverge')
      .name('静止自适应锐化收敛')
      .onChange(() => this.syncSharedSvgfToRenderers(false));

    const cSplitCompare = this.svgfFolder
      .add(ptCfg, 'splitCompare')
      .name('分屏对比 (左降噪/右原始)')
      .onChange(() => this.updateGuiVisibility());

    this.svgfSplitPosCtrl = this.svgfFolder
      .add(ptCfg, 'splitPos', 0.05, 0.95, 0.01)
      .name('分屏线位置');

    const cShowVar = this.svgfFolder
      .add(ptCfg, 'showVariance')
      .name('显示方差引导图 (Debug)');

    this.svgfDetailCtrls.push(
      cAtrous,
      cPhiColor,
      cPhiNorm,
      cPhiDepth,
      cTempAlpha,
      cAdaptive
    );
    this.svgfPtOnlyCtrls.push(cSplitCompare, cShowVar);
    this.svgfControllers.push(
      cEnableSvgf,
      ...this.svgfDetailCtrls,
      ...this.svgfPtOnlyCtrls,
      this.svgfSplitPosCtrl
    );

    // =========================================================================
    // 4. Shared Main Light Controls (adapts between Outdoor Sun & Indoor Point Light)
    // =========================================================================
    this.lightFolder = this.gui.addFolder('日光与天空 (Sun & Sky)');
    const cfg = this.sceneManager.lightConfig;

    const onLightChanged = () => {
      this.sceneManager.applyLightConfig();
      if (this.sceneManager.lightConfig.type === 'sun') {
        this.refreshRasterSkybox();
      }
      this.pathTraceRenderer.resetAccumulation(true);
      this.hybridRenderer.resetHistory(true);
    };

    const cColor = this.lightFolder.addColor(cfg, 'color').name('光源颜色').onChange(onLightChanged);

    // Sun controls (Outdoor Campus)
    const cSunInt = this.lightFolder
      .add(cfg, 'intensity', 0, 12, 0.1)
      .name('太阳强度')
      .onChange(onLightChanged);
    const cSunAzim = this.lightFolder
      .add(cfg, 'sunAzimuth', 0, 360, 1)
      .name('太阳方位角 (°)')
      .onChange(onLightChanged);
    const cSunElev = this.lightFolder
      .add(cfg, 'sunElevation', 5, 85, 1)
      .name('太阳高度角 (°)')
      .onChange(onLightChanged);
    const cSunAng = this.lightFolder
      .add(cfg, 'sunAngularRadius', 0.2, 8.0, 0.1)
      .name('太阳张角 / 软阴影 (°)')
      .onChange(onLightChanged);
    const cCloudCov = this.lightFolder
      .add(cfg, 'cloudCoverage', 0.0, 1.0, 0.02)
      .name('晴空云量 (Clouds)')
      .onChange(onLightChanged);

    // Point light controls (Indoor Studio)
    const cPtInt = this.lightFolder
      .add(cfg, 'intensity', 0, 100, 0.5)
      .name('光源强度')
      .onChange(onLightChanged);
    const cPtRad = this.lightFolder
      .add(cfg, 'radius', 0.05, 1.5, 0.02)
      .name('光源半径 (软阴影)')
      .onChange(onLightChanged);
    const cPtX = this.lightFolder.add(cfg, 'x', -3.6, 3.6, 0.05).name('位置 X').onChange(onLightChanged);
    const cPtY = this.lightFolder.add(cfg, 'y', 0.3, 4.7, 0.05).name('位置 Y').onChange(onLightChanged);
    const cPtZ = this.lightFolder.add(cfg, 'z', -3.6, 3.6, 0.05).name('位置 Z').onChange(onLightChanged);

    // Shared Sky / Environment intensity
    const cSkyInt = this.lightFolder
      .add(cfg, 'skyIntensity', 0.0, 2.5, 0.05)
      .name('天空/环境光强度')
      .onChange(onLightChanged);

    this.sunLightCtrls.push(cSunInt, cSunAzim, cSunElev, cSunAng, cCloudCov);
    this.pointLightCtrls.push(cPtInt, cPtRad, cPtX, cPtY, cPtZ);
    this.lightControllers.push(cColor, ...this.sunLightCtrls, ...this.pointLightCtrls, cSkyInt);
    this.lightFolder.open();

    // =========================================================================
    // 4b. Campus Architectural Glass Material Tuning (Outdoor Campus only)
    // =========================================================================
    this.campusMatFolder = this.gui.addFolder('园区玻璃材质 (Glass PBR)');
    const matCfg = this.sceneManager.campusMaterialConfig;
    const onGlassChange = () => {
      this.sceneManager.applyCampusMaterialTuning();
    };
    const onGlassCommit = () => {
      this.sceneManager.applyCampusMaterialTuning();
      this.markSceneGeometryDirty();
    };
    this.campusMatFolder
      .add(matCfg, 'glassReflectivity', 0.2, 1.0, 0.02)
      .name('玻璃反射强度')
      .onChange(onGlassChange)
      .onFinishChange(onGlassCommit);
    this.campusMatFolder
      .add(matCfg, 'glassRoughness', 0.02, 0.25, 0.005)
      .name('玻璃粗糙度')
      .onChange(onGlassChange)
      .onFinishChange(onGlassCommit);
    this.campusMatFolder.open();

    // =========================================================================
    // 5. Quick Actions & Camera Presets
    // =========================================================================
    const actionsFolder = this.gui.addFolder('视角与快捷操作');

    const camPresetOptions: Record<string, string> = {};
    for (const p of CAMPUS_CAMERA_PRESETS) {
      camPresetOptions[p.label] = p.id;
    }

    this.campusCamPresetCtrl = actionsFolder
      .add(this.campusViewState, 'cameraPreset', camPresetOptions)
      .name('园区视角')
      .onChange((id: string) => {
        const found = CAMPUS_CAMERA_PRESETS.find((p) => p.id === id);
        if (found) {
          this.applyCameraPreset(found, true);
        }
      });

    const actions = {
      loadDefaultModel: () => void this.loadDefaultCampusModel(),
      selectLight: () => this.selectObject(this.sceneManager.mainLightGroup),
      deleteSelected: () => this.deleteSelectedObject(),
      rebuildBvh: () => this.markSceneGeometryDirty(),
      resetCamera: () => {
        if (this.sceneManager.activePreset === 'campus') {
          this.campusViewState.cameraPreset = CAMPUS_CAMERA_PRESETS[0].id;
          this.campusCamPresetCtrl.updateDisplay();
          this.applyCameraPreset(CAMPUS_CAMERA_PRESETS[0], true);
        } else {
          this.applyCameraPreset(STUDIO_CAMERA_PRESET, true);
        }
      },
    };
    actionsFolder.add(actions, 'loadDefaultModel').name('导入默认园区模型');
    this.selectLightCtrl = actionsFolder.add(actions, 'selectLight').name('选中主光源');
    actionsFolder.add(actions, 'deleteSelected').name('删除选中物体 (Del)');
    this.rebuildBvhCtrl = actionsFolder.add(actions, 'rebuildBvh').name('手动重建 BVH');
    actionsFolder.add(actions, 'resetCamera').name('重置相机视角');
    actionsFolder.open();
  }

  private setupToolbar(): void {
    this.btnSceneCampus = document.getElementById('btn-scene-campus')!;
    this.btnSceneStudio = document.getElementById('btn-scene-studio')!;
    this.btnModeRaster = document.getElementById('btn-mode-raster')!;
    this.btnModePT = document.getElementById('btn-mode-pathtrace')!;
    this.btnModeHybrid = document.getElementById('btn-mode-hybrid')!;
    this.btnModeDDGI = document.getElementById('btn-mode-ddgi')!;
    this.btnModeLumen = document.getElementById('btn-mode-lumen')!;
    const btnTranslate = document.getElementById('btn-translate')!;
    const btnRotate = document.getElementById('btn-rotate')!;
    const btnScale = document.getElementById('btn-scale')!;
    const btnDelete = document.getElementById('btn-delete-selected');
    const btnDeselect = document.getElementById('btn-deselect')!;
    const btnImport = document.getElementById('btn-import-gltf')!;
    const btnLoadDefault = document.getElementById('btn-load-default')!;
    const fileInput = document.getElementById('file-gltf-input') as HTMLInputElement;
    const btnReset = document.getElementById('btn-reset-scene')!;

    this.btnSceneCampus.addEventListener('click', () => {
      if (this.sceneManager.activePreset !== 'campus') {
        void this.activateScenePreset('campus');
      }
    });
    this.btnSceneStudio.addEventListener('click', () => {
      if (this.sceneManager.activePreset !== 'studio') {
        void this.activateScenePreset('studio');
      }
    });

    this.btnModeRaster.addEventListener('click', () => this.setPipeline('raster'));
    this.btnModePT.addEventListener('click', () => this.setPipeline('pathtrace'));
    this.btnModeHybrid.addEventListener('click', () => this.setPipeline('hybrid'));
    this.btnModeDDGI.addEventListener('click', () => this.setPipeline('ddgi'));
    this.btnModeLumen.addEventListener('click', () => this.setPipeline('lumen'));

    const setMode = (mode: 'translate' | 'rotate' | 'scale') => {
      this.transformControls.setMode(mode);
      btnTranslate.classList.toggle('active', mode === 'translate');
      btnRotate.classList.toggle('active', mode === 'rotate');
      btnScale.classList.toggle('active', mode === 'scale');
    };

    btnTranslate.addEventListener('click', () => setMode('translate'));
    btnRotate.addEventListener('click', () => setMode('rotate'));
    btnScale.addEventListener('click', () => setMode('scale'));
    btnDelete?.addEventListener('click', () => this.deleteSelectedObject());
    btnDeselect.addEventListener('click', () => this.selectObject(null));

    btnImport.addEventListener('click', () => fileInput.click());
    btnLoadDefault.addEventListener('click', () => {
      void this.loadDefaultCampusModel();
    });
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      if (file) {
        await this.importGltfFile(file);
        fileInput.value = '';
      }
    });

    btnReset.addEventListener('click', () => {
      void this.activateScenePreset(this.sceneManager.activePreset);
    });

    window.addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }
      const key = e.key.toLowerCase();
      if (key === 'w') setMode('translate');
      else if (key === 'e') setMode('rotate');
      else if (key === 'r') setMode('scale');
      else if (key === 'escape') this.selectObject(null);
      else if (key === 'delete' || key === 'backspace') this.deleteSelectedObject();
    });
  }

  private setupInteraction(): void {
    this.webglCanvas.addEventListener('pointerdown', (e) => {
      this.activePointers.add(e.pointerId);
      if (this.activePointers.size > 1) {
        this.hadMultiTouch = true;
      } else {
        this.hadMultiTouch = false;
        this.pointerDownPos.set(e.clientX, e.clientY);
      }
    });

    const clearPointer = (pointerId: number) => {
      this.activePointers.delete(pointerId);
      if (this.activePointers.size === 0) {
        this.hadMultiTouch = false;
      }
    };

    this.webglCanvas.addEventListener('pointercancel', (e) => {
      clearPointer(e.pointerId);
    });

    this.webglCanvas.addEventListener('pointerup', (e) => {
      const wasMultiTouch = this.hadMultiTouch || this.activePointers.size > 1;
      clearPointer(e.pointerId);
      if (wasMultiTouch) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;

      const dist = Math.hypot(
        e.clientX - this.pointerDownPos.x,
        e.clientY - this.pointerDownPos.y
      );
      const tapThreshold = e.pointerType === 'touch' ? 12 : 5;
      if (dist > tapThreshold || this.transformControls.dragging) return;

      const rect = this.webglCanvas.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );

      this.raycaster.setFromCamera(ndc, this.camera);
      const hits = this.raycaster.intersectObjects(
        this.sceneManager.selectableObjects,
        true
      );

      if (hits.length > 0) {
        const picked = this.sceneManager.findSelectableAncestor(hits[0].object);
        this.selectObject(picked);
      } else {
        this.selectObject(null);
      }
    });
  }

  private setupDragAndDrop(): void {
    const overlay = document.getElementById('drop-overlay')!;
    let dragCounter = 0;

    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragCounter++;
      overlay.classList.remove('hidden');
    });

    window.addEventListener('dragover', (e) => {
      e.preventDefault();
    });

    window.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) overlay.classList.add('hidden');
    });

    window.addEventListener('drop', async (e) => {
      e.preventDefault();
      dragCounter = 0;
      overlay.classList.add('hidden');
      const file = e.dataTransfer?.files?.[0];
      if (file && /\.(glb|gltf)$/i.test(file.name)) {
        await this.importGltfFile(file);
      }
    });
  }

  private async loadDefaultCampusModel(): Promise<void> {
    const isCampus = this.sceneManager.activePreset === 'campus';
    const token = this.sceneLoadToken;
    try {
      this.loadingMessage = isCampus
        ? '正在载入默认园区模型 campus_park.glb (1:1 真实比例)...'
        : '正在导入默认园区模型 campus_park.glb (室内缩比)...';
      this.updateSelectionLabel();

      const loaded = await this.modelLoader.loadFromUrl(campusModelUrl, {
        name: 'CampusPark',
        normalizeToSize: isCampus ? null : 1.8,
        position: isCampus ? new THREE.Vector3(0, 0, 0) : new THREE.Vector3(0, 0, 0.6),
        selectable: !isCampus,
      });

      if (token !== this.sceneLoadToken) return;

      if (isCampus) {
        this.sceneManager.setCampusModel(loaded.root);
        this.campusSizeLabel =
          `${loaded.size.x.toFixed(0)}m × ${loaded.size.y.toFixed(1)}m × ${loaded.size.z.toFixed(0)}m`;
      } else {
        this.sceneManager.addImportedModel(loaded.root);
        this.selectObject(loaded.root);
      }

      this.loadingMessage = null;
      this.markSceneGeometryDirty();
      this.updateSelectionLabel();
    } catch (err) {
      if (token !== this.sceneLoadToken) return;
      console.error('Failed to load default campus model:', err);
      this.loadingMessage = `默认模型载入失败: ${(err as Error).message}`;
      this.updateSelectionLabel();
    }
  }

  private async importGltfFile(file: File): Promise<void> {
    try {
      this.statusBarEl.classList.remove('status-dismissed');
      this.selectionInfoEl.textContent = `正在加载 ${file.name} ...`;
      const isCampus = this.sceneManager.activePreset === 'campus';
      const loaded = await this.modelLoader.loadFromFile(file, {
        // Outdoor campus preserves 1:1 real-world meters; indoor studio normalizes to ~1.8m
        normalizeToSize: isCampus ? null : 1.8,
        position: isCampus ? new THREE.Vector3(0, 0, 0) : new THREE.Vector3(0, 0, 0.6),
        selectable: true,
      });
      this.sceneManager.addImportedModel(loaded.root);
      this.selectObject(loaded.root);
      this.markSceneGeometryDirty();
    } catch (err) {
      console.error('Failed to load glTF/GLB:', err);
      this.statusBarEl.classList.remove('status-dismissed');
      this.selectionInfoEl.textContent = `导入失败: ${(err as Error).message}`;
    }
  }

  private selectObject(obj: THREE.Object3D | null): void {
    this.selectedObject = obj;
    this.appEl.classList.toggle('has-selection', obj !== null);
    if (obj) {
      this.transformControls.attach(obj);
    } else {
      this.transformControls.detach();
    }
    this.updateSelectionLabel();
  }

  private deleteSelectedObject(): void {
    if (!this.selectedObject) return;
    if (this.sceneManager.removeSelectable(this.selectedObject)) {
      this.selectObject(null);
      this.markSceneGeometryDirty();
    }
  }

  private updateSelectionLabel(): void {
    const mobile = isMobileViewport();

    if (this.loadingMessage) {
      this.statusBarEl.classList.remove('status-dismissed');
      this.selectionInfoEl.textContent = this.loadingMessage;
      return;
    }

    if (!this.selectedObject) {
      if (mobile) {
        this.statusBarEl.classList.toggle('status-dismissed', this.statusIdleDismissed);
        const sceneShort = this.sceneManager.activePreset === 'campus' ? '室外园区' : '室内工坊';
        this.selectionInfoEl.textContent =
          `${sceneShort} · 单指旋转 · 双指缩放/平移 · 轻点选物体`;
        return;
      }

      this.statusBarEl.classList.remove('status-dismissed');
      const modeHint =
        this.activePipeline === 'hybrid'
          ? `WebGPU 混合光追就绪 (${this.hybridRenderer.getAdapterName()}) | `
          : this.activePipeline === 'ddgi'
            ? `WebGPU DDGI 光照探针就绪 (${this.hybridRenderer.getAdapterName()}) | `
            : this.activePipeline === 'lumen'
              ? `WebGPU Lumen Lite 屏幕探针就绪 (${this.hybridRenderer.getAdapterName()}) | `
              : '';
      const sceneHint =
        this.sceneManager.activePreset === 'campus'
          ? `室外园区 (1:1 真实比例${this.campusSizeLabel ? ` ${this.campusSizeLabel}` : ''}) | `
          : '室内工坊 (8m × 8m × 5m) | ';
      this.selectionInfoEl.textContent =
        `${sceneHint}${modeHint}左键拖拽旋转视角，滚轮缩放，右键平移，支持拖入 .glb / .gltf`;
      return;
    }

    this.statusBarEl.classList.remove('status-dismissed');
    const p = this.selectedObject.position;
    const s = this.selectedObject.scale;
    if (mobile) {
      this.selectionInfoEl.textContent =
        `已选中: ${this.selectedObject.name || 'Object'} (${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)})`;
      return;
    }
    const hint =
      this.activePipeline !== 'raster' && !this.selectedObject.userData.isMainLight
        ? ' | 拖拽时实时光栅预览，松手自动重建 BVH'
        : '';
    this.selectionInfoEl.textContent =
      `已选中: ${this.selectedObject.name || 'Object'} | ` +
      `Pos(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}) | ` +
      `Scale(${s.x.toFixed(2)}, ${s.y.toFixed(2)}, ${s.z.toFixed(2)})${hint}`;
  }

  private onResize = (): void => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.pathTraceRenderer.resetAccumulation(false);
    this.hybridRenderer.resetHistory(false);

    const nowMobile = isMobileViewport();
    if (nowMobile !== this.wasMobileLayout) {
      this.wasMobileLayout = nowMobile;
      if (nowMobile) {
        this.perfHud.setCollapsed(true, false);
        this.gui.close();
        this.appEl.classList.remove('gui-open');
      } else {
        this.perfHud.setCollapsed(false, false);
        this.gui.open();
        this.appEl.classList.add('gui-open');
        this.statusIdleDismissed = false;
      }
      this.updateSelectionLabel();
    }
  };

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    this.orbitControls.update();

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);

    const useWebGPU =
      isWebGPUPipeline(this.activePipeline) &&
      this.hybridRenderer.isReady() &&
      !this.isDraggingGeometry;
    const usePathTrace =
      this.activePipeline === 'pathtrace' && !this.isDraggingGeometry;

    if (useWebGPU) {
      this.hybridRenderer.render(
        this.camera,
        this.sceneManager.lightConfig,
        drawSize.x,
        drawSize.y,
        this.isDraggingLight
      );

      this.renderer.setClearColor(0x000000, 0);
      this.renderer.clear();
      if (this.selectedObject) {
        this.renderer.render(this.gizmoScene, this.camera);
      }

      const hRes = this.hybridRenderer.getActiveResolution();
      const upMode = this.hybridRenderer.config.upscaleMode;
      const isScaledOut =
        hRes.width !== hRes.outputWidth || hRes.height !== hRes.outputHeight;
      const resText =
        upMode === 'half_res_rt'
          ? `${hRes.width}×${hRes.height} (RT ${hRes.shadowAoWidth}×${hRes.shadowAoHeight})`
          : isScaledOut
            ? `${hRes.width}×${hRes.height} → ${hRes.outputWidth}×${hRes.outputHeight}`
            : `${hRes.width} × ${hRes.height}`;
      const upTag =
        upMode === 'tsr'
          ? `TSR ${Math.round(this.hybridRenderer.config.renderScale * 100)}%`
          : upMode === 'fsr1'
            ? `FSR1 ${Math.round(this.hybridRenderer.config.renderScale * 100)}%`
            : upMode === 'half_res_rt'
              ? '0.5x All-RT'
              : isScaledOut
                ? `Bilinear ${Math.round(this.hybridRenderer.config.renderScale * 100)}%`
                : null;
      const isDDGI = this.activePipeline === 'ddgi';
      const isLumen = this.activePipeline === 'lumen';
      const dCfgNow = this.hybridRenderer.ddgiConfig;
      const lCfgNow = this.hybridRenderer.lumenConfig;
      const isPureRasterDDGI =
        isDDGI &&
        dCfgNow.shadowMode !== 'rt' &&
        dCfgNow.specularMode !== 'rt' &&
        !dCfgNow.enableAO;
      const isPureRasterLumen =
        isLumen &&
        lCfgNow.shadowMode !== 'rt' &&
        lCfgNow.specularMode !== 'rt' &&
        !lCfgNow.enableAO;
      const isPureSSRT = isPureRasterLumen && lCfgNow.traceMode === 'ssrt_only';

      const prefix = isDDGI
        ? isPureRasterDDGI
          ? 'RASTER+DDGI'
          : 'RT+DDGI'
        : isLumen
          ? isPureSSRT
            ? 'LUMEN · SSRT'
            : isPureRasterLumen
              ? 'RASTER+LUMEN'
              : 'RT+LUMEN'
          : 'HYBRID';

      const hViewMap: Record<HybridViewMode, string> = {
        final: isDDGI || isLumen ? prefix : `${prefix} · FINAL`,
        rt_shadow: `${prefix} · SHADOW`,
        rt_ao: `${prefix} · AO`,
        rt_gi: `${prefix} · GI`,
        rt_specular: `${prefix} · SPEC`,
        gbuffer: `${prefix} · GBUF`,
      };
      const giScaleLabel = this.hybridRenderer.config.giScale < 0.99 ? '0.5x GI' : '1.0x GI';
      const ddgiStats = this.hybridRenderer.getDDGIStats();
      const lumenStats = this.hybridRenderer.getLumenStats();
      const baseSampleLabel = isDDGI
        ? `${isPureRasterDDGI ? '0 RT · ' : ''}${ddgiStats.probes}p×${ddgiStats.raysPerProbe}r`
        : isLumen
          ? `${isPureSSRT ? '0 BVH · ' : ''}${lumenStats.probes}sp×${lumenStats.octRes}²`
          : this.hybridRenderer.config.enableSVGF
            ? `SVGF · ${upMode === 'half_res_rt' ? '0.5x RT' : giScaleLabel}`
            : `1 spp Raw`;
      const aaMap: Record<AAMode, string | null> = {
        none: null,
        fxaa: 'FXAA',
        smaa: 'SMAA',
        taa: upMode === 'tsr' ? null : 'TAA',
        taa_smaa: upMode === 'tsr' ? 'SMAA' : 'TAA+SMAA',
      };
      const aaTag = aaMap[this.hybridRenderer.config.aaMode];
      const prefixTags = [
        upTag && upMode !== 'half_res_rt' ? upTag : null,
        aaTag,
      ].filter((t): t is string => t !== null);
      const sampleLabel =
        prefixTags.length > 0
          ? `${prefixTags.join(' + ')} · ${baseSampleLabel}`
          : baseSampleLabel;

      this.perfHud.update({
        mode: hViewMap[this.hybridRenderer.config.viewMode],
        badgeStyle: isDDGI ? 'ddgi' : isLumen ? 'lumen' : 'hybrid',
        width: hRes.width,
        height: hRes.height,
        resText,
        triangles: this.hybridRenderer.getTriangleCount(),
        drawCalls: `${this.hybridRenderer.getLastRasterDrawCalls()} + ${this.hybridRenderer.getLastDispatchCount()} CS`,
        geometries: 1,
        samples: sampleLabel,
        bvhBuildMs: this.hybridRenderer.getBuildTimeMs(),
      });
      return;
    }

    const bgHex = this.sceneManager.activePreset === 'campus' ? 0x8cb7e2 : 0x0d0f14;
    this.renderer.setClearColor(bgHex, 1);
    this.renderer.clear();

    if (usePathTrace) {
      this.pathTraceRenderer.render(
        this.camera,
        this.sceneManager.lightConfig,
        this.isDraggingLight
      );
    } else {
      this.renderer.render(this.sceneManager.scene, this.camera);
    }

    if (this.selectedObject) {
      this.renderer.clearDepth();
      this.renderer.render(this.gizmoScene, this.camera);
    }

    const info = this.renderer.info;

    if (usePathTrace) {
      const ptRes = this.pathTraceRenderer.getActiveResolution();
      const ptScaled =
        ptRes.width !== Math.floor(drawSize.x) || ptRes.height !== Math.floor(drawSize.y);
      const ptResText = ptScaled
        ? `${ptRes.width}×${ptRes.height} → ${Math.floor(drawSize.x)}×${Math.floor(drawSize.y)}`
        : `${ptRes.width} × ${ptRes.height}`;
      const ptAaActive =
        this.pathTraceRenderer.config.aaMode !== 'none' &&
        (this.pathTraceRenderer.config.enableSVGF || ptScaled || this.pathTraceRenderer.config.enableFsr1);
      const ptAaPrefix = ptAaActive
        ? `${this.pathTraceRenderer.config.aaMode.toUpperCase()} · `
        : '';
      const ptFsrPrefix = this.pathTraceRenderer.config.enableFsr1 ? 'FSR1 · ' : '';
      const prefix = this.pathTraceRenderer.config.enableSVGF ? 'SVGF' : 'PT';
      const modeLabelMap: Record<PathTraceRenderMode, string> = {
        full: `${ptFsrPrefix}${ptAaPrefix}${prefix} · FULL`,
        rt_shadow: `${ptFsrPrefix}${ptAaPrefix}${prefix} · SHADOW`,
        rt_ao: `${ptFsrPrefix}${ptAaPrefix}${prefix} · AO`,
        rt_gi: `${ptFsrPrefix}${ptAaPrefix}${prefix} · GI`,
        direct_only: `${ptFsrPrefix}${ptAaPrefix}${prefix} · DIRECT`,
        albedo_normal: 'PT · DEBUG',
      };
      this.perfHud.update({
        mode: modeLabelMap[this.pathTraceRenderer.config.renderMode],
        badgeStyle: 'pathtrace',
        width: ptRes.width,
        height: ptRes.height,
        resText: ptResText,
        triangles: this.pathTraceRenderer.getTriangleCount(),
        drawCalls: info.render.calls,
        geometries: info.memory.geometries,
        samples: this.pathTraceRenderer.getSampleCount(),
        bvhBuildMs: this.pathTraceRenderer.getBuildTimeMs(),
      });
    } else {
      this.perfHud.update({
        mode: this.isDraggingGeometry ? 'PREVIEW' : 'RASTER',
        badgeStyle: 'raster',
        width: drawSize.x,
        height: drawSize.y,
        triangles: info.render.triangles,
        drawCalls: info.render.calls,
        geometries: info.memory.geometries,
        samples: null,
        bvhBuildMs: this.pathTraceRenderer.getBuildTimeMs(),
      });
    }
  };
}

new App();
