import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import GUI from 'lil-gui';
import { SceneManager } from './scene/SceneManager';
import { ModelLoader } from './scene/GltfLoader';
import { PerfHud } from './ui/PerfHud';
import {
  PathTraceRenderer,
  PathTraceRenderMode,
} from './renderers/pathtrace/PathTraceRenderer';
import {
  HybridViewMode,
  WebGPUHybridRenderer,
} from './renderers/hybrid/WebGPUHybridRenderer';

type ActivePipeline = 'raster' | 'pathtrace' | 'hybrid';

class App {
  private webglCanvas: HTMLCanvasElement;
  private webgpuCanvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private camera: THREE.PerspectiveCamera;
  private orbitControls: OrbitControls;
  private transformControls: TransformControls;
  private gizmoScene: THREE.Scene;

  private sceneManager: SceneManager;
  private modelLoader: ModelLoader;
  private pathTraceRenderer: PathTraceRenderer;
  private hybridRenderer: WebGPUHybridRenderer;
  private perfHud: PerfHud;
  private gui: GUI;

  private activePipeline: ActivePipeline = 'pathtrace';
  private isDraggingGeometry = false;
  private isDraggingLight = false;
  private webglBvhDirty = true;
  private webgpuBvhDirty = true;

  private raycaster = new THREE.Raycaster();
  private pointerDownPos = new THREE.Vector2();
  private selectedObject: THREE.Object3D | null = null;
  private selectionInfoEl: HTMLElement;

  private lightControllers: Array<{ updateDisplay(): void }> = [];
  private ptControllers: Array<{ updateDisplay(): void }> = [];
  private hybridControllers: Array<{ updateDisplay(): void }> = [];

  private ptFolder!: GUI;
  private svgfFolder!: GUI;
  private hybridFolder!: GUI;

  private btnModeRaster!: HTMLElement;
  private btnModePT!: HTMLElement;
  private btnModeHybrid!: HTMLElement;

  constructor() {
    this.webglCanvas = document.getElementById('viewport') as HTMLCanvasElement;
    this.webgpuCanvas = document.getElementById('viewport-webgpu') as HTMLCanvasElement;
    this.selectionInfoEl = document.getElementById('selection-info')!;

    // alpha: true allows the WebGL2 canvas to act as a transparent gizmo overlay over the WebGPU canvas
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
      50,
      window.innerWidth / window.innerHeight,
      0.1,
      100
    );
    this.camera.position.set(0, 2.7, 7.6);

    this.sceneManager = new SceneManager();
    this.modelLoader = new ModelLoader();
    this.pathTraceRenderer = new PathTraceRenderer(this.renderer);
    this.hybridRenderer = new WebGPUHybridRenderer(this.webgpuCanvas);
    this.perfHud = new PerfHud();

    // Camera orbit controls (always attached to top interactive canvas)
    this.orbitControls = new OrbitControls(this.camera, this.webglCanvas);
    this.orbitControls.target.set(0, 1.8, -0.5);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.08;
    this.orbitControls.update();

    // Dedicated overlay scene for TransformControls gizmos (works identically over Raster, PT, and WebGPU Hybrid)
    this.gizmoScene = new THREE.Scene();
    this.transformControls = new TransformControls(this.camera, this.webglCanvas);
    this.transformControls.setMode('translate');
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
        } else if (this.activePipeline === 'hybrid') {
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
    this.setupToolbar();
    this.setupInteraction();
    this.setupDragAndDrop();

    // Build WebGL2 BVH immediately as fallback, then asynchronously initialize WebGPU Hybrid pipeline
    this.ensureActiveBVHUpToDate();
    this.initWebGPUAndActivate();

    window.addEventListener('resize', this.onResize);
    this.animate();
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
      this.activePipeline === 'hybrid' &&
      this.webgpuBvhDirty &&
      this.hybridRenderer.isReady()
    ) {
      this.hybridRenderer.rebuildBVH(this.sceneManager.geometryRoot);
      this.webgpuBvhDirty = false;
    }
  }

  private setPipeline(pipeline: ActivePipeline): void {
    if (pipeline === 'hybrid' && !this.hybridRenderer.isReady()) {
      const msg = this.hybridRenderer.getInitError() || '正在初始化 WebGPU，请稍候…';
      this.selectionInfoEl.textContent = msg;
      return;
    }

    this.activePipeline = pipeline;
    this.btnModeRaster.classList.toggle('active', pipeline === 'raster');
    this.btnModePT.classList.toggle('active-pt', pipeline === 'pathtrace');
    this.btnModeHybrid.classList.toggle('active-hybrid', pipeline === 'hybrid');

    this.webgpuCanvas.style.display = pipeline === 'hybrid' ? 'block' : 'none';

    // Organize GUI folders cleanly according to active rendering pipeline
    if (pipeline === 'hybrid') {
      this.hybridFolder.open();
      this.ptFolder.close();
      this.svgfFolder.close();
      this.ensureActiveBVHUpToDate();
      this.hybridRenderer.resetHistory(false);
    } else if (pipeline === 'pathtrace') {
      this.hybridFolder.close();
      this.ptFolder.open();
      this.svgfFolder.open();
      this.ensureActiveBVHUpToDate();
      this.pathTraceRenderer.resetAccumulation(false);
    } else {
      this.hybridFolder.close();
      this.ptFolder.close();
      this.svgfFolder.close();
    }

    this.updateSelectionLabel();
  }

  private setupGui(): void {
    // =========================================================================
    // 1. WebGPU Hybrid Ray Tracing Controls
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

    this.hybridControllers.push(
      this.hybridFolder
        .add(hCfg, 'viewMode', hybridViews)
        .name('渲染视图')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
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
            hCfg.atrousIterations = 4;
          } else if (val === '4070s_balanced') {
            hCfg.renderScale = 1.0;
            hCfg.giScale = 0.5;
            hCfg.giBounces = 2;
            hCfg.atrousIterations = 4;
          } else {
            hCfg.renderScale = 0.75;
            hCfg.giScale = 0.5;
            hCfg.giBounces = 1;
            hCfg.atrousIterations = 3;
          }
          this.hybridControllers.forEach((c) => c.updateDisplay());
          this.hybridRenderer.resetHistory(false);
        }),
      // True pipeline-level feature toggles
      this.hybridFolder
        .add(hCfg, 'enableShadow')
        .name('开启 RT 软阴影')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
        .add(hCfg, 'enableAO')
        .name('开启 RT AO')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
        .add(hCfg, 'enableGI')
        .name('开启 RT GI 全局光照')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
        .add(hCfg, 'enableSpecular')
        .name('开启 RT 镜面反射')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
        .add(hCfg, 'enableSVGF')
        .name('开启 SVGF 时空降噪')
        .onChange(() => this.hybridRenderer.resetHistory(false)),
      this.hybridFolder
        .add(hCfg, 'renderScale', 0.5, 1.0, 0.05)
        .name('主渲染分辨率比例'),
      this.hybridFolder
        .add(hCfg, 'giScale', { '半分辨率 0.5x (双边上采样)': 0.5, '全分辨率 1.0x': 1.0 })
        .name('GI/反射 光追分辨率'),
      this.hybridFolder
        .add(hCfg, 'giBounces', 1, 3, 1)
        .name('GI 弹射次数')
        .onChange(() => this.hybridRenderer.resetHistory(true)),
      this.hybridFolder
        .add(hCfg, 'giIntensity', 0.0, 2.5, 0.05)
        .name('GI 间接光强度'),
      this.hybridFolder
        .add(hCfg, 'aoRadius', 0.2, 4.0, 0.05)
        .name('RT AO 半径')
        .onChange(() => this.hybridRenderer.resetHistory(true)),
      this.hybridFolder
        .add(hCfg, 'aoStrength', 0.0, 1.0, 0.05)
        .name('RT AO 强度'),
      this.hybridFolder
        .add(hCfg, 'atrousIterations', 1, 5, 1)
        .name('SVGF À-Trous 轮数'),
      this.hybridFolder
        .add(hCfg, 'phiColor', 0.5, 12.0, 0.2)
        .name('SVGF 方差亮度阈值'),
      this.hybridFolder
        .add(hCfg, 'exposure', 0.2, 3.0, 0.05)
        .name('曝光 (Exposure)')
    );
    this.hybridFolder.close();

    // =========================================================================
    // 2. WebGL2 Path Tracing Controls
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

    this.ptControllers.push(
      this.ptFolder
        .add(ptCfg, 'renderMode', viewModes)
        .name('渲染视图')
        .onChange(() => onPtParamChange(false)),
      this.ptFolder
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
        }),
      this.ptFolder
        .add(ptCfg, 'renderScale', 0.25, 1.0, 0.05)
        .name('静止分辨率比例')
        .onChange(() => onPtParamChange(false)),
      this.ptFolder
        .add(ptCfg, 'interactiveScale', 0.25, 1.0, 0.05)
        .name('移动降采样比例')
        .onChange(() => onPtParamChange(false)),
      this.ptFolder
        .add(ptCfg, 'maxBounces', 1, 8, 1)
        .name('最大弹射 (Bounces)')
        .onChange(() => onPtParamChange(false)),
      this.ptFolder
        .add(ptCfg, 'samplesPerFrame', 1, 4, 1)
        .name('每帧采样 (SPP/帧)')
        .onChange(() => onPtParamChange(false)),
      this.ptFolder.add(ptCfg, 'maxSamples', 32, 2048, 32).name('最大累积采样'),
      this.ptFolder
        .add(ptCfg, 'aoRadius', 0.2, 4.0, 0.05)
        .name('RT AO 采样半径')
        .onChange(() => onPtParamChange(true)),
      this.ptFolder
        .add(ptCfg, 'aoBlend', 0.0, 1.0, 0.05)
        .name('AO 叠加增强')
        .onChange(() => onPtParamChange(true)),
      this.ptFolder
        .add(ptCfg, 'envIntensity', 0.0, 2.0, 0.05)
        .name('环境天光强度')
        .onChange(() => onPtParamChange(true)),
      this.ptFolder.add(ptCfg, 'exposure', 0.2, 3.0, 0.05).name('曝光 (Exposure)')
    );
    this.ptFolder.open();

    // --- SVGF Real-Time Denoiser Controls (for WebGL2 Path Trace) ---
    this.svgfFolder = this.gui.addFolder('SVGF 实时降噪 (Path Trace)');
    this.ptControllers.push(
      this.svgfFolder
        .add(ptCfg, 'enableSVGF')
        .name('开启 SVGF 降噪')
        .onChange(() => this.pathTraceRenderer.resetAccumulation(false)),
      this.svgfFolder.add(ptCfg, 'splitCompare').name('分屏对比 (左降噪/右原始)'),
      this.svgfFolder.add(ptCfg, 'splitPos', 0.05, 0.95, 0.01).name('分屏线位置'),
      this.svgfFolder
        .add(ptCfg, 'atrousIterations', 1, 5, 1)
        .name('À-Trous 迭代轮数')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      this.svgfFolder
        .add(ptCfg, 'phiColor', 0.5, 12.0, 0.1)
        .name('方差亮度阈值 (φ_l)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      this.svgfFolder
        .add(ptCfg, 'phiNormal', 16, 256, 4)
        .name('法线边缘保护 (φ_n)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      this.svgfFolder
        .add(ptCfg, 'phiDepth', 0.01, 0.25, 0.005)
        .name('深度边缘保护 (φ_z)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      this.svgfFolder.add(ptCfg, 'temporalAlphaMin', 0.02, 0.25, 0.01).name('移动历史权重下限'),
      this.svgfFolder
        .add(ptCfg, 'adaptiveConverge')
        .name('静止自适应锐化收敛')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      this.svgfFolder.add(ptCfg, 'showVariance').name('显示方差引导图 (Debug)')
    );
    this.svgfFolder.open();

    // =========================================================================
    // 3. Shared Main Light Controls
    // =========================================================================
    const lightFolder = this.gui.addFolder('主光源 (Main Light)');
    const cfg = this.sceneManager.lightConfig;

    const onLightChanged = () => {
      this.sceneManager.applyLightConfig();
      this.pathTraceRenderer.resetAccumulation(true);
      this.hybridRenderer.resetHistory(true);
    };

    this.lightControllers.push(
      lightFolder.addColor(cfg, 'color').name('颜色').onChange(onLightChanged),
      lightFolder.add(cfg, 'intensity', 0, 100, 0.5).name('强度').onChange(onLightChanged),
      lightFolder.add(cfg, 'radius', 0.05, 1.5, 0.02).name('光源半径 (软阴影)').onChange(onLightChanged),
      lightFolder.add(cfg, 'x', -3.6, 3.6, 0.05).name('位置 X').onChange(onLightChanged),
      lightFolder.add(cfg, 'y', 0.3, 4.7, 0.05).name('位置 Y').onChange(onLightChanged),
      lightFolder.add(cfg, 'z', -3.6, 3.6, 0.05).name('位置 Z').onChange(onLightChanged)
    );
    lightFolder.open();

    // =========================================================================
    // 4. Quick Actions
    // =========================================================================
    const actionsFolder = this.gui.addFolder('快捷操作');
    const actions = {
      selectLight: () => this.selectObject(this.sceneManager.mainLightGroup),
      deleteSelected: () => this.deleteSelectedObject(),
      rebuildBvh: () => this.markSceneGeometryDirty(),
      resetCamera: () => {
        this.camera.position.set(0, 2.7, 7.6);
        this.orbitControls.target.set(0, 1.8, -0.5);
        this.orbitControls.update();
      },
    };
    actionsFolder.add(actions, 'selectLight').name('选中主光源');
    actionsFolder.add(actions, 'deleteSelected').name('删除选中物体 (Del)');
    actionsFolder.add(actions, 'rebuildBvh').name('手动重建 BVH');
    actionsFolder.add(actions, 'resetCamera').name('重置相机视角');
  }

  private setupToolbar(): void {
    this.btnModeRaster = document.getElementById('btn-mode-raster')!;
    this.btnModePT = document.getElementById('btn-mode-pathtrace')!;
    this.btnModeHybrid = document.getElementById('btn-mode-hybrid')!;
    const btnTranslate = document.getElementById('btn-translate')!;
    const btnRotate = document.getElementById('btn-rotate')!;
    const btnScale = document.getElementById('btn-scale')!;
    const btnDeselect = document.getElementById('btn-deselect')!;
    const btnImport = document.getElementById('btn-import-gltf')!;
    const fileInput = document.getElementById('file-gltf-input') as HTMLInputElement;
    const btnReset = document.getElementById('btn-reset-scene')!;

    this.btnModeRaster.addEventListener('click', () => this.setPipeline('raster'));
    this.btnModePT.addEventListener('click', () => this.setPipeline('pathtrace'));
    this.btnModeHybrid.addEventListener('click', () => this.setPipeline('hybrid'));

    const setMode = (mode: 'translate' | 'rotate' | 'scale') => {
      this.transformControls.setMode(mode);
      btnTranslate.classList.toggle('active', mode === 'translate');
      btnRotate.classList.toggle('active', mode === 'rotate');
      btnScale.classList.toggle('active', mode === 'scale');
    };

    btnTranslate.addEventListener('click', () => setMode('translate'));
    btnRotate.addEventListener('click', () => setMode('rotate'));
    btnScale.addEventListener('click', () => setMode('scale'));
    btnDeselect.addEventListener('click', () => this.selectObject(null));

    btnImport.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      if (file) {
        await this.importGltfFile(file);
        fileInput.value = '';
      }
    });

    btnReset.addEventListener('click', () => {
      this.selectObject(null);
      this.sceneManager.buildDefaultScene();
      this.lightControllers.forEach((c) => c.updateDisplay());
      this.markSceneGeometryDirty();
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
      this.pointerDownPos.set(e.clientX, e.clientY);
    });

    this.webglCanvas.addEventListener('pointerup', (e) => {
      if (e.button !== 0) return;
      const dist = Math.hypot(
        e.clientX - this.pointerDownPos.x,
        e.clientY - this.pointerDownPos.y
      );
      if (dist > 5 || this.transformControls.dragging) return;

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

  private async importGltfFile(file: File): Promise<void> {
    try {
      this.selectionInfoEl.textContent = `正在加载 ${file.name} ...`;
      const group = await this.modelLoader.loadFromFile(file);
      this.sceneManager.addImportedModel(group);
      this.selectObject(group);
      this.markSceneGeometryDirty();
    } catch (err) {
      console.error('Failed to load glTF/GLB:', err);
      this.selectionInfoEl.textContent = `导入失败: ${(err as Error).message}`;
    }
  }

  private selectObject(obj: THREE.Object3D | null): void {
    this.selectedObject = obj;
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
    if (!this.selectedObject) {
      const modeHint =
        this.activePipeline === 'hybrid'
          ? `WebGPU 混合光追就绪 (${this.hybridRenderer.getAdapterName()}) | `
          : '';
      this.selectionInfoEl.textContent =
        `${modeHint}未选中物体（左键点击物体选中，W/E/R 移动/旋转/缩放，支持拖入 .glb / .gltf）`;
      return;
    }
    const p = this.selectedObject.position;
    const s = this.selectedObject.scale;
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
  };

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    this.orbitControls.update();

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);

    const useHybrid =
      this.activePipeline === 'hybrid' &&
      this.hybridRenderer.isReady() &&
      !this.isDraggingGeometry;
    const usePathTrace =
      this.activePipeline === 'pathtrace' && !this.isDraggingGeometry;

    if (useHybrid) {
      // Render WebGPU Hybrid pipeline to the underlying WebGPU canvas
      this.hybridRenderer.render(
        this.camera,
        this.sceneManager.lightConfig,
        drawSize.x,
        drawSize.y,
        this.isDraggingLight
      );

      // Clear overlay WebGL2 canvas to fully transparent and draw gizmo if an object is selected
      this.renderer.setClearColor(0x000000, 0);
      this.renderer.clear();
      if (this.selectedObject) {
        this.renderer.render(this.gizmoScene, this.camera);
      }

      const hRes = this.hybridRenderer.getActiveResolution();
      const hViewMap: Record<HybridViewMode, string> = {
        final: 'HYBRID · FINAL',
        rt_shadow: 'HYBRID · SHADOW',
        rt_ao: 'HYBRID · AO',
        rt_gi: 'HYBRID · GI',
        rt_specular: 'HYBRID · SPEC',
        gbuffer: 'HYBRID · GBUF',
      };
      const giScaleLabel = this.hybridRenderer.config.giScale < 0.99 ? '0.5x GI' : '1.0x GI';

      this.perfHud.update({
        mode: hViewMap[this.hybridRenderer.config.viewMode],
        badgeStyle: 'hybrid',
        width: hRes.width,
        height: hRes.height,
        triangles: this.hybridRenderer.getTriangleCount(),
        drawCalls: `1 + ${this.hybridRenderer.getLastDispatchCount()} CS`,
        geometries: 1,
        samples: this.hybridRenderer.config.enableSVGF ? `SVGF · ${giScaleLabel}` : `1 spp Raw`,
        bvhBuildMs: this.hybridRenderer.getBuildTimeMs(),
      });
      return;
    }

    // WebGL2 path (PathTrace or Raster / Geometry Drag Preview)
    this.renderer.setClearColor(0x0d0f14, 1);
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
      const prefix = this.pathTraceRenderer.config.enableSVGF ? 'SVGF' : 'PT';
      const modeLabelMap: Record<PathTraceRenderMode, string> = {
        full: `${prefix} · FULL`,
        rt_shadow: `${prefix} · SHADOW`,
        rt_ao: `${prefix} · AO`,
        rt_gi: `${prefix} · GI`,
        direct_only: `${prefix} · DIRECT`,
        albedo_normal: 'PT · DEBUG',
      };
      this.perfHud.update({
        mode: modeLabelMap[this.pathTraceRenderer.config.renderMode],
        badgeStyle: 'pathtrace',
        width: ptRes.width,
        height: ptRes.height,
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
