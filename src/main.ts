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

type ActivePipeline = 'raster' | 'pathtrace';

class App {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private camera: THREE.PerspectiveCamera;
  private orbitControls: OrbitControls;
  private transformControls: TransformControls;
  private gizmoScene: THREE.Scene;

  private sceneManager: SceneManager;
  private modelLoader: ModelLoader;
  private pathTraceRenderer: PathTraceRenderer;
  private perfHud: PerfHud;
  private gui: GUI;

  private activePipeline: ActivePipeline = 'pathtrace';
  private isDraggingGeometry = false;
  private isDraggingLight = false;
  private bvhDirty = true;

  private raycaster = new THREE.Raycaster();
  private pointerDownPos = new THREE.Vector2();
  private selectedObject: THREE.Object3D | null = null;
  private selectionInfoEl: HTMLElement;

  private lightControllers: Array<{ updateDisplay(): void }> = [];
  private ptControllers: Array<{ updateDisplay(): void }> = [];

  constructor() {
    this.canvas = document.getElementById('viewport') as HTMLCanvasElement;
    this.selectionInfoEl = document.getElementById('selection-info')!;

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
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
    this.perfHud = new PerfHud();

    // Camera orbit controls
    this.orbitControls = new OrbitControls(this.camera, this.canvas);
    this.orbitControls.target.set(0, 1.8, -0.5);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.08;
    this.orbitControls.update();

    // Dedicated overlay scene for TransformControls so gizmos render cleanly over Path Tracing too
    this.gizmoScene = new THREE.Scene();
    this.transformControls = new TransformControls(this.camera, this.canvas);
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
        }
      }
    });

    this.transformControls.addEventListener('objectChange', () => {
      if (this.selectedObject === this.sceneManager.mainLightGroup) {
        this.sceneManager.syncLightConfigFromTransform();
        this.lightControllers.forEach((c) => c.updateDisplay());
        this.pathTraceRenderer.resetAccumulation(true);
      }
      this.updateSelectionLabel();
    });

    this.gui = new GUI({ title: '控制面板', width: 280 });
    this.setupGui();
    this.setupToolbar();
    this.setupInteraction();
    this.setupDragAndDrop();

    // Build initial BVH for path tracing
    this.ensureBVHUpToDate();

    window.addEventListener('resize', this.onResize);
    this.animate();
  }

  private markSceneGeometryDirty(): void {
    this.bvhDirty = true;
    if (this.activePipeline === 'pathtrace') {
      this.ensureBVHUpToDate();
    }
  }

  private ensureBVHUpToDate(): void {
    if (!this.bvhDirty) return;
    this.pathTraceRenderer.rebuildBVH(this.sceneManager.geometryRoot);
    this.bvhDirty = false;
  }

  private setupGui(): void {
    // --- Path Tracing Controls ---
    const ptFolder = this.gui.addFolder('路径追踪 (WebGL2 Path Trace)');
    const ptCfg = this.pathTraceRenderer.config;

    const viewModes: Record<string, PathTraceRenderMode> = {
      '完整路径追踪 (Shadow+AO+GI)': 'full',
      '光追软阴影 (RT Shadow)': 'rt_shadow',
      '光追 AO (RT AO)': 'rt_ao',
      '光追间接光 (RT GI Only)': 'rt_gi',
      '仅直接光 (Direct Only)': 'direct_only',
      'Albedo / Normal 调试': 'albedo_normal',
    };

    const presetState = {
      preset: '4070s',
    };

    const onPtParamChange = (interactive = false) => {
      this.pathTraceRenderer.resetAccumulation(interactive);
    };

    this.ptControllers.push(
      ptFolder
        .add(ptCfg, 'renderMode', viewModes)
        .name('渲染视图')
        .onChange(() => onPtParamChange(false)),
      ptFolder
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
      ptFolder
        .add(ptCfg, 'renderScale', 0.25, 1.0, 0.05)
        .name('静止分辨率比例')
        .onChange(() => onPtParamChange(false)),
      ptFolder
        .add(ptCfg, 'interactiveScale', 0.25, 1.0, 0.05)
        .name('移动降采样比例')
        .onChange(() => onPtParamChange(false)),
      ptFolder
        .add(ptCfg, 'maxBounces', 1, 8, 1)
        .name('最大弹射 (Bounces)')
        .onChange(() => onPtParamChange(false)),
      ptFolder
        .add(ptCfg, 'samplesPerFrame', 1, 4, 1)
        .name('每帧采样 (SPP/帧)')
        .onChange(() => onPtParamChange(false)),
      ptFolder
        .add(ptCfg, 'maxSamples', 32, 2048, 32)
        .name('最大累积采样'),
      ptFolder
        .add(ptCfg, 'aoRadius', 0.2, 4.0, 0.05)
        .name('RT AO 采样半径')
        .onChange(() => onPtParamChange(true)),
      ptFolder
        .add(ptCfg, 'aoBlend', 0.0, 1.0, 0.05)
        .name('AO 叠加增强')
        .onChange(() => onPtParamChange(true)),
      ptFolder
        .add(ptCfg, 'envIntensity', 0.0, 2.0, 0.05)
        .name('环境天光强度')
        .onChange(() => onPtParamChange(true)),
      ptFolder
        .add(ptCfg, 'exposure', 0.2, 3.0, 0.05)
        .name('曝光 (Exposure)')
    );
    ptFolder.open();

    // --- SVGF Real-Time Denoiser Controls ---
    const svgfFolder = this.gui.addFolder('SVGF 实时降噪 (Denoiser)');
    this.ptControllers.push(
      svgfFolder
        .add(ptCfg, 'enableSVGF')
        .name('开启 SVGF 降噪')
        .onChange(() => this.pathTraceRenderer.resetAccumulation(false)),
      svgfFolder
        .add(ptCfg, 'splitCompare')
        .name('分屏对比 (左降噪/右原始)'),
      svgfFolder
        .add(ptCfg, 'splitPos', 0.05, 0.95, 0.01)
        .name('分屏线位置'),
      svgfFolder
        .add(ptCfg, 'atrousIterations', 1, 5, 1)
        .name('À-Trous 迭代轮数')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      svgfFolder
        .add(ptCfg, 'phiColor', 0.5, 12.0, 0.1)
        .name('方差亮度阈值 (φ_l)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      svgfFolder
        .add(ptCfg, 'phiNormal', 16, 256, 4)
        .name('法线边缘保护 (φ_n)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      svgfFolder
        .add(ptCfg, 'phiDepth', 0.01, 0.25, 0.005)
        .name('深度边缘保护 (φ_z)')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      svgfFolder
        .add(ptCfg, 'temporalAlphaMin', 0.02, 0.25, 0.01)
        .name('移动历史权重下限'),
      svgfFolder
        .add(ptCfg, 'adaptiveConverge')
        .name('静止自适应锐化收敛')
        .onChange(() => this.pathTraceRenderer.invalidateFilter()),
      svgfFolder
        .add(ptCfg, 'showVariance')
        .name('显示方差引导图 (Debug)')
    );
    svgfFolder.open();

    // --- Main Light Controls ---
    const lightFolder = this.gui.addFolder('主光源 (Main Light)');
    const cfg = this.sceneManager.lightConfig;

    const onLightChanged = () => {
      this.sceneManager.applyLightConfig();
      this.pathTraceRenderer.resetAccumulation(true);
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

    // --- Quick Actions ---
    const actionsFolder = this.gui.addFolder('快捷操作');
    const actions = {
      selectLight: () => this.selectObject(this.sceneManager.mainLightGroup),
      deleteSelected: () => this.deleteSelectedObject(),
      rebuildBvh: () => {
        this.bvhDirty = true;
        this.ensureBVHUpToDate();
      },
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
    const btnModeRaster = document.getElementById('btn-mode-raster')!;
    const btnModePT = document.getElementById('btn-mode-pathtrace')!;
    const btnTranslate = document.getElementById('btn-translate')!;
    const btnRotate = document.getElementById('btn-rotate')!;
    const btnScale = document.getElementById('btn-scale')!;
    const btnDeselect = document.getElementById('btn-deselect')!;
    const btnImport = document.getElementById('btn-import-gltf')!;
    const fileInput = document.getElementById('file-gltf-input') as HTMLInputElement;
    const btnReset = document.getElementById('btn-reset-scene')!;

    const setPipeline = (pipeline: ActivePipeline) => {
      this.activePipeline = pipeline;
      btnModeRaster.classList.toggle('active', pipeline === 'raster');
      btnModePT.classList.toggle('active-pt', pipeline === 'pathtrace');
      if (pipeline === 'pathtrace') {
        this.ensureBVHUpToDate();
        this.pathTraceRenderer.resetAccumulation(false);
      }
    };

    btnModeRaster.addEventListener('click', () => setPipeline('raster'));
    btnModePT.addEventListener('click', () => setPipeline('pathtrace'));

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
    this.canvas.addEventListener('pointerdown', (e) => {
      this.pointerDownPos.set(e.clientX, e.clientY);
    });

    this.canvas.addEventListener('pointerup', (e) => {
      if (e.button !== 0) return;
      const dist = Math.hypot(
        e.clientX - this.pointerDownPos.x,
        e.clientY - this.pointerDownPos.y
      );
      if (dist > 5 || this.transformControls.dragging) return;

      const rect = this.canvas.getBoundingClientRect();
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
      this.selectionInfoEl.textContent =
        '未选中物体（左键点击物体选中，W/E/R 切换移动/旋转/缩放，支持拖入 .glb / .gltf）';
      return;
    }
    const p = this.selectedObject.position;
    const s = this.selectedObject.scale;
    const hint =
      this.activePipeline === 'pathtrace' && !this.selectedObject.userData.isMainLight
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
  };

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    this.orbitControls.update();

    this.renderer.clear();

    const usePathTrace =
      this.activePipeline === 'pathtrace' && !this.isDraggingGeometry;

    if (usePathTrace) {
      this.pathTraceRenderer.render(
        this.camera,
        this.sceneManager.lightConfig,
        this.isDraggingLight
      );
    } else {
      this.renderer.render(this.sceneManager.scene, this.camera);
    }

    // Render TransformControls gizmo overlay on top of either Raster or PathTrace output
    if (this.selectedObject) {
      this.renderer.clearDepth();
      this.renderer.render(this.gizmoScene, this.camera);
    }

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);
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
        isPathTrace: true,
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
        isPathTrace: false,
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
