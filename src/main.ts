import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { TransformControls } from 'three/examples/jsm/controls/TransformControls.js';
import GUI from 'lil-gui';
import { SceneManager } from './scene/SceneManager';
import { ModelLoader } from './scene/GltfLoader';
import { PerfHud } from './ui/PerfHud';

class App {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private camera: THREE.PerspectiveCamera;
  private orbitControls: OrbitControls;
  private transformControls: TransformControls;
  private sceneManager: SceneManager;
  private modelLoader: ModelLoader;
  private perfHud: PerfHud;
  private gui: GUI;

  private raycaster = new THREE.Raycaster();
  private pointerDownPos = new THREE.Vector2();
  private selectedObject: THREE.Object3D | null = null;
  private selectionInfoEl: HTMLElement;
  private lightControllers: Array<{ updateDisplay(): void }> = [];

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

    this.camera = new THREE.PerspectiveCamera(
      50,
      window.innerWidth / window.innerHeight,
      0.1,
      100
    );
    this.camera.position.set(0, 2.7, 7.6);

    this.sceneManager = new SceneManager();
    this.modelLoader = new ModelLoader();
    this.perfHud = new PerfHud();

    // Camera orbit controls
    this.orbitControls = new OrbitControls(this.camera, this.canvas);
    this.orbitControls.target.set(0, 1.8, -0.5);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.08;
    this.orbitControls.update();

    // Object transform gizmo
    this.transformControls = new TransformControls(this.camera, this.canvas);
    this.transformControls.setMode('translate');
    this.sceneManager.scene.add(this.transformControls.getHelper());

    this.transformControls.addEventListener('dragging-changed', (event) => {
      this.orbitControls.enabled = !event.value;
    });

    this.transformControls.addEventListener('objectChange', () => {
      if (this.selectedObject === this.sceneManager.mainLightGroup) {
        this.sceneManager.syncLightConfigFromTransform();
        this.lightControllers.forEach((c) => c.updateDisplay());
      }
      this.updateSelectionLabel();
    });

    this.gui = new GUI({ title: '控制面板', width: 270 });
    this.setupGui();
    this.setupToolbar();
    this.setupInteraction();
    this.setupDragAndDrop();

    window.addEventListener('resize', this.onResize);
    this.animate();
  }

  private setupGui(): void {
    const lightFolder = this.gui.addFolder('主光源 (Main Light)');
    const cfg = this.sceneManager.lightConfig;

    this.lightControllers.push(
      lightFolder.addColor(cfg, 'color').name('颜色').onChange(() => {
        this.sceneManager.applyLightConfig();
      }),
      lightFolder.add(cfg, 'intensity', 0, 100, 0.5).name('强度').onChange(() => {
        this.sceneManager.applyLightConfig();
      }),
      lightFolder.add(cfg, 'radius', 0.05, 1.5, 0.02).name('光源半径').onChange(() => {
        this.sceneManager.applyLightConfig();
      }),
      lightFolder.add(cfg, 'x', -3.6, 3.6, 0.05).name('位置 X').onChange(() => {
        this.sceneManager.applyLightConfig();
      }),
      lightFolder.add(cfg, 'y', 0.3, 4.7, 0.05).name('位置 Y').onChange(() => {
        this.sceneManager.applyLightConfig();
      }),
      lightFolder.add(cfg, 'z', -3.6, 3.6, 0.05).name('位置 Z').onChange(() => {
        this.sceneManager.applyLightConfig();
      })
    );
    lightFolder.open();

    const actionsFolder = this.gui.addFolder('快捷操作');
    const actions = {
      selectLight: () => this.selectObject(this.sceneManager.mainLightGroup),
      deleteSelected: () => this.deleteSelectedObject(),
      resetCamera: () => {
        this.camera.position.set(0, 2.7, 7.6);
        this.orbitControls.target.set(0, 1.8, -0.5);
        this.orbitControls.update();
      },
    };
    actionsFolder.add(actions, 'selectLight').name('选中主光源');
    actionsFolder.add(actions, 'deleteSelected').name('删除选中物体 (Del)');
    actionsFolder.add(actions, 'resetCamera').name('重置相机视角');
  }

  private setupToolbar(): void {
    const btnTranslate = document.getElementById('btn-translate')!;
    const btnRotate = document.getElementById('btn-rotate')!;
    const btnScale = document.getElementById('btn-scale')!;
    const btnDeselect = document.getElementById('btn-deselect')!;
    const btnImport = document.getElementById('btn-import-gltf')!;
    const fileInput = document.getElementById('file-gltf-input') as HTMLInputElement;
    const btnReset = document.getElementById('btn-reset-scene')!;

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
      // Treat as click only if pointer barely moved (not an orbit drag)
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
    this.selectionInfoEl.textContent =
      `已选中: ${this.selectedObject.name || 'Object'} | ` +
      `Pos(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}) | ` +
      `Scale(${s.x.toFixed(2)}, ${s.y.toFixed(2)}, ${s.z.toFixed(2)})`;
  }

  private onResize = (): void => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    this.orbitControls.update();

    this.renderer.render(this.sceneManager.scene, this.camera);

    const drawSize = new THREE.Vector2();
    this.renderer.getDrawingBufferSize(drawSize);
    const info = this.renderer.info;

    this.perfHud.update({
      mode: 'RASTER',
      isPathTrace: false,
      width: drawSize.x,
      height: drawSize.y,
      triangles: info.render.triangles,
      drawCalls: info.render.calls,
      geometries: info.memory.geometries,
      samples: null,
      bvhBuildMs: null,
    });
  };
}

new App();
