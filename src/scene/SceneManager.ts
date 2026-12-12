import * as THREE from 'three';

export type ScenePresetId = 'campus' | 'studio';
export type MainLightType = 'point' | 'sun';
export type SkyMode = 'studio' | 'daylight';

export interface MainLightConfig {
  type: MainLightType;
  color: string;
  intensity: number;
  /** Point light sphere radius (meters) when type === 'point' */
  radius: number;
  /** Point light world position when type === 'point' */
  x: number;
  y: number;
  z: number;
  /** Directional sun azimuth in degrees (0 = +Z, 90 = +X, 301 = SW afternoon) */
  sunAzimuth: number;
  /** Directional sun elevation in degrees (5..85) */
  sunElevation: number;
  /** Sun angular radius in degrees for soft RT shadows (0.2..8.0) */
  sunAngularRadius: number;
  /** Sky/environment backdrop mode */
  skyMode: SkyMode;
  /** Sky/environment intensity multiplier */
  skyIntensity: number;
  /** Sunny cumulus cloud coverage [0..1] */
  cloudCoverage: number;
}

export interface CampusMaterialConfig {
  /** Low-E architectural glass reflection strength [0.2..1.0] */
  glassReflectivity: number;
  /** Architectural glass mirror roughness [0.02..0.25] */
  glassRoughness: number;
}

export interface CameraPreset {
  id: string;
  label: string;
  position: [number, number, number];
  target: [number, number, number];
}

export const CAMPUS_CAMERA_PRESETS: CameraPreset[] = [
  {
    id: 'aerial_sw',
    label: '鸟瞰全景 (西南 → 东北)',
    position: [-124, 126, 162],
    target: [8, 8, -12],
  },
  {
    id: 'overview_se',
    label: '东南俯视 (全园视角)',
    position: [172, 132, 138],
    target: [-4, 10, -14],
  },
  {
    id: 'closeup_facade',
    label: '立面特写 (百叶与幕墙)',
    position: [-104, 44, 86],
    target: [-48, 22, 30],
  },
  {
    id: 'plaza_street',
    label: '广场人视 (1:1 真实尺度)',
    position: [36, 4.5, 52],
    target: [-10, 12, -16],
  },
];

export const STUDIO_CAMERA_PRESET: CameraPreset = {
  id: 'studio_default',
  label: '室内默认视角',
  position: [0, 2.7, 7.6],
  target: [0, 1.8, -0.5],
};

export class SceneManager {
  public readonly scene: THREE.Scene;
  /** Group containing all scene geometry that participates in ray tracing (floor, walls, campus, imported glTFs) */
  public readonly geometryRoot: THREE.Group;
  /** Selectable top-level objects for TransformControls */
  public readonly selectableObjects: THREE.Object3D[] = [];

  public readonly mainLightGroup: THREE.Group;
  public readonly pointLight: THREE.PointLight;
  public readonly sunLight: THREE.DirectionalLight;
  public readonly fillAmbientLight: THREE.HemisphereLight;
  public readonly lightProxyMesh: THREE.Mesh;

  public activePreset: ScenePresetId = 'campus';

  public readonly lightConfig: MainLightConfig = {
    type: 'sun',
    color: '#fff5e6',
    intensity: 4.2,
    radius: 0.45,
    x: 0.0,
    y: 4.35,
    z: 0.2,
    sunAzimuth: 301,
    sunElevation: 44,
    sunAngularRadius: 1.2,
    skyMode: 'daylight',
    skyIntensity: 1.05,
    cloudCoverage: 0.52,
  };

  public readonly campusMaterialConfig: CampusMaterialConfig = {
    glassReflectivity: 0.9,
    glassRoughness: 0.035,
  };

  private importedRoots: THREE.Object3D[] = [];
  private campusModelRoot: THREE.Group | null = null;
  private tempSunDir = new THREE.Vector3();
  private rasterSkyBackground: THREE.Texture | null = null;
  private rasterSkyEnvironment: THREE.Texture | null = null;

  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#8ebae5');

    this.geometryRoot = new THREE.Group();
    this.geometryRoot.name = 'GeometryRoot';
    this.scene.add(this.geometryRoot);

    // Hemisphere fill light for WebGL rasterization mode
    this.fillAmbientLight = new THREE.HemisphereLight('#c4dcff', '#7b746a', 0.9);
    this.scene.add(this.fillAmbientLight);

    // Main light group (selectable & draggable in studio point-light mode)
    this.mainLightGroup = new THREE.Group();
    this.mainLightGroup.name = 'MainLight';
    this.mainLightGroup.userData.selectable = true;
    this.mainLightGroup.userData.isMainLight = true;
    this.mainLightGroup.position.set(
      this.lightConfig.x,
      this.lightConfig.y,
      this.lightConfig.z
    );

    this.pointLight = new THREE.PointLight(
      this.lightConfig.color,
      28,
      30,
      2
    );
    this.pointLight.castShadow = true;
    this.pointLight.shadow.mapSize.set(2048, 2048);
    this.pointLight.shadow.bias = -0.0005;
    this.pointLight.shadow.normalBias = 0.02;
    this.pointLight.shadow.radius = 4;
    this.mainLightGroup.add(this.pointLight);

    // Visual proxy sphere for the indoor spherical area light (excluded from BVH geometryRoot)
    const proxyGeo = new THREE.SphereGeometry(1, 24, 16);
    const proxyMat = new THREE.MeshBasicMaterial({
      color: this.lightConfig.color,
    });
    this.lightProxyMesh = new THREE.Mesh(proxyGeo, proxyMat);
    this.lightProxyMesh.name = 'MainLightProxy';
    this.lightProxyMesh.scale.setScalar(this.lightConfig.radius);
    this.mainLightGroup.add(this.lightProxyMesh);
    this.scene.add(this.mainLightGroup);

    // Directional Sunlight for outdoor real-world-scale campus rasterization
    this.sunLight = new THREE.DirectionalLight(this.lightConfig.color, this.lightConfig.intensity);
    this.sunLight.name = 'SunLight';
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 700;
    const shadowExtent = 185;
    this.sunLight.shadow.camera.left = -shadowExtent;
    this.sunLight.shadow.camera.right = shadowExtent;
    this.sunLight.shadow.camera.top = shadowExtent;
    this.sunLight.shadow.camera.bottom = -shadowExtent;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.shadow.normalBias = 0.25;
    this.sunLight.target.position.set(6, 0, -5);
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    this.buildCampusEnvironmentBase();
  }

  /** Computes normalized direction vector pointing FROM the scene TOWARD the sun. */
  public getSunDirection(target = new THREE.Vector3()): THREE.Vector3 {
    const azim = THREE.MathUtils.degToRad(this.lightConfig.sunAzimuth);
    const elev = THREE.MathUtils.degToRad(
      THREE.MathUtils.clamp(this.lightConfig.sunElevation, 2, 89)
    );
    const cosE = Math.cos(elev);
    return target.set(
      cosE * Math.sin(azim),
      Math.sin(elev),
      cosE * Math.cos(azim)
    ).normalize();
  }

  /**
   * Builds the outdoor campus base ground apron (1:1 real-world meters) and configures
   * daylight sun lighting. Call `setCampusModel()` once `campus_park.glb` finishes loading.
   */
  public buildCampusEnvironmentBase(): void {
    this.activePreset = 'campus';
    this.clearGeometryRoot();
    this.selectableObjects.length = 0;
    this.importedRoots.length = 0;
    this.campusModelRoot = null;

    // Surrounding urban ground plane beneath the 305m x 285m campus site slab (slab bottom is at y = -1.2m)
    const groundGeo = new THREE.PlaneGeometry(1400, 1400);
    groundGeo.rotateX(-Math.PI / 2);
    const groundMat = new THREE.MeshStandardMaterial({
      color: '#5a6068',
      roughness: 0.94,
      metalness: 0.0,
    });
    const outerGround = new THREE.Mesh(groundGeo, groundMat);
    outerGround.name = 'CampusHorizonGround';
    outerGround.position.set(6, -1.24, -5);
    outerGround.receiveShadow = true;
    this.geometryRoot.add(outerGround);

    // Outdoor afternoon sun defaults (matches Blender campus preview lighting)
    this.lightConfig.type = 'sun';
    this.lightConfig.color = '#fff5e6';
    this.lightConfig.intensity = 4.2;
    this.lightConfig.sunAzimuth = 301;
    this.lightConfig.sunElevation = 44;
    this.lightConfig.sunAngularRadius = 1.2;
    this.lightConfig.skyMode = 'daylight';
    this.lightConfig.skyIntensity = 1.05;
    this.lightConfig.cloudCoverage = 0.52;

    this.applyLightConfig();
  }

  /** Sets the baked equirectangular sunny skybox + PMREM environment map for WebGL raster mode. */
  public setRasterSkyMaps(
    background: THREE.Texture | null,
    environment: THREE.Texture | null
  ): void {
    this.rasterSkyBackground = background;
    this.rasterSkyEnvironment = environment;
    if (this.lightConfig.type === 'sun') {
      this.scene.background = background ?? new THREE.Color('#8cb7e2');
      this.scene.environment = environment;
    }
  }

  /** Attaches the real-world-scale campus GLB model to the outdoor scene. */
  public setCampusModel(modelRoot: THREE.Group): void {
    if (this.campusModelRoot) {
      this.geometryRoot.remove(this.campusModelRoot);
      this.disposeObject(this.campusModelRoot);
      this.campusModelRoot = null;
    }
    modelRoot.userData.isCampusBase = true;
    modelRoot.userData.selectable = false;
    this.campusModelRoot = modelRoot;
    this.geometryRoot.add(modelRoot);
    this.applyCampusMaterialTuning(modelRoot);
  }

  /**
   * Upgrades architectural glass materials on the campus model for vivid Low-E sky/cloud
   * & building reflections across WebGPU Hybrid, WebGL2 PathTrace, and WebGL Raster.
   */
  public applyCampusMaterialTuning(targetRoot: THREE.Object3D | null = this.geometryRoot): void {
    if (!targetRoot) return;

    const refl = THREE.MathUtils.clamp(this.campusMaterialConfig.glassReflectivity, 0.2, 1.0);
    const rough = THREE.MathUtils.clamp(this.campusMaterialConfig.glassRoughness, 0.02, 0.3);
    const visited = new Set<THREE.Material>();

    targetRoot.traverse((child) => {
      if (!(child as THREE.Mesh).isMesh) return;
      const mesh = child as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

      for (const m of mats) {
        if (!m || visited.has(m) || !(m instanceof THREE.MeshStandardMaterial)) continue;
        visited.add(m);

        const name = m.name || '';
        if (name === 'CurtainGlass') {
          // Lift overly dark glass_curtain_albedo.png (linear ~0.03) into bright Low-E reflective
          // silver-blue glass panes while preserving subtle architectural mullion seam lines.
          if (m.map && m.map.image && !m.userData.liftedGlassMap) {
            const lifted = this.createLiftedGlassMap(m.map.image as CanvasImageSource);
            if (lifted) {
              m.map = lifted;
              m.userData.liftedGlassMap = true;
            }
          }
          // Scale overall F0 reflectivity cleanly with glassReflectivity
          const tint = 0.42 + 0.58 * refl;
          m.color.setRGB(tint * 0.88, tint * 0.96, tint * 1.05);
          m.metalness = THREE.MathUtils.clamp(0.55 + 0.40 * refl, 0.5, 0.96);
          m.roughness = rough;
          m.envMapIntensity = 1.35;
          m.needsUpdate = true;
        } else if (name === 'AtriumGlass') {
          const tint = 0.35 + 0.55 * refl;
          m.color.setRGB(tint * 0.55, tint * 0.78, tint * 0.96);
          m.metalness = THREE.MathUtils.clamp(0.55 + 0.38 * refl, 0.5, 0.95);
          m.roughness = rough;
          m.envMapIntensity = 1.35;
          m.needsUpdate = true;
        } else if (name === 'CanopyGlass') {
          const tint = 0.42 + 0.50 * refl;
          m.color.setRGB(tint * 0.68, tint * 0.88, tint * 1.0);
          m.metalness = THREE.MathUtils.clamp(0.50 + 0.38 * refl, 0.45, 0.92);
          m.roughness = rough;
          m.envMapIntensity = 1.3;
          m.needsUpdate = true;
        } else if (name === 'RoofSolarPanel') {
          const tint = 0.30 + 0.45 * refl;
          m.color.setRGB(tint * 0.22, tint * 0.40, tint * 0.75);
          m.metalness = THREE.MathUtils.clamp(0.55 + 0.28 * refl, 0.5, 0.88);
          m.roughness = Math.max(rough * 1.6, 0.055);
          m.envMapIntensity = 1.2;
          m.needsUpdate = true;
        } else if (name === 'MetalSilverLouver' || name === 'MetalChampagne') {
          m.envMapIntensity = 1.15;
          m.needsUpdate = true;
        }
      }
    });
  }

  private createLiftedGlassMap(image: CanvasImageSource): THREE.CanvasTexture | null {
    try {
      const w = (image as HTMLImageElement).width || 512;
      const h = (image as HTMLImageElement).height || 512;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;

      ctx.drawImage(image, 0, 0, w, h);
      const imgData = ctx.getImageData(0, 0, w, h);
      const d = imgData.data;

      // Original glass_curtain_albedo has panes around sRGB (33, 56, 77) and seams around (19, 42, 62).
      // Remap to luminous architectural Low-E silver-blue panes (~195, 220, 240) with crisp subtle seams.
      for (let i = 0; i < d.length; i += 4) {
        const lum = (d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114) / 255.0;
        const paneMask = THREE.MathUtils.smoothstep(lum, 0.11, 0.20);
        const r = THREE.MathUtils.lerp(72, 188, paneMask);
        const g = THREE.MathUtils.lerp(94, 218, paneMask);
        const b = THREE.MathUtils.lerp(116, 242, paneMask);
        d[i + 0] = Math.min(255, Math.round(r));
        d[i + 1] = Math.min(255, Math.round(g));
        d[i + 2] = Math.min(255, Math.round(b));
      }
      ctx.putImageData(imgData, 0, 0);

      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.flipY = false;
      tex.needsUpdate = true;
      return tex;
    } catch {
      return null;
    }
  }

  /** Builds the original 8m x 8m x 5m indoor Cornell-inspired studio room demo. */
  public buildStudioScene(): void {
    this.activePreset = 'studio';
    this.clearGeometryRoot();
    this.selectableObjects.length = 0;
    this.importedRoots.length = 0;
    this.campusModelRoot = null;

    // Main spherical area light is selectable in indoor studio mode
    this.selectableObjects.push(this.mainLightGroup);

    // --- Room: Floor + 3 Walls + Ceiling (Cornell-inspired studio for clear Shadow / AO / GI) ---
    const roomGroup = new THREE.Group();
    roomGroup.name = 'StudioRoom';
    const roomWidth = 8;
    const roomDepth = 8;
    const roomHeight = 5;
    const wallThickness = 0.2;

    const floorMat = new THREE.MeshStandardMaterial({
      color: '#d6d4cf',
      roughness: 0.85,
      metalness: 0.0,
    });
    const backWallMat = new THREE.MeshStandardMaterial({
      color: '#dcdad5',
      roughness: 0.9,
      metalness: 0.0,
    });
    const leftWallMat = new THREE.MeshStandardMaterial({
      color: '#c93c34', // Warm red wall -> strong red GI bounce
      roughness: 0.9,
      metalness: 0.0,
    });
    const rightWallMat = new THREE.MeshStandardMaterial({
      color: '#2e7d5b', // Deep emerald-teal wall -> strong green GI bounce
      roughness: 0.9,
      metalness: 0.0,
    });
    const ceilingMat = new THREE.MeshStandardMaterial({
      color: '#d8d6d2',
      roughness: 0.92,
      metalness: 0.0,
    });

    // Floor (top surface at y = 0)
    const floor = new THREE.Mesh(
      new THREE.BoxGeometry(roomWidth, wallThickness, roomDepth),
      floorMat
    );
    floor.name = 'Floor';
    floor.position.set(0, -wallThickness / 2, 0);
    floor.receiveShadow = true;
    roomGroup.add(floor);

    // Ceiling (bottom surface at y = roomHeight)
    const ceiling = new THREE.Mesh(
      new THREE.BoxGeometry(roomWidth, wallThickness, roomDepth),
      ceilingMat
    );
    ceiling.name = 'Ceiling';
    ceiling.position.set(0, roomHeight + wallThickness / 2, 0);
    ceiling.receiveShadow = true;
    roomGroup.add(ceiling);

    // Back wall (inner surface at z = -roomDepth / 2)
    const backWall = new THREE.Mesh(
      new THREE.BoxGeometry(roomWidth, roomHeight, wallThickness),
      backWallMat
    );
    backWall.name = 'BackWall';
    backWall.position.set(0, roomHeight / 2, -roomDepth / 2 - wallThickness / 2);
    backWall.receiveShadow = true;
    roomGroup.add(backWall);

    // Left wall (inner surface at x = -roomWidth / 2)
    const leftWall = new THREE.Mesh(
      new THREE.BoxGeometry(wallThickness, roomHeight, roomDepth),
      leftWallMat
    );
    leftWall.name = 'LeftRedWall';
    leftWall.position.set(-roomWidth / 2 - wallThickness / 2, roomHeight / 2, 0);
    leftWall.receiveShadow = true;
    roomGroup.add(leftWall);

    // Right wall (inner surface at x = +roomWidth / 2)
    const rightWall = new THREE.Mesh(
      new THREE.BoxGeometry(wallThickness, roomHeight, roomDepth),
      rightWallMat
    );
    rightWall.name = 'RightGreenWall';
    rightWall.position.set(roomWidth / 2 + wallThickness / 2, roomHeight / 2, 0);
    rightWall.receiveShadow = true;
    roomGroup.add(rightWall);

    // Subtle decorative divider pillar on back-right to create extra AO crevices
    const pillar = new THREE.Mesh(
      new THREE.BoxGeometry(0.55, roomHeight, 0.55),
      backWallMat
    );
    pillar.name = 'CornerPillar';
    pillar.position.set(3.2, roomHeight / 2, -3.2);
    pillar.castShadow = true;
    pillar.receiveShadow = true;
    roomGroup.add(pillar);

    this.geometryRoot.add(roomGroup);

    // --- Hero Primitives (selectable & transformable) ---
    const tallBox = new THREE.Mesh(
      new THREE.BoxGeometry(1.5, 2.7, 1.5),
      new THREE.MeshStandardMaterial({
        color: '#ebe9e4',
        roughness: 0.88,
        metalness: 0.0,
      })
    );
    tallBox.name = 'MatteBox';
    tallBox.position.set(-1.35, 1.35, -1.1);
    tallBox.rotation.y = 0.38;
    tallBox.castShadow = true;
    tallBox.receiveShadow = true;
    this.registerSelectable(tallBox);

    const metalSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.85, 64, 48),
      new THREE.MeshStandardMaterial({
        color: '#f2c166',
        roughness: 0.18,
        metalness: 0.92,
      })
    );
    metalSphere.name = 'GoldSphere';
    metalSphere.position.set(1.3, 0.85, -0.75);
    metalSphere.castShadow = true;
    metalSphere.receiveShadow = true;
    this.registerSelectable(metalSphere);

    const torusKnot = new THREE.Mesh(
      new THREE.TorusKnotGeometry(0.52, 0.17, 144, 32),
      new THREE.MeshStandardMaterial({
        color: '#e5e7eb',
        roughness: 0.35,
        metalness: 0.1,
      })
    );
    torusKnot.name = 'CeramicTorusKnot';
    torusKnot.position.set(-0.1, 0.92, 1.15);
    torusKnot.castShadow = true;
    torusKnot.receiveShadow = true;
    this.registerSelectable(torusKnot);

    const cylinder = new THREE.Mesh(
      new THREE.CylinderGeometry(0.65, 0.65, 1.0, 48),
      new THREE.MeshStandardMaterial({
        color: '#cfd6e3',
        roughness: 0.72,
        metalness: 0.05,
      })
    );
    cylinder.name = 'MatteCylinder';
    cylinder.position.set(1.8, 0.5, 1.35);
    cylinder.castShadow = true;
    cylinder.receiveShadow = true;
    this.registerSelectable(cylinder);

    // Reset main light to indoor spherical area light defaults
    this.lightConfig.type = 'point';
    this.lightConfig.x = 0.0;
    this.lightConfig.y = 4.35;
    this.lightConfig.z = 0.2;
    this.lightConfig.color = '#fff4e0';
    this.lightConfig.intensity = 28;
    this.lightConfig.radius = 0.45;
    this.lightConfig.skyMode = 'studio';
    this.lightConfig.skyIntensity = 0.45;
    this.applyLightConfig();
  }

  public registerSelectable(obj: THREE.Object3D): void {
    obj.userData.selectable = true;
    this.geometryRoot.add(obj);
    this.selectableObjects.push(obj);
  }

  public addImportedModel(group: THREE.Group): void {
    this.importedRoots.push(group);
    this.registerSelectable(group);
  }

  public removeSelectable(obj: THREE.Object3D): boolean {
    if (obj.userData.isMainLight) return false;
    const idx = this.selectableObjects.indexOf(obj);
    if (idx === -1) return false;
    this.selectableObjects.splice(idx, 1);
    this.geometryRoot.remove(obj);
    this.disposeObject(obj);
    return true;
  }

  public applyLightConfig(): void {
    const isSun = this.lightConfig.type === 'sun';

    this.mainLightGroup.visible = !isSun;
    this.pointLight.visible = !isSun;
    this.sunLight.visible = isSun;

    if (isSun) {
      const dir = this.getSunDirection(this.tempSunDir);
      this.sunLight.position
        .copy(this.sunLight.target.position)
        .addScaledVector(dir, 300);
      this.sunLight.color.set(this.lightConfig.color);
      this.sunLight.intensity = this.lightConfig.intensity;

      this.fillAmbientLight.color.set('#b9d6ff');
      this.fillAmbientLight.groundColor.set('#7a7368');
      this.fillAmbientLight.intensity = 0.85 * this.lightConfig.skyIntensity;
      this.scene.background = this.rasterSkyBackground ?? new THREE.Color('#8cb7e2');
      this.scene.environment = this.rasterSkyEnvironment;
    } else {
      this.mainLightGroup.position.set(
        this.lightConfig.x,
        this.lightConfig.y,
        this.lightConfig.z
      );
      this.pointLight.color.set(this.lightConfig.color);
      this.pointLight.intensity = this.lightConfig.intensity;
      (this.lightProxyMesh.material as THREE.MeshBasicMaterial).color.set(
        this.lightConfig.color
      );
      this.lightProxyMesh.scale.setScalar(this.lightConfig.radius);

      this.fillAmbientLight.color.set('#d8e4ff');
      this.fillAmbientLight.groundColor.set('#2a221c');
      this.fillAmbientLight.intensity = 0.35;
      this.scene.background = new THREE.Color('#0d0f14');
      this.scene.environment = null;
    }
  }

  public syncLightConfigFromTransform(): void {
    this.lightConfig.x = Number(this.mainLightGroup.position.x.toFixed(2));
    this.lightConfig.y = Number(this.mainLightGroup.position.y.toFixed(2));
    this.lightConfig.z = Number(this.mainLightGroup.position.z.toFixed(2));
  }

  /** Given a raycasted mesh, find its top-level selectable ancestor */
  public findSelectableAncestor(obj: THREE.Object3D | null): THREE.Object3D | null {
    let curr: THREE.Object3D | null = obj;
    while (curr) {
      if (curr.userData.selectable && this.selectableObjects.includes(curr)) {
        return curr;
      }
      curr = curr.parent;
    }
    return null;
  }

  public getTriangleCount(): number {
    let tris = 0;
    this.geometryRoot.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const geo = (child as THREE.Mesh).geometry;
        if (geo.index) {
          tris += geo.index.count / 3;
        } else if (geo.attributes.position) {
          tris += geo.attributes.position.count / 3;
        }
      }
    });
    return Math.floor(tris);
  }

  private clearGeometryRoot(): void {
    while (this.geometryRoot.children.length > 0) {
      const child = this.geometryRoot.children[0];
      this.geometryRoot.remove(child);
      this.disposeObject(child);
    }
  }

  private disposeObject(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        mesh.geometry?.dispose();
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach((m) => m.dispose());
        } else {
          mesh.material?.dispose();
        }
      }
    });
  }
}
