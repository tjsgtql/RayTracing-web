import * as THREE from 'three';

export interface MainLightConfig {
  color: string;
  intensity: number;
  radius: number;
  x: number;
  y: number;
  z: number;
}

export class SceneManager {
  public readonly scene: THREE.Scene;
  /** Group containing all scene geometry that participates in ray tracing (floor, walls, objects, imported glTFs) */
  public readonly geometryRoot: THREE.Group;
  /** Selectable top-level objects for TransformControls */
  public readonly selectableObjects: THREE.Object3D[] = [];

  public readonly mainLightGroup: THREE.Group;
  public readonly pointLight: THREE.PointLight;
  public readonly fillAmbientLight: THREE.HemisphereLight;
  public readonly lightProxyMesh: THREE.Mesh;

  public readonly lightConfig: MainLightConfig = {
    color: '#fff4e0',
    intensity: 28,
    radius: 0.45,
    x: 0.0,
    y: 4.35,
    z: 0.2,
  };

  private importedRoots: THREE.Object3D[] = [];

  constructor() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0d0f14');

    this.geometryRoot = new THREE.Group();
    this.geometryRoot.name = 'GeometryRoot';
    this.scene.add(this.geometryRoot);

    // Subtle hemisphere light only for raster fallback visibility in shadow areas
    this.fillAmbientLight = new THREE.HemisphereLight('#d8e4ff', '#2a221c', 0.35);
    this.scene.add(this.fillAmbientLight);

    // Main light group (selectable & draggable)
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
      this.lightConfig.intensity,
      30,
      2
    );
    this.pointLight.castShadow = true;
    this.pointLight.shadow.mapSize.set(2048, 2048);
    this.pointLight.shadow.bias = -0.0005;
    this.pointLight.shadow.normalBias = 0.02;
    this.pointLight.shadow.radius = 4;
    this.mainLightGroup.add(this.pointLight);

    // Visual proxy sphere for the light source (excluded from BVH geometryRoot)
    const proxyGeo = new THREE.SphereGeometry(1, 24, 16);
    const proxyMat = new THREE.MeshBasicMaterial({
      color: this.lightConfig.color,
    });
    this.lightProxyMesh = new THREE.Mesh(proxyGeo, proxyMat);
    this.lightProxyMesh.name = 'MainLightProxy';
    this.lightProxyMesh.scale.setScalar(this.lightConfig.radius);
    this.mainLightGroup.add(this.lightProxyMesh);

    this.scene.add(this.mainLightGroup);

    this.buildDefaultScene();
  }

  public buildDefaultScene(): void {
    this.clearGeometryRoot();
    this.selectableObjects.length = 0;
    this.importedRoots.length = 0;

    // Main light is always selectable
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
    // 1. Tall Matte White Box (classic GI color bleeding & soft shadow receiver)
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

    // 2. Brushed Gold Metallic Sphere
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

    // 3. Smooth Ceramic TorusKnot (great for AO crevices & specular highlights)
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

    // 4. Short Matte Cylinder pedestal + small chrome sphere on top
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

    // Reset main light position
    this.lightConfig.x = 0.0;
    this.lightConfig.y = 4.35;
    this.lightConfig.z = 0.2;
    this.lightConfig.color = '#fff4e0';
    this.lightConfig.intensity = 28;
    this.lightConfig.radius = 0.45;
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
