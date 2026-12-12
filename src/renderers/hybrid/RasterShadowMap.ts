import * as THREE from 'three';
import { MainLightConfig } from '../../scene/SceneManager';
import { WebGPUPackedScene } from '../../bvh/WebGPUScenePacker';

const SHADOW_DEPTH_WGSL = /* wgsl */ `
struct ShadowUniforms {
  lightViewProj : mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uShadow : ShadowUniforms;

struct VertexIn {
  @location(0) posU : vec4<f32>,
};

@vertex
fn vs_main(v : VertexIn) -> @builtin(position) vec4<f32> {
  return uShadow.lightViewProj * vec4<f32>(v.posU.xyz, 1.0);
}
`;

// OpenGL NDC Z [-1, 1] -> WebGPU NDC Z [0, 1]
const OPENGL_TO_WEBGPU_Z = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 0.5, 0.5,
  0, 0, 0, 1
);

// Flip Y + map Z to [0, 1] for WebGPU Cube Shadow faces so texture_depth_cube lookup matches 1:1
const CUBE_FACE_FIX = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, -1, 0, 0,
  0, 0, 0.5, 0.5,
  0, 0, 0, 1
);

const CUBE_FACES: Array<{ dir: [number, number, number]; up: [number, number, number] }> = [
  { dir: [1, 0, 0], up: [0, -1, 0] },  // +X
  { dir: [-1, 0, 0], up: [0, -1, 0] }, // -X
  { dir: [0, 1, 0], up: [0, 0, 1] },   // +Y
  { dir: [0, -1, 0], up: [0, 0, -1] }, // -Y
  { dir: [0, 0, 1], up: [0, -1, 0] },  // +Z
  { dir: [0, 0, -1], up: [0, -1, 0] }, // -Z
];

const DIR_SHADOW_SIZE = 2048;
const POINT_SHADOW_SIZE = 512;

export interface RasterShadowState {
  dirViewProj: THREE.Matrix4;
  pointNear: number;
  pointFar: number;
  dirTexelSize: number;
  dirBias: number;
}

/**
 * Pure hardware-rasterized depth-only shadow maps (zero ray tracing!):
 *  - Directional Sun Light: 2048x2048 orthographic depth32float shadow map (1 draw call)
 *  - Indoor Point Light:    512x512x6 omnidirectional depth32float cubemap (6 tiny draw calls)
 */
export class RasterShadowMap {
  private device: GPUDevice;
  private pipeline: GPURenderPipeline;
  private bgl: GPUBindGroupLayout;

  private dirTex: GPUTexture;
  public readonly dirView: GPUTextureView;
  private dirUniformBuf: GPUBuffer;
  private dirBindGroup: GPUBindGroup;

  private pointTex: GPUTexture;
  public readonly pointCubeView: GPUTextureView;
  private pointFaceViews: GPUTextureView[] = [];
  private pointUniformBufs: GPUBuffer[] = [];
  private pointBindGroups: GPUBindGroup[] = [];

  public readonly compSampler: GPUSampler;

  private boundsCenter = new THREE.Vector3(0, 2, 0);
  private boundsRadius = 10;

  private tmpLightPos = new THREE.Vector3();
  private tmpTarget = new THREE.Vector3();
  private tmpUp = new THREE.Vector3();
  private tmpView = new THREE.Matrix4();
  private tmpProj = new THREE.Matrix4();
  private tmpGpuProj = new THREE.Matrix4();
  private tmpViewProj = new THREE.Matrix4();

  public readonly state: RasterShadowState = {
    dirViewProj: new THREE.Matrix4(),
    pointNear: 0.08,
    pointFar: 18.0,
    dirTexelSize: 1 / DIR_SHADOW_SIZE,
    dirBias: 0.0012,
  };

  constructor(device: GPUDevice) {
    this.device = device;

    this.compSampler = device.createSampler({
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });

    const mod = device.createShaderModule({ code: SHADOW_DEPTH_WGSL });
    this.pipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      vertex: {
        module: mod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 48, // Shared packed vertex buffer (only reads location 0 posU)
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }],
          },
        ],
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none',
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 1.5,
      },
    });

    const depthUsage =
      GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;

    this.dirTex = device.createTexture({
      size: [DIR_SHADOW_SIZE, DIR_SHADOW_SIZE, 1],
      format: 'depth32float',
      usage: depthUsage,
    });
    this.dirView = this.dirTex.createView();
    this.dirUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dirBindGroup = device.createBindGroup({
      layout: this.bgl,
      entries: [{ binding: 0, resource: { buffer: this.dirUniformBuf } }],
    });

    this.pointTex = device.createTexture({
      size: [POINT_SHADOW_SIZE, POINT_SHADOW_SIZE, 6],
      format: 'depth32float',
      usage: depthUsage,
    });
    this.pointCubeView = this.pointTex.createView({
      dimension: 'cube',
      baseArrayLayer: 0,
      arrayLayerCount: 6,
    });

    for (let f = 0; f < 6; f++) {
      this.pointFaceViews.push(
        this.pointTex.createView({
          dimension: '2d',
          baseArrayLayer: f,
          arrayLayerCount: 1,
        })
      );
      const uBuf = device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.pointUniformBufs.push(uBuf);
      this.pointBindGroups.push(
        device.createBindGroup({
          layout: this.bgl,
          entries: [{ binding: 0, resource: { buffer: uBuf } }],
        })
      );
    }
  }

  public setSceneBounds(
    min: [number, number, number],
    max: [number, number, number]
  ): void {
    const cx = (min[0] + max[0]) * 0.5;
    const cy = (min[1] + max[1]) * 0.5;
    const cz = (min[2] + max[2]) * 0.5;
    const dx = max[0] - min[0];
    const dy = max[1] - min[1];
    const dz = max[2] - min[2];
    this.boundsCenter.set(cx, cy, cz);
    this.boundsRadius = Math.max(5.0, Math.hypot(dx, dy, dz) * 0.52);
    this.state.pointFar = Math.max(16.0, this.boundsRadius * 2.4);
  }

  /**
   * Renders depth-only shadow map(s) for the current light configuration.
   * Returns number of draw calls executed.
   */
  public render(
    encoder: GPUCommandEncoder,
    scene: WebGPUPackedScene,
    light: MainLightConfig
  ): number {
    if (light.type === 'sun') {
      const azim = THREE.MathUtils.degToRad(light.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(light.sunElevation, 2, 89));
      const cosE = Math.cos(elev);
      const sunDirX = cosE * Math.sin(azim);
      const sunDirY = Math.sin(elev);
      const sunDirZ = cosE * Math.cos(azim);

      const extent = Math.min(Math.max(this.boundsRadius, 8.0), 235.0);
      const dist = extent * 1.8;

      this.tmpLightPos.set(
        this.boundsCenter.x + sunDirX * dist,
        this.boundsCenter.y + sunDirY * dist,
        this.boundsCenter.z + sunDirZ * dist
      );
      this.tmpUp.set(0, 1, 0);
      if (Math.abs(sunDirY) > 0.98) {
        this.tmpUp.set(0, 0, 1);
      }

      // lookAt builds camera world matrix; invert() gives view matrix
      this.tmpView.lookAt(this.tmpLightPos, this.boundsCenter, this.tmpUp);
      this.tmpView.setPosition(this.tmpLightPos);
      this.tmpView.invert();

      this.tmpProj.makeOrthographic(
        -extent,
        extent,
        extent,
        -extent,
        1.0,
        dist * 2.5
      );
      this.tmpGpuProj.multiplyMatrices(OPENGL_TO_WEBGPU_Z, this.tmpProj);
      this.state.dirViewProj.multiplyMatrices(this.tmpGpuProj, this.tmpView);
      this.state.dirBias = extent > 50 ? 0.0009 : 0.0014;

      this.device.queue.writeBuffer(
        this.dirUniformBuf,
        0,
        new Float32Array(this.state.dirViewProj.elements)
      );

      const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.dirView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.dirBindGroup);
      pass.setVertexBuffer(0, scene.vertexBuffer);
      pass.setIndexBuffer(scene.indexBuffer, 'uint32');
      pass.drawIndexed(scene.indexCount);
      pass.end();
      return 1;
    }

    // Omnidirectional Point Light Cubemap Shadow Map (6 faces)
    const near = this.state.pointNear;
    const far = this.state.pointFar;
    this.tmpProj.makePerspective(-near, near, near, -near, near, far);
    this.tmpGpuProj.multiplyMatrices(CUBE_FACE_FIX, this.tmpProj);
    this.tmpLightPos.set(light.x, light.y, light.z);

    for (let f = 0; f < 6; f++) {
      const face = CUBE_FACES[f];
      this.tmpTarget.set(
        light.x + face.dir[0],
        light.y + face.dir[1],
        light.z + face.dir[2]
      );
      this.tmpUp.set(face.up[0], face.up[1], face.up[2]);
      this.tmpView.lookAt(this.tmpLightPos, this.tmpTarget, this.tmpUp);
      this.tmpView.setPosition(this.tmpLightPos);
      this.tmpView.invert();

      this.tmpViewProj.multiplyMatrices(this.tmpGpuProj, this.tmpView);
      this.device.queue.writeBuffer(
        this.pointUniformBufs[f],
        0,
        new Float32Array(this.tmpViewProj.elements)
      );

      const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.pointFaceViews[f],
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.pointBindGroups[f]);
      pass.setVertexBuffer(0, scene.vertexBuffer);
      pass.setIndexBuffer(scene.indexBuffer, 'uint32');
      pass.drawIndexed(scene.indexCount);
      pass.end();
    }

    return 6;
  }

  public dispose(): void {
    this.dirTex.destroy();
    this.dirUniformBuf.destroy();
    this.pointTex.destroy();
    this.pointUniformBufs.forEach((b) => b.destroy());
  }
}
