export const gbufferWGSL = /* wgsl */ `
struct CameraUniforms {
  viewProj  : mat4x4<f32>,
  cameraPos : vec4<f32>, // xyz = world camera pos, w = enableSpecularAA (0.0 or 1.0)
};

struct MaterialData {
  albedoRoughness   : vec4<f32>,
  emissiveMetalness : vec4<f32>,
  atlasRect         : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uCamera : CameraUniforms;
@group(0) @binding(1) var<storage, read> uMaterials : array<MaterialData>;
@group(0) @binding(2) var uAlbedoAtlas : texture_2d<f32>;
@group(0) @binding(3) var uAtlasSampler : sampler;

struct VertexIn {
  @location(0) posU    : vec4<f32>,
  @location(1) normV   : vec4<f32>,
  @location(2) matPad  : vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos      : vec3<f32>,
  @location(1) worldNormal   : vec3<f32>,
  @location(2) uv            : vec2<f32>,
  @location(3) @interpolate(flat) matIdx : u32,
};

// Total = 16 + 8 + 8 = 32 bytes/sample (strictly within base WebGPU 32-byte MRT limit)
struct GBufferOut {
  @location(0) posDepth    : vec4<f32>, // rgba32float: worldPos.xyz, linearDist
  @location(1) normalRough : vec4<f32>, // rgba16float: worldNormal.xyz, roughness
  @location(2) albedoMat   : vec4<f32>, // rgba16float: albedo.rgb (linear), matId (+1)
};

@vertex
fn vs_main(v : VertexIn) -> VertexOut {
  var out : VertexOut;
  let wp = v.posU.xyz;
  out.clipPos = uCamera.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = v.normV.xyz;
  out.uv = vec2<f32>(v.posU.w, v.normV.w);
  out.matIdx = u32(v.matPad.x + 0.5);
  return out;
}

@fragment
fn fs_main(in : VertexOut, @builtin(front_facing) frontFacing : bool) -> GBufferOut {
  let mat = uMaterials[in.matIdx];
  var albedo = mat.albedoRoughness.rgb;
  let roughness = clamp(mat.albedoRoughness.a, 0.04, 1.0);

  if (mat.atlasRect.z > 0.0 && mat.atlasRect.w > 0.0) {
    let wrappedUv = fract(in.uv);
    let atlasUv = mat.atlasRect.xy + wrappedUv * mat.atlasRect.zw;
    let texCol = textureSampleLevel(uAlbedoAtlas, uAtlasSampler, atlasUv, 0.0).rgb;
    albedo *= pow(max(texCol, vec3<f32>(0.0)), vec3<f32>(2.2));
  }

  var n = normalize(in.worldNormal);
  if (!frontFacing) {
    n = -n;
  }

  // Geometric Specular AA (Kaplanyan / Valve normal-derivative roughness filter):
  // Suppresses high-frequency specular aliasing/fireflies on distant architectural edges & glass.
  var finalRoughness = roughness;
  if (uCamera.cameraPos.w > 0.5) {
    let dndu = dpdx(n);
    let dndv = dpdy(n);
    let variance = 0.25 * (dot(dndu, dndu) + dot(dndv, dndv));
    let kernelRoughness2 = min(2.0 * variance, 0.18);
    finalRoughness = sqrt(clamp(roughness * roughness + kernelRoughness2, 0.0016, 1.0));
  }

  let linearDist = length(in.worldPos - uCamera.cameraPos.xyz);

  var out : GBufferOut;
  out.posDepth = vec4<f32>(in.worldPos, linearDist);
  out.normalRough = vec4<f32>(n, finalRoughness);
  out.albedoMat = vec4<f32>(albedo, f32(in.matIdx + 1u));
  return out;
}
`;
