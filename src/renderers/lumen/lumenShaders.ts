/**
 * WebGPU Lumen Lite (Low-Cost Screen-Space Radiance Cache) Shaders
 * Implements UE5 Lumen's core screen-space probe GI pipeline in lightweight WebGPU compute passes:
 *   1. lumenPlaceProbes    : Places 1 probe per screen tile (8/16/24px) directly on visible G-Buffer geometry
 *   2. lumenTraceProbes    : Traces octahedral directions per probe with Hybrid SSRT -> BVH fallback + PrevGI multi-bounce
 *   3. lumenFilterProbes   : 3x3 edge-aware spatial radiance reuse across neighboring screen probes
 *   4. lumenProjectSH      : Integrates each probe's filtered octahedral radiance into L2 Spherical Harmonics (9 RGB coeffs)
 *   5. lumenGatherTemporal : Full-res edge-aware SH final gather + lightweight temporal reprojection (zero SVGF needed)
 *   6. lumenDebugOverlay   : Optional screen-space probe placement & irradiance visualization overlay
 */

const LUMEN_COMMON_WGSL = /* wgsl */ `
const PI : f32 = 3.14159265358979323846;
const INV_PI : f32 = 0.31830988618379067154;
const INFINITY_F : f32 = 1e20;
const BVH_STACK_DEPTH : i32 = 64;

struct LumenUniforms {
  currViewProj          : mat4x4<f32>,
  prevViewProj          : mat4x4<f32>,
  shadowViewProj        : mat4x4<f32>,
  cameraPos_frame       : vec4<f32>, // xyz = cameraPos, w = frameIndex
  lightPos_radius       : vec4<f32>, // point: xyz=pos, w=radius; sun: xyz=dirToSun, w=angularRad
  lightColor_intensity  : vec4<f32>, // rgb = linearColor, w = intensity
  resInfo               : vec4<u32>, // xy = fullRes, zw = probeGridRes (gridW, gridH)
  probeParams           : vec4<u32>, // x = tileSize, y = octRes (4 or 8), z = traceMode (0=hybrid,1=ssrtOnly,2=bvhOnly), w = ssrtSteps
  sceneFlags            : vec4<u32>, // x = lightType(0=pt,1=sun), y = skyMode(0=studio,1=day), z = cloud*1000, w = flagsBitmask
  tuning0               : vec4<f32>, // x = envIntensity, y = ssrtMaxDist, z = ssrtThickness, w = bounceFeedback
  tuning1               : vec4<f32>, // x = temporalAlpha, y = spatialFilterStrength, z = exposure, w = resetFlag
  shadowParams          : vec4<f32>, // x = dirTexelSize, y = dirBias, z = pointNear, w = pointFar
};

// sceneFlags.w bitmask:
// bit 0: enableMultiBounce (sample prev Lumen GI at hit points)
// bit 1: enableSpatialFilter
// bit 2: useRasterShadowForSSRT (1 = raster shadow map for SSRT hits, 0 = BVH any-hit)
// bit 3: camMoving
// bit 4: lightMoving

struct ProbeMeta {
  posDepth     : vec4<f32>, // xyz = worldPos, w = linearDepth (<=0 means sky/invalid)
  normalScreen : vec4<f32>, // xyz = normal, w = packed gbuffer pixel (px + py * 65536)
};

fn signNotZero(v : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn octDecode(e : vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let xy = (1.0 - abs(v.yx)) * signNotZero(v.xy);
    v.x = xy.x;
    v.y = xy.y;
  }
  return normalize(v);
}

fn pcgHash(v : u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand(seed : ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

// Normalized real Spherical Harmonics basis (L0, L1, L2 -> 9 coefficients)
fn evalSHBasis(d : vec3<f32>) -> array<f32, 9> {
  var b : array<f32, 9>;
  b[0] = 0.28209479;
  b[1] = 0.48860251 * d.y;
  b[2] = 0.48860251 * d.z;
  b[3] = 0.48860251 * d.x;
  b[4] = 1.09254843 * d.x * d.y;
  b[5] = 1.09254843 * d.y * d.z;
  b[6] = 0.31539157 * (3.0 * d.z * d.z - 1.0);
  b[7] = 1.09254843 * d.x * d.z;
  b[8] = 0.54627422 * (d.x * d.x - d.y * d.y);
  return b;
}

// Compute jittered tile pixel inside a screen probe cell
fn getTileJitter(tileSize : u32, frame : u32) -> vec2<u32> {
  // 4-frame sub-tile Bayer jitter keeps probe placement stable while covering thin geometry
  let idx = frame & 3u;
  let q = max(tileSize / 4u, 1u);
  let base = tileSize / 2u;
  if (idx == 0u) { return vec2<u32>(base - q / 2u, base - q / 2u); }
  if (idx == 1u) { return vec2<u32>(min(base + q / 2u, tileSize - 1u), min(base + q / 2u, tileSize - 1u)); }
  if (idx == 2u) { return vec2<u32>(min(base + q / 2u, tileSize - 1u), base - q / 2u); }
  return vec2<u32>(base - q / 2u, min(base + q / 2u, tileSize - 1u));
}
`;

/**
 * Pass 1: Screen Probe Placement
 * Selects a valid G-Buffer surface point for each screen tile.
 */
export const lumenPlaceProbesWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uLumen                 : LumenUniforms;
@group(0) @binding(1) var uGPosDepth                      : texture_2d<f32>;
@group(0) @binding(2) var uGNormalRough                   : texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> uProbes    : array<ProbeMeta>;

@compute @workgroup_size(8, 8, 1)
fn lumenPlaceProbes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let gridRes = uLumen.resInfo.zw;
  if (gid.x >= gridRes.x || gid.y >= gridRes.y) { return; }

  let fullRes = uLumen.resInfo.xy;
  let tileSize = uLumen.probeParams.x;
  let frame = u32(uLumen.cameraPos_frame.w);
  let jitter = getTileJitter(tileSize, frame);

  let tileOrigin = gid.xy * tileSize;
  var bestCoord = min(tileOrigin + jitter, fullRes - vec2<u32>(1u));
  var bestPD = textureLoad(uGPosDepth, vec2<i32>(bestCoord), 0);

  // If the primary jittered tap hit sky, search 4 quadrant anchors inside the tile
  if (bestPD.w <= 0.0) {
    let q1 = tileSize / 4u;
    let q3 = (tileSize * 3u) / 4u;
    let candidates = array<vec2<u32>, 4>(
      vec2<u32>(q1, q1),
      vec2<u32>(q3, q1),
      vec2<u32>(q1, q3),
      vec2<u32>(q3, q3)
    );
    for (var i = 0u; i < 4u; i += 1u) {
      let c = min(tileOrigin + candidates[i], fullRes - vec2<u32>(1u));
      let pd = textureLoad(uGPosDepth, vec2<i32>(c), 0);
      if (pd.w > 0.0) {
        bestCoord = c;
        bestPD = pd;
        break;
      }
    }
  }

  let pIdx = gid.y * gridRes.x + gid.x;
  var pMeta : ProbeMeta;
  if (bestPD.w > 0.0) {
    let n = normalize(textureLoad(uGNormalRough, vec2<i32>(bestCoord), 0).xyz);
    pMeta.posDepth = bestPD;
    let packed = (bestCoord.x & 0xffffu) | ((bestCoord.y & 0xffffu) << 16u);
    pMeta.normalScreen = vec4<f32>(n, bitcast<f32>(packed));
  } else {
    pMeta.posDepth = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    pMeta.normalScreen = vec4<f32>(0.0, 1.0, 0.0, 0.0);
  }
  uProbes[pIdx] = pMeta;
}
`;

/**
 * Pass 2: Screen Probe Hybrid Ray Tracing (SSRT + BVH Fallback + PrevGI Multi-Bounce)
 * One invocation per octahedral texel of every screen probe.
 */
export const lumenTraceProbesWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

struct Vertex {
  posU   : vec4<f32>,
  normV  : vec4<f32>,
  matPad : vec4<f32>,
};

struct BVHNode {
  boundsMin : vec3<f32>,
  data0     : u32,
  boundsMax : vec3<f32>,
  data1     : u32,
};

struct MaterialData {
  albedoRoughness   : vec4<f32>,
  emissiveMetalness : vec4<f32>,
  atlasRect         : vec4<f32>,
};

// Group 0: Shared Scene Geometry & BVH (matches WebGPUHybridRenderer.rtSceneBGL)
@group(0) @binding(0) var<storage, read> uVertices  : array<Vertex>;
@group(0) @binding(1) var<storage, read> uIndices   : array<u32>;
@group(0) @binding(2) var<storage, read> uBvhNodes  : array<BVHNode>;
@group(0) @binding(3) var<storage, read> uMaterials : array<MaterialData>;
@group(0) @binding(4) var uAlbedoAtlas              : texture_2d<f32>;
@group(0) @binding(5) var uAtlasSampler             : sampler;

// Group 1: Lumen Trace Resources
@group(1) @binding(0) var<uniform> uLumen                 : LumenUniforms;
@group(1) @binding(1) var<storage, read> uProbes          : array<ProbeMeta>;
@group(1) @binding(2) var uGPosDepth                      : texture_2d<f32>;
@group(1) @binding(3) var uGNormalRough                   : texture_2d<f32>;
@group(1) @binding(4) var uGAlbedoMat                     : texture_2d<f32>;
@group(1) @binding(5) var uPrevLumenGi                    : texture_2d<f32>;
@group(1) @binding(6) var uDirShadowMap                   : texture_depth_2d;
@group(1) @binding(7) var uPointShadowCube                : texture_depth_cube;
@group(1) @binding(8) var uShadowSampler                  : sampler_comparison;
@group(1) @binding(9) var uOutRadiance                    : texture_storage_2d<rgba16float, write>;

fn buildONB(n : vec3<f32>) -> mat3x3<f32> {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
  return mat3x3<f32>(t, bt, n);
}

fn intersectAABB(ro : vec3<f32>, invDir : vec3<f32>, bmin : vec3<f32>, bmax : vec3<f32>) -> vec2<f32> {
  let t0 = (bmin - ro) * invDir;
  let t1 = (bmax - ro) * invDir;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  let nearT = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
  let farT = min(min(tmax.x, tmax.y), tmax.z);
  return vec2<f32>(nearT, farT);
}

struct HitInfo {
  hit       : bool,
  dist      : f32,
  bary      : vec3<f32>,
  geomNorm  : vec3<f32>,
  side      : f32,
  i0        : u32,
  i1        : u32,
  i2        : u32,
};

fn intersectTriangle(
  ro : vec3<f32>, rd : vec3<f32>, a : vec3<f32>, b : vec3<f32>, c : vec3<f32>,
  maxDist : f32
) -> vec4<f32> {
  let e1 = b - a;
  let e2 = c - a;
  let norm = cross(e1, e2);
  let det = -dot(rd, norm);
  if (abs(det) < 1e-8) {
    return vec4<f32>(-1.0);
  }
  let invDet = 1.0 / det;
  let ao = ro - a;
  let dao = cross(ao, rd);
  let u = dot(e2, dao) * invDet;
  let v = -dot(e1, dao) * invDet;
  let t = dot(ao, norm) * invDet;
  let w = 1.0 - u - v;
  let eps = 1e-5;
  if (t > 1e-3 && t < maxDist && u >= -eps && v >= -eps && w >= -eps) {
    return vec4<f32>(t, u, v, select(-1.0, 1.0, det >= 0.0));
  }
  return vec4<f32>(-1.0);
}

fn bvhIntersectAnyHit(ro : vec3<f32>, rd : vec3<f32>, maxDist : f32) -> bool {
  let invDir = 1.0 / rd;
  var stack : array<u32, 64>;
  var ptr : i32 = 0;
  stack[0] = 0u;

  while (ptr >= 0 && ptr < BVH_STACK_DEPTH) {
    let idx = stack[ptr];
    ptr -= 1;

    let node = uBvhNodes[idx];
    let hitT = intersectAABB(ro, invDir, node.boundsMin, node.boundsMax);
    if (hitT.x > hitT.y || hitT.x > maxDist) {
      continue;
    }

    let isLeaf = (node.data0 & 0xffff0000u) != 0u;
    if (isLeaf) {
      let count = node.data0 & 0x0000ffffu;
      let offset = node.data1;
      for (var t = 0u; t < count; t += 1u) {
        let base = (offset + t) * 3u;
        let i0 = uIndices[base + 0u];
        let i1 = uIndices[base + 1u];
        let i2 = uIndices[base + 2u];
        let res = intersectTriangle(ro, rd, uVertices[i0].posU.xyz, uVertices[i1].posU.xyz, uVertices[i2].posU.xyz, maxDist);
        if (res.x > 0.0) {
          return true;
        }
      }
    } else {
      let leftIdx = idx + 1u;
      let rightIdx = node.data1;
      let splitAxis = node.data0 & 0x0000ffffu;
      var axisDir = rd.x;
      if (splitAxis == 1u) { axisDir = rd.y; }
      else if (splitAxis == 2u) { axisDir = rd.z; }
      let c1 = select(rightIdx, leftIdx, axisDir >= 0.0);
      let c2 = select(leftIdx, rightIdx, axisDir >= 0.0);
      ptr += 1;
      stack[ptr] = c2;
      ptr += 1;
      stack[ptr] = c1;
    }
  }
  return false;
}

fn bvhIntersectClosest(ro : vec3<f32>, rd : vec3<f32>) -> HitInfo {
  var hit : HitInfo;
  hit.hit = false;
  hit.dist = INFINITY_F;

  let invDir = 1.0 / rd;
  var stack : array<u32, 64>;
  var ptr : i32 = 0;
  stack[0] = 0u;

  while (ptr >= 0 && ptr < BVH_STACK_DEPTH) {
    let idx = stack[ptr];
    ptr -= 1;

    let node = uBvhNodes[idx];
    let hitT = intersectAABB(ro, invDir, node.boundsMin, node.boundsMax);
    if (hitT.x > hitT.y || hitT.x > hit.dist) {
      continue;
    }

    let isLeaf = (node.data0 & 0xffff0000u) != 0u;
    if (isLeaf) {
      let count = node.data0 & 0x0000ffffu;
      let offset = node.data1;
      for (var t = 0u; t < count; t += 1u) {
        let base = (offset + t) * 3u;
        let i0 = uIndices[base + 0u];
        let i1 = uIndices[base + 1u];
        let i2 = uIndices[base + 2u];
        let a = uVertices[i0].posU.xyz;
        let b = uVertices[i1].posU.xyz;
        let c = uVertices[i2].posU.xyz;
        let res = intersectTriangle(ro, rd, a, b, c, hit.dist);
        if (res.x > 0.0) {
          hit.hit = true;
          hit.dist = res.x;
          hit.bary = vec3<f32>(1.0 - res.y - res.z, res.y, res.z);
          hit.side = res.w;
          hit.geomNorm = res.w * normalize(cross(b - a, c - a));
          hit.i0 = i0;
          hit.i1 = i1;
          hit.i2 = i2;
        }
      }
    } else {
      let leftIdx = idx + 1u;
      let rightIdx = node.data1;
      let splitAxis = node.data0 & 0x0000ffffu;
      var axisDir = rd.x;
      if (splitAxis == 1u) { axisDir = rd.y; }
      else if (splitAxis == 2u) { axisDir = rd.z; }
      let c1 = select(rightIdx, leftIdx, axisDir >= 0.0);
      let c2 = select(leftIdx, rightIdx, axisDir >= 0.0);
      ptr += 1;
      stack[ptr] = c2;
      ptr += 1;
      stack[ptr] = c1;
    }
  }
  return hit;
}

fn evalEnvironmentSmooth(dir : vec3<f32>) -> vec3<f32> {
  let envIntensity = uLumen.tuning0.x;
  if (uLumen.sceneFlags.y == 1u) {
    let sunDir = normalize(uLumen.lightPos_radius.xyz);
    let sunCol = uLumen.lightColor_intensity.rgb;
    let y = clamp(dir.y, 0.0, 1.0);
    let coverage = clamp(f32(uLumen.sceneFlags.z) * 0.001, 0.0, 1.0);

    let zenithCol = vec3<f32>(0.06, 0.25, 0.76);
    let midSkyCol = vec3<f32>(0.16, 0.46, 0.90);
    let horizonCol = vec3<f32>(0.64, 0.81, 0.96);

    var sky = mix(midSkyCol, zenithCol, pow(y, 0.55));
    sky = mix(sky, horizonCol, pow(1.0 - y, 5.0));

    let sunCos = max(dot(dir, sunDir), 0.0);
    sky += sunCol * (pow(sunCos, 6.0) * 0.16 + pow(sunCos, 64.0) * 0.45);

    if (dir.y < 0.0) {
      let groundT = clamp(-dir.y * 4.5, 0.0, 1.0);
      sky = mix(horizonCol, vec3<f32>(0.26, 0.27, 0.28), groundT);
    } else {
      sky = mix(sky, vec3<f32>(0.76, 0.82, 0.90), coverage * 0.28 * smoothstep(0.0, 0.35, dir.y));
    }
    return sky * envIntensity;
  }

  let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let sky = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(0.14, 0.19, 0.28), t);
  return sky * envIntensity;
}

// Fast hardware depth-map shadow lookup (used in Pure SSRT mode or for fast SSRT shading!)
fn sampleRasterShadowFast(worldPos : vec3<f32>, N : vec3<f32>) -> f32 {
  let isSun = uLumen.sceneFlags.x == 1u;
  if (isSun) {
    let L = normalize(uLumen.lightPos_radius.xyz);
    let ndl = dot(N, L);
    if (ndl <= 0.0) { return 0.0; }
    let p = worldPos + N * select(0.03, 0.35, uLumen.sceneFlags.y == 1u);
    let clip = uLumen.shadowViewProj * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
      return 1.0;
    }
    return textureSampleCompareLevel(uDirShadowMap, uShadowSampler, uv, ndc.z - uLumen.shadowParams.y * 1.4);
  }

  let lightPos = uLumen.lightPos_radius.xyz;
  let toL = lightPos - worldPos;
  let ndl = dot(N, normalize(toL));
  if (ndl <= 0.0) { return 0.0; }
  let p = worldPos + N * 0.04;
  let lightToFrag = p - lightPos;
  let absV = abs(lightToFrag);
  let localZ = max(absV.x, max(absV.y, absV.z));
  let nearP = uLumen.shadowParams.z;
  let farP = uLumen.shadowParams.w;
  if (localZ <= nearP || localZ >= farP) { return 1.0; }
  let refZ = (farP / (farP - nearP)) * (1.0 - nearP / localZ) - 0.003;
  return textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag, refZ);
}

fn evalDirectDiffuse(
  hitPos : vec3<f32>,
  normal : vec3<f32>,
  albedo : vec3<f32>,
  uSample : vec2<f32>,
  useRasterShadow : bool
) -> vec3<f32> {
  let isSun = uLumen.sceneFlags.x == 1u;

  if (useRasterShadow) {
    let vis = sampleRasterShadowFast(hitPos, normal);
    if (vis <= 0.001) { return vec3<f32>(0.0); }
    if (isSun) {
      let L = normalize(uLumen.lightPos_radius.xyz);
      let ndl = max(dot(normal, L), 0.0);
      return (albedo * INV_PI) * (uLumen.lightColor_intensity.rgb * uLumen.lightColor_intensity.w) * ndl * vis;
    }
    let lightPos = uLumen.lightPos_radius.xyz;
    let R = max(uLumen.lightPos_radius.w, 0.02);
    let toL = lightPos - hitPos;
    let dist2 = max(dot(toL, toL), R * R);
    let L = toL / sqrt(dist2);
    let ndl = max(dot(normal, L), 0.0);
    let irr = (uLumen.lightColor_intensity.rgb * uLumen.lightColor_intensity.w) / dist2;
    return (albedo * INV_PI) * irr * ndl * vis;
  }

  // Exact BVH shadow ray
  let bias = select(0.014, 0.05, isSun);
  if (isSun) {
    let sunDir = normalize(uLumen.lightPos_radius.xyz);
    let angRad = clamp(uLumen.lightPos_radius.w, 0.002, 0.25);
    let cosThetaMax = cos(angRad);
    let cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * uSample.y;
    let onb = buildONB(sunDir);
    let lightDir = normalize(onb * vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta));
    let ndl = dot(normal, lightDir);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    if (bvhIntersectAnyHit(hitPos + normal * bias, lightDir, 1e5)) { return vec3<f32>(0.0); }
    return (albedo * INV_PI) * (uLumen.lightColor_intensity.rgb * uLumen.lightColor_intensity.w) * ndl;
  }

  let lightPos = uLumen.lightPos_radius.xyz;
  let R = max(uLumen.lightPos_radius.w, 0.02);
  let toLight = lightPos - hitPos;
  let dist2 = max(dot(toLight, toLight), R * R);
  let dist = sqrt(dist2);
  let w = toLight / dist;
  let sinThetaMax2 = clamp((R * R) / dist2, 0.0, 0.9999);
  let cosThetaMax = sqrt(max(0.0, 1.0 - sinThetaMax2));
  let solidAngle = 2.0 * PI * (1.0 - cosThetaMax);
  let cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = 2.0 * PI * uSample.y;
  let onb = buildONB(w);
  let lightDir = normalize(onb * vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta));
  let ndl = dot(normal, lightDir);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let maxRayDist = max(dist - R - bias, 0.0);
  if (bvhIntersectAnyHit(hitPos + normal * bias, lightDir, maxRayDist)) { return vec3<f32>(0.0); }
  let lightRad = (uLumen.lightColor_intensity.rgb * uLumen.lightColor_intensity.w) / (PI * R * R);
  return (albedo * INV_PI) * lightRad * solidAngle * ndl;
}

// Reproject a world hit point into previous frame's Lumen GI buffer for zero-cost infinite bounce!
fn samplePrevScreenGI(worldPos : vec3<f32>) -> vec3<f32> {
  if ((uLumen.sceneFlags.w & 1u) == 0u || uLumen.tuning1.w > 0.5) {
    return vec3<f32>(0.0);
  }
  let clip = uLumen.prevViewProj * vec4<f32>(worldPos, 1.0);
  if (clip.w <= 1e-4) { return vec3<f32>(0.0); }
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
    return vec3<f32>(0.0);
  }
  let fullRes = vec2<i32>(uLumen.resInfo.xy);
  let px = clamp(vec2<i32>(floor(uv * vec2<f32>(fullRes))), vec2<i32>(0), fullRes - vec2<i32>(1));
  return max(textureLoad(uPrevLumenGi, px, 0).rgb, vec3<f32>(0.0));
}

struct SSRTResult {
  hit       : bool,
  hitCoord  : vec2<i32>,
  hitDist   : f32,
};

// Fast exponential screen-space ray march against current G-Buffer linear depth
fn traceScreenSpace(
  rayOrigin : vec3<f32>,
  rayDir : vec3<f32>,
  maxDist : f32,
  steps : u32,
  jitter : f32
) -> SSRTResult {
  var res : SSRTResult;
  res.hit = false;
  res.hitDist = maxDist;
  res.hitCoord = vec2<i32>(0);

  let fullResF = vec2<f32>(uLumen.resInfo.xy);
  let fullResI = vec2<i32>(uLumen.resInfo.xy);
  let camPos = uLumen.cameraPos_frame.xyz;
  let baseThick = uLumen.tuning0.z;
  let fSteps = f32(max(steps, 4u));

  for (var s = 0u; s < steps; s += 1u) {
    let frac = (f32(s) + 0.35 + jitter * 0.65) / fSteps;
    // Quadratic distance distribution: fine near probe, wider further out
    let t = maxDist * (0.04 * frac + 0.96 * frac * frac);
    let p = rayOrigin + rayDir * t;

    let clip = uLumen.currViewProj * vec4<f32>(p, 1.0);
    if (clip.w <= 1e-4) { break; }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
      break;
    }

    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let px = clamp(vec2<i32>(floor(uv * fullResF)), vec2<i32>(0), fullResI - vec2<i32>(1));
    let gPD = textureLoad(uGPosDepth, px, 0);
    if (gPD.w <= 0.0) { continue; }

    let sampleViewDist = length(p - camPos);
    let diff = sampleViewDist - gPD.w;
    let thickness = max(baseThick, gPD.w * 0.055) + t * 0.08;

    if (diff > 0.0 && diff < thickness) {
      // Confirm world-space proximity so rays don't false-hit behind thin foreground silhouettes
      let worldDistToSurf = length(p - gPD.xyz);
      if (worldDistToSurf < thickness * 1.65) {
        let hitN = normalize(textureLoad(uGNormalRough, px, 0).xyz);
        if (dot(hitN, -rayDir) > -0.25) {
          res.hit = true;
          res.hitCoord = px;
          res.hitDist = t;
          return res;
        }
      }
    }
  }
  return res;
}

@compute @workgroup_size(8, 8, 1)
fn lumenTraceProbes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let gridRes = uLumen.resInfo.zw;
  let octRes = uLumen.probeParams.y;
  let atlasRes = gridRes * octRes;
  if (gid.x >= atlasRes.x || gid.y >= atlasRes.y) { return; }

  let probeCoord = gid.xy / octRes;
  let octCoord = gid.xy - probeCoord * octRes;
  let pIdx = probeCoord.y * gridRes.x + probeCoord.x;
  let probe = uProbes[pIdx];

  let outCoord = vec2<i32>(gid.xy);
  if (probe.posDepth.w <= 0.0) {
    textureStore(uOutRadiance, outCoord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let frame = u32(uLumen.cameraPos_frame.w);
  var seed = pcgHash(gid.x * 1973u + gid.y * 9277u + frame * 26699u + 73u);
  let jitterUV = vec2<f32>(rand(&seed), rand(&seed));
  let octUV = ((vec2<f32>(octCoord) + jitterUV) / f32(octRes)) * 2.0 - 1.0;
  let rayDir = octDecode(octUV);

  let probePos = probe.posDepth.xyz;
  let probeN = probe.normalScreen.xyz;

  // Skip lower-hemisphere rays strictly behind the surface normal (major ray budget saver!)
  if (dot(rayDir, probeN) < -0.15) {
    textureStore(uOutRadiance, outCoord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let isSun = uLumen.sceneFlags.x == 1u;
  let rayBias = select(max(0.02, probe.posDepth.w * 0.004), clamp(probe.posDepth.w * 0.0012, 0.05, 0.4), isSun);
  let rayOrigin = probePos + probeN * rayBias;

  let traceMode = uLumen.probeParams.z; // 0 = hybrid (SSRT+BVH), 1 = SSRT only, 2 = BVH only
  let ssrtSteps = uLumen.probeParams.w;
  let ssrtMaxDist = uLumen.tuning0.y;
  let bounceFeedback = uLumen.tuning0.w;
  let useRasterShadowForSSRT = (uLumen.sceneFlags.w & 4u) != 0u;

  var radiance = vec3<f32>(0.0);
  var hitDist = 1e4;
  var didHit = false;

  // Stage A: Fast Screen-Space Ray Tracing (SSRT)
  if (traceMode != 2u) {
    let ssrt = traceScreenSpace(rayOrigin, rayDir, ssrtMaxDist, ssrtSteps, rand(&seed));
    if (ssrt.hit) {
      didHit = true;
      hitDist = ssrt.hitDist;
      let hPD = textureLoad(uGPosDepth, ssrt.hitCoord, 0);
      let hN = normalize(textureLoad(uGNormalRough, ssrt.hitCoord, 0).xyz);
      let hAM = textureLoad(uGAlbedoMat, ssrt.hitCoord, 0);
      let matIdx = u32(max(hAM.w - 1.0, 0.0) + 0.5);
      let mat = uMaterials[matIdx];
      let metalness = clamp(mat.emissiveMetalness.a, 0.0, 1.0);
      let diffAlbedo = hAM.rgb * (1.0 - metalness * 0.75);

      let uL = vec2<f32>(rand(&seed), rand(&seed));
      let direct = evalDirectDiffuse(hPD.xyz, hN, diffAlbedo, uL, useRasterShadowForSSRT || traceMode == 1u);
      let prevBounce = samplePrevScreenGI(hPD.xyz) * diffAlbedo * bounceFeedback;
      radiance = mat.emissiveMetalness.rgb + direct + prevBounce;
    }
  }

  // Stage B: BVH Fallback for off-screen / missed rays (unless Pure SSRT mode)
  if (!didHit && traceMode != 1u) {
    let hit = bvhIntersectClosest(rayOrigin, rayDir);
    if (hit.hit) {
      didHit = true;
      hitDist = hit.dist;
      let hitPos = rayOrigin + rayDir * hit.dist;
      let v0 = uVertices[hit.i0];
      let v1 = uVertices[hit.i1];
      let v2 = uVertices[hit.i2];
      let interpN = v0.normV.xyz * hit.bary.x + v1.normV.xyz * hit.bary.y + v2.normV.xyz * hit.bary.z;
      var n = select(hit.geomNorm, normalize(interpN) * hit.side, length(interpN) > 0.001);
      if (dot(n, hit.geomNorm) < 0.0) { n = hit.geomNorm; }

      let uv = vec2<f32>(
        v0.posU.w * hit.bary.x + v1.posU.w * hit.bary.y + v2.posU.w * hit.bary.z,
        v0.normV.w * hit.bary.x + v1.normV.w * hit.bary.y + v2.normV.w * hit.bary.z
      );
      let matIdx = u32(v0.matPad.x + 0.5);
      let mat = uMaterials[matIdx];
      var albedo = mat.albedoRoughness.rgb;
      if (mat.atlasRect.z > 0.0 && mat.atlasRect.w > 0.0) {
        let atlasUv = mat.atlasRect.xy + fract(uv) * mat.atlasRect.zw;
        let texCol = textureSampleLevel(uAlbedoAtlas, uAtlasSampler, atlasUv, 0.0).rgb;
        albedo *= pow(max(texCol, vec3<f32>(0.0)), vec3<f32>(2.2));
      }
      let metalness = clamp(mat.emissiveMetalness.a, 0.0, 1.0);
      let diffAlbedo = albedo * (1.0 - metalness * 0.75);

      let uL = vec2<f32>(rand(&seed), rand(&seed));
      let direct = evalDirectDiffuse(hitPos, n, diffAlbedo, uL, useRasterShadowForSSRT);
      let prevBounce = samplePrevScreenGI(hitPos) * diffAlbedo * bounceFeedback;
      radiance = mat.emissiveMetalness.rgb + direct + prevBounce;
    }
  }

  if (!didHit) {
    radiance = evalEnvironmentSmooth(rayDir);
  }

  // Firefly clamp
  let maxC = max(radiance.r, max(radiance.g, radiance.b));
  if (maxC > 22.0) {
    radiance *= 22.0 / maxC;
  }

  textureStore(uOutRadiance, outCoord, vec4<f32>(max(radiance, vec3<f32>(0.0)), hitDist));
}
`;

/**
 * Pass 3: Spatial Probe Radiance Filtering (3x3 Neighborhood Reuse)
 * Shares octahedral radiance between co-planar neighboring screen probes to eliminate noise cheaply.
 */
export const lumenFilterProbesWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uLumen           : LumenUniforms;
@group(0) @binding(1) var<storage, read> uProbes    : array<ProbeMeta>;
@group(0) @binding(2) var uInRadiance               : texture_2d<f32>;
@group(0) @binding(3) var uOutRadiance              : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn lumenFilterProbes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let gridRes = uLumen.resInfo.zw;
  let octRes = uLumen.probeParams.y;
  let atlasRes = gridRes * octRes;
  if (gid.x >= atlasRes.x || gid.y >= atlasRes.y) { return; }

  let probeCoord = gid.xy / octRes;
  let octCoord = gid.xy - probeCoord * octRes;
  let pIdx = probeCoord.y * gridRes.x + probeCoord.x;
  let center = uProbes[pIdx];
  let outCoord = vec2<i32>(gid.xy);
  let centerVal = textureLoad(uInRadiance, outCoord, 0);

  if (center.posDepth.w <= 0.0 || (uLumen.sceneFlags.w & 2u) == 0u) {
    textureStore(uOutRadiance, outCoord, centerVal);
    return;
  }

  let centerPos = center.posDepth.xyz;
  let centerDepth = center.posDepth.w;
  let centerN = center.normalScreen.xyz;
  let filterStrength = uLumen.tuning1.y;

  var sumRad = centerVal.rgb;
  var sumW = 1.0;

  let gridI = vec2<i32>(gridRes);
  let baseP = vec2<i32>(probeCoord);

  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      if (dx == 0 && dy == 0) { continue; }
      let np = baseP + vec2<i32>(dx, dy);
      if (np.x < 0 || np.y < 0 || np.x >= gridI.x || np.y >= gridI.y) { continue; }

      let nIdx = u32(np.y) * gridRes.x + u32(np.x);
      let nb = uProbes[nIdx];
      if (nb.posDepth.w <= 0.0) { continue; }

      let nDot = dot(centerN, nb.normalScreen.xyz);
      if (nDot < 0.65) { continue; }

      let planeDist = abs(dot(nb.posDepth.xyz - centerPos, centerN));
      let depthScale = max(centerDepth * 0.08, 0.25);
      let wPlane = exp(-planeDist / depthScale);
      let wDepth = exp(-abs(nb.posDepth.w - centerDepth) / (centerDepth * 0.14 + 0.1));
      let wNorm = pow(max(nDot, 0.0), 8.0);
      let wDist = select(0.75, 0.5, dx != 0 && dy != 0);

      let w = wPlane * wDepth * wNorm * wDist * filterStrength;
      if (w > 1e-3) {
        let nbAtlasCoord = np * i32(octRes) + vec2<i32>(octCoord);
        let nbVal = textureLoad(uInRadiance, nbAtlasCoord, 0).rgb;
        sumRad += nbVal * w;
        sumW += w;
      }
    }
  }

  textureStore(uOutRadiance, outCoord, vec4<f32>(sumRad / sumW, centerVal.w));
}
`;

/**
 * Pass 4: Project Filtered Octahedral Probe Radiance into L2 Spherical Harmonics (9 RGB coeffs/probe)
 * Includes Lambertian cosine convolution divided by PI so evalSH2(N) outputs physical E/PI directly!
 */
export const lumenProjectSHWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uLumen           : LumenUniforms;
@group(0) @binding(1) var<storage, read> uProbes    : array<ProbeMeta>;
@group(0) @binding(2) var uFilteredRadiance         : texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> uProbeSH : array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn lumenProjectSH(@builtin(global_invocation_id) gid : vec3<u32>) {
  let gridRes = uLumen.resInfo.zw;
  let numProbes = gridRes.x * gridRes.y;
  let pIdx = gid.x;
  if (pIdx >= numProbes) { return; }

  let shBase = pIdx * 9u;
  let probe = uProbes[pIdx];
  if (probe.posDepth.w <= 0.0) {
    for (var k = 0u; k < 9u; k += 1u) {
      uProbeSH[shBase + k] = vec4<f32>(0.0);
    }
    return;
  }

  let py = pIdx / gridRes.x;
  let px = pIdx - py * gridRes.x;
  let octRes = uLumen.probeParams.y;
  let tileOrigin = vec2<i32>(i32(px * octRes), i32(py * octRes));

  var c : array<vec3<f32>, 9>;
  for (var k = 0u; k < 9u; k += 1u) {
    c[k] = vec3<f32>(0.0);
  }

  let totalTexels = f32(octRes * octRes);
  let dOmega = (4.0 * PI) / totalTexels;

  for (var oy = 0u; oy < octRes; oy += 1u) {
    for (var ox = 0u; ox < octRes; ox += 1u) {
      let rad = textureLoad(uFilteredRadiance, tileOrigin + vec2<i32>(i32(ox), i32(oy)), 0).rgb;
      let octUV = ((vec2<f32>(f32(ox), f32(oy)) + 0.5) / f32(octRes)) * 2.0 - 1.0;
      let dir = octDecode(octUV);
      let basis = evalSHBasis(dir);
      let wRad = rad * dOmega;
      for (var k = 0u; k < 9u; k += 1u) {
        c[k] += wRad * basis[k];
      }
    }
  }

  // Convolve with Lambertian cosine kernel / PI (with subtle Band-2 windowing 0.85 to suppress ringing)
  let a0 = 1.0;
  let a1 = 0.6666667;
  let a2 = 0.2125; // 0.25 * 0.85

  uProbeSH[shBase + 0u] = vec4<f32>(c[0] * a0, 0.0);
  uProbeSH[shBase + 1u] = vec4<f32>(c[1] * a1, 0.0);
  uProbeSH[shBase + 2u] = vec4<f32>(c[2] * a1, 0.0);
  uProbeSH[shBase + 3u] = vec4<f32>(c[3] * a1, 0.0);
  uProbeSH[shBase + 4u] = vec4<f32>(c[4] * a2, 0.0);
  uProbeSH[shBase + 5u] = vec4<f32>(c[5] * a2, 0.0);
  uProbeSH[shBase + 6u] = vec4<f32>(c[6] * a2, 0.0);
  uProbeSH[shBase + 7u] = vec4<f32>(c[7] * a2, 0.0);
  uProbeSH[shBase + 8u] = vec4<f32>(c[8] * a2, 0.0);
}
`;

/**
 * Pass 5: Full-Resolution Edge-Aware Screen Probe SH Gather + Lightweight Temporal Stabilization
 * Directly outputs clean, full-resolution diffuse irradiance E/PI to Composite (zero SVGF needed!).
 */
export const lumenGatherTemporalWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uLumen           : LumenUniforms;
@group(0) @binding(1) var<storage, read> uProbes    : array<ProbeMeta>;
@group(0) @binding(2) var<storage, read> uProbeSH   : array<vec4<f32>>;
@group(0) @binding(3) var uCurrPosDepth             : texture_2d<f32>;
@group(0) @binding(4) var uCurrNormalRough          : texture_2d<f32>;
@group(0) @binding(5) var uPrevPosDepth             : texture_2d<f32>;
@group(0) @binding(6) var uPrevNormalRough          : texture_2d<f32>;
@group(0) @binding(7) var uPrevLumenGi              : texture_2d<f32>;
@group(0) @binding(8) var uOutLumenGi               : texture_storage_2d<rgba16float, write>;

fn evalProbeSH(pIdx : u32, basis : array<f32, 9>) -> vec3<f32> {
  let base = pIdx * 9u;
  var irr = vec3<f32>(0.0);
  for (var k = 0u; k < 9u; k += 1u) {
    irr += uProbeSH[base + k].rgb * basis[k];
  }
  return max(irr, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn lumenGatherTemporal(@builtin(global_invocation_id) gid : vec3<u32>) {
  let fullRes = uLumen.resInfo.xy;
  if (gid.x >= fullRes.x || gid.y >= fullRes.y) { return; }

  let coord = vec2<i32>(gid.xy);
  let currPD = textureLoad(uCurrPosDepth, coord, 0);
  if (currPD.w <= 0.0) {
    textureStore(uOutLumenGi, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let worldPos = currPD.xyz;
  let linearDepth = currPD.w;
  let N = normalize(textureLoad(uCurrNormalRough, coord, 0).xyz);
  let basis = evalSHBasis(N);

  let gridRes = uLumen.resInfo.zw;
  let gridI = vec2<i32>(gridRes);
  let tileSizeF = f32(uLumen.probeParams.x);

  // Locate surrounding 2x2 screen probes
  let probeSpace = (vec2<f32>(gid.xy) + 0.5) / tileSizeF - vec2<f32>(0.5);
  let baseP = vec2<i32>(floor(probeSpace));
  let f = clamp(probeSpace - vec2<f32>(baseP), vec2<f32>(0.0), vec2<f32>(1.0));

  let bWeights = array<f32, 4>(
    (1.0 - f.x) * (1.0 - f.y),
    f.x * (1.0 - f.y),
    (1.0 - f.x) * f.y,
    f.x * f.y
  );
  let offsets = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1),
    vec2<i32>(1, 1)
  );

  var sumIrr = vec3<f32>(0.0);
  var sumW = 0.0;
  let planeScale = max(linearDepth * 0.06, 0.16);

  for (var i = 0; i < 4; i += 1) {
    let pc = clamp(baseP + offsets[i], vec2<i32>(0), gridI - vec2<i32>(1));
    let pIdx = u32(pc.y) * gridRes.x + u32(pc.x);
    let pr = uProbes[pIdx];
    if (pr.posDepth.w <= 0.0) { continue; }

    let nDot = dot(N, pr.normalScreen.xyz);
    let planeDist = abs(dot(worldPos - pr.posDepth.xyz, N));
    let wPlane = exp(-planeDist / planeScale);
    let wDepth = exp(-abs(linearDepth - pr.posDepth.w) / (linearDepth * 0.12 + 0.08));
    let wNorm = pow(max(nDot, 0.0), 4.0);
    let w = bWeights[i] * wPlane * wDepth * wNorm;

    if (w > 1e-4) {
      sumIrr += evalProbeSH(pIdx, basis) * w;
      sumW += w;
    }
  }

  var currIrr = vec3<f32>(0.0);
  if (sumW > 1e-4) {
    currIrr = sumIrr / sumW;
  } else {
    // 3x3 nearest valid probe fallback for sharp thin geometry edges
    let centerP = clamp(vec2<i32>(round(probeSpace)), vec2<i32>(0), gridI - vec2<i32>(1));
    var fbSum = vec3<f32>(0.0);
    var fbW = 0.0;
    for (var dy = -1; dy <= 1; dy += 1) {
      for (var dx = -1; dx <= 1; dx += 1) {
        let pc = clamp(centerP + vec2<i32>(dx, dy), vec2<i32>(0), gridI - vec2<i32>(1));
        let pIdx = u32(pc.y) * gridRes.x + u32(pc.x);
        let pr = uProbes[pIdx];
        if (pr.posDepth.w <= 0.0) { continue; }
        let w = (max(dot(N, pr.normalScreen.xyz), 0.0) + 0.05) / (1.0 + abs(linearDepth - pr.posDepth.w));
        fbSum += evalProbeSH(pIdx, basis) * w;
        fbW += w;
      }
    }
    if (fbW > 1e-4) {
      currIrr = fbSum / fbW;
    }
  }

  // Lightweight temporal reprojection using previous frame's G-Buffer
  var finalIrr = currIrr;
  let reset = uLumen.tuning1.w > 0.5;
  if (!reset) {
    let prevClip = uLumen.prevViewProj * vec4<f32>(worldPos, 1.0);
    if (prevClip.w > 1e-4) {
      let prevNdc = prevClip.xyz / prevClip.w;
      let prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0 && prevNdc.z >= 0.0 && prevNdc.z <= 1.0) {
        let fullResF = vec2<f32>(fullRes);
        let fullResI = vec2<i32>(fullRes);
        let prevPos = prevUv * fullResF - vec2<f32>(0.5);
        let prevBase = vec2<i32>(floor(prevPos));
        let pf = clamp(prevPos - vec2<f32>(prevBase), vec2<f32>(0.0), vec2<f32>(1.0));

        let pWeights = array<f32, 4>(
          (1.0 - pf.x) * (1.0 - pf.y),
          pf.x * (1.0 - pf.y),
          (1.0 - pf.x) * pf.y,
          pf.x * pf.y
        );

        var histSum = vec3<f32>(0.0);
        var histW = 0.0;
        let posTol = max(linearDepth * 0.045, 0.12);

        for (var i = 0; i < 4; i += 1) {
          let pc = clamp(prevBase + offsets[i], vec2<i32>(0), fullResI - vec2<i32>(1));
          let pPD = textureLoad(uPrevPosDepth, pc, 0);
          if (pPD.w <= 0.0) { continue; }
          let pN = normalize(textureLoad(uPrevNormalRough, pc, 0).xyz);
          if (dot(N, pN) < 0.85) { continue; }
          if (length(worldPos - pPD.xyz) > posTol) { continue; }
          histSum += textureLoad(uPrevLumenGi, pc, 0).rgb * pWeights[i];
          histW += pWeights[i];
        }

        if (histW > 0.1) {
          let histIrr = histSum / histW;
          let camMoving = (uLumen.sceneFlags.w & 8u) != 0u;
          let lightMoving = (uLumen.sceneFlags.w & 16u) != 0u;
          var alpha = uLumen.tuning1.x;
          if (lightMoving) {
            alpha = max(alpha, 0.36);
          } else if (camMoving) {
            alpha = max(alpha, 0.22);
          }
          finalIrr = mix(histIrr, currIrr, alpha);
        }
      }
    }
  }

  textureStore(uOutLumenGi, coord, vec4<f32>(max(finalIrr, vec3<f32>(0.0)), 1.0));
}
`;

/**
 * Pass 6: Optional Screen-Space Probe Visualization Overlay
 * Draws crisp probe markers at each tile's placed screen probe showing its captured SH irradiance.
 */
export const lumenDebugOverlayWGSL = /* wgsl */ `
${LUMEN_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uLumen           : LumenUniforms;
@group(0) @binding(1) var<storage, read> uProbes    : array<ProbeMeta>;
@group(0) @binding(2) var<storage, read> uProbeSH   : array<vec4<f32>>;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv        : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VSOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var out : VSOut;
  let p = pos[vid];
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn acesFilm(x : vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let fullResF = vec2<f32>(uLumen.resInfo.xy);
  let gridRes = uLumen.resInfo.zw;
  let tileSize = uLumen.probeParams.x;

  let fullPx = in.uv * fullResF;
  let tileCoord = min(vec2<u32>(floor(fullPx / f32(tileSize))), gridRes - vec2<u32>(1u));
  let pIdx = tileCoord.y * gridRes.x + tileCoord.x;
  let pr = uProbes[pIdx];
  if (pr.posDepth.w <= 0.0) {
    discard;
  }

  let packed = bitcast<u32>(pr.normalScreen.w);
  let probePx = vec2<f32>(f32(packed & 0xffffu), f32(packed >> 16u)) + vec2<f32>(0.5);
  let d = length(fullPx - probePx);
  let radius = clamp(f32(tileSize) * 0.24, 2.2, 4.8);

  if (d > radius + 1.0) {
    discard;
  }

  // Dark crisp ring around probe dot so it pops against bright sky/walls
  if (d > radius - 0.8) {
    return vec4<f32>(0.08, 0.11, 0.16, 0.92);
  }

  // Fill with probe's captured normal-aligned SH irradiance
  let basis = evalSHBasis(pr.normalScreen.xyz);
  let base = pIdx * 9u;
  var irr = vec3<f32>(0.0);
  for (var k = 0u; k < 9u; k += 1u) {
    irr += uProbeSH[base + k].rgb * basis[k];
  }
  let mapped = acesFilm(max(irr, vec3<f32>(0.0)) * uLumen.tuning1.z * 1.4);
  let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
`;
