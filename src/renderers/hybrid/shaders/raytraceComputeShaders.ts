/**
 * WebGPU Hybrid Ray Tracing Compute Shaders
 * Contains 4 independent compute entry points sharing the same BVH & PBR core:
 *   - traceShadows  : Full-res RT Soft Shadows (area light NEE + BVH any-hit)
 *   - traceAO       : Full-res RT Ambient Occlusion (cosine hemisphere + BVH any-hit)
 *   - traceGI       : Full or Half-res RT Global Illumination (1-2 bounce diffuse indirect)
 *   - traceSpecular : Full or Half-res RT Glossy/Mirror Reflections (GGX importance sampling)
 */
export const raytraceComputeWGSL = /* wgsl */ `
const PI : f32 = 3.14159265358979323846;
const INV_PI : f32 = 0.31830988618379067154;
const INFINITY_F : f32 = 1e20;
const BVH_STACK_DEPTH : i32 = 64;

struct Vertex {
  posU   : vec4<f32>, // xyz = pos, w = u
  normV  : vec4<f32>, // xyz = normal, w = v
  matPad : vec4<f32>, // x = matIdx
};

struct BVHNode {
  boundsMin : vec3<f32>,
  data0     : u32, // leaf: 0xffff0000 | triCount, inner: splitAxis
  boundsMax : vec3<f32>,
  data1     : u32, // leaf: triOffset, inner: rightChildIndex
};

struct MaterialData {
  albedoRoughness   : vec4<f32>,
  emissiveMetalness : vec4<f32>,
  atlasRect         : vec4<f32>,
};

// All vec4/uvec4 aligned to 16 bytes
struct RTUniforms {
  cameraPos_frame       : vec4<f32>, // xyz = cameraPos, w = frame
  lightPos_radius       : vec4<f32>, // point: xyz=pos, w=radius; sun: xyz=dirToSun, w=angularRadiusRad
  lightColor_intensity  : vec4<f32>, // rgb = linearColor, w = lightIntensity
  rtParams0             : vec4<f32>, // x = aoRadius, y = envIntensity, z = fireflyClamp, w = giScaleInv
  rtCounts              : vec4<u32>, // x = shadowSpp, y = aoSpp, z = giBounces, w = giSpp
  fullRes_outRes        : vec4<u32>, // xy = gbufferRes, zw = outputRes
  sceneFlags            : vec4<u32>, // x = lightType (0=point, 1=sun), y = skyMode (0=studio, 1=daylight), z = cloudCoverage*1000
};

// Group 0: Scene Geometry & BVH Storage Buffers (shared across all RT passes)
@group(0) @binding(0) var<storage, read> uVertices  : array<Vertex>;
@group(0) @binding(1) var<storage, read> uIndices   : array<u32>;
@group(0) @binding(2) var<storage, read> uBvhNodes  : array<BVHNode>;
@group(0) @binding(3) var<storage, read> uMaterials : array<MaterialData>;
@group(0) @binding(4) var uAlbedoAtlas              : texture_2d<f32>;
@group(0) @binding(5) var uAtlasSampler             : sampler;

// Group 1: G-Buffer + Uniforms + Output Storage Texture
@group(1) @binding(0) var<uniform> uRT              : RTUniforms;
@group(1) @binding(1) var uGPosDepth                : texture_2d<f32>;
@group(1) @binding(2) var uGNormalRough             : texture_2d<f32>;
@group(1) @binding(3) var uGAlbedoMetal             : texture_2d<f32>;
@group(1) @binding(4) var uOutputTex                : texture_storage_2d<rgba16float, write>;

// --- RNG & Spatio-Temporal Blue-Noise-like Low Discrepancy Sequence (IGN + R2) ---
fn pcgHash(v : u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand(seed : ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

// --- True 2D Orthogonal Low-Discrepancy Sampler (Independent 2D PCG Hash + Roberts R2) ---
// Each pixel gets two statistically independent random offsets (rx, ry), eliminating
// spatial waves / "drifting smoke" artifacts while preserving R2 temporal quasi-Monte Carlo convergence.
fn sampleBlueR2(pixelPos : vec2<f32>, sampleIdx : u32, dimOffset : f32) -> vec2<f32> {
  let px = u32(pixelPos.x);
  let py = u32(pixelPos.y);
  let dim = u32(dimOffset + 0.5);
  let h1 = pcgHash(px * 1973u + py * 9277u + dim * 26699u + 13u);
  let h2 = pcgHash(px * 7919u + py * 4999u + dim * 104729u + 37u);
  let offset = vec2<f32>(f32(h1), f32(h2)) * (1.0 / 4294967296.0);
  let r2 = vec2<f32>(0.7548776662466927, 0.5698402909980532);
  return fract(offset + r2 * f32(sampleIdx));
}

// --- Orthonormal Basis & Hemisphere Samplers ---
fn buildONB(n : vec3<f32>) -> mat3x3<f32> {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
  return mat3x3<f32>(t, bt, n);
}

fn sampleCosineHemisphere(n : vec3<f32>, u : vec2<f32>) -> vec3<f32> {
  let phi = 2.0 * PI * u.x;
  let r = sqrt(u.y);
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - u.y));
  let onb = buildONB(n);
  return normalize(onb * vec3<f32>(x, y, z));
}

fn sampleGGXHalfVector(n : vec3<f32>, alpha : f32, u : vec2<f32>) -> vec3<f32> {
  let phi = 2.0 * PI * u.x;
  let a2 = alpha * alpha;
  let cosTheta = sqrt(max(0.0, (1.0 - u.y) / (1.0 + (a2 - 1.0) * u.y)));
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let onb = buildONB(n);
  return normalize(onb * vec3<f32>(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta));
}

// --- BVH Intersection Primitives ---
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
  // Returns (dist, u, v, side); dist < 0 means miss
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
        let a = uVertices[i0].posU.xyz;
        let b = uVertices[i1].posU.xyz;
        let c = uVertices[i2].posU.xyz;
        let res = intersectTriangle(ro, rd, a, b, c, maxDist);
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

fn intersectSphere(ro : vec3<f32>, rd : vec3<f32>, center : vec3<f32>, radius : f32) -> f32 {
  let oc = ro - center;
  let b = dot(oc, rd);
  let c = dot(oc, oc) - radius * radius;
  let h = b * b - c;
  if (h < 0.0) { return -1.0; }
  let t = -b - sqrt(h);
  return select(-1.0, t, t > 0.0);
}

fn skyHash21(pIn : vec2<f32>) -> f32 {
  var p = fract(pIn * vec2<f32>(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

fn skyValueNoise(p : vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = skyHash21(i);
  let b = skyHash21(i + vec2<f32>(1.0, 0.0));
  let c = skyHash21(i + vec2<f32>(0.0, 1.0));
  let d = skyHash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn skyFbmClouds(pIn : vec2<f32>) -> f32 {
  var p = pIn;
  var sum = 0.0;
  var amp = 0.52;
  for (var i = 0; i < 4; i += 1) {
    sum += amp * skyValueNoise(p);
    p = vec2<f32>(0.80 * p.x - 0.60 * p.y, 0.60 * p.x + 0.80 * p.y) * 2.04 + vec2<f32>(11.7, 7.3);
    amp *= 0.50;
  }
  return sum;
}

fn evalCloudDensity(uv : vec2<f32>, coverage : f32) -> f32 {
  let warp = vec2<f32>(
    skyFbmClouds(uv * 0.36 + vec2<f32>(3.1, 1.7)),
    skyFbmClouds(uv * 0.36 + vec2<f32>(8.4, 5.2))
  );
  let base = skyFbmClouds(uv * 0.45 + (warp - vec2<f32>(0.5)) * 0.72);
  let detail = skyFbmClouds(uv * 1.55 + vec2<f32>(4.3, 9.1));
  let raw = clamp((base * 0.74 + detail * 0.26 - 0.28) / 0.44, 0.0, 1.0);
  let threshold = mix(0.88, 0.26, clamp(coverage, 0.0, 1.0));
  return smoothstep(threshold, threshold + 0.18, raw);
}

fn evalEnvironment(dir : vec3<f32>, detailedSky : bool) -> vec3<f32> {
  if (uRT.sceneFlags.y == 1u) {
    let sunDir = normalize(uRT.lightPos_radius.xyz);
    let sunCol = uRT.lightColor_intensity.rgb;
    let y = clamp(dir.y, 0.0, 1.0);
    let coverage = clamp(f32(uRT.sceneFlags.z) * 0.001, 0.0, 1.0);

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
    } else if (detailedSky) {
      var totalCloud = 0.0;
      if (dir.y > 0.005 && coverage > 0.01) {
        let domeY = dir.y + 0.16;
        let cloudUv = (dir.xz / domeY) * 1.15 + vec2<f32>(0.8, 1.2);
        let d = evalCloudDensity(cloudUv, coverage);

        let cirrusUv = (dir.xz / (dir.y + 0.24)) * vec2<f32>(1.45, 0.45) + vec2<f32>(5.2, 2.8);
        let cirrus = smoothstep(0.58, 0.84, skyFbmClouds(cirrusUv)) * 0.26 * coverage;

        let sunStep = sunDir.xz / max(sunDir.y + 0.35, 0.45);
        let dSun = evalCloudDensity(cloudUv + sunStep * 0.26, coverage);
        let lit = clamp(0.58 + (d - dSun) * 1.75, 0.12, 1.0);

        let cloudDark = vec3<f32>(0.42, 0.56, 0.75);
        let cloudBright = vec3<f32>(1.58, 1.54, 1.48) * mix(vec3<f32>(1.0), sunCol, 0.30);
        var cloudCol = mix(cloudDark, cloudBright, lit);
        cloudCol += sunCol * pow(sunCos, 8.0) * 0.65 * (1.0 - d * 0.40);

        let horizonFade = smoothstep(0.005, 0.09, dir.y);
        totalCloud = clamp(d * horizonFade, 0.0, 1.0);

        sky = mix(sky, vec3<f32>(1.18, 1.20, 1.24), cirrus * horizonFade * (1.0 - totalCloud));
        sky = mix(sky, cloudCol, totalCloud);
      }

      if (uRT.sceneFlags.x == 1u) {
        let angRad = max(uRT.lightPos_radius.w, 0.008);
        let cosDisc = cos(angRad);
        let disc = smoothstep(cosDisc - 0.0008, cosDisc, sunCos);
        sky += sunCol * disc * 6.5 * (1.0 - totalCloud * 0.85);
      }
    } else {
      // Smooth cloud sky brightness contribution for low-noise diffuse GI
      sky = mix(sky, vec3<f32>(0.76, 0.82, 0.90), coverage * 0.28 * smoothstep(0.0, 0.35, dir.y));
    }

    return sky * uRT.rtParams0.y;
  }

  let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let sky = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(0.14, 0.19, 0.28), t);
  return sky * uRT.rtParams0.y;
}

struct HitSurface {
  albedo    : vec3<f32>,
  emissive  : vec3<f32>,
  normal    : vec3<f32>,
  roughness : f32,
  metalness : f32,
};

fn fetchHitSurface(hit : HitInfo) -> HitSurface {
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

  var s : HitSurface;
  s.albedo = albedo;
  s.emissive = mat.emissiveMetalness.rgb;
  s.normal = n;
  s.roughness = clamp(mat.albedoRoughness.a, 0.04, 1.0);
  s.metalness = clamp(mat.emissiveMetalness.a, 0.0, 1.0);
  return s;
}

fn computeRayBias(viewDist : f32) -> f32 {
  if (uRT.sceneFlags.x == 1u) {
    // Scale-safe bias for large outdoor scenes (e.g., 300m campus at 150-300m camera distance)
    return clamp(0.00035 * viewDist, 0.014, 0.085);
  }
  return max(0.014, 0.0028 * viewDist);
}

// Sample visibility & direct diffuse weight from main light (point sphere OR directional sun disk)
fn sampleMainLightShadow(hitPos : vec3<f32>, normal : vec3<f32>, uSample : vec2<f32>) -> vec2<f32> {
  // Point mode returns vec2(visibility, solidAngle * NdotL)
  // Sun mode returns   vec2(visibility, NdotL)
  let viewDist = length(hitPos - uRT.cameraPos_frame.xyz);
  let bias = computeRayBias(viewDist);

  if (uRT.sceneFlags.x == 1u) {
    let sunDir = normalize(uRT.lightPos_radius.xyz);
    let angRad = clamp(uRT.lightPos_radius.w, 0.002, 0.25);
    let cosThetaMax = cos(angRad);
    let cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * uSample.y;

    let onb = buildONB(sunDir);
    let lightDir = normalize(onb * vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta));
    let ndl = dot(normal, lightDir);
    if (ndl <= 0.0) {
      return vec2<f32>(0.0, 0.0);
    }

    let origin = hitPos + normal * bias;
    let occluded = bvhIntersectAnyHit(origin, lightDir, 1e5);
    if (occluded) {
      return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(1.0, ndl);
  }

  let lightPos = uRT.lightPos_radius.xyz;
  let R = max(uRT.lightPos_radius.w, 0.02);
  let toLight = lightPos - hitPos;
  let dist2 = dot(toLight, toLight);
  let dist = sqrt(dist2);

  var lightDir : vec3<f32>;
  var solidAngle : f32;
  var maxRayDist : f32;

  if (dist <= R * 1.01) {
    lightDir = sampleCosineHemisphere(normal, uSample);
    solidAngle = 2.0 * PI;
    maxRayDist = R;
  } else {
    let sinThetaMax2 = clamp((R * R) / dist2, 0.0, 0.9999);
    let cosThetaMax = sqrt(max(0.0, 1.0 - sinThetaMax2));
    solidAngle = 2.0 * PI * (1.0 - cosThetaMax);

    let cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * uSample.y;

    let w = toLight / dist;
    let onb = buildONB(w);
    lightDir = normalize(onb * vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta));

    let tSphere = intersectSphere(hitPos, lightDir, lightPos, R);
    maxRayDist = select(max(dist - R, 0.0), max(tSphere - 0.002, 0.0), tSphere > 0.0);
  }

  let ndl = dot(normal, lightDir);
  if (ndl <= 0.0) {
    return vec2<f32>(0.0, 0.0);
  }

  let origin = hitPos + normal * bias;
  let occluded = bvhIntersectAnyHit(origin, lightDir, max(maxRayDist - bias, 0.0));
  if (occluded) {
    return vec2<f32>(0.0, 0.0);
  }
  return vec2<f32>(1.0, solidAngle * ndl);
}

fn evalMainLightDirectDiffuse(hitPos : vec3<f32>, normal : vec3<f32>, albedo : vec3<f32>, uSample : vec2<f32>) -> vec3<f32> {
  let visWeight = sampleMainLightShadow(hitPos, normal, uSample);
  if (visWeight.x <= 0.0) {
    return vec3<f32>(0.0);
  }
  if (uRT.sceneFlags.x == 1u) {
    let sunIrradiance = uRT.lightColor_intensity.rgb * uRT.lightColor_intensity.w;
    return (albedo * INV_PI) * sunIrradiance * visWeight.y;
  }
  let R = max(uRT.lightPos_radius.w, 0.02);
  let lightRadiance = (uRT.lightColor_intensity.rgb * uRT.lightColor_intensity.w) / (PI * R * R);
  return (albedo * INV_PI) * lightRadiance * visWeight.y;
}

// Map output pixel coordinate to corresponding full-resolution G-Buffer pixel coordinate
fn mapToGBufferPixel(outPixel : vec2<u32>) -> vec2<i32> {
  let outRes = vec2<f32>(uRT.fullRes_outRes.zw);
  let fullRes = vec2<f32>(uRT.fullRes_outRes.xy);
  let uv = (vec2<f32>(outPixel) + 0.5) / outRes;
  let gp = vec2<i32>(floor(uv * fullRes));
  return clamp(gp, vec2<i32>(0), vec2<i32>(uRT.fullRes_outRes.xy) - vec2<i32>(1));
}

// ============================================================================
// PASS 2A: Independent RT Soft Shadows Compute Shader (Full OR Half Res)
// Writes: .r = shadow visibility [0..1]
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn traceShadows(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outRes = uRT.fullRes_outRes.zw;
  if (gid.x >= outRes.x || gid.y >= outRes.y) { return; }

  let outCoord = vec2<i32>(gid.xy);
  let gCoord = mapToGBufferPixel(gid.xy);
  let posDepth = textureLoad(uGPosDepth, gCoord, 0);
  if (posDepth.w <= 0.0) {
    textureStore(uOutputTex, outCoord, vec4<f32>(1.0, 1.0, 0.0, 0.0));
    return;
  }

  let worldPos = posDepth.xyz;
  let normal = normalize(textureLoad(uGNormalRough, gCoord, 0).xyz);
  let frame = u32(uRT.cameraPos_frame.w);
  let spp = max(uRT.rtCounts.x, 1u);
  let pixF = vec2<f32>(gid.xy);

  var visSum = 0.0;
  for (var s = 0u; s < spp; s += 1u) {
    let u = sampleBlueR2(pixF, frame * spp + s, 0.0);
    visSum += sampleMainLightShadow(worldPos, normal, u).x;
  }
  let vis = visSum / f32(spp);
  textureStore(uOutputTex, outCoord, vec4<f32>(vis, 0.0, 0.0, 1.0));
}

// ============================================================================
// PASS 2B: Independent RT Ambient Occlusion Compute Shader (Full OR Half Res)
// Writes: .r = AO visibility [0..1]
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn traceAO(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outRes = uRT.fullRes_outRes.zw;
  if (gid.x >= outRes.x || gid.y >= outRes.y) { return; }

  let outCoord = vec2<i32>(gid.xy);
  let gCoord = mapToGBufferPixel(gid.xy);
  let posDepth = textureLoad(uGPosDepth, gCoord, 0);
  if (posDepth.w <= 0.0) {
    textureStore(uOutputTex, outCoord, vec4<f32>(1.0, 1.0, 0.0, 0.0));
    return;
  }

  let worldPos = posDepth.xyz;
  let normal = normalize(textureLoad(uGNormalRough, gCoord, 0).xyz);
  let aoRadius = uRT.rtParams0.x;
  let frame = u32(uRT.cameraPos_frame.w);
  let spp = max(uRT.rtCounts.y, 1u);
  let pixF = vec2<f32>(gid.xy);

  let bias = computeRayBias(posDepth.w);
  let origin = worldPos + normal * bias;
  var aoSum = 0.0;
  for (var s = 0u; s < spp; s += 1u) {
    let u = sampleBlueR2(pixF, frame * spp + s, 1.0);
    let dir = sampleCosineHemisphere(normal, u);
    let occluded = bvhIntersectAnyHit(origin, dir, aoRadius);
    aoSum += select(1.0, 0.0, occluded);
  }
  let ao = aoSum / f32(spp);
  textureStore(uOutputTex, outCoord, vec4<f32>(ao, 0.0, 0.0, 1.0));
}

// ============================================================================
// PASS 2C: Independent RT Global Illumination Compute Shader (Full or Half Res)
// Traces 1-2 diffuse indirect bounces from G-Buffer primary hit.
// Writes: .rgb = incoming diffuse irradiance (demodulated from primary albedo!), .a = 1.0
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn traceGI(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outRes = uRT.fullRes_outRes.zw;
  if (gid.x >= outRes.x || gid.y >= outRes.y) { return; }

  let outCoord = vec2<i32>(gid.xy);
  let gCoord = mapToGBufferPixel(gid.xy);
  let posDepth = textureLoad(uGPosDepth, gCoord, 0);
  if (posDepth.w <= 0.0) {
    textureStore(uOutputTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let primaryPos = posDepth.xyz;
  let primaryNormal = normalize(textureLoad(uGNormalRough, gCoord, 0).xyz);
  let frame = u32(uRT.cameraPos_frame.w);
  let maxBounces = clamp(uRT.rtCounts.z, 1u, 3u);
  let spp = max(uRT.rtCounts.w, 1u);
  let fireflyClamp = uRT.rtParams0.z;
  let pixF = vec2<f32>(gid.xy);

  var seed = pcgHash(gid.x + gid.y * 65537u + frame * 16777619u);
  var giSum = vec3<f32>(0.0);

  let primaryBias = computeRayBias(posDepth.w);
  for (var s = 0u; s < spp; s += 1u) {
    let u0 = sampleBlueR2(pixF, frame * spp + s, 2.0);
    var rayOrigin = primaryPos + primaryNormal * primaryBias;
    var rayDir = sampleCosineHemisphere(primaryNormal, u0);
    // Cosine hemisphere PDF = cos(theta)/PI; combined with Lambertian BRDF (1/PI * cos(theta)),
    // the PI cancels out so incoming diffuse irradiance weight starts at 1.0!
    var throughput = vec3<f32>(1.0);
    var sampleIrr = vec3<f32>(0.0);

    for (var b = 0u; b < maxBounces; b += 1u) {
      let hit = bvhIntersectClosest(rayOrigin, rayDir);
      if (!hit.hit) {
        sampleIrr += throughput * evalEnvironment(rayDir, false);
        break;
      }

      let hitPos = rayOrigin + rayDir * hit.dist;
      let surf = fetchHitSurface(hit);

      sampleIrr += throughput * surf.emissive;

      // Next Event Estimation at secondary bounce point (captures colored wall -> indirect light!)
      let uL = select(vec2<f32>(rand(&seed), rand(&seed)), sampleBlueR2(pixF, frame * spp + s, 3.0), b == 0u);
      let diffAlbedo = surf.albedo * (1.0 - surf.metalness * 0.7);
      sampleIrr += throughput * evalMainLightDirectDiffuse(hitPos, surf.normal, diffAlbedo, uL);

      if (b + 1u >= maxBounces) {
        break;
      }

      throughput *= diffAlbedo;
      let uNext = vec2<f32>(rand(&seed), rand(&seed));
      rayDir = sampleCosineHemisphere(surf.normal, uNext);
      rayOrigin = hitPos + hit.geomNorm * select(0.003, 0.015, uRT.sceneFlags.x == 1u);
    }

    let maxC = max(sampleIrr.r, max(sampleIrr.g, sampleIrr.b));
    if (maxC > fireflyClamp) {
      sampleIrr *= fireflyClamp / maxC;
    }
    giSum += max(sampleIrr, vec3<f32>(0.0));
  }

  textureStore(uOutputTex, outCoord, vec4<f32>(giSum / f32(spp), 1.0));
}

// ============================================================================
// PASS 2D: Independent RT Specular Reflection Compute Shader (Full or Half Res)
// Traces GGX importance-sampled reflection ray from G-Buffer primary hit.
// Writes: .rgb = incoming reflected radiance, .a = 1.0
// ============================================================================
@compute @workgroup_size(8, 8, 1)
fn traceSpecular(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outRes = uRT.fullRes_outRes.zw;
  if (gid.x >= outRes.x || gid.y >= outRes.y) { return; }

  let outCoord = vec2<i32>(gid.xy);
  let gCoord = mapToGBufferPixel(gid.xy);
  let posDepth = textureLoad(uGPosDepth, gCoord, 0);
  if (posDepth.w <= 0.0) {
    textureStore(uOutputTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let normRough = textureLoad(uGNormalRough, gCoord, 0);
  let roughness = clamp(normRough.w, 0.04, 1.0);
  let matIdF = textureLoad(uGAlbedoMetal, gCoord, 0).w;
  let matIdx = u32(max(matIdF - 1.0, 0.0) + 0.5);
  let metalness = clamp(uMaterials[matIdx].emissiveMetalness.a, 0.0, 1.0);

  // Skip glossy reflection ray on very rough non-metals (diffuse GI already handles them)
  if (roughness > 0.72 && metalness < 0.2) {
    textureStore(uOutputTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let primaryPos = posDepth.xyz;
  let primaryNormal = normalize(normRough.xyz);
  let viewDir = normalize(uRT.cameraPos_frame.xyz - primaryPos);
  let frame = u32(uRT.cameraPos_frame.w);
  let pixF = vec2<f32>(gid.xy);

  let alpha = max(roughness * roughness, 0.002);
  let u = sampleBlueR2(pixF, frame, 4.0);
  let H = sampleGGXHalfVector(primaryNormal, alpha, u);
  let rayDir = reflect(-viewDir, H);

  if (dot(rayDir, primaryNormal) <= 0.0) {
    textureStore(uOutputTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let specBias = computeRayBias(posDepth.w);
  let rayOrigin = primaryPos + primaryNormal * specBias;
  let hit = bvhIntersectClosest(rayOrigin, rayDir);

  let isSun = uRT.sceneFlags.x == 1u;
  var hitLight = false;
  if (!isSun) {
    let lightPos = uRT.lightPos_radius.xyz;
    let R = max(uRT.lightPos_radius.w, 0.02);
    let lightDist = intersectSphere(rayOrigin, rayDir, lightPos, R);
    hitLight = lightDist > 0.0 && (!hit.hit || lightDist < hit.dist);
  }

  var refl = vec3<f32>(0.0);
  if (hitLight) {
    let R = max(uRT.lightPos_radius.w, 0.02);
    let lightRadiance = (uRT.lightColor_intensity.rgb * uRT.lightColor_intensity.w) / (PI * R * R);
    refl = lightRadiance;
  } else if (!hit.hit) {
    refl = evalEnvironment(rayDir, true);
  } else {
    let hitPos = rayOrigin + rayDir * hit.dist;
    let surf = fetchHitSurface(hit);
    let uL = sampleBlueR2(pixF, frame, 5.0);
    let direct = evalMainLightDirectDiffuse(hitPos, surf.normal, surf.albedo, uL);
    // Add sky-tinted ambient bounce estimate so reflected shadowed walls stay lively
    let ambScale = select(0.06, 0.36 * uRT.rtParams0.y, uRT.sceneFlags.y == 1u);
    let approxAmbient = surf.albedo * ambScale * (0.45 + 0.55 * surf.normal.y);
    refl = surf.emissive + direct + approxAmbient;
  }

  let fireflyClamp = uRT.rtParams0.z;
  let maxC = max(refl.r, max(refl.g, refl.b));
  if (maxC > fireflyClamp) {
    refl *= fireflyClamp / maxC;
  }

  textureStore(uOutputTex, outCoord, vec4<f32>(max(refl, vec3<f32>(0.0)), 1.0));
}
`;
