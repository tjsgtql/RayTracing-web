/**
 * WebGPU DDGI (Dynamic Diffuse Global Illumination) Shaders
 * Implements Majercik et al. (2019/2021) Real-Time Probe-Based GI:
 *   1. ddgiTraceRays        : Fibonacci-sphere rotated ray tracing against scene BVH + recursive infinite bounce
 *   2. ddgiUpdateIrradiance : 8x8 (6x6 inner + 1px octahedral border) cosine-weighted irradiance atlas update
 *   3. ddgiUpdateVisibility : 16x16 (14x14 inner + 1px octahedral border) Chebyshev depth-moment atlas update
 *   4. ddgiRelocateProbes   : Automatic probe relocation out of solid walls / tight crevices
 *   5. ddgiSampleScreen     : Full-res G-Buffer trilinear + Chebyshev visibility DDGI sampling (zero SVGF needed)
 *   6. ddgiDebugProbesWGSL  : Instanced 3D debug probe spheres depth-tested against scene G-Buffer depth
 */

const DDGI_COMMON_WGSL = /* wgsl */ `
const PI : f32 = 3.14159265358979323846;
const INV_PI : f32 = 0.31830988618379067154;
const INFINITY_F : f32 = 1e20;
const BVH_STACK_DEPTH : i32 = 64;
const IRR_INNER : u32 = 6u;
const IRR_TILE  : u32 = 8u;
const VIS_INNER : u32 = 14u;
const VIS_TILE  : u32 = 16u;
const DDGI_GAMMA : f32 = 5.0;

struct DDGIUniforms {
  gridOrigin_hysteresis : vec4<f32>, // xyz = gridOrigin, w = hysteresis
  gridSpacing_maxDist   : vec4<f32>, // xyz = spacing, w = maxRayDist
  gridCounts_rays       : vec4<u32>, // xyz = probeCount (Cx, Cy, Cz), w = raysPerProbe
  bias_flags            : vec4<f32>, // x = normalBias, y = viewBias, z = chebyshevBias, w = bounceFeedback
  lightPos_radius       : vec4<f32>, // point: xyz=pos, w=radius; sun: xyz=dirToSun, w=angularRad
  lightColor_intensity  : vec4<f32>, // rgb = linearColor, w = intensity
  cameraPos_frame       : vec4<f32>, // xyz = cameraPos, w = frameIndex
  rotRow0               : vec4<f32>, // xyz = random rotation matrix row 0, w = envIntensity
  rotRow1               : vec4<f32>, // xyz = random rotation matrix row 1, w = energyPreserve
  rotRow2               : vec4<f32>, // xyz = random rotation matrix row 2, w = exposure
  sceneFlags            : vec4<u32>, // x = lightType(0=pt,1=sun), y = skyMode(0=studio,1=day), z = cloud*1000, w = flags bitmask
  screenRes_extra       : vec4<u32>, // xy = fullRes, z = debugMode, w = resetFlag
};

// Flags in sceneFlags.w:
// bit 0: infiniteBounces
// bit 1: enableRelocation

fn signNotZero(v : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn octEncode(vIn : vec3<f32>) -> vec2<f32> {
  let l1 = abs(vIn.x) + abs(vIn.y) + abs(vIn.z);
  var p = vIn.xy * (1.0 / max(l1, 1e-6));
  if (vIn.z < 0.0) {
    p = (1.0 - abs(p.yx)) * signNotZero(p);
  }
  return p;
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

fn fibonacciSphereDir(rayIndex : u32, rayCount : u32) -> vec3<f32> {
  let goldenAngle = 2.39996322972865332;
  let i = f32(rayIndex) + 0.5;
  let n = f32(max(rayCount, 1u));
  let cosTheta = 1.0 - 2.0 * (i / n);
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = goldenAngle * i;
  return vec3<f32>(cos(phi) * sinTheta, cosTheta, sin(phi) * sinTheta);
}

fn getRotatedRayDir(u : DDGIUniforms, rayIndex : u32) -> vec3<f32> {
  let d = fibonacciSphereDir(rayIndex, u.gridCounts_rays.w);
  let rx = dot(u.rotRow0.xyz, d);
  let ry = dot(u.rotRow1.xyz, d);
  let rz = dot(u.rotRow2.xyz, d);
  return normalize(vec3<f32>(rx, ry, rz));
}

fn probeGridToIndex(coord : vec3<u32>, counts : vec3<u32>) -> u32 {
  return coord.y * (counts.x * counts.z) + coord.z * counts.x + coord.x;
}

fn probeIndexToGrid(idx : u32, counts : vec3<u32>) -> vec3<u32> {
  let xz = counts.x * counts.z;
  let iy = idx / xz;
  let rem = idx - iy * xz;
  let iz = rem / counts.x;
  let ix = rem - iz * counts.x;
  return vec3<u32>(ix, iy, iz);
}

fn probeAtlasOrigin(coord : vec3<u32>, counts : vec3<u32>, tileSize : u32) -> vec2<u32> {
  let col = coord.x + coord.z * counts.x;
  let row = coord.y;
  return vec2<u32>(col * tileSize, row * tileSize);
}

fn probeOctAtlasUV(
  coord : vec3<u32>,
  counts : vec3<u32>,
  dir : vec3<f32>,
  innerSize : u32,
  tileSize : u32
) -> vec2<f32> {
  let atlasW = f32(counts.x * counts.z * tileSize);
  let atlasH = f32(counts.y * tileSize);
  let origin = vec2<f32>(probeAtlasOrigin(coord, counts, tileSize));
  let oct = octEncode(normalize(dir)) * 0.5 + 0.5;
  let localPx = 1.0 + oct * f32(innerSize);
  return (origin + localPx) / vec2<f32>(atlasW, atlasH);
}
`;

/**
 * Shared trilinear + Chebyshev visibility DDGI sampling function.
 * Expects module-level bindings: uDDGI, uProbeStates, uSampleIrrAtlas, uSampleVisAtlas, uLinearSampler.
 */
const DDGI_SAMPLE_FN_WGSL = /* wgsl */ `
fn sampleDDGIVolume(
  worldPos : vec3<f32>,
  normal : vec3<f32>,
  viewDir : vec3<f32>
) -> vec3<f32> {
  let counts = uDDGI.gridCounts_rays.xyz;
  let origin = uDDGI.gridOrigin_hysteresis.xyz;
  let spacing = uDDGI.gridSpacing_maxDist.xyz;
  let maxCoordF = vec3<f32>(counts - vec3<u32>(1u));

  // Surface bias along normal + view direction prevents self-shadowing / floor darkening
  let biasPos = worldPos + normal * uDDGI.bias_flags.x + viewDir * uDDGI.bias_flags.y;
  let gridF = (biasPos - origin) / spacing;

  // Smooth fade when point is far outside the DDGI probe volume
  let outsideDist = max(vec3<f32>(0.0), max(-gridF, gridF - maxCoordF));
  let outsideLen = length(outsideDist);
  if (outsideLen > 2.5) {
    if (uDDGI.sceneFlags.y == 1u) {
      return mix(vec3<f32>(0.11, 0.11, 0.10), vec3<f32>(0.26, 0.34, 0.48), normal.y * 0.5 + 0.5) * uDDGI.rotRow0.w;
    }
    return vec3<f32>(0.0);
  }

  let clampedGrid = clamp(gridF, vec3<f32>(0.0), maxCoordF - vec3<f32>(1e-4));
  let baseCoord = vec3<u32>(floor(clampedGrid));
  let alpha = clamp(gridF - vec3<f32>(baseCoord), vec3<f32>(0.0), vec3<f32>(1.0));

  var sumIrr = vec3<f32>(0.0);
  var sumWeight = 0.0;
  var fallbackIrr = vec3<f32>(0.0);
  var fallbackW = 0.0;

  for (var i = 0u; i < 8u; i += 1u) {
    let offset = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
    let pCoord = min(baseCoord + offset, counts - vec3<u32>(1u));
    let pIdx = probeGridToIndex(pCoord, counts);
    let pState = uProbeStates[pIdx];
    let probePos = origin + vec3<f32>(pCoord) * spacing + pState.xyz;

    // Trilinear interpolation weight
    let trilin3 = select(vec3<f32>(1.0) - alpha, alpha, offset != vec3<u32>(0u));
    let trilinW = max(trilin3.x * trilin3.y * trilin3.z, 1e-4);

    // Smooth backface wrap test against unbiased world position
    let trueDirToProbe = normalize(probePos - worldPos);
    let wrap = max(0.0001, (dot(trueDirToProbe, normal) + 1.0) * 0.5);
    var weight = (wrap * wrap) + 0.2;

    // Suppress probes known to be stuck inside solid geometry
    if (pState.w > 1.5) {
      weight *= 0.02;
    }

    // Chebyshev visibility test using biased surface position
    let probeToPoint = biasPos - probePos;
    let distToProbe = length(probeToPoint);
    let visDir = probeToPoint / max(distToProbe, 1e-5);
    let visUv = probeOctAtlasUV(pCoord, counts, visDir, VIS_INNER, VIS_TILE);
    let moments = textureSampleLevel(uSampleVisAtlas, uLinearSampler, visUv, 0.0).rg;

    var chebyshev = 1.0;
    if (distToProbe > moments.x) {
      let variance = max(abs(moments.y - moments.x * moments.x), uDDGI.bias_flags.z);
      let diff = distToProbe - moments.x;
      chebyshev = variance / (variance + diff * diff);
      chebyshev = max(chebyshev * chebyshev * chebyshev, 0.0);
    }
    weight *= max(chebyshev, 0.05);

    // Crush tiny weights to prevent faint light leaks through thin walls
    let crushThreshold = 0.2;
    if (weight < crushThreshold) {
      weight *= (weight * weight) / (crushThreshold * crushThreshold);
    }
    weight *= trilinW;

    // Sample octahedral irradiance along surface normal
    let irrUv = probeOctAtlasUV(pCoord, counts, normal, IRR_INNER, IRR_TILE);
    let encoded = max(textureSampleLevel(uSampleIrrAtlas, uLinearSampler, irrUv, 0.0).rgb, vec3<f32>(0.0));
    let irr = pow(encoded, vec3<f32>(DDGI_GAMMA * 0.5)); // Accumulate in perceptual sqrt space

    sumIrr += irr * weight;
    sumWeight += weight;

    let fbW = trilinW * select(1.0, 0.05, pState.w > 1.5);
    fallbackIrr += irr * fbW;
    fallbackW += fbW;
  }

  var blended = vec3<f32>(0.0);
  if (sumWeight > 1e-5) {
    blended = sumIrr / sumWeight;
  } else if (fallbackW > 1e-5) {
    blended = fallbackIrr / fallbackW;
  }
  // Finish gamma decode (squaring completes pow(..., DDGI_GAMMA))
  let result = blended * blended;

  // Smooth fade at outer volume skirt
  let fade = 1.0 - smoothstep(0.5, 2.5, outsideLen);
  var finalIrr = max(result * fade, vec3<f32>(0.0));
  if (fade < 0.999 && uDDGI.sceneFlags.y == 1u) {
    let hemi = mix(vec3<f32>(0.11, 0.11, 0.10), vec3<f32>(0.26, 0.34, 0.48), normal.y * 0.5 + 0.5) * uDDGI.rotRow0.w;
    finalIrr = mix(hemi, finalIrr, fade);
  }
  return finalIrr;
}
`;

/**
 * Pass 1: Trace rays from every DDGI probe against the shared Scene BVH.
 * Supports recursive infinite multi-bounce by sampling the previous frame's DDGI atlases at hit points.
 */
export const ddgiTraceWGSL = /* wgsl */ `
${DDGI_COMMON_WGSL}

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

// Group 1: DDGI Trace Resources
@group(1) @binding(0) var<uniform> uDDGI              : DDGIUniforms;
@group(1) @binding(1) var<storage, read> uProbeStates : array<vec4<f32>>;
@group(1) @binding(2) var uSampleIrrAtlas             : texture_2d<f32>;
@group(1) @binding(3) var uSampleVisAtlas             : texture_2d<f32>;
@group(1) @binding(4) var uLinearSampler              : sampler;
@group(1) @binding(5) var<storage, read_write> uRayData : array<vec4<f32>>;

${DDGI_SAMPLE_FN_WGSL}

fn pcgHash(v : u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand(seed : ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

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
  let envIntensity = uDDGI.rotRow0.w;
  if (uDDGI.sceneFlags.y == 1u) {
    let sunDir = normalize(uDDGI.lightPos_radius.xyz);
    let sunCol = uDDGI.lightColor_intensity.rgb;
    let y = clamp(dir.y, 0.0, 1.0);
    let coverage = clamp(f32(uDDGI.sceneFlags.z) * 0.001, 0.0, 1.0);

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

fn evalMainLightDirect(hitPos : vec3<f32>, normal : vec3<f32>, albedo : vec3<f32>, uSample : vec2<f32>) -> vec3<f32> {
  let isSun = uDDGI.sceneFlags.x == 1u;
  let bias = select(0.014, 0.05, isSun);

  if (isSun) {
    let sunDir = normalize(uDDGI.lightPos_radius.xyz);
    let angRad = clamp(uDDGI.lightPos_radius.w, 0.002, 0.25);
    let cosThetaMax = cos(angRad);
    let cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * uSample.y;

    let onb = buildONB(sunDir);
    let lightDir = normalize(onb * vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta));
    let ndl = dot(normal, lightDir);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    if (bvhIntersectAnyHit(hitPos + normal * bias, lightDir, 1e5)) {
      return vec3<f32>(0.0);
    }
    let sunIrr = uDDGI.lightColor_intensity.rgb * uDDGI.lightColor_intensity.w;
    return (albedo * INV_PI) * sunIrr * ndl;
  }

  let lightPos = uDDGI.lightPos_radius.xyz;
  let R = max(uDDGI.lightPos_radius.w, 0.02);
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
  if (bvhIntersectAnyHit(hitPos + normal * bias, lightDir, maxRayDist)) {
    return vec3<f32>(0.0);
  }
  let lightRad = (uDDGI.lightColor_intensity.rgb * uDDGI.lightColor_intensity.w) / (PI * R * R);
  return (albedo * INV_PI) * lightRad * solidAngle * ndl;
}

@compute @workgroup_size(64, 1, 1)
fn ddgiTraceRays(@builtin(global_invocation_id) gid : vec3<u32>) {
  let counts = uDDGI.gridCounts_rays.xyz;
  let raysPerProbe = uDDGI.gridCounts_rays.w;
  let totalProbes = counts.x * counts.y * counts.z;
  let rayIdx = gid.x;
  let probeIdx = gid.y;
  if (rayIdx >= raysPerProbe || probeIdx >= totalProbes) {
    return;
  }

  let pCoord = probeIndexToGrid(probeIdx, counts);
  let pState = uProbeStates[probeIdx];
  let probePos = uDDGI.gridOrigin_hysteresis.xyz + vec3<f32>(pCoord) * uDDGI.gridSpacing_maxDist.xyz + pState.xyz;
  let rayDir = getRotatedRayDir(uDDGI, rayIdx);

  let hit = bvhIntersectClosest(probePos, rayDir);
  let outIdx = probeIdx * raysPerProbe + rayIdx;

  if (!hit.hit) {
    let sky = evalEnvironmentSmooth(rayDir);
    uRayData[outIdx] = vec4<f32>(sky, uDDGI.gridSpacing_maxDist.w);
    return;
  }

  // Backface hit: encode negative distance for probe relocation & irradiance rejection
  if (hit.side < 0.0) {
    uRayData[outIdx] = vec4<f32>(0.0, 0.0, 0.0, -hit.dist);
    return;
  }

  let hitPos = probePos + rayDir * hit.dist;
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
  let emissive = mat.emissiveMetalness.rgb;
  let metalness = clamp(mat.emissiveMetalness.a, 0.0, 1.0);
  let diffAlbedo = albedo * (1.0 - metalness * 0.75);

  let frame = u32(uDDGI.cameraPos_frame.w);
  var seed = pcgHash(probeIdx * 9781u + rayIdx * 6271u + frame * 26699u + 17u);
  let uSample = vec2<f32>(rand(&seed), rand(&seed));

  var radiance = emissive + evalMainLightDirect(hitPos, n, diffAlbedo, uSample);

  // Recursive infinite multi-bounce: sample previous frame's DDGI irradiance at the hit point
  let infiniteBounce = (uDDGI.sceneFlags.w & 1u) != 0u;
  if (infiniteBounce && uDDGI.screenRes_extra.w == 0u) {
    let prevIrr = sampleDDGIVolume(hitPos, n, -rayDir);
    radiance += diffAlbedo * prevIrr * uDDGI.bias_flags.w;
  }

  // Soft firefly clamp to keep temporal convergence stable
  let maxC = max(radiance.r, max(radiance.g, radiance.b));
  if (maxC > 24.0) {
    radiance *= 24.0 / maxC;
  }

  uRayData[outIdx] = vec4<f32>(max(radiance, vec3<f32>(0.0)), hit.dist);
}
`;

/**
 * Pass 2 & 3: Update Irradiance Atlas (8x8/probe) and Visibility Atlas (16x16/probe)
 * Includes in-workgroup 1px octahedral border mirroring so hardware bilinear sampling is seamless!
 */
export const ddgiUpdateWGSL = /* wgsl */ `
${DDGI_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uDDGI            : DDGIUniforms;
@group(0) @binding(1) var<storage, read> uRayData   : array<vec4<f32>>;
@group(0) @binding(2) var uPrevAtlas                : texture_2d<f32>;
@group(0) @binding(3) var uCurrAtlas                : texture_storage_2d<rgba16float, write>;

var<workgroup> sharedIrr : array<vec4<f32>, 64>;
var<workgroup> sharedVis : array<vec4<f32>, 256>;

fn mapBorderTexel(local : vec2<u32>, inner : u32) -> vec2<u32> {
  let last = inner + 1u;
  let isLeft = local.x == 0u;
  let isRight = local.x == last;
  let isTop = local.y == 0u;
  let isBottom = local.y == last;

  if ((isLeft || isRight) && (isTop || isBottom)) {
    return vec2<u32>(
      select(1u, inner, isLeft),
      select(1u, inner, isTop)
    );
  }
  if (isLeft || isRight) {
    return vec2<u32>(
      select(inner, 1u, isLeft),
      last - local.y
    );
  }
  return vec2<u32>(
    last - local.x,
    select(inner, 1u, isTop)
  );
}

@compute @workgroup_size(8, 8, 1)
fn ddgiUpdateIrradiance(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>
) {
  let counts = uDDGI.gridCounts_rays.xyz;
  let totalProbes = counts.x * counts.y * counts.z;
  let probeIdx = wgid.x;
  if (probeIdx >= totalProbes) { return; }

  let pCoord = probeIndexToGrid(probeIdx, counts);
  let tileOrigin = probeAtlasOrigin(pCoord, counts, IRR_TILE);
  let localIdx = lid.y * IRR_TILE + lid.x;

  let isInner = lid.x >= 1u && lid.x <= IRR_INNER && lid.y >= 1u && lid.y <= IRR_INNER;
  if (isInner) {
    let oct = ((vec2<f32>(f32(lid.x - 1u), f32(lid.y - 1u)) + 0.5) / f32(IRR_INNER)) * 2.0 - 1.0;
    let texelDir = octDecode(oct);

    let raysPerProbe = uDDGI.gridCounts_rays.w;
    let rayBase = probeIdx * raysPerProbe;

    var irrSum = vec3<f32>(0.0);
    var weightSum = 0.0;
    var backfaces = 0u;

    for (var r = 0u; r < raysPerProbe; r += 1u) {
      let rd = uRayData[rayBase + r];
      if (rd.w < 0.0) {
        backfaces += 1u;
        continue;
      }
      let rayDir = getRotatedRayDir(uDDGI, r);
      let w = max(0.0, dot(texelDir, rayDir));
      if (w > 1e-4) {
        irrSum += rd.rgb * w;
        weightSum += w;
      }
    }

    let atlasCoord = vec2<i32>(tileOrigin + lid.xy);
    let prev = textureLoad(uPrevAtlas, atlasCoord, 0).rgb;
    let reset = uDDGI.screenRes_extra.w != 0u;

    var newIrr = vec3<f32>(0.0);
    if (weightSum > 1e-4) {
      newIrr = irrSum / weightSum;
    }

    // Perceptual gamma encoding prevents color shifts during temporal blending
    let encodedNew = pow(max(newIrr, vec3<f32>(0.0)), vec3<f32>(1.0 / DDGI_GAMMA));

    var hyst = uDDGI.gridOrigin_hysteresis.w;
    if (reset) {
      hyst = 0.0;
    } else if (f32(backfaces) > f32(raysPerProbe) * 0.35 && weightSum < 0.1) {
      // Probe mostly inside geometry: keep previous value rather than flashing black
      hyst = 0.99;
    } else {
      // Adaptive hysteresis: react faster on sharp lighting changes (e.g., moving light / sun)
      let diff = max(abs(encodedNew.r - prev.r), max(abs(encodedNew.g - prev.g), abs(encodedNew.b - prev.b)));
      if (diff > 0.20) {
        hyst = max(hyst - 0.18, 0.55);
      }
    }

    let blended = mix(encodedNew, prev, hyst);
    sharedIrr[localIdx] = vec4<f32>(blended, 1.0);
  }

  workgroupBarrier();

  var finalVal = sharedIrr[localIdx];
  if (!isInner) {
    let src = mapBorderTexel(lid.xy, IRR_INNER);
    finalVal = sharedIrr[src.y * IRR_TILE + src.x];
  }

  let outCoord = vec2<i32>(tileOrigin + lid.xy);
  textureStore(uCurrAtlas, outCoord, finalVal);
}

@compute @workgroup_size(16, 16, 1)
fn ddgiUpdateVisibility(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>
) {
  let counts = uDDGI.gridCounts_rays.xyz;
  let totalProbes = counts.x * counts.y * counts.z;
  let probeIdx = wgid.x;
  if (probeIdx >= totalProbes) { return; }

  let pCoord = probeIndexToGrid(probeIdx, counts);
  let tileOrigin = probeAtlasOrigin(pCoord, counts, VIS_TILE);
  let localIdx = lid.y * VIS_TILE + lid.x;

  let isInner = lid.x >= 1u && lid.x <= VIS_INNER && lid.y >= 1u && lid.y <= VIS_INNER;
  if (isInner) {
    let oct = ((vec2<f32>(f32(lid.x - 1u), f32(lid.y - 1u)) + 0.5) / f32(VIS_INNER)) * 2.0 - 1.0;
    let texelDir = octDecode(oct);

    let raysPerProbe = uDDGI.gridCounts_rays.w;
    let rayBase = probeIdx * raysPerProbe;
    let maxDist = uDDGI.gridSpacing_maxDist.w;

    var sumDist = 0.0;
    var sumDist2 = 0.0;
    var weightSum = 0.0;

    for (var r = 0u; r < raysPerProbe; r += 1u) {
      let rawDist = uRayData[rayBase + r].w;
      let rayDir = getRotatedRayDir(uDDGI, r);
      let d = select(min(rawDist, maxDist), 0.0, rawDist < 0.0);
      let cosA = max(0.0, dot(texelDir, rayDir));
      let w = pow(cosA, 16.0);
      if (w > 1e-5) {
        sumDist += d * w;
        sumDist2 += (d * d) * w;
        weightSum += w;
      }
    }

    let atlasCoord = vec2<i32>(tileOrigin + lid.xy);
    let prev = textureLoad(uPrevAtlas, atlasCoord, 0).rg;
    let reset = uDDGI.screenRes_extra.w != 0u;

    var newMoments = vec2<f32>(maxDist, maxDist * maxDist);
    if (weightSum > 1e-5) {
      newMoments = vec2<f32>(sumDist / weightSum, sumDist2 / weightSum);
    }

    let hyst = select(uDDGI.gridOrigin_hysteresis.w, 0.0, reset);
    let blended = mix(newMoments, prev, hyst);
    sharedVis[localIdx] = vec4<f32>(blended.x, blended.y, 0.0, 1.0);
  }

  workgroupBarrier();

  var finalVal = sharedVis[localIdx];
  if (!isInner) {
    let src = mapBorderTexel(lid.xy, VIS_INNER);
    finalVal = sharedVis[src.y * VIS_TILE + src.x];
  }

  let outCoord = vec2<i32>(tileOrigin + lid.xy);
  textureStore(uCurrAtlas, outCoord, finalVal);
}
`;

/**
 * Pass 4: Probe Relocation Compute Shader
 * Automatically pushes probes out of walls / solid meshes and records probe classification state.
 */
export const ddgiRelocateWGSL = /* wgsl */ `
${DDGI_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uDDGI                : DDGIUniforms;
@group(0) @binding(1) var<storage, read> uRayData       : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> uProbeStates : array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn ddgiRelocateProbes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let counts = uDDGI.gridCounts_rays.xyz;
  let totalProbes = counts.x * counts.y * counts.z;
  let probeIdx = gid.x;
  if (probeIdx >= totalProbes) { return; }

  let enableReloc = (uDDGI.sceneFlags.w & 2u) != 0u;
  if (!enableReloc) {
    uProbeStates[probeIdx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let spacing = uDDGI.gridSpacing_maxDist.xyz;
  let minSpacing = min(spacing.x, min(spacing.y, spacing.z));
  let minFrontDist = minSpacing * 0.22;

  let raysPerProbe = uDDGI.gridCounts_rays.w;
  let rayBase = probeIdx * raysPerProbe;

  var backfaceCount = 0u;
  var closestBackDist = 1e20;
  var closestBackDir = vec3<f32>(0.0);
  var closestFrontDist = 1e20;
  var closestFrontDir = vec3<f32>(0.0);
  var farthestFrontDist = 0.0;
  var farthestFrontDir = vec3<f32>(0.0);

  for (var r = 0u; r < raysPerProbe; r += 1u) {
    let rawDist = uRayData[rayBase + r].w;
    let rayDir = getRotatedRayDir(uDDGI, r);
    if (rawDist < 0.0) {
      backfaceCount += 1u;
      let bd = -rawDist;
      if (bd < closestBackDist) {
        closestBackDist = bd;
        closestBackDir = rayDir;
      }
    } else {
      if (rawDist < closestFrontDist) {
        closestFrontDist = rawDist;
        closestFrontDir = rayDir;
      }
      if (rawDist > farthestFrontDist) {
        farthestFrontDist = rawDist;
        farthestFrontDir = rayDir;
      }
    }
  }

  let prevState = select(uProbeStates[probeIdx], vec4<f32>(0.0), uDDGI.screenRes_extra.w != 0u);
  var offset = prevState.xyz;
  var stateFlag = 0.0;

  let maxOffset = spacing * 0.45;
  let backRatio = f32(backfaceCount) / f32(max(raysPerProbe, 1u));

  if (backRatio > 0.25) {
    // Probe is inside solid geometry -> nudge outward along closest backface direction
    let push = closestBackDir * min(closestBackDist + minFrontDist * 0.45, minSpacing * 0.35);
    let candidate = offset + push * 0.35;
    if (all(abs(candidate) <= maxOffset)) {
      offset = candidate;
    }
    stateFlag = 2.0;
  } else if (closestFrontDist < minFrontDist) {
    // Too close to a wall -> gently move toward open space
    let moveDir = select(-closestFrontDir, normalize(farthestFrontDir - closestFrontDir), dot(closestFrontDir, farthestFrontDir) <= 0.1);
    let stepLen = (minFrontDist - closestFrontDist) * 0.25;
    let candidate = offset + moveDir * stepLen;
    if (all(abs(candidate) <= maxOffset)) {
      offset = candidate;
    }
    stateFlag = 1.0;
  } else if (closestFrontDist > minFrontDist * 1.6 && length(offset) > 1e-3) {
    // Gently relax back toward grid lattice when clearly in open air
    offset *= 0.94;
    stateFlag = select(0.0, 1.0, length(offset) > minSpacing * 0.04);
  } else {
    stateFlag = select(0.0, 1.0, length(offset) > minSpacing * 0.04);
  }

  offset = clamp(offset, -maxOffset, maxOffset);
  uProbeStates[probeIdx] = vec4<f32>(offset, stateFlag);
}
`;

/**
 * Pass 5: Full-Resolution DDGI Sampling Pass
 * Reads G-Buffer Pos/Normal, evaluates trilinear + Chebyshev DDGI irradiance, writes to full-res GI buffer.
 */
export const ddgiSampleScreenWGSL = /* wgsl */ `
${DDGI_COMMON_WGSL}

@group(0) @binding(0) var<uniform> uDDGI              : DDGIUniforms;
@group(0) @binding(1) var uGPosDepth                  : texture_2d<f32>;
@group(0) @binding(2) var uGNormalRough               : texture_2d<f32>;
@group(0) @binding(3) var uSampleIrrAtlas             : texture_2d<f32>;
@group(0) @binding(4) var uSampleVisAtlas             : texture_2d<f32>;
@group(0) @binding(5) var uLinearSampler              : sampler;
@group(0) @binding(6) var<storage, read> uProbeStates : array<vec4<f32>>;
@group(0) @binding(7) var uOutputTex                  : texture_storage_2d<rgba16float, write>;

${DDGI_SAMPLE_FN_WGSL}

@compute @workgroup_size(8, 8, 1)
fn ddgiSampleScreen(@builtin(global_invocation_id) gid : vec3<u32>) {
  let res = uDDGI.screenRes_extra.xy;
  if (gid.x >= res.x || gid.y >= res.y) { return; }

  let coord = vec2<i32>(gid.xy);
  let posDepth = textureLoad(uGPosDepth, coord, 0);
  if (posDepth.w <= 0.0) {
    textureStore(uOutputTex, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let worldPos = posDepth.xyz;
  let N = normalize(textureLoad(uGNormalRough, coord, 0).xyz);
  let V = normalize(uDDGI.cameraPos_frame.xyz - worldPos);

  let irr = sampleDDGIVolume(worldPos, N, V);

  textureStore(uOutputTex, coord, vec4<f32>(irr, 1.0));
}
`;

/**
 * Pass 6: Instanced 3D Debug Probe Sphere Overlay Shader
 * Renders every probe as a depth-tested sphere displaying its Irradiance, Chebyshev Distance, or Relocation State.
 */
export const ddgiDebugProbesWGSL = /* wgsl */ `
${DDGI_COMMON_WGSL}

struct DebugUniforms {
  viewProj     : mat4x4<f32>,
  probeRadius  : f32,
  debugMode    : u32, // 0 = Irradiance, 1 = Visibility Distance, 2 = Relocation State
  exposure     : f32,
  _pad         : f32,
  swapRes      : vec4<f32>, // xy = swapchain res, zw = gbuffer res
};

@group(0) @binding(0) var<uniform> uDDGI              : DDGIUniforms;
@group(0) @binding(1) var<uniform> uDebug             : DebugUniforms;
@group(0) @binding(2) var<storage, read> uProbeStates : array<vec4<f32>>;
@group(0) @binding(3) var uIrrAtlas                   : texture_2d<f32>;
@group(0) @binding(4) var uVisAtlas                   : texture_2d<f32>;
@group(0) @binding(5) var uLinearSampler              : sampler;
@group(0) @binding(6) var uGPosDepth                  : texture_2d<f32>;

struct VSIn {
  @location(0) localPos : vec3<f32>,
  @builtin(instance_index) probeIdx : u32,
};

struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) sphereNormal  : vec3<f32>,
  @location(1) worldPos      : vec3<f32>,
  @location(2) @interpolate(flat) probeIdx : u32,
  @location(3) @interpolate(flat) stateFlag : f32,
};

@vertex
fn vs_main(v : VSIn) -> VSOut {
  let counts = uDDGI.gridCounts_rays.xyz;
  let pCoord = probeIndexToGrid(v.probeIdx, counts);
  let pState = uProbeStates[v.probeIdx];
  let probePos = uDDGI.gridOrigin_hysteresis.xyz + vec3<f32>(pCoord) * uDDGI.gridSpacing_maxDist.xyz + pState.xyz;

  // Shrink probes stuck deep inside walls slightly so active probes stand out clearly
  let radiusScale = select(1.0, 0.55, pState.w > 1.5);
  let worldPos = probePos + v.localPos * (uDebug.probeRadius * radiusScale);

  var out : VSOut;
  out.clipPos = uDebug.viewProj * vec4<f32>(worldPos, 1.0);
  out.sphereNormal = normalize(v.localPos);
  out.worldPos = worldPos;
  out.probeIdx = v.probeIdx;
  out.stateFlag = pState.w;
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
  // Depth test against scene G-Buffer linear distance (safe at any renderScale!)
  let uv = in.clipPos.xy / max(uDebug.swapRes.xy, vec2<f32>(1.0));
  let gRes = vec2<i32>(uDebug.swapRes.zw);
  let gCoord = clamp(vec2<i32>(floor(uv * uDebug.swapRes.zw)), vec2<i32>(0), gRes - vec2<i32>(1));
  let sceneDist = textureLoad(uGPosDepth, gCoord, 0).w;
  let fragDist = length(in.worldPos - uDDGI.cameraPos_frame.xyz);
  if (sceneDist > 0.0 && fragDist > sceneDist) {
    discard;
  }

  let N = normalize(in.sphereNormal);
  let counts = uDDGI.gridCounts_rays.xyz;
  let pCoord = probeIndexToGrid(in.probeIdx, counts);

  if (uDebug.debugMode == 2u) {
    // Relocation / classification state visualization
    var col = vec3<f32>(0.15, 0.85, 0.55); // Green: normal open-air probe
    if (in.stateFlag > 1.5) {
      col = vec3<f32>(0.95, 0.22, 0.22);   // Red: inside solid geometry
    } else if (in.stateFlag > 0.5) {
      col = vec3<f32>(0.98, 0.72, 0.14);   // Amber: relocated away from wall
    }
    let shade = 0.45 + 0.55 * max(dot(N, normalize(vec3<f32>(0.4, 0.8, 0.5))), 0.0);
    return vec4<f32>(col * shade, 1.0);
  }

  if (uDebug.debugMode == 1u) {
    // Chebyshev mean distance visualization
    let visUv = probeOctAtlasUV(pCoord, counts, N, VIS_INNER, VIS_TILE);
    let moments = textureSampleLevel(uVisAtlas, uLinearSampler, visUv, 0.0).rg;
    let normD = clamp(moments.x / max(uDDGI.gridSpacing_maxDist.w, 1e-4), 0.0, 1.0);
    let col = mix(vec3<f32>(0.08, 0.18, 0.45), vec3<f32>(0.35, 0.95, 0.95), normD);
    return vec4<f32>(col, 1.0);
  }

  // Default: Irradiance visualization (decoded from perceptual gamma atlas)
  let irrUv = probeOctAtlasUV(pCoord, counts, N, IRR_INNER, IRR_TILE);
  let encoded = max(textureSampleLevel(uIrrAtlas, uLinearSampler, irrUv, 0.0).rgb, vec3<f32>(0.0));
  let irr = pow(encoded, vec3<f32>(DDGI_GAMMA));
  let mapped = acesFilm(irr * uDebug.exposure);
  let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
`;
