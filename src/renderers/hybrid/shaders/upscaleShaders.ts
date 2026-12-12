/**
 * WebGPU Real-Time Super Resolution & Sharpening Shaders
 * Implements two distinct upscaling algorithms + shared RCAS sharpening & presentation:
 *   1. FSR 1.0 EASU (Edge-Adaptive Spatial Upsampling) — 12-tap anisotropic Lanczos2 spatial upscaler
 *   2. TSR (Temporal Super Resolution, DLSS/FSR2-style) — Halton jitter accumulation into full-res history
 *      with Closest-Depth Velocity Dilation, 5-tap Catmull-Rom Bicubic history fetch, and YCoCg Variance Clipping
 *   3. RCAS (Robust Contrast-Adaptive Sharpening) + Final Presentation Render Pass (also supports Bilinear / Native)
 */

// ============================================================================
// PASS 5A-1: AMD FSR 1.0 — EASU (Edge-Adaptive Spatial Upsampling) Compute
// ============================================================================
export const fsrEasuComputeWGSL = /* wgsl */ `
struct EasuUniforms {
  resInfo : vec4<u32>, // xy = inputRes (low), zw = outputRes (full canvas)
};

@group(0) @binding(0) var<uniform> uEasu : EasuUniforms;
@group(0) @binding(1) var uInputTex      : texture_2d<f32>;
@group(0) @binding(2) var uOutputTex     : texture_storage_2d<rgba16float, write>;

fn easuLuma(c : vec3<f32>) -> f32 {
  return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

fn loadClamped(p : vec2<i32>, maxCoord : vec2<i32>) -> vec3<f32> {
  return textureLoad(uInputTex, clamp(p, vec2<i32>(0), maxCoord), 0).rgb;
}

fn easuSet(
  dir : ptr<function, vec2<f32>>,
  len : ptr<function, f32>,
  w : f32,
  lA : f32, lB : f32, lC : f32, lD : f32, lE : f32
) {
  let dc = lD - lC;
  let cb = lC - lB;
  let lenX = max(abs(dc), abs(cb));
  let invLenX = select(0.0, 1.0 / lenX, lenX > 1e-5);
  let dirX = lD - lB;
  (*dir).x += dirX * w;
  let lx = clamp(abs(dirX) * invLenX, 0.0, 1.0);
  let lx2 = lx * lx;

  let ec = lE - lC;
  let ca = lC - lA;
  let lenY = max(abs(ec), abs(ca));
  let invLenY = select(0.0, 1.0 / lenY, lenY > 1e-5);
  let dirY = lE - lA;
  (*dir).y += dirY * w;
  let ly = clamp(abs(dirY) * invLenY, 0.0, 1.0);
  let ly2 = ly * ly;

  *len += (lx2 + ly2) * 0.5 * w;
}

fn easuTap(
  aC : ptr<function, vec3<f32>>,
  aW : ptr<function, f32>,
  off : vec2<f32>,
  dir : vec2<f32>,
  len2 : vec2<f32>,
  lob : f32,
  clp : f32,
  c : vec3<f32>
) {
  let v = vec2<f32>(
    off.x * dir.x + off.y * dir.y,
    -off.x * dir.y + off.y * dir.x
  );
  let d2 = min(dot(v * len2, v * len2), clp);
  var wB = 0.4 * d2 - 1.0;
  var wA = lob * d2 - 1.0;
  wB *= wB;
  wA *= wA;
  wB = 1.5625 * wB - 0.5625;
  let w = wB * wA;
  *aC += c * w;
  *aW += w;
}

@compute @workgroup_size(8, 8, 1)
fn fsrEasu(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outRes = uEasu.resInfo.zw;
  if (gid.x >= outRes.x || gid.y >= outRes.y) { return; }

  let inRes = uEasu.resInfo.xy;
  let maxCoord = vec2<i32>(inRes) - vec2<i32>(1);

  if (inRes.x == outRes.x && inRes.y == outRes.y) {
    let col = loadClamped(vec2<i32>(gid.xy), maxCoord);
    textureStore(uOutputTex, vec2<i32>(gid.xy), vec4<f32>(col, 1.0));
    return;
  }

  let pp = (vec2<f32>(gid.xy) + 0.5) * (vec2<f32>(inRes) / vec2<f32>(outRes)) - vec2<f32>(0.5);
  let fp = floor(pp);
  let f = pp - fp;
  let p = vec2<i32>(fp);

  let b = loadClamped(p + vec2<i32>( 0, -1), maxCoord);
  let c = loadClamped(p + vec2<i32>( 1, -1), maxCoord);
  let e = loadClamped(p + vec2<i32>(-1,  0), maxCoord);
  let fC = loadClamped(p + vec2<i32>( 0,  0), maxCoord);
  let g = loadClamped(p + vec2<i32>( 1,  0), maxCoord);
  let h = loadClamped(p + vec2<i32>( 2,  0), maxCoord);
  let iC = loadClamped(p + vec2<i32>(-1,  1), maxCoord);
  let j = loadClamped(p + vec2<i32>( 0,  1), maxCoord);
  let k = loadClamped(p + vec2<i32>( 1,  1), maxCoord);
  let l = loadClamped(p + vec2<i32>( 2,  1), maxCoord);
  let n = loadClamped(p + vec2<i32>( 0,  2), maxCoord);
  let o = loadClamped(p + vec2<i32>( 1,  2), maxCoord);

  let lb = easuLuma(b); let lc = easuLuma(c);
  let le = easuLuma(e); let lf = easuLuma(fC); let lg = easuLuma(g); let lh = easuLuma(h);
  let li = easuLuma(iC); let lj = easuLuma(j); let lk = easuLuma(k); let ll = easuLuma(l);
  let ln = easuLuma(n); let lo = easuLuma(o);

  var dir = vec2<f32>(0.0);
  var len = 0.0;
  easuSet(&dir, &len, (1.0 - f.x) * (1.0 - f.y), lb, le, lf, lg, lj);
  easuSet(&dir, &len, f.x * (1.0 - f.y),         lc, lf, lg, lh, lk);
  easuSet(&dir, &len, (1.0 - f.x) * f.y,         lf, li, lj, lk, ln);
  easuSet(&dir, &len, f.x * f.y,                 lg, lj, lk, ll, lo);

  let dir2 = dot(dir, dir);
  if (dir2 < 1e-6) {
    dir = vec2<f32>(1.0, 0.0);
  } else {
    dir *= inverseSqrt(dir2);
  }

  len = len * 0.5;
  len *= len;

  let stretch = 1.0 / max(abs(dir.x), abs(dir.y));
  let len2 = vec2<f32>(
    1.0 + (stretch - 1.0) * len,
    1.0 - 0.5 * len
  );
  let lob = 0.5 - 0.29 * len;
  let clp = 1.0 / lob;

  let min4 = min(min(fC, g), min(j, k));
  let max4 = max(max(fC, g), max(j, k));

  var aC = vec3<f32>(0.0);
  var aW = 0.0;
  easuTap(&aC, &aW, vec2<f32>( 0.0, -1.0) - f, dir, len2, lob, clp, b);
  easuTap(&aC, &aW, vec2<f32>( 1.0, -1.0) - f, dir, len2, lob, clp, c);
  easuTap(&aC, &aW, vec2<f32>(-1.0,  0.0) - f, dir, len2, lob, clp, e);
  easuTap(&aC, &aW, vec2<f32>( 0.0,  0.0) - f, dir, len2, lob, clp, fC);
  easuTap(&aC, &aW, vec2<f32>( 1.0,  0.0) - f, dir, len2, lob, clp, g);
  easuTap(&aC, &aW, vec2<f32>( 2.0,  0.0) - f, dir, len2, lob, clp, h);
  easuTap(&aC, &aW, vec2<f32>(-1.0,  1.0) - f, dir, len2, lob, clp, iC);
  easuTap(&aC, &aW, vec2<f32>( 0.0,  1.0) - f, dir, len2, lob, clp, j);
  easuTap(&aC, &aW, vec2<f32>( 1.0,  1.0) - f, dir, len2, lob, clp, k);
  easuTap(&aC, &aW, vec2<f32>( 2.0,  1.0) - f, dir, len2, lob, clp, l);
  easuTap(&aC, &aW, vec2<f32>( 0.0,  2.0) - f, dir, len2, lob, clp, n);
  easuTap(&aC, &aW, vec2<f32>( 1.0,  2.0) - f, dir, len2, lob, clp, o);

  let result = clamp(aC / max(aW, 1e-5), min4, max4);
  textureStore(uOutputTex, vec2<i32>(gid.xy), vec4<f32>(result, 1.0));
}
`;

// ============================================================================
// PASS 5A-2: TSR — Temporal Super Resolution Compute (DLSS / FSR 2 Style)
// ============================================================================
export const tsrResolveComputeWGSL = /* wgsl */ `
struct TSRUniforms {
  prevUnjitteredVP : mat4x4<f32>,
  currInvProj      : mat4x4<f32>,
  currCamWorld     : mat4x4<f32>,
  resInfo          : vec4<u32>, // xy = lowRes, zw = fullRes (canvas)
  jitter_flags     : vec4<f32>, // xy = jitterLowPixels [-0.5..0.5], z = resetHistory (0/1), w = cameraMoving (0/1)
};

@group(0) @binding(0) var<uniform> uTsr     : TSRUniforms;
@group(0) @binding(1) var uLowColorTex      : texture_2d<f32>;
@group(0) @binding(2) var uLowPosDepthTex   : texture_2d<f32>;
@group(0) @binding(3) var uPrevHistoryTex   : texture_2d<f32>;
@group(0) @binding(4) var uLinearSampler    : sampler;
@group(0) @binding(5) var uOutHistoryTex    : texture_storage_2d<rgba16float, write>;

fn rgbToYCoCg(c : vec3<f32>) -> vec3<f32> {
  let y  =  0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
  let co =  0.5  * c.r - 0.5 * c.b;
  let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
  return vec3<f32>(y, co, cg);
}

fn yCoCgToRgb(ycc : vec3<f32>) -> vec3<f32> {
  let tmp = ycc.x - ycc.z;
  let r = tmp + ycc.y;
  let g = ycc.x + ycc.z;
  let b = tmp - ycc.y;
  return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn sampleHistoryCatmullRom(uv : vec2<f32>, texSize : vec2<f32>) -> vec3<f32> {
  let samplePos = uv * texSize;
  let texPos1 = floor(samplePos - 0.5) + 0.5;
  let f = samplePos - texPos1;

  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);

  let w12 = w1 + w2;
  let offset12 = w2 / max(w12, vec2<f32>(1e-5));

  let invSize = 1.0 / texSize;
  let tc0  = (texPos1 - 1.0) * invSize;
  let tc3  = (texPos1 + 2.0) * invSize;
  let tc12 = (texPos1 + offset12) * invSize;

  var result = vec3<f32>(0.0);
  let wA = w12.x * w0.y;
  let wB = w0.x * w12.y;
  let wC = w12.x * w12.y;
  let wD = w3.x * w12.y;
  let wE = w12.x * w3.y;

  result += textureSampleLevel(uPrevHistoryTex, uLinearSampler, vec2<f32>(tc12.x, tc0.y),  0.0).rgb * wA;
  result += textureSampleLevel(uPrevHistoryTex, uLinearSampler, vec2<f32>(tc0.x,  tc12.y), 0.0).rgb * wB;
  result += textureSampleLevel(uPrevHistoryTex, uLinearSampler, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * wC;
  result += textureSampleLevel(uPrevHistoryTex, uLinearSampler, vec2<f32>(tc3.x,  tc12.y), 0.0).rgb * wD;
  result += textureSampleLevel(uPrevHistoryTex, uLinearSampler, vec2<f32>(tc12.x, tc3.y),  0.0).rgb * wE;
  let wSum = wA + wB + wC + wD + wE;

  return max(result / max(wSum, 1e-5), vec3<f32>(0.0));
}

fn clipToAABB(hist : vec3<f32>, aabbMin : vec3<f32>, aabbMax : vec3<f32>) -> vec3<f32> {
  let center = 0.5 * (aabbMax + aabbMin);
  let extents = max(0.5 * (aabbMax - aabbMin), vec3<f32>(1e-4));
  let offset = hist - center;
  let vUnit = offset / extents;
  let absUnit = abs(vUnit);
  let maxComp = max(absUnit.x, max(absUnit.y, absUnit.z));
  if (maxComp > 1.0) {
    return center + offset / maxComp;
  }
  return hist;
}

@compute @workgroup_size(8, 8, 1)
fn tsrResolve(@builtin(global_invocation_id) gid : vec3<u32>) {
  let fullRes = uTsr.resInfo.zw;
  if (gid.x >= fullRes.x || gid.y >= fullRes.y) { return; }

  let lowRes = uTsr.resInfo.xy;
  let fullResF = vec2<f32>(fullRes);
  let lowResF = vec2<f32>(lowRes);
  let lowMax = vec2<i32>(lowRes) - vec2<i32>(1);
  let isNativeTaa = (lowRes.x == fullRes.x) && (lowRes.y == fullRes.y);

  let fullUv = (vec2<f32>(gid.xy) + 0.5) / fullResF;
  let lowPosF = fullUv * lowResF - vec2<f32>(0.5);
  let lowBase = vec2<i32>(round(lowPosF));

  let jitterLow = uTsr.jitter_flags.xy;
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var minYcc = vec3<f32>(1e9);
  var maxYcc = vec3<f32>(-1e9);
  var minCross = vec3<f32>(1e9);
  var maxCross = vec3<f32>(-1e9);

  var currFiltered = vec3<f32>(0.0);
  var currWSum = 0.0;
  var closestDist = 1e20;
  var closestWorldPos = vec3<f32>(0.0);
  var hasClosestGeo = false;
  var minSampleDist2 = 1e9;
  var nearestSampleCol = vec3<f32>(0.0);

  // Jitter sign derivation:
  // Projection shift (+2*jx/W, -2*jy/H) shifts vertex from unjittered u to screen pixel q = u + jitter.
  // Therefore texel q actually sampled the scene at unjittered coordinate (q - jitterLow)!
  let kernelSharpness = select(3.6, 4.2, isNativeTaa);

  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      let q = clamp(lowBase + vec2<i32>(dx, dy), vec2<i32>(0), lowMax);
      let col = textureLoad(uLowColorTex, q, 0).rgb;
      let ycc = rgbToYCoCg(col);

      m1 += ycc;
      m2 += ycc * ycc;
      minYcc = min(minYcc, ycc);
      maxYcc = max(maxYcc, ycc);
      if (abs(dx) + abs(dy) <= 1) {
        minCross = min(minCross, ycc);
        maxCross = max(maxCross, ycc);
      }

      let sampleCenter = vec2<f32>(q) - jitterLow;
      let d = sampleCenter - lowPosF;
      let d2 = dot(d, d);
      if (d2 < minSampleDist2) {
        minSampleDist2 = d2;
        nearestSampleCol = col;
      }

      let w = exp(-kernelSharpness * d2);
      currFiltered += col * w;
      currWSum += w;

      let pd = textureLoad(uLowPosDepthTex, q, 0);
      if (pd.w > 0.0 && pd.w < closestDist) {
        closestDist = pd.w;
        closestWorldPos = pd.xyz;
        hasClosestGeo = true;
      }
    }
  }

  let currColor = currFiltered / max(currWSum, 1e-5);

  if (uTsr.jitter_flags.z > 0.5) {
    textureStore(uOutHistoryTex, vec2<i32>(gid.xy), vec4<f32>(currColor, 1.0));
    return;
  }

  let camMoving = uTsr.jitter_flags.w > 0.5;
  var prevUv = fullUv;
  var inBounds = true;

  if (camMoving) {
    if (hasClosestGeo) {
      let prevClip = uTsr.prevUnjitteredVP * vec4<f32>(closestWorldPos, 1.0);
      if (prevClip.w > 0.0) {
        let prevNdc = prevClip.xy / prevClip.w;
        prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      } else {
        inBounds = false;
      }
    } else {
      let ndc = vec2<f32>(fullUv.x * 2.0 - 1.0, 1.0 - fullUv.y * 2.0);
      let camOrigin = (uTsr.currCamWorld * vec4<f32>(0.0, 0.0, 0.0, 1.0)).xyz;
      var rayTarget = uTsr.currInvProj * vec4<f32>(ndc, 0.5, 1.0);
      rayTarget /= rayTarget.w;
      let rayDir = normalize((uTsr.currCamWorld * rayTarget).xyz - camOrigin);
      let farPt = camOrigin + rayDir * 5000.0;
      let prevClip = uTsr.prevUnjitteredVP * vec4<f32>(farPt, 1.0);
      if (prevClip.w > 0.0) {
        let prevNdc = prevClip.xy / prevClip.w;
        prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      } else {
        inBounds = false;
      }
    }
    inBounds = inBounds && prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0;
  }

  if (!inBounds) {
    textureStore(uOutHistoryTex, vec2<i32>(gid.xy), vec4<f32>(currColor, 1.0));
    return;
  }

  var histColor : vec3<f32>;
  if (!camMoving) {
    histColor = textureLoad(uPrevHistoryTex, vec2<i32>(gid.xy), 0).rgb;
  } else {
    histColor = sampleHistoryCatmullRom(prevUv, fullResF);
  }

  // Karis / Playdead rounded AABB (blend of 3x3 box and 5-tap cross) + variance clamp
  let roundMin = 0.5 * (minYcc + minCross);
  let roundMax = 0.5 * (maxYcc + maxCross);
  let mean = m1 / 9.0;
  let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
  let sigma = sqrt(variance);

  // Relax clipping slightly when stationary so 16-frame Halton subpixel edges converge smoothly without stair-stepping
  let gamma = select(1.85, 1.15, camMoving);
  let boxMin = select(min(roundMin, mean - sigma * gamma), max(roundMin, mean - sigma * gamma), camMoving);
  let boxMax = select(max(roundMax, mean + sigma * gamma), min(roundMax, mean + sigma * gamma), camMoving);

  let histYcc = rgbToYCoCg(histColor);
  let clippedHist = yCoCgToRgb(clipToAABB(histYcc, boxMin, boxMax));

  let scaleRatio = clamp(lowResF.x / max(fullResF.x, 1.0), 0.25, 1.0);
  // Proximity-gated subpixel splatting: strong weight only when this frame's jittered sample lands near this output pixel
  let proxWeight = exp(-5.0 * minSampleDist2);

  var alpha : f32;
  var sampleInput : vec3<f32>;
  if (isNativeTaa) {
    // 1:1 Native TAA / DLAA: blend jittered sample steadily into history for silky-smooth edges & zero shimmer
    let baseA = select(0.06, 0.14, camMoving);
    let maxA = select(0.11, 0.26, camMoving);
    alpha = mix(baseA, maxA, proxWeight);
    sampleInput = select(mix(currColor, nearestSampleCol, 0.35), currColor, camMoving);
  } else {
    // TSR Super Resolution: update sharply when a low-res sample lands right on this high-res pixel;
    // keep very small alpha when far so unhit high-res pixels preserve previously accumulated subpixel detail!
    let baseA = select(0.015, 0.12, camMoving);
    let maxA = select(0.14, 0.32, camMoving);
    alpha = clamp(mix(baseA * scaleRatio, maxA, proxWeight), 0.015, 0.38);
    sampleInput = select(mix(currColor, nearestSampleCol, 0.55 * proxWeight), currColor, camMoving);
  }

  let resolved = mix(clippedHist, sampleInput, alpha);
  textureStore(uOutHistoryTex, vec2<i32>(gid.xy), vec4<f32>(resolved, 1.0));
}
`;

// ============================================================================
// PASS 5B: RCAS (Robust Contrast-Adaptive Sharpening) + Final Presentation Pass
// ============================================================================
export const presentRcasWGSL = /* wgsl */ `
struct PresentUniforms {
  params : vec4<f32>, // x = enableRcas (0/1), y = rcasSharpness [0..1], z = unused, w = unused
};

@group(0) @binding(0) var<uniform> uPres : PresentUniforms;
@group(0) @binding(1) var uFinalTex      : texture_2d<f32>;
@group(0) @binding(2) var uLinearSampler : sampler;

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

fn rcasLuma(c : vec3<f32>) -> f32 {
  return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  if (uPres.params.x < 0.5) {
    let col = textureSampleLevel(uFinalTex, uLinearSampler, in.uv, 0.0).rgb;
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  let dims = vec2<i32>(textureDimensions(uFinalTex));
  let maxC = dims - vec2<i32>(1);
  let p = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), maxC);

  let e = textureLoad(uFinalTex, p, 0).rgb;
  let b = textureLoad(uFinalTex, clamp(p + vec2<i32>( 0, -1), vec2<i32>(0), maxC), 0).rgb;
  let d = textureLoad(uFinalTex, clamp(p + vec2<i32>(-1,  0), vec2<i32>(0), maxC), 0).rgb;
  let f = textureLoad(uFinalTex, clamp(p + vec2<i32>( 1,  0), vec2<i32>(0), maxC), 0).rgb;
  let h = textureLoad(uFinalTex, clamp(p + vec2<i32>( 0,  1), vec2<i32>(0), maxC), 0).rgb;

  let bL = rcasLuma(b);
  let dL = rcasLuma(d);
  let eL = rcasLuma(e);
  let fL = rcasLuma(f);
  let hL = rcasLuma(h);

  var nz = 0.25 * (bL + dL + fL + hL) - eL;
  let rangeL = max(max(max(bL, dL), max(fL, hL)), eL) - min(min(min(bL, dL), min(fL, hL)), eL);
  nz = clamp(abs(nz) / max(rangeL, 1e-4), 0.0, 1.0);
  nz = -0.5 * nz + 1.0;

  let mn4 = min(min(b, d), min(f, h));
  let mx4 = max(max(b, d), max(f, h));

  let hitMin = mn4 / max(4.0 * mx4, vec3<f32>(1e-4));
  let hitMax = (vec3<f32>(1.0) - mx4) / min(4.0 * mn4 - vec3<f32>(4.0), vec3<f32>(-1e-4));
  let lobeRGB = max(-hitMin, hitMax);
  let lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0));

  let sharpness = clamp(uPres.params.y, 0.0, 1.0);
  let w = lobe * sharpness * nz;
  let rcpW = 1.0 / (4.0 * w + 1.0);

  let sharp = clamp((w * (b + d + f + h) + e) * rcpW, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(sharp, 1.0);
}
`;

// ============================================================================
// PASS 5C: FXAA 3.11 High Quality Compute Shader (Perceptual sRGB Space)
// ============================================================================
export const fxaaComputeWGSL = /* wgsl */ `
@group(0) @binding(0) var uInputTex      : texture_2d<f32>;
@group(0) @binding(1) var uLinearSampler : sampler;
@group(0) @binding(2) var uOutputTex     : texture_storage_2d<rgba16float, write>;

fn fxaaLuma(rgb : vec3<f32>) -> f32 {
  return dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
}

@compute @workgroup_size(8, 8, 1)
fn fxaaMain(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(uInputTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let dimsF = vec2<f32>(dims);
  let rcpFrame = 1.0 / dimsF;
  let uv = (vec2<f32>(gid.xy) + 0.5) * rcpFrame;
  let p = vec2<i32>(gid.xy);
  let maxC = vec2<i32>(dims) - vec2<i32>(1);

  let rgbM = textureLoad(uInputTex, p, 0).rgb;
  let lumaM = fxaaLuma(rgbM);
  let lumaN = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>( 0, -1), vec2<i32>(0), maxC), 0).rgb);
  let lumaS = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>( 0,  1), vec2<i32>(0), maxC), 0).rgb);
  let lumaW = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>(-1,  0), vec2<i32>(0), maxC), 0).rgb);
  let lumaE = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>( 1,  0), vec2<i32>(0), maxC), 0).rgb);

  let rangeMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
  let rangeMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
  let range = rangeMax - rangeMin;

  // FXAA 3.11 quality thresholds
  if (range < max(0.0312, rangeMax * 0.125)) {
    textureStore(uOutputTex, p, vec4<f32>(rgbM, 1.0));
    return;
  }

  let lumaNW = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>(-1, -1), vec2<i32>(0), maxC), 0).rgb);
  let lumaNE = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>( 1, -1), vec2<i32>(0), maxC), 0).rgb);
  let lumaSW = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>(-1,  1), vec2<i32>(0), maxC), 0).rgb);
  let lumaSE = fxaaLuma(textureLoad(uInputTex, clamp(p + vec2<i32>( 1,  1), vec2<i32>(0), maxC), 0).rgb);

  let lumaNS = lumaN + lumaS;
  let lumaWE = lumaW + lumaE;
  let lumaNWSW = lumaNW + lumaSW;
  let lumaNENE = lumaNE + lumaSE;
  let lumaNWNE = lumaNW + lumaNE;
  let lumaSWSE = lumaSW + lumaSE;

  // Subpixel aliasing factor
  let subpixAvg = (2.0 * (lumaNS + lumaWE) + lumaNWSW + lumaNENE) * (1.0 / 12.0);
  let subpixClamped = clamp(abs(subpixAvg - lumaM) / range, 0.0, 1.0);
  let subpixSmooth = (-2.0 * subpixClamped + 3.0) * subpixClamped * subpixClamped;
  let subpixBlend = subpixSmooth * subpixSmooth * 0.75;

  // Horizontal vs vertical edge orientation
  let edgeH = abs(-2.0 * lumaW + lumaNWSW) + abs(-2.0 * lumaM + lumaNS) * 2.0 + abs(-2.0 * lumaE + lumaNENE);
  let edgeV = abs(-2.0 * lumaN + lumaNWNE) + abs(-2.0 * lumaM + lumaWE) * 2.0 + abs(-2.0 * lumaS + lumaSWSE);
  let isHorz = edgeH >= edgeV;

  let luma1 = select(lumaW, lumaN, isHorz);
  let luma2 = select(lumaE, lumaS, isHorz);
  let grad1 = abs(luma1 - lumaM);
  let grad2 = abs(luma2 - lumaM);
  let is1Steepest = grad1 >= grad2;
  let gradScaled = 0.25 * max(grad1, grad2);

  var stepLen = select(rcpFrame.x, rcpFrame.y, isHorz);
  var lumaLocalAvg : f32;
  if (is1Steepest) {
    stepLen = -stepLen;
    lumaLocalAvg = 0.5 * (luma1 + lumaM);
  } else {
    lumaLocalAvg = 0.5 * (luma2 + lumaM);
  }

  var currUv = uv;
  if (isHorz) {
    currUv.y += stepLen * 0.5;
  } else {
    currUv.x += stepLen * 0.5;
  }

  let off = select(vec2<f32>(0.0, rcpFrame.y), vec2<f32>(rcpFrame.x, 0.0), isHorz);
  var uv1 = currUv - off;
  var uv2 = currUv + off;

  var lumaEnd1 = fxaaLuma(textureSampleLevel(uInputTex, uLinearSampler, uv1, 0.0).rgb) - lumaLocalAvg;
  var lumaEnd2 = fxaaLuma(textureSampleLevel(uInputTex, uLinearSampler, uv2, 0.0).rgb) - lumaLocalAvg;
  var reached1 = abs(lumaEnd1) >= gradScaled;
  var reached2 = abs(lumaEnd2) >= gradScaled;

  let steps = array<f32, 10>(1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
  for (var i = 0; i < 10; i += 1) {
    if (reached1 && reached2) { break; }
    let s = steps[i];
    if (!reached1) {
      uv1 -= off * s;
      lumaEnd1 = fxaaLuma(textureSampleLevel(uInputTex, uLinearSampler, uv1, 0.0).rgb) - lumaLocalAvg;
      reached1 = abs(lumaEnd1) >= gradScaled;
    }
    if (!reached2) {
      uv2 += off * s;
      lumaEnd2 = fxaaLuma(textureSampleLevel(uInputTex, uLinearSampler, uv2, 0.0).rgb) - lumaLocalAvg;
      reached2 = abs(lumaEnd2) >= gradScaled;
    }
  }

  let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, isHorz);
  let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, isHorz);
  let isDir1 = dist1 < dist2;
  let distMin = min(dist1, dist2);
  let edgeThickness = max(dist1 + dist2, 1e-6);

  let isLumaCenterSmaller = lumaM < lumaLocalAvg;
  let correctVar = (select(lumaEnd2, lumaEnd1, isDir1) < 0.0) != isLumaCenterSmaller;
  let pixelOff = -distMin / edgeThickness + 0.5;
  let finalOffset = max(select(0.0, pixelOff, correctVar), subpixBlend);

  var finalUv = uv;
  if (isHorz) {
    finalUv.y += finalOffset * stepLen;
  } else {
    finalUv.x += finalOffset * stepLen;
  }

  let finalCol = textureSampleLevel(uInputTex, uLinearSampler, finalUv, 0.0).rgb;
  textureStore(uOutputTex, p, vec4<f32>(finalCol, 1.0));
}
`;

// ============================================================================
// PASS 5D: SMAA 1x (3-Pass Subpixel Morphological Anti-Aliasing)
//   Pass 5D-1: Color Edge Detection with Local Contrast Adaptation
//   Pass 5D-2: Directional Edge-Length Search + Exact Analytical Trapezoid Area
//   Pass 5D-3: Neighborhood Blending
// ============================================================================
export const smaaEdgeDetectWGSL = /* wgsl */ `
@group(0) @binding(0) var uColorTex  : texture_2d<f32>;
@group(0) @binding(1) var uEdgesTex  : texture_storage_2d<rgba16float, write>;

fn maxComp3(v : vec3<f32>) -> f32 {
  return max(v.r, max(v.g, v.b));
}

@compute @workgroup_size(8, 8, 1)
fn smaaEdgeDetect(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(uColorTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let p = vec2<i32>(gid.xy);
  let maxC = vec2<i32>(dims) - vec2<i32>(1);

  let c  = textureLoad(uColorTex, p, 0).rgb;
  let cL = textureLoad(uColorTex, clamp(p + vec2<i32>(-1,  0), vec2<i32>(0), maxC), 0).rgb;
  let cT = textureLoad(uColorTex, clamp(p + vec2<i32>( 0, -1), vec2<i32>(0), maxC), 0).rgb;

  let dL = maxComp3(abs(c - cL));
  let dT = maxComp3(abs(c - cT));

  // SMAA High quality threshold (0.065 balances clean architectural edges without over-blurring textures)
  let threshold = 0.065;
  var eL = select(0.0, 1.0, dL >= threshold);
  var eT = select(0.0, 1.0, dT >= threshold);

  if (eL + eT > 0.0) {
    let cR  = textureLoad(uColorTex, clamp(p + vec2<i32>( 1,  0), vec2<i32>(0), maxC), 0).rgb;
    let cB  = textureLoad(uColorTex, clamp(p + vec2<i32>( 0,  1), vec2<i32>(0), maxC), 0).rgb;
    let cL2 = textureLoad(uColorTex, clamp(p + vec2<i32>(-2,  0), vec2<i32>(0), maxC), 0).rgb;
    let cT2 = textureLoad(uColorTex, clamp(p + vec2<i32>( 0, -2), vec2<i32>(0), maxC), 0).rgb;

    let dR  = maxComp3(abs(c - cR));
    let dB  = maxComp3(abs(c - cB));
    let dL2 = maxComp3(abs(cL - cL2));
    let dT2 = maxComp3(abs(cT - cT2));

    let maxDelta = max(max(max(dL, dT), max(dR, dB)), max(dL2, dT2));
    // Local contrast adaptation: discard weak edges next to much stronger edges
    if (dL < 0.5 * maxDelta) { eL = 0.0; }
    if (dT < 0.5 * maxDelta) { eT = 0.0; }
  }

  textureStore(uEdgesTex, p, vec4<f32>(eL, eT, 0.0, 0.0));
}
`;

export const smaaBlendWeightWGSL = /* wgsl */ `
@group(0) @binding(0) var uEdgesTex   : texture_2d<f32>;
@group(0) @binding(1) var uWeightsTex : texture_storage_2d<rgba16float, write>;

fn loadEdge(p : vec2<i32>, maxC : vec2<i32>) -> vec2<f32> {
  if (p.x < 0 || p.y < 0 || p.x > maxC.x || p.y > maxC.y) {
    return vec2<f32>(0.0);
  }
  return textureLoad(uEdgesTex, p, 0).rg;
}

// Exact integral of max(0, linear(x)) over x in [0, 1] where linear(0)=a, linear(1)=b
fn positiveTrapezoidArea(a : f32, b : f32) -> f32 {
  if (a <= 0.0 && b <= 0.0) { return 0.0; }
  if (a >= 0.0 && b >= 0.0) { return 0.5 * (a + b); }
  let posVal = max(a, b);
  return 0.5 * (posVal * posVal) / max(abs(a) + abs(b), 1e-5);
}

// Exact Jimenez SMAA orthogonal area for an edge segment of length L = d1 + d2 + 1
// Returns (areaPos, areaNeg) where:
//   areaPos -> pixel on positive side of edge blends negative neighbor
//   areaNeg -> pixel on negative side of edge blends positive neighbor
fn evalSmaaArea(d1 : f32, d2 : f32, yL : f32, yR : f32) -> vec2<f32> {
  let L = d1 + d2 + 1.0;
  if (L <= 0.5 || (abs(yL) < 1e-4 && abs(yR) < 1e-4)) {
    return vec2<f32>(0.0);
  }

  var a : f32;
  var b : f32;
  if (yL * yR > 0.0) {
    // U-shape (both endpoints turn the same side): symmetric tent peaking at endpoints and 0 at center
    let halfL = max(0.5 * L, 0.5);
    let t0 = clamp(min(d1, L - d1) / halfL, 0.0, 1.0);
    let t1 = clamp(min(d1 + 1.0, L - (d1 + 1.0)) / halfL, 0.0, 1.0);
    a = yL * (1.0 - t0);
    b = yL * (1.0 - t1);
  } else {
    // Z-shape (opposite turns) or L-shape (single turn): linear ramp from yL at x=0 to yR at x=L
    let invL = 1.0 / L;
    a = mix(yL, yR, d1 * invL);
    b = mix(yL, yR, (d1 + 1.0) * invL);
  }

  let areaPos = clamp(positiveTrapezoidArea(a, b), 0.0, 0.5);
  let areaNeg = clamp(positiveTrapezoidArea(-a, -b), 0.0, 0.5);
  return vec2<f32>(areaPos, areaNeg);
}

@compute @workgroup_size(8, 8, 1)
fn smaaBlendWeight(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(uEdgesTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let p = vec2<i32>(gid.xy);
  let maxC = vec2<i32>(dims) - vec2<i32>(1);
  let e = loadEdge(p, maxC);
  var weights = vec4<f32>(0.0); // x=top(from north), y=bottom(from south), z=left(from west), w=right(from east)

  let maxSteps = 16;

  // --- Horizontal top edge (e.g > 0.5): blends between p (below) and p+(0,-1) (above) ---
  if (e.g > 0.5) {
    var dLeft = 0;
    for (var i = 1; i <= maxSteps; i += 1) {
      if (loadEdge(p + vec2<i32>(-i, 0), maxC).g > 0.5) {
        dLeft = i;
      } else {
        break;
      }
    }
    var dRight = 0;
    for (var i = 1; i <= maxSteps; i += 1) {
      if (loadEdge(p + vec2<i32>(i, 0), maxC).g > 0.5) {
        dRight = i;
      } else {
        break;
      }
    }

    // Crossing vertical edges at left endpoint (x = p.x - dLeft) and right endpoint (x = p.x + dRight + 1)
    let leftX = p.x - dLeft;
    let rightX = p.x + dRight + 1;
    let eL_up   = loadEdge(vec2<i32>(leftX,  p.y - 1), maxC).r;
    let eL_down = loadEdge(vec2<i32>(leftX,  p.y),     maxC).r;
    let eR_up   = loadEdge(vec2<i32>(rightX, p.y - 1), maxC).r;
    let eR_down = loadEdge(vec2<i32>(rightX, p.y),     maxC).r;

    let yL = 0.5 * (eL_down - eL_up);
    let yR = 0.5 * (eR_down - eR_up);
    let area = evalSmaaArea(f32(dLeft), f32(dRight), yL, yR);
    // area.x = coverage inside p (below edge) -> p blends NORTH (weights.x)
    // area.y = coverage inside p+(0,-1) (above edge) -> p+(0,-1) blends SOUTH (weights.y)
    weights.x = area.x;
    weights.y = area.y;
  }

  // --- Vertical left edge (e.r > 0.5): blends between p (right) and p+(-1,0) (left) ---
  if (e.r > 0.5) {
    var dUp = 0;
    for (var i = 1; i <= maxSteps; i += 1) {
      if (loadEdge(p + vec2<i32>(0, -i), maxC).r > 0.5) {
        dUp = i;
      } else {
        break;
      }
    }
    var dDown = 0;
    for (var i = 1; i <= maxSteps; i += 1) {
      if (loadEdge(p + vec2<i32>(0, i), maxC).r > 0.5) {
        dDown = i;
      } else {
        break;
      }
    }

    let topY = p.y - dUp;
    let botY = p.y + dDown + 1;
    let eU_left  = loadEdge(vec2<i32>(p.x - 1, topY), maxC).g;
    let eU_right = loadEdge(vec2<i32>(p.x,     topY), maxC).g;
    let eD_left  = loadEdge(vec2<i32>(p.x - 1, botY), maxC).g;
    let eD_right = loadEdge(vec2<i32>(p.x,     botY), maxC).g;

    let xU = 0.5 * (eU_right - eU_left);
    let xD = 0.5 * (eD_right - eD_left);
    let area = evalSmaaArea(f32(dUp), f32(dDown), xU, xD);
    // area.x = coverage inside p (right of edge) -> p blends WEST (weights.z)
    // area.y = coverage inside p+(-1,0) (left of edge) -> p+(-1,0) blends EAST (weights.w)
    weights.z = area.x;
    weights.w = area.y;
  }

  textureStore(uWeightsTex, p, weights);
}
`;

export const smaaNeighborBlendWGSL = /* wgsl */ `
@group(0) @binding(0) var uColorTex      : texture_2d<f32>;
@group(0) @binding(1) var uWeightsTex    : texture_2d<f32>;
@group(0) @binding(2) var uLinearSampler : sampler;
@group(0) @binding(3) var uOutputTex     : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn smaaNeighborBlend(@builtin(global_invocation_id) gid : vec3<u32>) {
  let dims = textureDimensions(uColorTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  let p = vec2<i32>(gid.xy);
  let maxC = vec2<i32>(dims) - vec2<i32>(1);
  let dimsF = vec2<f32>(dims);
  let rcp = 1.0 / dimsF;
  let uv = (vec2<f32>(gid.xy) + 0.5) * rcp;

  // Gather the 4 directional weights affecting pixel p:
  //   top    = w(p).x            (from pixel p's own top edge)
  //   bottom = w(p+(0,1)).y      (from south neighbor's top edge)
  //   left   = w(p).z            (from pixel p's own left edge)
  //   right  = w(p+(1,0)).w      (from east neighbor's left edge)
  let wCurr  = textureLoad(uWeightsTex, p, 0);
  let wSouth = textureLoad(uWeightsTex, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), maxC), 0);
  let wEast  = textureLoad(uWeightsTex, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), maxC), 0);

  let a = vec4<f32>(wEast.w, wSouth.y, wCurr.z, wCurr.x); // (right, bottom, left, top)
  if (dot(a, vec4<f32>(1.0)) < 1e-5) {
    let col = textureLoad(uColorTex, p, 0).rgb;
    textureStore(uOutputTex, p, vec4<f32>(col, 1.0));
    return;
  }

  let horiz = max(a.x, a.z) > max(a.y, a.w);
  var blendWeights : vec2<f32>;
  var uvA = uv;
  var uvB = uv;

  if (horiz) {
    // Horizontal blend (left / right)
    blendWeights = vec2<f32>(a.x, a.z);
    uvA.x += a.x * rcp.x;
    uvB.x -= a.z * rcp.x;
  } else {
    // Vertical blend (bottom / top)
    blendWeights = vec2<f32>(a.y, a.w);
    uvA.y += a.y * rcp.y;
    uvB.y -= a.w * rcp.y;
  }

  let wSum = max(blendWeights.x + blendWeights.y, 1e-5);
  let wNorm = blendWeights / wSum;

  let colA = textureSampleLevel(uColorTex, uLinearSampler, uvA, 0.0).rgb;
  let colB = textureSampleLevel(uColorTex, uLinearSampler, uvB, 0.0).rgb;
  let result = colA * wNorm.x + colB * wNorm.y;

  textureStore(uOutputTex, p, vec4<f32>(result, 1.0));
}
`;
