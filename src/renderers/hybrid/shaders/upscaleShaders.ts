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

  let fullUv = (vec2<f32>(gid.xy) + 0.5) / fullResF;
  let lowPosF = fullUv * lowResF - vec2<f32>(0.5);
  let lowBase = vec2<i32>(round(lowPosF));

  let jitterLow = uTsr.jitter_flags.xy;
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var minYcc = vec3<f32>(1e9);
  var maxYcc = vec3<f32>(-1e9);

  var currFiltered = vec3<f32>(0.0);
  var currWSum = 0.0;
  var closestDist = 1e20;
  var closestWorldPos = vec3<f32>(0.0);
  var hasClosestGeo = false;
  var minSampleDist2 = 1e9;

  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      let q = clamp(lowBase + vec2<i32>(dx, dy), vec2<i32>(0), lowMax);
      let col = textureLoad(uLowColorTex, q, 0).rgb;
      let ycc = rgbToYCoCg(col);

      m1 += ycc;
      m2 += ycc * ycc;
      minYcc = min(minYcc, ycc);
      maxYcc = max(maxYcc, ycc);

      let sampleCenter = vec2<f32>(q) + jitterLow;
      let d = sampleCenter - lowPosF;
      let d2 = dot(d, d);
      minSampleDist2 = min(minSampleDist2, d2);

      let w = exp(-2.29 * d2);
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

  let mean = m1 / 9.0;
  let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
  let sigma = sqrt(variance);
  let gamma = select(1.45, 1.05, camMoving);
  let boxMin = max(minYcc, mean - sigma * gamma);
  let boxMax = min(maxYcc, mean + sigma * gamma);

  let histYcc = rgbToYCoCg(histColor);
  let clippedHist = yCoCgToRgb(clipToAABB(histYcc, boxMin, boxMax));

  let scaleRatio = clamp(lowResF.x / max(fullResF.x, 1.0), 0.25, 1.0);
  let proxWeight = exp(-3.5 * minSampleDist2);
  let baseAlpha = select(0.06, 0.14, camMoving);
  let maxAlpha = select(0.22, 0.35, camMoving);
  let alpha = clamp(mix(baseAlpha * scaleRatio, maxAlpha, proxWeight), 0.03, 0.45);

  let resolved = mix(clippedHist, currColor, alpha);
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
