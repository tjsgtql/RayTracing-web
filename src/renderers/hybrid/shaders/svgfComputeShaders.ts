const svgfCommonWGSL = /* wgsl */ `
struct SVGFUniforms {
  prevViewProj : mat4x4<f32>,
  resInfo      : vec4<u32>, // xy = fullGBufRes, zw = signalRes
  flags        : vec4<u32>, // x = resetHistory, y = cameraMoving, z = lightMoving, w = mode (0=rgb, 1=dualScalar Shadow+AO, 2=specular)
  params0      : vec4<f32>, // x = temporalAlphaMin, y = maxHistory, z = phiColor, w = phiNormal
  params1      : vec4<f32>, // x = phiDepth, y = stepSize, z = adaptiveConverge (0/1), w = unused
};

fn sigLuminance(c : vec3<f32>, mode : u32) -> f32 {
  if (mode == 1u) {
    // Combined Shadow (.r) + AO (.g) luminance proxy
    return 0.5 * (c.r + c.g);
  }
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sigToFullCoord(sigCoord : vec2<i32>, fullRes : vec2<u32>, sigRes : vec2<u32>) -> vec2<i32> {
  if (fullRes.x == sigRes.x && fullRes.y == sigRes.y) {
    return clamp(sigCoord, vec2<i32>(0), vec2<i32>(fullRes) - vec2<i32>(1));
  }
  let uv = (vec2<f32>(sigCoord) + 0.5) / vec2<f32>(sigRes);
  let fc = vec2<i32>(floor(uv * vec2<f32>(fullRes)));
  return clamp(fc, vec2<i32>(0), vec2<i32>(fullRes) - vec2<i32>(1));
}
`;

export const svgfTemporalWGSL = /* wgsl */ `
${svgfCommonWGSL}

// ============================================================================
// PASS 3A: SVGF Temporal Reprojection + Moments Accumulation
// ============================================================================
@group(0) @binding(0) var<uniform> uSvgf          : SVGFUniforms;
@group(0) @binding(1) var uRawTexA                : texture_2d<f32>;
@group(0) @binding(2) var uRawTexB                : texture_2d<f32>; // Only used when mode == 1 (AO packed into .g)
@group(0) @binding(3) var uCurrPosDepth           : texture_2d<f32>;
@group(0) @binding(4) var uCurrNormalRough        : texture_2d<f32>;
@group(0) @binding(5) var uCurrEmissiveMat        : texture_2d<f32>;
@group(0) @binding(6) var uPrevPosDepth           : texture_2d<f32>;
@group(0) @binding(7) var uPrevNormalRough        : texture_2d<f32>;
@group(0) @binding(8) var uPrevEmissiveMat        : texture_2d<f32>;
@group(0) @binding(9) var uPrevColorVar           : texture_2d<f32>;
@group(0) @binding(10) var uPrevMomentsHist       : texture_2d<f32>;
@group(0) @binding(11) var uOutColorVar           : texture_storage_2d<rgba32float, write>;
@group(0) @binding(12) var uOutMomentsHist        : texture_storage_2d<rgba32float, write>;

struct TapResult {
  valid   : bool,
  color   : vec3<f32>,
  moments : vec2<f32>,
  histLen : f32,
};

fn validatePrevTap(
  tapSig : vec2<i32>,
  currWorldPos : vec3<f32>,
  currNormal : vec3<f32>,
  currDepth : f32,
  currMatId : f32
) -> TapResult {
  var r : TapResult;
  r.valid = false;
  let sigRes = vec2<i32>(uSvgf.resInfo.zw);
  if (tapSig.x < 0 || tapSig.y < 0 || tapSig.x >= sigRes.x || tapSig.y >= sigRes.y) {
    return r;
  }

  let tapFull = sigToFullCoord(tapSig, uSvgf.resInfo.xy, uSvgf.resInfo.zw);
  let prevPD = textureLoad(uPrevPosDepth, tapFull, 0);
  if (prevPD.w <= 0.0) { return r; }

  let prevMat = textureLoad(uPrevEmissiveMat, tapFull, 0).w;
  if (abs(prevMat - currMatId) > 0.5) { return r; }

  let prevN = textureLoad(uPrevNormalRough, tapFull, 0).xyz;
  if (dot(currNormal, prevN) < 0.78) { return r; }

  let delta = currWorldPos - prevPD.xyz;
  let dist3d = length(delta);
  let planeDist = abs(dot(delta, currNormal));
  if (dist3d > max(0.12, 0.05 * currDepth) || planeDist > max(0.05, 0.025 * currDepth)) {
    return r;
  }

  let prevMH = textureLoad(uPrevMomentsHist, tapSig, 0);
  if (prevMH.z <= 0.5) { return r; }

  r.valid = true;
  r.color = textureLoad(uPrevColorVar, tapSig, 0).rgb;
  r.moments = prevMH.xy;
  r.histLen = prevMH.z;
  return r;
}

@compute @workgroup_size(8, 8, 1)
fn svgfTemporal(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sigRes = uSvgf.resInfo.zw;
  if (gid.x >= sigRes.x || gid.y >= sigRes.y) { return; }

  let p = vec2<i32>(gid.xy);
  let fullP = sigToFullCoord(p, uSvgf.resInfo.xy, sigRes);
  let mode = uSvgf.flags.w;

  var currColor : vec3<f32>;
  if (mode == 1u) {
    let sh = textureLoad(uRawTexA, p, 0).r;
    let ao = textureLoad(uRawTexB, p, 0).r;
    currColor = vec3<f32>(sh, ao, 0.0);
  } else {
    currColor = textureLoad(uRawTexA, p, 0).rgb;
  }

  let currPD = textureLoad(uCurrPosDepth, fullP, 0);
  let currDepth = currPD.w;
  let currLum = sigLuminance(currColor, mode);
  let currMoments = vec2<f32>(currLum, currLum * currLum);

  if (currDepth <= 0.0) {
    textureStore(uOutColorVar, p, vec4<f32>(currColor, 0.0));
    textureStore(uOutMomentsHist, p, vec4<f32>(currMoments, 0.0, 0.0));
    return;
  }

  if (uSvgf.flags.x != 0u) {
    textureStore(uOutColorVar, p, vec4<f32>(currColor, 0.0));
    textureStore(uOutMomentsHist, p, vec4<f32>(currMoments, 1.0, 1.0));
    return;
  }

  let currWorldPos = currPD.xyz;
  let currNormal = normalize(textureLoad(uCurrNormalRough, fullP, 0).xyz);
  let currMatId = textureLoad(uCurrEmissiveMat, fullP, 0).w;

  let camMoving = uSvgf.flags.y != 0u;
  let lightMoving = uSvgf.flags.z != 0u;

  var histColor = vec3<f32>(0.0);
  var histMoments = vec2<f32>(0.0);
  var histLen = 0.0;
  var valid = false;

  // When the camera is stationary, sample the exact same pixel directly!
  // This guarantees ZERO subpixel bilinear advection/drift ("upward drifting smoke") at rest.
  if (!camMoving) {
    let tr = validatePrevTap(p, currWorldPos, currNormal, currDepth, currMatId);
    if (tr.valid) {
      histColor = tr.color;
      histMoments = tr.moments;
      histLen = tr.histLen;
      valid = true;
    }
  } else {
    // Project current 3D world position into previous frame's WebGPU texture UV (Y flipped!)
    let prevClip = uSvgf.prevViewProj * vec4<f32>(currWorldPos, 1.0);
    let inFront = prevClip.w > 0.0;
    let prevNdc = prevClip.xy / max(prevClip.w, 1e-6);
    let prevUv = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);

    if (inFront && prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0) {
      // Compensate for fixed half-res -> full-res texel center offset so moving half-res GI never drifts upward
      let fullUvOfCenter = (vec2<f32>(fullP) + vec2<f32>(0.5)) / vec2<f32>(uSvgf.resInfo.xy);
      let sigUvOfCenter = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(sigRes);
      let subpixelOffset = (fullUvOfCenter - sigUvOfCenter) * vec2<f32>(sigRes);

      let prevPix = prevUv * vec2<f32>(sigRes) - vec2<f32>(0.5) - subpixelOffset;
      let baseTap = vec2<i32>(floor(prevPix));
      let f = fract(prevPix);

      let weights = array<f32, 4>(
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

      var sumW = 0.0;
      for (var i = 0; i < 4; i += 1) {
        let tr = validatePrevTap(baseTap + offsets[i], currWorldPos, currNormal, currDepth, currMatId);
        if (tr.valid) {
          histColor += tr.color * weights[i];
          histMoments += tr.moments * weights[i];
          histLen += tr.histLen * weights[i];
          sumW += weights[i];
        }
      }

      if (sumW > 0.01) {
        histColor /= sumW;
        histMoments /= sumW;
        histLen /= sumW;
        valid = true;
      } else {
        // 3x3 fallback tap search
        let centerTap = vec2<i32>(round(prevPix));
        var fbW = 0.0;
        for (var dy = -1; dy <= 1; dy += 1) {
          for (var dx = -1; dx <= 1; dx += 1) {
            let tr = validatePrevTap(centerTap + vec2<i32>(dx, dy), currWorldPos, currNormal, currDepth, currMatId);
            if (tr.valid) {
              histColor += tr.color;
              histMoments += tr.moments;
              histLen += tr.histLen;
              fbW += 1.0;
            }
          }
        }
        if (fbW > 0.0) {
          histColor /= fbW;
          histMoments /= fbW;
          histLen /= fbW;
          valid = true;
        }
      }
    }
  }

  if (valid) {
    var maxHist = uSvgf.params0.y;
    var minAlpha = 0.0;

    if (lightMoving) {
      maxHist = 6.0;
      minAlpha = 0.25;
    } else if (camMoving) {
      maxHist = select(28.0, 12.0, mode == 2u); // Specular reacts faster during camera motion
      minAlpha = select(uSvgf.params0.x, max(uSvgf.params0.x, 0.14), mode == 2u);
    }

    let newHistLen = min(histLen + 1.0, maxHist);
    let alpha = max(1.0 / newHistLen, minAlpha);
    let momentsAlpha = max(alpha, select(0.2, 0.35, lightMoving));

    let outColor = mix(histColor, currColor, alpha);
    let outMoments = mix(histMoments, currMoments, momentsAlpha);
    let variance = max(0.0, outMoments.y - outMoments.x * outMoments.x);

    textureStore(uOutColorVar, p, vec4<f32>(outColor, variance));
    textureStore(uOutMomentsHist, p, vec4<f32>(outMoments, newHistLen, 1.0));
  } else {
    textureStore(uOutColorVar, p, vec4<f32>(currColor, 0.0));
    textureStore(uOutMomentsHist, p, vec4<f32>(currMoments, 1.0, 1.0));
  }
}
`;

export const svgfSpatialWGSL = /* wgsl */ `
${svgfCommonWGSL}

// ============================================================================
// PASS 3B: Spatial Variance Initialization (for disoccluded pixels, histLen < 4)
// ============================================================================
@group(0) @binding(0) var<uniform> uVarSvgf     : SVGFUniforms;
@group(0) @binding(1) var uInColorVar           : texture_2d<f32>;
@group(0) @binding(2) var uInMomentsHist        : texture_2d<f32>;
@group(0) @binding(3) var uGPosDepth            : texture_2d<f32>;
@group(0) @binding(4) var uGNormalRough         : texture_2d<f32>;
@group(0) @binding(5) var uGEmissiveMat         : texture_2d<f32>;
@group(0) @binding(6) var uOutVarColor          : texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn svgfVarianceInit(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sigRes = uVarSvgf.resInfo.zw;
  if (gid.x >= sigRes.x || gid.y >= sigRes.y) { return; }

  let p = vec2<i32>(gid.xy);
  let centerCV = textureLoad(uInColorVar, p, 0);
  let centerMH = textureLoad(uInMomentsHist, p, 0);
  let histLen = centerMH.z;
  let isGeo = centerMH.w;

  if (isGeo < 0.5 || histLen >= 4.0) {
    textureStore(uOutVarColor, p, centerCV);
    return;
  }

  let fullP = sigToFullCoord(p, uVarSvgf.resInfo.xy, sigRes);
  let centerPD = textureLoad(uGPosDepth, fullP, 0);
  if (centerPD.w <= 0.0) {
    textureStore(uOutVarColor, p, centerCV);
    return;
  }

  let centerN = normalize(textureLoad(uGNormalRough, fullP, 0).xyz);
  let centerD = centerPD.w;
  let centerMat = textureLoad(uGEmissiveMat, fullP, 0).w;
  let phiN = uVarSvgf.params0.w;
  let phiZ = uVarSvgf.params1.x;
  let mode = uVarSvgf.flags.w;
  let sigResI = vec2<i32>(sigRes);

  var sumColor = vec3<f32>(0.0);
  var sumMoments = vec2<f32>(0.0);
  var sumW = 0.0;

  for (var dy = -2; dy <= 2; dy += 1) {
    for (var dx = -2; dx <= 2; dx += 1) {
      let q = p + vec2<i32>(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= sigResI.x || q.y >= sigResI.y) { continue; }
      let qFull = sigToFullCoord(q, uVarSvgf.resInfo.xy, sigRes);
      let qPD = textureLoad(uGPosDepth, qFull, 0);
      if (qPD.w <= 0.0) { continue; }

      let qN = normalize(textureLoad(uGNormalRough, qFull, 0).xyz);
      let qMat = textureLoad(uGEmissiveMat, qFull, 0).w;
      let wMat = select(0.05, 1.0, abs(qMat - centerMat) < 0.5);
      let wN = pow(max(0.0, dot(centerN, qN)), phiN);
      let wZ = exp(-abs(centerD - qPD.w) / (phiZ * max(centerD, 0.25) * 2.0 + 1e-4));

      let w = wN * wZ * wMat;
      let qCol = textureLoad(uInColorVar, q, 0).rgb;
      let qLum = sigLuminance(qCol, mode);

      sumColor += qCol * w;
      sumMoments += vec2<f32>(qLum, qLum * qLum) * w;
      sumW += w;
    }
  }

  if (sumW > 1e-4) {
    sumColor /= sumW;
    sumMoments /= sumW;
    let spatialVar = max(0.0, sumMoments.y - sumMoments.x * sumMoments.x) * (4.0 / max(histLen, 1.0));
    textureStore(uOutVarColor, p, vec4<f32>(sumColor, spatialVar));
  } else {
    textureStore(uOutVarColor, p, centerCV);
  }
}

// ============================================================================
// PASS 3C: Variance-Guided Atrous Wavelet Filter (3x3 kernel, step = 1,2,4,8)
// Uses identical Group 0 bindings as svgfVarianceInit!
// ============================================================================
fn computeFilteredVariance(center : vec2<i32>, sigResI : vec2<i32>) -> f32 {
  let k = array<f32, 3>(0.25, 0.5, 0.25);
  var sum = 0.0;
  var wSum = 0.0;
  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      let q = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), sigResI - vec2<i32>(1));
      let w = k[dx + 1] * k[dy + 1];
      sum += textureLoad(uInColorVar, q, 0).a * w;
      wSum += w;
    }
  }
  return max(sum / max(wSum, 1e-5), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn svgfAtrous(@builtin(global_invocation_id) gid : vec3<u32>) {
  let sigRes = uVarSvgf.resInfo.zw;
  if (gid.x >= sigRes.x || gid.y >= sigRes.y) { return; }

  let p = vec2<i32>(gid.xy);
  let sigResI = vec2<i32>(sigRes);
  let centerCV = textureLoad(uInColorVar, p, 0);
  let centerMH = textureLoad(uInMomentsHist, p, 0);
  let histLen = centerMH.z;
  let isGeo = centerMH.w;

  if (isGeo < 0.5) {
    textureStore(uOutVarColor, p, centerCV);
    return;
  }

  let fullP = sigToFullCoord(p, uVarSvgf.resInfo.xy, sigRes);
  let centerPD = textureLoad(uGPosDepth, fullP, 0);
  let centerD = centerPD.w;
  if (centerD <= 0.0) {
    textureStore(uOutVarColor, p, centerCV);
    return;
  }

  let centerNR = textureLoad(uGNormalRough, fullP, 0);
  let centerN = normalize(centerNR.xyz);
  let centerRough = centerNR.w;
  let centerMat = textureLoad(uGEmissiveMat, fullP, 0).w;

  let mode = uVarSvgf.flags.w;
  // For near-mirror specular reflections (mode == 2, low roughness), skip large spatial blur to keep reflections razor sharp
  let stepSize = i32(uVarSvgf.params1.y);
  if (mode == 2u && centerRough < 0.08 && stepSize > 1) {
    textureStore(uOutVarColor, p, centerCV);
    return;
  }

  let centerLum = sigLuminance(centerCV.rgb, mode);
  let filteredVar = computeFilteredVariance(p, sigResI);

  var convergeFactor = 1.0;
  if (uVarSvgf.params1.z > 0.5 && histLen > 24.0) {
    convergeFactor = clamp(24.0 / histLen, 0.15, 1.0);
  }
  if (mode == 2u) {
    // Tighten spatial blur for sharper glossy reflections
    convergeFactor *= clamp(centerRough * 1.8, 0.12, 1.0);
  }

  let phiColor = uVarSvgf.params0.z;
  let phiNormal = uVarSvgf.params0.w;
  let phiDepth = uVarSvgf.params1.x;

  let sigmaL = max(phiColor * sqrt(filteredVar) * convergeFactor, 1e-4);
  let depthScale = phiDepth * max(centerD, 0.25) * f32(stepSize) + 1e-4;

  let kernel = array<f32, 3>(0.25, 0.5, 0.25);
  let centerKW = 0.25;
  var sumColor = centerCV.rgb * centerKW;
  var sumVar = centerCV.a * centerKW * centerKW;
  var sumW = centerKW;

  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      if (dx == 0 && dy == 0) { continue; }
      let q = p + vec2<i32>(dx, dy) * stepSize;
      if (q.x < 0 || q.y < 0 || q.x >= sigResI.x || q.y >= sigResI.y) { continue; }

      let qMH = textureLoad(uInMomentsHist, q, 0);
      if (qMH.w < 0.5) { continue; }

      let qFull = sigToFullCoord(q, uVarSvgf.resInfo.xy, sigRes);
      let qPD = textureLoad(uGPosDepth, qFull, 0);
      if (qPD.w <= 0.0) { continue; }

      let qN = normalize(textureLoad(uGNormalRough, qFull, 0).xyz);
      let qMat = textureLoad(uGEmissiveMat, qFull, 0).w;
      let qCV = textureLoad(uInColorVar, q, 0);

      let wN = pow(max(0.0, dot(centerN, qN)), phiNormal);
      let planeDist = abs(dot(centerPD.xyz - qPD.xyz, centerN));
      let wZ = exp(-(abs(centerD - qPD.w) + planeDist * 3.0) / depthScale);
      let wL = exp(-abs(centerLum - sigLuminance(qCV.rgb, mode)) / sigmaL);
      let wMat = select(0.0, 1.0, abs(qMat - centerMat) < 0.5);

      let kW = kernel[dx + 1] * kernel[dy + 1];
      let w = kW * wN * wZ * wL * wMat;

      sumColor += qCV.rgb * w;
      sumVar += qCV.a * w * w;
      sumW += w;
    }
  }

  let invW = 1.0 / max(sumW, 1e-5);
  textureStore(uOutVarColor, p, vec4<f32>(sumColor * invW, sumVar * invW * invW));
}
`;
