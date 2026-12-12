// Shared camera ray & world position reconstruction matching three-mesh-bvh's ndcToCameraRay
const reconstructWorldPosGLSL = /* glsl */ `
float svgfLuminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 reconstructWorldPos(
  vec2 pixelCenter, vec2 resolution, mat4 cameraWorld, mat4 invProj, float hitDist
) {
  vec2 ndc = (pixelCenter / resolution) * 2.0 - 1.0;

  vec4 lookDir = cameraWorld * vec4(0.0, 0.0, -1.0, 0.0);
  vec4 nearVec = invProj * vec4(0.0, 0.0, -1.0, 1.0);
  float nearDist = abs(nearVec.z / nearVec.w);

  vec4 origin = cameraWorld * vec4(0.0, 0.0, 0.0, 1.0);
  vec4 direction = invProj * vec4(ndc, 0.5, 1.0);
  direction /= direction.w;
  direction = cameraWorld * direction - origin;

  origin.xyz += direction.xyz * nearDist / dot(direction, lookDir);
  vec3 rayDir = normalize(direction.xyz);

  return origin.xyz + rayDir * hitDist;
}
`;

/**
 * Pass 2: SVGF Temporal Reprojection & Moments Accumulation
 * MRT outputs:
 *   location 0 (outColorVar):    vec4(accumIrradiance.rgb, variance)
 *   location 1 (outMomentsHist): vec4(moment1, moment2, historyLength, isGeometry)
 */
export const svgfTemporalFragmentShader = /* glsl */ `
precision highp float;
precision highp int;

uniform sampler2D uRawIrradianceTex;
uniform sampler2D uCurrNormalDepthTex;
uniform sampler2D uCurrAlbedoTex;

uniform sampler2D uPrevColorVarTex;
uniform sampler2D uPrevMomentsHistTex;
uniform sampler2D uPrevNormalDepthTex;
uniform sampler2D uPrevAlbedoTex;

uniform vec2 uResolution;
uniform mat4 uCameraWorldMatrix;
uniform mat4 uCameraInvProjMatrix;
uniform mat4 uPrevCameraWorldMatrix;
uniform mat4 uPrevCameraInvProjMatrix;
uniform mat4 uPrevViewProjMatrix;

uniform bool uEnableSVGF;
uniform bool uResetHistory;
uniform bool uCameraMoving;
uniform bool uLightMoving;
uniform float uTemporalAlphaMin;
uniform float uMaxHistory;

in vec2 vUv;

layout(location = 0) out vec4 outColorVar;
layout(location = 1) out vec4 outMomentsHist;

${reconstructWorldPosGLSL}

bool isReprojectionValid(
  ivec2 tapCoord, ivec2 resInt,
  vec3 currWorldPos, vec3 currNormal, float currDepth, float currMatId,
  out vec3 prevColor, out vec2 prevMoments, out float prevHistLen
) {
  prevColor = vec3(0.0);
  prevMoments = vec2(0.0);
  prevHistLen = 0.0;

  if (tapCoord.x < 0 || tapCoord.y < 0 || tapCoord.x >= resInt.x || tapCoord.y >= resInt.y) {
    return false;
  }

  vec4 prevND = texelFetch(uPrevNormalDepthTex, tapCoord, 0);
  float prevDepth = prevND.w;
  if (prevDepth <= 0.0) return false;

  vec4 prevAlbedoMat = texelFetch(uPrevAlbedoTex, tapCoord, 0);
  if (abs(prevAlbedoMat.a - currMatId) > 0.5) return false;

  vec3 prevNormal = prevND.xyz;
  if (dot(currNormal, prevNormal) < 0.78) return false;

  vec3 prevWorldPos = reconstructWorldPos(
    vec2(tapCoord) + 0.5, uResolution, uPrevCameraWorldMatrix, uPrevCameraInvProjMatrix, prevDepth
  );

  vec3 delta = currWorldPos - prevWorldPos;
  float dist3d = length(delta);
  float planeDist = abs(dot(delta, currNormal));

  float distThresh = max(0.12, 0.05 * currDepth);
  float planeThresh = max(0.05, 0.025 * currDepth);
  if (dist3d > distThresh || planeDist > planeThresh) {
    return false;
  }

  vec4 prevCV = texelFetch(uPrevColorVarTex, tapCoord, 0);
  vec4 prevMH = texelFetch(uPrevMomentsHistTex, tapCoord, 0);
  if (prevMH.z <= 0.5) return false;

  prevColor = prevCV.rgb;
  prevMoments = prevMH.xy;
  prevHistLen = prevMH.z;
  return true;
}

void main() {
  ivec2 pixel = ivec2(floor(gl_FragCoord.xy));
  ivec2 resInt = ivec2(uResolution);

  vec4 rawIrr = texelFetch(uRawIrradianceTex, pixel, 0);
  vec4 currND = texelFetch(uCurrNormalDepthTex, pixel, 0);
  vec4 currAlbedo = texelFetch(uCurrAlbedoTex, pixel, 0);

  vec3 currColor = rawIrr.rgb;
  float isGeo = rawIrr.a;
  float currDepth = currND.w;
  vec3 currNormal = currND.xyz;
  float currMatId = currAlbedo.a;

  float currLum = svgfLuminance(currColor);
  vec2 currMoments = vec2(currLum, currLum * currLum);

  // Full reset (BVH rebuild, mode switch, resolution change, or non-SVGF movement)
  if (uResetHistory) {
    outColorVar = vec4(currColor, 0.0);
    outMomentsHist = vec4(currMoments, 1.0, isGeo);
    return;
  }

  // Non-SVGF pure progressive accumulation path
  if (!uEnableSVGF) {
    if (uCameraMoving || uLightMoving) {
      outColorVar = vec4(currColor, 0.0);
      outMomentsHist = vec4(currMoments, 1.0, isGeo);
      return;
    }
    vec4 prevCV = texelFetch(uPrevColorVarTex, pixel, 0);
    vec4 prevMH = texelFetch(uPrevMomentsHistTex, pixel, 0);
    float histLen = min(prevMH.z + 1.0, uMaxHistory);
    float alpha = 1.0 / histLen;
    vec3 accum = mix(prevCV.rgb, currColor, alpha);
    vec2 moments = mix(prevMH.xy, currMoments, alpha);
    float variance = max(0.0, moments.y - moments.x * moments.x);
    outColorVar = vec4(accum, variance);
    outMomentsHist = vec4(moments, histLen, isGeo);
    return;
  }

  // Background / direct light sphere: pass through cleanly without ghosting
  if (isGeo < 0.5 || currDepth <= 0.0) {
    outColorVar = vec4(currColor, 0.0);
    outMomentsHist = vec4(currMoments, 1.0, 0.0);
    return;
  }

  // --- SVGF Temporal Reprojection via exact 3D world position ---
  vec3 currWorldPos = reconstructWorldPos(
    vec2(pixel) + 0.5, uResolution, uCameraWorldMatrix, uCameraInvProjMatrix, currDepth
  );

  vec4 prevClip = uPrevViewProjMatrix * vec4(currWorldPos, 1.0);
  bool inFront = prevClip.w > 0.0;
  vec2 prevUv = inFront ? ((prevClip.xy / prevClip.w) * 0.5 + 0.5) : vec2(-1.0);

  vec3 histColor = vec3(0.0);
  vec2 histMoments = vec2(0.0);
  float histLen = 0.0;
  bool valid = false;

  if (inFront && prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0) {
    vec2 prevPixel = prevUv * uResolution - 0.5;
    ivec2 baseTap = ivec2(floor(prevPixel));
    vec2 frac = fract(prevPixel);

    float w[4];
    w[0] = (1.0 - frac.x) * (1.0 - frac.y);
    w[1] = frac.x * (1.0 - frac.y);
    w[2] = (1.0 - frac.x) * frac.y;
    w[3] = frac.x * frac.y;

    ivec2 offsets[4];
    offsets[0] = ivec2(0, 0);
    offsets[1] = ivec2(1, 0);
    offsets[2] = ivec2(0, 1);
    offsets[3] = ivec2(1, 1);

    float sumW = 0.0;
    for (int i = 0; i < 4; i++) {
      vec3 c;
      vec2 m;
      float h;
      if (isReprojectionValid(
        baseTap + offsets[i], resInt, currWorldPos, currNormal, currDepth, currMatId, c, m, h
      )) {
        histColor += c * w[i];
        histMoments += m * w[i];
        histLen += h * w[i];
        sumW += w[i];
      }
    }

    if (sumW > 0.01) {
      histColor /= sumW;
      histMoments /= sumW;
      histLen /= sumW;
      valid = true;
    } else {
      // 3x3 cross fallback for slight subpixel edge misses
      ivec2 centerTap = ivec2(round(prevPixel));
      float fbSumW = 0.0;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          vec3 c;
          vec2 m;
          float h;
          if (isReprojectionValid(
            centerTap + ivec2(dx, dy), resInt, currWorldPos, currNormal, currDepth, currMatId, c, m, h
          )) {
            histColor += c;
            histMoments += m;
            histLen += h;
            fbSumW += 1.0;
          }
        }
      }
      if (fbSumW > 0.0) {
        histColor /= fbSumW;
        histMoments /= fbSumW;
        histLen /= fbSumW;
        valid = true;
      }
    }
  }

  if (valid) {
    float maxHist = uMaxHistory;
    float minAlpha = 0.0;

    if (uLightMoving) {
      // Fast lag-free response while dragging light or changing light parameters
      maxHist = 6.0;
      minAlpha = 0.25;
    } else if (uCameraMoving) {
      // Smooth temporal sliding window during camera orbit/pan
      maxHist = 32.0;
      minAlpha = uTemporalAlphaMin;
    }

    float newHistLen = min(histLen + 1.0, maxHist);
    float alpha = max(1.0 / newHistLen, minAlpha);
    float momentsAlpha = max(alpha, uLightMoving ? 0.35 : 0.2);

    vec3 outColor = mix(histColor, currColor, alpha);
    vec2 outMoments = mix(histMoments, currMoments, momentsAlpha);
    float variance = max(0.0, outMoments.y - outMoments.x * outMoments.x);

    outColorVar = vec4(outColor, variance);
    outMomentsHist = vec4(outMoments, newHistLen, isGeo);
  } else {
    // Disoccluded pixel: reset history length to 1 so spatial variance init kicks in
    outColorVar = vec4(currColor, 0.0);
    outMomentsHist = vec4(currMoments, 1.0, isGeo);
  }
}
`;

/**
 * Pass 3a: Spatial Variance Estimation for newly disoccluded pixels (historyLen < 4).
 * Computes bilateral 5x5 spatial moments so the first Atrous pass has an accurate variance guide.
 */
export const svgfVarianceInitFragmentShader = /* glsl */ `
precision highp float;
precision highp int;

uniform sampler2D uColorVarTex;
uniform sampler2D uMomentsHistTex;
uniform sampler2D uNormalDepthTex;
uniform sampler2D uAlbedoTex;
uniform vec2 uResolution;
uniform float uPhiNormal;
uniform float uPhiDepth;

in vec2 vUv;
out vec4 fragColor;

float svgfLuminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  ivec2 pixel = ivec2(floor(gl_FragCoord.xy));
  ivec2 resInt = ivec2(uResolution);

  vec4 centerCV = texelFetch(uColorVarTex, pixel, 0);
  vec4 centerMH = texelFetch(uMomentsHistTex, pixel, 0);
  float histLen = centerMH.z;
  float isGeo = centerMH.w;

  // Sufficient temporal history or background -> pass through directly
  if (isGeo < 0.5 || histLen >= 4.0) {
    fragColor = centerCV;
    return;
  }

  vec4 centerND = texelFetch(uNormalDepthTex, pixel, 0);
  vec3 centerN = centerND.xyz;
  float centerD = centerND.w;
  float centerMat = texelFetch(uAlbedoTex, pixel, 0).a;

  if (centerD <= 0.0) {
    fragColor = centerCV;
    return;
  }

  vec3 sumColor = vec3(0.0);
  vec2 sumMoments = vec2(0.0);
  float sumW = 0.0;

  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      ivec2 q = pixel + ivec2(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= resInt.x || q.y >= resInt.y) continue;

      vec4 qND = texelFetch(uNormalDepthTex, q, 0);
      if (qND.w <= 0.0) continue;

      float qMat = texelFetch(uAlbedoTex, q, 0).a;
      float wMat = abs(qMat - centerMat) < 0.5 ? 1.0 : 0.05;

      float wN = pow(max(0.0, dot(centerN, qND.xyz)), uPhiNormal);
      float depthDiff = abs(centerD - qND.w);
      float wZ = exp(-depthDiff / (uPhiDepth * max(centerD, 0.25) * 2.0 + 1e-4));

      float w = wN * wZ * wMat;
      vec3 qCol = texelFetch(uColorVarTex, q, 0).rgb;
      float qLum = svgfLuminance(qCol);

      sumColor += qCol * w;
      sumMoments += vec2(qLum, qLum * qLum) * w;
      sumW += w;
    }
  }

  if (sumW > 1e-4) {
    sumColor /= sumW;
    sumMoments /= sumW;
    float spatialVar = max(0.0, sumMoments.y - sumMoments.x * sumMoments.x);
    // Boost spatial variance slightly for very low history so Atrous cleans aggressively
    spatialVar *= (4.0 / max(histLen, 1.0));
    fragColor = vec4(sumColor, spatialVar);
  } else {
    fragColor = centerCV;
  }
}
`;

/**
 * Pass 3b: Variance-Guided Atrous Wavelet Spatial Filter (3x3 kernel, expanding stepSize = 1,2,4,8,16)
 */
export const svgfAtrousFragmentShader = /* glsl */ `
precision highp float;
precision highp int;

uniform sampler2D uColorVarTex;
uniform sampler2D uMomentsHistTex;
uniform sampler2D uNormalDepthTex;
uniform sampler2D uAlbedoTex;

uniform vec2 uResolution;
uniform int uStepSize;
uniform float uPhiColor;
uniform float uPhiNormal;
uniform float uPhiDepth;
uniform bool uAdaptiveConverge;

in vec2 vUv;
out vec4 fragColor;

float svgfLuminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// 3x3 Gaussian pre-filter on variance (per SVGF paper section 4.3)
float computeFilteredVariance(ivec2 center, ivec2 resInt) {
  const float k[3] = float[3](0.25, 0.5, 0.25);
  float sum = 0.0;
  float wSum = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      ivec2 p = clamp(center + ivec2(dx, dy), ivec2(0), resInt - 1);
      float w = k[dx + 1] * k[dy + 1];
      sum += texelFetch(uColorVarTex, p, 0).a * w;
      wSum += w;
    }
  }
  return max(sum / max(wSum, 1e-5), 0.0);
}

void main() {
  ivec2 pixel = ivec2(floor(gl_FragCoord.xy));
  ivec2 resInt = ivec2(uResolution);

  vec4 centerCV = texelFetch(uColorVarTex, pixel, 0);
  vec4 centerMH = texelFetch(uMomentsHistTex, pixel, 0);
  float histLen = centerMH.z;
  float isGeo = centerMH.w;

  if (isGeo < 0.5) {
    fragColor = centerCV;
    return;
  }

  vec4 centerND = texelFetch(uNormalDepthTex, pixel, 0);
  vec3 centerN = centerND.xyz;
  float centerD = centerND.w;
  if (centerD <= 0.0) {
    fragColor = centerCV;
    return;
  }

  float centerMat = texelFetch(uAlbedoTex, pixel, 0).a;
  float centerLum = svgfLuminance(centerCV.rgb);
  float filteredVar = computeFilteredVariance(pixel, resInt);

  // Adaptive convergence: gradually tighten color edge-stopping at high sample counts
  // so static renders remain razor-sharp and converge to unbiased path-traced ground truth.
  float convergeFactor = 1.0;
  if (uAdaptiveConverge && histLen > 24.0) {
    convergeFactor = clamp(24.0 / histLen, 0.12, 1.0);
  }

  float sigmaL = max(uPhiColor * sqrt(filteredVar) * convergeFactor, 1e-4);
  float depthScale = uPhiDepth * max(centerD, 0.25) * float(uStepSize) + 1e-4;

  // 3x3 Atrous wavelet kernel weights (sum = 1.0, center = 0.25)
  const float kernel[3] = float[3](0.25, 0.5, 0.25);

  float centerKW = kernel[1] * kernel[1];
  vec3 sumColor = centerCV.rgb * centerKW;
  float sumVar = centerCV.a * centerKW * centerKW;
  float sumW = centerKW;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) continue;

      ivec2 q = pixel + ivec2(dx, dy) * uStepSize;
      if (q.x < 0 || q.y < 0 || q.x >= resInt.x || q.y >= resInt.y) continue;

      vec4 qMH = texelFetch(uMomentsHistTex, q, 0);
      if (qMH.w < 0.5) continue;

      vec4 qND = texelFetch(uNormalDepthTex, q, 0);
      if (qND.w <= 0.0) continue;

      vec4 qCV = texelFetch(uColorVarTex, q, 0);
      float qMat = texelFetch(uAlbedoTex, q, 0).a;

      // Edge-stopping weights: Normal + Depth + Variance-guided Luminance + Material soft guard
      float wN = pow(max(0.0, dot(centerN, qND.xyz)), uPhiNormal);
      float wZ = exp(-abs(centerD - qND.w) / depthScale);
      float wL = exp(-abs(centerLum - svgfLuminance(qCV.rgb)) / sigmaL);
      float wMat = abs(qMat - centerMat) < 0.5 ? 1.0 : 0.25;

      float kW = kernel[dx + 1] * kernel[dy + 1];
      float weight = kW * wN * wZ * wL * wMat;

      sumColor += qCV.rgb * weight;
      sumVar += qCV.a * weight * weight;
      sumW += weight;
    }
  }

  float invW = 1.0 / max(sumW, 1e-5);
  fragColor = vec4(sumColor * invW, sumVar * invW * invW);
}
`;

/**
 * Pass 4: Albedo Remodulation + Optional Split-Screen Comparison + ACES Tone Mapping + sRGB
 */
export const svgfDisplayFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uDenoisedTex;
uniform sampler2D uRawIrradianceTex;
uniform sampler2D uAlbedoTex;
uniform sampler2D uMomentsHistTex;

uniform float uExposure;
uniform bool uApplyToneMapping;
uniform bool uSplitCompare;
uniform float uSplitPos;
uniform bool uShowVariance;

in vec2 vUv;
out vec4 fragColor;

vec3 acesFilm(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 postProcess(vec3 linearColor) {
  if (uApplyToneMapping) {
    linearColor *= uExposure;
    linearColor = acesFilm(linearColor);
  } else {
    linearColor = clamp(linearColor, 0.0, 1.0);
  }
  return pow(max(linearColor, vec3(0.0)), vec3(1.0 / 2.2));
}

void main() {
  vec4 denoisedCV = texture(uDenoisedTex, vUv);
  vec3 albedo = texture(uAlbedoTex, vUv).rgb;

  if (uShowVariance) {
    // Visualize variance heatmap (useful for inspecting SVGF guide)
    float v = sqrt(max(denoisedCV.a, 0.0)) * 2.0;
    vec3 heat = clamp(vec3(v * 2.0, v * 0.9, 1.0 - v), 0.0, 1.0);
    fragColor = vec4(heat, 1.0);
    return;
  }

  vec3 irr = denoisedCV.rgb;
  if (uSplitCompare && vUv.x > uSplitPos) {
    irr = texture(uRawIrradianceTex, vUv).rgb;
  }

  vec3 finalRgb = postProcess(irr * albedo);

  // Draw crisp split-screen divider line
  if (uSplitCompare) {
    float distToLine = abs(vUv.x - uSplitPos);
    if (distToLine < 0.0018) {
      finalRgb = vec3(0.95, 0.98, 1.0);
    }
  }

  fragColor = vec4(finalRgb, 1.0);
}
`;

export const webglFsrEasuFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uInputTex;
uniform vec2 uInputRes;
uniform vec2 uOutputRes;

in vec2 vUv;
out vec4 fragColor;

float easuLuma(vec3 c) {
  return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

vec3 fetchClamped(ivec2 p, ivec2 maxC) {
  return texelFetch(uInputTex, clamp(p, ivec2(0), maxC), 0).rgb;
}

void easuSet(
  inout vec2 dir, inout float len, float w,
  float lA, float lB, float lC, float lD, float lE
) {
  float dc = lD - lC;
  float cb = lC - lB;
  float lenX = max(abs(dc), abs(cb));
  float invLenX = lenX > 1e-5 ? (1.0 / lenX) : 0.0;
  float dirX = lD - lB;
  dir.x += dirX * w;
  float lx = clamp(abs(dirX) * invLenX, 0.0, 1.0);

  float ec = lE - lC;
  float ca = lC - lA;
  float lenY = max(abs(ec), abs(ca));
  float invLenY = lenY > 1e-5 ? (1.0 / lenY) : 0.0;
  float dirY = lE - lA;
  dir.y += dirY * w;
  float ly = clamp(abs(dirY) * invLenY, 0.0, 1.0);

  len += (lx * lx + ly * ly) * 0.5 * w;
}

void easuTap(
  inout vec3 aC, inout float aW,
  vec2 off, vec2 dir, vec2 len2, float lob, float clp, vec3 c
) {
  vec2 v = vec2(off.x * dir.x + off.y * dir.y, -off.x * dir.y + off.y * dir.x);
  float d2 = min(dot(v * len2, v * len2), clp);
  float wB = 0.4 * d2 - 1.0;
  float wA = lob * d2 - 1.0;
  wB *= wB;
  wA *= wA;
  wB = 1.5625 * wB - 0.5625;
  float w = wB * wA;
  aC += c * w;
  aW += w;
}

void main() {
  ivec2 inResI = ivec2(uInputRes);
  ivec2 maxC = inResI - ivec2(1);

  if (abs(uInputRes.x - uOutputRes.x) < 0.5 && abs(uInputRes.y - uOutputRes.y) < 0.5) {
    fragColor = vec4(fetchClamped(ivec2(floor(gl_FragCoord.xy)), maxC), 1.0);
    return;
  }

  vec2 pp = (floor(gl_FragCoord.xy) + 0.5) * (uInputRes / uOutputRes) - 0.5;
  vec2 fp = floor(pp);
  vec2 f = pp - fp;
  ivec2 p = ivec2(fp);

  vec3 b = fetchClamped(p + ivec2( 0, -1), maxC);
  vec3 c = fetchClamped(p + ivec2( 1, -1), maxC);
  vec3 e = fetchClamped(p + ivec2(-1,  0), maxC);
  vec3 fC = fetchClamped(p + ivec2( 0,  0), maxC);
  vec3 g = fetchClamped(p + ivec2( 1,  0), maxC);
  vec3 h = fetchClamped(p + ivec2( 2,  0), maxC);
  vec3 iC = fetchClamped(p + ivec2(-1,  1), maxC);
  vec3 j = fetchClamped(p + ivec2( 0,  1), maxC);
  vec3 k = fetchClamped(p + ivec2( 1,  1), maxC);
  vec3 l = fetchClamped(p + ivec2( 2,  1), maxC);
  vec3 n = fetchClamped(p + ivec2( 0,  2), maxC);
  vec3 o = fetchClamped(p + ivec2( 1,  2), maxC);

  float lb = easuLuma(b), lc = easuLuma(c);
  float le = easuLuma(e), lf = easuLuma(fC), lg = easuLuma(g), lh = easuLuma(h);
  float li = easuLuma(iC), lj = easuLuma(j), lk = easuLuma(k), ll = easuLuma(l);
  float ln = easuLuma(n), lo = easuLuma(o);

  vec2 dir = vec2(0.0);
  float len = 0.0;
  easuSet(dir, len, (1.0 - f.x) * (1.0 - f.y), lb, le, lf, lg, lj);
  easuSet(dir, len, f.x * (1.0 - f.y),         lc, lf, lg, lh, lk);
  easuSet(dir, len, (1.0 - f.x) * f.y,         lf, li, lj, lk, ln);
  easuSet(dir, len, f.x * f.y,                 lg, lj, lk, ll, lo);

  float dir2 = dot(dir, dir);
  dir = dir2 < 1e-6 ? vec2(1.0, 0.0) : dir * inversesqrt(dir2);

  len = len * 0.5;
  len *= len;

  float stretch = 1.0 / max(abs(dir.x), abs(dir.y));
  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
  float lob = 0.5 - 0.29 * len;
  float clp = 1.0 / lob;

  vec3 min4 = min(min(fC, g), min(j, k));
  vec3 max4 = max(max(fC, g), max(j, k));

  vec3 aC = vec3(0.0);
  float aW = 0.0;
  easuTap(aC, aW, vec2( 0.0, -1.0) - f, dir, len2, lob, clp, b);
  easuTap(aC, aW, vec2( 1.0, -1.0) - f, dir, len2, lob, clp, c);
  easuTap(aC, aW, vec2(-1.0,  0.0) - f, dir, len2, lob, clp, e);
  easuTap(aC, aW, vec2( 0.0,  0.0) - f, dir, len2, lob, clp, fC);
  easuTap(aC, aW, vec2( 1.0,  0.0) - f, dir, len2, lob, clp, g);
  easuTap(aC, aW, vec2( 2.0,  0.0) - f, dir, len2, lob, clp, h);
  easuTap(aC, aW, vec2(-1.0,  1.0) - f, dir, len2, lob, clp, iC);
  easuTap(aC, aW, vec2( 0.0,  1.0) - f, dir, len2, lob, clp, j);
  easuTap(aC, aW, vec2( 1.0,  1.0) - f, dir, len2, lob, clp, k);
  easuTap(aC, aW, vec2( 2.0,  1.0) - f, dir, len2, lob, clp, l);
  easuTap(aC, aW, vec2( 0.0,  2.0) - f, dir, len2, lob, clp, n);
  easuTap(aC, aW, vec2( 1.0,  2.0) - f, dir, len2, lob, clp, o);

  fragColor = vec4(clamp(aC / max(aW, 1e-5), min4, max4), 1.0);
}
`;

export const webglFsrRcasFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uInputTex;
uniform float uSharpness;

in vec2 vUv;
out vec4 fragColor;

float rcasLuma(vec3 c) {
  return c.r * 0.299 + c.g * 0.587 + c.b * 0.114;
}

void main() {
  ivec2 dims = textureSize(uInputTex, 0);
  ivec2 maxC = dims - ivec2(1);
  ivec2 p = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), maxC);

  vec3 e = texelFetch(uInputTex, p, 0).rgb;
  if (uSharpness < 0.01) {
    fragColor = vec4(e, 1.0);
    return;
  }

  vec3 b = texelFetch(uInputTex, clamp(p + ivec2( 0, -1), ivec2(0), maxC), 0).rgb;
  vec3 d = texelFetch(uInputTex, clamp(p + ivec2(-1,  0), ivec2(0), maxC), 0).rgb;
  vec3 f = texelFetch(uInputTex, clamp(p + ivec2( 1,  0), ivec2(0), maxC), 0).rgb;
  vec3 h = texelFetch(uInputTex, clamp(p + ivec2( 0,  1), ivec2(0), maxC), 0).rgb;

  float bL = rcasLuma(b), dL = rcasLuma(d), eL = rcasLuma(e), fL = rcasLuma(f), hL = rcasLuma(h);
  float nz = 0.25 * (bL + dL + fL + hL) - eL;
  float rangeL = max(max(max(bL, dL), max(fL, hL)), eL) - min(min(min(bL, dL), min(fL, hL)), eL);
  nz = clamp(abs(nz) / max(rangeL, 1e-4), 0.0, 1.0);
  nz = -0.5 * nz + 1.0;

  vec3 mn4 = min(min(b, d), min(f, h));
  vec3 mx4 = max(max(b, d), max(f, h));
  vec3 hitMin = mn4 / max(4.0 * mx4, vec3(1e-4));
  vec3 hitMax = (vec3(1.0) - mx4) / min(4.0 * mn4 - vec3(4.0), vec3(-1e-4));
  vec3 lobeRGB = max(-hitMin, hitMax);
  float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0));

  float w = lobe * clamp(uSharpness, 0.0, 1.0) * nz;
  float rcpW = 1.0 / (4.0 * w + 1.0);
  vec3 sharp = clamp((w * (b + d + f + h) + e) * rcpW, vec3(0.0), vec3(1.0));
  fragColor = vec4(sharp, 1.0);
}
`;

// ============================================================================
// WebGL2 FXAA 3.11 High Quality Fragment Shader
// ============================================================================
export const webglFxaaFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uInputTex;

in vec2 vUv;
out vec4 fragColor;

float fxaaLuma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  ivec2 dims = textureSize(uInputTex, 0);
  ivec2 maxC = dims - ivec2(1);
  vec2 rcpFrame = 1.0 / vec2(dims);
  vec2 uv = vUv;
  ivec2 p = clamp(ivec2(floor(uv * vec2(dims))), ivec2(0), maxC);

  vec3 rgbM = texelFetch(uInputTex, p, 0).rgb;
  float lumaM = fxaaLuma(rgbM);
  float lumaN = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2( 0,  1), ivec2(0), maxC), 0).rgb);
  float lumaS = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2( 0, -1), ivec2(0), maxC), 0).rgb);
  float lumaW = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2(-1,  0), ivec2(0), maxC), 0).rgb);
  float lumaE = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2( 1,  0), ivec2(0), maxC), 0).rgb);

  float rangeMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
  float rangeMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
  float range = rangeMax - rangeMin;

  if (range < max(0.0312, rangeMax * 0.125)) {
    fragColor = vec4(rgbM, 1.0);
    return;
  }

  float lumaNW = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2(-1,  1), ivec2(0), maxC), 0).rgb);
  float lumaNE = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2( 1,  1), ivec2(0), maxC), 0).rgb);
  float lumaSW = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2(-1, -1), ivec2(0), maxC), 0).rgb);
  float lumaSE = fxaaLuma(texelFetch(uInputTex, clamp(p + ivec2( 1, -1), ivec2(0), maxC), 0).rgb);

  float lumaNS = lumaN + lumaS;
  float lumaWE = lumaW + lumaE;
  float lumaNWSW = lumaNW + lumaSW;
  float lumaNESE = lumaNE + lumaSE;
  float lumaNWNE = lumaNW + lumaNE;
  float lumaSWSE = lumaSW + lumaSE;

  float subpixAvg = (2.0 * (lumaNS + lumaWE) + lumaNWSW + lumaNESE) * (1.0 / 12.0);
  float subpixClamped = clamp(abs(subpixAvg - lumaM) / range, 0.0, 1.0);
  float subpixSmooth = (-2.0 * subpixClamped + 3.0) * subpixClamped * subpixClamped;
  float subpixBlend = subpixSmooth * subpixSmooth * 0.75;

  float edgeH = abs(-2.0 * lumaW + lumaNWSW) + abs(-2.0 * lumaM + lumaNS) * 2.0 + abs(-2.0 * lumaE + lumaNESE);
  float edgeV = abs(-2.0 * lumaN + lumaNWNE) + abs(-2.0 * lumaM + lumaWE) * 2.0 + abs(-2.0 * lumaS + lumaSWSE);
  bool isHorz = edgeH >= edgeV;

  float luma1 = isHorz ? lumaS : lumaW;
  float luma2 = isHorz ? lumaN : lumaE;
  float grad1 = abs(luma1 - lumaM);
  float grad2 = abs(luma2 - lumaM);
  bool is1Steepest = grad1 >= grad2;
  float gradScaled = 0.25 * max(grad1, grad2);

  float stepLen = isHorz ? rcpFrame.y : rcpFrame.x;
  float lumaLocalAvg;
  if (is1Steepest) {
    stepLen = -stepLen;
    lumaLocalAvg = 0.5 * (luma1 + lumaM);
  } else {
    lumaLocalAvg = 0.5 * (luma2 + lumaM);
  }

  vec2 currUv = uv;
  if (isHorz) currUv.y += stepLen * 0.5;
  else currUv.x += stepLen * 0.5;

  vec2 off = isHorz ? vec2(rcpFrame.x, 0.0) : vec2(0.0, rcpFrame.y);
  vec2 uv1 = currUv - off;
  vec2 uv2 = currUv + off;

  float lumaEnd1 = fxaaLuma(texture(uInputTex, uv1).rgb) - lumaLocalAvg;
  float lumaEnd2 = fxaaLuma(texture(uInputTex, uv2).rgb) - lumaLocalAvg;
  bool reached1 = abs(lumaEnd1) >= gradScaled;
  bool reached2 = abs(lumaEnd2) >= gradScaled;

  const float steps[10] = float[10](1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
  for (int i = 0; i < 10; i++) {
    if (reached1 && reached2) break;
    float s = steps[i];
    if (!reached1) {
      uv1 -= off * s;
      lumaEnd1 = fxaaLuma(texture(uInputTex, uv1).rgb) - lumaLocalAvg;
      reached1 = abs(lumaEnd1) >= gradScaled;
    }
    if (!reached2) {
      uv2 += off * s;
      lumaEnd2 = fxaaLuma(texture(uInputTex, uv2).rgb) - lumaLocalAvg;
      reached2 = abs(lumaEnd2) >= gradScaled;
    }
  }

  float dist1 = isHorz ? (uv.x - uv1.x) : (uv.y - uv1.y);
  float dist2 = isHorz ? (uv2.x - uv.x) : (uv2.y - uv.y);
  bool isDir1 = dist1 < dist2;
  float distMin = min(dist1, dist2);
  float edgeThickness = max(dist1 + dist2, 1e-6);

  bool isLumaCenterSmaller = lumaM < lumaLocalAvg;
  bool correctVar = ((isDir1 ? lumaEnd1 : lumaEnd2) < 0.0) != isLumaCenterSmaller;
  float pixelOff = -distMin / edgeThickness + 0.5;
  float finalOffset = max(correctVar ? pixelOff : 0.0, subpixBlend);

  vec2 finalUv = uv;
  if (isHorz) finalUv.y += finalOffset * stepLen;
  else finalUv.x += finalOffset * stepLen;

  fragColor = vec4(texture(uInputTex, finalUv).rgb, 1.0);
}
`;

// ============================================================================
// WebGL2 SMAA 1x (3-Pass Subpixel Morphological Anti-Aliasing)
// ============================================================================
export const webglSmaaEdgeFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uColorTex;

in vec2 vUv;
out vec4 fragColor;

float maxComp3(vec3 v) {
  return max(v.r, max(v.g, v.b));
}

void main() {
  ivec2 dims = textureSize(uColorTex, 0);
  ivec2 maxC = dims - ivec2(1);
  ivec2 p = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), maxC);

  vec3 c  = texelFetch(uColorTex, p, 0).rgb;
  vec3 cL = texelFetch(uColorTex, clamp(p + ivec2(-1,  0), ivec2(0), maxC), 0).rgb;
  vec3 cT = texelFetch(uColorTex, clamp(p + ivec2( 0, -1), ivec2(0), maxC), 0).rgb;

  float dL = maxComp3(abs(c - cL));
  float dT = maxComp3(abs(c - cT));

  const float threshold = 0.065;
  float eL = dL >= threshold ? 1.0 : 0.0;
  float eT = dT >= threshold ? 1.0 : 0.0;

  if (eL + eT > 0.0) {
    vec3 cR  = texelFetch(uColorTex, clamp(p + ivec2( 1,  0), ivec2(0), maxC), 0).rgb;
    vec3 cB  = texelFetch(uColorTex, clamp(p + ivec2( 0,  1), ivec2(0), maxC), 0).rgb;
    vec3 cL2 = texelFetch(uColorTex, clamp(p + ivec2(-2,  0), ivec2(0), maxC), 0).rgb;
    vec3 cT2 = texelFetch(uColorTex, clamp(p + ivec2( 0, -2), ivec2(0), maxC), 0).rgb;

    float dR  = maxComp3(abs(c - cR));
    float dB  = maxComp3(abs(c - cB));
    float dL2 = maxComp3(abs(cL - cL2));
    float dT2 = maxComp3(abs(cT - cT2));

    float maxDelta = max(max(max(dL, dT), max(dR, dB)), max(dL2, dT2));
    if (dL < 0.5 * maxDelta) eL = 0.0;
    if (dT < 0.5 * maxDelta) eT = 0.0;
  }

  fragColor = vec4(eL, eT, 0.0, 1.0);
}
`;

export const webglSmaaWeightFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uEdgesTex;

in vec2 vUv;
out vec4 fragColor;

vec2 loadEdge(ivec2 p, ivec2 maxC) {
  if (p.x < 0 || p.y < 0 || p.x > maxC.x || p.y > maxC.y) return vec2(0.0);
  return texelFetch(uEdgesTex, p, 0).rg;
}

float positiveTrapezoidArea(float a, float b) {
  if (a <= 0.0 && b <= 0.0) return 0.0;
  if (a >= 0.0 && b >= 0.0) return 0.5 * (a + b);
  float posVal = max(a, b);
  return 0.5 * (posVal * posVal) / max(abs(a) + abs(b), 1e-5);
}

vec2 evalSmaaArea(float d1, float d2, float yL, float yR) {
  float L = d1 + d2 + 1.0;
  if (L <= 0.5 || (abs(yL) < 1e-4 && abs(yR) < 1e-4)) return vec2(0.0);

  float a, b;
  if (yL * yR > 0.0) {
    float halfL = max(0.5 * L, 0.5);
    float t0 = clamp(min(d1, L - d1) / halfL, 0.0, 1.0);
    float t1 = clamp(min(d1 + 1.0, L - (d1 + 1.0)) / halfL, 0.0, 1.0);
    a = yL * (1.0 - t0);
    b = yL * (1.0 - t1);
  } else {
    float invL = 1.0 / L;
    a = mix(yL, yR, d1 * invL);
    b = mix(yL, yR, (d1 + 1.0) * invL);
  }

  return vec2(
    clamp(positiveTrapezoidArea(a, b), 0.0, 0.5),
    clamp(positiveTrapezoidArea(-a, -b), 0.0, 0.5)
  );
}

void main() {
  ivec2 dims = textureSize(uEdgesTex, 0);
  ivec2 maxC = dims - ivec2(1);
  ivec2 p = clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), maxC);
  vec2 e = loadEdge(p, maxC);
  vec4 weights = vec4(0.0);

  const int maxSteps = 16;

  if (e.g > 0.5) {
    int dLeft = 0;
    for (int i = 1; i <= maxSteps; i++) {
      if (loadEdge(p + ivec2(-i, 0), maxC).g > 0.5) dLeft = i;
      else break;
    }
    int dRight = 0;
    for (int i = 1; i <= maxSteps; i++) {
      if (loadEdge(p + ivec2(i, 0), maxC).g > 0.5) dRight = i;
      else break;
    }

    int leftX = p.x - dLeft;
    int rightX = p.x + dRight + 1;
    float eL_neg = loadEdge(ivec2(leftX,  p.y - 1), maxC).r;
    float eL_pos = loadEdge(ivec2(leftX,  p.y),     maxC).r;
    float eR_neg = loadEdge(ivec2(rightX, p.y - 1), maxC).r;
    float eR_pos = loadEdge(ivec2(rightX, p.y),     maxC).r;

    vec2 area = evalSmaaArea(float(dLeft), float(dRight), 0.5 * (eL_pos - eL_neg), 0.5 * (eR_pos - eR_neg));
    weights.x = area.x;
    weights.y = area.y;
  }

  if (e.r > 0.5) {
    int dNeg = 0;
    for (int i = 1; i <= maxSteps; i++) {
      if (loadEdge(p + ivec2(0, -i), maxC).r > 0.5) dNeg = i;
      else break;
    }
    int dPos = 0;
    for (int i = 1; i <= maxSteps; i++) {
      if (loadEdge(p + ivec2(0, i), maxC).r > 0.5) dPos = i;
      else break;
    }

    int negY = p.y - dNeg;
    int posY = p.y + dPos + 1;
    float eN_left  = loadEdge(ivec2(p.x - 1, negY), maxC).g;
    float eN_right = loadEdge(ivec2(p.x,     negY), maxC).g;
    float eP_left  = loadEdge(ivec2(p.x - 1, posY), maxC).g;
    float eP_right = loadEdge(ivec2(p.x,     posY), maxC).g;

    vec2 area = evalSmaaArea(float(dNeg), float(dPos), 0.5 * (eN_right - eN_left), 0.5 * (eP_right - eP_left));
    weights.z = area.x;
    weights.w = area.y;
  }

  fragColor = weights;
}
`;

export const webglSmaaBlendFragmentShader = /* glsl */ `
precision highp float;

uniform sampler2D uColorTex;
uniform sampler2D uWeightsTex;

in vec2 vUv;
out vec4 fragColor;

void main() {
  ivec2 dims = textureSize(uColorTex, 0);
  ivec2 maxC = dims - ivec2(1);
  vec2 rcp = 1.0 / vec2(dims);
  ivec2 p = clamp(ivec2(floor(vUv * vec2(dims))), ivec2(0), maxC);
  vec2 uv = vUv;

  vec4 wCurr = texelFetch(uWeightsTex, p, 0);
  vec4 wPosY = texelFetch(uWeightsTex, clamp(p + ivec2(0, 1), ivec2(0), maxC), 0);
  vec4 wPosX = texelFetch(uWeightsTex, clamp(p + ivec2(1, 0), ivec2(0), maxC), 0);

  vec4 a = vec4(wPosX.w, wPosY.y, wCurr.z, wCurr.x);
  if (dot(a, vec4(1.0)) < 1e-5) {
    fragColor = vec4(texelFetch(uColorTex, p, 0).rgb, 1.0);
    return;
  }

  bool horiz = max(a.x, a.z) > max(a.y, a.w);
  vec2 blendWeights;
  vec2 uvA = uv;
  vec2 uvB = uv;

  if (horiz) {
    blendWeights = vec2(a.x, a.z);
    uvA.x += a.x * rcp.x;
    uvB.x -= a.z * rcp.x;
  } else {
    blendWeights = vec2(a.y, a.w);
    uvA.y += a.y * rcp.y;
    uvB.y -= a.w * rcp.y;
  }

  vec2 wNorm = blendWeights / max(blendWeights.x + blendWeights.y, 1e-5);
  vec3 colA = texture(uColorTex, uvA).rgb;
  vec3 colB = texture(uColorTex, uvB).rgb;
  fragColor = vec4(colA * wNorm.x + colB * wNorm.y, 1.0);
}
`;
