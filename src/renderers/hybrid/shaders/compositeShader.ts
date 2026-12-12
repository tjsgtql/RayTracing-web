/**
 * Pass 4: WebGPU Hybrid PBR Composite & ACES Display Render Shader
 * Combines:
 *   - Hardware-rasterized G-Buffer (WorldPos, Normal, Roughness, Albedo, Metalness, Emissive)
 *   - Denoised RT Soft Shadows (modulating analytical GGX direct lighting)
 *   - Denoised RT Ambient Occlusion (modulating indirect & contact crevices)
 *   - Denoised RT Global Illumination (with Joint Bilateral Upsample when GI runs at half-res)
 *   - Denoised RT Specular Reflections (with Fresnel weighting & bilateral upsample)
 *   - Analytical main area light sphere (depth-tested against G-Buffer linear depth)
 *   - Feature isolation debug views + ACES Filmic Tone Mapping + sRGB output
 */
export const hybridCompositeWGSL = /* wgsl */ `
const PI : f32 = 3.14159265358979323846;
const INV_PI : f32 = 0.31830988618379067154;

struct CompositeUniforms {
  cameraWorld    : mat4x4<f32>,
  cameraInvProj  : mat4x4<f32>,
  shadowViewProj : mat4x4<f32>,
  lightPos_rad   : vec4<f32>, // point: xyz=pos, w=radius; sun: xyz=dirToSun, w=angularRadiusRad
  lightCol_int   : vec4<f32>, // rgb = linearColor, w = intensity
  resInfo        : vec4<u32>, // xy = fullRes, zw = giRes
  toggles        : vec4<u32>, // x = shadowMode (0=off,1=RT,2=Raster), y = enableAO, z = enableGI, w = specMode (0=off,1=RT,2=RasterEnv)
  view_scene     : vec4<u32>, // x = viewMode (0..5), y = lightType (0=point, 1=sun), z = skyMode (0=studio, 1=daylight), w = cloudCoverage*1000
  params         : vec4<f32>, // x = aoStrength, y = giIntensity, z = envIntensity, w = exposure
  shadowParams   : vec4<f32>, // x = dirTexelSize, y = dirBias, z = pointNear, w = pointFar
};

struct MaterialData {
  albedoRoughness   : vec4<f32>,
  emissiveMetalness : vec4<f32>,
  atlasRect         : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uComp     : CompositeUniforms;
@group(0) @binding(1) var uGPosDepth         : texture_2d<f32>;
@group(0) @binding(2) var uGNormalRough      : texture_2d<f32>;
@group(0) @binding(3) var uGAlbedoMat        : texture_2d<f32>;
@group(0) @binding(4) var<storage, read> uMaterials : array<MaterialData>;
@group(0) @binding(5) var uShadowAoTex       : texture_2d<f32>;
@group(0) @binding(6) var uGiTex             : texture_2d<f32>;
@group(0) @binding(7) var uSpecTex           : texture_2d<f32>;
@group(0) @binding(8) var uDirShadowMap      : texture_depth_2d;
@group(0) @binding(9) var uPointShadowCube   : texture_depth_cube;
@group(0) @binding(10) var uShadowSampler    : sampler_comparison;

struct VSOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv        : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VSOut {
  // Fullscreen triangle covering NDC [-1, 1]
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

// --- PBR GGX Direct Illumination ---
fn fresnelSchlick(cosTheta : f32, F0 : vec3<f32>) -> vec3<f32> {
  let m = clamp(1.0 - cosTheta, 0.0, 1.0);
  let m2 = m * m;
  return F0 + (vec3<f32>(1.0) - F0) * (m2 * m2 * m);
}

fn fresnelSchlickRoughness(cosTheta : f32, F0 : vec3<f32>, roughness : f32) -> vec3<f32> {
  let m = clamp(1.0 - cosTheta, 0.0, 1.0);
  let m2 = m * m;
  return F0 + (max(vec3<f32>(1.0 - roughness), F0) - F0) * (m2 * m2 * m);
}

fn distributionGGX(NdotH : f32, alpha : f32) -> f32 {
  let a2 = alpha * alpha;
  let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-7);
}

fn geometrySchlickGGX(NdotV : f32, alpha : f32) -> f32 {
  let k = (alpha * alpha) * 0.5;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-7);
}

fn geometrySmith(NdotV : f32, NdotL : f32, alpha : f32) -> f32 {
  return geometrySchlickGGX(NdotV, alpha) * geometrySchlickGGX(NdotL, alpha);
}

fn evalDirectAreaLightGGX(
  worldPos : vec3<f32>, N : vec3<f32>, V : vec3<f32>,
  albedo : vec3<f32>, roughness : f32, metalness : f32
) -> vec3<f32> {
  let isSun = uComp.view_scene.y == 1u;
  var L : vec3<f32>;
  var irradiance : vec3<f32>;
  var alphaBroaden : f32;

  if (isSun) {
    L = normalize(uComp.lightPos_rad.xyz);
    irradiance = uComp.lightCol_int.rgb * uComp.lightCol_int.w;
    alphaBroaden = max(uComp.lightPos_rad.w, 0.004) * 0.5;
  } else {
    let lightPos = uComp.lightPos_rad.xyz;
    let R = max(uComp.lightPos_rad.w, 0.02);
    let toLight = lightPos - worldPos;
    let dist2 = max(dot(toLight, toLight), R * R);
    let dist = sqrt(dist2);
    L = toLight / dist;
    // Match PathTracer spherical light flux: L_e * Omega ~= (color * intensity) / dist^2
    irradiance = (uComp.lightCol_int.rgb * uComp.lightCol_int.w) / dist2;
    alphaBroaden = R / (2.0 * dist);
  }

  let NdotL = max(dot(N, L), 0.0);
  if (NdotL <= 0.0) { return vec3<f32>(0.0); }

  let NdotV = max(dot(N, V), 1e-4);
  let H = normalize(V + L);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  // Representative area-light roughness broadening (Karis 2013) for smooth specular highlight
  let alpha = max(roughness * roughness, 0.002);
  let alphaSpec = clamp(alpha + alphaBroaden, 0.002, 1.0);
  let specEnergyNorm = (alpha * alpha) / (alphaSpec * alphaSpec);

  let F0 = mix(vec3<f32>(0.04), albedo, metalness);
  let F = fresnelSchlick(VdotH, F0);
  let D = distributionGGX(NdotH, alphaSpec) * specEnergyNorm;
  let G = geometrySmith(NdotV, NdotL, alpha);

  let spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-6);
  let kD = (vec3<f32>(1.0) - F) * (1.0 - metalness);
  let diff = kD * albedo * INV_PI;

  return (diff + spec) * irradiance * NdotL;
}

// Joint Bilateral Upsample for Half-Res RT GI / Specular using Full-Res G-Buffer WorldPos, Normal & Material
fn sampleBilateral(
  sigTex : texture_2d<f32>,
  uv : vec2<f32>,
  fullCoord : vec2<i32>,
  centerPos : vec3<f32>,
  centerN : vec3<f32>,
  centerD : f32,
  centerMat : f32
) -> vec3<f32> {
  let fullRes = uComp.resInfo.xy;
  let sigRes = textureDimensions(sigTex);

  if (fullRes.x == sigRes.x && fullRes.y == sigRes.y) {
    return textureLoad(sigTex, fullCoord, 0).rgb;
  }

  let sigResF = vec2<f32>(sigRes);
  let sigResI = vec2<i32>(sigRes);
  let fullResF = vec2<f32>(fullRes);
  let fullResI = vec2<i32>(fullRes);

  // Align bilateral lookup to the actual half-res sample center (fullCoord mapped back)
  let sigPos = uv * sigResF - vec2<f32>(0.5);
  let base = vec2<i32>(floor(sigPos));
  let f = fract(sigPos);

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

  var sumVal = vec3<f32>(0.0);
  var sumW = 0.0;

  for (var i = 0; i < 4; i += 1) {
    let sc = clamp(base + offsets[i], vec2<i32>(0), sigResI - vec2<i32>(1));
    let sUv = (vec2<f32>(sc) + 0.5) / sigResF;
    let fc = clamp(vec2<i32>(floor(sUv * fullResF)), vec2<i32>(0), fullResI - vec2<i32>(1));

    let sPD = textureLoad(uGPosDepth, fc, 0);
    if (sPD.w <= 0.0) { continue; }
    let sN = normalize(textureLoad(uGNormalRough, fc, 0).xyz);
    let sMat = textureLoad(uGAlbedoMat, fc, 0).w;

    let wN = pow(max(0.0, dot(centerN, sN)), 128.0);
    let planeDist = abs(dot(centerPos - sPD.xyz, centerN));
    let wZ = exp(-(abs(centerD - sPD.w) + planeDist * 4.0) / (0.06 * max(centerD, 0.25) + 1e-4));
    let wM = select(0.0, 1.0, abs(sMat - centerMat) < 0.5);

    let w = bWeights[i] * wN * wZ * wM;
    sumVal += textureLoad(sigTex, sc, 0).rgb * w;
    sumW += w;
  }

  if (sumW > 1e-4) {
    return sumVal / sumW;
  }

  // 3x3 valid-neighbor fallback so edge pixels never grab dark floor/background taps
  let centerSig = clamp(vec2<i32>(round(sigPos)), vec2<i32>(0), sigResI - vec2<i32>(1));
  var fbVal = vec3<f32>(0.0);
  var fbW = 0.0;
  for (var dy = -1; dy <= 1; dy += 1) {
    for (var dx = -1; dx <= 1; dx += 1) {
      let sc = clamp(centerSig + vec2<i32>(dx, dy), vec2<i32>(0), sigResI - vec2<i32>(1));
      let sUv = (vec2<f32>(sc) + 0.5) / sigResF;
      let fc = clamp(vec2<i32>(floor(sUv * fullResF)), vec2<i32>(0), fullResI - vec2<i32>(1));
      let sPD = textureLoad(uGPosDepth, fc, 0);
      if (sPD.w <= 0.0) { continue; }
      let sN = normalize(textureLoad(uGNormalRough, fc, 0).xyz);
      let sMat = textureLoad(uGAlbedoMat, fc, 0).w;
      if (abs(sMat - centerMat) > 0.5 || dot(centerN, sN) < 0.7) { continue; }
      let w = pow(max(0.0, dot(centerN, sN)), 16.0);
      fbVal += textureLoad(sigTex, sc, 0).rgb * w;
      fbW += w;
    }
  }
  if (fbW > 1e-4) {
    return fbVal / fbW;
  }
  return textureLoad(sigTex, centerSig, 0).rgb;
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
  for (var i = 0; i < 5; i += 1) {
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

fn evalSky(dir : vec3<f32>) -> vec3<f32> {
  if (uComp.view_scene.z == 1u) {
    let sunDir = normalize(uComp.lightPos_rad.xyz);
    let sunCol = uComp.lightCol_int.rgb;
    let y = clamp(dir.y, 0.0, 1.0);
    let coverage = clamp(f32(uComp.view_scene.w) * 0.001, 0.0, 1.0);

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

      if (uComp.view_scene.y == 1u) {
        let angRad = max(uComp.lightPos_rad.w, 0.008);
        let cosDisc = cos(angRad);
        let disc = smoothstep(cosDisc - 0.0008, cosDisc, sunCos);
        sky += sunCol * disc * 6.5 * (1.0 - totalCloud * 0.85);
      }
    }

    return sky * uComp.params.z;
  }

  let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  let sky = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(0.14, 0.19, 0.28), t);
  return sky * uComp.params.z;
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

fn acesFilm(x : vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sampleRasterShadow(worldPos : vec3<f32>, N : vec3<f32>) -> f32 {
  let isSun = uComp.view_scene.y == 1u;
  if (isSun) {
    let L = normalize(uComp.lightPos_rad.xyz);
    let ndl = dot(N, L);
    if (ndl <= 0.0) { return 0.0; }

    let normalOffset = select(0.03, 0.35, uComp.view_scene.z == 1u) * (1.0 - ndl * 0.6);
    let p = worldPos + N * normalOffset;
    let clip = uComp.shadowViewProj * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    if (uv.x <= 0.002 || uv.x >= 0.998 || uv.y <= 0.002 || uv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
      return 1.0;
    }

    let texel = uComp.shadowParams.x * 1.4;
    let bias = uComp.shadowParams.y * (1.0 + 1.2 * (1.0 - ndl));
    let refZ = ndc.z - bias;

    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy += 1) {
      for (var dx = -1; dx <= 1; dx += 1) {
        let tapUv = uv + vec2<f32>(f32(dx), f32(dy)) * texel;
        sum += textureSampleCompareLevel(uDirShadowMap, uShadowSampler, tapUv, refZ);
      }
    }
    return sum / 9.0;
  }

  // Omnidirectional Point Light Cube Shadow Map with soft 5-tap PCF
  let lightPos = uComp.lightPos_rad.xyz;
  let toL = lightPos - worldPos;
  let ndl = dot(N, normalize(toL));
  if (ndl <= 0.0) { return 0.0; }

  let p = worldPos + N * (0.035 * (1.0 - ndl * 0.5));
  let lightToFrag = p - lightPos;
  let absV = abs(lightToFrag);
  let localZ = max(absV.x, max(absV.y, absV.z));
  let nearP = uComp.shadowParams.z;
  let farP = uComp.shadowParams.w;
  if (localZ <= nearP || localZ >= farP) {
    return 1.0;
  }

  let refZ = (farP / (farP - nearP)) * (1.0 - nearP / localZ) - 0.0022;
  let spread = 0.018 * localZ;

  var vis = textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag, refZ);
  vis += textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag + vec3<f32>(spread, 0.0, 0.0), refZ);
  vis += textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag - vec3<f32>(spread, 0.0, 0.0), refZ);
  vis += textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag + vec3<f32>(0.0, spread, 0.0), refZ);
  vis += textureSampleCompareLevel(uPointShadowCube, uShadowSampler, lightToFrag + vec3<f32>(0.0, 0.0, spread), refZ);
  return vis * 0.2;
}

fn evalRasterEnvSpecular(
  N : vec3<f32>, V : vec3<f32>, roughness : f32, giIrr : vec3<f32>
) -> vec3<f32> {
  let R = reflect(-V, N);
  let roughT = smoothstep(0.08, 0.82, roughness);

  if (uComp.view_scene.z == 1u) {
    // Outdoor daylight: blend procedural sunny sky reflection with DDGI probe bounce by roughness
    let skyRefl = evalSky(R);
    let skyAtten = mix(0.42, 1.0, smoothstep(-0.25, 0.35, R.y));
    return mix(skyRefl * skyAtten, giIrr, roughT);
  }

  // Indoor studio: probe irradiance carries wall color bleeding + soft upward/room sheen
  let roomBase = max(giIrr * 1.15, vec3<f32>(0.02));
  let ceilingTint = mix(vec3<f32>(0.65), vec3<f32>(1.35), clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
  return mix(roomBase * ceilingTint, giIrr, roughT);
}

fn toSRGB(linear : vec3<f32>) -> vec3<f32> {
  return pow(max(linear, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let fullRes = vec2<i32>(uComp.resInfo.xy);
  let coord = clamp(vec2<i32>(floor(in.uv * vec2<f32>(fullRes))), vec2<i32>(0), fullRes - vec2<i32>(1));

  // Primary camera ray for sky & analytical area light sphere
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let camOrigin = (uComp.cameraWorld * vec4<f32>(0.0, 0.0, 0.0, 1.0)).xyz;
  var rayTarget = uComp.cameraInvProj * vec4<f32>(ndc, 0.5, 1.0);
  rayTarget /= rayTarget.w;
  let rayDir = normalize((uComp.cameraWorld * rayTarget).xyz - camOrigin);

  let posDepth = textureLoad(uGPosDepth, coord, 0);
  let hitGeo = posDepth.w > 0.0;
  let geoDist = select(1e20, posDepth.w, hitGeo);

  // Analytical depth-tested light sphere rendering (point light mode only)
  let isSun = uComp.view_scene.y == 1u;
  let lightPos = uComp.lightPos_rad.xyz;
  let R = max(uComp.lightPos_rad.w, 0.02);
  let lightDist = select(intersectSphere(camOrigin, rayDir, lightPos, R), -1.0, isSun);
  let hitLight = !isSun && lightDist > 0.0 && lightDist < geoDist;

  let viewMode = uComp.view_scene.x;
  let exposure = uComp.params.w;

  if (hitLight) {
    if (viewMode == 1u || viewMode == 2u || viewMode == 5u) {
      return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    if (viewMode == 3u || viewMode == 4u) {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let lightRad = (uComp.lightCol_int.rgb * uComp.lightCol_int.w) / (PI * R * R);
    return vec4<f32>(toSRGB(acesFilm(lightRad * exposure)), 1.0);
  }

  if (!hitGeo) {
    if (viewMode == 1u || viewMode == 2u) {
      return vec4<f32>(0.12, 0.12, 0.12, 1.0);
    }
    if (viewMode == 3u || viewMode == 4u) {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let sky = evalSky(rayDir);
    return vec4<f32>(toSRGB(acesFilm(sky * exposure)), 1.0);
  }

  let worldPos = posDepth.xyz;
  let linearDepth = posDepth.w;
  let normRough = textureLoad(uGNormalRough, coord, 0);
  let N = normalize(normRough.xyz);
  let roughness = clamp(normRough.w, 0.04, 1.0);
  let albedoMat = textureLoad(uGAlbedoMat, coord, 0);
  let albedo = albedoMat.rgb;
  let matId = albedoMat.w;
  let matIdx = u32(max(matId - 1.0, 0.0) + 0.5);
  let matData = uMaterials[matIdx];
  let emissive = matData.emissiveMetalness.rgb;
  let metalness = clamp(matData.emissiveMetalness.a, 0.0, 1.0);

  // --- View Mode 5: 4-Quadrant G-Buffer Debug (TL: Albedo, TR: Normal, BL: Depth, BR: Roughness/Metal) ---
  if (viewMode == 5u) {
    if (in.uv.x < 0.5 && in.uv.y < 0.5) {
      return vec4<f32>(toSRGB(albedo), 1.0);
    } else if (in.uv.x >= 0.5 && in.uv.y < 0.5) {
      return vec4<f32>(N * 0.5 + 0.5, 1.0);
    } else if (in.uv.x < 0.5 && in.uv.y >= 0.5) {
      let depthNorm = select(14.0, 360.0, uComp.view_scene.z == 1u);
      let dVis = clamp(1.0 - linearDepth / depthNorm, 0.0, 1.0);
      return vec4<f32>(vec3<f32>(dVis), 1.0);
    } else {
      return vec4<f32>(roughness, metalness, 0.15, 1.0);
    }
  }

  // Use Joint Bilateral Upsample for Shadow+AO too (zero-cost direct load at 1.0x,
  // and edge-preserving bilateral upsample when Half-Res All-RT mode runs Shadow+AO at 0.5x!)
  let shadowAo = sampleBilateral(uShadowAoTex, in.uv, coord, worldPos, N, linearDepth, matId);
  var rtShadow = 1.0;
  if (uComp.toggles.x == 1u) {
    rtShadow = clamp(shadowAo.r, 0.0, 1.0);
  } else if (uComp.toggles.x == 2u) {
    rtShadow = sampleRasterShadow(worldPos, N);
  }
  let rtAO = select(1.0, clamp(shadowAo.g, 0.0, 1.0), uComp.toggles.y != 0u);

  // --- View Mode 1: RT Soft Shadows Only ---
  if (viewMode == 1u) {
    let toL = select(normalize(lightPos - worldPos), normalize(lightPos), isSun);
    let ndl = max(dot(N, toL), 0.0);
    let vis = rtShadow * (0.25 + 0.75 * ndl);
    return vec4<f32>(toSRGB(vec3<f32>(vis)), 1.0);
  }

  // --- View Mode 2: RT Ambient Occlusion Only ---
  if (viewMode == 2u) {
    return vec4<f32>(toSRGB(vec3<f32>(rtAO)), 1.0);
  }

  let giIrr = select(
    vec3<f32>(0.0),
    max(sampleBilateral(uGiTex, in.uv, coord, worldPos, N, linearDepth, matId), vec3<f32>(0.0)),
    uComp.toggles.z != 0u
  );

  // --- View Mode 3: RT GI Only ---
  if (viewMode == 3u) {
    let giDisplay = albedo * (1.0 - metalness) * giIrr * uComp.params.y;
    return vec4<f32>(toSRGB(acesFilm(giDisplay * exposure)), 1.0);
  }

  let V = normalize(camOrigin - worldPos);
  let NdotV = max(dot(N, V), 1e-4);
  let F0 = mix(vec3<f32>(0.04), albedo, metalness);
  let Fenv = fresnelSchlickRoughness(NdotV, F0, roughness);

  var specIrr = vec3<f32>(0.0);
  if (uComp.toggles.w == 1u) {
    specIrr = max(sampleBilateral(uSpecTex, in.uv, coord, worldPos, N, linearDepth, matId), vec3<f32>(0.0));
  } else if (uComp.toggles.w == 2u) {
    specIrr = evalRasterEnvSpecular(N, V, roughness, giIrr * uComp.params.y);
  }

  // --- View Mode 4: RT Specular Reflection Only ---
  if (viewMode == 4u) {
    return vec4<f32>(toSRGB(acesFilm(specIrr * Fenv * exposure)), 1.0);
  }

  // --- View Mode 0: Full Hybrid PBR Composite ---
  // 1. Direct analytical GGX PBR modulated by RT Soft Shadows
  let direct = evalDirectAreaLightGGX(worldPos, N, V, albedo, roughness, metalness) * rtShadow;

  // 2. AO modulation (physical contact darkening applied to indirect & fallback ambient)
  let aoStrength = uComp.params.x;
  let aoFactor = mix(1.0, rtAO, aoStrength);

  // 3. Diffuse indirect: RT GI (if enabled) or minimal constant fallback ambient (if GI toggled off)
  let kDenv = (vec3<f32>(1.0) - Fenv) * (1.0 - metalness);
  var indirectDiffuse = vec3<f32>(0.0);
  if (uComp.toggles.z != 0u) {
    indirectDiffuse = kDenv * albedo * giIrr * uComp.params.y * aoFactor;
  } else {
    // Fallback ambient so toggling GI off clearly demonstrates the loss of GI bounce & color bleeding
    let hemi = select(
      mix(vec3<f32>(0.035), vec3<f32>(0.085), N.y * 0.5 + 0.5),
      mix(vec3<f32>(0.11, 0.11, 0.10), vec3<f32>(0.26, 0.34, 0.48), N.y * 0.5 + 0.5) * uComp.params.z,
      uComp.view_scene.z == 1u
    );
    indirectDiffuse = kDenv * albedo * hemi * aoFactor;
  }

  // 4. Specular indirect: RT Specular reflection modulated by Fresnel.
  // Skip diffuse AO darkening on near-mirror glass/chrome (roughness < 0.12) because traceSpecular
  // already traces exact BVH visibility for mirror rays — applying diffuse AO would double-occlude recessed windows!
  let specAoWeight = aoStrength * 0.65 * smoothstep(0.06, 0.35, roughness);
  let specAO = mix(1.0, clamp(rtAO * 1.15, 0.25, 1.0), specAoWeight);
  let indirectSpecular = Fenv * specIrr * specAO;

  let totalLinear = emissive + direct + indirectDiffuse + indirectSpecular;
  return vec4<f32>(toSRGB(acesFilm(totalLinear * exposure)), 1.0);
}
`;
