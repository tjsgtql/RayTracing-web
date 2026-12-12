import { BVHShaderGLSL } from 'three-mesh-bvh';

export const fullScreenVertexShader = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const pathTraceFragmentShader = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp isampler2D;
precision highp usampler2D;

#define PI 3.14159265358979323846
#define INV_PI 0.31830988618379067154
#define BVH_STACK_DEPTH 64
#define EPSILON 1e-4

${BVHShaderGLSL.bvh_struct_definitions}
${BVHShaderGLSL.common_functions}
${BVHShaderGLSL.bvh_ray_functions}

uniform BVH uBvh;
uniform sampler2D uNormalTex;
uniform sampler2D uUvTex;
uniform sampler2D uMatIndexTex;
uniform sampler2D uMaterialsTex;
uniform sampler2D uAlbedoAtlasTex;

uniform mat4 uCameraWorldMatrix;
uniform mat4 uCameraInvProjMatrix;
uniform vec2 uResolution;
uniform int uFrame;
uniform int uSamplesPerFrame;
uniform int uMaxBounces;
uniform int uRenderMode; // 0: Full, 1: RT Shadow, 2: RT AO, 3: RT GI Only, 4: Direct Only, 5: Albedo/Normal
uniform bool uEnableJitter;

uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightIntensity;
uniform float uLightRadius;

uniform float uAoRadius;
uniform float uAoBlend;
uniform float uEnvIntensity;
uniform float uFireflyClamp;

in vec2 vUv;

// MRT Outputs:
// 0: Demodulated irradiance (.rgb) + geometry hit flag (.a: 1 = geo, 0 = sky/light)
// 1: World shading normal (.xyz) + linear ray hit distance (.w, -1 = background)
// 2: Demodulation albedo (.rgb) + encoded material ID (.a)
layout(location = 0) out vec4 outIrradiance;
layout(location = 1) out vec4 outNormalDepth;
layout(location = 2) out vec4 outAlbedo;

// --- PCG Random Number Generator ---
uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float rand(inout uint seed) {
  seed = pcgHash(seed);
  return float(seed) * (1.0 / 4294967296.0);
}

// --- Spatio-Temporal Blue-Noise-like Low Discrepancy Sequence (IGN + R2) ---
// Interleaved Gradient Noise (Jimenez 2014) pushes spatial error to high frequencies
// so Atrous / SVGF filters clean it up 2-3x faster than white noise.
float interleavedGradientNoise(vec2 pixelPos) {
  vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixelPos, magic.xy)));
}

vec2 sampleBlueR2(vec2 pixelPos, int sampleIdx, int dimOffset) {
  // Martin Roberts R2 quasirandom sequence constants
  const vec2 r2 = vec2(0.7548776662466927, 0.5698402909980532);
  float ign1 = interleavedGradientNoise(pixelPos + float(dimOffset) * vec2(17.0, 31.0));
  float ign2 = interleavedGradientNoise(pixelPos + float(dimOffset) * vec2(43.0, 13.0) + vec2(5.588238, 11.17647));
  float t = float(sampleIdx);
  return fract(vec2(ign1, ign2) + r2 * t);
}

// --- Fast Any-Hit BVH Traversal for Shadow & AO Rays ---
bool intersectTrianglesAnyHit(
  sampler2D positionAttr, usampler2D indexAttr, uint offset, uint count,
  vec3 rayOrigin, vec3 rayDirection, float maxDist
) {
  vec3 localBary, localNorm;
  float localDist, localSide;
  for (uint i = offset, l = offset + count; i < l; i++) {
    uvec3 indices = uTexelFetch1D(indexAttr, i).xyz;
    vec3 a = texelFetch1D(positionAttr, indices.x).rgb;
    vec3 b = texelFetch1D(positionAttr, indices.y).rgb;
    vec3 c = texelFetch1D(positionAttr, indices.z).rgb;
    if (
      intersectsTriangle(rayOrigin, rayDirection, a, b, c, localBary, localNorm, localDist, localSide)
      && localDist > 0.0 && localDist < maxDist
    ) {
      return true;
    }
  }
  return false;
}

bool bvhIntersectAnyHit(vec3 rayOrigin, vec3 rayDirection, float maxDist) {
  int ptr = 0;
  uint stack[BVH_STACK_DEPTH];
  stack[0] = 0u;

  while (ptr > -1 && ptr < BVH_STACK_DEPTH) {
    uint currNodeIndex = stack[ptr];
    ptr--;

    float boundsHitDist;
    if (
      !intersectsBVHNodeBounds(rayOrigin, rayDirection, uBvh.bvhBounds, currNodeIndex, boundsHitDist)
      || boundsHitDist > maxDist
    ) {
      continue;
    }

    uvec2 boundsInfo = uTexelFetch1D(uBvh.bvhContents, currNodeIndex).xy;
    bool isLeaf = bool(boundsInfo.x & 0xffff0000u);

    if (isLeaf) {
      uint count = boundsInfo.x & 0x0000ffffu;
      uint offset = boundsInfo.y;
      if (intersectTrianglesAnyHit(uBvh.position, uBvh.index, offset, count, rayOrigin, rayDirection, maxDist)) {
        return true;
      }
    } else {
      uint leftIndex = currNodeIndex + 1u;
      uint splitAxis = boundsInfo.x & 0x0000ffffu;
      uint rightIndex = boundsInfo.y;

      bool leftToRight = rayDirection[splitAxis] >= 0.0;
      uint c1 = leftToRight ? leftIndex : rightIndex;
      uint c2 = leftToRight ? rightIndex : leftIndex;

      ptr++;
      stack[ptr] = c2;
      ptr++;
      stack[ptr] = c1;
    }
  }
  return false;
}

// --- Ray-Sphere intersection for analytical main area light ---
float intersectSphere(vec3 ro, vec3 rd, vec3 center, float radius) {
  vec3 oc = ro - center;
  float b = dot(oc, rd);
  float c = dot(oc, oc) - radius * radius;
  float h = b * b - c;
  if (h < 0.0) return -1.0;
  h = sqrt(h);
  float t = -b - h;
  if (t > 0.0) return t;
  return -1.0;
}

// --- Orthonormal Basis (Duff et al. 2017) ---
void buildONB(vec3 n, out vec3 tangent, out vec3 bitangent) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float b = n.x * n.y * a;
  tangent = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  bitangent = vec3(b, s + n.y * n.y * a, -n.y);
}

vec3 sampleCosineHemisphereU(vec3 n, vec2 u) {
  float phi = 2.0 * PI * u.x;
  float r = sqrt(u.y);
  float x = r * cos(phi);
  float y = r * sin(phi);
  float z = sqrt(max(0.0, 1.0 - u.y));
  vec3 t, b;
  buildONB(n, t, b);
  return normalize(t * x + b * y + n * z);
}

// --- GGX Microfacet PBR helpers ---
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  float m = clamp(1.0 - cosTheta, 0.0, 1.0);
  float m2 = m * m;
  return F0 + (1.0 - F0) * (m2 * m2 * m);
}

float distributionGGX(float NdotH, float alpha) {
  float a2 = alpha * alpha;
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-7);
}

float geometrySchlickGGX(float NdotV, float alpha) {
  float k = (alpha * alpha) * 0.5;
  return NdotV / max(NdotV * (1.0 - k) + k, 1e-7);
}

float geometrySmith(float NdotV, float NdotL, float alpha) {
  return geometrySchlickGGX(NdotV, alpha) * geometrySchlickGGX(NdotL, alpha);
}

vec3 evalBRDF(vec3 N, vec3 V, vec3 L, vec3 albedo, float roughness, float metalness) {
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 1e-4);
  if (NdotL <= 0.0) return vec3(0.0);

  vec3 H = normalize(V + L);
  float NdotH = max(dot(N, H), 0.0);
  float VdotH = max(dot(V, H), 0.0);

  float alpha = max(roughness * roughness, 0.002);
  vec3 F0 = mix(vec3(0.04), albedo, metalness);
  vec3 F = fresnelSchlick(VdotH, F0);
  float D = distributionGGX(NdotH, alpha);
  float G = geometrySmith(NdotV, NdotL, alpha);

  vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-6);
  vec3 kD = (vec3(1.0) - F) * (1.0 - metalness);
  vec3 diff = kD * albedo * INV_PI;
  return diff + spec;
}

vec3 sampleGGXHalfVectorU(vec3 N, float alpha, vec2 u) {
  float phi = 2.0 * PI * u.x;
  float a2 = alpha * alpha;
  float cosTheta = sqrt(max(0.0, (1.0 - u.y) / (1.0 + (a2 - 1.0) * u.y)));
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  vec3 t, b;
  buildONB(N, t, b);
  return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + N * cosTheta);
}

// --- Material Fetch ---
struct SurfaceMaterial {
  vec3 albedo;
  vec3 emissive;
  float roughness;
  float metalness;
};

SurfaceMaterial fetchMaterial(uint matIdx, vec2 uv) {
  int y = int(matIdx);
  vec4 t0 = texelFetch(uMaterialsTex, ivec2(0, y), 0);
  vec4 t1 = texelFetch(uMaterialsTex, ivec2(1, y), 0);
  vec4 t2 = texelFetch(uMaterialsTex, ivec2(2, y), 0);

  SurfaceMaterial m;
  m.albedo = t0.rgb;
  m.roughness = clamp(t0.a, 0.04, 1.0);
  m.emissive = t1.rgb;
  m.metalness = clamp(t1.a, 0.0, 1.0);

  if (t2.z > 0.0 && t2.w > 0.0) {
    vec2 wrappedUv = fract(uv);
    vec2 atlasUv = t2.xy + wrappedUv * t2.zw;
    vec3 texColor = texture(uAlbedoAtlasTex, atlasUv).rgb;
    texColor = pow(max(texColor, vec3(0.0)), vec3(2.2));
    m.albedo *= texColor;
  }

  return m;
}

// --- Soft Environment Sky ---
vec3 evalEnvironment(vec3 dir) {
  float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 sky = mix(vec3(0.04, 0.05, 0.07), vec3(0.14, 0.19, 0.28), t);
  return sky * uEnvIntensity;
}

// --- Sample Main Spherical Area Light (Next Event Estimation) ---
vec3 sampleMainLightDirect(
  vec3 hitPos, vec3 geomNormal, vec3 shadingNormal, vec3 viewDir,
  SurfaceMaterial mat, vec2 uSample, out float outVisibility
) {
  outVisibility = 0.0;
  vec3 toLight = uLightPos - hitPos;
  float dist2 = dot(toLight, toLight);
  float dist = sqrt(dist2);
  float R = max(uLightRadius, 0.02);

  vec3 lightRadiance = (uLightColor * uLightIntensity) / (PI * R * R);

  vec3 lightDir;
  float solidAngle;
  float maxRayDist;

  if (dist <= R * 1.01) {
    lightDir = sampleCosineHemisphereU(shadingNormal, uSample);
    solidAngle = 2.0 * PI;
    maxRayDist = R;
  } else {
    float sinThetaMax2 = clamp((R * R) / dist2, 0.0, 0.9999);
    float cosThetaMax = sqrt(max(0.0, 1.0 - sinThetaMax2));
    solidAngle = 2.0 * PI * (1.0 - cosThetaMax);

    float cosTheta = 1.0 - uSample.x * (1.0 - cosThetaMax);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = 2.0 * PI * uSample.y;

    vec3 w = toLight / dist;
    vec3 u, v;
    buildONB(w, u, v);
    lightDir = normalize(u * (cos(phi) * sinTheta) + v * (sin(phi) * sinTheta) + w * cosTheta);

    float tSphere = intersectSphere(hitPos, lightDir, uLightPos, R);
    maxRayDist = tSphere > 0.0 ? max(tSphere - 0.002, 0.0) : max(dist - R, 0.0);
  }

  float NdotL = dot(shadingNormal, lightDir);
  if (NdotL <= 0.0 || dot(geomNormal, lightDir) <= 0.0) {
    return vec3(0.0);
  }

  vec3 shadowOrigin = hitPos + geomNormal * 0.0015;
  bool occluded = bvhIntersectAnyHit(shadowOrigin, lightDir, maxRayDist);
  if (occluded) {
    return vec3(0.0);
  }

  outVisibility = 1.0;
  vec3 brdf = evalBRDF(shadingNormal, viewDir, lightDir, mat.albedo, mat.roughness, mat.metalness);
  return brdf * NdotL * lightRadiance * solidAngle;
}

// --- Ray-Traced Ambient Occlusion Sample ---
float traceAOSample(vec3 hitPos, vec3 geomNormal, vec3 shadingNormal, vec2 uSample) {
  vec3 aoDir = sampleCosineHemisphereU(shadingNormal, uSample);
  if (dot(aoDir, geomNormal) <= 0.0) {
    aoDir = sampleCosineHemisphereU(geomNormal, uSample);
  }
  vec3 origin = hitPos + geomNormal * 0.0015;
  bool hit = bvhIntersectAnyHit(origin, aoDir, uAoRadius);
  return hit ? 0.0 : 1.0;
}

// --- Main Path Tracing Integrator with Primary Hit G-Buffer Capture ---
struct PrimaryGBuffer {
  vec3 normal;
  float depth;
  vec3 demodAlbedo;
  float matId;
  float isGeometry;
};

vec3 tracePath(
  vec3 rayOrigin, vec3 rayDir, vec2 pixelPos, int globalSampleIdx,
  inout uint seed, out PrimaryGBuffer gbuf
) {
  gbuf.normal = vec3(0.0, 1.0, 0.0);
  gbuf.depth = -1.0;
  gbuf.demodAlbedo = vec3(1.0);
  gbuf.matId = 0.0;
  gbuf.isGeometry = 0.0;

  vec3 radiance = vec3(0.0);
  vec3 throughput = vec3(1.0);
  float R = max(uLightRadius, 0.02);
  vec3 lightRadiance = (uLightColor * uLightIntensity) / (PI * R * R);
  bool prevWasSpecular = true;

  int maxBounces = (uRenderMode == 4) ? 1 : uMaxBounces;

  for (int bounce = 0; bounce < 8; bounce++) {
    if (bounce >= maxBounces) break;

    uvec4 faceIndices = uvec4(0u);
    vec3 faceNormal = vec3(0.0);
    vec3 barycoord = vec3(0.0);
    float side = 1.0;
    float hitDist = INFINITY;

    bool hitGeo = bvhIntersectFirstHit(
      uBvh, rayOrigin, rayDir, faceIndices, faceNormal, barycoord, side, hitDist
    );

    float lightDist = intersectSphere(rayOrigin, rayDir, uLightPos, R);
    bool hitLight = lightDist > 0.0 && (!hitGeo || lightDist < hitDist);

    if (hitLight) {
      if (bounce == 0) {
        gbuf.depth = lightDist;
        gbuf.normal = normalize((rayOrigin + rayDir * lightDist) - uLightPos);
        gbuf.isGeometry = 0.0;
        gbuf.demodAlbedo = vec3(1.0);
        gbuf.matId = 0.0;
      }
      if (uRenderMode == 1 || uRenderMode == 2 || uRenderMode == 5) {
        return vec3(1.0);
      }
      if (uRenderMode == 3) {
        if (bounce == 0) return vec3(0.0);
      }
      if (prevWasSpecular || bounce == 0) {
        radiance += throughput * lightRadiance;
      }
      break;
    }

    if (!hitGeo) {
      if (uRenderMode == 1 || uRenderMode == 2) {
        return vec3(0.12);
      }
      if (uRenderMode == 5) {
        return vec3(0.06, 0.07, 0.09);
      }
      if (uRenderMode == 3 && bounce == 0) {
        return vec3(0.0);
      }
      radiance += throughput * evalEnvironment(rayDir);
      break;
    }

    vec3 hitPos = rayOrigin + rayDir * hitDist;
    vec3 geomNormal = normalize(faceNormal);

    vec3 interpNormal = textureSampleBarycoord(uNormalTex, barycoord, faceIndices.xyz).xyz;
    vec3 shadingNormal = length(interpNormal) > 0.001 ? normalize(interpNormal) * side : geomNormal;
    if (dot(shadingNormal, geomNormal) < 0.0) {
      shadingNormal = geomNormal;
    }

    vec2 uv = textureSampleBarycoord(uUvTex, barycoord, faceIndices.xyz).xy;
    uint matIdx = uint(texelFetch1D(uMatIndexTex, faceIndices.x).r + 0.5);
    SurfaceMaterial mat = fetchMaterial(matIdx, uv);

    vec3 V = -rayDir;

    // Capture Primary Hit G-Buffer for SVGF & Demodulation
    if (bounce == 0) {
      gbuf.normal = shadingNormal;
      gbuf.depth = hitDist;
      gbuf.matId = float(matIdx + 1u);
      gbuf.isGeometry = 1.0;

      // Only demodulate diffuse/rough surfaces in Full / GI / Direct modes.
      // Smooth metallic surfaces reflect environment rather than being simply tinted by diffuse albedo.
      bool canDemodulate =
        (uRenderMode == 0 || uRenderMode == 3 || uRenderMode == 4) &&
        !(mat.metalness > 0.7 && mat.roughness < 0.35);

      gbuf.demodAlbedo = canDemodulate ? max(mat.albedo, vec3(0.04)) : vec3(1.0);

      if (uRenderMode == 5) {
        return (vUv.x < 0.5) ? mat.albedo : (shadingNormal * 0.5 + 0.5);
      }

      if (uRenderMode == 2) {
        vec2 uAo = sampleBlueR2(pixelPos, globalSampleIdx, 1);
        float ao = traceAOSample(hitPos, geomNormal, shadingNormal, uAo);
        return vec3(ao);
      }

      if (uRenderMode == 1) {
        vec2 uLight = sampleBlueR2(pixelPos, globalSampleIdx, 0);
        float vis = 0.0;
        sampleMainLightDirect(hitPos, geomNormal, shadingNormal, V, mat, uLight, vis);
        vec3 toL = normalize(uLightPos - hitPos);
        float ndl = max(dot(shadingNormal, toL), 0.0);
        return vec3(vis * (0.25 + 0.75 * ndl));
      }
    }

    // Emissive contribution
    if (!(uRenderMode == 3 && bounce == 0)) {
      radiance += throughput * mat.emissive;
    }

    // Use blue-noise-like R2 samples on bounce 0 for clean SVGF input; PCG for deeper bounces
    vec2 uLight = (bounce == 0)
      ? sampleBlueR2(pixelPos, globalSampleIdx, 0)
      : vec2(rand(seed), rand(seed));

    float shadowVis = 0.0;
    vec3 directContrib = sampleMainLightDirect(
      hitPos, geomNormal, shadingNormal, V, mat, uLight, shadowVis
    );

    if (uRenderMode == 3) {
      if (bounce >= 1) {
        radiance += throughput * directContrib;
      }
    } else {
      float aoFactor = 1.0;
      if (bounce == 0 && uAoBlend > 0.001) {
        vec2 uAo = sampleBlueR2(pixelPos, globalSampleIdx, 1);
        float aoSample = traceAOSample(hitPos, geomNormal, shadingNormal, uAo);
        aoFactor = mix(1.0, aoSample, uAoBlend);
      }
      radiance += throughput * directContrib * aoFactor;
    }

    if (uRenderMode == 4) {
      break;
    }

    // --- Importance Sample Next Bounce Direction (Diffuse + GGX Specular) ---
    vec3 F0 = mix(vec3(0.04), mat.albedo, mat.metalness);
    float NdotV = max(dot(shadingNormal, V), 1e-4);
    vec3 F = fresnelSchlick(NdotV, F0);
    float specLum = dot(F, vec3(0.2126, 0.7152, 0.0722));
    float diffLum = dot(mat.albedo * (1.0 - mat.metalness), vec3(0.2126, 0.7152, 0.0722));
    float specProb = clamp(specLum / max(specLum + diffLum, 1e-4), 0.05, 0.95);
    if (mat.metalness > 0.9) specProb = 0.98;

    vec3 nextDir;
    float alpha = max(mat.roughness * mat.roughness, 0.002);
    vec2 uBounce = (bounce == 0)
      ? sampleBlueR2(pixelPos, globalSampleIdx, 2)
      : vec2(rand(seed), rand(seed));

    if (rand(seed) < specProb) {
      vec3 H = sampleGGXHalfVectorU(shadingNormal, alpha, uBounce);
      nextDir = reflect(-V, H);
      float NdotL = dot(shadingNormal, nextDir);
      if (NdotL <= 0.0 || dot(geomNormal, nextDir) <= 0.0) break;

      float NdotH = max(dot(shadingNormal, H), 1e-4);
      float VdotH = max(dot(V, H), 1e-4);
      vec3 Fh = fresnelSchlick(VdotH, F0);
      float G = geometrySmith(NdotV, NdotL, alpha);

      vec3 specWeight = (Fh * G * VdotH) / max(NdotV * NdotH * specProb, 1e-5);
      throughput *= min(specWeight, vec3(10.0));
      prevWasSpecular = mat.roughness < 0.15;
    } else {
      nextDir = sampleCosineHemisphereU(shadingNormal, uBounce);
      if (dot(geomNormal, nextDir) <= 0.0) break;

      vec3 kD = (vec3(1.0) - F) * (1.0 - mat.metalness);
      throughput *= (kD * mat.albedo) / max(1.0 - specProb, 1e-4);
      prevWasSpecular = false;
    }

    if (bounce == 0 && uAoBlend > 0.001 && uRenderMode == 0) {
      vec2 uAo = sampleBlueR2(pixelPos, globalSampleIdx, 3);
      float aoSample = traceAOSample(hitPos, geomNormal, shadingNormal, uAo);
      throughput *= mix(1.0, aoSample, uAoBlend * 0.5);
    }

    if (bounce >= 2) {
      float p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
      if (rand(seed) > p) break;
      throughput /= p;
    }

    rayOrigin = hitPos + geomNormal * 0.0015;
    rayDir = nextDir;
  }

  float maxComp = max(radiance.r, max(radiance.g, radiance.b));
  if (maxComp > uFireflyClamp) {
    radiance *= uFireflyClamp / maxComp;
  }

  return max(radiance, vec3(0.0));
}

void main() {
  vec2 pixelPos = floor(gl_FragCoord.xy);
  uvec2 pixelCoord = uvec2(pixelPos);
  uint seed = pcgHash(
    pixelCoord.x + pixelCoord.y * 65537u + uint(uFrame) * 16777619u
  );

  vec3 radianceSum = vec3(0.0);
  PrimaryGBuffer gbuf;
  gbuf.normal = vec3(0.0, 1.0, 0.0);
  gbuf.depth = -1.0;
  gbuf.demodAlbedo = vec3(1.0);
  gbuf.matId = 0.0;
  gbuf.isGeometry = 0.0;

  int spp = max(uSamplesPerFrame, 1);

  for (int s = 0; s < 4; s++) {
    if (s >= spp) break;

    vec2 jitter = uEnableJitter ? vec2(rand(seed), rand(seed)) : vec2(0.5);
    vec2 ndc = ((pixelPos + jitter) / uResolution) * 2.0 - 1.0;

    vec3 rayOrigin, rayDir;
    ndcToCameraRay(ndc, uCameraWorldMatrix, uCameraInvProjMatrix, rayOrigin, rayDir);
    rayDir = normalize(rayDir);

    PrimaryGBuffer sampleGbuf;
    int globalSampleIdx = (uFrame - 1) * spp + s;
    radianceSum += tracePath(rayOrigin, rayDir, pixelPos, globalSampleIdx, seed, sampleGbuf);

    if (s == 0) {
      gbuf = sampleGbuf;
    }
  }

  vec3 avgRadiance = radianceSum / float(spp);
  vec3 demodIrradiance = avgRadiance / max(gbuf.demodAlbedo, vec3(0.001));

  outIrradiance = vec4(demodIrradiance, gbuf.isGeometry);
  outNormalDepth = vec4(gbuf.normal, gbuf.depth);
  outAlbedo = vec4(gbuf.demodAlbedo, gbuf.matId);
}
`;
