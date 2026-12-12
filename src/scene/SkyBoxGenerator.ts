import * as THREE from 'three';
import { MainLightConfig } from './SceneManager';

const skyBakeVertexShader = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const skyBakeFragmentShader = /* glsl */ `
precision highp float;

const float PI = 3.14159265358979323846;

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform float uSunAngRad;
uniform float uSkyIntensity;
uniform float uCloudCoverage;

in vec2 vUv;
out vec4 fragColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmClouds(vec2 p) {
  const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  float sum = 0.0;
  float amp = 0.52;
  for (int i = 0; i < 5; i++) {
    sum += amp * valueNoise(p);
    p = rot * p * 2.04 + vec2(11.7, 7.3);
    amp *= 0.50;
  }
  return sum;
}

float evalCloudDensity(vec2 uv, float coverage) {
  vec2 warp = vec2(
    fbmClouds(uv * 0.36 + vec2(3.1, 1.7)),
    fbmClouds(uv * 0.36 + vec2(8.4, 5.2))
  );
  float base = fbmClouds(uv * 0.45 + (warp - 0.5) * 0.72);
  float detail = fbmClouds(uv * 1.55 + vec2(4.3, 9.1));
  float raw = clamp((base * 0.74 + detail * 0.26 - 0.28) / 0.44, 0.0, 1.0);
  float threshold = mix(0.88, 0.26, clamp(coverage, 0.0, 1.0));
  return smoothstep(threshold, threshold + 0.18, raw);
}

vec3 evalSunnySky(vec3 dir) {
  vec3 sunDir = normalize(uSunDir);
  float y = clamp(dir.y, 0.0, 1.0);

  // Vivid sunlit azure zenith -> crisp cerulean mid-sky -> clean bright horizon
  vec3 zenithCol = vec3(0.06, 0.25, 0.76);
  vec3 midSkyCol = vec3(0.16, 0.46, 0.90);
  vec3 horizonCol = vec3(0.64, 0.81, 0.96);

  vec3 sky = mix(midSkyCol, zenithCol, pow(y, 0.55));
  sky = mix(sky, horizonCol, pow(1.0 - y, 5.0));

  float sunCos = max(dot(dir, sunDir), 0.0);
  // Subtle warm Rayleigh/Mie atmospheric glow around sun
  sky += uSunColor * (pow(sunCos, 6.0) * 0.16 + pow(sunCos, 64.0) * 0.45);

  if (dir.y > 0.005 && uCloudCoverage > 0.01) {
    float domeY = dir.y + 0.16;
    vec2 cloudUv = (dir.xz / domeY) * 1.15 + vec2(0.8, 1.2);

    float d = evalCloudDensity(cloudUv, uCloudCoverage);

    // High thin cirrus wisps
    vec2 cirrusUv = (dir.xz / (dir.y + 0.24)) * vec2(1.45, 0.45) + vec2(5.2, 2.8);
    float cirrus = smoothstep(0.58, 0.84, fbmClouds(cirrusUv)) * 0.26 * uCloudCoverage;

    // Directional self-shadowing sample stepped toward sun for 3D cumulus volume
    vec2 sunStep = sunDir.xz / max(sunDir.y + 0.35, 0.45);
    float dSun = evalCloudDensity(cloudUv + sunStep * 0.26, uCloudCoverage);
    float lit = clamp(0.58 + (d - dSun) * 1.75, 0.12, 1.0);

    vec3 cloudDark = vec3(0.42, 0.56, 0.75);
    vec3 cloudBright = vec3(1.58, 1.54, 1.48) * mix(vec3(1.0), uSunColor, 0.30);
    vec3 cloudCol = mix(cloudDark, cloudBright, lit);
    // Silver lining forward scattering near sun
    cloudCol += uSunColor * pow(sunCos, 8.0) * 0.65 * (1.0 - d * 0.40);

    float horizonFade = smoothstep(0.005, 0.09, dir.y);
    float totalCloud = clamp(d * horizonFade, 0.0, 1.0);

    sky = mix(sky, vec3(1.18, 1.20, 1.24), cirrus * horizonFade * (1.0 - totalCloud));
    sky = mix(sky, cloudCol, totalCloud);

    // Crisp sun disc attenuated softly by thick cloud cover
    float cosDisc = cos(max(uSunAngRad, 0.008));
    float disc = smoothstep(cosDisc - 0.0008, cosDisc, sunCos);
    sky += uSunColor * disc * 6.5 * (1.0 - totalCloud * 0.85);
  } else if (dir.y >= 0.0) {
    float cosDisc = cos(max(uSunAngRad, 0.008));
    float disc = smoothstep(cosDisc - 0.0008, cosDisc, sunCos);
    sky += uSunColor * disc * 6.5;
  } else {
    float groundT = clamp(-dir.y * 4.5, 0.0, 1.0);
    sky = mix(horizonCol, vec3(0.26, 0.27, 0.28), groundT);
  }

  return sky * uSkyIntensity;
}

void main() {
  // Exact inverse of Three.js equirectUv(): u = atan(z, x) / 2PI + 0.5, v = asin(y) / PI + 0.5
  float phi = (vUv.x - 0.5) * 2.0 * PI;
  float theta = (1.0 - vUv.y) * PI;
  vec3 dir = vec3(
    sin(theta) * cos(phi),
    cos(theta),
    sin(theta) * sin(phi)
  );
  fragColor = vec4(evalSunnySky(normalize(dir)), 1.0);
}
`;

/**
 * Generates an equirectangular HDR sunny skybox with cumulus clouds + PMREM environment map
 * for Three.js WebGL rasterization, matching the exact sky shader used in WebGPU Hybrid & PathTrace.
 */
export class SkyBoxGenerator {
  private pmrem: THREE.PMREMGenerator;
  private equirectTarget: THREE.WebGLRenderTarget;
  private bakeScene: THREE.Scene;
  private bakeCamera: THREE.OrthographicCamera;
  private bakeMat: THREE.ShaderMaterial;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private lastKey = '';
  private tempColor = new THREE.Color();

  constructor(renderer: THREE.WebGLRenderer) {
    this.pmrem = new THREE.PMREMGenerator(renderer);
    this.pmrem.compileEquirectangularShader();

    const hasHalfFloat = !!renderer.extensions.get('EXT_color_buffer_half_float') ||
      !!renderer.extensions.get('EXT_color_buffer_float');

    this.equirectTarget = new THREE.WebGLRenderTarget(1024, 512, {
      type: hasHalfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
    this.equirectTarget.texture.mapping = THREE.EquirectangularReflectionMapping;
    this.equirectTarget.texture.colorSpace = THREE.LinearSRGBColorSpace;

    this.bakeCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.bakeMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: skyBakeVertexShader,
      fragmentShader: skyBakeFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uSunDir: { value: new THREE.Vector3(-0.6, 0.7, 0.37) },
        uSunColor: { value: new THREE.Vector3(1, 0.96, 0.9) },
        uSunAngRad: { value: 0.02 },
        uSkyIntensity: { value: 1.0 },
        uCloudCoverage: { value: 0.5 },
      },
    });
    this.bakeScene = new THREE.Scene();
    this.bakeScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.bakeMat));
  }

  public update(
    renderer: THREE.WebGLRenderer,
    lightConfig: MainLightConfig
  ): { background: THREE.Texture; environment: THREE.Texture } {
    const key = [
      lightConfig.color,
      lightConfig.sunAzimuth.toFixed(1),
      lightConfig.sunElevation.toFixed(1),
      lightConfig.sunAngularRadius.toFixed(2),
      lightConfig.skyIntensity.toFixed(2),
      lightConfig.cloudCoverage.toFixed(2),
    ].join('|');

    if (key !== this.lastKey || !this.envRenderTarget) {
      this.lastKey = key;

      const azim = THREE.MathUtils.degToRad(lightConfig.sunAzimuth);
      const elev = THREE.MathUtils.degToRad(
        THREE.MathUtils.clamp(lightConfig.sunElevation, 2, 89)
      );
      const cosE = Math.cos(elev);
      this.bakeMat.uniforms.uSunDir.value.set(
        cosE * Math.sin(azim),
        Math.sin(elev),
        cosE * Math.cos(azim)
      );
      this.tempColor.set(lightConfig.color);
      this.bakeMat.uniforms.uSunColor.value.set(
        this.tempColor.r,
        this.tempColor.g,
        this.tempColor.b
      );
      this.bakeMat.uniforms.uSunAngRad.value = THREE.MathUtils.degToRad(
        THREE.MathUtils.clamp(lightConfig.sunAngularRadius, 0.15, 12)
      );
      this.bakeMat.uniforms.uSkyIntensity.value = lightConfig.skyIntensity;
      this.bakeMat.uniforms.uCloudCoverage.value = lightConfig.cloudCoverage;

      const prevTarget = renderer.getRenderTarget();
      const prevAutoClear = renderer.autoClear;
      renderer.autoClear = true;
      renderer.setRenderTarget(this.equirectTarget);
      renderer.render(this.bakeScene, this.bakeCamera);
      renderer.setRenderTarget(prevTarget);
      renderer.autoClear = prevAutoClear;

      this.envRenderTarget?.dispose();
      this.envRenderTarget = this.pmrem.fromEquirectangular(this.equirectTarget.texture);
    }

    return {
      background: this.equirectTarget.texture,
      environment: this.envRenderTarget.texture,
    };
  }

  public dispose(): void {
    this.equirectTarget.dispose();
    this.envRenderTarget?.dispose();
    this.bakeMat.dispose();
    this.pmrem.dispose();
  }
}
