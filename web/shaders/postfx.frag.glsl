#version 300 es
precision highp float;
precision highp int;

/**
 * Pass 2: Atmospheric & Camera Post-FX Shader (writes final sRGB canvas)
 *
 * Implements:
 * 1. Exact 0/255 identity pass-through when Mode = None and Fog/Rain/Lightning = 0.
 * 2. Exponential height/distance fog + 1/4-res blurred lamp scatter glow + orb fog scatter.
 * 3. 8 depth-stacked rain streak layers (2.5m..26m) occluded by scene depth,
 *    1/50s shutter streak length (~18cm) with wind slant, thin-lens DoF bokeh around
 *    focus_distance_m (6.0m), and Henyey-Greenstein (g = 0.65) backlighting from
 *    all 7 streetlamps + active Light Orb + Lightning.
 * 4. Procedural jagged random-walk lightning bolt with branching forks masked to sky.
 * 5. Three camera modes:
 *      0 = None  (clean exact IEC 61966-2-1 sRGB output)
 *      1 = Photo (thresholded multi-tap bloom + linear shot/read sensor noise + 35mm vignette)
 *      2 = CCTV  (barrel lens distortion + 640x360 pixelation + cold-sepia monochrome grade
 *                 + scanlines + rolling interference bar + heavy vignette; 15fps cadence in JS)
 *
 * Texture Units (11 total <= 16 WebGL2 guaranteed minimum):
 *   0: uPass1Color (Pass 1 FBO RGBA16F/RGBA8; sampled via Y-flipped fboUv)
 *   1: uDepth      (depth_16rg.png, NEAREST)
 *   2: uNormals    (normals.png, LINEAR)
 *   3: uMasks      (masks.png, LINEAR)
 *   4..10: uLightBlur0..uLightBlur6 (1/4-res sqrt-encoded blurred light glow maps)
 */

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uPass1Color;
uniform sampler2D uDepth;
uniform sampler2D uNormals;
uniform sampler2D uMasks;

uniform sampler2D uLightBlur0;
uniform sampler2D uLightBlur1;
uniform sampler2D uLightBlur2;
uniform sampler2D uLightBlur3;
uniform sampler2D uLightBlur4;
uniform sampler2D uLightBlur5;
uniform sampler2D uLightBlur6;

uniform vec2 uResolution;
uniform float uTime;
uniform float uFrameIndex;

// Camera intrinsics & metric depth decode
uniform vec2 uTanHalfFov;
uniform float uCameraNear;
uniform float uCameraFar;
uniform float uDepthGamma;
uniform float uCameraHeight;
uniform float uFocusDistance;

// 7 scene lights (for fog glow & rain Henyey-Greenstein backlighting)
uniform float uLightScale[7];
uniform float uLightK[7];
uniform vec3 uLightTint[7];
uniform vec3 uLightPos3D[7];
uniform vec3 uLightColor[7];

// Awning chase state (for matching fog glow during chase)
uniform int uAwningIndex;
uniform float uAwningChaseProgress;
uniform vec2 uAwningUvSpan;

// Dynamic 3D Light Orb
uniform float uOrbEnabled;
uniform vec3 uOrbPos;
uniform vec3 uOrbColor;
uniform float uOrbIntensity;

// Weather controls
uniform float uFog;
uniform float uRain;
uniform float uLightningFlash;
uniform float uLightningBolt;
uniform float uLightningSeed;
uniform vec2 uLightningOrigin;

// Camera mode: 0 = None, 1 = Photo, 2 = CCTV
uniform int uCameraMode;
// Fallback flag: 0 = RGBA16F linear HDR FBO, 1 = RGBA8 sRGB-encoded fallback FBO
uniform int uFboIsSrgb;

const float PI = 3.14159265359;

// -----------------------------------------------------------------------------
// Color Space Conversion (Exact Piecewise IEC 61966-2-1)
// -----------------------------------------------------------------------------
vec3 srgbToLinear(vec3 c) {
    vec3 clamped = clamp(c, 0.0, 1.0);
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((clamped + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), clamped));
}

vec3 linearToSrgb(vec3 c) {
    vec3 clamped = max(c, vec3(0.0));
    vec3 lo = clamped * 12.92;
    vec3 hi = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), clamped));
}

// -----------------------------------------------------------------------------
// Pass 1 FBO Sampling (converts top-left image UV -> OpenGL FBO UV)
// -----------------------------------------------------------------------------
vec3 samplePass1(vec2 imgUv) {
    vec2 fboUv = vec2(imgUv.x, 1.0 - imgUv.y);
    vec3 c = texture(uPass1Color, fboUv).rgb;
    if (uFboIsSrgb == 1) {
        c = srgbToLinear(c);
    }
    return c;
}

// -----------------------------------------------------------------------------
// Depth Decode & 3D Camera-Space Reconstruction
// -----------------------------------------------------------------------------
float sampleDepthMeters(vec2 uv) {
    vec3 dTex = texture(uDepth, uv).rgb;
    float dNorm = (dTex.r * 255.0 * 256.0 + dTex.g * 255.0) / 65535.0;
    float invD = clamp(1.0 - dNorm, 0.0, 1.0);
    return uCameraNear + pow(invD, uDepthGamma) * (uCameraFar - uCameraNear);
}

vec3 reconstructPos3D(vec2 uv, float zMeters) {
    float ndcX = (uv.x - 0.5) * 2.0;
    float ndcY = (0.5 - uv.y) * 2.0;
    return vec3(
        ndcX * uTanHalfFov.x * zMeters,
        ndcY * uTanHalfFov.y * zMeters,
        -zMeters
    );
}

// -----------------------------------------------------------------------------
// Blurred Light Glow Map Sampling (explicit branching for WebGL2 strictness)
// -----------------------------------------------------------------------------
vec3 sampleLightBlurLinear(int idx, vec2 uv) {
    vec3 enc = vec3(0.0);
    float scale = 1.0;
    if (idx == 0) {
        enc = texture(uLightBlur0, uv).rgb;
        scale = uLightScale[0];
    } else if (idx == 1) {
        enc = texture(uLightBlur1, uv).rgb;
        scale = uLightScale[1];
    } else if (idx == 2) {
        enc = texture(uLightBlur2, uv).rgb;
        scale = uLightScale[2];
    } else if (idx == 3) {
        enc = texture(uLightBlur3, uv).rgb;
        scale = uLightScale[3];
    } else if (idx == 4) {
        enc = texture(uLightBlur4, uv).rgb;
        scale = uLightScale[4];
    } else if (idx == 5) {
        enc = texture(uLightBlur5, uv).rgb;
        scale = uLightScale[5];
    } else {
        enc = texture(uLightBlur6, uv).rgb;
        scale = uLightScale[6];
    }
    return enc * enc * scale;
}

float computeAwningChaseMask(float u) {
    if (uAwningChaseProgress >= 0.999) {
        return 1.0;
    }
    if (uAwningChaseProgress <= 0.001) {
        return 0.0;
    }
    float span = max(uAwningUvSpan.y - uAwningUvSpan.x, 0.001);
    float tSpan = clamp((u - uAwningUvSpan.x) / span, 0.0, 1.0);
    float head = uAwningChaseProgress * 1.12 - 0.06;
    return smoothstep(tSpan - 0.08, tSpan + 0.04, head);
}

// -----------------------------------------------------------------------------
// Deterministic Hash & Sensor Noise Helpers
// -----------------------------------------------------------------------------
float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// Zero-mean triangular-distribution RGB noise approximation to Gaussian sensor noise
vec3 sensorNoiseRGB(vec2 pixelCoord, float frameIdx) {
    float f = mod(frameIdx, 1024.0);
    vec3 r1 = hash33(vec3(pixelCoord, f * 1.37 + 1.0));
    vec3 r2 = hash33(vec3(pixelCoord + vec2(37.0, 17.0), f * 1.93 + 19.0));
    return (r1 + r2) - vec3(1.0);
}

// -----------------------------------------------------------------------------
// Henyey-Greenstein Forward-Scattering Phase Function (g ~ 0.65)
// cosTheta = dot(normalize(P_drop - P_light), normalize(-P_drop))
// -----------------------------------------------------------------------------
float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.002);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// -----------------------------------------------------------------------------
// 8 Depth-Stacked Backlit Rain Streak Layers
// -----------------------------------------------------------------------------
vec3 computeRainLayers(vec2 uv, float effectiveZ) {
    const float LAYER_DEPTHS[8] = float[8](2.5, 4.2, 6.2, 8.8, 12.0, 16.0, 20.5, 26.0);
    vec3 rainAccum = vec3(0.0);

    for (int l = 0; l < 8; l++) {
        float d = LAYER_DEPTHS[l];

        // Scene depth occlusion: foreground objects cleanly block deeper rain layers
        float occ = smoothstep(d - 0.55, d + 0.45, effectiveZ);
        if (occ <= 0.005) {
            continue;
        }

        // Metric coordinates on vertical plane at depth d
        vec2 pPlane = vec2(
            (uv.x - 0.5) * 2.0 * uTanHalfFov.x * d,
            (uv.y - 0.5) * 2.0 * uTanHalfFov.y * d
        );

        // Slight wind slant + realistic ~9 m/s downward fall speed
        float fl = float(l);
        float slant = 0.105 + 0.022 * sin(fl * 2.17 + 0.4);
        pPlane.x -= pPlane.y * slant;

        float fallSpeed = 8.6 + mod(fl * 0.67, 1.8);
        pPlane.y -= uTime * fallSpeed;

        // Layer-unique spatial offset prevents alignment between depth sheets
        pPlane += vec2(fl * 1.73 + 0.31, fl * 2.41 + 0.87);

        // Metric cell grid: slightly sparser in far layers to keep silhouette crisp
        vec2 cellSize = vec2(0.21 + fl * 0.025, 0.82 + fl * 0.04);
        vec2 gridPos = pPlane / cellSize;
        vec2 cellId = floor(gridPos);
        vec2 localM = (fract(gridPos) - 0.5) * cellSize;

        // Per-cell drop properties
        vec3 rnd = hash33(vec3(cellId, fl * 11.3 + 5.7));

        // Smooth density ramp with uRain slider (zero popping)
        float spawn = smoothstep(rnd.z - 0.14, rnd.z + 0.04, uRain * 0.94);
        if (spawn <= 0.005) {
            continue;
        }

        // Random jitter within cell (kept well inside cell bounds)
        float cx = (rnd.x - 0.5) * (cellSize.x * 0.55);
        float cy = (rnd.y - 0.5) * (cellSize.y * 0.42);

        // 1/50 s shutter physical streak length (~17-20 cm)
        float streakLen = 0.17 + 0.035 * fract(rnd.x * 17.3);

        // Thin-lens Depth-of-Field Circle of Confusion around focus_distance_m (6.0 m)
        float coc = abs(1.0 / d - 1.0 / max(uFocusDistance, 0.5)) * uFocusDistance;
        float baseHalfW = 0.0055 * max(d / 6.0, 0.65);
        float bokehHalfW = baseHalfW + coc * 0.0115 * (d / 6.0);
        // Energy conservation: wider out-of-focus bokeh drops become fainter
        float bokehFade = clamp(baseHalfW / max(bokehHalfW, 1e-4), 0.18, 1.0);

        float dx = abs(localM.x - cx);
        if (dx > bokehHalfW * 3.2) {
            continue;
        }

        float dy = localM.y - cy;
        float vNorm = (dy / streakLen) + 0.5;
        if (vNorm < 0.0 || vNorm > 1.0) {
            continue;
        }

        float hMask = exp(-(dx * dx) / max(2.0 * bokehHalfW * bokehHalfW, 1e-6));
        float vMask = smoothstep(0.0, 0.32, vNorm) * smoothstep(1.0, 0.84, vNorm) * (0.50 + 0.50 * vNorm);

        // Atmospheric distance attenuation
        float distFade = exp(-d * 0.042);
        float dropAlpha = hMask * vMask * spawn * bokehFade * occ * distFade * 0.42;
        if (dropAlpha <= 0.002) {
            continue;
        }

        // Henyey-Greenstein (g = 0.65) backlighting from active streetlamps & orb
        vec3 P_rain = reconstructPos3D(uv, d);
        vec3 dirToCam = normalize(-P_rain);

        // Subtle cool night-sky baseline so unlit rain remains faint & realistic
        vec3 dropLight = vec3(0.014, 0.020, 0.032);

        for (int i = 0; i < 7; i++) {
            float ki = uLightK[i];
            if (i == uAwningIndex) {
                ki *= computeAwningChaseMask(uv.x);
            }
            if (ki <= 0.005) {
                continue;
            }
            vec3 fromLight = P_rain - uLightPos3D[i];
            float dist2 = dot(fromLight, fromLight);
            vec3 photonDir = fromLight / sqrt(max(dist2, 1e-4));
            float cosTheta = dot(photonDir, dirToCam);
            float phase = henyeyGreenstein(cosTheta, 0.65);
            float atten = 1.0 / (dist2 * 0.16 + 0.55);
            dropLight += uLightColor[i] * uLightTint[i] * (ki * atten * phase * 3.4);
        }

        if (uOrbEnabled > 0.5) {
            vec3 fromOrb = P_rain - uOrbPos;
            float dist2 = dot(fromOrb, fromOrb);
            vec3 photonDir = fromOrb / sqrt(max(dist2, 1e-4));
            float cosTheta = dot(photonDir, dirToCam);
            float phase = henyeyGreenstein(cosTheta, 0.65);
            float atten = 1.0 / (dist2 * 0.20 + 0.30);
            dropLight += uOrbColor * (uOrbIntensity * 0.24 * atten * phase);
        }

        if (uLightningFlash > 0.001) {
            dropLight += vec3(0.72, 0.84, 1.0) * (uLightningFlash * 0.95);
        }

        rainAccum += dropLight * dropAlpha;
    }

    return rainAccum;
}

// -----------------------------------------------------------------------------
// Procedural Jagged Random-Walk Lightning Bolt with Branching Forks (Sky Only)
// -----------------------------------------------------------------------------
float distToSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

vec3 computeLightningBolt(vec2 uv, float skyMask) {
    float skyGate = smoothstep(0.18, 0.42, skyMask);
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }

    float aspect = uResolution.x / max(uResolution.y, 1.0);
    vec2 p = vec2(uv.x * aspect, uv.y);

    float seed = uLightningSeed;
    vec2 curr = vec2(uLightningOrigin.x * aspect, -0.02);
    float totalH = 0.58;
    const int SEGMENTS = 18;
    float stepY = totalH / float(SEGMENTS);

    float minTrunkDist = 10.0;
    float minForkDist = 10.0;

    // Save 3 mid-trunk branch anchor nodes
    vec2 forkAnchor0 = curr;
    vec2 forkAnchor1 = curr;
    vec2 forkAnchor2 = curr;

    for (int s = 0; s < SEGMENTS; s++) {
        float fs = float(s);
        float r1 = hash11(seed * 17.13 + fs * 3.71) * 2.0 - 1.0;
        float r2 = hash11(seed * 31.41 + fs * 5.93) * 2.0 - 1.0;

        // Jagged lateral zig-zag step
        float jitterX = r1 * 0.048 + r2 * 0.018;
        float jitterY = stepY * (0.82 + 0.36 * hash11(seed * 9.7 + fs * 2.3));
        vec2 next = curr + vec2(jitterX, jitterY);

        float d = distToSegment(p, curr, next);
        minTrunkDist = min(minTrunkDist, d);

        if (s == 4) {
            forkAnchor0 = next;
        } else if (s == 8) {
            forkAnchor1 = next;
        } else if (s == 12) {
            forkAnchor2 = next;
        }
        curr = next;
    }

    // Generate 3 secondary jagged branching forks
    for (int b = 0; b < 3; b++) {
        vec2 fCurr = (b == 0) ? forkAnchor0 : ((b == 1) ? forkAnchor1 : forkAnchor2);
        float fb = float(b);
        float side = (hash11(seed * 13.7 + fb * 7.1) > 0.5) ? 1.0 : -1.0;
        for (int k = 0; k < 6; k++) {
            float fk = float(k);
            float r = hash11(seed * 41.3 + fb * 19.7 + fk * 4.3);
            vec2 fNext = fCurr + vec2(side * (0.014 + r * 0.036) + (r - 0.5) * 0.015, 0.024 + r * 0.020);
            float d = distToSegment(p, fCurr, fNext);
            minForkDist = min(minForkDist, d);
            fCurr = fNext;
        }
    }

    // White-hot plasma core + electric blue-violet corona + soft cloud bloom
    float trunkCore = exp(-minTrunkDist * 390.0);
    float trunkInner = exp(-minTrunkDist * 88.0);
    float trunkGlow = exp(-minTrunkDist * 16.0);

    float forkCore = exp(-minForkDist * 560.0);
    float forkInner = exp(-minForkDist * 125.0);
    float forkGlow = exp(-minForkDist * 26.0);

    vec3 coreWhite = vec3(1.0, 0.99, 1.0);
    vec3 electricBlue = vec3(0.64, 0.80, 1.0);

    vec3 bolt =
        coreWhite * (trunkCore * 3.8 + forkCore * 1.9) +
        electricBlue * (trunkInner * 1.25 + forkInner * 0.62) +
        electricBlue * (trunkGlow * 0.34 + forkGlow * 0.14);

    return bolt * (uLightningBolt * skyGate);
}

// -----------------------------------------------------------------------------
// Thresholded Multi-Tap Photographic Bloom (Pass 1 Linear HDR)
// -----------------------------------------------------------------------------
vec3 extractBloomSample(vec2 imgUv) {
    vec3 c = samplePass1(clamp(imgUv, vec2(0.001), vec2(0.999)));
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    // Soft-knee threshold around 0.70 linear luminance
    float knee = 0.25;
    float soft = clamp(luma - 0.70 + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(luma - 0.70, soft) / max(luma, 1e-4);
    return c * max(contrib, 0.0);
}

vec3 computePhotoBloom(vec2 uv) {
    vec2 texel = 1.0 / max(uResolution, vec2(1.0));
    vec3 accum = extractBloomSample(uv) * 0.16;
    float weightSum = 0.16;

    // Ring 1 (tight halation ~4.5 px)
    float r1 = 4.5;
    for (int i = 0; i < 8; i++) {
        float ang = float(i) * (PI * 0.25);
        vec2 off = vec2(cos(ang), sin(ang)) * r1 * texel;
        accum += extractBloomSample(uv + off) * 0.065;
        weightSum += 0.065;
    }

    // Ring 2 (wider soft atmospheric bloom ~12 px, rotated 22.5 deg)
    float r2 = 12.0;
    for (int i = 0; i < 8; i++) {
        float ang = float(i) * (PI * 0.25) + (PI * 0.125);
        vec2 off = vec2(cos(ang), sin(ang)) * r2 * texel;
        accum += extractBloomSample(uv + off) * 0.04;
        weightSum += 0.04;
    }

    return accum / weightSum;
}

// -----------------------------------------------------------------------------
// Main Pass 2 Entry Point
// -----------------------------------------------------------------------------
void main() {
    // -------------------------------------------------------------------------
    // Fast Exact 0/255 Identity Path (Mode = None, Fog = Rain = Bolt = 0)
    // -------------------------------------------------------------------------
    if (uCameraMode == 0 && uFog <= 0.0001 && uRain <= 0.0001 && uLightningBolt <= 0.0001) {
        vec3 exactLin = samplePass1(vUv);
        fragColor = vec4(linearToSrgb(clamp(exactLin, 0.0, 1.0)), 1.0);
        return;
    }

    vec2 uv = vUv;
    vec2 cctvRawDistUv = vUv;
    float cctvCornerR2 = 0.0;

    // -------------------------------------------------------------------------
    // Camera Mode 2 (CCTV) Pre-Geometry: Barrel Distortion + 640x360 Grid
    // -------------------------------------------------------------------------
    if (uCameraMode == 2) {
        vec2 p = (vUv - 0.5) * 2.0;
        float r2 = dot(p, p);
        cctvCornerR2 = r2;
        vec2 pDist = p * (0.90 + 0.175 * r2 + 0.075 * r2 * r2);
        vec2 uvDist = pDist * 0.5 + 0.5;
        cctvRawDistUv = uvDist;

        // Black bezel outside distorted surveillance lens frame
        if (uvDist.x < 0.0 || uvDist.x > 1.0 || uvDist.y < 0.0 || uvDist.y > 1.0) {
            fragColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }

        // Quantize to low-res 640x360 security sensor pixel grid
        vec2 cctvRes = vec2(640.0, 360.0);
        uv = (floor(uvDist * cctvRes) + 0.5) / cctvRes;
    }

    // Read Pass 1 HDR linear color + scene geometry
    vec3 col = samplePass1(uv);
    vec3 masks = texture(uMasks, uv).rgb;
    float skyMask = masks.r;
    float zMeters = sampleDepthMeters(uv);
    float effectiveZ = mix(zMeters, uCameraFar, smoothstep(0.42, 0.78, skyMask));

    // -------------------------------------------------------------------------
    // 1. Distance Fog + 1/4-Res Blurred Lamp Glow Scatter
    // -------------------------------------------------------------------------
    if (uFog > 0.001) {
        vec3 P3D = reconstructPos3D(uv, zMeters);
        float hAboveGround = max(P3D.y + uCameraHeight, 0.0);
        float heightWeight = mix(1.18, 0.68, clamp(hAboveGround / 10.0, 0.0, 1.0));

        float density = uFog * 0.056 * heightWeight;
        float fogAmount = 1.0 - exp(-density * max(zMeters - 1.1, 0.0));
        fogAmount = mix(fogAmount, uFog * 0.50, smoothstep(0.35, 0.78, skyMask));

        // Gather blurred lamp glow & active street ambient tint
        vec3 lampBlurGlow = vec3(0.0);
        vec3 ambientLampTint = vec3(0.0);
        float awningMask = computeAwningChaseMask(uv.x);

        for (int i = 0; i < 7; i++) {
            float ki = uLightK[i];
            if (i == uAwningIndex) {
                ki *= awningMask;
            }
            if (ki > 0.001) {
                vec3 wTint = uLightTint[i] * ki;
                lampBlurGlow += sampleLightBlurLinear(i, uv) * wTint;
                ambientLampTint += uLightColor[i] * wTint;
            }
        }

        // Dark maritime Boston night mist warmed gently by active streetlamps & lightning
        vec3 fogBase = vec3(0.015, 0.022, 0.034)
            + ambientLampTint * 0.0055
            + vec3(0.18, 0.22, 0.30) * uLightningFlash;

        // Volumetric orb mist scatter
        vec3 orbFogGlow = vec3(0.0);
        if (uOrbEnabled > 0.5 && uOrbPos.z < -0.25) {
            vec3 rayDir = normalize(reconstructPos3D(uv, 1.0));
            float tProj = clamp(dot(uOrbPos, rayDir), 0.2, effectiveZ);
            float dRay = length(uOrbPos - rayDir * tProj);
            float orbZ = -uOrbPos.z;
            float orbVis = smoothstep(orbZ - 1.4, orbZ + 0.8, effectiveZ);
            float orbScatter = exp(-dRay * 0.78) * orbVis;
            orbFogGlow = uOrbColor * (uOrbIntensity * 0.018 * orbScatter * uFog);
        }

        col = mix(col, fogBase, fogAmount * 0.80)
            + lampBlurGlow * (uFog * (0.24 + 0.56 * fogAmount))
            + orbFogGlow;
    }

    // -------------------------------------------------------------------------
    // 2. 8 Depth-Stacked Backlit Rain Streak Layers
    // -------------------------------------------------------------------------
    if (uRain > 0.001) {
        col += computeRainLayers(uv, effectiveZ);
    }

    // -------------------------------------------------------------------------
    // 3. Jagged Random-Walk Lightning Bolt (Sky Only)
    // -------------------------------------------------------------------------
    if (uLightningBolt > 0.001) {
        col += computeLightningBolt(uv, skyMask);
    }

    // -------------------------------------------------------------------------
    // 4. Camera Mode Post-Processing & sRGB Output
    // -------------------------------------------------------------------------
    if (uCameraMode == 0) {
        // Mode 0: None — gentle roll-off only for extreme HDR emissives (>1.0)
        vec3 excess = max(col - vec3(1.0), vec3(0.0));
        if (any(greaterThan(excess, vec3(0.0)))) {
            col = min(col, vec3(1.0)) + excess / (vec3(1.0) + excess * 1.5);
        }
        fragColor = vec4(linearToSrgb(clamp(col, 0.0, 1.0)), 1.0);
        return;
    }

    if (uCameraMode == 1) {
        // Mode 1: Photo — thresholded multi-tap bloom + 35mm lens vignette + linear sensor noise
        vec3 bloom = computePhotoBloom(uv);
        col += bloom * 0.36;

        // Subtle 35mm optical vignette (cos^4-like corner darkening)
        vec2 centered = (uv - 0.5) * vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
        float vig = clamp(1.0 - dot(centered, centered) * 0.24, 0.64, 1.0);
        col *= vig;

        // Physically-modeled linear sensor noise: shot noise (sqrt(signal)) + electronic read noise
        vec3 rndNoise = sensorNoiseRGB(gl_FragCoord.xy, uFrameIndex);
        vec3 sigma = sqrt(max(col, vec3(0.0))) * 0.015 + vec3(0.0020);
        col = max(col + rndNoise * sigma, vec3(0.0));

        // Soft filmic/photographic highlight shoulder above 0.92
        vec3 shoulderExcess = max(col - vec3(0.92), vec3(0.0));
        col = min(col, vec3(0.92)) + (0.08 * shoulderExcess) / (0.08 + shoulderExcess);

        fragColor = vec4(linearToSrgb(clamp(col, 0.0, 1.0)), 1.0);
        return;
    }

    // Mode 2: CCTV — low-saturation monochrome grade, scanlines, rolling hum bar, heavy vignette
    // Mild zero-mean horizontal unsharp halo typical of surveillance DSP
    vec2 cctvTexel = vec2(1.0 / 640.0, 1.0 / 360.0);
    vec3 p1Center = samplePass1(uv);
    vec3 blurN = (
        samplePass1(clamp(uv + vec2(cctvTexel.x, 0.0), vec2(0.001), vec2(0.999))) +
        samplePass1(clamp(uv - vec2(cctvTexel.x, 0.0), vec2(0.001), vec2(0.999)))
    ) * 0.5;
    col = max(col + (p1Center - blurN) * 0.28, vec3(0.0));

    // Soft shoulder clamp into display range then convert to sRGB for analog/CRT stage
    col = col / (vec3(1.0) + max(col - vec3(0.85), vec3(0.0)) * 0.9);
    vec3 srgb = linearToSrgb(clamp(col, 0.0, 1.0));

    // Low-saturation cold-sepia security camera color grade
    float luma = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
    // Contrast S-curve with slightly lifted surveillance blacks
    float gradedLuma = clamp(smoothstep(0.02, 0.96, luma) * 1.04 + 0.015, 0.0, 1.0);
    vec3 monoTint = mix(vec3(0.86, 0.95, 0.90), vec3(0.96, 0.97, 0.92), gradedLuma) * gradedLuma;
    vec3 cctvCol = mix(monoTint, srgb, 0.14);

    // Rolling analog interference / hum bar
    float barY = fract(uTime * 0.13);
    float barDist = min(abs(cctvRawDistUv.y - barY), 1.0 - abs(cctvRawDistUv.y - barY));
    float humBar = exp(-barDist * barDist * 260.0);

    // Stepped 15fps monochrome CMOS sensor grain
    float grainSeed = hash21(floor(cctvRawDistUv * vec2(640.0, 360.0)) + vec2(mod(uFrameIndex, 512.0) * 13.37, 7.1));
    float grain = (grainSeed - 0.5) * (0.085 + 0.095 * humBar);
    cctvCol += vec3(grain) + vec3(0.028 * humBar);

    // Horizontal CRT / interlace scanlines (360-line virtual field)
    float interlacePhase = mod(uFrameIndex, 2.0) * PI;
    float scanWave = sin(cctvRawDistUv.y * 360.0 * PI * 2.0 + interlacePhase);
    float scanline = 0.89 + 0.11 * scanWave;
    cctvCol *= scanline;

    // Heavy wide-angle dome corner vignette
    float cctvVig = clamp(1.0 - cctvCornerR2 * 0.44, 0.18, 1.0);
    // Soft bezel feather right near distorted frame border
    vec2 edgeDist = min(cctvRawDistUv, vec2(1.0) - cctvRawDistUv);
    float bezelMask = smoothstep(0.0, 0.016, min(edgeDist.x, edgeDist.y));
    cctvCol *= cctvVig * bezelMask;

    fragColor = vec4(clamp(cctvCol, 0.0, 1.0), 1.0);
}
