#version 300 es
precision highp float;
precision highp int;

/**
 * Pass 1: Linear HDR Relighting Shader (outputs to RGBA16F FBO)
 *
 * Implements:
 * 1. Exact IEC 61966-2-1 sRGB <-> Linear conversion with 0/255 identity at k = 1.
 * 2. Linear dimming + invertible Reinhard (K = 0.97) HDR brightening for 7 light layers.
 * 3. Awning bulb sequential chase mask along u across uAwningUvSpan.
 * 4. 3D ground-plane concentric puddle ripples (UV reflection bending + normal perturbation).
 * 5. Dynamic 3D Light Orb with 24-step depth-buffer contact shadow ray-marching,
 *    Cook-Torrance GGX specular + diffuse PBR (roughness 0.09 on wet road),
 *    anisotropic vertical puddle reflection streak, and depth-occluded orb core/halo.
 * 6. Directional normal-map + GGX wet-road lightning illumination.
 *
 * Texture Units (12 total <= 16 WebGL2 guaranteed minimum):
 *   0: uBase       (base.png, sRGB)
 *   1: uAlbedo     (albedo.png, sRGB delit albedo)
 *   2: uDepth      (depth_16rg.png, NEAREST, R=hi8 G=lo8 B=sky)
 *   3: uNormals    (normals.png, 0.5*n+0.5, +X right +Y up +Z toward camera)
 *   4: uMasks      (masks.png, R=sky, G=wet_road, B=puddle)
 *   5..11: uLight0..uLight6 (sqrt-encoded linear light layers)
 */

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uBase;
uniform sampler2D uAlbedo;
uniform sampler2D uDepth;
uniform sampler2D uNormals;
uniform sampler2D uMasks;

uniform sampler2D uLight0;
uniform sampler2D uLight1;
uniform sampler2D uLight2;
uniform sampler2D uLight3;
uniform sampler2D uLight4;
uniform sampler2D uLight5;
uniform sampler2D uLight6;

uniform vec2 uResolution;
uniform float uTime;

// Camera intrinsics & metric depth decode
uniform vec2 uTanHalfFov;
uniform float uCameraNear;
uniform float uCameraFar;
uniform float uDepthGamma;
uniform float uReinhardK;

// 7 decomposed lights
uniform float uLightScale[7];
uniform float uLightK[7];
uniform vec3 uLightTint[7];

// Awning sequential chase controls
uniform int uAwningIndex;
uniform float uAwningChaseProgress;
uniform vec2 uAwningUvSpan;

// Rain puddle ripples
uniform float uRain;

// Dynamic 3D Light Orb
uniform float uOrbEnabled;
uniform vec3 uOrbPos;
uniform vec3 uOrbColor;
uniform float uOrbIntensity;
uniform float uOrbRadius;

// Lightning normal-map street illumination
uniform float uLightningFlash;
uniform vec2 uLightningOrigin;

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
// Depth Decode & Camera-Space 3D Reconstruction
// Camera space: origin at camera, +X right, +Y up, +Z toward camera (-Z forward)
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

vec2 projectToUv(vec3 p3d) {
    float z = max(-p3d.z, 0.001);
    float u = 0.5 + 0.5 * (p3d.x / (z * uTanHalfFov.x));
    float v = 0.5 - 0.5 * (p3d.y / (z * uTanHalfFov.y));
    return vec2(u, v);
}

// -----------------------------------------------------------------------------
// Light Layer Sampling (explicit branching; WebGL2 forbids dynamic sampler index)
// -----------------------------------------------------------------------------
vec3 sampleLightLinear(int idx, vec2 uv) {
    vec3 enc = vec3(0.0);
    float scale = 1.0;
    if (idx == 0) {
        enc = texture(uLight0, uv).rgb;
        scale = uLightScale[0];
    } else if (idx == 1) {
        enc = texture(uLight1, uv).rgb;
        scale = uLightScale[1];
    } else if (idx == 2) {
        enc = texture(uLight2, uv).rgb;
        scale = uLightScale[2];
    } else if (idx == 3) {
        enc = texture(uLight3, uv).rgb;
        scale = uLightScale[3];
    } else if (idx == 4) {
        enc = texture(uLight4, uv).rgb;
        scale = uLightScale[4];
    } else if (idx == 5) {
        enc = texture(uLight5, uv).rgb;
        scale = uLightScale[5];
    } else {
        enc = texture(uLight6, uv).rgb;
        scale = uLightScale[6];
    }
    return enc * enc * scale;
}

// -----------------------------------------------------------------------------
// Awning Bulb Sequential Chase Mask
// -----------------------------------------------------------------------------
float computeAwningChaseMask(float u) {
    if (uAwningChaseProgress >= 0.999) {
        return 1.0;
    }
    if (uAwningChaseProgress <= 0.001) {
        return 0.0;
    }
    float span = max(uAwningUvSpan.y - uAwningUvSpan.x, 0.001);
    float tSpan = clamp((u - uAwningUvSpan.x) / span, 0.0, 1.0);
    // Blend continuous sweep with 16 discrete bulb steps for crisp chase motion
    float bulbStep = floor(tSpan * 16.0) / 16.0;
    float chasePos = mix(tSpan, bulbStep, 0.55);
    float head = uAwningChaseProgress * 1.12 - 0.06;
    return smoothstep(chasePos - 0.05, chasePos + 0.03, head);
}

// -----------------------------------------------------------------------------
// Deterministic Hashes & Interleaved Gradient Noise
// -----------------------------------------------------------------------------
vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float ignNoise(vec2 fragCoord) {
    return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
}

// -----------------------------------------------------------------------------
// 3D Ground-Space Concentric Raindrop Puddle Ripples
// Returns vec2 surface height gradient (dH/dx, dH/dz)
// -----------------------------------------------------------------------------
vec2 computePuddleRippleLayer(vec2 xz, float cellSize, float speed, float seedOffset) {
    vec2 g = xz / cellSize;
    vec2 cell = floor(g);
    vec2 local = fract(g);
    vec2 grad = vec2(0.0);

    // Inspect 3x3 neighbor cells so expanding rings never clip at cell boundaries
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 neighbor = cell + vec2(float(i), float(j));
            vec2 rnd = hash22(neighbor + vec2(seedOffset, seedOffset * 1.73));
            float phaseSeed = hash21(neighbor * 1.37 + vec2(seedOffset * 2.1, 7.13));

            float cycle = floor(uTime * speed + phaseSeed);
            float t = fract(uTime * speed + phaseSeed);

            // Re-randomize droplet center on each drop cycle
            vec2 dropOffset = hash22(neighbor + vec2(cycle * 13.7, seedOffset * 5.3));
            vec2 center = vec2(float(i), float(j)) + 0.15 + 0.70 * dropOffset;

            vec2 diff = local - center;
            float dist = length(diff);
            float maxR = 0.65 + 0.30 * rnd.x;
            float ringR = t * maxR;

            float delta = dist - ringR;
            // Concentric damped multi-crest ripple wave
            float env = exp(-delta * delta * 58.0) * (1.0 - t) * (1.0 - t) * smoothstep(0.0, 0.06, t);
            float waveDeriv = cos(delta * 34.0) * env;

            vec2 dir = diff / max(dist, 0.001);
            grad += dir * waveDeriv;
        }
    }
    return grad;
}

vec2 computePuddleRipples(vec3 P3D, float zMeters, float wetMask, float puddleMask) {
    // Attenuate ripples smoothly with distance to avoid sub-pixel aliasing far down the street
    float distFade = 1.0 - smoothstep(10.0, 26.0, zMeters);
    if (distFade <= 0.001) {
        return vec2(0.0);
    }
    vec2 xz = vec2(P3D.x, P3D.z);
    vec2 g1 = computePuddleRippleLayer(xz, 0.42, 1.35, 11.7);
    vec2 g2 = computePuddleRippleLayer(xz + vec2(0.21, 0.17), 0.68, 1.05, 43.1);
    float maskWeight = mix(0.42, 1.0, puddleMask) * wetMask;
    return (g1 * 0.65 + g2 * 0.55) * (uRain * maskWeight * distFade);
}

// -----------------------------------------------------------------------------
// Cook-Torrance GGX Microfacet PBR Evaluation (Diffuse + Specular)
// -----------------------------------------------------------------------------
vec3 evaluateGGX(vec3 N, vec3 V, vec3 L, vec3 albedoLin, float roughness, float f0Scalar) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    float NdotV = max(dot(N, V), 0.001);
    vec3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float r = clamp(roughness, 0.04, 0.99);
    float a = r * r;
    float a2 = a * a;

    // Trowbridge-Reitz GGX NDF
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-6);

    // Smith Schlick-GGX geometry term
    float k = (r + 1.0) * (r + 1.0) * 0.125;
    float gV = NdotV / (NdotV * (1.0 - k) + k);
    float gL = NdotL / (NdotL * (1.0 - k) + k);
    float G = gV * gL;

    // Schlick Fresnel
    vec3 F0 = vec3(f0Scalar);
    vec3 F = F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);

    vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
    vec3 kD = vec3(1.0) - F;
    vec3 diffuse = kD * albedoLin / PI;

    return (diffuse + specular) * NdotL;
}

// -----------------------------------------------------------------------------
// 24-Step 3D Depth-Buffer Contact Shadow Ray-March
// -----------------------------------------------------------------------------
float computeOrbContactShadow(vec3 P3D, vec3 N, float zMeters, vec3 orbPos) {
    vec3 toOrb = orbPos - P3D;
    float dist = length(toOrb);
    if (dist < 0.10) {
        return 1.0;
    }

    vec3 L = toOrb / dist;
    // Offset ray origin slightly along surface normal and toward orb to prevent self-shadowing
    vec3 rayStart = P3D + N * (0.04 + 0.005 * zMeters) + L * 0.035;
    vec3 rayVec = orbPos - rayStart;

    float jitter = ignNoise(gl_FragCoord.xy);
    const int STEPS = 24;
    float visibility = 1.0;

    for (int s = 0; s < STEPS; s++) {
        float tLin = (float(s) + jitter) / float(STEPS);
        // Front-weighted step distribution captures tight chair/curb contact shadows cleanly
        float t = mix(tLin, tLin * tLin, 0.32);
        if (t > 0.96) {
            break;
        }

        vec3 sampleP = rayStart + rayVec * t;
        float rayZ = -sampleP.z;
        if (rayZ <= uCameraNear * 0.5) {
            continue;
        }

        vec2 suv = projectToUv(sampleP);
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            continue;
        }

        float sceneZ = sampleDepthMeters(suv);
        float diff = rayZ - sceneZ;

        // Depth-scaled thickness avoids false shadows behind thin foreground streetlamps
        float minBias = 0.045 + 0.008 * rayZ;
        float maxThickness = 0.55 + 0.14 * rayZ;

        if (diff > minBias && diff < maxThickness) {
            float penumbra = smoothstep(minBias, minBias + 0.11 + 0.02 * rayZ, diff);
            float backFade = 1.0 - smoothstep(maxThickness * 0.62, maxThickness, diff);
            float distanceSoften = mix(0.90, 0.45, t);
            float occ = penumbra * backFade * distanceSoften;
            visibility = min(visibility, 1.0 - occ);
            if (visibility < 0.05) {
                break;
            }
        }
    }

    return clamp(visibility, 0.0, 1.0);
}

// -----------------------------------------------------------------------------
// Anisotropic Vertical Wet-Road / Puddle Reflection Streak for Dynamic Light Orb
// -----------------------------------------------------------------------------
vec3 computeOrbPuddleStreak(
    vec2 uv,
    vec3 P3D,
    float zMeters,
    float wetMask,
    float puddleMask,
    vec2 rippleGrad,
    float shadowVis
) {
    if (wetMask <= 0.02) {
        return vec3(0.0);
    }
    if (uOrbPos.z >= -0.25) {
        return vec3(0.0);
    }

    vec2 orbUv = projectToUv(uOrbPos);
    float dy = uv.y - orbUv.y;
    if (dy <= 0.0) {
        return vec3(0.0);
    }

    float aspect = uResolution.x / max(uResolution.y, 1.0);
    // Subtle cobblestone micro-variation along screen ground coordinates
    float cobble = sin(P3D.x * 26.0 + sin(P3D.z * 19.0)) * 0.5 + 0.5;
    float dx = (uv.x - orbUv.x) * aspect + rippleGrad.x * 0.038 + (cobble - 0.5) * 0.007 * (1.0 - puddleMask * 0.7);

    // Narrower mirror column on puddles, wider shimmer column on rough wet cobbles
    float width = mix(0.032, 0.014, puddleMask) + dy * mix(0.075, 0.032, puddleMask);
    float hProfile = exp(-(dx * dx) / max(2.0 * width * width, 1e-5));
    float vProfile = smoothstep(0.0, 0.025, dy) * exp(-dy * mix(4.6, 2.3, puddleMask));

    // Fade gently if road pixel is behind the orb or very far away
    float orbZ = -uOrbPos.z;
    float depthAlign = smoothstep(orbZ + 4.5, orbZ - 0.5, zMeters);
    float distAtten = 1.0 / (dot(uOrbPos - P3D, uOrbPos - P3D) * 0.14 + 1.0);

    float rippleShimmer = 1.0 + rippleGrad.y * 0.35;
    float shadowFactor = mix(0.35, 1.0, shadowVis);
    float strength = hProfile * vProfile * depthAlign * distAtten * wetMask * (0.42 + 0.58 * puddleMask) * shadowFactor * max(rippleShimmer, 0.25);

    return uOrbColor * (uOrbIntensity * 0.055 * strength);
}

// -----------------------------------------------------------------------------
// Visible Glowing Light Orb Core & Depth-Tested Volumetric Halo
// -----------------------------------------------------------------------------
vec3 computeVisibleOrb(vec2 uv, float zMeters, float skyMask) {
    if (uOrbPos.z >= -0.25) {
        return vec3(0.0);
    }

    vec3 rayDir = normalize(reconstructPos3D(uv, 1.0));
    float tProj = dot(uOrbPos, rayDir);
    if (tProj <= 0.20) {
        return vec3(0.0);
    }

    vec3 closest = rayDir * tProj;
    float dPerp = length(uOrbPos - closest);
    float r = max(uOrbRadius, 0.04);

    // Effective scene depth (sky is at far plane)
    float sceneZ = mix(zMeters, uCameraFar, smoothstep(0.45, 0.75, skyMask));

    // Ray-sphere intersection depth for crisp occlusion behind foreground lamps/chairs
    float inside = max(r * r - dPerp * dPerp, 0.0);
    float hitT = max(tProj - sqrt(inside), 0.1);
    float hitZ = -(rayDir * hitT).z;
    float centerZ = -uOrbPos.z;

    float coreVis = smoothstep(hitZ - 0.10, hitZ + 0.08, sceneZ);
    float haloVis = smoothstep(centerZ - 0.32, centerZ + 0.24, sceneZ);

    // White-hot physical bulb core + vibrant colored corona + soft outer scatter halo
    float core = exp(-pow(dPerp / (r * 0.76), 2.4)) * coreVis;
    float corona = exp(-dPerp / (r * 1.45)) * coreVis;
    float halo = exp(-dPerp / (r * 4.4)) * haloVis;

    vec3 whiteCore = mix(uOrbColor, vec3(1.0, 0.99, 0.96), 0.78);
    return whiteCore * (core * 2.4) + uOrbColor * (corona * 0.95 + halo * 0.24);
}

// -----------------------------------------------------------------------------
// Main Pass 1 Entry Point
// -----------------------------------------------------------------------------
void main() {
    vec2 uv = vUv;

    // Sample geometry & masks
    vec3 masks = texture(uMasks, uv).rgb;
    float skyMask = masks.r;
    float wetMask = masks.g;
    float puddleMask = masks.b;

    float zMeters = sampleDepthMeters(uv);
    vec3 P3D = reconstructPos3D(uv, zMeters);
    vec3 N = normalize(texture(uNormals, uv).rgb * 2.0 - 1.0);

    // -------------------------------------------------------------------------
    // 1. Puddle Ripple UV Bending & Normal Perturbation (only when rain > 0)
    // -------------------------------------------------------------------------
    vec2 rippleGrad = vec2(0.0);
    vec2 sampleUv = uv;
    if (uRain > 0.001 && wetMask > 0.05 && skyMask < 0.5) {
        rippleGrad = computePuddleRipples(P3D, zMeters, wetMask, puddleMask);

        // Perturb surface normal gently for live specular shimmer
        N = normalize(N + vec3(rippleGrad.x, 0.0, rippleGrad.y) * 0.16);

        // Gently bend UV on puddles/wet cobblestones (with depth-edge guard to avoid tearing objects)
        vec2 uvBend = vec2(rippleGrad.x, rippleGrad.y) * (0.0028 * mix(0.35, 1.0, puddleMask));
        vec2 candidateUv = clamp(uv + uvBend, vec2(0.001), vec2(0.999));
        float candidateZ = sampleDepthMeters(candidateUv);
        float edgeGuard = 1.0 - smoothstep(0.35, 0.95, abs(candidateZ - zMeters));
        sampleUv = mix(uv, candidateUv, edgeGuard);
    }

    // -------------------------------------------------------------------------
    // 2. Exact Display Relighting Formula (0/255 identity when k_i = 1, tint = 1)
    // -------------------------------------------------------------------------
    vec3 P_lin = srgbToLinear(texture(uBase, sampleUv).rgb);

    float awningMask = computeAwningChaseMask(uv.x);
    vec3 dimAccum = vec3(0.0);
    vec3 boostAccum = vec3(0.0);

    for (int i = 0; i < 7; i++) {
        float ki = uLightK[i];
        if (i == uAwningIndex) {
            ki *= awningMask;
        }
        vec3 desired = vec3(ki) * uLightTint[i];
        vec3 deltaFactor = desired - vec3(1.0);

        if (any(notEqual(deltaFactor, vec3(0.0)))) {
            vec3 L = sampleLightLinear(i, sampleUv);
            dimAccum += min(deltaFactor, vec3(0.0)) * L;
            boostAccum += max(deltaFactor, vec3(0.0)) * L;
        }
    }

    // Apply dimming directly in linear space
    vec3 D = max(P_lin + dimAccum, vec3(0.0));

    // Shared PBR inputs only computed when dynamic lighting (Orb or Lightning) is active
    vec3 dynamicBoost = vec3(0.0);
    vec3 orbCoreOverlay = vec3(0.0);

    bool needDynamic = (uOrbEnabled > 0.5) || (uLightningFlash > 0.001);
    vec3 albedoLin = vec3(0.0);
    vec3 V = vec3(0.0, 0.0, 1.0);
    float roughness = mix(0.72, mix(0.09, 0.045, puddleMask), wetMask);
    float f0Scalar = mix(0.04, 0.055, wetMask);

    if (needDynamic) {
        albedoLin = srgbToLinear(texture(uAlbedo, uv).rgb);
        V = normalize(-P3D);
    }

    // -------------------------------------------------------------------------
    // 3. Dynamic 3D Light Orb Relighting
    // -------------------------------------------------------------------------
    if (uOrbEnabled > 0.5) {
        if (skyMask < 0.95) {
            vec3 toOrb = uOrbPos - P3D;
            float dist2 = dot(toOrb, toOrb);
            float dist = sqrt(max(dist2, 1e-6));
            vec3 L = toOrb / dist;

            float NdotL = dot(N, L);
            float shadowVis = 1.0;
            if (NdotL > 0.0) {
                shadowVis = computeOrbContactShadow(P3D, N, zMeters, uOrbPos);
            }

            // Inverse-square attenuation with soft physical radius term
            float atten = uOrbIntensity / (dist2 + 0.30);
            vec3 brdf = evaluateGGX(N, V, L, albedoLin, roughness, f0Scalar);
            vec3 directOrb = brdf * uOrbColor * atten * shadowVis * (1.0 - skyMask);

            // Soft close-range omnidirectional bounce fill (prevents pitch-black backsides)
            float wrap = clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0);
            vec3 bounceFill = albedoLin * uOrbColor * (atten * 0.032 * wrap * mix(0.35, 1.0, shadowVis) * (1.0 - skyMask));

            // Long anisotropic wet-road / puddle reflection streak
            vec3 streak = computeOrbPuddleStreak(uv, P3D, zMeters, wetMask, puddleMask, rippleGrad, shadowVis);

            dynamicBoost += directOrb + bounceFill + streak;
        }

        // Depth-tested visible orb core & halo (added in linear HDR after Reinhard compression)
        orbCoreOverlay = computeVisibleOrb(uv, zMeters, skyMask);
    }

    // -------------------------------------------------------------------------
    // 4. Lightning Normal-Map + Wet-Road GGX Illumination
    // -------------------------------------------------------------------------
    if (uLightningFlash > 0.001) {
        vec3 lightningCol = vec3(0.72, 0.84, 1.0);
        vec3 skyDir = normalize(vec3((uLightningOrigin.x - 0.5) * 1.4, 0.88, 0.28));

        if (skyMask < 0.98) {
            float wetRough = mix(0.66, mix(0.09, 0.05, puddleMask), wetMask);
            vec3 ggxFlash = evaluateGGX(N, V, skyDir, albedoLin, wetRough, f0Scalar);

            // Broad overhead sky hemisphere diffuse fill
            float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 hemiFill = albedoLin * (hemi * 0.28 / PI);

            dynamicBoost += (ggxFlash * 2.4 + hemiFill) * lightningCol * (uLightningFlash * (1.0 - skyMask));
        }

        // Atmospheric cloud sheet illumination behind buildings in the sky corridor
        if (skyMask > 0.02) {
            float aspect = uResolution.x / max(uResolution.y, 1.0);
            vec2 skyDelta = (uv - uLightningOrigin) * vec2(aspect, 1.0);
            float cloudGlow = exp(-length(skyDelta) * 2.6) * 0.65 + 0.16;
            dynamicBoost += lightningCol * (cloudGlow * uLightningFlash * skyMask * 0.55);
        }
    }

    // -------------------------------------------------------------------------
    // 5. Invertible Reinhard HDR Compression (K = 0.97)
    // Mathematically exact identity when totalBoost == 0:
    //   H = D / (1 - K*D),  H / (1 + K*H) == D
    // -------------------------------------------------------------------------
    vec3 totalBoost = boostAccum + dynamicBoost;
    vec3 col = D;

    if (any(greaterThan(totalBoost, vec3(0.0)))) {
        float K = clamp(uReinhardK, 0.0, 0.995);
        vec3 D_clamped = clamp(D, vec3(0.0), vec3(1.0));
        vec3 D_hdr = D_clamped / max(vec3(1.0) - K * D_clamped, vec3(1.0 - K));
        vec3 H_total = D_hdr + totalBoost;
        col = H_total / (vec3(1.0) + K * H_total);
    }

    // Add glowing Light Orb emissive core & halo in linear HDR space
    col += orbCoreOverlay;

    if (uFboIsSrgb == 1) {
        col = linearToSrgb(clamp(col, 0.0, 1.0));
    }

    fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
