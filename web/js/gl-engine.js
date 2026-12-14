/**
 * North End Relight — Zero-Dependency WebGL2 Two-Pass Relighting Engine
 *
 * Implements the full interactive relighting pipeline:
 *   Pass 1 (relight.frag.glsl -> RGBA16F FBO):
 *     - Exact 0/255 identity at k = 1 via IEC 61966-2-1 sRGB<->Linear + invertible Reinhard (K = 0.97)
 *     - 7 decomposed light layers with per-lamp physics (incandescent, sodium, neon, awning chase)
 *     - 3D ground-plane puddle ripples (UV reflection bending + normal perturbation)
 *     - Dynamic 3D Light Orb (24-step depth contact shadows, Cook-Torrance GGX, puddle streak, depth-occluded orb)
 *     - Normal-map + wet-road GGX lightning illumination
 *   Pass 2 (postfx.frag.glsl -> Screen Canvas):
 *     - Distance/height fog + 1/4-res blurred lamp scatter + orb mist scatter
 *     - 8 depth-stacked backlit rain streak layers (1/50s shutter, DoF bokeh, Henyey-Greenstein g=0.65)
 *     - Procedural jagged random-walk lightning bolt masked to sky
 *     - Camera modes: None (exact sRGB), Photo (bloom + linear shot/read noise + 35mm vignette),
 *       CCTV (barrel distortion + 640x360 grid + monochrome grade + scanlines + 15fps cadence)
 *
 * Coordinate Convention:
 *   - All uploaded PNG textures use UNPACK_FLIP_Y_WEBGL = false -> UV (0,0) = top-left, (1,1) = bottom-right.
 *   - Camera space: origin at camera (0,0,0), +X right, +Y up, +Z toward camera (-Z forward).
 */

const CAMERA_MODE_MAP = {
    none: 0,
    photo: 1,
    cctv: 2,
};

const CAMERA_MODE_NAMES = ['none', 'photo', 'cctv'];

function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
    return a + (b - a) * t;
}

function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

function srgbChannelToLinear(c) {
    const v = clamp(c, 0.0, 1.0);
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearChannelToSrgb(c) {
    const v = clamp(c, 0.0, 1.0);
    return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1.0 / 2.4) - 0.055;
}

function rgbToHex(r, g, b) {
    const toByte = (v) => clamp(Math.round(v * 255), 0, 255).toString(16).padStart(2, '0');
    return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

function parseColorInput(hexOrRgb) {
    let srgb = [1.0, 0.72, 0.42];
    if (typeof hexOrRgb === 'string') {
        let hex = hexOrRgb.trim().replace(/^#/, '');
        if (hex.length === 3) {
            hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
        }
        if (hex.length === 6) {
            const num = parseInt(hex, 16);
            if (!Number.isNaN(num)) {
                srgb = [
                    ((num >> 16) & 255) / 255,
                    ((num >> 8) & 255) / 255,
                    (num & 255) / 255,
                ];
            }
        }
    } else if (Array.isArray(hexOrRgb) && hexOrRgb.length >= 3) {
        const maxVal = Math.max(hexOrRgb[0], hexOrRgb[1], hexOrRgb[2]);
        const div = maxVal > 1.0 ? 255.0 : 1.0;
        srgb = [
            clamp(hexOrRgb[0] / div, 0, 1),
            clamp(hexOrRgb[1] / div, 0, 1),
            clamp(hexOrRgb[2] / div, 0, 1),
        ];
    } else if (hexOrRgb && typeof hexOrRgb === 'object') {
        const r = hexOrRgb.r ?? 1;
        const g = hexOrRgb.g ?? 1;
        const b = hexOrRgb.b ?? 1;
        const div = Math.max(r, g, b) > 1.0 ? 255.0 : 1.0;
        srgb = [clamp(r / div, 0, 1), clamp(g / div, 0, 1), clamp(b / div, 0, 1)];
    }

    return {
        srgb,
        linear: [
            srgbChannelToLinear(srgb[0]),
            srgbChannelToLinear(srgb[1]),
            srgbChannelToLinear(srgb[2]),
        ],
        hex: rgbToHex(srgb[0], srgb[1], srgb[2]),
    };
}

function formatShaderError(source, log, label) {
    const lines = source.split('\n');
    const numbered = lines
        .map((line, i) => `${String(i + 1).padStart(4, ' ')} | ${line}`)
        .join('\n');
    return `[NorthEndRelightEngine] Shader compile error (${label}):\n${log}\n--- Source ---\n${numbered}`;
}

export class NorthEndRelightEngine {
    constructor(options = {}) {
        this.options = options;
        this.canvas = null;
        this.gl = null;
        this.config = null;
        this.ready = false;

        // GPU resources
        this._vao = null;
        this._pass1Program = null;
        this._pass2Program = null;
        this._pass1Uniforms = {};
        this._pass2Uniforms = {};
        this._fbo = null;
        this._fboTex = null;
        this._fboFormat = 'RGBA16F';
        this._fboIsSrgb = 0;

        // Textures map
        this._textures = {
            base: null,
            albedo: null,
            depth: null,
            normals: null,
            masks: null,
            lights: new Array(7).fill(null),
            lightBlurs: new Array(7).fill(null),
        };

        // Cached CPU-side pixel buffers for interactive 3D depth picking & sky bolt placement
        this._depthBuffer = null; // { width, height, data: Uint8ClampedArray }
        this._masksBuffer = null; // { width, height, data: Uint8ClampedArray }
        this._skyCorridor = { minU: 0.32, maxU: 0.68, topV: 0.04 };

        // Camera & projection parameters (populated from scene_config.json)
        this._width = 1280;
        this._height = 720;
        this._tanHalfFovX = 18.0 / 35.0;
        this._tanHalfFovY = (18.0 / 35.0) / (1280 / 720);
        this._cameraNear = 1.5;
        this._cameraFar = 55.0;
        this._depthGamma = 1.45;
        this._cameraHeight = 1.6;
        this._focusDistance = 6.0;
        this._reinhardK = 0.97;

        // 7-light physics state array
        this._lights = [];
        this._awningIndex = 1;
        this._awningUvSpan = [0.0, 0.5];
        this._staggerTimers = [];

        // Uniform typed arrays (pre-allocated to avoid GC churn per frame)
        this._uLightScale = new Float32Array(7);
        this._uLightK = new Float32Array(7);
        this._uLightTint = new Float32Array(21);
        this._uLightPos3D = new Float32Array(21);
        this._uLightColor = new Float32Array(21);

        // Dynamic 3D Light Orb controller (matches UI default Amber #ffb84d)
        const initColor = parseColorInput('#ffb84d');
        this._orb = {
            enabled: false,
            autoOrbit: true,
            orbitPhase: 0.0,
            pos: [0.0, -0.35, -5.8],
            targetPos: [0.0, -0.35, -5.8],
            colorHex: initColor.hex,
            colorSrgb: initColor.srgb,
            colorLinear: initColor.linear,
            intensity: 24.0,
            radius: 0.13,
        };

        // Weather & lightning state
        this._rain = 0.0;
        this._fog = 0.0;
        this._lightning = {
            active: false,
            elapsed: 0.0,
            duration: 0.72,
            flash: 0.0,
            bolt: 0.0,
            seed: 1.0,
            origin: [0.5, 0.02],
        };

        // Camera mode: 0 = none, 1 = photo, 2 = cctv
        this._cameraMode = 0;

        // Animation loop & timing
        this._rafId = null;
        this._paused = false;
        this._lastTimestamp = 0;
        this._simTime = 0.0;
        this._renderTime = 0.0;
        this._frameIndex = 0;
        this._cctvAccum = 0.0;
        this._forceRenderFlag = true;

        // Telemetry / debug metrics
        this._metrics = {
            ready: false,
            fps: 0,
            frameTimeMs: 0,
            frameCount: 0,
            renderedFrames: 0,
            loadedTextures: 0,
            totalTextures: 19,
            fboFormat: 'unknown',
            fboIsSrgb: false,
            shaders: {
                quadVert: 'pending',
                relightFrag: 'pending',
                postfxFrag: 'pending',
                pass1Link: 'pending',
                pass2Link: 'pending',
                lastError: null,
            },
        };
        this._fpsWindowFrames = 0;
        this._fpsWindowStart = 0;
    }

    // =========================================================================
    // Initialization & Resource Loading
    // =========================================================================
    async init(canvasOrSelector, configUrl = '../assets/processed/scene_config.json') {
        const canvas = typeof canvasOrSelector === 'string'
            ? document.querySelector(canvasOrSelector)
            : canvasOrSelector;

        if (!canvas) {
            throw new Error('[NorthEndRelightEngine] Canvas element not found.');
        }
        this.canvas = canvas;

        const gl = canvas.getContext('webgl2', {
            alpha: false,
            antialias: false,
            depth: false,
            stencil: false,
            premultipliedAlpha: false,
            preserveDrawingBuffer: true,
            powerPreference: 'high-performance',
        });

        if (!gl) {
            throw new Error('[NorthEndRelightEngine] WebGL2 is not supported by this browser/GPU.');
        }
        this.gl = gl;

        // Load scene_config.json
        const resolvedConfigUrl = new URL(configUrl, window.location.href);
        const configResp = await fetch(resolvedConfigUrl.href);
        if (!configResp.ok) {
            throw new Error(`[NorthEndRelightEngine] Failed to load scene_config.json (${configResp.status}): ${resolvedConfigUrl.href}`);
        }
        const config = await configResp.json();
        this.config = config;

        const assetsBaseUrl = new URL('./', resolvedConfigUrl);
        this._initCameraParams(config);
        this._initLightStates(config);

        // Set internal canvas resolution to exact source photo dimensions
        canvas.width = this._width;
        canvas.height = this._height;

        // Resolve shader URLs relative to this module (or custom override)
        const shadersBase = this.options.shadersBaseUrl
            ? new URL(this.options.shadersBaseUrl, window.location.href)
            : new URL('../shaders/', import.meta.url);

        const [quadSrc, relightSrc, postfxSrc] = await Promise.all([
            this._fetchText(new URL('quad.vert.glsl', shadersBase).href),
            this._fetchText(new URL('relight.frag.glsl', shadersBase).href),
            this._fetchText(new URL('postfx.frag.glsl', shadersBase).href),
        ]);

        // Compile & link Pass 1 and Pass 2 shader programs
        this._buildPrograms(quadSrc, relightSrc, postfxSrc);

        // Create empty VAO for vertexless gl_VertexID fullscreen triangle
        this._vao = gl.createVertexArray();

        // Create Pass 1 RGBA16F (or RGBA8 fallback) FBO
        this._createPass1Fbo();

        // Load all 19 textures concurrently
        await this._loadAllTextures(assetsBaseUrl, config);

        // Finalize camera-space 3D light coordinates (after depth/config check)
        this._normalizeLightPositions3D(config);

        // Initialize orb position along orbit start
        this._updateOrbOrbitPosition(0.0, true);

        this.ready = true;
        this._metrics.ready = true;
        this._forceRenderFlag = true;

        // Render first exact synchronous frame immediately
        this.renderFrame();

        // Start RAF loop
        this._startLoop();

        return this.config;
    }

    _initCameraParams(config) {
        const cam = config.camera || {};
        this._width = config.width || 1280;
        this._height = config.height || 720;

        const focalMm = cam.focal_length_mm ?? 35.0;
        const sensorWidthMm = cam.sensor_width_mm ?? 36.0;
        const aspect = this._width / Math.max(this._height, 1);

        this._tanHalfFovX = (sensorWidthMm * 0.5) / focalMm;
        this._tanHalfFovY = this._tanHalfFovX / aspect;
        this._cameraNear = cam.near_m ?? 1.5;
        this._cameraFar = cam.far_m ?? 55.0;
        this._depthGamma = cam.depth_gamma ?? 1.45;
        this._cameraHeight = cam.height_m ?? 1.6;
        this._focusDistance = cam.focus_distance_m ?? 6.0;
        this._reinhardK = config.reinhard_k ?? 0.97;
    }

    _initLightStates(config) {
        const rawLights = Array.isArray(config.lights) ? config.lights : [];
        this._lights = [];
        this._awningIndex = -1;
        this._awningUvSpan = [0.0, 0.5];

        for (let i = 0; i < 7; i++) {
            const cfg = rawLights[i] || {
                id: `light_${i}`,
                index: i,
                name: `Light ${i}`,
                type: 'incandescent',
                color_hex: '#ffbb77',
                color_rgb: [1.0, 0.73, 0.47],
                uv: [0.5, 0.5],
                uv_span: [0.0, 1.0],
                pos_3d: [0.0, 1.5, -8.0],
                layer_file: `light_${i}.png`,
                blur_file: `light_${i}_blur.png`,
                linear_scale: 1.0,
                default_k: 1.0,
            };

            const defaultK = cfg.default_k ?? 1.0;
            const parsedColor = cfg.color_rgb
                ? parseColorInput(cfg.color_rgb)
                : parseColorInput(cfg.color_hex || '#ffbb77');

            const isAwning = cfg.type === 'awning_chase';
            if (isAwning && this._awningIndex === -1) {
                this._awningIndex = i;
                if (Array.isArray(cfg.uv_span) && cfg.uv_span.length >= 2) {
                    this._awningUvSpan = [cfg.uv_span[0], cfg.uv_span[1]];
                }
            }

            this._uLightScale[i] = cfg.linear_scale ?? 1.0;
            this._uLightColor[i * 3 + 0] = parsedColor.linear[0];
            this._uLightColor[i * 3 + 1] = parsedColor.linear[1];
            this._uLightColor[i * 3 + 2] = parsedColor.linear[2];

            this._lights.push({
                id: cfg.id || `light_${i}`,
                index: i,
                name: cfg.name || `Light ${i}`,
                type: cfg.type || 'incandescent',
                colorHex: cfg.color_hex || parsedColor.hex,
                colorLinear: parsedColor.linear,
                uv: Array.isArray(cfg.uv) ? [...cfg.uv] : [0.5, 0.5],
                uvSpan: Array.isArray(cfg.uv_span) ? [...cfg.uv_span] : [0.0, 1.0],
                pos3d: [0, 0, -8], // normalized in _normalizeLightPositions3D
                rawPos3d: Array.isArray(cfg.pos_3d) ? [...cfg.pos_3d] : [0, 1.5, -8],
                layerFile: cfg.layer_file || `light_${i}.png`,
                blurFile: cfg.blur_file || `light_${i}_blur.png`,
                linearScale: cfg.linear_scale ?? 1.0,
                defaultK,

                // Physics state
                target: defaultK,
                current: defaultK,
                lastLitTarget: Math.max(defaultK, 1.0),
                tint: [1.0, 1.0, 1.0],
                wasOff: defaultK <= 0.02,

                // Sodium warm-up state (0..1 over 1.5s)
                warmup: defaultK > 0.02 ? 1.0 : 0.0,
                warming: false,

                // Neon electrical ignition flicker state (~0.65s)
                flickerActive: false,
                flickerTime: 0.0,
                flickerDuration: 0.65,
                flickerSeed: (i + 1) * 3.17,

                // Awning chase wave state (0..1 over 0.85s)
                chaseProgress: defaultK > 0.02 ? 1.0 : 0.0,
            });
        }

        // Sync initial typed arrays
        this._syncLightUniformArrays();
    }

    /**
     * Converts light pos_3d from scene_config.json into exact shader camera space:
     *   +X right, +Y up, +Z toward camera (-Z forward), camera at (0, 0, 0).
     * Automatically detects whether scene_config.json stored +Z forward vs -Z forward,
     * and whether Y is camera-relative (0 at camera) vs ground-relative (0 at street, camera at height_m).
     */
    _normalizeLightPositions3D(config) {
        let camYErrSum = 0;
        let worldYErrSum = 0;
        let sampleCount = 0;

        for (let i = 0; i < this._lights.length; i++) {
            const l = this._lights[i];
            const raw = l.rawPos3d;
            const zDist = Math.max(Math.abs(raw[2] || 8.0), 0.5);
            const expectedCamY = ((0.5 - l.uv[1]) * 2.0) * this._tanHalfFovY * zDist;
            camYErrSum += Math.abs(raw[1] - expectedCamY);
            worldYErrSum += Math.abs((raw[1] - this._cameraHeight) - expectedCamY);
            sampleCount++;
        }

        const isWorldY = sampleCount > 0 && worldYErrSum < camYErrSum * 0.65;

        for (let i = 0; i < this._lights.length; i++) {
            const l = this._lights[i];
            const raw = l.rawPos3d;
            const zDist = Math.max(Math.abs(raw[2] || 8.0), 0.5);
            const camX = raw[0];
            const camY = isWorldY ? raw[1] - this._cameraHeight : raw[1];
            const camZ = -zDist; // Always negative (-Z forward) in camera space

            l.pos3d = [camX, camY, camZ];
            this._uLightPos3D[i * 3 + 0] = camX;
            this._uLightPos3D[i * 3 + 1] = camY;
            this._uLightPos3D[i * 3 + 2] = camZ;
        }
    }

    async _fetchText(url) {
        const resp = await fetch(url);
        if (!resp.ok) {
            throw new Error(`[NorthEndRelightEngine] Failed to fetch shader (${resp.status}): ${url}`);
        }
        return resp.text();
    }

    _compileShader(type, source, label) {
        const gl = this.gl;
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const log = gl.getShaderInfoLog(shader) || 'Unknown GLSL compile error';
            const msg = formatShaderError(source, log, label);
            this._metrics.shaders.lastError = msg;
            gl.deleteShader(shader);
            throw new Error(msg);
        }
        return shader;
    }

    _linkProgram(vertShader, fragShader, label) {
        const gl = this.gl;
        const program = gl.createProgram();
        gl.attachShader(program, vertShader);
        gl.attachShader(program, fragShader);
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const log = gl.getProgramInfoLog(program) || 'Unknown program link error';
            const msg = `[NorthEndRelightEngine] Program link error (${label}):\n${log}`;
            this._metrics.shaders.lastError = msg;
            gl.deleteProgram(program);
            throw new Error(msg);
        }
        return program;
    }

    _buildPrograms(quadSrc, relightSrc, postfxSrc) {
        const gl = this.gl;

        const vs = this._compileShader(gl.VERTEX_SHADER, quadSrc, 'quad.vert.glsl');
        this._metrics.shaders.quadVert = 'ok';

        const fs1 = this._compileShader(gl.FRAGMENT_SHADER, relightSrc, 'relight.frag.glsl');
        this._metrics.shaders.relightFrag = 'ok';

        const fs2 = this._compileShader(gl.FRAGMENT_SHADER, postfxSrc, 'postfx.frag.glsl');
        this._metrics.shaders.postfxFrag = 'ok';

        this._pass1Program = this._linkProgram(vs, fs1, 'Pass1-Relight');
        this._metrics.shaders.pass1Link = 'ok';

        this._pass2Program = this._linkProgram(vs, fs2, 'Pass2-PostFX');
        this._metrics.shaders.pass2Link = 'ok';

        gl.deleteShader(vs);
        gl.deleteShader(fs1);
        gl.deleteShader(fs2);

        this._cacheUniformLocations();
    }

    _cacheUniformLocations() {
        const gl = this.gl;

        const p1Names = [
            'uBase', 'uAlbedo', 'uDepth', 'uNormals', 'uMasks',
            'uLight0', 'uLight1', 'uLight2', 'uLight3', 'uLight4', 'uLight5', 'uLight6',
            'uResolution', 'uTime',
            'uTanHalfFov', 'uCameraNear', 'uCameraFar', 'uDepthGamma', 'uReinhardK',
            'uLightScale', 'uLightK', 'uLightTint',
            'uAwningIndex', 'uAwningChaseProgress', 'uAwningUvSpan',
            'uRain',
            'uOrbEnabled', 'uOrbPos', 'uOrbColor', 'uOrbIntensity', 'uOrbRadius',
            'uLightningFlash', 'uLightningOrigin',
            'uFboIsSrgb',
        ];
        this._pass1Uniforms = {};
        for (const name of p1Names) {
            this._pass1Uniforms[name] = gl.getUniformLocation(this._pass1Program, name);
        }

        const p2Names = [
            'uPass1Color', 'uDepth', 'uNormals', 'uMasks',
            'uLightBlur0', 'uLightBlur1', 'uLightBlur2', 'uLightBlur3',
            'uLightBlur4', 'uLightBlur5', 'uLightBlur6',
            'uResolution', 'uTime', 'uFrameIndex',
            'uTanHalfFov', 'uCameraNear', 'uCameraFar', 'uDepthGamma', 'uCameraHeight', 'uFocusDistance',
            'uLightScale', 'uLightK', 'uLightTint', 'uLightPos3D', 'uLightColor',
            'uAwningIndex', 'uAwningChaseProgress', 'uAwningUvSpan',
            'uOrbEnabled', 'uOrbPos', 'uOrbColor', 'uOrbIntensity',
            'uFog', 'uRain',
            'uLightningFlash', 'uLightningBolt', 'uLightningSeed', 'uLightningOrigin',
            'uCameraMode', 'uFboIsSrgb',
        ];
        this._pass2Uniforms = {};
        for (const name of p2Names) {
            this._pass2Uniforms[name] = gl.getUniformLocation(this._pass2Program, name);
        }

        // Bind static texture sampler units once per program
        gl.useProgram(this._pass1Program);
        gl.uniform1i(this._pass1Uniforms.uBase, 0);
        gl.uniform1i(this._pass1Uniforms.uAlbedo, 1);
        gl.uniform1i(this._pass1Uniforms.uDepth, 2);
        gl.uniform1i(this._pass1Uniforms.uNormals, 3);
        gl.uniform1i(this._pass1Uniforms.uMasks, 4);
        for (let i = 0; i < 7; i++) {
            gl.uniform1i(this._pass1Uniforms[`uLight${i}`], 5 + i);
        }

        gl.useProgram(this._pass2Program);
        gl.uniform1i(this._pass2Uniforms.uPass1Color, 0);
        gl.uniform1i(this._pass2Uniforms.uDepth, 1);
        gl.uniform1i(this._pass2Uniforms.uNormals, 2);
        gl.uniform1i(this._pass2Uniforms.uMasks, 3);
        for (let i = 0; i < 7; i++) {
            gl.uniform1i(this._pass2Uniforms[`uLightBlur${i}`], 4 + i);
        }

        gl.useProgram(null);
    }

    _createPass1Fbo() {
        const gl = this.gl;

        // Check float/half-float FBO render target capability
        const extFloat = gl.getExtension('EXT_color_buffer_float');
        const extHalfFloat = gl.getExtension('EXT_color_buffer_half_float');
        const tryHalfFloat = Boolean(extFloat || extHalfFloat);

        const setupFbo = (useHalfFloat) => {
            if (this._fboTex) gl.deleteTexture(this._fboTex);
            if (this._fbo) gl.deleteFramebuffer(this._fbo);

            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

            if (useHalfFloat) {
                gl.texImage2D(
                    gl.TEXTURE_2D,
                    0,
                    gl.RGBA16F,
                    this._width,
                    this._height,
                    0,
                    gl.RGBA,
                    gl.HALF_FLOAT,
                    null
                );
            } else {
                gl.texImage2D(
                    gl.TEXTURE_2D,
                    0,
                    gl.RGBA8,
                    this._width,
                    this._height,
                    0,
                    gl.RGBA,
                    gl.UNSIGNED_BYTE,
                    null
                );
            }

            const fbo = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

            const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.bindTexture(gl.TEXTURE_2D, null);

            this._fbo = fbo;
            this._fboTex = tex;
            return status === gl.FRAMEBUFFER_COMPLETE;
        };

        if (tryHalfFloat && setupFbo(true)) {
            this._fboFormat = 'RGBA16F';
            this._fboIsSrgb = 0;
        } else {
            const ok = setupFbo(false);
            if (!ok) {
                throw new Error('[NorthEndRelightEngine] Failed to create Pass 1 framebuffer (both RGBA16F and RGBA8 failed).');
            }
            this._fboFormat = 'RGBA8';
            this._fboIsSrgb = 1;
        }

        this._metrics.fboFormat = this._fboFormat;
        this._metrics.fboIsSrgb = this._fboIsSrgb === 1;
    }

    _loadImage(url) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.decoding = 'async';
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error(`[NorthEndRelightEngine] Failed to load texture: ${url}`));
            img.src = url;
        });
    }

    _uploadTexture(image, filterMode) {
        const gl = this.gl;
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        // Critical: keep image top-left at UV (0,0) matching quad.vert.glsl & scene_config.json
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
        gl.bindTexture(gl.TEXTURE_2D, null);
        return tex;
    }

    _extractCpuPixelBuffer(image) {
        const w = image.naturalWidth || image.width;
        const h = image.naturalHeight || image.height;
        const off = document.createElement('canvas');
        off.width = w;
        off.height = h;
        const ctx = off.getContext('2d', { willReadFrequently: true });
        ctx.drawImage(image, 0, 0, w, h);
        const imgData = ctx.getImageData(0, 0, w, h);
        return { width: w, height: h, data: imgData.data };
    }

    _analyzeSkyCorridor() {
        const buf = this._masksBuffer;
        if (!buf) return;

        const { width, height, data } = buf;
        const maxRow = Math.floor(height * 0.55);
        let minX = width;
        let maxX = 0;
        let minY = height;
        let skyPixels = 0;

        for (let y = 0; y < maxRow; y += 2) {
            for (let x = 0; x < width; x += 2) {
                const idx = (y * width + x) * 4;
                const sky = data[idx]; // R channel = sky_mask
                if (sky > 120) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    skyPixels++;
                }
            }
        }

        if (skyPixels > 20 && maxX > minX) {
            const rawMinU = minX / width;
            const rawMaxU = maxX / width;
            const span = rawMaxU - rawMinU;
            const margin = Math.min(span * 0.18, 0.08);
            this._skyCorridor = {
                minU: clamp(rawMinU + margin, 0.08, 0.92),
                maxU: clamp(rawMaxU - margin, 0.08, 0.92),
                topV: clamp(minY / height, 0.0, 0.25),
            };
        }
    }

    async _loadAllTextures(assetsBaseUrl, config) {
        const gl = this.gl;
        this._metrics.loadedTextures = 0;
        this._metrics.totalTextures = 5 + 7 + 7;

        const trackLoad = async (relPath) => {
            const img = await this._loadImage(new URL(relPath, assetsBaseUrl).href);
            this._metrics.loadedTextures++;
            return img;
        };

        const assets = config.assets || {};
        const corePromises = [
            trackLoad(assets.base || 'base.png'),
            trackLoad(assets.albedo || 'albedo.png'),
            trackLoad(assets.depth_16rg || 'depth_16rg.png'),
            trackLoad(assets.normals || 'normals.png'),
            trackLoad(assets.masks || 'masks.png'),
        ];

        const lightPromises = this._lights.map((l) => trackLoad(l.layerFile));
        const blurPromises = this._lights.map((l) => trackLoad(l.blurFile));

        const [coreImgs, lightImgs, blurImgs] = await Promise.all([
            Promise.all(corePromises),
            Promise.all(lightPromises),
            Promise.all(blurPromises),
        ]);

        // Upload core textures (CRITICAL: depth_16rg MUST use GL_NEAREST to prevent RG byte-wrap artifacts!)
        this._textures.base = this._uploadTexture(coreImgs[0], gl.LINEAR);
        this._textures.albedo = this._uploadTexture(coreImgs[1], gl.LINEAR);
        this._textures.depth = this._uploadTexture(coreImgs[2], gl.NEAREST);
        this._textures.normals = this._uploadTexture(coreImgs[3], gl.LINEAR);
        this._textures.masks = this._uploadTexture(coreImgs[4], gl.LINEAR);

        // Cache CPU buffers for interactive 3D depth picking & sky bolt placement
        this._depthBuffer = this._extractCpuPixelBuffer(coreImgs[2]);
        this._masksBuffer = this._extractCpuPixelBuffer(coreImgs[4]);
        this._analyzeSkyCorridor();

        // Upload 7 light layers and 7 1/4-res blurred light glow maps
        for (let i = 0; i < 7; i++) {
            this._textures.lights[i] = this._uploadTexture(lightImgs[i], gl.LINEAR);
            this._textures.lightBlurs[i] = this._uploadTexture(blurImgs[i], gl.LINEAR);
        }
    }

    // =========================================================================
    // Public Light Control & Lamp Physics API
    // =========================================================================
    setLightTarget(index, value, instant = false) {
        if (index < 0 || index >= this._lights.length) return;
        const light = this._lights[index];
        const clamped = clamp(Number(value) || 0.0, 0.0, 2.0);
        const prevTarget = light.target;
        light.target = clamped;

        if (clamped > 0.05) {
            light.lastLitTarget = clamped;
        }

        if (instant) {
            light.current = clamped;
            light.wasOff = clamped <= 0.02;
            light.warming = false;
            light.warmup = clamped > 0.02 ? 1.0 : 0.0;
            light.flickerActive = false;
            light.flickerTime = 0.0;
            light.chaseProgress = clamped > 0.02 ? 1.0 : 0.0;
            light.tint = this._computeSteadyTint(light);
            this._syncLightUniformArrays();
            this._forceRenderFlag = true;
            return;
        }

        // Trigger turn-on physics when switching on from dark
        const turningOnFromDark = (light.wasOff || light.current < 0.04) && clamped > 0.05;
        if (turningOnFromDark) {
            if (light.type === 'sodium') {
                light.warming = true;
                light.warmup = Math.min(light.warmup, 0.02);
            } else if (light.type === 'neon') {
                light.flickerActive = true;
                light.flickerTime = 0.0;
                light.flickerSeed = Math.random() * 100.0 + index * 7.3;
            } else if (light.type === 'awning_chase') {
                light.chaseProgress = Math.min(light.chaseProgress, 0.02);
            }
            light.wasOff = false;
        } else if (clamped <= 0.02 && prevTarget > 0.02) {
            light.flickerActive = false;
            light.warming = false;
        }

        this._forceRenderFlag = true;
    }

    setAllLights(value, staggerMs = 0, farthestFirst = false) {
        this._clearStaggerTimers();
        const clamped = clamp(Number(value) || 0.0, 0.0, 2.0);

        const order = this._lights.map((l) => l.index);
        if (farthestFirst) {
            order.sort((a, b) => Math.abs(this._lights[b].pos3d[2]) - Math.abs(this._lights[a].pos3d[2]));
        }

        if (!staggerMs || staggerMs <= 0) {
            for (const idx of order) {
                this.setLightTarget(idx, clamped, false);
            }
            return;
        }

        order.forEach((idx, step) => {
            if (step === 0) {
                this.setLightTarget(idx, clamped, false);
            } else {
                const timerId = window.setTimeout(() => {
                    this.setLightTarget(idx, clamped, false);
                }, step * staggerMs);
                this._staggerTimers.push(timerId);
            }
        });
    }

    _clearStaggerTimers() {
        for (const id of this._staggerTimers) {
            clearTimeout(id);
        }
        this._staggerTimers = [];
    }

    _computeSteadyTint(light) {
        if ((light.type === 'incandescent' || light.type === 'awning_chase') && light.current > 0.001 && light.current < 0.85) {
            const dimT = clamp((0.85 - light.current) / 0.85, 0.0, 1.0);
            return [
                1.0 + 0.14 * dimT,
                1.0 - 0.24 * dimT,
                1.0 - 0.54 * dimT,
            ];
        }
        return [1.0, 1.0, 1.0];
    }

    _evalNeonFlicker(tNorm, seed) {
        // Authentic multi-strike gas-discharge ballast ignition over ~0.65s
        if (tNorm < 0.08) return 0.86;
        if (tNorm < 0.19) return 0.06;
        if (tNorm < 0.28) return 0.78;
        if (tNorm < 0.41) return 0.04;
        if (tNorm < 0.54) return 1.06 + 0.08 * Math.sin(tNorm * 140.0 + seed);
        if (tNorm < 0.63) return 0.28;
        if (tNorm < 0.84) return 0.90 + 0.14 * Math.sin(tNorm * 190.0 + seed * 1.7);
        return lerp(0.92, 1.0, (tNorm - 0.84) / 0.16);
    }

    _updateLights(dt) {
        for (let i = 0; i < this._lights.length; i++) {
            const l = this._lights[i];

            if (l.type === 'sodium') {
                if (l.target <= 0.02) {
                    // Cool down & extinguish cleanly
                    l.warming = false;
                    const alpha = 1.0 - Math.exp(-dt / 0.18);
                    l.current = lerp(l.current, 0.0, alpha);
                    if (l.current < 0.002) {
                        l.current = 0.0;
                        l.warmup = 0.0;
                        l.wasOff = true;
                        l.tint = [1.0, 1.0, 1.0];
                    } else {
                        l.tint = [1.08, 0.82, 0.58];
                    }
                } else if (l.warming) {
                    // 1.5-second sodium discharge warm-up: deep red -> sodium orange -> nominal
                    l.warmup = Math.min(1.0, l.warmup + dt / 1.5);
                    const w = l.warmup;
                    const intensityCurve = 0.12 + 0.88 * smoothstep(0.0, 1.0, w);
                    l.current = l.target * intensityCurve;

                    if (w < 0.35) {
                        const s = w / 0.35;
                        l.tint = [
                            lerp(1.30, 1.22, s),
                            lerp(0.24, 0.42, s),
                            lerp(0.08, 0.16, s),
                        ];
                    } else if (w < 0.78) {
                        const s = (w - 0.35) / 0.43;
                        l.tint = [
                            lerp(1.22, 1.08, s),
                            lerp(0.42, 0.78, s),
                            lerp(0.16, 0.48, s),
                        ];
                    } else {
                        const s = (w - 0.78) / 0.22;
                        l.tint = [
                            lerp(1.08, 1.0, s),
                            lerp(0.78, 1.0, s),
                            lerp(0.48, 1.0, s),
                        ];
                    }

                    if (l.warmup >= 1.0) {
                        l.warming = false;
                        l.current = l.target;
                        l.tint = [1.0, 1.0, 1.0];
                    }
                } else {
                    const alpha = 1.0 - Math.exp(-dt / 0.14);
                    l.current = lerp(l.current, l.target, alpha);
                    if (Math.abs(l.current - l.target) < 1e-4) {
                        l.current = l.target;
                    }
                    l.tint = [1.0, 1.0, 1.0];
                }
            } else if (l.type === 'neon') {
                if (l.flickerActive && l.target > 0.02) {
                    l.flickerTime += dt;
                    const tNorm = clamp(l.flickerTime / l.flickerDuration, 0.0, 1.0);
                    const flickerMul = this._evalNeonFlicker(tNorm, l.flickerSeed);
                    l.current = l.target * flickerMul;

                    // Subtle electrical arc surge color on initial strikes
                    const surge = flickerMul > 0.95 ? 0.12 * (1.0 - tNorm) : 0.0;
                    l.tint = [1.0 + surge * 0.4, 1.0 + surge, 1.0 + surge * 0.7];

                    if (tNorm >= 1.0) {
                        l.flickerActive = false;
                        l.current = l.target;
                        l.tint = [1.0, 1.0, 1.0];
                    }
                } else {
                    const alpha = 1.0 - Math.exp(-dt / 0.045);
                    l.current = lerp(l.current, l.target, alpha);
                    if (Math.abs(l.current - l.target) < 1e-4) {
                        l.current = l.target;
                    }
                    if (l.current <= 0.002 && l.target <= 0.02) {
                        l.current = 0.0;
                        l.wasOff = true;
                    }
                    l.tint = [1.0, 1.0, 1.0];
                }
            } else if (l.type === 'awning_chase') {
                if (l.target > 0.02) {
                    // Sequential left-to-right chase wave over ~0.85s
                    l.chaseProgress = Math.min(1.0, l.chaseProgress + dt / 0.85);
                    const alpha = 1.0 - Math.exp(-dt / 0.12);
                    l.current = lerp(l.current, l.target, alpha);
                    if (Math.abs(l.current - l.target) < 1e-4) {
                        l.current = l.target;
                    }
                    l.wasOff = false;
                    l.tint = this._computeSteadyTint(l);
                } else {
                    // Reverse chase off over ~0.65s while bulbs remain lit behind the receding head
                    if (l.chaseProgress > 0.0) {
                        l.chaseProgress = Math.max(0.0, l.chaseProgress - dt / 0.65);
                        l.current = Math.max(l.current, l.lastLitTarget * 0.95);
                    }
                    if (l.chaseProgress <= 0.001) {
                        l.chaseProgress = 0.0;
                        l.current = 0.0;
                        l.wasOff = true;
                        l.tint = [1.0, 1.0, 1.0];
                    } else {
                        l.tint = this._computeSteadyTint(l);
                    }
                }
            } else {
                // Incandescent: thermal filament ramp (faster heat-up, slower cool-down) + blackbody shift
                const tau = l.target > l.current ? 0.16 : 0.26;
                const alpha = 1.0 - Math.exp(-dt / tau);
                l.current = lerp(l.current, l.target, alpha);
                if (Math.abs(l.current - l.target) < 1e-4) {
                    l.current = l.target;
                }
                if (l.current <= 0.001 && l.target <= 0.02) {
                    l.current = 0.0;
                    l.wasOff = true;
                    l.tint = [1.0, 1.0, 1.0];
                } else {
                    if (l.current > 0.04) l.wasOff = false;
                    l.tint = this._computeSteadyTint(l);
                }
            }
        }

        this._syncLightUniformArrays();
    }

    _syncLightUniformArrays() {
        for (let i = 0; i < this._lights.length; i++) {
            const l = this._lights[i];
            this._uLightK[i] = l.current;
            this._uLightTint[i * 3 + 0] = l.tint[0];
            this._uLightTint[i * 3 + 1] = l.tint[1];
            this._uLightTint[i * 3 + 2] = l.tint[2];
        }
    }

    // =========================================================================
    // Public Dynamic 3D Light Orb API
    // =========================================================================
    setOrbEnabled(enabled) {
        this._orb.enabled = Boolean(enabled);
        this._forceRenderFlag = true;
    }

    setOrbColor(hexOrRgb) {
        const parsed = parseColorInput(hexOrRgb);
        this._orb.colorHex = parsed.hex;
        this._orb.colorSrgb = parsed.srgb;
        this._orb.colorLinear = parsed.linear;
        this._forceRenderFlag = true;
    }

    setOrbAutoOrbit(enabled) {
        this._orb.autoOrbit = Boolean(enabled);
        this._forceRenderFlag = true;
    }

    setOrbIntensity(intensity) {
        this._orb.intensity = clamp(Number(intensity) || 24.0, 1.0, 80.0);
        this._forceRenderFlag = true;
    }

    setOrbPosition3D(x, y, z, instant = false) {
        const camZ = z > 0 ? -z : z;
        this._orb.targetPos = [x, y, Math.min(camZ, -0.8)];
        if (instant) {
            this._orb.pos = [...this._orb.targetPos];
        }
        this._forceRenderFlag = true;
    }

    /**
     * Reads cached depth_16rg.png CPU buffer at normalized screen UV (0..1, top-left origin)
     * and places the 3D light orb gracefully in front of the clicked surface in camera space.
     */
    setOrbAtScreenUV(u, v, stopAutoOrbit = true, instant = false) {
        const cu = clamp(Number(u) || 0.5, 0.02, 0.98);
        const cv = clamp(Number(v) || 0.5, 0.02, 0.98);

        if (stopAutoOrbit) {
            this._orb.autoOrbit = false;
        }

        const isSky = this._sampleSkyMaskAtUV(cu, cv) > 0.5;
        let zMeters = isSky ? 8.5 : this.sampleDepthAtUV(cu, cv);

        // Float comfortably in front of the picked surface so it illuminates & casts crisp shadows
        const pullForward = Math.min(0.75, zMeters * 0.14);
        const orbZ = clamp(zMeters - pullForward, this._cameraNear + 0.45, 22.0);

        const pos3d = this._unprojectUVTo3D(cu, cv, orbZ);
        this._orb.targetPos = pos3d;
        if (instant) {
            this._orb.pos = [...pos3d];
        }
        this._forceRenderFlag = true;
        return pos3d;
    }

    sampleDepthAtUV(u, v) {
        const buf = this._depthBuffer;
        if (!buf) return 6.0;

        const { width, height, data } = buf;
        const cx = clamp(Math.round(u * (width - 1)), 0, width - 1);
        const cy = clamp(Math.round(v * (height - 1)), 0, height - 1);

        // Take robust 5x5 neighborhood median to avoid noisy edge picks
        const samples = [];
        for (let dy = -2; dy <= 2; dy++) {
            const py = clamp(cy + dy, 0, height - 1);
            for (let dx = -2; dx <= 2; dx++) {
                const px = clamp(cx + dx, 0, width - 1);
                const idx = (py * width + px) * 4;
                const dNorm = (data[idx] * 256.0 + data[idx + 1]) / 65535.0;
                const z = this._cameraNear + Math.pow(clamp(1.0 - dNorm, 0.0, 1.0), this._depthGamma) * (this._cameraFar - this._cameraNear);
                samples.push(z);
            }
        }
        samples.sort((a, b) => a - b);
        return samples[Math.floor(samples.length / 2)];
    }

    _sampleSkyMaskAtUV(u, v) {
        const buf = this._masksBuffer;
        if (!buf) return 0.0;
        const px = clamp(Math.round(u * (buf.width - 1)), 0, buf.width - 1);
        const py = clamp(Math.round(v * (buf.height - 1)), 0, buf.height - 1);
        return buf.data[(py * buf.width + px) * 4] / 255.0;
    }

    _unprojectUVTo3D(u, v, zMeters) {
        const ndcX = (u - 0.5) * 2.0;
        const ndcY = (0.5 - v) * 2.0;
        return [
            ndcX * this._tanHalfFovX * zMeters,
            ndcY * this._tanHalfFovY * zMeters,
            -zMeters,
        ];
    }

    getOrbScreenUV() {
        const [x, y, z] = this._orb.pos;
        const depth = Math.max(-z, 0.001);
        return [
            0.5 + 0.5 * (x / (depth * this._tanHalfFovX)),
            0.5 - 0.5 * (y / (depth * this._tanHalfFovY)),
        ];
    }

    _updateOrbOrbitPosition(dt, instant = false) {
        if (this._orb.enabled && this._orb.autoOrbit) {
            this._orb.orbitPhase += dt * 0.52;
            const t = this._orb.orbitPhase;

            // Graceful figure-8 glide down the North End street corridor:
            // sweeps in front of the foreground caffè tables, past the near streetlamp,
            // out toward the wet cobblestone mid-street & neon sign, bobbing 0.7-1.6m above road
            const zDist = 6.9 - 3.0 * Math.cos(t * 0.78);          // ~3.9m to ~9.9m
            const x = 1.35 * Math.sin(t) + 0.25 * Math.sin(t * 2.0);
            const heightAboveRoad = 1.12 + 0.44 * Math.sin(t * 1.45 + 0.6);
            const y = heightAboveRoad - this._cameraHeight;

            this._orb.targetPos = [x, y, -zDist];
        }

        if (instant) {
            this._orb.pos = [...this._orb.targetPos];
        } else {
            const alpha = 1.0 - Math.exp(-dt / 0.075);
            this._orb.pos[0] = lerp(this._orb.pos[0], this._orb.targetPos[0], alpha);
            this._orb.pos[1] = lerp(this._orb.pos[1], this._orb.targetPos[1], alpha);
            this._orb.pos[2] = lerp(this._orb.pos[2], this._orb.targetPos[2], alpha);
        }
    }

    // =========================================================================
    // Public Weather, Lightning & Camera Mode API
    // =========================================================================
    setRain(value) {
        this._rain = clamp(Number(value) || 0.0, 0.0, 1.0);
        this._forceRenderFlag = true;
    }

    setFog(value) {
        this._fog = clamp(Number(value) || 0.0, 0.0, 1.0);
        this._forceRenderFlag = true;
    }

    triggerLightning() {
        const { minU, maxU, topV } = this._skyCorridor;
        const boltX = lerp(minU, maxU, Math.random());
        this._lightning = {
            active: true,
            elapsed: 0.0,
            duration: 0.70,
            flash: 1.0,
            bolt: 1.0,
            seed: 1.0 + Math.random() * 999.0,
            origin: [boltX, topV],
        };
        this._forceRenderFlag = true;
    }

    _updateLightning(dt) {
        const L = this._lightning;
        if (!L.active) {
            L.flash = 0.0;
            L.bolt = 0.0;
            return;
        }

        L.elapsed += dt;
        const t = L.elapsed;

        if (t >= L.duration) {
            L.active = false;
            L.flash = 0.0;
            L.bolt = 0.0;
            return;
        }

        // Multi-stroke electrical discharge envelope (primary stroke + restrike + dimmer echo)
        let boltEnv = 0.0;
        let flashEnv = 0.0;

        if (t < 0.025) {
            // Sharp leader rise
            const s = t / 0.025;
            boltEnv = s;
            flashEnv = s * 0.95;
        } else if (t < 0.11) {
            // Primary return stroke
            const s = (t - 0.025) / 0.085;
            boltEnv = lerp(1.0, 0.25, s);
            flashEnv = lerp(1.0, 0.35, s);
        } else if (t < 0.175) {
            // Brief dark inter-stroke pause
            boltEnv = 0.08;
            flashEnv = 0.14;
        } else if (t < 0.29) {
            // Strong secondary restrike
            const s = (t - 0.175) / 0.115;
            const pulse = Math.sin(s * Math.PI);
            boltEnv = 0.15 + 0.85 * Math.pow(pulse, 0.65);
            flashEnv = 0.22 + 0.72 * Math.pow(pulse, 0.75);
        } else if (t < 0.35) {
            boltEnv = 0.05;
            flashEnv = 0.12;
        } else if (t < 0.44) {
            // Third subtle after-flicker
            const s = (t - 0.35) / 0.09;
            const pulse = Math.sin(s * Math.PI);
            boltEnv = 0.45 * pulse;
            flashEnv = 0.38 * pulse;
        } else {
            // Exponential sky/street afterglow decay
            const s = (t - 0.44) / Math.max(L.duration - 0.44, 0.01);
            boltEnv = Math.exp(-s * 6.5) * 0.12;
            flashEnv = Math.exp(-s * 4.2) * 0.20;
        }

        L.bolt = clamp(boltEnv, 0.0, 1.0);
        L.flash = clamp(flashEnv, 0.0, 1.0);
    }

    setCameraMode(mode) {
        if (typeof mode === 'number') {
            this._cameraMode = clamp(Math.round(mode), 0, 2);
        } else if (typeof mode === 'string') {
            const key = mode.trim().toLowerCase();
            if (key in CAMERA_MODE_MAP) {
                this._cameraMode = CAMERA_MODE_MAP[key];
            }
        }
        this._cctvAccum = 0.0;
        this._forceRenderFlag = true;
    }

    resetAll() {
        this._clearStaggerTimers();

        for (let i = 0; i < this._lights.length; i++) {
            this.setLightTarget(i, this._lights[i].defaultK, true);
        }

        this._orb.enabled = false;
        this._orb.autoOrbit = true;
        this._rain = 0.0;
        this._fog = 0.0;
        this._lightning.active = false;
        this._lightning.flash = 0.0;
        this._lightning.bolt = 0.0;
        this._cameraMode = 0;
        this._cctvAccum = 0.0;
        this._forceRenderFlag = true;

        if (this.ready) {
            this.renderFrame();
        }
    }

    // =========================================================================
    // Render Loop & Two-Pass Execution
    // =========================================================================
    _startLoop() {
        if (this._rafId !== null) return;
        this._lastTimestamp = performance.now();
        this._fpsWindowStart = this._lastTimestamp;
        this._fpsWindowFrames = 0;

        const tick = (now) => {
            this._rafId = window.requestAnimationFrame(tick);
            if (this._paused || !this.ready) return;

            const rawDt = (now - this._lastTimestamp) * 0.001;
            this._lastTimestamp = now;
            const dt = clamp(rawDt, 0.001, 0.1);

            // Advance FPS counter
            this._metrics.frameTimeMs = rawDt * 1000.0;
            this._metrics.frameCount++;
            this._fpsWindowFrames++;
            if (now - this._fpsWindowStart >= 500) {
                this._metrics.fps = Math.round((this._fpsWindowFrames * 1000) / (now - this._fpsWindowStart));
                this._fpsWindowStart = now;
                this._fpsWindowFrames = 0;
            }

            // Always advance physics smoothly
            this._simTime += dt;
            this._updateLights(dt);
            this._updateOrbOrbitPosition(dt, false);
            this._updateLightning(dt);

            // In CCTV mode, enforce genuine 15 FPS stepped cadence
            if (this._cameraMode === 2) {
                const cctvStep = 1.0 / 15.0;
                this._cctvAccum += dt;
                if (this._cctvAccum >= cctvStep || this._forceRenderFlag) {
                    if (this._cctvAccum >= cctvStep) {
                        this._cctvAccum %= cctvStep;
                    }
                    // Step shader clock to quantized 15fps ticks
                    this._renderTime = Math.floor(this._simTime * 15.0) / 15.0;
                    this._frameIndex++;
                    this._forceRenderFlag = false;
                    this.renderFrame();
                }
            } else {
                this._renderTime = this._simTime;
                this._frameIndex++;
                this._forceRenderFlag = false;
                this.renderFrame();
            }
        };

        this._rafId = window.requestAnimationFrame(tick);
    }

    renderFrame() {
        if (!this.gl || !this._pass1Program || !this._pass2Program) return;
        const gl = this.gl;

        const awningChase = this._awningIndex >= 0 && this._awningIndex < this._lights.length
            ? this._lights[this._awningIndex].chaseProgress
            : 1.0;

        gl.bindVertexArray(this._vao);
        gl.viewport(0, 0, this._width, this._height);

        // =====================================================================
        // PASS 1: Relighting -> Linear HDR RGBA16F Framebuffer
        // =====================================================================
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
        gl.useProgram(this._pass1Program);

        // Bind 12 textures (units 0..11)
        this._bindTextureUnit(0, this._textures.base);
        this._bindTextureUnit(1, this._textures.albedo);
        this._bindTextureUnit(2, this._textures.depth);
        this._bindTextureUnit(3, this._textures.normals);
        this._bindTextureUnit(4, this._textures.masks);
        for (let i = 0; i < 7; i++) {
            this._bindTextureUnit(5 + i, this._textures.lights[i]);
        }

        const u1 = this._pass1Uniforms;
        gl.uniform2f(u1.uResolution, this._width, this._height);
        gl.uniform1f(u1.uTime, this._renderTime);
        gl.uniform2f(u1.uTanHalfFov, this._tanHalfFovX, this._tanHalfFovY);
        gl.uniform1f(u1.uCameraNear, this._cameraNear);
        gl.uniform1f(u1.uCameraFar, this._cameraFar);
        gl.uniform1f(u1.uDepthGamma, this._depthGamma);
        gl.uniform1f(u1.uReinhardK, this._reinhardK);

        gl.uniform1fv(u1.uLightScale, this._uLightScale);
        gl.uniform1fv(u1.uLightK, this._uLightK);
        gl.uniform3fv(u1.uLightTint, this._uLightTint);

        gl.uniform1i(u1.uAwningIndex, this._awningIndex);
        gl.uniform1f(u1.uAwningChaseProgress, awningChase);
        gl.uniform2f(u1.uAwningUvSpan, this._awningUvSpan[0], this._awningUvSpan[1]);

        gl.uniform1f(u1.uRain, this._rain);

        gl.uniform1f(u1.uOrbEnabled, this._orb.enabled ? 1.0 : 0.0);
        gl.uniform3f(u1.uOrbPos, this._orb.pos[0], this._orb.pos[1], this._orb.pos[2]);
        gl.uniform3f(u1.uOrbColor, this._orb.colorLinear[0], this._orb.colorLinear[1], this._orb.colorLinear[2]);
        gl.uniform1f(u1.uOrbIntensity, this._orb.intensity);
        gl.uniform1f(u1.uOrbRadius, this._orb.radius);

        gl.uniform1f(u1.uLightningFlash, this._lightning.flash);
        gl.uniform2f(u1.uLightningOrigin, this._lightning.origin[0], this._lightning.origin[1]);
        gl.uniform1i(u1.uFboIsSrgb, this._fboIsSrgb);

        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // =====================================================================
        // PASS 2: Atmospheric Effects & Camera Modes -> Screen Canvas
        // =====================================================================
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.useProgram(this._pass2Program);

        // Bind 11 textures (units 0..10)
        this._bindTextureUnit(0, this._fboTex);
        this._bindTextureUnit(1, this._textures.depth);
        this._bindTextureUnit(2, this._textures.normals);
        this._bindTextureUnit(3, this._textures.masks);
        for (let i = 0; i < 7; i++) {
            this._bindTextureUnit(4 + i, this._textures.lightBlurs[i]);
        }

        const u2 = this._pass2Uniforms;
        gl.uniform2f(u2.uResolution, this._width, this._height);
        gl.uniform1f(u2.uTime, this._renderTime);
        gl.uniform1f(u2.uFrameIndex, this._frameIndex);

        gl.uniform2f(u2.uTanHalfFov, this._tanHalfFovX, this._tanHalfFovY);
        gl.uniform1f(u2.uCameraNear, this._cameraNear);
        gl.uniform1f(u2.uCameraFar, this._cameraFar);
        gl.uniform1f(u2.uDepthGamma, this._depthGamma);
        gl.uniform1f(u2.uCameraHeight, this._cameraHeight);
        gl.uniform1f(u2.uFocusDistance, this._focusDistance);

        gl.uniform1fv(u2.uLightScale, this._uLightScale);
        gl.uniform1fv(u2.uLightK, this._uLightK);
        gl.uniform3fv(u2.uLightTint, this._uLightTint);
        gl.uniform3fv(u2.uLightPos3D, this._uLightPos3D);
        gl.uniform3fv(u2.uLightColor, this._uLightColor);

        gl.uniform1i(u2.uAwningIndex, this._awningIndex);
        gl.uniform1f(u2.uAwningChaseProgress, awningChase);
        gl.uniform2f(u2.uAwningUvSpan, this._awningUvSpan[0], this._awningUvSpan[1]);

        gl.uniform1f(u2.uOrbEnabled, this._orb.enabled ? 1.0 : 0.0);
        gl.uniform3f(u2.uOrbPos, this._orb.pos[0], this._orb.pos[1], this._orb.pos[2]);
        gl.uniform3f(u2.uOrbColor, this._orb.colorLinear[0], this._orb.colorLinear[1], this._orb.colorLinear[2]);
        gl.uniform1f(u2.uOrbIntensity, this._orb.intensity);

        gl.uniform1f(u2.uFog, this._fog);
        gl.uniform1f(u2.uRain, this._rain);

        gl.uniform1f(u2.uLightningFlash, this._lightning.flash);
        gl.uniform1f(u2.uLightningBolt, this._lightning.bolt);
        gl.uniform1f(u2.uLightningSeed, this._lightning.seed);
        gl.uniform2f(u2.uLightningOrigin, this._lightning.origin[0], this._lightning.origin[1]);

        gl.uniform1i(u2.uCameraMode, this._cameraMode);
        gl.uniform1i(u2.uFboIsSrgb, this._fboIsSrgb);

        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindVertexArray(null);

        this._metrics.renderedFrames++;
    }

    _bindTextureUnit(unit, texture) {
        const gl = this.gl;
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, texture);
    }

    // =========================================================================
    // Debug, State & Lifecycle Helpers
    // =========================================================================
    getState() {
        const cameraModeName = CAMERA_MODE_NAMES[this._cameraMode] || 'none';
        return {
            ready: this.ready,
            resolution: { width: this._width, height: this._height },
            cameraMode: cameraModeName,
            camera: cameraModeName,
            cameraModeIndex: this._cameraMode,
            // Flat convenience fields (used directly by UI sync & debug scripts)
            lightTargets: this._lights.map((l) => l.target),
            orbEnabled: this._orb.enabled,
            orbColor: this._orb.colorHex,
            orbAutoOrbit: this._orb.autoOrbit,
            rain: this._rain,
            fog: this._fog,
            // Structured nested fields
            weather: {
                rain: this._rain,
                fog: this._fog,
                lightningActive: this._lightning.active,
                lightningFlash: this._lightning.flash,
                lightningBolt: this._lightning.bolt,
            },
            orb: {
                enabled: this._orb.enabled,
                autoOrbit: this._orb.autoOrbit,
                pos3d: [...this._orb.pos],
                screenUV: this.getOrbScreenUV(),
                color: this._orb.colorHex,
                colorHex: this._orb.colorHex,
                colorLinear: [...this._orb.colorLinear],
                intensity: this._orb.intensity,
            },
            lights: this._lights.map((l) => ({
                id: l.id,
                index: l.index,
                name: l.name,
                type: l.type,
                colorHex: l.colorHex,
                uv: [...l.uv],
                pos3d: [...l.pos3d],
                target: l.target,
                current: l.current,
                tint: [...l.tint],
                warmup: l.warmup,
                chaseProgress: l.chaseProgress,
            })),
        };
    }

    getMetrics() {
        const activeLights = this._lights.filter((l) => l.current > 0.02).length;
        return {
            ready: this._metrics.ready,
            fps: this._metrics.fps,
            frameTimeMs: Number(this._metrics.frameTimeMs.toFixed(2)),
            frameCount: this._metrics.frameCount,
            renderedFrames: this._metrics.renderedFrames,
            shaderCompileStatus: { ...this._metrics.shaders },
            loadedTextures: this._metrics.loadedTextures,
            totalTextures: this._metrics.totalTextures,
            fboFormat: this._metrics.fboFormat,
            fboIsSrgb: this._metrics.fboIsSrgb,
            cameraMode: CAMERA_MODE_NAMES[this._cameraMode] || 'none',
            activeLights,
            resolution: { width: this._width, height: this._height },
            skyCorridor: { ...this._skyCorridor },
        };
    }

    pause() {
        this._paused = true;
    }

    resume() {
        this._paused = false;
        this._lastTimestamp = performance.now();
        this._forceRenderFlag = true;
    }

    destroy() {
        this._clearStaggerTimers();
        if (this._rafId !== null) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
        const gl = this.gl;
        if (gl) {
            if (this._pass1Program) gl.deleteProgram(this._pass1Program);
            if (this._pass2Program) gl.deleteProgram(this._pass2Program);
            if (this._vao) gl.deleteVertexArray(this._vao);
            if (this._fbo) gl.deleteFramebuffer(this._fbo);
            if (this._fboTex) gl.deleteTexture(this._fboTex);

            const texList = [
                this._textures.base,
                this._textures.albedo,
                this._textures.depth,
                this._textures.normals,
                this._textures.masks,
                ...this._textures.lights,
                ...this._textures.lightBlurs,
            ];
            for (const t of texList) {
                if (t) gl.deleteTexture(t);
            }
        }
        this.ready = false;
        this._metrics.ready = false;
    }
}

if (typeof window !== 'undefined') {
    window.NorthEndRelightEngine = NorthEndRelightEngine;
}

export default NorthEndRelightEngine;
