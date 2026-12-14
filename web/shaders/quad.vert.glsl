#version 300 es
precision highp float;

/**
 * Fullscreen Triangle Vertex Shader (WebGL2 / GLSL ES 3.00)
 *
 * Coordinate & UV Convention (100% consistent across all shaders & textures):
 * - All uploaded PNG textures use UNPACK_FLIP_Y_WEBGL = false, placing image row 0
 *   (top row) at texture coordinate t = 0.0 and bottom row at t = 1.0.
 * - vUv maps screen NDC [-1, +1] x [-1, +1] to image-space UV:
 *     (0.0, 0.0) = TOP-LEFT
 *     (1.0, 0.0) = TOP-RIGHT
 *     (0.0, 1.0) = BOTTOM-LEFT
 *     (1.0, 1.0) = BOTTOM-RIGHT
 *   This matches pixel coordinates and scene_config.json light UV coordinates directly.
 * - Note for Pass 2 sampling Pass 1 FBO texture (uPass1Color):
 *   Because Pass 1 renders NDC top (+1) to FBO top (t_fbo = 1.0), Pass 2 converts
 *   any image-space UV to FBO UV via vec2(imgUv.x, 1.0 - imgUv.y).
 */

out vec2 vUv;

void main() {
    // Oversized fullscreen triangle driven solely by gl_VertexID (0, 1, 2)
    vec2 pos;
    if (gl_VertexID == 0) {
        pos = vec2(-1.0, -1.0);
    } else if (gl_VertexID == 1) {
        pos = vec2(3.0, -1.0);
    } else {
        pos = vec2(-1.0, 3.0);
    }

    gl_Position = vec4(pos, 0.0, 1.0);
    vUv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
}
