#!/usr/bin/env python3
"""
Boston North End 3D Relighting & Depth-Projection Builder for Blender 5.3.0.

Builds a complete, interactive, and animated 3D relighting scene inside live
Blender 5.3.0 from the processed assets in ``assets/processed/``:
  - Exact 35mm camera (``NorthEnd_Camera``) looking along +Y at height 1.6m
  - High-resolution 200x112 camera-frustum unprojected 3D street mesh
    (``NorthEnd_Street_Mesh``) using 3x3 smoothed ``depth_gray.png`` and
    smooth sky clamping via ``masks.png``
  - ``Relight_Controller`` Empty with custom properties ``light_0..6``,
    ``orb_strength``, ``wetness``, and ``lightning_flash`` driving shader nodes
    and 3D scene lights in real time
  - Hybrid linear-space 7-light + physically-based wet-road shader tree
    (``NorthEnd_Relight_Mat``) with sqrt-decoded linear light deltas plus true
    3D Principled BSDF albedo/wetness/normal response
  - 7 real 3D Blender accent lights (``StreetLight_0..6``) placed at each
    light's unprojected Blender world position
  - Animated glowing 3D Light Orb (``Relight_Orb_Mesh`` + ``Relight_Orb_Light``)
    gliding down the wet street canyon along a depth-safe curved path
  - 3D slanted translucent rain streaks (``NorthEnd_Rain_Streaks``), subtle
    volumetric fog domain (``NorthEnd_Fog_Domain``), and sky lightning flash
    (``NorthEnd_Lightning_Sun``)
  - 240-frame demo timeline (24 fps) showcasing sequential dimming, farthest-
    first relighting, Light Orb glide, and electric blue-white lightning flash

Strict Blender 5.3.0 compliance:
  - Uses ONLY Blender's bundled Python (bpy, bmesh, mathutils, numpy, stdlib)
  - Never looks up shader nodes by localized name (always by ``node.type`` or
    direct Python reference)
  - Verifies enum identifiers dynamically and guards render engine assignment
    with ``try/except TypeError``
  - Handles Blender 5.x slotted Actions / channelbags safely (no ``action.fcurves``)
  - Avoids deprecated ``use_nodes`` assignments on Blender 5.0+
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Iterable, Optional

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

try:
    from bpy_extras import anim_utils as _anim_utils
except Exception:
    _anim_utils = None


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

DEFAULT_PROJECT_ROOT = os.getcwd()
if "__file__" in globals() and globals().get("__file__"):
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
else:
    PROJECT_ROOT = DEFAULT_PROJECT_ROOT

GRID_QUADS_X = 200
GRID_QUADS_Y = 112
GRID_NX = GRID_QUADS_X + 1
GRID_NY = GRID_QUADS_Y + 1
NUM_RAIN_STREAKS = 350
FPS = 24
FRAME_START = 1
FRAME_END = 240
DEFAULT_ACTIVE_FRAME = 175

COLLECTION_NAMES = (
    "01_Camera_Stage",
    "02_Projected_Street_3D",
    "03_Street_Lights",
    "04_Light_Orb_FX",
    "05_Atmosphere_Rain",
)


# ---------------------------------------------------------------------------
# Blender 5.3.0 Safe Utility Helpers
# ---------------------------------------------------------------------------


def ensure_node_tree(datablock: Any) -> Any:
    """Return a datablock's node tree without triggering Blender 5.x deprecation warnings."""
    if bpy.app.version < (5, 0, 0) and hasattr(datablock, "use_nodes"):
        datablock.use_nodes = True
    elif getattr(datablock, "node_tree", None) is None and hasattr(datablock, "use_nodes"):
        datablock.use_nodes = True
    return datablock.node_tree


def find_node_by_type(tree: Any, node_type: str) -> Optional[Any]:
    """Find the first node in a node tree matching ``node.type`` (locale-safe)."""
    for node in tree.nodes:
        if node.type == node_type:
            return node
    return None


def get_socket(
    sockets: Any,
    *identifiers: str,
    index: Optional[int] = None,
) -> Any:
    """
    Locale-safe shader socket lookup.
    Matches ``socket.identifier`` first (never localized), then ``socket.name``,
    then optional positional ``index`` fallback.
    """
    for ident in identifiers:
        for sock in sockets:
            if sock.identifier == ident:
                return sock
    for ident in identifiers:
        for sock in sockets:
            if sock.name == ident:
                return sock
    if index is not None and 0 <= index < len(sockets):
        return sockets[index]
    raise KeyError(
        f"Socket not found for identifiers={identifiers} index={index}; "
        f"available={[s.identifier for s in sockets]}"
    )


def get_enum_identifiers(rna_owner: Any, prop_name: str) -> list[str]:
    """Read valid enum identifiers dynamically from an RNA property."""
    try:
        prop = rna_owner.bl_rna.properties[prop_name]
        return [item.identifier for item in prop.enum_items]
    except Exception:
        return []


def set_enum_safe(
    rna_owner: Any,
    prop_name: str,
    candidates: Iterable[str],
    case_insensitive: bool = True,
) -> Optional[str]:
    """Dynamically verify enum identifiers before assigning an RNA enum property."""
    valid = get_enum_identifiers(rna_owner, prop_name)
    cand_list = list(candidates)

    # First try exact candidate names safely (handles dynamic OCIO enums like look="None")
    for cand in cand_list:
        try:
            setattr(rna_owner, prop_name, cand)
            return cand
        except TypeError:
            continue

    if valid:
        for cand in cand_list:
            if cand in valid:
                try:
                    setattr(rna_owner, prop_name, cand)
                    return cand
                except TypeError:
                    continue
        if case_insensitive:
            lower_map = {v.lower(): v for v in valid}
            for cand in cand_list:
                key = cand.lower()
                if key in lower_map:
                    try:
                        setattr(rna_owner, prop_name, lower_map[key])
                        return lower_map[key]
                    except TypeError:
                        continue
    return getattr(rna_owner, prop_name, None)


def set_render_engine_safe(
    scene: bpy.types.Scene,
    preferred: tuple[str, ...] = ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"),
) -> str:
    """Assign scene.render.engine safely inside try/except TypeError."""
    for eng in preferred:
        try:
            scene.render.engine = eng
            return scene.render.engine
        except TypeError:
            continue
    return scene.render.engine


def set_image_colorspace_safe(
    img: bpy.types.Image,
    candidates: tuple[str, ...],
) -> str:
    """Verify available colorspace enum values before setting image colorspace."""
    chosen = set_enum_safe(img.colorspace_settings, "name", candidates, case_insensitive=True)
    return chosen if chosen is not None else img.colorspace_settings.name


def get_action_fcurves(anim_data: Any) -> list[Any]:
    """
    Retrieve F-Curves for an AnimData block across both Blender 5.x (slotted
    Actions / channelbags) and legacy Blender 4.x Actions.
    """
    if not anim_data or not anim_data.action:
        return []
    action = anim_data.action

    # Blender 5.0+ slotted actions via bpy_extras.anim_utils
    if _anim_utils is not None and hasattr(_anim_utils, "action_get_channelbag_for_slot"):
        try:
            slot = getattr(anim_data, "action_slot", None)
            if slot is not None:
                cbag = _anim_utils.action_get_channelbag_for_slot(action, slot)
                if cbag is not None and hasattr(cbag, "fcurves"):
                    return list(cbag.fcurves)
        except Exception:
            pass

    # Blender 5.0+ direct layer/strip/channelbag traversal
    if hasattr(action, "layers"):
        try:
            slot = getattr(anim_data, "action_slot", None)
            fcurves: list[Any] = []
            for layer in action.layers:
                for strip in getattr(layer, "strips", []):
                    if slot is not None and hasattr(strip, "channelbag"):
                        cbag = strip.channelbag(slot)
                        if cbag is not None and hasattr(cbag, "fcurves"):
                            fcurves.extend(list(cbag.fcurves))
                    elif hasattr(strip, "channelbags"):
                        for cbag in strip.channelbags:
                            if hasattr(cbag, "fcurves"):
                                fcurves.extend(list(cbag.fcurves))
            if fcurves:
                return fcurves
        except Exception:
            pass

    # Legacy Blender < 5.0 fallback
    if hasattr(action, "fcurves"):
        try:
            return list(action.fcurves)
        except Exception:
            pass

    return []


def set_fcurve_interpolation(
    datablock: Any,
    interpolation: str = "BEZIER",
    data_path_substr: Optional[str] = None,
) -> None:
    """Safely set keyframe interpolation on F-Curves (Blender 5.3.0 channelbag safe)."""
    anim_data = getattr(datablock, "animation_data", None)
    for fc in get_action_fcurves(anim_data):
        if data_path_substr and data_path_substr not in fc.data_path:
            continue
        for kp in fc.keyframe_points:
            set_enum_safe(kp, "interpolation", (interpolation,))


def add_prop_driver(
    target_rna: Any,
    prop_name: str,
    controller_obj: bpy.types.Object,
    ctrl_prop: str,
    expression: Optional[str] = None,
    array_index: int = -1,
) -> Any:
    """
    Attach a driver reading ``controller_obj[ctrl_prop]`` to ``target_rna.prop_name``.
    Uses native AVERAGE when ``expression`` is None (zero script-permission dependency)
    or Blender Simple Expression syntax when an expression is provided.
    """
    if array_index >= 0:
        fcurve = target_rna.driver_add(prop_name, array_index)
    else:
        fcurve = target_rna.driver_add(prop_name)

    drv = fcurve.driver
    # Clear any preexisting variables cleanly
    for existing_var in list(drv.variables):
        drv.variables.remove(existing_var)

    var = drv.variables.new()
    var.name = "v"
    set_enum_safe(var, "type", ("SINGLE_PROP",))
    tgt = var.targets[0]
    set_enum_safe(tgt, "id_type", ("OBJECT",))
    tgt.id = controller_obj
    tgt.data_path = f'["{ctrl_prop}"]'

    if expression is None or expression.strip() == "v":
        set_enum_safe(drv, "type", ("AVERAGE",))
    else:
        set_enum_safe(drv, "type", ("SCRIPTED",))
        drv.expression = expression

    return fcurve


# ---------------------------------------------------------------------------
# Color & Image Math Helpers (Pure NumPy + Blender bpy.data.images)
# ---------------------------------------------------------------------------


def srgb_to_linear_rgb(rgb: Iterable[float]) -> tuple[float, float, float]:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> linear RGB [0, 1] for Blender light colors."""
    out = []
    for c in rgb:
        x = max(0.0, min(1.0, float(c)))
        if x <= 0.04045:
            out.append(x / 12.92)
        else:
            out.append(((x + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def parse_color_srgb(light_cfg: dict[str, Any], default: tuple[float, float, float] = (1.0, 0.78, 0.45)) -> tuple[float, float, float]:
    """Parse RGB list (0..1 or 0..255) or hex string from a light config entry."""
    for key in ("color_rgb", "color", "rgb"):
        val = light_cfg.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            rgb = [float(val[0]), float(val[1]), float(val[2])]
            if max(rgb) > 1.0:
                rgb = [c / 255.0 for c in rgb]
            return (
                max(0.0, min(1.0, rgb[0])),
                max(0.0, min(1.0, rgb[1])),
                max(0.0, min(1.0, rgb[2])),
            )
    for key in ("color_hex", "hex"):
        h = light_cfg.get(key)
        if isinstance(h, str) and len(h.strip().lstrip("#")) >= 6:
            hs = h.strip().lstrip("#")
            return (
                int(hs[0:2], 16) / 255.0,
                int(hs[2:4], 16) / 255.0,
                int(hs[4:6], 16) / 255.0,
            )
    return default


def load_image_asset(
    filepath: str,
    colorspace_candidates: tuple[str, ...],
    name: Optional[str] = None,
) -> bpy.types.Image:
    """Load an image into bpy.data.images and configure colorspace safely."""
    abs_path = os.path.abspath(filepath)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Required processed texture not found: {abs_path}")

    img = bpy.data.images.load(abs_path, check_existing=True)
    if name:
        img.name = name
    try:
        img.reload()
    except Exception:
        pass
    set_image_colorspace_safe(img, colorspace_candidates)
    return img


def image_to_numpy_rgba(img: bpy.types.Image) -> np.ndarray:
    """
    Read Blender image pixels into float32 numpy array of shape ``(H, W, 4)``.
    NOTE: Blender stores pixels bottom-up: row 0 is the bottom of the image
    (v_blender = 0.0, v_topdown = 1.0) and row H-1 is the top (v_blender = 1.0,
    v_topdown = 0.0).
    """
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Image '{img.name}' has invalid dimensions ({w}x{h}).")
    buf = np.empty(w * h * 4, dtype=np.float32)
    try:
        img.pixels.foreach_get(buf)
    except Exception:
        buf = np.asarray(img.pixels[:], dtype=np.float32)
    return buf.reshape((h, w, 4))


def box_smooth_3x3(arr: np.ndarray) -> np.ndarray:
    """Apply a fast edge-padded 3x3 box filter in pure NumPy."""
    p = np.pad(arr.astype(np.float32, copy=False), ((1, 1), (1, 1)), mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) * (1.0 / 9.0)


def sample_bilinear_bottom_up(
    grid_2d: np.ndarray,
    u: np.ndarray,
    v_topdown: np.ndarray,
) -> np.ndarray:
    """
    Bilinearly sample a bottom-up Blender 2D image array ``(H, W)`` at top-down
    UV coordinates ``(u, v_topdown)`` where ``v_topdown = 0`` is top of image
    and ``v_topdown = 1`` is bottom of image.
    """
    h, w = grid_2d.shape
    v_blender = 1.0 - np.clip(v_topdown, 0.0, 1.0)
    u_clamped = np.clip(u, 0.0, 1.0)

    x = u_clamped * (w - 1)
    y = v_blender * (h - 1)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    tx = (x - x0).astype(np.float32)
    ty = (y - y0).astype(np.float32)

    c00 = grid_2d[y0, x0]
    c10 = grid_2d[y0, x1]
    c01 = grid_2d[y1, x0]
    c11 = grid_2d[y1, x1]

    c0 = c00 * (1.0 - tx) + c10 * tx
    c1 = c01 * (1.0 - tx) + c11 * tx
    return c0 * (1.0 - ty) + c1 * ty


def detect_sky_channel(masks_rgba: np.ndarray, config: dict[str, Any]) -> int:
    """
    Identify which channel of ``masks.png`` stores ``sky_mask``.
    Canonical ``prepare_passes.py`` layout is R=sky, G=wet_road, B=puddle.
    Falls back to checking top-vs-bottom spatial signature if unspecified.
    """
    mask_cfg = config.get("masks") or config.get("mask_channels")
    if isinstance(mask_cfg, dict):
        for ch_name, idx in (("r", 0), ("red", 0), ("g", 1), ("green", 1), ("b", 2), ("blue", 2)):
            val = str(mask_cfg.get(ch_name, "")).lower()
            if "sky" in val:
                return idx

    # In bottom-up image order, top 15% of image is rows [0.85*H : H], bottom 25% is [0 : 0.25*H]
    h = masks_rgba.shape[0]
    top_slice = slice(int(0.85 * h), h)
    bot_slice = slice(0, max(1, int(0.25 * h)))

    r_score = float(np.mean(masks_rgba[top_slice, :, 0]) - np.mean(masks_rgba[bot_slice, :, 0]))
    b_score = float(np.mean(masks_rgba[top_slice, :, 2]) - np.mean(masks_rgba[bot_slice, :, 2]))
    if b_score > r_score + 0.15:
        return 2
    return 0


def unproject_uv_to_blender(
    u: Any,
    v_topdown: Any,
    z_forward: Any,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    camera_height: float,
) -> tuple[Any, Any, Any]:
    """
    Unproject top-down image coordinates ``(u, v_topdown)`` and forward metric
    depth ``z_forward`` into Blender world coordinates ``(X, Y, Z)`` matching
    ``NorthEnd_Camera`` at ``(0, 0, camera_height)`` looking along ``+Y``.
    """
    x_w = (2.0 * u - 1.0) * tan_half_fov_x * z_forward
    y_w = z_forward
    z_w = camera_height + (1.0 - 2.0 * v_topdown) * tan_half_fov_y * z_forward
    return x_w, y_w, z_w


def convert_light_pos_to_blender(
    light_cfg: dict[str, Any],
    config: dict[str, Any],
    camera_height: float,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    depth_smooth: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
) -> Vector:
    """
    Convert ``light_cfg["pos_3d"]`` to Blender world ``(X, Y, Z)``.
    Handles both:
      1. OpenGL camera space from ``prepare_passes.py``:
         ``[x_right, y_up_cam, -z_forward]`` -> ``(x_right, z_forward, camera_height + y_up_cam)``
      2. Ground-relative WebGL space:
         ``[x_right, y_up_from_ground, +z_forward]`` -> ``(x_right, z_forward, y_up_from_ground)``
      3. Fallback unprojection from ``uv`` if ``pos_3d`` is absent.
    """
    cam_cfg = config.get("camera", {})
    coord_sys = str(cam_cfg.get("coordinate_system", "")).lower()

    pos_3d = light_cfg.get("pos_3d") or light_cfg.get("position_3d") or light_cfg.get("pos3d")
    if isinstance(pos_3d, (list, tuple)) and len(pos_3d) >= 3:
        px, py, pz = float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2])
        is_opengl_cam = ("opengl" in coord_sys) or ("camera_space" in coord_sys) or (pz < 0.0)
        if is_opengl_cam:
            x_b = px
            y_b = abs(pz) if pz != 0.0 else float(light_cfg.get("depth_m", 10.0))
            z_b = camera_height + py
        else:
            x_b = px
            y_b = abs(pz) if pz != 0.0 else float(light_cfg.get("depth_m", 10.0))
            z_b = py
        return Vector((x_b, max(0.8, y_b), z_b))

    # Fallback: unproject from 2D UV centroid
    uv = light_cfg.get("uv", [0.5, 0.45])
    u_val = float(uv[0])
    v_val = float(uv[1])
    d_val = float(
        sample_bilinear_bottom_up(
            depth_smooth,
            np.array([u_val], dtype=np.float32),
            np.array([v_val], dtype=np.float32),
        )[0]
    )
    z_fwd = float(light_cfg.get("depth_m", near_m + ((1.0 - d_val) ** depth_gamma) * (far_m - near_m)))
    x_b, y_b, z_b = unproject_uv_to_blender(
        u_val, v_val, z_fwd, tan_half_fov_x, tan_half_fov_y, camera_height
    )
    return Vector((float(x_b), max(0.8, float(y_b)), float(z_b)))


def get_light_linear_scale(
    light_cfg: dict[str, Any],
    config: dict[str, Any],
    index: int,
) -> float:
    """Resolve sqrt-encoded linear layer scale for light ``index``."""
    for key in ("linear_scale", "scale", "max_linear", "linear_max", "intensity_scale"):
        if key in light_cfg and light_cfg[key] is not None:
            return max(1e-5, float(light_cfg[key]))
    scales = config.get("linear_scales")
    if isinstance(scales, (list, tuple)) and index < len(scales):
        return max(1e-5, float(scales[index]))
    return 1.0


# ---------------------------------------------------------------------------
# 1. Clean Scene Reset & Collections
# ---------------------------------------------------------------------------


def clean_scene() -> dict[str, bpy.types.Collection]:
    """Remove default objects/datablocks cleanly and create the 5 project collections."""
    scene = bpy.context.scene

    # Remove all objects first so meshes/lights/cameras/materials become unreferenced
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # Remove all child collections
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)

    # Purge unused datablocks so previous runs leave no stale textures/materials/actions
    for coll in (
        bpy.data.meshes,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.actions,
        bpy.data.node_groups,
    ):
        for db in list(coll):
            if db.users == 0:
                coll.remove(db)

    collections: dict[str, bpy.types.Collection] = {}
    for col_name in COLLECTION_NAMES:
        col = bpy.data.collections.new(col_name)
        scene.collection.children.link(col)
        collections[col_name] = col

    return collections


def link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    """Link object exclusively to ``col``."""
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    col.objects.link(obj)


# ---------------------------------------------------------------------------
# 2. Render, Color Management, World & Camera Setup
# ---------------------------------------------------------------------------


def configure_render_and_world(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    controller_obj: bpy.types.Object,
) -> str:
    """Configure EEVEE/Cycles settings, 24fps timeline, color management, and rainy night World."""
    active_engine = set_render_engine_safe(
        scene, ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES")
    )

    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END

    # Color management: Khronos PBR Neutral keeps [0, 0.8] linear photo colors exact
    # while rolling off HDR Light Orb & Lightning highlights cinematically
    set_enum_safe(
        scene.view_settings,
        "view_transform",
        ("Khronos PBR Neutral", "Standard", "AgX"),
    )
    set_enum_safe(scene.view_settings, "look", ("None",))
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # EEVEE raytracing, sampling & volumetric quality (guarded via hasattr)
    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = True
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = 64
        if hasattr(eevee, "taa_samples"):
            eevee.taa_samples = 32
        if hasattr(eevee, "use_volumetric_lights"):
            eevee.use_volumetric_lights = True
        if hasattr(eevee, "volumetric_start"):
            eevee.volumetric_start = 0.5
        if hasattr(eevee, "volumetric_end"):
            eevee.volumetric_end = 65.0
        if hasattr(eevee, "volumetric_tile_size"):
            set_enum_safe(eevee, "volumetric_tile_size", ("4", "8", "2"))

    # Rainy night World background: (0.008, 0.011, 0.018), base strength 0.15 + lightning sky boost
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("NorthEnd_World")
        scene.world = world
    else:
        world.name = "NorthEnd_World"

    w_tree = ensure_node_tree(world)
    w_tree.nodes.clear()

    bg_node = w_tree.nodes.new("ShaderNodeBackground")
    bg_node.location = (0, 0)
    get_socket(bg_node.inputs, "Color", index=0).default_value = (0.008, 0.011, 0.018, 1.0)
    bg_strength_sock = get_socket(bg_node.inputs, "Strength", index=1)
    bg_strength_sock.default_value = 0.15

    # Drive subtle overcast lightning sky glow on top of base 0.15 strength
    add_prop_driver(
        bg_strength_sock,
        "default_value",
        controller_obj,
        "lightning_flash",
        expression="0.15 + max(0.0, v) * 0.40",
    )

    out_world = w_tree.nodes.new("ShaderNodeOutputWorld")
    out_world.location = (280, 0)
    w_tree.links.new(
        get_socket(bg_node.outputs, "Background", index=0),
        get_socket(out_world.inputs, "Surface", index=0),
    )

    return active_engine


def build_camera(
    scene: bpy.types.Scene,
    col: bpy.types.Collection,
    focal_length_mm: float,
    sensor_width_mm: float,
    camera_height: float,
) -> bpy.types.Object:
    """Create exact 35mm NorthEnd_Camera at (0, 0, 1.6) looking along +Y."""
    cam_data = bpy.data.cameras.new("NorthEnd_Camera")
    cam_data.lens = float(focal_length_mm)
    cam_data.sensor_width = float(sensor_width_mm)
    set_enum_safe(cam_data, "sensor_fit", ("HORIZONTAL", "AUTO"))
    cam_data.clip_start = 0.2
    cam_data.clip_end = 150.0

    cam_obj = bpy.data.objects.new("NorthEnd_Camera", cam_data)
    cam_obj.location = Vector((0.0, 0.0, float(camera_height)))
    cam_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    link_to_collection(cam_obj, col)

    scene.camera = cam_obj
    return cam_obj


# ---------------------------------------------------------------------------
# 3. Relight Controller Empty with Custom Properties
# ---------------------------------------------------------------------------


def build_relight_controller(
    col: bpy.types.Collection,
    lights_cfg: list[dict[str, Any]],
) -> bpy.types.Object:
    """Create Relight_Controller PLAIN_AXES Empty with live custom properties."""
    ctrl = bpy.data.objects.new("Relight_Controller", None)
    set_enum_safe(ctrl, "empty_display_type", ("PLAIN_AXES",))
    ctrl.empty_display_size = 0.65
    ctrl.location = Vector((0.0, 0.0, 0.2))
    link_to_collection(ctrl, col)

    def _define_float_prop(
        prop_name: str,
        default_val: float,
        min_val: float,
        max_val: float,
        description: str,
    ) -> None:
        ctrl[prop_name] = float(default_val)
        try:
            ui = ctrl.id_properties_ui(prop_name)
            ui.update(
                default=float(default_val),
                min=float(min_val),
                max=float(max_val),
                soft_min=float(min_val),
                soft_max=float(max_val),
                description=description,
            )
        except Exception:
            pass

    for i, lcfg in enumerate(lights_cfg):
        l_name = str(lcfg.get("name") or lcfg.get("id") or f"Light {i}")
        l_type = str(lcfg.get("type") or "light")
        desc = f"Light {i}: {l_name} ({l_type}) intensity multiplier (0=off, 1=hero, 2=boost)"
        _define_float_prop(f"light_{i}", 1.0, 0.0, 2.0, desc)

    _define_float_prop(
        "orb_strength",
        1.0,
        0.0,
        5.0,
        "Animated 3D Light Orb emissive & point light multiplier (0=hidden/off, 1=650W)",
    )
    _define_float_prop(
        "wetness",
        1.0,
        0.0,
        1.0,
        "Wet cobblestone surface sheen & mirror puddle multiplier (0=dry, 1=rain-soaked)",
    )
    _define_float_prop(
        "lightning_flash",
        0.0,
        0.0,
        5.0,
        "Overcast electric blue-white sky lightning flash intensity",
    )

    return ctrl


# ---------------------------------------------------------------------------
# 4. Camera-Frustum Unprojected 3D Street Mesh (200 x 112 Quads)
# ---------------------------------------------------------------------------


def build_street_mesh(
    col: bpy.types.Collection,
    depth_smooth: np.ndarray,
    sky_mask_2d: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    camera_height: float,
    nx: int = GRID_NX,
    ny: int = GRID_NY,
) -> tuple[bpy.types.Object, int, int]:
    """
    Build the 200x112 quad 3D camera-frustum unprojected street mesh in bmesh.
    Samples 3x3 smoothed ``depth_gray.png``, smoothly clamps sky pixels
    (``sky_mask > 0.6``) to ``far_m``, assigns exact Blender UVMap
    (``v_uv = 1.0 - v_topdown``), and sets smooth shading.
    """
    u_lin = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    v_lin = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, v_lin)  # shape (ny, nx), v_topdown: 0=top, 1=bottom

    d_norm = np.clip(sample_bilinear_bottom_up(depth_smooth, uu, vv), 0.0, 1.0)
    sky_val = np.clip(sample_bilinear_bottom_up(sky_mask_2d, uu, vv), 0.0, 1.0)

    z_forward = near_m + np.power(1.0 - d_norm, depth_gamma) * (far_m - near_m)

    # Smoothly clamp sky pixels where sky_mask > 0.6 to far_m behind rooftops
    sky_t = np.clip((sky_val - 0.6) / 0.25, 0.0, 1.0)
    sky_t = sky_t * sky_t * (3.0 - 2.0 * sky_t)
    z_forward = z_forward * (1.0 - sky_t) + far_m * sky_t
    z_forward = np.clip(z_forward, near_m, far_m)

    x_grid, y_grid, z_grid = unproject_uv_to_blender(
        uu, vv, z_forward, tan_half_fov_x, tan_half_fov_y, camera_height
    )

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Create grid vertices (row-major by iy, ix)
    verts: list[list[Any]] = []
    for iy in range(ny):
        row_verts = []
        for ix in range(nx):
            v = bm.verts.new(
                (float(x_grid[iy, ix]), float(y_grid[iy, ix]), float(z_grid[iy, ix]))
            )
            row_verts.append(v)
        verts.append(row_verts)

    bm.verts.ensure_lookup_table()

    # Create quad faces with front normals facing -Y (toward NorthEnd_Camera)
    for iy in range(ny - 1):
        v_top0 = float(v_lin[iy])
        v_top1 = float(v_lin[iy + 1])
        v_uv0 = 1.0 - v_top0
        v_uv1 = 1.0 - v_top1
        row0 = verts[iy]
        row1 = verts[iy + 1]
        for ix in range(nx - 1):
            u0 = float(u_lin[ix])
            u1 = float(u_lin[ix + 1])
            face = bm.faces.new((row0[ix], row1[ix], row1[ix + 1], row0[ix + 1]))
            face.smooth = True
            uvs = ((u0, v_uv0), (u0, v_uv1), (u1, v_uv1), (u1, v_uv0))
            for loop, uv_co in zip(face.loops, uvs):
                loop[uv_layer].uv = uv_co

    mesh = bpy.data.meshes.new("NorthEnd_Street_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    # Ensure polygon smooth shading flag is set cleanly on final mesh datablock
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    street_obj = bpy.data.objects.new("NorthEnd_Street_Mesh", mesh)
    link_to_collection(street_obj, col)

    return street_obj, len(mesh.vertices), len(mesh.polygons)


# ---------------------------------------------------------------------------
# 5. Hybrid Linear-Space 7-Light + PBR Wet-Road Shader Node Tree
# ---------------------------------------------------------------------------


def _make_tex_node(
    tree: Any,
    img: bpy.types.Image,
    uv_socket: Any,
    location: tuple[float, float],
    label: str,
) -> Any:
    """Create a configured ShaderNodeTexImage connected to UVMap."""
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.label = label
    node.location = location
    set_enum_safe(node, "extension", ("EXTEND", "CLIP"))
    set_enum_safe(node, "interpolation", ("Linear",))
    tree.links.new(uv_socket, get_socket(node.inputs, "Vector", index=0))
    return node


def build_relight_material(
    controller_obj: bpy.types.Object,
    images: dict[str, bpy.types.Image],
    lights_cfg: list[dict[str, Any]],
    config: dict[str, Any],
) -> bpy.types.Material:
    """
    Build ``NorthEnd_Relight_Mat`` implementing:
      - Exact linear-space 7-light relighting:
          L_i = (tex_i * tex_i) * linear_scale_i
          dim_i   = min(k_i - 1.0, 0.0) * L_i
          boost_i = max(k_i - 1.0, 0.0) * L_i
          relit   = max(base + sum(dim_i), 0.0) + sum(boost_i)
        connected to Principled BSDF ``Emission Color`` (``Emission Strength = 1.0``)
      - Hybrid real-3D-light PBR response on the SAME Principled BSDF:
          * ``albedo.png`` -> ``Base Color``
          * ``masks.png`` Green (wet_road) * ``wetness`` -> Map Range (0->0.78, 1->0.09) -> ``Roughness``
          * ``Specular IOR Level = 0.65``
          * ``Coat Weight = wet_road * wetness * 0.85``
          * ``Coat Roughness`` = ``0.06`` (slicker ``0.02`` in puddles via ``masks.png`` Blue)
          * ``normals.png`` -> ``ShaderNodeNormalMap`` (TANGENT, UVMap, Strength 0.35) -> ``Normal``
    """
    mat = bpy.data.materials.new("NorthEnd_Relight_Mat")
    # Viewport fallback tint only; real shading comes entirely from shader nodes
    mat.diffuse_color = (0.12, 0.13, 0.16, 1.0)

    tree = ensure_node_tree(mat)
    tree.nodes.clear()
    links = tree.links

    # Shared explicit UVMap source
    uv_node = tree.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"
    uv_node.location = (-1850, 0)
    uv_out = get_socket(uv_node.outputs, "UV", index=0)

    # Core textures
    base_tex = _make_tex_node(tree, images["base"], uv_out, (-1520, 760), "Base Lit (sRGB)")
    albedo_tex = _make_tex_node(tree, images["albedo"], uv_out, (-1520, -1080), "Albedo (sRGB)")
    masks_tex = _make_tex_node(tree, images["masks"], uv_out, (-1520, -1420), "Masks (R=Sky G=Wet B=Puddle)")
    normals_tex = _make_tex_node(tree, images["normals"], uv_out, (-1520, -1760), "Normals (Non-Color)")

    # Per-light linear decode + dimming/boost delta branches
    dim_outputs: list[Any] = []
    boost_outputs: list[Any] = []

    for i, lcfg in enumerate(lights_cfg):
        y_row = 460 - i * 210
        l_name = str(lcfg.get("name") or f"Light {i}")
        lin_scale = get_light_linear_scale(lcfg, config, i)

        tex_node = _make_tex_node(
            tree,
            images[f"light_{i}"],
            uv_out,
            (-1520, y_row),
            f"Light {i}: {l_name}",
        )
        tex_col = get_socket(tex_node.outputs, "Color", index=0)

        # Decode sqrt-encoded linear layer: L_i = (tex_i * tex_i) * linear_scale_i
        sq_node = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(sq_node, "operation", ("MULTIPLY",))
        sq_node.label = f"L{i} Sqrt Decode"
        sq_node.location = (-1200, y_row + 40)
        links.new(tex_col, sq_node.inputs[0])
        links.new(tex_col, sq_node.inputs[1])

        scale_lin = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(scale_lin, "operation", ("SCALE",))
        scale_lin.label = f"L{i} * {lin_scale:.4f}"
        scale_lin.location = (-980, y_row + 40)
        links.new(sq_node.outputs[0], get_socket(scale_lin.inputs, "Vector", index=0))
        get_socket(scale_lin.inputs, "Scale", index=3).default_value = lin_scale

        # Controller Value node driven by Relight_Controller["light_i"]
        val_k = tree.nodes.new("ShaderNodeValue")
        val_k.label = f"k_{i} ({l_name})"
        val_k.location = (-1200, y_row - 80)
        val_k.outputs[0].default_value = 1.0
        add_prop_driver(val_k.outputs[0], "default_value", controller_obj, f"light_{i}")

        # delta_k = k_i - 1.0
        sub_k = tree.nodes.new("ShaderNodeMath")
        set_enum_safe(sub_k, "operation", ("SUBTRACT",))
        sub_k.label = f"k_{i} - 1"
        sub_k.location = (-980, y_row - 80)
        links.new(val_k.outputs[0], sub_k.inputs[0])
        sub_k.inputs[1].default_value = 1.0

        # dim_f = min(k_i - 1.0, 0.0)
        dim_f = tree.nodes.new("ShaderNodeMath")
        set_enum_safe(dim_f, "operation", ("MINIMUM",))
        dim_f.label = f"dim_f_{i}"
        dim_f.location = (-760, y_row + 10)
        links.new(sub_k.outputs[0], dim_f.inputs[0])
        dim_f.inputs[1].default_value = 0.0

        # boost_f = max(k_i - 1.0, 0.0)
        boost_f = tree.nodes.new("ShaderNodeMath")
        set_enum_safe(boost_f, "operation", ("MAXIMUM",))
        boost_f.label = f"boost_f_{i}"
        boost_f.location = (-760, y_row - 105)
        links.new(sub_k.outputs[0], boost_f.inputs[0])
        boost_f.inputs[1].default_value = 0.0

        # dim_delta_i = dim_f * L_i
        dim_delta = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(dim_delta, "operation", ("SCALE",))
        dim_delta.label = f"dim_delta_{i}"
        dim_delta.location = (-540, y_row + 30)
        links.new(scale_lin.outputs[0], get_socket(dim_delta.inputs, "Vector", index=0))
        links.new(dim_f.outputs[0], get_socket(dim_delta.inputs, "Scale", index=3))
        dim_outputs.append(dim_delta.outputs[0])

        # boost_delta_i = boost_f * L_i
        boost_delta = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(boost_delta, "operation", ("SCALE",))
        boost_delta.label = f"boost_delta_{i}"
        boost_delta.location = (-540, y_row - 95)
        links.new(scale_lin.outputs[0], get_socket(boost_delta.inputs, "Vector", index=0))
        links.new(boost_f.outputs[0], get_socket(boost_delta.inputs, "Scale", index=3))
        boost_outputs.append(boost_delta.outputs[0])

    # Accumulate dim deltas onto base.png (already linearized by sRGB colorspace)
    cur_dim_sock = get_socket(base_tex.outputs, "Color", index=0)
    for i, dim_sock in enumerate(dim_outputs):
        add_dim = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(add_dim, "operation", ("ADD",))
        add_dim.label = f"Base + Dim 0..{i}"
        add_dim.location = (-260, 620 - i * 115)
        links.new(cur_dim_sock, add_dim.inputs[0])
        links.new(dim_sock, add_dim.inputs[1])
        cur_dim_sock = add_dim.outputs[0]

    # Clamp >= 0.0 so dimmed linear radiance never goes negative
    clamp_zero = tree.nodes.new("ShaderNodeVectorMath")
    set_enum_safe(clamp_zero, "operation", ("MAXIMUM",))
    clamp_zero.label = "Clamp >= 0"
    clamp_zero.location = (20, 420)
    links.new(cur_dim_sock, clamp_zero.inputs[0])
    clamp_zero.inputs[1].default_value = (0.0, 0.0, 0.0)

    # Sum boost deltas and add after clamp
    cur_relit_sock = clamp_zero.outputs[0]
    if boost_outputs:
        cur_boost_sock = boost_outputs[0]
        for i, boost_sock in enumerate(boost_outputs[1:], start=1):
            add_b = tree.nodes.new("ShaderNodeVectorMath")
            set_enum_safe(add_b, "operation", ("ADD",))
            add_b.label = f"Boost Sum 0..{i}"
            add_b.location = (-260, -260 - i * 110)
            links.new(cur_boost_sock, add_b.inputs[0])
            links.new(boost_sock, add_b.inputs[1])
            cur_boost_sock = add_b.outputs[0]

        add_final = tree.nodes.new("ShaderNodeVectorMath")
        set_enum_safe(add_final, "operation", ("ADD",))
        add_final.label = "Relit Emission (Clamped + Boost)"
        add_final.location = (260, 260)
        links.new(clamp_zero.outputs[0], add_final.inputs[0])
        links.new(cur_boost_sock, add_final.inputs[1])
        cur_relit_sock = add_final.outputs[0]

    # Wet-road & puddle PBR branch (masks.png Green = wet_road, Blue = puddle)
    sep_masks = tree.nodes.new("ShaderNodeSeparateColor")
    set_enum_safe(sep_masks, "mode", ("RGB",))
    sep_masks.label = "Split Masks (R=Sky G=Wet B=Puddle)"
    sep_masks.location = (-1180, -1420)
    links.new(
        get_socket(masks_tex.outputs, "Color", index=0),
        get_socket(sep_masks.inputs, "Color", index=0),
    )

    wet_ctrl = tree.nodes.new("ShaderNodeValue")
    wet_ctrl.label = "Wetness Controller"
    wet_ctrl.location = (-1180, -1620)
    wet_ctrl.outputs[0].default_value = 1.0
    add_prop_driver(wet_ctrl.outputs[0], "default_value", controller_obj, "wetness")

    eff_wet = tree.nodes.new("ShaderNodeMath")
    set_enum_safe(eff_wet, "operation", ("MULTIPLY",))
    eff_wet.use_clamp = True
    eff_wet.label = "Effective Wet Road"
    eff_wet.location = (-920, -1420)
    links.new(get_socket(sep_masks.outputs, "Green", index=1), eff_wet.inputs[0])
    links.new(wet_ctrl.outputs[0], eff_wet.inputs[1])

    # Roughness: Map Range 0 -> 0.78 (dry brick/asphalt), 1 -> 0.09 (wet cobblestones)
    rough_map = tree.nodes.new("ShaderNodeMapRange")
    set_enum_safe(rough_map, "data_type", ("FLOAT",))
    set_enum_safe(rough_map, "interpolation_type", ("LINEAR",))
    rough_map.clamp = True
    rough_map.label = "Wet Road Roughness (0.78 -> 0.09)"
    rough_map.location = (-600, -1320)
    links.new(eff_wet.outputs[0], get_socket(rough_map.inputs, "Value", index=0))
    get_socket(rough_map.inputs, "From Min", index=1).default_value = 0.0
    get_socket(rough_map.inputs, "From Max", index=2).default_value = 1.0
    get_socket(rough_map.inputs, "To Min", index=3).default_value = 0.78
    get_socket(rough_map.inputs, "To Max", index=4).default_value = 0.09

    # Coat Weight: effective_wetness * 0.85 for glossy rain water film
    coat_weight = tree.nodes.new("ShaderNodeMath")
    set_enum_safe(coat_weight, "operation", ("MULTIPLY",))
    coat_weight.use_clamp = True
    coat_weight.label = "Rain Coat Weight (* 0.85)"
    coat_weight.location = (-600, -1560)
    links.new(eff_wet.outputs[0], coat_weight.inputs[0])
    coat_weight.inputs[1].default_value = 0.85

    # Coat Roughness: 0.06 on wet cobblestones, down to 0.02 in standing puddles
    puddle_eff = tree.nodes.new("ShaderNodeMath")
    set_enum_safe(puddle_eff, "operation", ("MULTIPLY",))
    puddle_eff.use_clamp = True
    puddle_eff.label = "Effective Puddle"
    puddle_eff.location = (-920, -1620)
    links.new(get_socket(sep_masks.outputs, "Blue", index=2), puddle_eff.inputs[0])
    links.new(wet_ctrl.outputs[0], puddle_eff.inputs[1])

    coat_rough_map = tree.nodes.new("ShaderNodeMapRange")
    set_enum_safe(coat_rough_map, "data_type", ("FLOAT",))
    set_enum_safe(coat_rough_map, "interpolation_type", ("LINEAR",))
    coat_rough_map.clamp = True
    coat_rough_map.label = "Coat Roughness (0.06 -> 0.02)"
    coat_rough_map.location = (-600, -1740)
    links.new(puddle_eff.outputs[0], get_socket(coat_rough_map.inputs, "Value", index=0))
    get_socket(coat_rough_map.inputs, "From Min", index=1).default_value = 0.0
    get_socket(coat_rough_map.inputs, "From Max", index=2).default_value = 1.0
    get_socket(coat_rough_map.inputs, "To Min", index=3).default_value = 0.06
    get_socket(coat_rough_map.inputs, "To Max", index=4).default_value = 0.02

    # Subtle tangent-space normal map for brick, curb, and cobblestone micro-relief
    # (3D macro orientation is already encoded by the unprojected mesh geometry)
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    set_enum_safe(normal_map, "space", ("TANGENT",))
    normal_map.uv_map = "UVMap"
    normal_map.label = "Brick & Cobblestone Relief"
    normal_map.location = (-600, -1980)
    get_socket(normal_map.inputs, "Strength", index=0).default_value = 0.35
    links.new(
        get_socket(normals_tex.outputs, "Color", index=0),
        get_socket(normal_map.inputs, "Color", index=1),
    )

    # Hybrid Principled BSDF + Material Output
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (620, -300)
    out_mat = tree.nodes.new("ShaderNodeOutputMaterial")
    out_mat.location = (980, -300)

    links.new(
        get_socket(albedo_tex.outputs, "Color", index=0),
        get_socket(bsdf.inputs, "Base Color", index=0),
    )
    get_socket(bsdf.inputs, "Metallic").default_value = 0.0
    links.new(
        get_socket(rough_map.outputs, "Result", index=0),
        get_socket(bsdf.inputs, "Roughness"),
    )
    get_socket(bsdf.inputs, "Specular IOR Level", "Specular").default_value = 0.65
    links.new(
        coat_weight.outputs[0],
        get_socket(bsdf.inputs, "Coat Weight", "Clearcoat"),
    )
    links.new(
        get_socket(coat_rough_map.outputs, "Result", index=0),
        get_socket(bsdf.inputs, "Coat Roughness", "Clearcoat Roughness"),
    )
    links.new(
        get_socket(normal_map.outputs, "Normal", index=0),
        get_socket(bsdf.inputs, "Normal"),
    )
    links.new(
        cur_relit_sock,
        get_socket(bsdf.inputs, "Emission Color", "Emission"),
    )
    get_socket(bsdf.inputs, "Emission Strength").default_value = 1.0

    links.new(
        get_socket(bsdf.outputs, "BSDF", index=0),
        get_socket(out_mat.inputs, "Surface", index=0),
    )

    return mat


# ---------------------------------------------------------------------------
# 6. Seven Real 3D Blender Accent Lights (StreetLight_0..6)
# ---------------------------------------------------------------------------


def build_street_accent_lights(
    col: bpy.types.Collection,
    controller_obj: bpy.types.Object,
    lights_cfg: list[dict[str, Any]],
    config: dict[str, Any],
    camera_height: float,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    depth_smooth: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
) -> list[dict[str, Any]]:
    """
    Create 7 subtle complementary 3D POINT lights (StreetLight_0..6) at each
    light's unprojected Blender world position so volumetric fog and wet road
    specular highlights respond interactively to Relight_Controller["light_i"].
    """
    cam_pos = Vector((0.0, 0.0, camera_height))
    created: list[dict[str, Any]] = []

    for i, lcfg in enumerate(lights_cfg):
        world_pos = convert_light_pos_to_blender(
            lcfg,
            config,
            camera_height,
            tan_half_fov_x,
            tan_half_fov_y,
            depth_smooth,
            near_m,
            far_m,
            depth_gamma,
        )

        # Nudge slightly toward the camera along its exact projection ray so the
        # point light sits cleanly in front of the façade mesh (never self-occluded)
        to_cam = cam_pos - world_pos
        dist_cam = to_cam.length
        nudge = min(0.45, max(0.15, dist_cam * 0.035))
        if dist_cam > 1.2:
            placed_pos = world_pos + to_cam.normalized() * nudge
        else:
            placed_pos = world_pos.copy()

        l_type = str(lcfg.get("type", "incandescent")).lower()
        l_name = str(lcfg.get("name") or f"Light {i}")
        color_srgb = parse_color_srgb(lcfg)
        color_lin = srgb_to_linear_rgb(color_srgb)

        # Complementary subtle 3D energy scaled gently with distance so far lamps
        # still glint on wet puddles and glow in mist without washing out base.png
        dist_factor = max(0.6, min(3.2, (placed_pos.y / 10.0) ** 1.15))
        if "sodium" in l_type or "lamp" in l_type:
            base_energy = 55.0 * dist_factor
            soft_size = 0.35
        elif "neon" in l_type:
            base_energy = 24.0 * dist_factor
            soft_size = 0.25
        elif "awning" in l_type:
            base_energy = 32.0 * dist_factor
            soft_size = 0.40
        else:
            base_energy = 30.0 * dist_factor
            soft_size = 0.30

        if "blender_energy" in lcfg and lcfg["blender_energy"] is not None:
            base_energy = float(lcfg["blender_energy"])

        light_data = bpy.data.lights.new(name=f"StreetLight_{i}", type="POINT")
        light_data.color = color_lin
        light_data.energy = base_energy
        light_data.shadow_soft_size = soft_size
        if hasattr(light_data, "use_shadow"):
            light_data.use_shadow = True

        add_prop_driver(
            light_data,
            "energy",
            controller_obj,
            f"light_{i}",
            expression=f"max(0.0, v) * {base_energy:.3f}",
        )

        light_obj = bpy.data.objects.new(name=f"StreetLight_{i}", object_data=light_data)
        light_obj.location = placed_pos
        link_to_collection(light_obj, col)

        created.append(
            {
                "index": i,
                "object_name": light_obj.name,
                "label": l_name,
                "type": l_type,
                "position_blender": [round(placed_pos.x, 3), round(placed_pos.y, 3), round(placed_pos.z, 3)],
                "depth_y": float(placed_pos.y),
                "base_energy_w": round(base_energy, 2),
            }
        )

    return created


# ---------------------------------------------------------------------------
# 7. Animated Glowing Light Orb (Relight_Orb_Mesh + Relight_Orb_Light)
# ---------------------------------------------------------------------------


def compute_depth_safe_orb_waypoints(
    depth_smooth: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    camera_height: float,
) -> list[tuple[int, Vector]]:
    """
    Compute a graceful 3D curved Light Orb glide down the wet North End street
    (frames 140..215), clamping every waypoint strictly in front of the actual
    depth-projected street & building geometry so the orb never clips behind a wall.
    """
    # (frame, u, v_topdown, target_y_m, surface_clearance_m)
    # Path: foreground left by caffè tables -> swoops low over wet crosswalk puddles
    # -> glides past the near streetlamp down the glistening wet cobblestones
    specs = (
        (140, 0.24, 0.62, 5.2, 0.90),
        (158, 0.42, 0.72, 7.6, 0.70),
        (175, 0.54, 0.61, 10.6, 0.95),
        (195, 0.48, 0.54, 15.2, 1.10),
        (215, 0.45, 0.50, 20.5, 1.25),
    )

    waypoints: list[tuple[int, Vector]] = []
    prev_y = near_m + 1.0
    for frame, u_val, v_val, target_y, clearance in specs:
        d_val = float(
            sample_bilinear_bottom_up(
                depth_smooth,
                np.array([u_val], dtype=np.float32),
                np.array([v_val], dtype=np.float32),
            )[0]
        )
        z_surface = near_m + ((1.0 - d_val) ** depth_gamma) * (far_m - near_m)
        max_safe_y = max(near_m + 1.1, z_surface - clearance)
        y_fwd = min(target_y, max_safe_y)
        # Keep gentle forward progression where surface clearance permits
        if y_fwd < prev_y and max_safe_y >= prev_y + 0.6:
            y_fwd = min(max_safe_y, prev_y + 1.2)
        prev_y = max(prev_y, y_fwd)

        x_w, y_w, z_w = unproject_uv_to_blender(
            u_val, v_val, y_fwd, tan_half_fov_x, tan_half_fov_y, camera_height
        )
        # Keep orb comfortably above street level
        z_w = max(0.35, float(z_w))
        waypoints.append((frame, Vector((float(x_w), float(y_w), z_w))))

    return waypoints


def build_light_orb(
    col: bpy.types.Collection,
    controller_obj: bpy.types.Object,
    waypoints: list[tuple[int, Vector]],
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Create glowing Relight_Orb_Mesh icosphere parented with high-energy Relight_Orb_Light."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.16)
    for face in bm.faces:
        face.smooth = True
    orb_mesh = bpy.data.meshes.new("Relight_Orb_Mesh")
    bm.to_mesh(orb_mesh)
    bm.free()
    if len(orb_mesh.polygons) > 0:
        orb_mesh.polygons.foreach_set("use_smooth", [True] * len(orb_mesh.polygons))
    orb_mesh.update()

    # Emissive orb shader (driven by orb_strength) with Shadow-Ray transparency bypass
    # so Relight_Orb_Light at (0,0,0) inside the sphere is never self-occluded
    orb_mat = bpy.data.materials.new("NorthEnd_Orb_Mat")
    orb_mat.diffuse_color = (1.0, 0.78, 0.45, 1.0)
    if hasattr(orb_mat, "use_backface_culling"):
        orb_mat.use_backface_culling = False
    o_tree = ensure_node_tree(orb_mat)
    o_tree.nodes.clear()

    emis = o_tree.nodes.new("ShaderNodeEmission")
    emis.location = (-160, 80)
    get_socket(emis.inputs, "Color", index=0).default_value = (1.0, 0.78, 0.42, 1.0)
    emis_strength = get_socket(emis.inputs, "Strength", index=1)
    emis_strength.default_value = 28.0
    add_prop_driver(
        emis_strength,
        "default_value",
        controller_obj,
        "orb_strength",
        expression="max(0.0, v) * 28.0",
    )

    orb_lp = o_tree.nodes.new("ShaderNodeLightPath")
    orb_lp.location = (-160, 280)
    orb_transp = o_tree.nodes.new("ShaderNodeBsdfTransparent")
    orb_transp.location = (-160, -100)
    orb_mix = o_tree.nodes.new("ShaderNodeMixShader")
    orb_mix.location = (110, 60)
    o_tree.links.new(
        get_socket(orb_lp.outputs, "Is Shadow Ray", index=1),
        get_socket(orb_mix.inputs, "Fac", index=0),
    )
    o_tree.links.new(
        get_socket(emis.outputs, "Emission", index=0),
        orb_mix.inputs[1],
    )
    o_tree.links.new(
        get_socket(orb_transp.outputs, "BSDF", index=0),
        orb_mix.inputs[2],
    )

    out_o = o_tree.nodes.new("ShaderNodeOutputMaterial")
    out_o.location = (340, 60)
    o_tree.links.new(
        get_socket(orb_mix.outputs, "Shader", index=0),
        get_socket(out_o.inputs, "Surface", index=0),
    )
    orb_mesh.materials.append(orb_mat)

    orb_obj = bpy.data.objects.new("Relight_Orb_Mesh", orb_mesh)
    orb_obj.location = waypoints[0][1].copy()
    if hasattr(orb_obj, "visible_shadow"):
        orb_obj.visible_shadow = False
    link_to_collection(orb_obj, col)

    # Smoothly scale the orb to 0 when orb_strength == 0 so Frame 1 stays pristine
    for axis in range(3):
        add_prop_driver(
            orb_obj,
            "scale",
            controller_obj,
            "orb_strength",
            expression="min(1.0, max(0.0, v) * 4.0)",
            array_index=axis,
        )

    # High-energy warm-white/amber 3D POINT light parented to Relight_Orb_Mesh
    # 650W at orb_strength = 1.0 (matches frames 140..215 hero glide)
    orb_light_data = bpy.data.lights.new("Relight_Orb_Light", type="POINT")
    orb_light_data.color = (1.0, 0.78, 0.45)
    orb_light_data.energy = 650.0
    orb_light_data.shadow_soft_size = 0.18
    if hasattr(orb_light_data, "use_shadow"):
        orb_light_data.use_shadow = True

    add_prop_driver(
        orb_light_data,
        "energy",
        controller_obj,
        "orb_strength",
        expression="max(0.0, v) * 650.0",
    )

    orb_light_obj = bpy.data.objects.new("Relight_Orb_Light", orb_light_data)
    orb_light_obj.parent = orb_obj
    orb_light_obj.location = Vector((0.0, 0.0, 0.0))
    link_to_collection(orb_light_obj, col)

    # Animate curved 3D path across frames 140..215
    for frame, pos in waypoints:
        orb_obj.location = pos
        orb_obj.keyframe_insert(data_path="location", frame=frame)
    set_fcurve_interpolation(orb_obj, "BEZIER", data_path_substr="location")

    return orb_obj, orb_light_obj


# ---------------------------------------------------------------------------
# 8. Rain Streaks, Volumetric Fog Domain & Sky Lightning Light
# ---------------------------------------------------------------------------


def build_atmosphere_and_rain(
    col: bpy.types.Collection,
    controller_obj: bpy.types.Object,
    tan_half_fov_x: float,
    tan_half_fov_y: float,
    camera_height: float,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, Any]:
    """
    Create:
      - ``NorthEnd_Rain_Streaks``: 350 slanted translucent specular rain streaks
        distributed in 3D depth 3m..25m, animated downward across frames 1..240
      - ``NorthEnd_Fog_Domain``: subtle dark Volume Scatter box (density=0.008,
        anisotropy=0.65)
      - ``NorthEnd_Lightning_Sun``: electric blue-white sky lightning light
        driven by ``Relight_Controller["lightning_flash"]``
    """
    # --- A. 350 Slanted 3D Rain Streaks ---
    rng = np.random.default_rng(42)
    bm = bmesh.new()

    slant_x_per_m = 0.11  # ~6.3 deg wind slant
    for _ in range(NUM_RAIN_STREAKS):
        y_depth = float(rng.uniform(3.0, 25.0))
        half_w = tan_half_fov_x * y_depth * 1.18
        half_h = tan_half_fov_y * y_depth * 1.15

        cx = float(rng.uniform(-half_w - 1.5, half_w + 0.5))
        # Tall vertical slab so continuous downward fall fills the frustum frames 1..240
        cz = float(rng.uniform(camera_height - half_h - 1.0, camera_height + half_h + 15.0))

        streak_len = float(rng.uniform(0.32, 0.72)) * (0.65 + 0.03 * y_depth)
        streak_w = float(rng.uniform(0.005, 0.011)) * (0.7 + 0.04 * y_depth)
        dx_slant = streak_len * slant_x_per_m

        v0 = bm.verts.new((cx - streak_w * 0.5, y_depth, cz))
        v1 = bm.verts.new((cx + streak_w * 0.5, y_depth, cz))
        v2 = bm.verts.new((cx + dx_slant + streak_w * 0.5, y_depth, cz - streak_len))
        v3 = bm.verts.new((cx + dx_slant - streak_w * 0.5, y_depth, cz - streak_len))
        face = bm.faces.new((v0, v1, v2, v3))
        face.smooth = True

    rain_mesh = bpy.data.meshes.new("NorthEnd_Rain_Streaks")
    bm.to_mesh(rain_mesh)
    bm.free()
    rain_mesh.update()

    rain_mat = bpy.data.materials.new("NorthEnd_Rain_Mat")
    rain_mat.diffuse_color = (0.72, 0.84, 1.0, 0.16)
    if hasattr(rain_mat, "surface_render_method"):
        set_enum_safe(rain_mat, "surface_render_method", ("BLENDED", "DITHERED"))
    elif hasattr(rain_mat, "blend_method"):
        set_enum_safe(rain_mat, "blend_method", ("BLEND", "HASHED"))
    if hasattr(rain_mat, "use_backface_culling"):
        rain_mat.use_backface_culling = False

    r_tree = ensure_node_tree(rain_mat)
    r_tree.nodes.clear()
    r_bsdf = r_tree.nodes.new("ShaderNodeBsdfPrincipled")
    r_bsdf.location = (-160, 0)
    get_socket(r_bsdf.inputs, "Base Color", index=0).default_value = (0.78, 0.88, 1.0, 1.0)
    get_socket(r_bsdf.inputs, "Roughness").default_value = 0.06
    get_socket(r_bsdf.inputs, "Specular IOR Level", "Specular").default_value = 0.95
    get_socket(r_bsdf.inputs, "Emission Color", "Emission").default_value = (0.35, 0.46, 0.68, 1.0)
    get_socket(r_bsdf.inputs, "Emission Strength").default_value = 0.10
    rain_alpha_sock = get_socket(r_bsdf.inputs, "Alpha")
    rain_alpha_sock.default_value = 0.16

    r_lp = r_tree.nodes.new("ShaderNodeLightPath")
    r_lp.location = (-160, 260)
    r_transp = r_tree.nodes.new("ShaderNodeBsdfTransparent")
    r_transp.location = (-160, -280)
    r_mix = r_tree.nodes.new("ShaderNodeMixShader")
    r_mix.location = (180, 40)
    r_tree.links.new(
        get_socket(r_lp.outputs, "Is Shadow Ray", index=1),
        get_socket(r_mix.inputs, "Fac", index=0),
    )
    r_tree.links.new(
        get_socket(r_bsdf.outputs, "BSDF", index=0),
        r_mix.inputs[1],
    )
    r_tree.links.new(
        get_socket(r_transp.outputs, "BSDF", index=0),
        r_mix.inputs[2],
    )

    r_out = r_tree.nodes.new("ShaderNodeOutputMaterial")
    r_out.location = (420, 40)
    r_tree.links.new(
        get_socket(r_mix.outputs, "Shader", index=0),
        get_socket(r_out.inputs, "Surface", index=0),
    )
    rain_mesh.materials.append(rain_mat)

    rain_obj = bpy.data.objects.new("NorthEnd_Rain_Streaks", rain_mesh)
    if hasattr(rain_obj, "visible_shadow"):
        rain_obj.visible_shadow = False
    link_to_collection(rain_obj, col)

    # Animate rain falling smoothly downward & with slight wind slant across frames 1..240
    rain_obj.location = Vector((0.0, 0.0, 0.0))
    rain_obj.keyframe_insert(data_path="location", frame=FRAME_START)
    rain_obj.location = Vector((1.55, 0.0, -14.0))
    rain_obj.keyframe_insert(data_path="location", frame=FRAME_END)
    set_fcurve_interpolation(rain_obj, "LINEAR", data_path_substr="location")

    # Subtle at pristine hero Frame 1 & Frame 240, visible across active demo frames
    for f_alpha, a_val in ((1, 0.03), (12, 0.16), (230, 0.16), (240, 0.03)):
        rain_alpha_sock.default_value = a_val
        rain_alpha_sock.keyframe_insert(data_path="default_value", frame=f_alpha)

    # --- B. Subtle Volumetric Fog Cube (NorthEnd_Fog_Domain) ---
    bm_fog = bmesh.new()
    bmesh.ops.create_cube(bm_fog, size=1.0)
    fog_mesh = bpy.data.meshes.new("NorthEnd_Fog_Domain")
    bm_fog.to_mesh(fog_mesh)
    bm_fog.free()
    fog_mesh.update()

    fog_mat = bpy.data.materials.new("NorthEnd_Fog_Mat")
    fog_mat.diffuse_color = (0.18, 0.22, 0.30, 0.1)
    f_tree = ensure_node_tree(fog_mat)
    f_tree.nodes.clear()

    vol_scatter = f_tree.nodes.new("ShaderNodeVolumeScatter")
    vol_scatter.location = (0, 0)
    get_socket(vol_scatter.inputs, "Color", index=0).default_value = (0.62, 0.72, 0.88, 1.0)
    get_socket(vol_scatter.inputs, "Density", index=1).default_value = 0.008
    get_socket(vol_scatter.inputs, "Anisotropy", index=2).default_value = 0.65

    f_out = f_tree.nodes.new("ShaderNodeOutputMaterial")
    f_out.location = (280, 0)
    f_tree.links.new(
        get_socket(vol_scatter.outputs, "Volume", index=0),
        get_socket(f_out.inputs, "Volume", index=1),
    )
    fog_mesh.materials.append(fog_mat)

    fog_obj = bpy.data.objects.new("NorthEnd_Fog_Domain", fog_mesh)
    fog_obj.location = Vector((0.0, 22.5, 8.0))
    fog_obj.scale = Vector((56.0, 42.0, 32.0))
    set_enum_safe(fog_obj, "display_type", ("WIRE", "BOUNDS"))
    if hasattr(fog_obj, "visible_shadow"):
        fog_obj.visible_shadow = False
    link_to_collection(fog_obj, col)

    # --- C. Sky Lightning Light (NorthEnd_Lightning_Sun) ---
    lightning_data = bpy.data.lights.new("NorthEnd_Lightning_Sun", type="SUN")
    lightning_data.color = (0.66, 0.82, 1.0)
    lightning_data.energy = 0.0
    if hasattr(lightning_data, "angle"):
        lightning_data.angle = math.radians(14.0)
    if hasattr(lightning_data, "use_shadow"):
        lightning_data.use_shadow = True

    add_prop_driver(
        lightning_data,
        "energy",
        controller_obj,
        "lightning_flash",
        expression="max(0.0, v) * 8.5",
    )

    lightning_obj = bpy.data.objects.new("NorthEnd_Lightning_Sun", lightning_data)
    lightning_obj.location = Vector((-6.0, 10.0, 22.0))
    lightning_obj.rotation_euler = Euler(
        (math.radians(42.0), math.radians(-18.0), math.radians(16.0)), "XYZ"
    )
    link_to_collection(lightning_obj, col)

    return rain_obj, fog_obj, lightning_obj, rain_alpha_sock


# ---------------------------------------------------------------------------
# 9. 240-Frame Demo Timeline Keyframes
# ---------------------------------------------------------------------------


def keyframe_demo_timeline(
    controller_obj: bpy.types.Object,
    accent_lights_info: list[dict[str, Any]],
) -> None:
    """
    Keyframe the 240-frame demo timeline on ``Relight_Controller``:
      - Frame 1         : Pristine hero lit North End photo (all lights=1, orb=0, lightning=0)
      - Frames 15..75   : Lights switch off one by one (Frame 65: lights mostly off)
      - Frames 85..135  : Lights switch back on farthest first
      - Frames 140..215 : Glowing Light Orb turns on (orb_strength=1.0 -> 650W) and glides
                          down the wet street (streetlights dip softly to 0.55 for contrast)
      - Frames 216..232 : Dramatic electric blue-white lightning double-strike flash
      - Frame 240       : Clean lit hero state
    """

    def _kf(prop_name: str, frame: int, val: float) -> None:
        controller_obj[prop_name] = float(val)
        controller_obj.keyframe_insert(data_path=f'["{prop_name}"]', frame=frame)

    n_lights = len(accent_lights_info)

    # Determine farthest-first order by Blender world Y depth descending
    farthest_first = [
        info["index"]
        for info in sorted(accent_lights_info, key=lambda d: d["depth_y"], reverse=True)
    ]
    rank_by_index = {idx: rank for rank, idx in enumerate(farthest_first)}

    # Spread switch-off cleanly over frames 15..75 and switch-on over frames 85..135
    off_step = max(1, int(52 / max(1, n_lights)))
    on_step = max(1, int(42 / max(1, n_lights)))

    for i in range(n_lights):
        prop = f"light_{i}"
        t_off_start = 15 + i * off_step
        t_off_end = min(75, t_off_start + 8)

        rank = rank_by_index.get(i, i)
        t_on_start = 85 + rank * on_step
        t_on_end = min(135, t_on_start + 8)

        _kf(prop, 1, 1.0)
        _kf(prop, t_off_start, 1.0)
        _kf(prop, t_off_end, 0.0)
        _kf(prop, t_on_start, 0.0)
        _kf(prop, t_on_end, 1.0)
        # Subtle dip during Light Orb glide (140..215) so 3D orb relighting shines dramatically
        _kf(prop, 138, 1.0)
        _kf(prop, 146, 0.55)
        _kf(prop, 206, 0.55)
        _kf(prop, 215, 1.0)
        _kf(prop, 240, 1.0)

    # Light Orb strength
    for frame, val in (
        (1, 0.0),
        (138, 0.0),
        (144, 1.0),
        (208, 1.0),
        (215, 0.0),
        (240, 0.0),
    ):
        _kf("orb_strength", frame, val)

    # Wetness stays full rainy sheen across demo (user can drag 0..1 live anytime)
    _kf("wetness", 1, 1.0)
    _kf("wetness", 240, 1.0)

    # Lightning flash (double-strike electric blue-white spike across frames 216..232)
    for frame, val in (
        (1, 0.0),
        (215, 0.0),
        (217, 3.6),
        (219, 0.5),
        (221, 4.8),
        (224, 1.3),
        (228, 0.25),
        (232, 0.0),
        (240, 0.0),
    ):
        _kf("lightning_flash", frame, val)

    set_fcurve_interpolation(controller_obj, "BEZIER")


# ---------------------------------------------------------------------------
# 10. Frame Inspection Helper & Main Entry Point
# ---------------------------------------------------------------------------


def set_frame(frame: int) -> int:
    """Jump cleanly to ``frame`` and update the view layer/depsgraph for inspection."""
    scene = bpy.context.scene
    scene.frame_set(int(frame))
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return scene.frame_current


def build_scene(
    project_root: Optional[str] = None,
    save_blend: bool = True,
    active_frame: int = DEFAULT_ACTIVE_FRAME,
) -> dict[str, Any]:
    """
    Build the complete Boston North End 3D relighting scene inside live Blender 5.3.0,
    save ``blender/north_end_relight.blend``, and print a JSON summary.
    """
    root = os.path.abspath(project_root or PROJECT_ROOT)
    processed_dir = os.path.join(root, "assets", "processed")
    config_path = os.path.join(processed_dir, "scene_config.json")
    blend_path = os.path.join(root, "blender", "north_end_relight.blend")

    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"scene_config.json not found at '{config_path}'. "
            "Run scripts/prepare_passes.py first to generate assets/processed/."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    # Clean reset & create 5 collections
    collections = clean_scene()
    scene = bpy.context.scene

    # Colorspace candidates (verified dynamically via RNA enum items)
    srgb_cs = ("sRGB", "sRGB IEC61966-2.1", "Utility - sRGB - Texture")
    noncolor_cs = ("Non-Color", "Raw", "Linear", "Linear Rec.709")

    # Load core processed textures
    assets_cfg = config.get("assets", {})
    images: dict[str, bpy.types.Image] = {
        "base": load_image_asset(
            os.path.join(processed_dir, assets_cfg.get("base", "base.png")),
            srgb_cs,
            name="NE_base",
        ),
        "albedo": load_image_asset(
            os.path.join(processed_dir, assets_cfg.get("albedo", "albedo.png")),
            srgb_cs,
            name="NE_albedo",
        ),
        "depth_gray": load_image_asset(
            os.path.join(processed_dir, assets_cfg.get("depth_gray", "depth_gray.png")),
            noncolor_cs,
            name="NE_depth_gray",
        ),
        "normals": load_image_asset(
            os.path.join(processed_dir, assets_cfg.get("normals", "normals.png")),
            noncolor_cs,
            name="NE_normals",
        ),
        "masks": load_image_asset(
            os.path.join(processed_dir, assets_cfg.get("masks", "masks.png")),
            noncolor_cs,
            name="NE_masks",
        ),
    }

    lights_cfg: list[dict[str, Any]] = list(config.get("lights", []))
    if not lights_cfg:
        lights_cfg = [
            {"index": i, "id": f"light_{i}", "name": f"Light {i}", "layer_file": f"light_{i}.png"}
            for i in range(7)
        ]

    for i, lcfg in enumerate(lights_cfg):
        layer_rel = lcfg.get("layer_file") or lcfg.get("file") or f"light_{i}.png"
        images[f"light_{i}"] = load_image_asset(
            os.path.join(processed_dir, layer_rel),
            noncolor_cs,
            name=f"NE_light_{i}",
        )

    # Resolve camera & depth parameters (nested under config["camera"] or top-level)
    cam_cfg = config.get("camera", {})
    width = int(config.get("width") or images["base"].size[0])
    height = int(config.get("height") or images["base"].size[1])
    focal_length_mm = float(cam_cfg.get("focal_length_mm", config.get("focal_length_mm", 35.0)))
    sensor_width_mm = float(cam_cfg.get("sensor_width_mm", config.get("sensor_width_mm", 36.0)))
    camera_height = float(cam_cfg.get("height_m", config.get("camera_height_m", 1.6)))
    near_m = float(cam_cfg.get("near_m", config.get("near_m", 1.5)))
    far_m = float(cam_cfg.get("far_m", config.get("far_m", 55.0)))
    depth_gamma = float(cam_cfg.get("depth_gamma", config.get("depth_gamma", 1.45)))

    aspect = float(width) / float(height)
    tan_half_fov_x = (sensor_width_mm * 0.5) / focal_length_mm
    tan_half_fov_y = tan_half_fov_x / aspect

    # Read depth_gray.png & masks.png via Blender's image buffer (bottom-up NumPy)
    depth_rgba = image_to_numpy_rgba(images["depth_gray"])
    depth_2d = depth_rgba[:, :, 0].astype(np.float32)
    depth_smooth = box_smooth_3x3(depth_2d)

    masks_rgba = image_to_numpy_rgba(images["masks"])
    sky_ch = detect_sky_channel(masks_rgba, config)
    sky_mask_2d = masks_rgba[:, :, sky_ch].astype(np.float32)

    # Build Relight Controller first so all shaders/lights/world can attach drivers to it
    controller_obj = build_relight_controller(collections["01_Camera_Stage"], lights_cfg)

    # Configure render engine, resolution, timeline, color management & World
    active_engine = configure_render_and_world(scene, width, height, controller_obj)

    # Exact 35mm camera
    cam_obj = build_camera(
        scene,
        collections["01_Camera_Stage"],
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
        camera_height=camera_height,
    )

    # 3D Camera-Frustum Unprojected Street Mesh (200x112 quads)
    street_obj, vert_count, face_count = build_street_mesh(
        collections["02_Projected_Street_3D"],
        depth_smooth=depth_smooth,
        sky_mask_2d=sky_mask_2d,
        near_m=near_m,
        far_m=far_m,
        depth_gamma=depth_gamma,
        tan_half_fov_x=tan_half_fov_x,
        tan_half_fov_y=tan_half_fov_y,
        camera_height=camera_height,
    )

    # Hybrid Linear-Space 7-Light + PBR Wet-Road Shader Material
    relight_mat = build_relight_material(controller_obj, images, lights_cfg, config)
    street_obj.data.materials.clear()
    street_obj.data.materials.append(relight_mat)

    # 7 Real 3D Blender Accent Lights
    accent_lights_info = build_street_accent_lights(
        collections["03_Street_Lights"],
        controller_obj=controller_obj,
        lights_cfg=lights_cfg,
        config=config,
        camera_height=camera_height,
        tan_half_fov_x=tan_half_fov_x,
        tan_half_fov_y=tan_half_fov_y,
        depth_smooth=depth_smooth,
        near_m=near_m,
        far_m=far_m,
        depth_gamma=depth_gamma,
    )

    # Animated Glowing 3D Light Orb
    orb_waypoints = compute_depth_safe_orb_waypoints(
        depth_smooth=depth_smooth,
        near_m=near_m,
        far_m=far_m,
        depth_gamma=depth_gamma,
        tan_half_fov_x=tan_half_fov_x,
        tan_half_fov_y=tan_half_fov_y,
        camera_height=camera_height,
    )
    orb_mesh_obj, orb_light_obj = build_light_orb(
        collections["04_Light_Orb_FX"],
        controller_obj=controller_obj,
        waypoints=orb_waypoints,
    )

    # 3D Rain Streaks, Volumetric Fog Domain & Sky Lightning Sun
    rain_obj, fog_obj, lightning_obj, _ = build_atmosphere_and_rain(
        collections["05_Atmosphere_Rain"],
        controller_obj=controller_obj,
        tan_half_fov_x=tan_half_fov_x,
        tan_half_fov_y=tan_half_fov_y,
        camera_height=camera_height,
    )

    # 240-Frame Demo Timeline Keyframes
    keyframe_demo_timeline(controller_obj, accent_lights_info)

    # Set active inspection frame (default 175: Light Orb glide; call set_frame(1) for hero)
    current_frame = set_frame(active_frame)

    # Save .blend file
    saved_path = None
    if save_blend:
        os.makedirs(os.path.dirname(blend_path), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        saved_path = blend_path

    summary = {
        "status": "ok",
        "blender_version": list(bpy.app.version),
        "render_engine": active_engine,
        "resolution": [width, height],
        "fps": FPS,
        "frame_range": [FRAME_START, FRAME_END],
        "active_frame": current_frame,
        "blend_file": saved_path,
        "collections": list(collections.keys()),
        "objects": sorted(obj.name for obj in bpy.data.objects),
        "street_mesh": {
            "name": street_obj.name,
            "quad_grid": [GRID_QUADS_X, GRID_QUADS_Y],
            "vertex_grid": [GRID_NX, GRID_NY],
            "vertices": vert_count,
            "faces": face_count,
            "depth_range_m": [near_m, far_m],
            "depth_gamma": depth_gamma,
            "sky_mask_channel": sky_ch,
        },
        "camera": {
            "name": cam_obj.name,
            "location": [round(v, 3) for v in cam_obj.location],
            "lens_mm": focal_length_mm,
            "sensor_width_mm": sensor_width_mm,
        },
        "street_lights": accent_lights_info,
        "light_orb": {
            "mesh": orb_mesh_obj.name,
            "light": orb_light_obj.name,
            "waypoints": [
                {"frame": f, "pos": [round(p.x, 3), round(p.y, 3), round(p.z, 3)]}
                for f, p in orb_waypoints
            ],
        },
        "atmosphere": {
            "rain_object": rain_obj.name,
            "rain_streaks": NUM_RAIN_STREAKS,
            "fog_domain": fog_obj.name,
            "lightning_light": lightning_obj.name,
        },
        "inspect_frames": {
            "hero_full_lit": 1,
            "lights_mostly_off": 65,
            "light_orb_relighting": 175,
            "lightning_peak": 221,
            "hero_end": 240,
        },
    }

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_scene()
