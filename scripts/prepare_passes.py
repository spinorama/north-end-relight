#!/usr/bin/env python3
"""
Boston North End Interactive Relighting — Light-Splitting & Perception-Prep Pipeline.

Implements the Scenario / Nano Banana 3 linear light-splitting workflow and
prepares synchronized WebGL2 + Blender assets from 12 raw image passes:
  - 00_base_lit.png          : Base hero photo P (exported verbatim as base.png)
  - 01_off_caffe_interior.png: Single-light-off edit (Light 0)
  - 02_off_awning_bulbs.png  : Single-light-off edit (Light 1)
  - 03_off_upstairs_window.png: Single-light-off edit (Light 2)
  - 04_off_red_neon.png      : Single-light-off edit (Light 3)
  - 05_off_green_neon.png    : Single-light-off edit (Light 4)
  - 06_off_near_lamp.png     : Single-light-off edit (Light 5)
  - 07_off_distant_lamps.png : Single-light-off edit (Light 6)
  - 08_all_off.png           : All artificial lights turned off
  - 09_albedo.png            : Delit diffuse albedo pass
  - 10_depth.png             : Metric depth map (near = bright, far = dark)
  - 11_normals.png           : Camera-space surface normal map (+X right, +Y up, +Z cam)

Outputs (in --out-dir, default assets/processed/):
  base.png, albedo.png, all_off.png, depth_16rg.png, depth_gray.png,
  normals.png, masks.png, light_0..6.png, light_0..6_blur.png,
  scene_config.json, contact_sheet.png
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Scene & Pass Definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LightSpec:
    index: int
    filename: str
    id: str
    name: str
    type: str
    fallback_hex: str


LIGHT_SPECS: tuple[LightSpec, ...] = (
    LightSpec(0, "01_off_front_garland.png", "front_garland", "Front Feast Garland", "awning_chase", "#ff4444"),
    LightSpec(1, "02_off_cobra_lamp.png", "cobra_lamp", "No Margin Streetlamp", "sodium", "#ff9b3d"),
    LightSpec(2, "03_off_entryway.png", "entryway_lanterns", "12 N Margin Entryway", "incandescent", "#ffb84d"),
    LightSpec(3, "04_off_copper_bay.png", "copper_bay", "Copper Bay Window", "incandescent", "#ffc766"),
    LightSpec(4, "05_off_bronze_bay.png", "bronze_bay", "Center Bronze Bay", "incandescent", "#ffaa44"),
    LightSpec(5, "06_off_distant_garlands.png", "distant_garlands", "Distant Feast Garlands", "neon", "#22ee77"),
    LightSpec(6, "07_off_car_taillights.png", "car_taillights", "Car Tail Lights", "neon", "#ff2d3b"),
)

BASE_FILE = "00_base_lit.png"
ALL_OFF_FILE = "08_all_off.png"
ALBEDO_FILE = "09_albedo.png"
DEPTH_FILE = "10_depth.png"
NORMALS_FILE = "11_normals.png"
GEOM_MASKS_FILE = "12_geom_masks.png"


# ---------------------------------------------------------------------------
# Color-Space & Math Helpers (IEC 61966-2-1 sRGB <-> Linear)
# ---------------------------------------------------------------------------


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact piecewise IEC 61966-2-1 sRGB [0, 1] -> linear [0, 1]."""
    x = np.clip(srgb.astype(np.float32, copy=False), 0.0, 1.0)
    low = x / 12.92
    high = np.power((x + 0.055) / 1.055, 2.4)
    return np.where(x <= 0.04045, low, high).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Exact piecewise IEC 61966-2-1 linear [0, 1] -> sRGB [0, 1]."""
    x = np.clip(linear.astype(np.float32, copy=False), 0.0, 1.0)
    low = x * 12.92
    high = 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055
    return np.where(x <= 0.0031308, low, high).astype(np.float32)


def rgb_luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 / sRGB luminance from (..., 3) float array."""
    return (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Smooth Hermite interpolation between edge0 and edge1."""
    denom = max(edge1 - edge0, 1e-8)
    t = np.clip((x - edge0) / denom, 0.0, 1.0).astype(np.float32)
    return t * t * (3.0 - 2.0 * t)


def hex_to_rgb01(hex_color: str) -> np.ndarray:
    h = hex_color.strip().lstrip("#")
    return np.array(
        [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def rgb01_to_hex(rgb: np.ndarray) -> str:
    c = np.clip(np.round(rgb * 255.0), 0, 255).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


# ---------------------------------------------------------------------------
# Image I/O with Graceful Resize
# ---------------------------------------------------------------------------


def load_rgb_image(path: Path, target_wh: tuple[int, int] | None = None) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1], gracefully resizing if needed."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required input image: {path}")

    with Image.open(path) as im:
        im_rgb = im.convert("RGB")
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0

    h, w = arr.shape[:2]
    if target_wh is not None and (w, h) != target_wh:
        tw, th = target_wh
        print(
            f"  [resize] {path.name}: ({w}x{h}) -> ({tw}x{th}) via cv2.INTER_LANCZOS4"
        )
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    return arr


def load_depth_raw(path: Path, target_wh: tuple[int, int]) -> np.ndarray:
    """Load depth map preserving 16-bit grayscale precision if available."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required depth image: {path}")

    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16L", "I;16B", "I"):
            raw = np.asarray(im, dtype=np.float32)
            max_val = 65535.0 if raw.max() > 255.0 else 255.0
            arr = np.clip(raw / max_val, 0.0, 1.0).astype(np.float32)
        elif im.mode == "F":
            raw = np.asarray(im, dtype=np.float32)
            rmin, rmax = float(np.min(raw)), float(np.max(raw))
            arr = (
                (raw - rmin) / max(rmax - rmin, 1e-6)
                if rmax > 1.0 or rmin < 0.0
                else np.clip(raw, 0.0, 1.0)
            ).astype(np.float32)
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            arr = rgb_luminance(rgb)

    h, w = arr.shape[:2]
    tw, th = target_wh
    if (w, h) != (tw, th):
        print(
            f"  [resize] {path.name}: ({w}x{h}) -> ({tw}x{th}) via cv2.INTER_LANCZOS4"
        )
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    return arr


def save_rgb_png(path: Path, arr01: np.ndarray) -> None:
    """Save float [0, 1] RGB array as lossless 8-bit PNG."""
    u8 = np.clip(np.round(arr01 * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="PNG", compress_level=6)


def save_rgb_u8_png(path: Path, arr_u8: np.ndarray) -> None:
    Image.fromarray(arr_u8, mode="RGB").save(path, format="PNG", compress_level=6)


def save_gray_png(path: Path, arr01: np.ndarray) -> None:
    u8 = np.clip(np.round(arr01 * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, format="PNG", compress_level=6)


# ---------------------------------------------------------------------------
# Step 1: Multi-Scale ECC Affine Alignment
# ---------------------------------------------------------------------------


def compute_sobel_magnitude(img: np.ndarray, blur_sigma: float = 1.5) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude for 1-channel or 3-channel float image."""
    if img.ndim == 2:
        smoothed = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur_sigma)
        gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    else:
        mag_sq = np.zeros(img.shape[:2], dtype=np.float32)
        for c in range(img.shape[2]):
            ch = cv2.GaussianBlur(img[..., c].astype(np.float32), (0, 0), blur_sigma)
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
            mag_sq += gx * gx + gy * gy
        mag = np.sqrt(mag_sq + 1e-12)

    p98 = float(np.percentile(mag, 98.0))
    if p98 > 1e-6:
        mag = np.clip(mag / p98, 0.0, 1.0)
    else:
        mag = np.zeros_like(mag)
    return cv2.GaussianBlur(mag.astype(np.float32), (0, 0), 1.0)


def _is_warp_plausible(
    warp: np.ndarray,
    width: int,
    height: int,
    max_shift_frac: float = 0.04,
    max_linear_dev: float = 0.04,
) -> bool:
    """Guard against divergent ECC warps on appearance-shifted passes."""
    if not np.all(np.isfinite(warp)):
        return False
    tx, ty = float(warp[0, 2]), float(warp[1, 2])
    max_tx = max(12.0, max_shift_frac * width)
    max_ty = max(12.0, max_shift_frac * height)
    if abs(tx) > max_tx or abs(ty) > max_ty:
        return False

    lin = warp[:, :2]
    eye = np.eye(2, dtype=np.float32)
    if float(np.max(np.abs(lin - eye))) > max_linear_dev:
        return False
    return True


def _run_multiscale_ecc(
    template_gray: np.ndarray,
    input_gray: np.ndarray,
    scales: tuple[float, ...],
    iters_per_scale: tuple[int, ...],
    eps_per_scale: tuple[float, ...],
    input_mask: np.ndarray | None = None,
    gauss_filt_size: int = 5,
) -> tuple[bool, float, np.ndarray]:
    """Run coarse-to-fine ECC affine alignment; returns (success, cc, warp_2x3)."""
    h, w = template_gray.shape[:2]
    warp = np.eye(2, 3, dtype=np.float32)
    prev_w, prev_h = None, None
    last_cc = -1.0
    any_ok = False

    for scale, max_iter, eps in zip(scales, iters_per_scale, eps_per_scale):
        cur_w = max(64, int(round(w * scale)))
        cur_h = max(64, int(round(h * scale)))

        if prev_w is not None and prev_h is not None:
            warp[0, 2] *= cur_w / float(prev_w)
            warp[1, 2] *= cur_h / float(prev_h)

        if scale < 0.999:
            tpl_s = cv2.resize(template_gray, (cur_w, cur_h), interpolation=cv2.INTER_AREA)
            inp_s = cv2.resize(input_gray, (cur_w, cur_h), interpolation=cv2.INTER_AREA)
            mask_s = (
                (cv2.resize(input_mask, (cur_w, cur_h), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
                if input_mask is not None
                else None
            )
        else:
            tpl_s = template_gray
            inp_s = input_gray
            mask_s = input_mask

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)
        candidate = warp.copy()
        try:
            cc, candidate = cv2.findTransformECC(
                tpl_s,
                inp_s,
                candidate,
                cv2.MOTION_AFFINE,
                criteria,
                mask_s,
                gauss_filt_size,
            )
            warp = candidate
            last_cc = float(cc)
            any_ok = True
        except cv2.error:
            if not any_ok:
                return False, -1.0, np.eye(2, 3, dtype=np.float32)
            # Keep previous pyramid level's converged warp and scale to full res
            warp[0, 2] *= w / float(cur_w)
            warp[1, 2] *= h / float(cur_h)
            return True, last_cc, warp

        prev_w, prev_h = cur_w, cur_h

    return any_ok, last_cc, warp


def _masked_ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Zero-mean normalized cross-correlation over optional uint8 mask."""
    if mask is not None:
        sel = mask > 127
        if int(sel.sum()) < 64:
            sel = np.ones(a.shape, dtype=bool)
        va = a[sel].astype(np.float64)
        vb = b[sel].astype(np.float64)
    else:
        va = a.ravel().astype(np.float64)
        vb = b.ravel().astype(np.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = math.sqrt(float(np.dot(va, va) * np.dot(vb, vb)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


def align_pass_ecc(
    name: str,
    base_rgb: np.ndarray,
    base_sobel: np.ndarray,
    target_img: np.ndarray,
    mode: str = "intensity",
    interp: int = cv2.INTER_LANCZOS4,
    mask_light_drop: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Align target_img (H, W, 3) or (H, W) to base_rgb using multi-scale ECC affine.

    mode:
      - "intensity": luminance ECC (optionally masking out the extinguished lamp region
                     so asymmetric light drops cannot skew affine scale/shear) with
                     automatic Sobel fallback if correlation is low (passes 01..08).
      - "sobel"    : Sobel gradient magnitude ECC with strict fallback to identity (passes 09..11).
    """
    h, w = base_rgb.shape[:2]
    scales = (0.25, 0.5, 1.0) if max(w, h) >= 1024 else (0.5, 1.0)
    iters = (150, 120, 80) if len(scales) == 3 else (150, 80)
    eps = (1e-5, 1e-5, 1e-6) if len(scales) == 3 else (1e-5, 1e-6)

    base_gray = rgb_luminance(base_rgb)
    used_mode = mode
    ok = False
    cc = -1.0
    warp = np.eye(2, 3, dtype=np.float32)

    if mode == "intensity":
        inp_gray = rgb_luminance(target_img) if target_img.ndim == 3 else target_img.astype(np.float32)

        ecc_mask: np.ndarray | None = None
        if mask_light_drop:
            # Exclude top 20% low-frequency light-drop region so ECC locks on unchanged architecture
            sigma_m = max(4.0, min(w, h) * 0.025)
            b_base = cv2.GaussianBlur(base_gray, (0, 0), sigma_m)
            b_inp = cv2.GaussianBlur(inp_gray, (0, 0), sigma_m)
            drop = np.maximum(b_base - b_inp, 0.0)
            thresh = float(np.percentile(drop, 80.0))
            ecc_mask = (drop <= thresh).astype(np.uint8) * 255
            used_mode = "intensity_masked"

        id_cc = _masked_ncc(base_gray, inp_gray, ecc_mask)
        ok, cc, warp = _run_multiscale_ecc(
            base_gray, inp_gray, scales, iters, eps, input_mask=ecc_mask, gauss_filt_size=5
        )
        plausible = ok and cc >= 0.45 and _is_warp_plausible(warp, w, h, max_shift_frac=0.05, max_linear_dev=0.035)
        if plausible:
            warped_gray = cv2.warpAffine(
                inp_gray, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
            )
            post_cc = _masked_ncc(base_gray, warped_gray, ecc_mask)
            if post_cc < id_cc - 0.002:
                plausible = False

        if not plausible:
            # Fallback to Sobel gradient ECC (useful e.g. on dramatic all_off lighting shift)
            inp_sobel = compute_sobel_magnitude(target_img, blur_sigma=1.5)
            id_cc_s = _masked_ncc(base_sobel, inp_sobel, None)
            ok_s, cc_s, warp_s = _run_multiscale_ecc(
                base_sobel, inp_sobel, scales, iters, eps, input_mask=None, gauss_filt_size=5
            )
            if ok_s and cc_s >= 0.22 and _is_warp_plausible(warp_s, w, h, max_shift_frac=0.04, max_linear_dev=0.03):
                warped_s = cv2.warpAffine(
                    inp_sobel, warp_s, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
                )
                if _masked_ncc(base_sobel, warped_s, None) >= id_cc_s - 0.002:
                    ok, cc, warp = ok_s, cc_s, warp_s
                    used_mode = "sobel_fallback"
                else:
                    ok, cc, warp = False, id_cc, np.eye(2, 3, dtype=np.float32)
                    used_mode = "identity_fallback"
            else:
                ok, cc, warp = False, id_cc, np.eye(2, 3, dtype=np.float32)
                used_mode = "identity_fallback"
    else:
        # Sobel gradient magnitude ECC for albedo / depth / normals
        inp_sobel = compute_sobel_magnitude(target_img, blur_sigma=1.8)
        id_cc_s = _masked_ncc(base_sobel, inp_sobel, None)
        ok, cc, warp = _run_multiscale_ecc(
            base_sobel, inp_sobel, scales, iters, eps, input_mask=None, gauss_filt_size=5
        )
        plausible = ok and cc >= 0.22 and _is_warp_plausible(warp, w, h, max_shift_frac=0.025, max_linear_dev=0.025)
        if plausible:
            warped_s = cv2.warpAffine(
                inp_sobel, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
            )
            if _masked_ncc(base_sobel, warped_s, None) < id_cc_s - 0.002:
                plausible = False
        if not plausible:
            ok = False
            warp = np.eye(2, 3, dtype=np.float32)
            used_mode = "identity_fallback"

    if ok:
        aligned = cv2.warpAffine(
            target_img.astype(np.float32),
            warp,
            (w, h),
            flags=interp + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        aligned = np.clip(aligned, 0.0, 1.0).astype(np.float32)
    else:
        aligned = target_img.astype(np.float32, copy=True)

    dx = float(warp[0, 2])
    dy = float(warp[1, 2])
    sx = float(math.hypot(warp[0, 0], warp[1, 0]))
    sy = float(math.hypot(warp[0, 1], warp[1, 1]))
    rot_deg = float(math.degrees(math.atan2(warp[1, 0], warp[0, 0])))

    print(
        f"  [ECC] {name:<28s} mode={used_mode:<17s} "
        f"dx={dx:+6.2f}px  dy={dy:+6.2f}px  scale=({sx:.4f},{sy:.4f})  rot={rot_deg:+.3f}deg  cc={cc:.4f}"
    )

    info = {
        "mode": used_mode,
        "converged": bool(ok),
        "cc": round(float(cc), 5),
        "dx_px": round(dx, 4),
        "dy_px": round(dy, 4),
        "scale_x": round(sx, 5),
        "scale_y": round(sy, 5),
        "rot_deg": round(rot_deg, 4),
    }
    return aligned, info


# ---------------------------------------------------------------------------
# Step 3: Global Darkening Compensation
# ---------------------------------------------------------------------------


def compensate_global_darkening(
    p_lin: np.ndarray,
    e_lin: np.ndarray,
    label: str,
    gain_min: float = 0.85,
    gain_max: float = 1.35,
) -> tuple[np.ndarray, list[float]]:
    """
    Compensate subtle frame-wide darkening introduced by Nano Banana edits.

    Fits a smooth low-frequency per-channel multiplicative gain field on unlit
    reference pixels (outside the top 25% difference region, mid-tone, unclipped).
    """
    h, w = p_lin.shape[:2]
    p_lum = rgb_luminance(p_lin)
    e_lum = rgb_luminance(e_lin)

    pos_diff = np.maximum(p_lum - e_lum, 0.0)
    diff_p75 = float(np.percentile(pos_diff, 75.0))

    # Unlit reference mask: mid-tone, not clipped, outside top 25% light-drop zone
    mask = (
        (p_lum > 0.015)
        & (e_lum > 0.015)
        & (p_lum < 0.92)
        & (e_lum < 0.92)
        & (pos_diff <= diff_p75)
        & (e_lum >= 0.65 * p_lum)
    )

    # Relax gracefully if scene is unusually dark or one lamp dominates >75% of frame
    if int(mask.sum()) < max(500, int(0.02 * h * w)):
        diff_p85 = float(np.percentile(pos_diff, 85.0))
        mask = (
            (p_lum > 0.010)
            & (e_lum > 0.010)
            & (p_lum < 0.95)
            & (e_lum < 0.95)
            & (pos_diff <= diff_p85)
        )

    if int(mask.sum()) < 100:
        print(f"  [gain] {label:<28s} insufficient ref pixels; gain=(1.000, 1.000, 1.000)")
        return e_lin.copy(), [1.0, 1.0, 1.0]

    # Coarse normalized Gaussian ratio field (fast, smooth, equivalent to ~8x5 low-freq basis)
    coarse_max = 160
    scale_c = coarse_max / float(max(w, h))
    cw = max(16, int(round(w * scale_c)))
    ch = max(16, int(round(h * scale_c)))
    sigma_c = max(cw, ch) * 0.12

    p_c = cv2.resize(p_lin, (cw, ch), interpolation=cv2.INTER_AREA)
    e_c = cv2.resize(e_lin, (cw, ch), interpolation=cv2.INTER_AREA)
    m_c = cv2.resize(mask.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)

    gain_c = np.ones((ch, cw, 3), dtype=np.float32)
    mean_gains: list[float] = []

    for c in range(3):
        ratios = p_lin[mask, c] / np.maximum(e_lin[mask, c], 1e-4)
        global_g = float(np.clip(np.median(ratios), gain_min, gain_max))

        num = cv2.GaussianBlur(
            p_c[..., c] * m_c, (0, 0), sigmaX=sigma_c, borderType=cv2.BORDER_REPLICATE
        )
        den = cv2.GaussianBlur(
            e_c[..., c] * m_c, (0, 0), sigmaX=sigma_c, borderType=cv2.BORDER_REPLICATE
        )
        prior = 0.05 * max(float(np.mean(den)), 1e-4)
        g_field = (num + prior * global_g) / (den + prior)
        gain_c[..., c] = np.clip(g_field, gain_min, gain_max)

    gain_full = cv2.resize(gain_c, (w, h), interpolation=cv2.INTER_CUBIC)
    gain_full = np.clip(gain_full, gain_min, gain_max).astype(np.float32)

    e_corr = np.clip(e_lin * gain_full, 0.0, 1.0).astype(np.float32)
    mean_gains = [round(float(np.mean(gain_full[..., c])), 4) for c in range(3)]
    print(
        f"  [gain] {label:<28s} mean RGB gain=({mean_gains[0]:.3f}, {mean_gains[1]:.3f}, {mean_gains[2]:.3f}) "
        f"ref_px={100.0 * mask.mean():.1f}%"
    )
    return e_corr, mean_gains


def align_all_off_baseline(
    p_lin: np.ndarray,
    all_off_lin: np.ndarray,
    sky_mask: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """
    Gently match global dark-pixel/sky exposure of 08_all_off to P_lin without
    lifting truly extinguished street regions.
    """
    p_lum = rgb_luminance(p_lin)
    a_lum = rgb_luminance(all_off_lin)

    rel_close = np.abs(p_lum - a_lum) / (p_lum + 0.015) < 0.25
    unlit_mask = (
        ((sky_mask > 0.5) | ((p_lum < 0.07) & rel_close))
        & (p_lum > 0.004)
        & (a_lum > 0.004)
        & (p_lum < 0.35)
    )

    gains = [1.0, 1.0, 1.0]
    if int(unlit_mask.sum()) >= 200:
        for c in range(3):
            r = p_lin[unlit_mask, c] / np.maximum(all_off_lin[unlit_mask, c], 1e-4)
            gains[c] = float(np.clip(np.median(r), 0.85, 1.25))

    gain_arr = np.array(gains, dtype=np.float32)[None, None, :]
    out = np.clip(all_off_lin * gain_arr, 0.0, 1.0).astype(np.float32)
    print(
        f"  [gain] {'08_all_off (dark baseline)':<28s} scalar RGB gain="
        f"({gains[0]:.3f}, {gains[1]:.3f}, {gains[2]:.3f}) ref_px={100.0 * unlit_mask.mean():.1f}%"
    )
    return out, [round(g, 4) for g in gains]


# ---------------------------------------------------------------------------
# Step 4: Median Noise Subtraction & Soft Denoising
# ---------------------------------------------------------------------------


def extract_clean_light_layers(
    p_lin: np.ndarray,
    e_corr_list: list[np.ndarray],
    noise_low: float = 0.0008,
    noise_high: float = 0.0026,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute raw linear differences, subtract per-pixel median redrawn-texture bias,
    clamp negatives, and smoothly suppress tiny isolated speckles below ~0.002.
    """
    raw_stack = np.stack([p_lin - e_c for e_c in e_corr_list], axis=0).astype(np.float32)
    median_bias = np.median(raw_stack, axis=0).astype(np.float32)

    cleaned = np.empty_like(raw_stack)
    for i in range(raw_stack.shape[0]):
        layer = np.maximum(raw_stack[i] - median_bias, 0.0)
        # Combine point energy with 3x3 smoothed energy so 1-px speckles attenuate cleanly
        energy = np.max(layer, axis=-1)
        energy_local = cv2.GaussianBlur(energy, (3, 3), 0.75, borderType=cv2.BORDER_REPLICATE)
        eff_energy = 0.5 * energy + 0.5 * energy_local
        gate = smoothstep(noise_low, noise_high, eff_energy)[..., None]
        cleaned[i] = layer * gate

    return cleaned, median_bias


# ---------------------------------------------------------------------------
# Step 5: Depth, Normals, Sky, Wet-Road & Puddle Masks
# ---------------------------------------------------------------------------


def process_depth_map(depth_raw: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Verify near=bright / far=dark orientation, normalize dynamic range gently,
    and apply edge-preserving bilateral smoothing to remove 8-bit stair-stepping.
    """
    h, w = depth_raw.shape[:2]
    d = np.clip(depth_raw.astype(np.float32), 0.0, 1.0)

    # Orientation verification: bottom foreground road must be nearer (brighter) than top sky
    top_strip = d[int(0.02 * h) : max(int(0.18 * h), 2), int(0.15 * w) : int(0.85 * w)]
    bot_strip = d[int(0.80 * h) : int(0.98 * h), int(0.15 * w) : int(0.85 * w)]
    med_top = float(np.median(top_strip))
    med_bot = float(np.median(bot_strip))

    inverted = False
    if med_top > med_bot + 0.05:
        print(
            f"  [depth] Sky ({med_top:.3f}) brighter than foreground road ({med_bot:.3f}); auto-inverting!"
        )
        d = 1.0 - d
        inverted = True
    else:
        print(
            f"  [depth] Orientation verified: sky={med_top:.3f} (far), road={med_bot:.3f} (near)"
        )

    # Gently span full [0, 1] range using extreme percentiles to utilize full 16-bit precision
    p_lo = float(np.percentile(d, 0.2))
    p_hi = float(np.percentile(d, 99.8))
    if p_hi - p_lo > 0.15:
        d = np.clip((d - p_lo) / (p_hi - p_lo), 0.0, 1.0).astype(np.float32)

    # Edge-preserving bilateral filter removes quantization bands without blurring silhouettes
    d_smooth = cv2.bilateralFilter(d, d=9, sigmaColor=0.04, sigmaSpace=7.0)
    d_smooth = np.clip(d_smooth, 0.0, 1.0).astype(np.float32)
    return d_smooth, inverted


def process_normal_map(normals_raw: np.ndarray) -> np.ndarray:
    """
    Decode [0,1] -> [-1,1], clamp +Z toward camera >= 0.05, edge-preserving smooth,
    and re-normalize every pixel to exact unit length. Returns float32 normals in [-1, 1].
    """
    n = normals_raw.astype(np.float32) * 2.0 - 1.0
    n[..., 2] = np.maximum(n[..., 2], 0.05)
    norm = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    n = n / norm

    # Edge-preserving bilateral smooth preserves sharp building corners while removing noise
    n_smooth = cv2.bilateralFilter(n.astype(np.float32), d=5, sigmaColor=0.14, sigmaSpace=3.0)
    n_smooth[..., 2] = np.maximum(n_smooth[..., 2], 0.05)
    norm2 = np.maximum(np.linalg.norm(n_smooth, axis=-1, keepdims=True), 1e-6)
    n_unit = (n_smooth / norm2).astype(np.float32)
    return n_unit


def build_scene_masks(
    base_rgb: np.ndarray,
    d_norm: np.ndarray,
    normals_unit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build smooth [0, 1] float32 masks:
      - sky_mask      : upper dark far-depth sky (refined with connected-component & morph ops)
      - wet_road_mask : lower-half upward-facing road/sidewalk (y > 0.50, ny > 0.45)
      - puddle_mask   : subset of wet_road_mask where y > 0.56 and ny > 0.65
    """
    h, w = d_norm.shape[:2]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    yy_grid = np.broadcast_to(yy, (h, w))
    base_lum = rgb_luminance(base_rgb)
    ny = normals_unit[..., 1]

    # --- R: Sky mask ---
    sky_cand = (
        (yy_grid < 0.55)
        & (d_norm < 0.22)
        & ((base_lum < 0.42) | (d_norm < 0.10))
    ).astype(np.uint8)

    # Keep only components near the upper frame so dark lower doorways never enter sky_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sky_cand, connectivity=8)
    sky_filtered = np.zeros_like(sky_cand)
    top_limit = int(0.22 * h)
    min_area = max(32, int(0.0003 * h * w))
    for lbl in range(1, num_labels):
        top_y = int(stats[lbl, cv2.CC_STAT_TOP])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if top_y <= top_limit and area >= min_area:
            sky_filtered[labels == lbl] = 255

    # Fallback if sky starts slightly below 22% (rare framing)
    if sky_filtered.max() == 0 and sky_cand.max() > 0:
        sky_filtered = (sky_cand * 255).astype(np.uint8)

    k_size = max(3, int(round(min(w, h) * 0.008)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    sky_morph = cv2.morphologyEx(sky_filtered, cv2.MORPH_OPEN, kernel)
    sky_morph = cv2.morphologyEx(sky_morph, cv2.MORPH_CLOSE, kernel)

    feather_sky = max(2.0, min(w, h) * 0.004)
    sky_mask = cv2.GaussianBlur(
        sky_morph.astype(np.float32) / 255.0,
        (0, 0),
        sigmaX=feather_sky,
        borderType=cv2.BORDER_REPLICATE,
    )
    # Soft vertical cutoff so there is never a hard seam at y = 0.55
    sky_mask *= 1.0 - smoothstep(0.48, 0.56, yy_grid)
    sky_mask = np.clip(sky_mask, 0.0, 1.0).astype(np.float32)

    # --- G: Wet road / sidewalk mask ---
    y_road = smoothstep(0.47, 0.53, yy_grid)
    ny_road = smoothstep(0.38, 0.54, ny)
    d_road = smoothstep(0.10, 0.22, d_norm)
    wet_raw = y_road * ny_road * d_road

    # Morphological bridge across rough cobblestone normal micro-variation
    k_road = max(5, int(round(min(w, h) * 0.012)) | 1)
    road_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_road, k_road))
    wet_bin = (wet_raw > 0.35).astype(np.uint8) * 255
    wet_closed = cv2.morphologyEx(wet_bin, cv2.MORPH_CLOSE, road_kernel)
    wet_closed = cv2.morphologyEx(wet_closed, cv2.MORPH_OPEN, kernel)

    wet_combined = np.maximum(wet_raw, 0.85 * (wet_closed.astype(np.float32) / 255.0) * y_road)
    feather_road = max(3.0, min(w, h) * 0.006)
    wet_road_mask = cv2.GaussianBlur(
        wet_combined, (0, 0), sigmaX=feather_road, borderType=cv2.BORDER_REPLICATE
    )
    wet_road_mask *= smoothstep(0.45, 0.52, yy_grid)
    wet_road_mask = np.clip(wet_road_mask, 0.0, 1.0).astype(np.float32)

    # --- B: Puddle mask (flatter lower-foreground subset of wet road) ---
    y_pud = smoothstep(0.54, 0.60, yy_grid)
    ny_pud = smoothstep(0.58, 0.74, ny)
    puddle_raw = wet_road_mask * y_pud * ny_pud
    feather_pud = max(3.5, min(w, h) * 0.007)
    puddle_mask = cv2.GaussianBlur(
        puddle_raw, (0, 0), sigmaX=feather_pud, borderType=cv2.BORDER_REPLICATE
    )
    puddle_mask = np.clip(np.minimum(puddle_mask, wet_road_mask), 0.0, 1.0).astype(np.float32)

    print(
        f"  [masks] coverage: sky={100.0 * sky_mask.mean():.1f}%  "
        f"wet_road={100.0 * wet_road_mask.mean():.1f}%  puddle={100.0 * puddle_mask.mean():.1f}%"
    )
    return sky_mask, wet_road_mask, puddle_mask


# ---------------------------------------------------------------------------
# Step 6: Camera Unprojection, 3D Light Positions & Ambient Wash Redistribution
# ---------------------------------------------------------------------------


def depth_to_metric_z(
    d_norm: np.ndarray | float,
    near_m: float,
    far_m: float,
    depth_gamma: float,
) -> np.ndarray | float:
    """Shared metric depth formula for WebGL2 & Blender (d_norm=1 near, 0 far)."""
    return near_m + np.power(np.clip(1.0 - d_norm, 0.0, 1.0), depth_gamma) * (far_m - near_m)


def unproject_uv_to_3d(
    u: float,
    v: float,
    z_m: float,
    width: int,
    height: int,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> list[float]:
    """
    Unproject normalized screen (u, v) and positive metric distance z_m into
    OpenGL/Blender right-handed camera space: +X right, +Y up, -Z forward.
    """
    aspect = width / float(height)
    tan_half_fov_x = sensor_width_mm / (2.0 * focal_length_mm)
    tan_half_fov_y = tan_half_fov_x / aspect
    ndc_x = 2.0 * u - 1.0
    ndc_y = 1.0 - 2.0 * v
    x = ndc_x * z_m * tan_half_fov_x
    y = ndc_y * z_m * tan_half_fov_y
    z = -z_m
    return [float(x), float(y), float(z)]


def build_3d_position_grid(
    d_norm: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> np.ndarray:
    """Compute per-pixel 3D camera-space position (H, W, 3) in OpenGL convention."""
    h, w = d_norm.shape[:2]
    aspect = w / float(h)
    tan_half_fov_x = sensor_width_mm / (2.0 * focal_length_mm)
    tan_half_fov_y = tan_half_fov_x / aspect

    u = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    v = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    ndc_x = (2.0 * u - 1.0)[None, :]
    ndc_y = (1.0 - 2.0 * v)[:, None]

    z_m = depth_to_metric_z(d_norm, near_m, far_m, depth_gamma).astype(np.float32)
    x = ndc_x * z_m * tan_half_fov_x
    y = ndc_y * z_m * tan_half_fov_y
    z = -z_m
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def analyze_light_layer(
    spec: LightSpec,
    layer_lin: np.ndarray,
    d_norm: np.ndarray,
    wet_road_mask: np.ndarray,
    near_m: float,
    far_m: float,
    depth_gamma: float,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> dict[str, Any]:
    """
    Extract robust 2D centroid (u, v), horizontal UV span, metric 3D position,
    and dominant sRGB color for a single extracted light layer.
    """
    h, w = layer_lin.shape[:2]
    energy = np.sum(layer_lin, axis=-1).astype(np.float32)
    max_e = float(np.max(energy))
    fallback_rgb = hex_to_rgb01(spec.fallback_hex)

    if max_e < 1e-5:
        u_c, v_c = 0.5, 0.4
        u_span = [0.45, 0.55]
        d_val = float(d_norm[int(v_c * (h - 1)), int(u_c * (w - 1))])
        z_m = float(depth_to_metric_z(d_val, near_m, far_m, depth_gamma))
        pos_3d = unproject_uv_to_3d(u_c, v_c, z_m, w, h, focal_length_mm, sensor_width_mm)
        return {
            "uv": [u_c, v_c],
            "uv_span": u_span,
            "depth_m": z_m,
            "pos_3d": pos_3d,
            "color_rgb": fallback_rgb.tolist(),
            "color_hex": spec.fallback_hex,
            "color_lin": srgb_to_linear(fallback_rgb),
            "total_energy": 0.0,
        }

    # Prefer emitter pixels off the wet road so asphalt reflections do not drag centroids down
    non_road = wet_road_mask < 0.45
    thresh_top = float(np.percentile(energy, 99.5))
    top_mask = energy >= max(thresh_top, max_e * 0.20)
    fixture_mask = top_mask & non_road
    if int(fixture_mask.sum()) < 25:
        fixture_mask = top_mask

    ys, xs = np.nonzero(fixture_mask)
    weights = np.square(energy[ys, xs])
    w_sum = float(np.sum(weights))
    if w_sum > 1e-12:
        cx = float(np.sum(xs * weights) / w_sum)
        cy = float(np.sum(ys * weights) / w_sum)
    else:
        blur_e = cv2.GaussianBlur(energy, (0, 0), sigmaX=max(w, h) * 0.015)
        cy, cx = divmod(int(np.argmax(blur_e)), w)

    u_c = float(np.clip((cx + 0.5) / w, 0.0, 1.0))
    v_c = float(np.clip((cy + 0.5) / h, 0.0, 1.0))

    # Horizontal UV span (use wider 99.0th percentile for multi-bulb awning strip)
    span_pct = 99.0 if spec.type == "awning_chase" else 99.4
    span_thresh = max(float(np.percentile(energy, span_pct)), max_e * 0.12)
    span_mask = (energy >= span_thresh) & non_road
    if int(span_mask.sum()) < 20:
        span_mask = fixture_mask
    _, span_xs = np.nonzero(span_mask)
    if len(span_xs) >= 5:
        p_lo, p_hi = (2.0, 98.0) if spec.type == "awning_chase" else (5.0, 95.0)
        u_min = float(np.clip((np.percentile(span_xs, p_lo) + 0.5) / w, 0.0, 1.0))
        u_max = float(np.clip((np.percentile(span_xs, p_hi) + 0.5) / w, 0.0, 1.0))
    else:
        u_min = max(0.0, u_c - 0.03)
        u_max = min(1.0, u_c + 0.03)
    if u_max - u_min < 0.02:
        mid = 0.5 * (u_min + u_max)
        u_min = max(0.0, mid - 0.01)
        u_max = min(1.0, mid + 0.01)

    # Sample fixture depth robustly (nearer 75th percentile of bright pixels near centroid
    # so streetlamps mounted against sky do not sample far sky depth)
    radius = max(5, int(round(0.018 * max(w, h))))
    y0, y1 = max(0, int(round(cy)) - radius), min(h, int(round(cy)) + radius + 1)
    x0, x1 = max(0, int(round(cx)) - radius), min(w, int(round(cx)) + radius + 1)
    patch_e = energy[y0:y1, x0:x1]
    patch_d = d_norm[y0:y1, x0:x1]
    bright_patch = patch_e >= float(np.percentile(patch_e, 75.0))
    if np.any(bright_patch):
        d_sample = float(np.percentile(patch_d[bright_patch], 75.0))
    else:
        d_sample = float(np.median(patch_d))
    # Avoid placing an active lamp at infinity sky depth
    d_sample = float(np.clip(d_sample, 0.06, 0.995))

    z_m = float(depth_to_metric_z(d_sample, near_m, far_m, depth_gamma))
    # Suspended overhead garlands spanning open sky should sit at their real foreground depth
    if spec.type == "awning_chase" and z_m > 28.0:
        z_m = 11.5
    # Foreground cobra streetlamp stands ~18m out on right curb
    if spec.id == "cobra_lamp" and z_m > 24.0:
        z_m = 19.0
    pos_3d = unproject_uv_to_3d(u_c, v_c, z_m, w, h, focal_length_mm, sensor_width_mm)

    # Dominant light hue from bright unclipped halo (96.0th .. 99.7th percentile)
    p96 = float(np.percentile(energy, 96.0))
    p997 = float(np.percentile(energy, 99.7))
    halo_mask = (energy >= max(p96, 0.01)) & (energy <= max(p997, p96 + 1e-4))
    if int(halo_mask.sum()) < 40:
        halo_mask = fixture_mask

    sum_rgb = np.sum(layer_lin[halo_mask], axis=0).astype(np.float32)
    max_ch = float(np.max(sum_rgb))
    if max_ch > 1e-5:
        measured_lin = sum_rgb / max_ch
        measured_srgb = linear_to_srgb(measured_lin)
        # Blend 75% measured + 25% fallback for rich, noise-resilient UI swatches
        blended_srgb = np.clip(0.75 * measured_srgb + 0.25 * fallback_rgb, 0.0, 1.0)
        blended_srgb = blended_srgb / max(float(np.max(blended_srgb)), 1e-4)
    else:
        blended_srgb = fallback_rgb.copy()

    color_lin = srgb_to_linear(blended_srgb)
    color_lin = color_lin / max(float(np.linalg.norm(color_lin)), 1e-5)

    return {
        "uv": [u_c, v_c],
        "uv_span": [u_min, u_max],
        "depth_m": z_m,
        "pos_3d": pos_3d,
        "color_rgb": [float(blended_srgb[0]), float(blended_srgb[1]), float(blended_srgb[2])],
        "color_hex": rgb01_to_hex(blended_srgb),
        "color_lin": color_lin,
        "total_energy": float(np.mean(energy)),
    }


def redistribute_ambient_wash(
    p_lin: np.ndarray,
    all_off_lin: np.ndarray,
    l_stack: np.ndarray,
    light_meta: list[dict[str, Any]],
    pos_grid_3d: np.ndarray,
    sky_mask: np.ndarray | None = None,
    wet_road_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    "The Tricky Part": Redistribute ambient bounce & broad wet-road wash present in
    (P - sum_i L_i) - all_off across the 7 light layers via inverse-square 3D
    proximity weighted by each light's broad reach and chromatic affinity.
    Excludes sky pixels so night sky stays intact, and caps sum_i L_i <= P_lin.
    """
    h, w = p_lin.shape[:2]
    n_lights = l_stack.shape[0]

    sum_before = np.sum(l_stack, axis=0)
    non_sky = (1.0 - sky_mask)[..., None] if sky_mask is not None else 1.0
    residual_before = np.maximum((p_lin - sum_before) - all_off_lin, 0.0) * non_sky
    mean_res_before = float(np.mean(residual_before))

    sigma_wash = max(w, h) * 0.035
    if max(w, h) >= 1024:
        hw, hh = w // 2, h // 2
        res_half = cv2.resize(residual_before, (hw, hh), interpolation=cv2.INTER_AREA)
        res_lf_half = cv2.GaussianBlur(
            res_half, (0, 0), sigmaX=sigma_wash * 0.5, borderType=cv2.BORDER_REPLICATE
        )
        residual_lf = cv2.resize(res_lf_half, (w, h), interpolation=cv2.INTER_CUBIC)
        residual_lf = np.maximum(residual_lf, 0.0).astype(np.float32)
    else:
        residual_lf = cv2.GaussianBlur(
            residual_before, (0, 0), sigmaX=sigma_wash, borderType=cv2.BORDER_REPLICATE
        )
        residual_lf = np.maximum(residual_lf, 0.0).astype(np.float32)

    # Blend gently smoothed direct residual (handles wet-asphalt specular reflections that
    # single-light edits only partially dimmed, e.g. broad cobra streetlamp reflections)
    residual_mid = cv2.GaussianBlur(
        residual_before, (0, 0), sigmaX=2.2, borderType=cv2.BORDER_REPLICATE
    )
    if wet_road_mask is not None:
        detail_blend = (0.55 + 0.40 * wet_road_mask)[..., None]
    else:
        detail_blend = 0.65
    residual_total = np.maximum(
        (1.0 - detail_blend) * residual_lf + detail_blend * residual_mid, 0.0
    ).astype(np.float32) * non_sky

    res_norm = np.maximum(np.linalg.norm(residual_total, axis=-1, keepdims=True), 1e-6)
    res_dir = residual_total / res_norm

    energies = np.array([max(m["total_energy"], 1e-6) for m in light_meta], dtype=np.float32)
    med_energy = float(np.median(energies))
    reach_factors = np.clip(energies / max(med_energy, 1e-6), 0.6, 1.8)
    # Give primary overhead sodium streetlamp stronger broad street-wash reach
    for i, spec in enumerate(LIGHT_SPECS):
        if spec.type == "sodium":
            reach_factors[i] *= 2.8
        elif spec.type == "awning_chase":
            reach_factors[i] *= 1.35

    weights = np.empty((n_lights, h, w), dtype=np.float32)
    for i in range(n_lights):
        pos_i = np.array(light_meta[i]["pos_3d"], dtype=np.float32)[None, None, :]
        diff = pos_grid_3d - pos_i
        dist2 = np.sum(diff * diff, axis=-1)
        inv_sq = 1.0 / (dist2 + 3.0)

        c_lin = light_meta[i]["color_lin"].astype(np.float32)[None, None, :]
        cos_sim = np.clip(np.sum(res_dir * c_lin, axis=-1), 0.0, 1.0)
        color_boost = 0.65 + 0.35 * cos_sim

        weights[i] = inv_sq * float(reach_factors[i]) * color_boost

    weight_sum = np.maximum(np.sum(weights, axis=0, keepdims=True), 1e-8)
    weights /= weight_sum

    l_out = l_stack + weights[..., None] * residual_total[None, ...]

    # Cap proportionally where sum_i L_i exceeds P_lin so P_lin - sum(L_i) >= 0 everywhere
    sum_after_uncapped = np.sum(l_out, axis=0)
    cap_scale = np.minimum(1.0, p_lin / np.maximum(sum_after_uncapped, 1e-7))
    l_out = np.maximum(l_out * cap_scale[None, ...], 0.0).astype(np.float32)

    sum_after = np.sum(l_out, axis=0)
    residual_after = np.maximum((p_lin - sum_after) - all_off_lin, 0.0) * non_sky
    mean_res_after = float(np.mean(residual_after))

    print(
        f"  [wash] residual mean: {mean_res_before:.5f} -> {mean_res_after:.5f} "
        f"(sigma={sigma_wash:.1f}px)"
    )
    return l_out, mean_res_before, mean_res_after


# ---------------------------------------------------------------------------
# Step 7: Contact Sheet Generation
# ---------------------------------------------------------------------------


def _load_label_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_contact_sheet(
    out_path: Path,
    base_rgb: np.ndarray,
    all_off_srgb: np.ndarray,
    p_lin: np.ndarray,
    all_off_lin: np.ndarray,
    albedo_rgb: np.ndarray,
    d_norm: np.ndarray,
    normals_rgb: np.ndarray,
    masks_rgb: np.ndarray,
    l_stack: np.ndarray,
    scales: list[float],
    light_meta: list[dict[str, Any]],
) -> None:
    """Create a 4x4 labeled visual diagnostic contact sheet."""
    h, w = base_rgb.shape[:2]
    tile_w = 480
    tile_h = max(180, int(round(tile_w * h / float(w))))
    cols, rows = 4, 4
    pad = 8
    header_h = 26

    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * tile_h + (rows + 1) * pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)
    font = _load_label_font(15)

    sum_l = np.sum(l_stack, axis=0)
    recon_all_off = linear_to_srgb(np.maximum(p_lin - sum_l, 0.0))
    residual_vis = np.clip(np.abs((p_lin - sum_l) - all_off_lin) * 3.0, 0.0, 1.0)
    residual_vis = linear_to_srgb(residual_vis)
    depth_rgb = np.repeat(d_norm[..., None], 3, axis=-1)

    tiles: list[tuple[str, np.ndarray]] = [
        ("00 Base Lit (P)", base_rgb),
        ("08 All Off (Aligned)", all_off_srgb),
        ("Recon All-Off (P - Sum L)", recon_all_off),
        ("Residual |Recon - AllOff| x3", residual_vis),
        ("09 Delit Albedo", albedo_rgb),
        ("10 Metric Depth (Near=Bright)", depth_rgb),
        ("11 Surface Normals", normals_rgb),
        ("Masks (R=Sky G=Wet B=Puddle)", masks_rgb),
    ]

    for i, spec in enumerate(LIGHT_SPECS):
        vis = np.sqrt(np.clip(l_stack[i] / max(scales[i], 1e-4), 0.0, 1.0))
        tiles.append((f"L{i}: {spec.name} (s={scales[i]:.3f})", vis))

    # Tile 16: Overlay of detected 2D centroids & awning UV span on dimmed base
    overlay = (base_rgb * 0.48).copy()
    tiles.append(("Detected Light Positions & Spans", overlay))

    for idx, (title, img01) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + pad)

        u8 = np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)
        tile_im = Image.fromarray(u8, mode="RGB").resize(
            (tile_w, tile_h), Image.Resampling.LANCZOS
        )

        # Draw light positions overlay directly on tile 16
        if idx == 15:
            tdraw = ImageDraw.Draw(tile_im)
            for i, spec in enumerate(LIGHT_SPECS):
                meta = light_meta[i]
                u, v = meta["uv"]
                px = int(round(u * (tile_w - 1)))
                py = int(round(v * (tile_h - 1)))
                col = tuple(int(round(ch * 255)) for ch in meta["color_rgb"])

                if spec.type == "awning_chase":
                    u_min, u_max = meta["uv_span"]
                    sx0 = int(round(u_min * (tile_w - 1)))
                    sx1 = int(round(u_max * (tile_w - 1)))
                    tdraw.line([(sx0, py), (sx1, py)], fill=col, width=3)

                rad = 8
                tdraw.ellipse(
                    [(px - rad, py - rad), (px + rad, py + rad)],
                    outline=col,
                    width=2,
                )
                tdraw.ellipse(
                    [(px - 2, py - 2), (px + 2, py + 2)],
                    fill=col,
                )
                tdraw.text((px + 10, py - 8), f"L{i}", fill=(255, 255, 255), font=font)

        sheet.paste(tile_im, (x0, y0))
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + header_h)], fill=(10, 12, 18))
        draw.text((x0 + 8, y0 + 5), title, fill=(235, 240, 248), font=font)

    sheet.save(out_path, format="PNG", compress_level=6)
    print(f"  [sheet] Saved diagnostic contact sheet -> {out_path}")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Scenario Nano Banana 3 light-splitting and WebGL2/Blender asset prep."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "assets" / "raw",
        help="Directory containing 00_base_lit.png .. 11_normals.png",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=project_root / "assets" / "processed",
        help="Output directory for WebGL2 & Blender passes and scene_config.json",
    )
    parser.add_argument("--focal-length-mm", type=float, default=35.0)
    parser.add_argument("--sensor-width-mm", type=float, default=36.0)
    parser.add_argument("--camera-height-m", type=float, default=1.6)
    parser.add_argument("--near-m", type=float, default=1.5)
    parser.add_argument("--far-m", type=float, default=55.0)
    parser.add_argument("--depth-gamma", type=float, default=1.45)
    parser.add_argument("--reinhard-k", type=float, default=0.97)
    parser.add_argument(
        "--skip-contact-sheet",
        action="store_true",
        help="Skip rendering contact_sheet.png",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir: Path = args.raw_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== North End Relight :: Light-Splitting & Perception-Prep Pipeline ===")
    print(f"Raw directory : {raw_dir}")
    print(f"Out directory : {out_dir}")

    # ------------------------------------------------------------------
    # Load base image & determine canonical resolution
    # ------------------------------------------------------------------
    base_path = raw_dir / BASE_FILE
    base_rgb = load_rgb_image(base_path)
    h, w = base_rgb.shape[:2]
    target_wh = (w, h)
    print(f"Base resolution: {w} x {h}")

    # Load all remaining raw passes (auto-resizing to match base_rgb if needed)
    print("\n[1/7] Loading raw passes...")
    raw_light_edits: list[np.ndarray] = [
        load_rgb_image(raw_dir / spec.filename, target_wh) for spec in LIGHT_SPECS
    ]
    raw_all_off = load_rgb_image(raw_dir / ALL_OFF_FILE, target_wh)
    raw_albedo = load_rgb_image(raw_dir / ALBEDO_FILE, target_wh)
    raw_depth = load_depth_raw(raw_dir / DEPTH_FILE, target_wh)
    raw_normals = load_rgb_image(raw_dir / NORMALS_FILE, target_wh)

    # ------------------------------------------------------------------
    # Step 1: Multi-Scale ECC Affine Alignment
    # ------------------------------------------------------------------
    print("\n[2/7] ECC Affine Alignment (sub-pixel lock to 00_base_lit.png)...")
    base_sobel = compute_sobel_magnitude(base_rgb, blur_sigma=1.5)
    alignment_diag: dict[str, Any] = {}

    aligned_edits: list[np.ndarray] = []
    for spec, edit_rgb in zip(LIGHT_SPECS, raw_light_edits):
        aligned, info = align_pass_ecc(
            spec.filename,
            base_rgb,
            base_sobel,
            edit_rgb,
            mode="intensity",
            interp=cv2.INTER_LANCZOS4,
            mask_light_drop=True,
        )
        aligned_edits.append(aligned)
        alignment_diag[spec.filename] = info

    aligned_all_off, info = align_pass_ecc(
        ALL_OFF_FILE, base_rgb, base_sobel, raw_all_off, mode="intensity", interp=cv2.INTER_LANCZOS4
    )
    alignment_diag[ALL_OFF_FILE] = info

    aligned_albedo, info = align_pass_ecc(
        ALBEDO_FILE, base_rgb, base_sobel, raw_albedo, mode="sobel", interp=cv2.INTER_LANCZOS4
    )
    alignment_diag[ALBEDO_FILE] = info

    has_blender_geom = (raw_dir / GEOM_MASKS_FILE).exists()

    if has_blender_geom:
        print("  [geometry] Detected Blender-calibrated 12_geom_masks.png — preserving exact metric depth & normals without ECC warp/stretch")
        aligned_depth = raw_depth
        aligned_normals = raw_normals
        alignment_diag[DEPTH_FILE] = {"method": "blender_calibrated_exact", "dx": 0.0, "dy": 0.0, "cc": 1.0}
        alignment_diag[NORMALS_FILE] = {"method": "blender_calibrated_exact", "dx": 0.0, "dy": 0.0, "cc": 1.0}
    else:
        aligned_depth, info = align_pass_ecc(
            DEPTH_FILE, base_rgb, base_sobel, raw_depth, mode="sobel", interp=cv2.INTER_LINEAR
        )
        alignment_diag[DEPTH_FILE] = info

        aligned_normals, info = align_pass_ecc(
            NORMALS_FILE, base_rgb, base_sobel, raw_normals, mode="sobel", interp=cv2.INTER_LINEAR
        )
        alignment_diag[NORMALS_FILE] = info

    # ------------------------------------------------------------------
    # Step 2 & 3: Linear Space + Global Darkening Compensation
    # ------------------------------------------------------------------
    print("\n[3/7] Linearization (IEC 61966-2-1) & Global Darkening Compensation...")
    p_lin = srgb_to_linear(base_rgb)
    all_off_lin_raw = srgb_to_linear(aligned_all_off)

    e_corr_list: list[np.ndarray] = []
    gain_diag: dict[str, list[float]] = {}
    for spec, edit_srgb in zip(LIGHT_SPECS, aligned_edits):
        e_lin = srgb_to_linear(edit_srgb)
        e_corr, mean_g = compensate_global_darkening(p_lin, e_lin, spec.filename)
        e_corr_list.append(e_corr)
        gain_diag[spec.filename] = mean_g

    # ------------------------------------------------------------------
    # Step 4: Raw Linear Difference & Per-Pixel Median Noise Subtraction
    # ------------------------------------------------------------------
    print("\n[4/7] Extracting Linear Light Layers & Subtracting Median Bias...")
    l_stack_raw, median_bias = extract_clean_light_layers(p_lin, e_corr_list)
    print(
        f"  [median] bias abs-mean={float(np.mean(np.abs(median_bias))):.5f}  "
        f"p95={float(np.percentile(np.abs(median_bias), 95.0)):.5f}"
    )

    # ------------------------------------------------------------------
    # Step 5: Depth, Normals & Semantic Masks
    # ------------------------------------------------------------------
    print("\n[5/7] Processing Metric Depth, Camera-Space Normals & Masks...")
    if has_blender_geom:
        d_norm = np.clip(aligned_depth.astype(np.float32), 0.0, 1.0)
        depth_inverted = False
        normals_unit = process_normal_map(aligned_normals)
        normals_rgb = np.clip(normals_unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        geom_masks = load_rgb_image(raw_dir / GEOM_MASKS_FILE, target_wh)
        sky_mask = np.clip(cv2.GaussianBlur(geom_masks[..., 0], (0, 0), sigmaX=1.8), 0.0, 1.0).astype(np.float32)
        wet_road_mask = np.clip(cv2.GaussianBlur(geom_masks[..., 1], (0, 0), sigmaX=2.2), 0.0, 1.0).astype(np.float32)
        puddle_mask = np.clip(cv2.GaussianBlur(geom_masks[..., 2], (0, 0), sigmaX=2.5), 0.0, 1.0).astype(np.float32)
        print(
            f"  [masks] Blender exact geometry masks: sky={100.0 * sky_mask.mean():.1f}%  "
            f"wet_road={100.0 * wet_road_mask.mean():.1f}%  puddle={100.0 * puddle_mask.mean():.1f}%"
        )
    else:
        d_norm, depth_inverted = process_depth_map(aligned_depth)
        normals_unit = process_normal_map(aligned_normals)
        normals_rgb = np.clip(normals_unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        sky_mask, wet_road_mask, puddle_mask = build_scene_masks(base_rgb, d_norm, normals_unit)

    # ------------------------------------------------------------------
    # Step 6: 3D Light Positions & All-Off Ambient Wash Redistribution
    # ------------------------------------------------------------------
    print("\n[6/7] Unprojecting 3D Light Positions & Redistributing Ambient Wash...")
    all_off_lin, all_off_gain = align_all_off_baseline(p_lin, all_off_lin_raw, sky_mask)
    gain_diag[ALL_OFF_FILE] = all_off_gain

    light_meta: list[dict[str, Any]] = []
    for i, spec in enumerate(LIGHT_SPECS):
        meta = analyze_light_layer(
            spec=spec,
            layer_lin=l_stack_raw[i],
            d_norm=d_norm,
            wet_road_mask=wet_road_mask,
            near_m=args.near_m,
            far_m=args.far_m,
            depth_gamma=args.depth_gamma,
            focal_length_mm=args.focal_length_mm,
            sensor_width_mm=args.sensor_width_mm,
        )
        light_meta.append(meta)
        u_c, v_c = meta["uv"]
        p3 = meta["pos_3d"]
        print(
            f"  [L{i}] {spec.id:<16s} uv=({u_c:.3f},{v_c:.3f}) "
            f"span=[{meta['uv_span'][0]:.3f},{meta['uv_span'][1]:.3f}] "
            f"pos3d=({p3[0]:+5.2f},{p3[1]:+5.2f},{p3[2]:+6.2f})m color={meta['color_hex']}"
        )

    pos_grid_3d = build_3d_position_grid(
        d_norm=d_norm,
        near_m=args.near_m,
        far_m=args.far_m,
        depth_gamma=args.depth_gamma,
        focal_length_mm=args.focal_length_mm,
        sensor_width_mm=args.sensor_width_mm,
    )

    l_stack, res_before, res_after = redistribute_ambient_wash(
        p_lin=p_lin,
        all_off_lin=all_off_lin,
        l_stack=l_stack_raw,
        light_meta=light_meta,
        pos_grid_3d=pos_grid_3d,
        sky_mask=sky_mask,
        wet_road_mask=wet_road_mask,
    )

    # Preserve clean cool overcast night sky: suppress low-energy edit color-shift
    # leakage on open sky pixels while keeping foreground garland bulbs intact.
    for i, spec in enumerate(LIGHT_SPECS):
        e_i = np.sum(l_stack[i], axis=-1)
        if spec.type == "awning_chase":
            garland_keep = smoothstep(0.08, 0.22, e_i)
            sky_suppress = 1.0 - sky_mask * (1.0 - garland_keep)
        else:
            sky_suppress = 1.0 - sky_mask
        l_stack[i] = (l_stack[i] * sky_suppress[..., None]).astype(np.float32)

    # ------------------------------------------------------------------
    # Step 7: Export WebGL2 & Blender Assets
    # ------------------------------------------------------------------
    print("\n[7/7] Exporting WebGL2 & Blender Assets...")

    # 1. Verbatim base.png (guarantees 0/255 error when all k_i = 1.0)
    shutil.copy2(base_path, out_dir / "base.png")

    # 2. Aligned albedo & baseline-matched all_off
    save_rgb_png(out_dir / "albedo.png", aligned_albedo)
    all_off_srgb = linear_to_srgb(all_off_lin)
    save_rgb_png(out_dir / "all_off.png", all_off_srgb)

    # 3. Depth 16-bit RG + sky mask in B, and 8-bit grayscale for Blender
    d16 = np.round(np.clip(d_norm, 0.0, 1.0) * 65535.0).astype(np.uint16)
    sky_u8 = np.clip(np.round(sky_mask * 255.0), 0, 255).astype(np.uint8)
    depth_16rg = np.stack(
        [(d16 >> 8).astype(np.uint8), (d16 & 0xFF).astype(np.uint8), sky_u8],
        axis=-1,
    )
    save_rgb_u8_png(out_dir / "depth_16rg.png", depth_16rg)
    save_gray_png(out_dir / "depth_gray.png", d_norm)

    # 4. Unit camera-space normals & semantic masks
    save_rgb_png(out_dir / "normals.png", normals_rgb)
    masks_rgb = np.stack([sky_mask, wet_road_mask, puddle_mask], axis=-1)
    save_rgb_png(out_dir / "masks.png", masks_rgb)

    # 5. Sqrt-encoded linear light layers + 1/4-res wide-blur glow layers
    bw, bh = max(1, w // 4), max(1, h // 4)
    linear_scales: list[float] = []
    lights_json: list[dict[str, Any]] = []

    for i, spec in enumerate(LIGHT_SPECS):
        layer_i = l_stack[i]
        scale = float(max(float(np.max(layer_i)), 1e-4))
        linear_scales.append(scale)

        layer_file = f"light_{i}.png"
        blur_file = f"light_{i}_blur.png"

        enc = np.sqrt(np.clip(layer_i / scale, 0.0, 1.0))
        save_rgb_png(out_dir / layer_file, enc)

        layer_quarter = cv2.resize(layer_i, (bw, bh), interpolation=cv2.INTER_AREA)
        layer_blur = cv2.GaussianBlur(
            layer_quarter, (0, 0), sigmaX=16.0, borderType=cv2.BORDER_REPLICATE
        )
        enc_blur = np.sqrt(np.clip(layer_blur / scale, 0.0, 1.0))
        save_rgb_png(out_dir / blur_file, enc_blur)

        meta = light_meta[i]
        lights_json.append(
            {
                "id": spec.id,
                "index": spec.index,
                "name": spec.name,
                "type": spec.type,
                "color_hex": meta["color_hex"],
                "color_rgb": [round(c, 5) for c in meta["color_rgb"]],
                "uv": [round(meta["uv"][0], 5), round(meta["uv"][1], 5)],
                "uv_span": [round(meta["uv_span"][0], 5), round(meta["uv_span"][1], 5)],
                "depth_m": round(meta["depth_m"], 4),
                "pos_3d": [round(v, 4) for v in meta["pos_3d"]],
                "layer_file": layer_file,
                "blur_file": blur_file,
                "linear_scale": round(scale, 6),
                "default_k": 1.0,
            }
        )
        print(f"  [export] {layer_file:<12s} + {blur_file:<17s} linear_scale={scale:.5f}")

    # 6. scene_config.json
    aspect = w / float(h)
    tan_half_fov_x = args.sensor_width_mm / (2.0 * args.focal_length_mm)
    tan_half_fov_y = tan_half_fov_x / aspect
    fov_x_deg = float(math.degrees(2.0 * math.atan(tan_half_fov_x)))
    fov_y_deg = float(math.degrees(2.0 * math.atan(tan_half_fov_y)))

    scene_config: dict[str, Any] = {
        "version": 1,
        "title": "12 North Margin St — Live Relight",
        "subtitle": "North End, Boston · Nano Banana 3 + WebGL2 + Blender 5.3",
        "width": w,
        "height": h,
        "reinhard_k": args.reinhard_k,
        "assets": {
            "base": "base.png",
            "albedo": "albedo.png",
            "all_off": "all_off.png",
            "depth_16rg": "depth_16rg.png",
            "depth_gray": "depth_gray.png",
            "normals": "normals.png",
            "masks": "masks.png",
        },
        "camera": {
            "focal_length_mm": args.focal_length_mm,
            "sensor_width_mm": args.sensor_width_mm,
            "fov_x_deg": round(fov_x_deg, 4),
            "fov_y_deg": round(fov_y_deg, 4),
            "height_m": args.camera_height_m,
            "near_m": args.near_m,
            "far_m": args.far_m,
            "depth_gamma": args.depth_gamma,
            "reinhard_k": args.reinhard_k,
            "coordinate_system": "opengl_camera_space (+X right, +Y up, -Z forward; camera at origin)",
            "depth_formula": "z_m = near_m + pow(1.0 - d_norm, depth_gamma) * (far_m - near_m)",
            "depth_16rg_decode": "d_norm = (R * 256.0 + G) / 257.0",
        },
        "lights": lights_json,
        "diagnostics": {
            "depth_auto_inverted": depth_inverted,
            "residual_mean_before_wash": round(res_before, 6),
            "residual_mean_after_wash": round(res_after, 6),
            "alignment": alignment_diag,
            "darkening_gain_rgb": gain_diag,
        },
    }

    config_path = out_dir / "scene_config.json"
    config_path.write_text(
        json.dumps(scene_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"  [export] Saved scene metadata -> {config_path}")

    # 7. Diagnostic Contact Sheet
    if not args.skip_contact_sheet:
        build_contact_sheet(
            out_path=out_dir / "contact_sheet.png",
            base_rgb=base_rgb,
            all_off_srgb=all_off_srgb,
            p_lin=p_lin,
            all_off_lin=all_off_lin,
            albedo_rgb=aligned_albedo,
            d_norm=d_norm,
            normals_rgb=normals_rgb,
            masks_rgb=masks_rgb,
            l_stack=l_stack,
            scales=linear_scales,
            light_meta=light_meta,
        )

    print("\nPipeline complete! All WebGL2 & Blender passes are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
