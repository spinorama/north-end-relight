#!/usr/bin/env python3
"""
Nano Banana 3 End-to-End Light-Splitting & Perception-Pass Generator.

Uses the official `google-genai` SDK (`MODEL_ID = "gemini-nano-banana-3"`) to:
  1. Generate (or ingest via --base-image) a night street hero photo (`00_base_lit.png`).
  2. Run 7 single-light-off edits + all-off + delit albedo + metric depth +
     camera-space surface normals in parallel via `ThreadPoolExecutor`.
  3. Invoke `prepare_passes.py` to ECC-align, split linear light layers,
     redistribute low-frequency ambient wash, and export WebGL2 + Blender assets.

Quick Start:
  pip install google-genai pillow numpy opencv-python-headless scipy
  set GEMINI_API_KEY=your_api_key_here
  python scripts/nano_banana3_api.py

Reuse on Any Street:
  python scripts/nano_banana3_api.py --dump-default-spec > my_street.json
  # Edit my_street.json with your street prompt & 7 light descriptions, then:
  python scripts/nano_banana3_api.py --scene-spec my_street.json --raw-dir assets/raw_custom --out-dir assets/processed_custom
  # Or relight an existing photograph directly:
  python scripts/nano_banana3_api.py --base-image my_photo.png --scene-spec my_street.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


# Official Nano Banana 3 model identifier for the google-genai SDK
MODEL_ID = "gemini-nano-banana-3"

GEOMETRY_LOCK_CLAUSE = (
    "CRITICAL CONSTRAINT: Maintain exact 100% pixel-for-pixel camera lock, perspective, "
    "framing, lens focal length, architecture, brick mortar, cobblestones, chairs, tables, "
    "curbs, parked details, and silhouettes identical to the reference image. "
    "Do not move, crop, zoom, or redraw any objects."
)


@dataclass(frozen=True)
class EditPassSpec:
    filename: str
    label: str
    prompt: str


# Default Boston North End (Hanover St / Prince St) scene specification
DEFAULT_SCENE_SPEC: dict[str, Any] = {
    "scene_name": "Boston North End — Rain-Slicked Evening",
    "aspect_ratio": "16:9",
    "hero_prompt": (
        "Photorealistic 35mm night street photograph looking down a charming narrow historic "
        "Boston North End brick street (Hanover Street / Prince Street) just after evening rain, "
        "eye-level 1.6m camera height, damp dark cobblestones and brick sidewalks reflecting "
        "warm lights, dark night sky above classic 4-story red-brick brownstones and iron fire escapes. "
        "Exactly seven distinct, well-separated practical light sources: "
        "(1) warm glowing interior of a corner Italian caffè pastry shop on the left with large glass windows, "
        "(2) a curved row of warm glowing Edison bulbs mounted beneath the striped caffè awning, "
        "(3) a warm lit upstairs apartment window on the second floor above the caffè, "
        "(4) a vivid crimson-red vertical neon sign ('CAFFÈ' / 'PIZZA') mounted on the mid-left brick facade, "
        "(5) a vibrant emerald-green neon sign mounted across on the right-hand brick trattoria storefront, "
        "(6) a classic cast-iron Boston gas-style near streetlamp on the right foreground casting amber sodium light, "
        "(7) distant amber streetlamps receding down the narrow cobblestone street toward the vanishing point. "
        "No people or moving cars, crisp architectural photography, rich dynamic range, natural lens bokeh, "
        "no watermarks or text borders."
    ),
    "passes": [
        {
            "filename": "01_off_caffe_interior.png",
            "label": "Off: Caffè Interior",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the interior lights inside the ground-floor Italian caffè shop on the left. "
                "Its storefront windows become dark unlit glass, and remove ONLY the warm light spill and "
                "wet-cobblestone reflections cast by the caffè interior onto the sidewalk and street. "
                "Keep all other 6 light sources (the awning Edison bulbs, the upstairs apartment window, "
                "the red neon sign, the green neon sign, the near foreground streetlamp, and the distant "
                "streetlamps) completely ON at the exact same brightness and color, and keep overall exposure unchanged."
            ),
        },
        {
            "filename": "02_off_awning_bulbs.png",
            "label": "Off: Awning Bulbs",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the row of warm Edison string/awning bulbs beneath the caffè awning. "
                "The bulb filaments go dark and remove ONLY the warm downward illumination and glossy "
                "reflections those awning bulbs cast on the awning underside, storefront trim, sidewalk, and road. "
                "Keep the caffè interior, upstairs window, red neon, green neon, near streetlamp, and distant "
                "streetlamps completely ON at identical brightness and overall frame exposure."
            ),
        },
        {
            "filename": "03_off_upstairs_window.png",
            "label": "Off: Upstairs Window",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the lit upstairs apartment window above the caffè. The window glass becomes "
                "dark and unlit, and remove ONLY the warm light glow it casts onto the window sill, brick "
                "frame, fire escape, and awning top. Keep all other 6 light sources completely ON at identical "
                "brightness and keep overall exposure unchanged."
            ),
        },
        {
            "filename": "04_off_red_neon.png",
            "label": "Off: Red Neon Sign",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the glowing red neon sign on the left brick facade. Its glass tubes become "
                "dark unlit tubing, and remove ONLY the crimson-red light spill on the surrounding bricks, "
                "windows, fire escape, and the red reflections on the wet cobblestones below. "
                "Keep all other 6 light sources completely ON at identical brightness and exposure."
            ),
        },
        {
            "filename": "05_off_green_neon.png",
            "label": "Off: Green Neon Sign",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the glowing emerald-green neon sign on the right-hand brick facade. Its neon "
                "tubes go dark and unlit, and remove ONLY the green light spill on the neighboring brick wall, "
                "storefront, sidewalk, and green reflections on the wet street. "
                "Keep all other 6 light sources completely ON at identical brightness and exposure."
            ),
        },
        {
            "filename": "06_off_near_lamp.png",
            "label": "Off: Near Streetlamp",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the near foreground cast-iron streetlamp. Its lantern globe becomes dark unlit "
                "glass, and remove ONLY its warm amber sodium illumination and wet-cobblestone specular pool "
                "in the foreground street, sidewalk, and adjacent brick facade. "
                "Keep the caffè interior, awning bulbs, upstairs window, red neon, green neon, and distant "
                "streetlamps completely ON at identical brightness and overall exposure."
            ),
        },
        {
            "filename": "07_off_distant_lamps.png",
            "label": "Off: Distant Streetlamps",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ONLY the distant streetlamps receding down the far end of the street toward the "
                "vanishing point. Their globes go dark, and remove ONLY their distant amber glow, haze, "
                "and far-street wet-road reflections. Keep the near foreground streetlamp, caffè interior, "
                "awning bulbs, upstairs window, red neon, and green neon completely ON at identical exposure."
            ),
        },
        {
            "filename": "08_all_off.png",
            "label": "All Artificial Lights Off",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Turn OFF ALL artificial practical lights in the entire street simultaneously: the caffè "
                "interior, all awning bulbs, the upstairs apartment window, the red neon sign, the green neon "
                "sign, the near foreground streetlamp, and every distant streetlamp. Leave only faint, "
                "consistent deep blue-gray moonlight / ambient night sky illumination so dark architectural "
                "silhouettes, damp cobblestones, and sky remain naturally visible without any artificial glow."
            ),
        },
        {
            "filename": "09_albedo.png",
            "label": "Delit Diffuse Albedo",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Convert this photograph into a completely flat, shadowless, delit diffuse albedo texture map "
                "(intrinsic base color / reflectance pass). Remove ALL directional lighting, colored light spill "
                "(red/green neon tint, warm tungsten/sodium glow), specular reflections on wet cobblestones, "
                "bloom, lens glow, and cast shadows. Show only the true neutral matte material base colors of "
                "the red bricks, mortar, painted awnings, dark gray granite cobblestones, glass, ironwork, and signs "
                "under uniform shadowless neutral white illumination."
            ),
        },
        {
            "filename": "10_depth.png",
            "label": "Metric Depth Map",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Generate an accurate, smooth, dense grayscale metric depth map of this exact scene. "
                "NEAR objects (foreground cobblestones, near curb, foreground lamp post) are BRIGHT WHITE; "
                "mid-ground building facades and awnings transition smoothly through medium gray; "
                "far receding street facades become dark gray; and the open sky at infinity is PURE BLACK (#000000). "
                "Strict monochrome grayscale only, zero textures, zero brick surface noise, smooth continuous "
                "depth gradients along walls and road, crisp depth discontinuities at building and lamp edges."
            ),
        },
        {
            "filename": "11_normals.png",
            "label": "Camera-Space Surface Normals",
            "prompt": (
                f"{GEOMETRY_LOCK_CLAUSE} "
                "Generate an accurate OpenGL camera-space RGB surface normal map of this exact scene. "
                "Color encoding: R = X (+1 right is bright red, -1 left is dark), "
                "G = Y (+1 upward-facing road/sidewalk/window sills are bright green/cyan-green), "
                "B = Z (+1 surfaces facing directly toward the camera are bright blue/lavender RGB(128,128,255)). "
                "The horizontal wet cobblestone road and sidewalks must clearly encode upward (+Y) normals; "
                "left-side building facades face right (+X, pinkish-violet); right-side facades face left (-X, "
                "cyan-blue). Clean smooth geometry normals with subtle brick/cobble relief and sharp architectural corners."
            ),
        },
    ],
}


# ---------------------------------------------------------------------------
# Google GenAI SDK Helpers
# ---------------------------------------------------------------------------


def create_genai_client(api_key: str) -> tuple[Any, Any]:
    """Import google-genai lazily and construct an authenticated Client."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "The official Google GenAI SDK is not installed.\n"
            "Install it with: pip install google-genai"
        ) from exc

    return genai.Client(api_key=api_key), types


def build_image_config(types_mod: Any, aspect_ratio: str | None) -> Any:
    """Build GenerateContentConfig requesting IMAGE output with optional aspect ratio."""
    kwargs: dict[str, Any] = {"response_modalities": ["IMAGE"]}
    if aspect_ratio and hasattr(types_mod, "ImageConfig"):
        kwargs["image_config"] = types_mod.ImageConfig(aspect_ratio=aspect_ratio)
    return types_mod.GenerateContentConfig(**kwargs)


def extract_pil_image_from_response(response: Any) -> Image.Image:
    """Extract the first returned PIL Image from a google-genai GenerateContentResponse."""
    parts: list[Any] = []
    if getattr(response, "parts", None):
        parts = list(response.parts)
    elif getattr(response, "candidates", None):
        for cand in response.candidates:
            content = getattr(cand, "content", None)
            if content and getattr(content, "parts", None):
                parts.extend(content.parts)

    text_notes: list[str] = []
    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline is not None and getattr(inline, "data", None):
            data = inline.data
            if isinstance(data, (bytes, bytearray)):
                with Image.open(io.BytesIO(data)) as im:
                    return im.convert("RGB")
        if hasattr(part, "as_image"):
            try:
                img = part.as_image()
                if img is not None:
                    # Handle either PIL.Image or google.genai.types.Image wrapper
                    if isinstance(img, Image.Image):
                        return img.convert("RGB")
                    raw_bytes = getattr(img, "image_bytes", None)
                    if raw_bytes:
                        with Image.open(io.BytesIO(raw_bytes)) as im:
                            return im.convert("RGB")
            except Exception:
                pass
        text_val = getattr(part, "text", None)
        if text_val:
            text_notes.append(text_val.strip())

    detail = f" Model text: {' | '.join(text_notes)}" if text_notes else ""
    raise RuntimeError(f"No image returned in Nano Banana 3 response.{detail}")


def generate_image_with_retries(
    client: Any,
    types_mod: Any,
    model_id: str,
    contents: list[Any],
    aspect_ratio: str | None,
    max_retries: int,
    label: str,
) -> Image.Image:
    """Call models.generate_content with exponential backoff for transient API errors."""
    config = build_image_config(types_mod, aspect_ratio)
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=config,
            )
            return extract_pil_image_from_response(response)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_s = (2.0 ** (attempt - 1)) * 2.5 + random.uniform(0.2, 1.2)
            print(
                f"  [retry {attempt}/{max_retries}] {label}: {exc} — waiting {sleep_s:.1f}s..."
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Failed generating '{label}' after {max_retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Parallel Pass Execution
# ---------------------------------------------------------------------------


def run_single_edit_pass(
    client: Any,
    types_mod: Any,
    model_id: str,
    base_image_path: Path,
    pass_spec: EditPassSpec,
    out_path: Path,
    aspect_ratio: str | None,
    overwrite: bool,
    max_retries: int,
) -> tuple[str, str, float]:
    """Worker function for one derivative pass conditioned on 00_base_lit.png."""
    t0 = time.perf_counter()
    if out_path.exists() and not overwrite:
        return pass_spec.filename, "skipped (exists)", 0.0

    # Open an independent PIL copy per thread to avoid shared decoder state
    with Image.open(base_image_path) as base_im:
        ref_img = base_im.convert("RGB").copy()

    result_im = generate_image_with_retries(
        client=client,
        types_mod=types_mod,
        model_id=model_id,
        contents=[ref_img, pass_spec.prompt],
        aspect_ratio=aspect_ratio,
        max_retries=max_retries,
        label=pass_spec.filename,
    )
    result_im.save(out_path, format="PNG", compress_level=6)
    elapsed = time.perf_counter() - t0
    return pass_spec.filename, f"generated ({result_im.width}x{result_im.height})", elapsed


# ---------------------------------------------------------------------------
# CLI & Workflow Orchestration
# ---------------------------------------------------------------------------


def load_scene_spec(spec_path: Path | None) -> dict[str, Any]:
    if spec_path is None:
        return DEFAULT_SCENE_SPEC
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    if "passes" not in data or not isinstance(data["passes"], list):
        raise ValueError(f"Scene spec {spec_path} must contain a 'passes' list.")
    return data


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            f"Generate hero street photo + 11 relighting/perception passes via {MODEL_ID} "
            "and run prepare_passes.py."
        )
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("GEMINI_API_KEY", ""),
        help="Gemini API key (defaults to GEMINI_API_KEY environment variable).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("NANO_BANANA_MODEL", MODEL_ID),
        help=f"Model ID to call (default: {MODEL_ID}).",
    )
    parser.add_argument(
        "--scene-spec",
        type=Path,
        default=None,
        help="Optional JSON file overriding the default Boston North End hero & pass prompts.",
    )
    parser.add_argument(
        "--base-image",
        type=Path,
        default=None,
        help="Use an existing street photograph instead of generating 00_base_lit.png.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "assets" / "raw",
        help="Directory where raw 00..11 PNG passes are stored.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=project_root / "assets" / "processed",
        help="Directory where prepare_passes.py writes processed WebGL2/Blender passes.",
    )
    parser.add_argument(
        "--aspect-ratio",
        type=str,
        default=None,
        help="Override image aspect ratio (default from scene spec, e.g. '16:9').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel ThreadPoolExecutor workers for derivative passes (default: 4).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Max retries per API call on transient errors (default: 3).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate files even if they already exist in --raw-dir.",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Stop after generating raw passes; do not invoke prepare_passes.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the full execution plan and prompts without calling the API.",
    )
    parser.add_argument(
        "--dump-default-spec",
        action="store_true",
        help="Print the default Boston North End JSON scene spec to stdout and exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.dump_default_spec:
        print(json.dumps(DEFAULT_SCENE_SPEC, indent=2, ensure_ascii=False))
        return 0

    spec = load_scene_spec(args.scene_spec)
    aspect_ratio = args.aspect_ratio or spec.get("aspect_ratio", "16:9")
    passes = [
        EditPassSpec(p["filename"], p.get("label", p["filename"]), p["prompt"])
        for p in spec["passes"]
    ]

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    base_out_path = raw_dir / "00_base_lit.png"
    prepare_script = Path(__file__).resolve().parent / "prepare_passes.py"

    print("=== Nano Banana 3 Light-Splitting & Perception Workflow ===")
    print(f"Scene        : {spec.get('scene_name', 'Custom Scene')}")
    print(f"Model        : {args.model}")
    print(f"Aspect Ratio : {aspect_ratio}")
    print(f"Raw Dir      : {raw_dir}")
    print(f"Out Dir      : {out_dir}")
    print(f"Workers      : {args.workers}")

    if args.dry_run:
        print("\n[DRY RUN] Planned operations:")
        if args.base_image:
            print(f"  00_base_lit.png <- copy from {args.base_image}")
        else:
            print(f"  00_base_lit.png <- generate with {args.model}")
            print(f"    Prompt: {spec.get('hero_prompt', '')}")
        for idx, p in enumerate(passes, start=1):
            print(f"  [{idx:02d}/{len(passes):02d}] {p.filename:<28s} ({p.label})")
            print(f"    Prompt: {p.prompt[:160]}...")
        if not args.skip_prepare:
            print(
                f"  Post-process -> {sys.executable} {prepare_script} "
                f"--raw-dir {raw_dir} --out-dir {out_dir}"
            )
        return 0

    if not args.api_key:
        print(
            "ERROR: Missing API key. Set GEMINI_API_KEY or pass --api-key <KEY>.",
            file=sys.stderr,
        )
        return 2

    raw_dir.mkdir(parents=True, exist_ok=True)
    client, types_mod = create_genai_client(args.api_key)

    # ------------------------------------------------------------------
    # Stage 1: Hero Base Image (00_base_lit.png)
    # ------------------------------------------------------------------
    print("\n[Stage 1/3] Preparing hero base image (00_base_lit.png)...")
    if args.base_image is not None:
        src = args.base_image.resolve()
        if not src.exists():
            raise FileNotFoundError(f"--base-image not found: {src}")
        if src != base_out_path:
            if src.suffix.lower() == ".png":
                shutil.copy2(src, base_out_path)
            else:
                with Image.open(src) as im:
                    im.convert("RGB").save(base_out_path, format="PNG", compress_level=6)
        print(f"  [base] Loaded user photo -> {base_out_path}")
    elif base_out_path.exists() and not args.overwrite:
        print(f"  [base] Reusing existing {base_out_path} (use --overwrite to regenerate)")
    else:
        hero_prompt = spec.get("hero_prompt", "").strip()
        if not hero_prompt:
            raise ValueError("Scene spec is missing 'hero_prompt' and --base-image was not provided.")
        t0 = time.perf_counter()
        hero_img = generate_image_with_retries(
            client=client,
            types_mod=types_mod,
            model_id=args.model,
            contents=[hero_prompt],
            aspect_ratio=aspect_ratio,
            max_retries=args.retries,
            label="00_base_lit.png",
        )
        hero_img.save(base_out_path, format="PNG", compress_level=6)
        print(
            f"  [base] Generated {base_out_path.name} "
            f"({hero_img.width}x{hero_img.height}) in {time.perf_counter() - t0:.1f}s"
        )

    # ------------------------------------------------------------------
    # Stage 2: Parallel Single-Light-Off, All-Off & Perception Passes
    # ------------------------------------------------------------------
    print(
        f"\n[Stage 2/3] Generating {len(passes)} derivative passes in parallel "
        f"(workers={args.workers})..."
    )
    failures: list[tuple[str, Exception]] = []
    t_stage2 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_to_pass = {
            pool.submit(
                run_single_edit_pass,
                client,
                types_mod,
                args.model,
                base_out_path,
                p,
                raw_dir / p.filename,
                aspect_ratio,
                args.overwrite,
                args.retries,
            ): p
            for p in passes
        }

        for future in concurrent.futures.as_completed(future_to_pass):
            p = future_to_pass[future]
            try:
                fname, status, elapsed = future.result()
                timing = f" in {elapsed:.1f}s" if elapsed > 0 else ""
                print(f"  [pass] {fname:<28s} {status}{timing}")
            except Exception as exc:
                failures.append((p.filename, exc))
                print(f"  [FAIL] {p.filename:<28s} {exc}", file=sys.stderr)

    print(f"  Stage 2 finished in {time.perf_counter() - t_stage2:.1f}s.")
    if failures:
        print(
            f"\nERROR: {len(failures)} pass(es) failed. Re-run the command to resume missing passes.",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # Stage 3: Light-Splitting & WebGL2/Blender Preparation
    # ------------------------------------------------------------------
    if args.skip_prepare:
        print("\n[Stage 3/3] Skipped prepare_passes.py (--skip-prepare).")
        return 0

    print("\n[Stage 3/3] Running light-splitting & perception-prep pipeline...")
    cmd = [
        sys.executable,
        str(prepare_script),
        "--raw-dir",
        str(raw_dir),
        "--out-dir",
        str(out_dir),
    ]
    result = subprocess.run(cmd, check=False)
    return int(result.returncode)


if __name__ == "__main__":
    sys.exit(main())
