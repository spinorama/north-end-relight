# 12 North Margin St (North End, Boston) — Live Relight

An interactive **Nano Banana 3 + Python/OpenCV + Blender 5.3 + WebGL2** street relighting workflow inspired by [Scenario's Nano Banana 3 WebGL relighting demo](https://x.com/Scenario_gg/status/2131062964606181582), rebuilt for **12 North Margin Street** in Boston's North End.

**[Launch Live WebGL2 Demo →](https://spinorama.github.io/north-end-relight/)** *(or open `web/index.html` locally)*

![12 North Margin St — 3D Relit Hero](blender/frame_001_hero.png)

## Features

- **7 Individually Controllable Street Lights** extracted in linear space from single-light-off Nano Banana edits (`0.01–0.14 px` OpenCV ECC affine alignment, per-channel darkening gain compensation, 7-layer median noise removal, and sky-safe $1/r^2$ ambient wash redistribution):
  - **Front Feast Garland** — sequential Italian Feast bulb chase wave
  - **No Margin Streetlamp** — sodium red-to-orange warm-up curve
  - **12 N Margin Entryway** — incandescent carriage lanterns with blackbody red-shift dimming
  - **Copper Bay Window** — verdigris-copper 2nd-floor interior glow
  - **Center Bronze Bay** — dark bronze bay 2nd-floor interior glow
  - **Distant Feast Garlands** — multi-strike startup flicker
  - **Car Tail Lights** — ruby-red wet-asphalt reflection
- **Two-Pass WebGL2 Relighting Engine (`web/`)**
  - Exact linear dimming + invertible Reinhard ($K = 0.97$) HDR boost (**0/255** exact pixel identity at $k = 1$).
  - Interactive **3D Light Orb** (click/drag anywhere on the street or auto-orbit) with 24-step depth ray-marched contact shadows, Cook-Torrance GGX wet-road specular ($\text{roughness} = 0.09$), vertical puddle reflection streaks, and 5 color swatches.
  - **Live Weather & Camera FX**: 8 depth-stacked rain layers (`1/50 s` shutter, `6 m` focus bokeh) backlit via Henyey-Greenstein scattering, puddle ripple UV distortion, exponential distance fog with per-lamp blurred glow, sky-masked random-walk lightning with normal-map façade flash, `Photo` sensor noise + bloom, `CCTV` (`640×360`, barrel distortion, scanlines, `15 FPS`, live `REC` HUD), and a **40-second scripted Demo Director**.
- **Interactive 3D Blender 5.3 Scene (`blender/north_end_relight.blend`)**
  - Camera-matched 3D architectural proxy (`blender/render_depth_normals_proxy.py`) generates exact 16-bit metric depth, OpenGL camera-space surface normals, and semantic sky/wet-road masks.
  - `blender/build_north_end_scene.py` builds a `22,713`-vertex frustum-unprojected 3D street mesh, a custom linear 7-light + wet-coat PBR shader driven by `Relight_Controller`, 7 real 3D `POINT` lights, an animated glowing 3D Light Orb, 350 rain streaks, volumetric fog, sky lightning sun, and a 240-frame animation.

### Blender 5.3 Cycles Verification Renders & Split Passes

| Lights Off (`Frame 65`) | Dynamic 3D Light Orb (`Frame 175`) |
| :---: | :---: |
| ![All lights off](blender/frame_065_lights_off.png) | ![3D Light Orb](blender/frame_175_light_orb.png) |

![16-Tile Light-Splitting & Perception Contact Sheet](assets/processed/contact_sheet.png)

## Quick Start

### Run WebGL2 App Locally
```bash
python scripts/serve_web.py --port 8765
```
Open `http://localhost:8765/web/index.html`.

### Open in Blender 5.3+
Open `blender/north_end_relight.blend`, switch the viewport to **Rendered** shading, select `Relight_Controller` to adjust `light_0..6`, `orb_strength`, `wetness`, or `lightning_flash`, or press **Space** to scrub the 240-frame animation.

### Re-run the Pipeline (or Generate a New Street with Nano Banana 3)
```bash
pip install numpy opencv-python-headless pillow scipy google-genai

# Re-process existing raw passes
python scripts/prepare_passes.py --raw-dir assets/raw --out-dir assets/processed

# Or generate a fresh 12-pass street with your Gemini API key
export GEMINI_API_KEY="your-key-here"
python scripts/nano_banana3_api.py --out-dir assets/raw
```
