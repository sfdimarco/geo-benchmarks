#!/usr/bin/env python3
"""
NEW CODE: Independent pure-Python/Pillow reference rasterizer for browser_webgl2_v1 parity checks.

Scope note (honest label): this module shares gen_scene_v1.generate_primitives() with the
benchmarked engines, so ONLY the rasterizer (2x supersampled Pillow ImageDraw) is independent of
geo_wasm_webgl2, thorvg_webgl2, lottie_web_canvas, and dom_svg.
"""

from __future__ import annotations

import math
from PIL import Image, ImageDraw
import gen_scene_v1


def render_independent_reference_frame(data: dict, frame_idx: int, scale: int = 2) -> Image.Image:
    w = gen_scene_v1.WIDTH
    h = gen_scene_v1.HEIGHT
    sw_img = w * scale
    sh_img = h * scale

    img = Image.new("RGBA", (sw_img, sh_img), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    leg2 = frame_idx > 150
    u = (frame_idx - 150.0) / 149.0 if leg2 else frame_idx / 150.0
    u = max(0.0, min(1.0, u))

    kinds = data["kinds"]
    x0, y0 = data["x0"], data["y0"]
    x1, y1 = data["x1"], data["y1"]
    x2, y2 = data["x2"], data["y2"]
    r0, r1, r2 = data["r0"], data["r1"], data["r2"]
    sw0, sw1, sw2 = data["sw0"], data["sw1"], data["sw2"]
    fill_rgb = data["fill_rgb"]
    stroke_rgb = data["stroke_rgb"]
    geom = data["geom"]

    for i in range(gen_scene_v1.N_PRIMS):
        if not leg2:
            cx = float(x0[i] + (x1[i] - x0[i]) * u)
            cy = float(y0[i] + (y1[i] - y0[i]) * u)
            rot_deg = float(r0[i] + (r1[i] - r0[i]) * u)
            sw = float(sw0[i] + (sw1[i] - sw0[i]) * u)
        else:
            cx = float(x1[i] + (x2[i] - x1[i]) * u)
            cy = float(y1[i] + (y2[i] - y1[i]) * u)
            rot_deg = float(r1[i] + (r2[i] - r1[i]) * u)
            sw = float(sw1[i] + (sw2[i] - sw1[i]) * u)

        rad = math.radians(rot_deg)
        cr = math.cos(rad)
        sr = math.sin(rad)

        fill = (int(fill_rgb[i, 0]), int(fill_rgb[i, 1]), int(fill_rgb[i, 2]), 255)
        stroke = (int(stroke_rgb[i, 0]), int(stroke_rgb[i, 1]), int(stroke_rgb[i, 2]), 255)
        stroke_w = max(1, int(round(sw * scale)))
        half_sw = 0.5 * sw

        k = int(kinds[i])
        if k == 0:
            hw = float(geom[i, 0])
            hh = float(geom[i, 1])
            corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            pts = [
                ((cx + lx * cr - ly * sr) * scale, (cy + lx * sr + ly * cr) * scale)
                for (lx, ly) in corners
            ]
            # Stroke is centered on the boundary; draw outer stroke contour then fill cleanly.
            draw.polygon(pts, fill=fill)
            draw.line(pts + [pts[0]], fill=stroke, width=stroke_w, joint="curve")
        elif k == 1:
            r = float(geom[i, 0])
            outer = (r + half_sw) * scale
            inner = max(0.0, (r - half_sw) * scale)
            scx = cx * scale
            scy = cy * scale
            draw.ellipse([scx - outer, scy - outer, scx + outer, scy + outer], fill=stroke)
            if inner > 0.0:
                draw.ellipse([scx - inner, scy - inner, scx + inner, scy + inner], fill=fill)
        else:
            verts = [
                (float(geom[i, 0]), float(geom[i, 1])),
                (float(geom[i, 2]), float(geom[i, 3])),
                (float(geom[i, 4]), float(geom[i, 5])),
                (float(geom[i, 6]), float(geom[i, 7])),
            ]
            pts = [
                ((cx + lx * cr - ly * sr) * scale, (cy + lx * sr + ly * cr) * scale)
                for (lx, ly) in verts
            ]
            draw.polygon(pts, fill=fill)
            draw.line(pts + [pts[0]], fill=stroke, width=stroke_w, joint="curve")

    if scale > 1:
        return img.resize((w, h), Image.Resampling.BILINEAR)
    return img


def render_reference_frames(frames: list[int]) -> dict[int, Image.Image]:
    data = gen_scene_v1.generate_primitives()
    return {f: render_independent_reference_frame(data, f, scale=2) for f in frames}
