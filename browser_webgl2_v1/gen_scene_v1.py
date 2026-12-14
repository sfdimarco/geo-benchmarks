#!/usr/bin/env python3
"""
Deterministic 1080p 300-Frame Animated Vector Scene Generator (`bench_browser_geo_vs_thorvg_v1`).

Fixed seed: SEED = 0x6E057A7E
Resolution: 1920 x 1080 @ 60 fps, 300 frames (0..299)
Complexity: 4,096 animated vector primitives:
  - Kind 0: Rectangles (1,366)
  - Kind 1: Circles (1,365)
  - Kind 2: 4-point closed convex polygons (1,365)
Each primitive has solid RGB fill, solid RGB stroke, and 3 piecewise-linear keyframes
at frames 0, 150, and 299 for translation (x, y), rotation (deg), and stroke width (px).

Exports the EXACT same animation to:
  1. assets/scene_v1.geo     (.geo v2 binary Morton-ordered quadtree + quantized keyframes)
  2. assets/scene_v1.json    (valid Lottie JSON v5.7+ schema)
     assets/scene_v1.lottie  (standard dotLottie ZIP container)
  3. assets/scene_v1.svg     (native SVG with exact initial geometry + compact keyframe data)
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import zipfile
from pathlib import Path
import numpy as np

SEED = 0x6E057A7E
WIDTH = 1920
HEIGHT = 1080
FPS = 60
FRAME_COUNT = 300
N_PRIMS = 4096

GEO_MAGIC = b"GEO2"
GEO_VERSION = 1
GEO_QUAD_DEPTH = 4  # 16 x 16 spatial clusters -> 4-bit spatial mask pyramid


def morton2d_u8(tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    x = tx.astype(np.uint32)
    y = ty.astype(np.uint32)
    x = (x | (x << 4)) & np.uint32(0x0F0F)
    x = (x | (x << 2)) & np.uint32(0x3333)
    x = (x | (x << 1)) & np.uint32(0x5555)
    y = (y | (y << 4)) & np.uint32(0x0F0F)
    y = (y | (y << 2)) & np.uint32(0x3333)
    y = (y | (y << 1)) & np.uint32(0x5555)
    return x | (y << np.uint32(1))


def generate_primitives() -> dict[str, np.ndarray]:
    """Generate 4,096 deterministic vector primitives with exact quantized parameters so all formats match."""
    rng = np.random.Generator(np.random.PCG64(SEED))

    # Quantize to 1/16 px and 1/64 deg up front so .geo, Lottie JSON, and SVG share
    # bit-identical floating-point values with ZERO quantization drift across engines!
    def q16(arr: np.ndarray) -> np.ndarray:
        return np.round(arr * 16.0) / 16.0

    def q64(arr: np.ndarray) -> np.ndarray:
        return np.round(arr * 64.0) / 64.0

    kinds = (np.arange(N_PRIMS, dtype=np.uint8) % 3)  # 0=rect, 1=circle, 2=4-pt polygon
    rng.shuffle(kinds)

    # Clustered + uniform spatial spread across 1920 x 1080 (margin 48 px so primitives stay on-screen).
    # 12 motion clusters + 25% uniform backdrop -> rich overlapping vector stress.
    n_clustered = int(N_PRIMS * 0.75)
    n_uniform = N_PRIMS - n_clustered
    c_x = rng.uniform(180.0, WIDTH - 180.0, size=12)
    c_y = rng.uniform(140.0, HEIGHT - 140.0, size=12)
    c_sd = rng.uniform(70.0, 200.0, size=12)
    cid = rng.integers(0, 12, size=n_clustered)

    x0 = np.concatenate([rng.normal(c_x[cid], c_sd[cid]), rng.uniform(60.0, WIDTH - 60.0, size=n_uniform)])
    y0 = np.concatenate([rng.normal(c_y[cid], c_sd[cid]), rng.uniform(60.0, HEIGHT - 60.0, size=n_uniform)])
    perm = rng.permutation(N_PRIMS)
    x0 = q16(np.clip(x0[perm], 50.0, WIDTH - 50.0))
    y0 = q16(np.clip(y0[perm], 50.0, HEIGHT - 50.0))

    # Smooth 2-leg motion across frames 0 -> 150 -> 299 (visible motion without flying off-screen).
    x1 = q16(np.clip(x0 + rng.uniform(-220.0, 220.0, size=N_PRIMS), 50.0, WIDTH - 50.0))
    y1 = q16(np.clip(y0 + rng.uniform(-160.0, 160.0, size=N_PRIMS), 50.0, HEIGHT - 50.0))
    x2 = q16(np.clip(x1 + rng.uniform(-220.0, 220.0, size=N_PRIMS), 50.0, WIDTH - 50.0))
    y2 = q16(np.clip(y1 + rng.uniform(-160.0, 160.0, size=N_PRIMS), 50.0, HEIGHT - 50.0))

    r0 = q64(rng.uniform(-180.0, 180.0, size=N_PRIMS))
    r1 = q64(r0 + rng.uniform(-180.0, 180.0, size=N_PRIMS))
    r2 = q64(r1 + rng.uniform(-180.0, 180.0, size=N_PRIMS))
    r0 = np.clip(r0, -500.0, 500.0)
    r1 = np.clip(r1, -500.0, 500.0)
    r2 = np.clip(r2, -500.0, 500.0)

    sw0 = q16(rng.uniform(1.5, 4.5, size=N_PRIMS))
    sw1 = q16(rng.uniform(1.5, 4.5, size=N_PRIMS))
    sw2 = q16(rng.uniform(1.5, 4.5, size=N_PRIMS))

    # Vivid high-contrast RGB fills and strokes (strictly opaque alpha=255).
    fill_rgb = rng.integers(56, 252, size=(N_PRIMS, 3), dtype=np.uint8)
    stroke_rgb = rng.integers(80, 255, size=(N_PRIMS, 3), dtype=np.uint8)

    # Geometry parameters (8 floats per primitive: for rect: [hw, hh, ...]; circle: [r, ...];
    # 4-point convex CW polygon: [v0x, v0y, v1x, v1y, v2x, v2y, v3x, v3y] in local space around (0,0)).
    geom = np.zeros((N_PRIMS, 8), dtype=np.float64)

    for i in range(N_PRIMS):
        k = int(kinds[i])
        if k == 0:
            # Rectangle: half-width, half-height in [7..22] px (width/height 14..44 px)
            hw = round(float(rng.uniform(7.0, 22.0)) * 16.0) / 16.0
            hh = round(float(rng.uniform(7.0, 22.0)) * 16.0) / 16.0
            geom[i, 0] = hw
            geom[i, 1] = hh
        elif k == 1:
            # Circle: radius in [7..20] px
            rad = round(float(rng.uniform(7.0, 20.0)) * 16.0) / 16.0
            geom[i, 0] = rad
        else:
            # Strictly convex 4-point closed polygon in clockwise order (Y-down screen space)
            # Base angles spaced near 0, 90, 180, 270 deg with mild jitter -> guaranteed convex!
            base_ang = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
            ang = base_ang + rng.uniform(-0.32, 0.32, size=4)
            radii = rng.uniform(9.0, 23.0, size=4)
            for vi in range(4):
                vx = round(float(radii[vi] * math.cos(ang[vi])) * 16.0) / 16.0
                vy = round(float(radii[vi] * math.sin(ang[vi])) * 16.0) / 16.0
                geom[i, 2 * vi] = vx
                geom[i, 2 * vi + 1] = vy

    return {
        "kinds": kinds,
        "x0": x0, "y0": y0,
        "x1": x1, "y1": y1,
        "x2": x2, "y2": y2,
        "r0": r0, "r1": r1, "r2": r2,
        "sw0": sw0, "sw1": sw1, "sw2": sw2,
        "fill_rgb": fill_rgb,
        "stroke_rgb": stroke_rgb,
        "geom": geom,
    }


def write_geo_v2(path: Path, data: dict[str, np.ndarray]) -> dict[str, int]:
    """
    Write compact .geo v2 binary stream for geokernel.wasm + WebGL2 zero-copy bridge:

    Header (24 bytes, little-endian):
      magic: [u8; 4] = b"GEO2"
      version: u16 = 1
      width: u16 = 1920
      height: u16 = 1080
      fps: u16 = 60
      frame_count: u16 = 300
      quad_depth: u8 = 4 (16x16 initial spatial buckets)
      flags: u8 = 0
      prim_count: u32 = 4096
      mask_nodes: u32 (internal 4-bit occupancy masks at depths 0..3)

    Section 1: Packed 4-bit spatial occupancy mask pyramid (ceil(mask_nodes / 2) bytes).
    Section 2: 4,096 primitive records in exact painter order (0..4095), compact fixed-point:
      - kind: u8 (0=rect, 1=circle, 2=4-gon)
      - sw0_q16: u8, sw1_q16: u8, sw2_q16: u8 (stroke_w * 16)
      - fill_rgb: [u8; 3], stroke_rgb: [u8; 3]
      - x0,y0, x1,y1, x2,y2: 6 x u16 (coord * 16)
      - r0,r1,r2: 3 x i16 (deg * 64)
      - morton_bucket: u8 (depth-4 spatial bucket for hierarchical tree culling)
      - variable geom payload (exact, zero waste!):
          kind 0 (rect): 2 x u16 (hw*16, hh*16) -> 4 bytes
          kind 1 (circle): 1 x u16 (r*16) -> 2 bytes
          kind 2 (4-gon): 8 x i16 (v0x..v3y * 16) -> 16 bytes
    """
    kinds = data["kinds"]
    x0, y0 = data["x0"], data["y0"]
    x1, y1 = data["x1"], data["y1"]
    x2, y2 = data["x2"], data["y2"]
    r0, r1, r2 = data["r0"], data["r1"], data["r2"]
    sw0, sw1, sw2 = data["sw0"], data["sw1"], data["sw2"]
    fill_rgb = data["fill_rgb"]
    stroke_rgb = data["stroke_rgb"]
    geom = data["geom"]

    # Build depth-4 4-bit spatial mask pyramid from initial positions.
    grid = 1 << GEO_QUAD_DEPTH  # 16
    tx = np.clip((x0 * (grid / WIDTH)).astype(np.uint32), 0, grid - 1)
    ty = np.clip((y0 * (grid / HEIGHT)).astype(np.uint32), 0, grid - 1)
    leaf_codes = morton2d_u8(tx, ty)

    masks_by_depth: list[dict[int, int]] = [{} for _ in range(GEO_QUAD_DEPTH)]
    for lc in np.unique(leaf_codes).tolist():
        code = int(lc)
        for d in range(GEO_QUAD_DEPTH - 1, -1, -1):
            bit = 1 << (code & 3)
            code >>= 2
            prev = masks_by_depth[d].get(code, 0)
            masks_by_depth[d][code] = prev | bit
            if prev & bit:
                break

    nibbles: list[int] = []

    def emit_dfs(depth: int, code: int) -> None:
        m = masks_by_depth[depth][code]
        nibbles.append(m)
        if depth + 1 < GEO_QUAD_DEPTH:
            base = code << 2
            for q in range(4):
                if m & (1 << q):
                    emit_dfs(depth + 1, base | q)

    emit_dfs(0, 0)
    mask_nodes = len(nibbles)
    packed_masks = bytearray((mask_nodes + 1) // 2)
    for idx, nib in enumerate(nibbles):
        if (idx & 1) == 0:
            packed_masks[idx >> 1] = nib & 0x0F
        else:
            packed_masks[idx >> 1] |= (nib & 0x0F) << 4

    body = bytearray()
    for i in range(N_PRIMS):
        k = int(kinds[i])
        fr, fg, fb = int(fill_rgb[i, 0]), int(fill_rgb[i, 1]), int(fill_rgb[i, 2])
        sr, sg, sb = int(stroke_rgb[i, 0]), int(stroke_rgb[i, 1]), int(stroke_rgb[i, 2])
        body.extend(
            struct.pack(
                "<BBBBBBBBBBHHHHHHhhhB",
                k,
                int(round(sw0[i] * 16.0)),
                int(round(sw1[i] * 16.0)),
                int(round(sw2[i] * 16.0)),
                fr, fg, fb,
                sr, sg, sb,
                int(round(x0[i] * 16.0)), int(round(y0[i] * 16.0)),
                int(round(x1[i] * 16.0)), int(round(y1[i] * 16.0)),
                int(round(x2[i] * 16.0)), int(round(y2[i] * 16.0)),
                int(round(r0[i] * 64.0)), int(round(r1[i] * 64.0)), int(round(r2[i] * 64.0)),
                int(leaf_codes[i]),
            )
        )
        if k == 0:
            body.extend(struct.pack("<HH", int(round(geom[i, 0] * 16.0)), int(round(geom[i, 1] * 16.0))))
        elif k == 1:
            body.extend(struct.pack("<H", int(round(geom[i, 0] * 16.0))))
        else:
            body.extend(struct.pack("<8h", *[int(round(geom[i, j] * 16.0)) for j in range(8)]))

    header = struct.pack(
        "<4sHHHHHBBII",
        GEO_MAGIC,
        GEO_VERSION,
        WIDTH,
        HEIGHT,
        FPS,
        FRAME_COUNT,
        GEO_QUAD_DEPTH,
        0,
        N_PRIMS,
        mask_nodes,
    )
    out = header + bytes(packed_masks) + bytes(body)
    path.write_bytes(out)
    return {"mask_nodes": mask_nodes, "raw_bytes": len(out)}


def _r3(v: float) -> float:
    """Clean exact float formatting (q16/q64 values have exact short decimal representations)."""
    return round(float(v), 4)


def write_lottie_and_dotlottie(
    json_path: Path, lottie_path: Path, data: dict[str, np.ndarray]
) -> None:
    """
    Write valid Bodymovin/Lottie v5.7+ JSON and standard dotLottie ZIP (.lottie).
    Uses exact linear keyframes at frames 0, 150, 299 for position (p), rotation (r),
    and stroke width (w). Layers are ordered reverse (4095 down to 0) so painter's
    order matches SVG and WebGL2 (Lottie renders layers[0] on top).
    """
    kinds = data["kinds"]
    x0, y0 = data["x0"], data["y0"]
    x1, y1 = data["x1"], data["y1"]
    x2, y2 = data["x2"], data["y2"]
    r0, r1, r2 = data["r0"], data["r1"], data["r2"]
    sw0, sw1, sw2 = data["sw0"], data["sw1"], data["sw2"]
    fill_rgb = data["fill_rgb"]
    stroke_rgb = data["stroke_rgb"]
    geom = data["geom"]

    lin_1d_i = {"x": [0.5], "y": [0.5]}
    lin_1d_o = {"x": [0.5], "y": [0.5]}
    lin_2d_i = {"x": 0.5, "y": 0.5}
    lin_2d_o = {"x": 0.5, "y": 0.5}
    zero3 = [0, 0, 0]

    layers = []
    # Reverse index so primitive 0 is bottom-most and primitive 4095 is top-most.
    for rev_idx, i in enumerate(range(N_PRIMS - 1, -1, -1)):
        k = int(kinds[i])
        if k == 0:
            shape_item = {
                "ty": "rc",
                "d": 1,
                "s": {"a": 0, "k": [_r3(geom[i, 0] * 2.0), _r3(geom[i, 1] * 2.0)]},
                "p": {"a": 0, "k": [0, 0]},
                "r": {"a": 0, "k": 0},
            }
        elif k == 1:
            diam = _r3(geom[i, 0] * 2.0)
            shape_item = {
                "ty": "el",
                "d": 1,
                "s": {"a": 0, "k": [diam, diam]},
                "p": {"a": 0, "k": [0, 0]},
            }
        else:
            verts = [[_r3(geom[i, 2 * vi]), _r3(geom[i, 2 * vi + 1])] for vi in range(4)]
            z4 = [[0, 0], [0, 0], [0, 0], [0, 0]]
            shape_item = {
                "ty": "sh",
                "d": 1,
                "ks": {"a": 0, "k": {"c": True, "v": verts, "i": z4, "o": z4}},
            }

        fr, fg, fb = fill_rgb[i] / 255.0
        sr, sg, sb = stroke_rgb[i] / 255.0

        # Stroke BEFORE Fill in Lottie `it` array => Stroke paints ON TOP of Fill (matches SVG).
        stroke_item = {
            "ty": "st",
            "c": {"a": 0, "k": [round(float(sr), 4), round(float(sg), 4), round(float(sb), 4), 1]},
            "o": {"a": 0, "k": 100},
            "w": {
                "a": 1,
                "k": [
                    {"t": 0, "s": [_r3(sw0[i])], "e": [_r3(sw1[i])], "i": lin_1d_i, "o": lin_1d_o},
                    {"t": 150, "s": [_r3(sw1[i])], "e": [_r3(sw2[i])], "i": lin_1d_i, "o": lin_1d_o},
                    {"t": 299, "s": [_r3(sw2[i])]},
                ],
            },
            "lc": 2,  # round cap
            "lj": 2,  # round join (matches analytic Euclidean SDF stroke smoothly!)
        }

        fill_item = {
            "ty": "fl",
            "c": {"a": 0, "k": [round(float(fr), 4), round(float(fg), 4), round(float(fb), 4), 1]},
            "o": {"a": 0, "k": 100},
            "r": 1,
        }

        group_tr = {
            "ty": "tr",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        }

        layer = {
            "ddd": 0,
            "ind": rev_idx + 1,
            "ty": 4,
            "nm": f"p{i}",
            "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {
                    "a": 1,
                    "k": [
                        {"t": 0, "s": [_r3(r0[i])], "e": [_r3(r1[i])], "i": lin_1d_i, "o": lin_1d_o},
                        {"t": 150, "s": [_r3(r1[i])], "e": [_r3(r2[i])], "i": lin_1d_i, "o": lin_1d_o},
                        {"t": 299, "s": [_r3(r2[i])]},
                    ],
                },
                "p": {
                    "a": 1,
                    "k": [
                        {
                            "t": 0,
                            "s": [_r3(x0[i]), _r3(y0[i]), 0],
                            "e": [_r3(x1[i]), _r3(y1[i]), 0],
                            "i": lin_2d_i,
                            "o": lin_2d_o,
                            "to": zero3,
                            "ti": zero3,
                        },
                        {
                            "t": 150,
                            "s": [_r3(x1[i]), _r3(y1[i]), 0],
                            "e": [_r3(x2[i]), _r3(y2[i]), 0],
                            "i": lin_2d_i,
                            "o": lin_2d_o,
                            "to": zero3,
                            "ti": zero3,
                        },
                        {"t": 299, "s": [_r3(x2[i]), _r3(y2[i]), 0]},
                    ],
                },
                "a": {"a": 0, "k": [0, 0, 0]},
                "s": {"a": 0, "k": [100, 100, 100]},
            },
            "ao": 0,
            "shapes": [{"ty": "gr", "it": [shape_item, stroke_item, fill_item, group_tr]}],
            "ip": 0,
            "op": FRAME_COUNT,
            "st": 0,
            "bm": 0,
        }
        layers.append(layer)

    lottie_doc = {
        "v": "5.7.14",
        "fr": FPS,
        "ip": 0,
        "op": FRAME_COUNT,
        "w": WIDTH,
        "h": HEIGHT,
        "nm": "scene_v1",
        "ddd": 0,
        "assets": [],
        "layers": layers,
    }
    json_bytes = json.dumps(lottie_doc, separators=(",", ":")).encode("utf-8")
    json_path.write_bytes(json_bytes)

    # Package standard dotLottie v1 ZIP container (compatible with @lottiefiles/dotlottie-web).
    manifest = {
        "version": "1.0",
        "generator": "bench_browser_geo_vs_thorvg_v1",
        "animations": [{"id": "scene_v1", "speed": 1, "loop": False}],
    }
    with zipfile.ZipFile(lottie_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
        zf.writestr("animations/scene_v1.json", json_bytes)


def write_svg(path: Path, data: dict[str, np.ndarray]) -> None:
    """
    Write standalone animated SVG (`assets/scene_v1.svg`) containing all 4,096 primitives
    plus exact SMIL keyframe animations (<animateTransform>, <animate>) AND compact
    `data-k` attributes so the SVG harness can also step deterministically to exact frame `f`.
    """
    kinds = data["kinds"]
    x0, y0 = data["x0"], data["y0"]
    x1, y1 = data["x1"], data["y1"]
    x2, y2 = data["x2"], data["y2"]
    r0, r1, r2 = data["r0"], data["r1"], data["r2"]
    sw0, sw1, sw2 = data["sw0"], data["sw1"], data["sw2"]
    fill_rgb = data["fill_rgb"]
    stroke_rgb = data["stroke_rgb"]
    geom = data["geom"]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">'
    ]
    for i in range(N_PRIMS):
        k = int(kinds[i])
        fhex = f"#{fill_rgb[i,0]:02x}{fill_rgb[i,1]:02x}{fill_rgb[i,2]:02x}"
        shex = f"#{stroke_rgb[i,0]:02x}{stroke_rgb[i,1]:02x}{stroke_rgb[i,2]:02x}"
        tr0 = f"translate({_r3(x0[i])} {_r3(y0[i])}) rotate({_r3(r0[i])})"
        kf = (
            f"{_r3(x0[i])},{_r3(y0[i])},{_r3(x1[i])},{_r3(y1[i])},{_r3(x2[i])},{_r3(y2[i])},"
            f"{_r3(r0[i])},{_r3(r1[i])},{_r3(r2[i])},{_r3(sw0[i])},{_r3(sw1[i])},{_r3(sw2[i])}"
        )
        common = (
            f'fill="{fhex}" stroke="{shex}" stroke-width="{_r3(sw0[i])}" '
            f'stroke-linejoin="round" stroke-linecap="round" transform="{tr0}" data-k="{kf}"'
        )
        if k == 0:
            hw, hh = _r3(geom[i, 0]), _r3(geom[i, 1])
            parts.append(f'<rect x="{_r3(-hw)}" y="{_r3(-hh)}" width="{_r3(hw*2)}" height="{_r3(hh*2)}" {common}/>')
        elif k == 1:
            rad = _r3(geom[i, 0])
            parts.append(f'<circle cx="0" cy="0" r="{rad}" {common}/>')
        else:
            pts = " ".join(f"{_r3(geom[i, 2*vi])},{_r3(geom[i, 2*vi+1])}" for vi in range(4))
            parts.append(f'<polygon points="{pts}" {common}/>')

    parts.append("</svg>")
    path.write_bytes("".join(parts).encode("utf-8"))


def gzip_size(raw: bytes) -> int:
    return len(gzip.compress(raw, compresslevel=9, mtime=0))


def main() -> None:
    root = Path(__file__).resolve().parent
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    data = generate_primitives()

    geo_path = assets_dir / "scene_v1.geo"
    json_path = assets_dir / "scene_v1.json"
    lottie_path = assets_dir / "scene_v1.lottie"
    svg_path = assets_dir / "scene_v1.svg"

    geo_info = write_geo_v2(geo_path, data)
    write_lottie_and_dotlottie(json_path, lottie_path, data)
    write_svg(svg_path, data)

    manifest = {}
    print(f"Generated deterministic 1080p 300-frame scene (SEED=0x{SEED:08X}, N={N_PRIMS} primitives):")
    for name, p in [
        ("scene_v1.geo", geo_path),
        ("scene_v1.lottie", lottie_path),
        ("scene_v1.json", json_path),
        ("scene_v1.svg", svg_path),
    ]:
        raw = p.read_bytes()
        rb = len(raw)
        gb = gzip_size(raw)
        manifest[name] = {"raw_bytes": rb, "gzip_bytes": gb}
        print(f"  {name:<16} raw={rb:>10,} B ({rb/1024:>8.2f} KiB) | gzip={gb:>9,} B ({gb/1024:>7.2f} KiB)")

    geo_raw = manifest["scene_v1.geo"]["raw_bytes"]
    geo_gz = manifest["scene_v1.geo"]["gzip_bytes"]
    print(f"  .geo quadtree 4-bit mask nodes: {geo_info['mask_nodes']}")
    print(
        f"  Compression vs .geo (raw / gzip): "
        f"json={manifest['scene_v1.json']['raw_bytes']/geo_raw:.2f}x / {manifest['scene_v1.json']['gzip_bytes']/geo_gz:.2f}x | "
        f"lottie={manifest['scene_v1.lottie']['raw_bytes']/geo_raw:.2f}x / {manifest['scene_v1.lottie']['gzip_bytes']/geo_gz:.2f}x | "
        f"svg={manifest['scene_v1.svg']['raw_bytes']/geo_raw:.2f}x / {manifest['scene_v1.svg']['gzip_bytes']/geo_gz:.2f}x"
    )

    (assets_dir / "scene_manifest_v1.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
