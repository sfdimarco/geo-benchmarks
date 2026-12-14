#!/usr/bin/env python3
"""
Generate labeled 3-row x 4-column visual parity proof strip (`docs/parity_strip_v1.png`)
for Frames 0, 150, and 299 across all 4 browser engines (`geo_wasm_webgl2`, `thorvg_webgl2`,
`lottie_web_canvas`, `dom_svg`) with engine names, mean ms/frame, and min IoU >= 0.9953.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
BROWSER_CSV = REPO_ROOT / "browser_webgl2_v1" / "browser_results_v1.csv"
OUT_PNG = REPO_ROOT / "docs" / "parity_strip_v1.png"

BG_HEX = (13, 17, 23)        # #0D1117
CARD_HEX = (22, 27, 34)      # #161B22
BORDER_HEX = (48, 54, 61)    # #30363D
TEXT_PRI = (230, 237, 243)   # #E6EDF3
TEXT_MUT = (139, 148, 158)   # #8B949E
GREEN_ACC = (46, 229, 157)   # #2EE59D

FRAMES = [0, 150, 299]
ENGINES = [
    ("geo_wasm_webgl2", "geo_wasm_webgl2 (Ref)"),
    ("thorvg_webgl2", "thorvg_webgl2 (ThorVG 1.1.4)"),
    ("lottie_web_canvas", "lottie_web_canvas (Canvas2D)"),
    ("dom_svg", "dom_svg (Chromium SVG)"),
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                r"C:\Windows\Fonts\segoeui.ttf",
                r"C:\Windows\Fonts\arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )
    try:
        import matplotlib
        mpl_fonts = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
        candidates.append(str(mpl_fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")))
    except Exception:
        pass
    for c in candidates:
        p = Path(c)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def locate_artifacts_dir(cli_dir: Path | None) -> Path:
    candidates = [
        cli_dir,
        REPO_ROOT / "browser_webgl2_v1" / "artifacts" / "parity_diffs",
        REPO_ROOT.parent / "bench_browser_geo_vs_thorvg_v1" / "artifacts" / "parity_diffs",
    ]
    for c in candidates:
        if c is not None and c.is_dir() and (c / "diff_geo_wasm_webgl2_vs_thorvg_webgl2_f0.png").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate parity_diffs PNGs. Run browser_webgl2_v1/bench_browser_v1.py first or pass --artifacts-dir."
    )


def extract_panel(artifacts_dir: Path, engine: str, frame: int, cell_w: int, cell_h: int) -> Image.Image:
    if engine == "geo_wasm_webgl2":
        # Left third (0..960) of the diff strip is already dark-slate composited geo_wasm_webgl2.
        strip = Image.open(artifacts_dir / f"diff_geo_wasm_webgl2_vs_thorvg_webgl2_f{frame}.png").convert("RGB")
        panel_w = strip.width // 3
        crop = strip.crop((0, 0, panel_w, strip.height))
    else:
        # Middle third (960..1920) of each diff strip is the dark-slate composited competitor render.
        strip = Image.open(artifacts_dir / f"diff_geo_wasm_webgl2_vs_{engine}_f{frame}.png").convert("RGB")
        panel_w = strip.width // 3
        crop = strip.crop((panel_w, 0, panel_w * 2, strip.height))
    return crop.resize((cell_w, cell_h), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch 3x4 browser visual parity strip PNG.")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args()

    artifacts_dir = locate_artifacts_dir(args.artifacts_dir)
    with BROWSER_CSV.open(encoding="utf-8") as fh:
        stats = {r["engine"]: r for r in csv.DictReader(fh)}

    # Compact, crisp dimensions that keep PNG well under ~1.2 MB while remaining sharp at 100% zoom.
    cell_w, cell_h = 400, 225  # exact 16:9
    pad = 12
    left_margin = 92
    title_h = 56
    col_hdr_h = 52
    footer_h = 24

    total_w = left_margin + len(ENGINES) * cell_w + (len(ENGINES) + 1) * pad
    total_h = title_h + col_hdr_h + len(FRAMES) * cell_h + (len(FRAMES) + 1) * pad + footer_h

    canvas = Image.new("RGB", (total_w, total_h), BG_HEX)
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_col = load_font(15, bold=True)
    f_meta = load_font(13, bold=False)
    f_row = load_font(15, bold=True)

    # Top title banner
    draw.text(
        (pad + 6, 10),
        "Visual Parity Proof — 4,096 Animated Vector Primitives @ 1080p (Frames 0, 150, 299)",
        fill=TEXT_PRI,
        font=f_title,
    )
    min_all_iou = min(float(stats[e]["parity_iou_min"]) for e, _ in ENGINES)
    draw.text(
        (pad + 6, 37),
        f"Every engine verified non-blank with binary foreground mask IoU >= {min_all_iou:.4f} vs geo_wasm_webgl2 (gate threshold: 0.9000)",
        fill=TEXT_MUT,
        font=f_sub,
    )

    # Column headers
    for ci, (eng, title) in enumerate(ENGINES):
        x0 = left_margin + pad + ci * (cell_w + pad)
        y0 = title_h
        draw.rounded_rectangle(
            [x0, y0, x0 + cell_w, y0 + col_hdr_h - 4],
            radius=6,
            fill=CARD_HEX,
            outline=GREEN_ACC if ci == 0 else BORDER_HEX,
            width=2 if ci == 0 else 1,
        )
        mean_ms = float(stats[eng]["mean_ms_frame"])
        fps = float(stats[eng]["sustained_fps"])
        iou = float(stats[eng]["parity_iou_min"])
        draw.text((x0 + 10, y0 + 6), title, fill=GREEN_ACC if ci == 0 else TEXT_PRI, font=f_col)
        meta_str = (
            f"mean {mean_ms:.3f} ms ({fps:,.0f} FPS)  •  ref IoU 1.0000"
            if ci == 0
            else f"mean {mean_ms:.1f} ms ({fps:.1f} FPS)  •  min IoU {iou:.4f}"
        )
        draw.text((x0 + 10, y0 + 27), meta_str, fill=TEXT_MUT, font=f_meta)

    # 3 rows x 4 columns of rendered frames
    for ri, frame in enumerate(FRAMES):
        y0 = title_h + col_hdr_h + pad + ri * (cell_h + pad)
        # Row label pill on the left
        draw.rounded_rectangle(
            [pad, y0 + cell_h // 2 - 20, left_margin - 4, y0 + cell_h // 2 + 20],
            radius=6,
            fill=CARD_HEX,
            outline=BORDER_HEX,
            width=1,
        )
        lbl = f"Frame {frame}"
        bbox = draw.textbbox((0, 0), lbl, font=f_row)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            (pad + ((left_margin - 4 - pad) - tw) // 2, y0 + cell_h // 2 - th // 2 - 2),
            lbl,
            fill=TEXT_PRI,
            font=f_row,
        )

        for ci, (eng, _title) in enumerate(ENGINES):
            x0 = left_margin + pad + ci * (cell_w + pad)
            panel = extract_panel(artifacts_dir, eng, frame, cell_w, cell_h)
            canvas.paste(panel, (x0, y0))
            draw.rectangle(
                [x0, y0, x0 + cell_w - 1, y0 + cell_h - 1],
                outline=GREEN_ACC if ci == 0 else BORDER_HEX,
                width=2 if ci == 0 else 1,
            )

    draw.text(
        (left_margin + pad, total_h - footer_h + 3),
        "SEED = 0x6E057A7E  •  1,366 rectangles + 1,365 circles + 1,365 convex 4-gons (solid fill + animated stroke, rotation & translation)",
        fill=TEXT_MUT,
        font=f_meta,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PNG, format="PNG", optimize=True, compress_level=9)
    print(f"Wrote parity strip: {OUT_PNG} ({canvas.width}x{canvas.height}, {OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
