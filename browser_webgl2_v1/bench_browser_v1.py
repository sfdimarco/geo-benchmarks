#!/usr/bin/env python3
"""
Standalone Headless-Chromium (Playwright) Vector Rendering Benchmark (`browser_webgl2_v1`).

Compares 4 isolated browser contenders on the exact same 300-frame, 1080p, 4,096-primitive
animated vector scene (`SEED = 0x6E057A7E`):
  1. geo_wasm_webgl2   (geokernel.wasm zero-import Rust/WASM + WebGL2 instanced SDF bridge)
  2. thorvg_webgl2     (ThorVG v1.1.4 WASM WebGL2 backend via @thorvg/webcanvas, loading scene_v1.lottie)
  3. lottie_web_canvas (lottie-web 5.13.0 Canvas2D renderer loading scene_v1.json)
  4. dom_svg           (native Chromium DOM SVG rendering 4,096 elements)

Prerequisites:
  npm install
  python gen_scene_v1.py
  playwright install chromium

Outputs `browser_results_v1.csv` and parity diff PNGs under `artifacts/parity_diffs/`.
"""

from __future__ import annotations

import base64
import csv
import functools
import http.server
import io
import json
import os
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import psutil
from playwright.sync_api import sync_playwright

BENCH_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BENCH_DIR / "assets"
WEB_DIR = BENCH_DIR / "web"
ARTIFACTS_DIR = BENCH_DIR / "artifacts" / "parity_diffs"
CSV_PATH = BENCH_DIR / "browser_results_v1.csv"
RAW_JSON_PATH = BENCH_DIR / "browser_raw_telemetry_v1.json"

CHROMIUM_ARGS = [
    "--use-gl=angle",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--disable-frame-rate-limit",
    "--disable-gpu-vsync",
    "--enable-precise-memory-info",
    "--force-device-scale-factor=1",
]
if os.name == "nt":
    CHROMIUM_ARGS.insert(1, "--use-angle=d3d11")

PARITY_FRAMES = [0, 150, 299]
PARITY_IOU_THRESHOLD = 0.90

CSV_COLUMNS = [
    "engine",
    "raw_asset_bytes",
    "gzip_asset_bytes",
    "runtime_wasm_bytes",
    "cold_load_ms",
    "mean_ms_frame",
    "p50_ms_frame",
    "p99_ms_frame",
    "p999_ms_frame",
    "max_ms_frame",
    "sustained_fps",
    "js_heap_mb",
    "peak_rss_mb",
    "parity_iou_min",
]


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".svg": "image/svg+xml",
        ".json": "application/json",
        ".geo": "application/octet-stream",
        ".lottie": "application/zip",
    }

    def end_headers(self) -> None:
        # Enable Cross-Origin Isolation for 5 us high-resolution performance.now() timers.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, format: str, *args) -> None:
        pass


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_static_server(root_dir: Path) -> tuple[ThreadedTCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root_dir))
    httpd = ThreadedTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def ensure_assets() -> None:
    required = [
        ASSETS_DIR / "scene_v1.geo",
        ASSETS_DIR / "scene_v1.json",
        ASSETS_DIR / "scene_v1.lottie",
        ASSETS_DIR / "scene_v1.svg",
        ASSETS_DIR / "scene_manifest_v1.json",
    ]
    if all(p.is_file() for p in required):
        return
    print("Generating deterministic assets/scene_v1.* via gen_scene_v1.py...", flush=True)
    subprocess.run([sys.executable, str(BENCH_DIR / "gen_scene_v1.py")], check=True)


def get_renderer_peak_rss_bytes(cdp_browser_session) -> tuple[int, int, int]:
    info = cdp_browser_session.send("SystemInfo.getProcessInfo")
    procs = info.get("processInfo", [])
    best_renderer_rss = 0
    best_renderer_pid = -1
    gpu_rss = 0
    for p in procs:
        ptype = p.get("type", "")
        pid = int(p.get("id", -1))
        if pid <= 0:
            continue
        try:
            mi = psutil.Process(pid).memory_info()
            peak_wset = int(getattr(mi, "peak_wset", mi.rss))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if ptype == "renderer":
            if peak_wset > best_renderer_rss:
                best_renderer_rss = peak_wset
                best_renderer_pid = pid
        elif ptype == "gpu":
            gpu_rss = max(gpu_rss, peak_wset)
    return best_renderer_rss, best_renderer_pid, gpu_rss


def run_browser_contender(
    port: int,
    engine: str,
    page_path: str,
    asset_name: str,
    runtime_wasm_bytes: int,
    manifest: dict,
) -> tuple[dict, dict[int, Image.Image]]:
    url = f"http://127.0.0.1:{port}/{page_path}"
    print(f"[RUN] {engine:<18} -> {url}", flush=True)

    launch_kwargs: dict = {"headless": True, "args": CHROMIUM_ARGS}
    custom_exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXE")
    if custom_exe and Path(custom_exe).is_file():
        launch_kwargs["executable_path"] = custom_exe

    parity_images: dict[int, Image.Image] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        cdp = browser.new_browser_cdp_session()
        context = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page = context.new_page()

        console_errors: list[str] = []
        page.on("pageerror", lambda err: console_errors.append(f"PAGEERROR: {err}"))
        page.on("console", lambda msg: console_errors.append(f"CONSOLE[{msg.type}]: {msg.text}") if msg.type == "error" else None)

        page.goto(url, wait_until="load", timeout=60000)
        res = page.evaluate("() => window.runBenchmark()")

        if console_errors:
            print(f"      [WARN] Console errors during {engine}: {console_errors}", flush=True)

        renderer_rss_bytes, renderer_pid, gpu_rss_bytes = get_renderer_peak_rss_bytes(cdp)

        if "parity_pngs" in res and res["parity_pngs"]:
            for f_idx in PARITY_FRAMES:
                b64 = res["parity_pngs"][str(f_idx)]
                img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
                parity_images[f_idx] = img
        elif engine == "dom_svg":
            svg_loc = page.locator("svg")
            for f_idx in PARITY_FRAMES:
                page.evaluate("(f) => window.__seekSvgFrame(f)", f_idx)
                png_bytes = svg_loc.screenshot(omit_background=True, animations="allow")
                parity_images[f_idx] = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        else:
            raise RuntimeError(f"Contender {engine} produced no parity frames!")

        context.close()
        browser.close()

    res.pop("parity_pngs", None)
    res["raw_asset_bytes"] = int(manifest[asset_name]["raw_bytes"])
    res["gzip_asset_bytes"] = int(manifest[asset_name]["gzip_bytes"])
    res["runtime_wasm_bytes"] = int(res.get("runtime_wasm_bytes", runtime_wasm_bytes))
    res["renderer_peak_rss_bytes"] = renderer_rss_bytes
    res["renderer_pid"] = renderer_pid
    res["gpu_peak_rss_bytes"] = gpu_rss_bytes

    arr = np.asarray(res["frame_ms"], dtype=np.float64)
    print(
        f"      done: cold={res['cold_load_ms']:.2f} ms | "
        f"mean={arr.mean():.3f} ms ({1000.0/arr.mean():.1f} fps) | "
        f"p50={np.percentile(arr,50):.3f} ms | p99={np.percentile(arr,99):.3f} ms | "
        f"p99.9={np.percentile(arr,99.9):.3f} ms | "
        f"js_heap={res['js_heap_bytes']/(1024*1024):.2f} MiB | "
        f"rss={renderer_rss_bytes/(1024*1024):.2f} MiB",
        flush=True,
    )
    return res, parity_images


def fg_mask(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    return arr[:, :, 3] > 16


def save_side_by_side_diff(
    ref_img: Image.Image,
    cmp_img: Image.Image,
    ref_mask: np.ndarray,
    cmp_mask: np.ndarray,
    out_path: Path,
) -> None:
    h, w = ref_mask.shape
    diff = np.zeros((h, w, 3), dtype=np.uint8)
    both = ref_mask & cmp_mask
    ref_only = ref_mask & (~cmp_mask)
    cmp_only = (~ref_mask) & cmp_mask
    diff[both] = (40, 200, 80)
    diff[ref_only] = (230, 50, 50)
    diff[cmp_only] = (50, 120, 240)

    def on_dark(im: Image.Image) -> Image.Image:
        bg = Image.new("RGBA", im.size, (12, 16, 24, 255))
        return Image.alpha_composite(bg, im).convert("RGB")

    p1 = on_dark(ref_img).resize((w // 2, h // 2), Image.BILINEAR)
    p2 = on_dark(cmp_img).resize((w // 2, h // 2), Image.BILINEAR)
    p3 = Image.fromarray(diff, mode="RGB").resize((w // 2, h // 2), Image.NEAREST)

    strip = Image.new("RGB", ((w // 2) * 3, h // 2))
    strip.paste(p1, (0, 0))
    strip.paste(p2, (w // 2, 0))
    strip.paste(p3, (w, 0))
    strip.save(out_path, optimize=True)


def verify_parity(all_images: dict[str, dict[int, Image.Image]]) -> dict[str, dict[str, float]]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_engine = "geo_wasm_webgl2"
    ref_frames = all_images[ref_engine]

    for eng, frames in all_images.items():
        for f_idx, im in frames.items():
            fg_px = int(np.count_nonzero(fg_mask(im)))
            if fg_px < 50_000:
                raise RuntimeError(f"PARITY FAILURE: {eng} frame {f_idx} blank ({fg_px} fg pixels)")

    for f_idx, im in ref_frames.items():
        im.save(ARTIFACTS_DIR / f"{ref_engine}_f{f_idx}.png")

    parity_stats: dict[str, dict[str, float]] = {
        ref_engine: {"min_iou": 1.0, "f0": 1.0, "f150": 1.0, "f299": 1.0}
    }
    print("\n=== Visual Parity Gate (Foreground Mask IoU vs geo_wasm_webgl2) ===", flush=True)
    for eng, frames in all_images.items():
        if eng == ref_engine:
            continue
        ious: dict[str, float] = {}
        for f_idx in PARITY_FRAMES:
            rm = fg_mask(ref_frames[f_idx])
            cm = fg_mask(frames[f_idx])
            inter = int(np.count_nonzero(rm & cm))
            union = int(np.count_nonzero(rm | cm))
            iou = inter / union if union > 0 else 0.0
            ious[f"f{f_idx}"] = iou
            save_side_by_side_diff(
                ref_frames[f_idx],
                frames[f_idx],
                rm,
                cm,
                ARTIFACTS_DIR / f"diff_{ref_engine}_vs_{eng}_f{f_idx}.png",
            )
        min_iou = min(ious.values())
        ious["min_iou"] = min_iou
        parity_stats[eng] = ious
        status = "PASS" if min_iou >= PARITY_IOU_THRESHOLD else "FLAG (<0.90)"
        print(
            f"  {eng:<18} | f0={ious['f0']:.4f} | f150={ious['f150']:.4f} | "
            f"f299={ious['f299']:.4f} | min={min_iou:.4f} [{status}]",
            flush=True,
        )
    return parity_stats


def summarize_row(rec: dict, parity_iou_min: float) -> dict[str, object]:
    arr = np.asarray(rec["frame_ms"], dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "engine": rec["engine"],
        "raw_asset_bytes": int(rec["raw_asset_bytes"]),
        "gzip_asset_bytes": int(rec["gzip_asset_bytes"]),
        "runtime_wasm_bytes": int(rec["runtime_wasm_bytes"]),
        "cold_load_ms": f"{float(rec['cold_load_ms']):.3f}",
        "mean_ms_frame": f"{mean_ms:.3f}",
        "p50_ms_frame": f"{float(np.percentile(arr, 50.0)):.3f}",
        "p99_ms_frame": f"{float(np.percentile(arr, 99.0)):.3f}",
        "p999_ms_frame": f"{float(np.percentile(arr, 99.9)):.3f}",
        "max_ms_frame": f"{float(np.max(arr)):.3f}",
        "sustained_fps": f"{1000.0 / mean_ms:.1f}",
        "js_heap_mb": f"{float(rec['js_heap_bytes']) / (1024.0 * 1024.0):.3f}",
        "peak_rss_mb": f"{float(rec['renderer_peak_rss_bytes']) / (1024.0 * 1024.0):.3f}",
        "parity_iou_min": f"{parity_iou_min:.4f}",
    }


def print_markdown_table(rows: list[dict[str, object]]) -> None:
    print("\n### `browser_results_v1.csv`\n")
    print("| " + " | ".join(CSV_COLUMNS) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(CSV_COLUMNS) - 1)) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in CSV_COLUMNS) + " |")


def main() -> int:
    ensure_assets()
    manifest = json.loads((ASSETS_DIR / "scene_manifest_v1.json").read_text(encoding="utf-8"))
    geo_wasm_bytes = (WEB_DIR / "geokernel.wasm").stat().st_size
    thorvg_wasm_path = BENCH_DIR / "node_modules" / "@thorvg" / "webcanvas" / "dist" / "thorvg.wasm"
    if not thorvg_wasm_path.is_file():
        raise FileNotFoundError(
            f"Missing {thorvg_wasm_path}. Run `npm install` inside {BENCH_DIR} first."
        )
    thorvg_wasm_bytes = thorvg_wasm_path.stat().st_size

    httpd, port = start_static_server(BENCH_DIR)
    print(f"Static HTTP server listening on http://127.0.0.1:{port}/", flush=True)

    contenders = [
        ("geo_wasm_webgl2", "web/geo.html", "scene_v1.geo", geo_wasm_bytes),
        ("thorvg_webgl2", "web/thorvg.html", "scene_v1.lottie", thorvg_wasm_bytes),
        ("lottie_web_canvas", "web/lottie_canvas.html", "scene_v1.json", 0),
        ("dom_svg", "web/svg.html", "scene_v1.svg", 0),
    ]

    raw_results: list[dict] = []
    all_images: dict[str, dict[int, Image.Image]] = {}

    try:
        for engine, page_path, asset_name, wasm_sz in contenders:
            rec, imgs = run_browser_contender(port, engine, page_path, asset_name, wasm_sz, manifest)
            raw_results.append(rec)
            all_images[engine] = imgs
    finally:
        httpd.shutdown()

    parity_stats = verify_parity(all_images)
    rows = []
    for rec in raw_results:
        eng = rec["engine"]
        rec["parity_iou"] = parity_stats[eng]
        rows.append(summarize_row(rec, parity_stats[eng]["min_iou"]))

    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with RAW_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(raw_results, fh, indent=2)

    print_markdown_table(rows)
    print(f"\nWrote CSV: {CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
