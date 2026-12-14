#!/usr/bin/env python3
"""
Standalone Headless-Chromium (Playwright) Vector Rendering Benchmark (`browser_webgl2_v1`).

Prerequisites satisfied (NEW CODE updates clearly marked):
  1. Repeated runs: defaults to --trials 5 with shuffled contender order per trial; reports min/median/max.
  2. Raw telemetry committed as gzip-compressed JSON (`browser_raw_telemetry_v1.json.gz`).
  3. Independent reference rasterizer (`independent_reference.py`) replaces geo_wasm_webgl2 self-reference;
     all four engines (including geo_wasm_webgl2) are gated against it and failure exits non-zero (code 2).
"""

from __future__ import annotations

import argparse
import base64
import csv
import functools
import gzip
import http.server
import io
import json
import os
import platform
import random
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import psutil
from playwright.sync_api import sync_playwright

import independent_reference

BENCH_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BENCH_DIR / "assets"
WEB_DIR = BENCH_DIR / "web"
ARTIFACTS_DIR = BENCH_DIR / "artifacts" / "parity_diffs"
CSV_PATH = BENCH_DIR / "browser_results_v1.csv"
RAW_JSON_GZ_PATH = BENCH_DIR / "browser_raw_telemetry_v1.json.gz"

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
BASE_SEED = 0x6E057A7E

CSV_COLUMNS = [
    "engine",
    "trials",
    "raw_asset_bytes",
    "gzip_asset_bytes",
    "runtime_wasm_bytes",
    "cold_load_ms_min",
    "cold_load_ms_median",
    "cold_load_ms_max",
    "mean_ms_min",
    "mean_ms_median",
    "mean_ms_max",
    "p50_ms_median",
    "p99_ms_median",
    "sustained_fps_median",
    "wasm_mem_mb_median",
    "js_heap_mb_median",
    "peak_rss_mb_median",
    "parity_iou_min",
    "parity_rgb_mae_max",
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
        page.on(
            "console",
            lambda msg: console_errors.append(f"CONSOLE[{msg.type}]: {msg.text}")
            if msg.type == "error"
            else None,
        )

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


# NEW CODE: Independent-rasterizer parity gate (shares gen_scene_v1.generate_primitives()); checks fg_px>=50k & IoU>=0.90 (not MAE); fatal exit(2) at L299/L351.
def verify_parity(
    ref_frames: dict[int, Image.Image],
    all_images: dict[str, dict[int, Image.Image]],
    save_diffs: bool = True,
) -> dict[str, dict[str, float]]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if save_diffs:
        for f_idx, im in ref_frames.items():
            im.save(ARTIFACTS_DIR / f"independent_ref_f{f_idx}.png")

    for eng, frames in all_images.items():
        for f_idx, im in frames.items():
            fg_px = int(np.count_nonzero(fg_mask(im)))
            if fg_px < 50_000:
                print(
                    f"PARITY GATE FAILED: {eng} frame {f_idx} blank ({fg_px} fg pixels)",
                    file=sys.stderr,
                    flush=True,
                )
                sys.exit(2)

    parity_stats: dict[str, dict[str, float]] = {}
    failures: list[str] = []
    print("\n=== Visual Parity Gate (vs. independent Pillow reference) ===", flush=True)
    for eng, frames in all_images.items():
        ious: dict[str, float] = {}
        maes: dict[str, float] = {}
        for f_idx in PARITY_FRAMES:
            ref_arr = np.asarray(ref_frames[f_idx], dtype=np.int16)
            cmp_arr = np.asarray(frames[f_idx], dtype=np.int16)
            rm = ref_arr[:, :, 3] > 16
            cm = cmp_arr[:, :, 3] > 16
            inter_mask = rm & cm
            inter = int(np.count_nonzero(inter_mask))
            union = int(np.count_nonzero(rm | cm))
            iou = inter / union if union > 0 else 0.0
            rgb_mae = (
                float(np.mean(np.abs(ref_arr[inter_mask, :3] - cmp_arr[inter_mask, :3])))
                if inter > 0
                else 255.0
            )
            ious[f"f{f_idx}"] = iou
            maes[f"rgb_mae_f{f_idx}"] = rgb_mae
            if save_diffs:
                save_side_by_side_diff(
                    ref_frames[f_idx],
                    frames[f_idx],
                    rm,
                    cm,
                    ARTIFACTS_DIR / f"diff_ref_vs_{eng}_f{f_idx}.png",
                )
        min_iou = min(ious.values())
        max_mae = max(maes.values())
        stats = {**ious, **maes, "min_iou": min_iou, "max_rgb_mae": max_mae}
        parity_stats[eng] = stats
        passed = min_iou >= PARITY_IOU_THRESHOLD
        status = "PASS" if passed else "FAIL"
        print(
            f"  {eng:<18} | f0={ious['f0']:.4f} | f150={ious['f150']:.4f} | "
            f"f299={ious['f299']:.4f} | min_iou={min_iou:.4f} | max_rgb_mae={max_mae:.2f} [{status}]",
            flush=True,
        )
        if not passed:
            failures.append(f"{eng}: min_iou={min_iou:.4f} < {PARITY_IOU_THRESHOLD:.2f}")

    if failures:
        print(
            "PARITY GATE FAILED (fatal):\n  - " + "\n  - ".join(failures),
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    return parity_stats


def summarize_engine(engine: str, recs: list[dict]) -> dict[str, object]:
    cold = [float(r["cold_load_ms"]) for r in recs]
    means = [float(np.mean(np.asarray(r["frame_ms"], dtype=np.float64))) for r in recs]
    p50s = [float(np.percentile(np.asarray(r["frame_ms"], dtype=np.float64), 50.0)) for r in recs]
    p99s = [float(np.percentile(np.asarray(r["frame_ms"], dtype=np.float64), 99.0)) for r in recs]
    wasm_mb = [float(r.get("wasm_mem_bytes", 0)) / (1024.0 * 1024.0) for r in recs]
    js_mb = [float(r["js_heap_bytes"]) / (1024.0 * 1024.0) for r in recs]
    rss_mb = [float(r["renderer_peak_rss_bytes"]) / (1024.0 * 1024.0) for r in recs]
    min_iou = min(float(r["parity"]["min_iou"]) for r in recs)
    max_mae = max(float(r["parity"]["max_rgb_mae"]) for r in recs)
    mean_med = float(np.median(means))

    return {
        "engine": engine,
        "trials": len(recs),
        "raw_asset_bytes": int(recs[0]["raw_asset_bytes"]),
        "gzip_asset_bytes": int(recs[0]["gzip_asset_bytes"]),
        "runtime_wasm_bytes": int(recs[0]["runtime_wasm_bytes"]),
        "cold_load_ms_min": f"{min(cold):.3f}",
        "cold_load_ms_median": f"{float(np.median(cold)):.3f}",
        "cold_load_ms_max": f"{max(cold):.3f}",
        "mean_ms_min": f"{min(means):.3f}",
        "mean_ms_median": f"{mean_med:.3f}",
        "mean_ms_max": f"{max(means):.3f}",
        "p50_ms_median": f"{float(np.median(p50s)):.3f}",
        "p99_ms_median": f"{float(np.median(p99s)):.3f}",
        "sustained_fps_median": f"{1000.0 / mean_med:.1f}",
        "wasm_mem_mb_median": f"{float(np.median(wasm_mb)):.3f}",
        "js_heap_mb_median": f"{float(np.median(js_mb)):.3f}",
        "peak_rss_mb_median": f"{float(np.median(rss_mb)):.3f}",
        "parity_iou_min": f"{min_iou:.4f}",
        "parity_rgb_mae_max": f"{max_mae:.2f}",
    }


def print_markdown_table(rows: list[dict[str, object]]) -> None:
    print("\n### `browser_results_v1.csv`\n")
    print("| " + " | ".join(CSV_COLUMNS) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(CSV_COLUMNS) - 1)) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in CSV_COLUMNS) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run browser_webgl2_v1 benchmark suite.")
    parser.add_argument("--trials", type=int, default=5, help="Number of repeated trials (default: 5).")
    args = parser.parse_args()

    if args.trials < 1:
        raise ValueError("--trials must be >= 1")

    ensure_assets()
    manifest = json.loads((ASSETS_DIR / "scene_manifest_v1.json").read_text(encoding="utf-8"))
    geo_wasm_bytes = (WEB_DIR / "geokernel.wasm").stat().st_size
    thorvg_wasm_path = BENCH_DIR / "node_modules" / "@thorvg" / "webcanvas" / "dist" / "thorvg.wasm"
    if not thorvg_wasm_path.is_file():
        raise FileNotFoundError(
            f"Missing {thorvg_wasm_path}. Run `npm install` inside {BENCH_DIR} first."
        )
    thorvg_wasm_bytes = thorvg_wasm_path.stat().st_size

    print("Rendering independent reference frames (0, 150, 299) via independent_reference.py...", flush=True)
    ref_frames = independent_reference.render_reference_frames(PARITY_FRAMES)

    httpd, port = start_static_server(BENCH_DIR)
    print(f"Static HTTP server listening on http://127.0.0.1:{port}/", flush=True)

    contenders = [
        ("geo_wasm_webgl2", "web/geo.html", "scene_v1.geo", geo_wasm_bytes),
        ("thorvg_webgl2", "web/thorvg.html", "scene_v1.lottie", thorvg_wasm_bytes),
        ("lottie_web_canvas", "web/lottie_canvas.html", "scene_v1.json", 0),
        ("dom_svg", "web/svg.html", "scene_v1.svg", 0),
    ]

    all_trial_records: list[dict] = []
    by_engine: dict[str, list[dict]] = {eng: [] for eng, _, _, _ in contenders}

    try:
        for trial in range(args.trials):
            order = list(contenders)
            random.Random(BASE_SEED + trial).shuffle(order)
            print(
                f"\n=== Trial {trial + 1}/{args.trials} (order: {[x[0] for x in order]}) ===",
                flush=True,
            )
            trial_images: dict[str, dict[int, Image.Image]] = {}
            trial_recs: dict[str, dict] = {}
            for engine, page_path, asset_name, wasm_sz in order:
                rec, imgs = run_browser_contender(port, engine, page_path, asset_name, wasm_sz, manifest)
                rec["trial"] = trial
                trial_images[engine] = imgs
                trial_recs[engine] = rec

            parity_stats = verify_parity(ref_frames, trial_images, save_diffs=(trial == 0))
            for engine, rec in trial_recs.items():
                rec["parity"] = parity_stats[engine]
                all_trial_records.append(rec)
                by_engine[engine].append(rec)
    finally:
        httpd.shutdown()

    rows = [summarize_engine(eng, by_engine[eng]) for eng, _, _, _ in contenders]

    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    telemetry_payload = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
        },
        "trials": args.trials,
        "parity_reference": "independent_reference.py (2x supersampled Pillow ImageDraw from gen_scene_v1)",
        "records": all_trial_records,
    }
    with gzip.open(RAW_JSON_GZ_PATH, "wt", encoding="utf-8") as fh:
        json.dump(telemetry_payload, fh)

    print_markdown_table(rows)
    print(f"\nWrote CSV: {CSV_PATH}")
    print(f"Wrote raw telemetry: {RAW_JSON_GZ_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
