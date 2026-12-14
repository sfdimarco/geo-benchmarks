#!/usr/bin/env python3
"""
NEW CODE: Three-arm (+ block-downsized control) tokenization experiment for Geo's 4-bit occupancy pyramid.

Dataset:
  - osunlp/Multimodal-Mind2Web (revision SHA: 1b4c6a8cf9f77b7a5e0d641959935c80c4a05889)
  - Splits: test_task (177 tasks), test_website (142 tasks), test_domain (694 tasks) -> 1,013 total;
    first 1,000 trajectories selected deterministically by (split, annotation_id).
  - Plain disclosure: Multimodal-Mind2Web screenshots are full-page 1280-px-wide captures (variable
    height), not fixed 1920x1080 viewport frames. This script explicitly records the per-step share
    of changed 32x32 tiles across all trajectories.

Model:
  - Qwen/Qwen2.5-VL-7B-Instruct (revision SHA: cc594898137f460bfe9f0759e9844b3ce807cfb5)
  - Greedy decoding (do_sample=False), identical prompt template and frames across all arms.

Arms:
  - uniform_grid: standard Qwen2.5-VL full-frame smart_resize input.
  - geo_quadtree: Geo 4-bit occupancy pyramid (C ABI in libgeo_pyramid_adapter.so) with min_depth=2
    and fixed area-linear downsizing rule for merged regions (depth < 5).
  - changed_tile_skip_raw: exact same 32x32 change mask, no quadtree, no downsizing.
  - changed_tile_skip_downsized: exact same 32x32 change mask, no quadtree, greedy row-major square
    coalescing (side in {8,4,2,1}) using the exact same downsizing rule as geo_quadtree.

Mandatory sanity check:
  - Runs geo_quadtree with min_depth=5 (leaves only) vs changed_tile_skip_raw and asserts exact
    visual-token-count equality on every checked frame. Exits non-zero if any discrepancy occurs.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DATASET_ID = "osunlp/Multimodal-Mind2Web"
DATASET_REVISION = "1b4c6a8cf9f77b7a5e0d641959935c80c4a05889"
DATASET_SPLITS = ("test_task", "test_website", "test_domain")

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

GRID_DIM = 32
NUM_LEAVES = GRID_DIM * GRID_DIM  # 1,024
PATCH_FACTOR = 28  # Qwen2.5-VL: patch_size=14 * spatial_merge_size=2
MIN_CROP_PIXELS = PATCH_FACTOR * PATCH_FACTOR  # 784 (1 visual token)
FULL_MIN_PIXELS = 256 * PATCH_FACTOR * PATCH_FACTOR
FULL_MAX_PIXELS = 1280 * PATCH_FACTOR * PATCH_FACTOR
BASE_SEED = 0x6E057A7E

SYSTEM_PROMPT = (
    "You are a GUI web agent. Given the user's task, previous actions, and the current page "
    "visuals (either a full screenshot or changed-region crops labeled with their pixel box "
    "[x0,y0,x1,y1] in full-page coordinates), predict the next single action as strict JSON:\n"
    '{"op": "CLICK"|"TYPE"|"SELECT", "x": <int>, "y": <int>, "value": "<string>"}'
)


# ---------------------------------------------------------------------------
# NEW CODE: ctypes wrapper around verified C ABI in geo-pyramid-adapter/src/lib.rs
# ---------------------------------------------------------------------------
class GeoPyramidAdapter:
    """Thin ctypes binding over libgeo_pyramid_adapter.{so,dll,dylib}."""

    def __init__(self, lib_path: Path) -> None:
        if not lib_path.is_file():
            raise FileNotFoundError(f"Adapter shared library not found: {lib_path}")
        self.lib_path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        lib.geo_pyramid_new.restype = ctypes.c_void_p
        lib.geo_pyramid_free.argtypes = [ctypes.c_void_p]
        lib.geo_pyramid_reset.argtypes = [ctypes.c_void_p]
        lib.geo_pyramid_set_leaf.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint8,
        ]
        lib.geo_pyramid_set_leaf.restype = ctypes.c_uint8
        lib.geo_pyramid_masks_ptr.argtypes = [ctypes.c_void_p]
        lib.geo_pyramid_masks_ptr.restype = ctypes.POINTER(ctypes.c_uint8)
        lib.geo_pyramid_active_leaves.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.geo_pyramid_active_leaves.restype = ctypes.c_size_t
        lib.geo_pyramid_emit_regions.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.geo_pyramid_emit_regions.restype = ctypes.c_size_t
        self._lib = lib
        self._ptr = lib.geo_pyramid_new()
        if not self._ptr:
            raise RuntimeError("geo_pyramid_new returned NULL")
        self._rect_buf = (ctypes.c_uint32 * (3 * NUM_LEAVES))()

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.geo_pyramid_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.geo_pyramid_reset(self._ptr)

    def set_leaf(self, tx: int, ty: int, active: int) -> int:
        return int(self._lib.geo_pyramid_set_leaf(self._ptr, tx, ty, active))

    def emit_regions(self, min_depth: int) -> list[tuple[int, int, int]]:
        count = int(
            self._lib.geo_pyramid_emit_regions(
                self._ptr, min_depth, self._rect_buf, NUM_LEAVES
            )
        )
        return [
            (
                int(self._rect_buf[3 * i]),
                int(self._rect_buf[3 * i + 1]),
                int(self._rect_buf[3 * i + 2]),
            )
            for i in range(count)
        ]


# ---------------------------------------------------------------------------
# NEW CODE: Frame-to-32x32 grid mapping, shared pixel-diff change mask, and
#           deterministic fixed downsizing rule for merged blocks.
# ---------------------------------------------------------------------------
def grid_edges(length: int, dim: int = GRID_DIM) -> list[int]:
    """Deterministic integer pixel boundaries mapping [0, length] onto dim tiles."""
    return [int(round(i * length / dim)) for i in range(dim + 1)]


def compute_change_mask(
    curr_rgb: np.ndarray, prev_rgb: np.ndarray, tau: int
) -> np.ndarray:
    """
    Shared change mask for arms (b) and (c).
    Returns bool[32, 32] where [ty, tx] is True iff max_abs_diff > tau (or tile extends
    past previous frame dimensions when full-page height changes between web steps).
    """
    h, w = curr_rgb.shape[:2]
    ph, pw = prev_rgb.shape[:2]
    xs = grid_edges(w, GRID_DIM)
    ys = grid_edges(h, GRID_DIM)

    ov_h = min(h, ph)
    ov_w = min(w, pw)
    diff_ov = np.abs(
        curr_rgb[:ov_h, :ov_w].astype(np.int16) - prev_rgb[:ov_h, :ov_w].astype(np.int16)
    )

    changed = np.zeros((GRID_DIM, GRID_DIM), dtype=bool)
    for ty in range(GRID_DIM):
        y0, y1 = ys[ty], ys[ty + 1]
        for tx in range(GRID_DIM):
            x0, x1 = xs[tx], xs[tx + 1]
            if x1 <= x0 or y1 <= y0:
                continue
            if x1 > pw or y1 > ph:
                changed[ty, tx] = True
            else:
                if int(diff_ov[y0:y1, x0:x1].max()) > tau:
                    changed[ty, tx] = True
    return changed


def resize_region_crop(
    img: Image.Image,
    box: tuple[int, int, int, int],
    side_leaves: int,
    apply_downsizing: bool,
    smart_resize_fn,
) -> Image.Image:
    """
    Fixed, written-down downsizing rule shared identically by arms (b) and (c_downsized):
      - side_leaves == 1 (or apply_downsizing=False): keep native tile pixel area snapped to
        multiples of 28 via smart_resize(h, w, min_pixels=28*28, max_pixels=max(28*28, h*w)).
      - side_leaves > 1 and apply_downsizing=True (a merged s x s leaf block): cap pixel budget
        at max(28*28, round((h * w) / side_leaves)), i.e. linear in side_leaves rather than
        quadratic in area, snapped to multiples of 28 via smart_resize.
    """
    x0, y0, x1, y1 = box
    crop = img.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
    cw, ch = crop.size
    if apply_downsizing and side_leaves > 1:
        max_px = max(MIN_CROP_PIXELS, int(round((cw * ch) / side_leaves)))
    else:
        max_px = max(MIN_CROP_PIXELS, cw * ch)
    rh, rw = smart_resize_fn(
        ch, cw, factor=PATCH_FACTOR, min_pixels=MIN_CROP_PIXELS, max_pixels=max_px
    )
    if (rw, rh) != (cw, ch):
        crop = crop.resize((rw, rh), Image.Resampling.BICUBIC)
    return crop


def build_arm_inputs(
    arm: str,
    curr_img: Image.Image,
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray | None,
    adapter: GeoPyramidAdapter,
    tau: int,
    min_depth: int,
    smart_resize_fn,
) -> tuple[list[tuple[tuple[int, int, int, int], Image.Image]], int, int]:
    """
    Build visual crops for one frame under the chosen arm.
    Returns: ([(box, PIL.Image), ...], changed_tile_count, emitted_region_count).
    """
    w, h = curr_img.size
    if arm == "uniform_grid" or prev_rgb is None:
        rh, rw = smart_resize_fn(
            h, w, factor=PATCH_FACTOR, min_pixels=FULL_MIN_PIXELS, max_pixels=FULL_MAX_PIXELS
        )
        full = curr_img if (rw, rh) == (w, h) else curr_img.resize((rw, rh), Image.Resampling.BICUBIC)
        changed_cnt = NUM_LEAVES if prev_rgb is None else -1
        return [((0, 0, w, h), full)], changed_cnt, 1

    changed = compute_change_mask(curr_rgb, prev_rgb, tau=tau)
    changed_cnt = int(changed.sum())
    xs = grid_edges(w, GRID_DIM)
    ys = grid_edges(h, GRID_DIM)

    if changed_cnt == 0:
        return [], 0, 0

    crops: list[tuple[tuple[int, int, int, int], Image.Image]] = []

    if arm == "geo_quadtree":
        adapter.reset()
        ys_idx, xs_idx = np.nonzero(changed)
        for ty, tx in zip(ys_idx.tolist(), xs_idx.tolist()):
            adapter.set_leaf(tx, ty, 1)
        regions = adapter.emit_regions(min_depth)
        for depth, tx, ty in regions:
            shift = 5 - depth
            side = 1 << shift
            lx0 = tx << shift
            ly0 = ty << shift
            box = (xs[lx0], ys[ly0], xs[lx0 + side], ys[ly0 + side])
            crop = resize_region_crop(
                curr_img,
                box,
                side_leaves=side,
                apply_downsizing=(depth < 5),
                smart_resize_fn=smart_resize_fn,
            )
            crops.append((box, crop))
        return crops, changed_cnt, len(crops)

    if arm == "changed_tile_skip_raw":
        ys_idx, xs_idx = np.nonzero(changed)
        for ty, tx in zip(ys_idx.tolist(), xs_idx.tolist()):
            box = (xs[tx], ys[ty], xs[tx + 1], ys[ty + 1])
            crop = resize_region_crop(
                curr_img,
                box,
                side_leaves=1,
                apply_downsizing=False,
                smart_resize_fn=smart_resize_fn,
            )
            crops.append((box, crop))
        return crops, changed_cnt, len(crops)

    if arm == "changed_tile_skip_downsized":
        # Non-quadtree greedy row-major maximal square coalescing using the exact same allowed
        # block sizes as min_depth (side in {2^(5-min_depth), ..., 2, 1}) and exact same downsizing.
        rem = changed.copy()
        max_side = 1 << (5 - min_depth)
        sides = []
        s = max_side
        while s >= 1:
            sides.append(s)
            s //= 2
        for side in sides:
            for ty in range(0, GRID_DIM - side + 1):
                for tx in range(0, GRID_DIM - side + 1):
                    if rem[ty : ty + side, tx : tx + side].all():
                        rem[ty : ty + side, tx : tx + side] = False
                        box = (xs[tx], ys[ty], xs[tx + side], ys[ty + side])
                        crop = resize_region_crop(
                            curr_img,
                            box,
                            side_leaves=side,
                            apply_downsizing=(side > 1),
                            smart_resize_fn=smart_resize_fn,
                        )
                        crops.append((box, crop))
        return crops, changed_cnt, len(crops)

    raise ValueError(f"Unknown arm: {arm}")


# ---------------------------------------------------------------------------
# NEW CODE: Prompt assembly, action parsing, and Multimodal-Mind2Web metrics
# ---------------------------------------------------------------------------
def build_messages(
    task: str,
    prev_actions: list[str],
    frame_size: tuple[int, int],
    crops: list[tuple[tuple[int, int, int, int], Image.Image]],
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    w, h = frame_size
    hist = "\n".join(prev_actions[-5:]) if prev_actions else "(none)"
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Task: {task}\n"
                f"Page size: {w}x{h} px\n"
                f"Previous actions:\n{hist}\n"
                f"Visual inputs ({len(crops)} region(s)):"
            ),
        }
    ]
    images: list[Image.Image] = []
    for box, crop in crops:
        x0, y0, x1, y1 = box
        content.append({"type": "text", "text": f"[{x0},{y0},{x1},{y1}]"})
        content.append({"type": "image"})
        images.append(crop)
    if not crops:
        content.append({"type": "text", "text": "(no pixels changed since previous frame)"})
    content.append(
        {
            "type": "text",
            "text": 'Respond with JSON only: {"op":"CLICK|TYPE|SELECT","x":int,"y":int,"value":"str"}',
        }
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    return messages, images


def parse_ground_truth(row: dict[str, Any]) -> tuple[str, str, list[tuple[float, float, float, float]]]:
    op_raw = row["operation"]
    op_obj = json.loads(op_raw) if isinstance(op_raw, str) else op_raw
    gt_op = str(op_obj.get("op", "")).strip().upper()
    gt_val = str(op_obj.get("value", "")).strip()

    boxes: list[tuple[float, float, float, float]] = []
    for cand_raw in row.get("pos_candidates", []) or []:
        cand = json.loads(cand_raw) if isinstance(cand_raw, str) else cand_raw
        attrs_raw = cand.get("attributes", "{}")
        attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) else attrs_raw
        rect = attrs.get("bounding_box_rect")
        if isinstance(rect, str) and rect.count(",") == 3:
            x, y, bw, bh = [float(v) for v in rect.split(",")]
            boxes.append((x, y, x + bw, y + bh))
    return gt_op, gt_val, boxes


def parse_prediction(text: str) -> tuple[str, float, float, str]:
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return "", -1.0, -1.0, ""
    try:
        obj = json.loads(m.group(0))
        op = str(obj.get("op", "")).strip().upper()
        x = float(obj.get("x", -1.0))
        y = float(obj.get("y", -1.0))
        val = str(obj.get("value", "")).strip()
        return op, x, y, val
    except Exception:
        return "", -1.0, -1.0, ""


def compute_op_f1(pred_op: str, pred_val: str, gt_op: str, gt_val: str) -> float:
    pred_toks = f"{pred_op} {pred_val}".strip().lower().split()
    gt_toks = f"{gt_op} {gt_val}".strip().lower().split()
    if not pred_toks and not gt_toks:
        return 1.0
    if not pred_toks or not gt_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(gt_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def score_step(
    pred_op: str,
    pred_x: float,
    pred_y: float,
    pred_val: str,
    gt_op: str,
    gt_val: str,
    gt_boxes: list[tuple[float, float, float, float]],
) -> tuple[int, int, float, int]:
    has_gt = 1 if gt_boxes else 0
    elem_ok = 0
    if has_gt:
        for x0, y0, x1, y1 in gt_boxes:
            if x0 <= pred_x <= x1 and y0 <= pred_y <= y1:
                elem_ok = 1
                break
    op_f1 = compute_op_f1(pred_op, pred_val, gt_op, gt_val)
    step_ok = 1 if (has_gt and elem_ok == 1 and op_f1 == 1.0) else 0
    return has_gt, elem_ok, op_f1, step_ok


def count_visual_tokens(inputs: dict[str, Any]) -> int:
    grid = inputs.get("image_grid_thw")
    if grid is None:
        return 0
    # Qwen2.5-VL merges 2x2 patches (spatial_merge_size=2): tokens = sum(t * (h/2) * (w/2))
    g = grid.detach().cpu().numpy()
    return int(np.sum(g[:, 0] * (g[:, 1] // 2) * (g[:, 2] // 2)))


# ---------------------------------------------------------------------------
# NEW CODE: Mandatory leaves-only sanity check (geo min_depth=5 == skip_raw)
# ---------------------------------------------------------------------------
def run_sanity_check(
    trajectories: list[tuple[str, str, list[dict[str, Any]]]],
    adapter: GeoPyramidAdapter,
    processor: Any,
    smart_resize_fn,
    tau: int,
    max_steps_to_check: int = 25,
) -> dict[str, Any]:
    checked = 0
    for split, ann_id, steps in trajectories:
        prev_rgb = None
        for step_idx, row in enumerate(steps):
            img = row["screenshot"].convert("RGB")
            curr_rgb = np.asarray(img, dtype=np.uint8)
            if step_idx > 0 and prev_rgb is not None:
                crops_geo, cnt_g, reg_g = build_arm_inputs(
                    "geo_quadtree", img, curr_rgb, prev_rgb, adapter, tau, 5, smart_resize_fn
                )
                crops_raw, cnt_r, reg_r = build_arm_inputs(
                    "changed_tile_skip_raw", img, curr_rgb, prev_rgb, adapter, tau, 5, smart_resize_fn
                )
                if cnt_g != cnt_r or reg_g != reg_r:
                    raise RuntimeError(
                        f"SANITY CHECK FAILED on {split}/{ann_id} step {step_idx}: "
                        f"geo(min_depth=5) count=({cnt_g},{reg_g}) != skip_raw count=({cnt_r},{reg_r})"
                    )
                task = str(row["confirmed_task"])
                prev_acts = list(row.get("action_reprs", [])[:step_idx])
                m_g, imgs_g = build_messages(task, prev_acts, img.size, crops_geo)
                m_r, imgs_r = build_messages(task, prev_acts, img.size, crops_raw)
                txt_g = processor.apply_chat_template(m_g, tokenize=False, add_generation_prompt=True)
                txt_r = processor.apply_chat_template(m_r, tokenize=False, add_generation_prompt=True)
                in_g = processor(text=[txt_g], images=imgs_g or None, return_tensors="pt")
                in_r = processor(text=[txt_r], images=imgs_r or None, return_tensors="pt")
                vt_g = count_visual_tokens(in_g)
                vt_r = count_visual_tokens(in_r)
                if vt_g != vt_r:
                    raise RuntimeError(
                        f"SANITY CHECK FAILED on {split}/{ann_id} step {step_idx}: "
                        f"visual_tokens geo(min_depth=5)={vt_g} != skip_raw={vt_r}"
                    )
                checked += 1
                if checked >= max_steps_to_check:
                    return {"status": "PASS", "frames_checked": checked}
            prev_rgb = curr_rgb
    return {"status": "PASS", "frames_checked": checked}


def read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_env(results_dir: Path, adapter_lib: Path, gpu_name: str) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    def cmd_out(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=repo_root, text=True).strip()
        except Exception:
            return "unavailable"

    env_data = {
        "os": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_model": read_cpu_model(),
        "gpu_model": gpu_name,
        "python": sys.version.split()[0],
        "rustc": cmd_out(["rustc", "--version"]),
        "cargo": cmd_out(["cargo", "--version"]),
        "git_head": cmd_out(["git", "rev-parse", "HEAD"]),
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_splits": list(DATASET_SPLITS),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "adapter_lib": str(adapter_lib),
        "adapter_lib_sha256": sha256_file(adapter_lib),
        "adapter_cargo_lock_sha256": sha256_file(
            repo_root / "tokenization_bench" / "geo-pyramid-adapter" / "Cargo.lock"
        ),
        "requirements_lock_sha256": sha256_file(
            repo_root / "tokenization_bench" / "requirements.lock"
        ),
    }
    (results_dir / "env.json").write_text(json.dumps(env_data, indent=2), encoding="utf-8")
    return env_data


def load_trajectories(max_trajectories: int) -> list[tuple[str, str, list[dict[str, Any]]]]:
    from datasets import load_dataset

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for split in DATASET_SPLITS:
        ds = load_dataset(DATASET_ID, split=split, revision=DATASET_REVISION)
        for row in ds:
            grouped[(split, str(row["annotation_id"]))].append(row)

    ordered_keys = sorted(grouped.keys())[:max_trajectories]
    out: list[tuple[str, str, list[dict[str, Any]]]] = []
    for key in ordered_keys:
        steps = sorted(grouped[key], key=lambda r: int(r["target_action_index"]))
        out.append((key[0], key[1], steps))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Geo 3-arm (+downsized control) tokenization benchmark.")
    parser.add_argument(
        "--adapter-lib",
        type=Path,
        default=Path(__file__).resolve().parent
        / "geo-pyramid-adapter"
        / "target"
        / "release"
        / ("geo_pyramid_adapter.dll" if os.name == "nt" else "libgeo_pyramid_adapter.so"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-trajectories", type=int, default=1000)
    parser.add_argument("--tau", type=int, default=8)
    parser.add_argument("--min-depth", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from qwen_vl_utils import smart_resize
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "none (CPU)"
    env_info = capture_env(args.results_dir, args.adapter_lib, gpu_name)

    adapter = GeoPyramidAdapter(args.adapter_lib)
    try:
        print(f"Loading {DATASET_ID}@{DATASET_REVISION} (first {args.max_trajectories} test trajectories)...", flush=True)
        trajectories = load_trajectories(args.max_trajectories)
        total_frames = sum(len(steps) for _, _, steps in trajectories)
        print(f"Loaded {len(trajectories)} trajectories ({total_frames} frames).", flush=True)

        print(f"Loading {MODEL_ID}@{MODEL_REVISION} on {device} ({gpu_name})...", flush=True)
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        model.eval()

        print("Running mandatory sanity check: geo_quadtree(min_depth=5) == changed_tile_skip_raw...", flush=True)
        sanity = run_sanity_check(trajectories, adapter, processor, smart_resize, tau=args.tau)
        print(f"Sanity check: {sanity}", flush=True)

        arms = [
            "uniform_grid",
            "geo_quadtree",
            "changed_tile_skip_raw",
            "changed_tile_skip_downsized",
        ]

        per_trial_metrics: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
        all_changed_shares: list[float] = []

        frame_fields = [
            "trial",
            "arm",
            "split",
            "annotation_id",
            "step_idx",
            "width",
            "height",
            "changed_tiles",
            "changed_tile_share",
            "emitted_regions",
            "visual_tokens",
            "total_input_tokens",
            "cpu_frontend_ms",
            "gpu_inference_ms",
            "has_gt_bbox",
            "element_correct",
            "op_f1",
            "step_success",
        ]

        for trial in range(args.trials):
            arm_order = list(arms)
            random.Random(BASE_SEED + trial).shuffle(arm_order)
            raw_path = args.results_dir / f"per_frame_trial_{trial}.csv.gz"
            print(f"\n=== Trial {trial + 1}/{args.trials} (order: {arm_order}) ===", flush=True)

            with gzip.open(raw_path, "wt", newline="", encoding="utf-8") as gz_fh:
                writer = csv.DictWriter(gz_fh, fieldnames=frame_fields)
                writer.writeheader()

                for arm in arm_order:
                    vis_toks: list[int] = []
                    tot_toks_by_task: dict[str, int] = defaultdict(int)
                    cpu_ms_list: list[float] = []
                    gpu_ms_list: list[float] = []
                    gt_steps = 0
                    elem_hits = 0
                    op_f1_sum = 0.0
                    step_hits = 0

                    for split, ann_id, steps in trajectories:
                        prev_rgb = None
                        for step_idx, row in enumerate(steps):
                            img = row["screenshot"].convert("RGB")
                            curr_rgb = np.asarray(img, dtype=np.uint8)
                            gt_op, gt_val, gt_boxes = parse_ground_truth(row)
                            task = str(row["confirmed_task"])
                            prev_acts = list(row.get("action_reprs", [])[:step_idx])

                            # Timed CPU front-end: diff + pyramid update + region emit + crop/resize (excludes disk I/O).
                            t_cpu0 = time.perf_counter_ns()
                            crops, changed_cnt, reg_cnt = build_arm_inputs(
                                arm,
                                img,
                                curr_rgb,
                                prev_rgb,
                                adapter,
                                tau=args.tau,
                                min_depth=args.min_depth,
                                smart_resize_fn=smart_resize,
                            )
                            t_cpu1 = time.perf_counter_ns()
                            cpu_ms = (t_cpu1 - t_cpu0) / 1e6

                            share = (changed_cnt / NUM_LEAVES) if (step_idx > 0 and changed_cnt >= 0) else -1.0
                            if trial == 0 and arm == "geo_quadtree" and share >= 0.0:
                                all_changed_shares.append(share)

                            msgs, pil_imgs = build_messages(task, prev_acts, img.size, crops)
                            prompt_txt = processor.apply_chat_template(
                                msgs, tokenize=False, add_generation_prompt=True
                            )
                            inputs = processor(
                                text=[prompt_txt],
                                images=pil_imgs or None,
                                return_tensors="pt",
                            )
                            v_tok = count_visual_tokens(inputs)
                            t_tok = int(inputs["input_ids"].shape[1])

                            inputs_dev = {k: v.to(device) for k, v in inputs.items()}
                            if device == "cuda":
                                torch.cuda.synchronize()
                            t_gpu0 = time.perf_counter_ns()
                            with torch.no_grad():
                                out_ids = model.generate(
                                    **inputs_dev,
                                    do_sample=False,
                                    max_new_tokens=args.max_new_tokens,
                                )
                            if device == "cuda":
                                torch.cuda.synchronize()
                            t_gpu1 = time.perf_counter_ns()
                            gpu_ms = (t_gpu1 - t_gpu0) / 1e6

                            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
                            pred_txt = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                            p_op, p_x, p_y, p_val = parse_prediction(pred_txt)
                            has_gt, elem_ok, op_f1, step_ok = score_step(
                                p_op, p_x, p_y, p_val, gt_op, gt_val, gt_boxes
                            )

                            vis_toks.append(v_tok)
                            tot_toks_by_task[f"{split}/{ann_id}"] += t_tok
                            cpu_ms_list.append(cpu_ms)
                            gpu_ms_list.append(gpu_ms)
                            if has_gt:
                                gt_steps += 1
                                elem_hits += elem_ok
                                op_f1_sum += op_f1
                                step_hits += step_ok

                            writer.writerow(
                                {
                                    "trial": trial,
                                    "arm": arm,
                                    "split": split,
                                    "annotation_id": ann_id,
                                    "step_idx": step_idx,
                                    "width": img.size[0],
                                    "height": img.size[1],
                                    "changed_tiles": changed_cnt,
                                    "changed_tile_share": f"{share:.6f}" if share >= 0.0 else "",
                                    "emitted_regions": reg_cnt,
                                    "visual_tokens": v_tok,
                                    "total_input_tokens": t_tok,
                                    "cpu_frontend_ms": f"{cpu_ms:.4f}",
                                    "gpu_inference_ms": f"{gpu_ms:.3f}",
                                    "has_gt_bbox": has_gt,
                                    "element_correct": elem_ok,
                                    "op_f1": f"{op_f1:.4f}",
                                    "step_success": step_ok,
                                }
                            )
                            prev_rgb = curr_rgb

                    v_arr = np.asarray(vis_toks, dtype=np.float64)
                    c_arr = np.asarray(cpu_ms_list, dtype=np.float64)
                    g_arr = np.asarray(gpu_ms_list, dtype=np.float64)
                    task_tok_arr = np.asarray(list(tot_toks_by_task.values()), dtype=np.float64)
                    denom = max(1, gt_steps)

                    per_trial_metrics[arm].append(
                        {
                            "mean_vis_tokens": float(v_arr.mean()),
                            "p99_vis_tokens": float(np.percentile(v_arr, 99.0)),
                            "cpu_mean_ms": float(c_arr.mean()),
                            "cpu_p99_ms": float(np.percentile(c_arr, 99.0)),
                            "cpu_batch_ms": float(c_arr.sum()),
                            "element_acc": elem_hits / denom,
                            "op_f1": op_f1_sum / denom,
                            "step_sr": step_hits / denom,
                            "gpu_mean_ms": float(g_arr.mean()),
                            "mean_tokens_per_task": float(task_tok_arr.mean()),
                        }
                    )

        # Write summary.csv and summary.md
        summary_rows = []
        for arm in arms:
            ms = per_trial_metrics[arm]
            def spread(key: str) -> tuple[float, float, float]:
                vals = [m[key] for m in ms]
                return float(min(vals)), float(np.median(vals)), float(max(vals))

            row = {"arm": arm, "trials": len(ms)}
            for k in (
                "mean_vis_tokens",
                "p99_vis_tokens",
                "cpu_mean_ms",
                "cpu_p99_ms",
                "cpu_batch_ms",
                "element_acc",
                "op_f1",
                "step_sr",
                "gpu_mean_ms",
                "mean_tokens_per_task",
            ):
                lo, med, hi = spread(k)
                row[f"{k}_min"] = f"{lo:.4f}"
                row[f"{k}_median"] = f"{med:.4f}"
                row[f"{k}_max"] = f"{hi:.4f}"
            summary_rows.append(row)

        summary_csv = args.results_dir / "summary.csv"
        with summary_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        cs = np.asarray(all_changed_shares, dtype=np.float64)
        share_dist = (
            {
                "steps_t_gt_0": int(cs.size),
                "min": float(cs.min()),
                "p25": float(np.percentile(cs, 25)),
                "median": float(np.median(cs)),
                "mean": float(cs.mean()),
                "p75": float(np.percentile(cs, 75)),
                "p99": float(np.percentile(cs, 99)),
                "max": float(cs.max()),
            }
            if cs.size > 0
            else {}
        )
        (args.results_dir / "changed_tile_share.json").write_text(
            json.dumps(share_dist, indent=2), encoding="utf-8"
        )

        md_lines = [
            "# Tokenization Benchmark Results",
            "",
            f"- Dataset: `{DATASET_ID}` @ `{DATASET_REVISION}` (first {len(trajectories)} trajectories across `{', '.join(DATASET_SPLITS)}`)",
            f"- Model: `{MODEL_ID}` @ `{MODEL_REVISION}` (greedy decoding)",
            f"- CPU: `{env_info['cpu_model']}` | GPU: `{env_info['gpu_model']}` | OS: `{env_info['os']}`",
            f"- Sanity check (`geo_quadtree min_depth=5 == changed_tile_skip_raw`): `{sanity}`",
            f"- Changed-tile share distribution (t > 0): `{json.dumps(share_dist)}`",
            "",
            "| Arm | Trials | Mean Visual Tokens/Frame (min/med/max) | P99 Visual Tokens/Frame (min/med/max) | CPU Front-End Mean ms (min/med/max) | CPU Front-End P99 ms (min/med/max) | Element Acc (min/med/max) | Step SR (min/med/max) | Inference ms/Step (min/med/max) | Tokens/Task (min/med/max) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in summary_rows:
            md_lines.append(
                f"| `{r['arm']}` | {r['trials']} | "
                f"{r['mean_vis_tokens_min']} / {r['mean_vis_tokens_median']} / {r['mean_vis_tokens_max']} | "
                f"{r['p99_vis_tokens_min']} / {r['p99_vis_tokens_median']} / {r['p99_vis_tokens_max']} | "
                f"{r['cpu_mean_ms_min']} / {r['cpu_mean_ms_median']} / {r['cpu_mean_ms_max']} | "
                f"{r['cpu_p99_ms_min']} / {r['cpu_p99_ms_median']} / {r['cpu_p99_ms_max']} | "
                f"{r['element_acc_min']} / {r['element_acc_median']} / {r['element_acc_max']} | "
                f"{r['step_sr_min']} / {r['step_sr_median']} / {r['step_sr_max']} | "
                f"{r['gpu_mean_ms_min']} / {r['gpu_mean_ms_median']} / {r['gpu_mean_ms_max']} | "
                f"{r['mean_tokens_per_task_min']} / {r['mean_tokens_per_task_median']} / {r['mean_tokens_per_task_max']} |"
            )
        (args.results_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\nWrote {summary_csv} and {args.results_dir / 'summary.md'}", flush=True)
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
