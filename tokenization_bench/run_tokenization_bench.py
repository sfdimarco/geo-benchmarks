#!/usr/bin/env python3
"""
NEW CODE: Pre-registered tokenization experiment harness for Geo's 4-bit occupancy pyramid.

Round 3 hardened protocol (adapter C ABI in geo-pyramid-adapter/src/lib.rs used as-is):
  1. Shared per-step same-page subset flag computed once from the shared change mask and applied
     to every arm, including uniform_grid.
  2. Holm-Bonferroni multiple-comparison correction across all 12 exact McNemar tests
     (3 non-baseline arms x 2 metrics x 2 populations); both raw p and adjusted p reported.
  3. Strict PREREG.json integrity (SHA256 checked against PREREG.json.sha256) and CLI validation
     for every pinned parameter: base_seed, arms (exact list & order), alpha, correction method,
     subset threshold, dataset revision, model revision, trials, max_trajectories, tau, min_depth,
     and max_new_tokens. Any mismatch exits with code 2 before model loading.
  4. Records both padded_tokens (headline, what the model pays) and content_tokens (unpadded
     content area / 784) plus padding overhead ratio per step for every arm.
  5. Exact full-page coordinate mapping rejecting clicks inside black 28-px padding and missing
     region indices when 2+ regions exist (pre-registered as misses).
  6. Full-corpus sanity check covering EVERY t > 0 frame: both arms returning 0 crops counts as an
     explicit PASS (zero_change_frames_checked); one zero and one non-zero fails; box & token
     mismatches fail; 0 total frames fails.
  7. Honest disclosures in summary.md: mock processor in tests, Linux not yet run, greedy decoding
     uses Trial 0 only for McNemar while 5 trials measure timing, and CPU timing is Python-dominated.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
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

GRID_DIM = 32
NUM_LEAVES = GRID_DIM * GRID_DIM  # 1,024
PATCH_FACTOR = 28  # Qwen2.5-VL: patch_size=14 * spatial_merge_size=2
MIN_CROP_PIXELS = PATCH_FACTOR * PATCH_FACTOR  # 784 (1 visual token)
FULL_MIN_PIXELS = 256 * PATCH_FACTOR * PATCH_FACTOR
FULL_MAX_PIXELS = 1280 * PATCH_FACTOR * PATCH_FACTOR  # 1,003,520
BASE_SEED = 0x6E057A7E  # 1845852798
DEFAULT_PREREG_PATH = Path(__file__).resolve().parent / "PREREG.json"
DEFAULT_PREREG_SHA256_PATH = Path(__file__).resolve().parent / "PREREG.json.sha256"

SYSTEM_PROMPT = (
    "You are a GUI web agent. Given the user's task, previous actions, and one or more numbered "
    "visual regions labeled with their full-page pixel box [x0,y0,x1,y1] and received image size "
    "rw x rh, predict the next single action as strict JSON using pixel coordinates (x, y) inside "
    "the chosen region's received image:\n"
    '{"op": "CLICK"|"TYPE"|"SELECT", "region": <int>, "x": <int>, "y": <int>, "value": "<string>"}'
)


# ---------------------------------------------------------------------------
# NEW CODE (Fix 3): PREREG.json SHA256 verification & full CLI validation
# ---------------------------------------------------------------------------
def sha256_normalized_text(path: Path) -> str:
    """SHA256 of LF-normalized file bytes so Windows CRLF checkouts match Linux LF."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def verify_prereg_sha256(
    prereg_path: Path = DEFAULT_PREREG_PATH,
    sha256_path: Path = DEFAULT_PREREG_SHA256_PATH,
) -> str:
    if not prereg_path.is_file():
        raise FileNotFoundError(f"Pre-registration config missing: {prereg_path}")
    if not sha256_path.is_file():
        raise FileNotFoundError(f"Committed PREREG SHA256 file missing: {sha256_path}")
    expected = sha256_path.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = sha256_normalized_text(prereg_path).lower()
    if actual != expected:
        raise ValueError(
            f"Refusing to run: PREREG.json SHA256 mismatch for {prereg_path}:\n"
            f"  got     : {actual}\n"
            f"  expected: {expected} (from {sha256_path})"
        )
    return actual


def load_prereg(
    path: Path = DEFAULT_PREREG_PATH,
    sha256_path: Path = DEFAULT_PREREG_SHA256_PATH,
    verify_hash: bool = True,
) -> dict[str, Any]:
    if verify_hash:
        verify_prereg_sha256(path, sha256_path)
    return json.loads(path.read_text(encoding="utf-8"))


def validate_cli_against_prereg(args: argparse.Namespace, prereg: dict[str, Any]) -> None:
    """Refuse to run if ANY pre-registered parameter differs from PREREG.json (NEW CODE)."""
    expected_arms = list(prereg["arms"])
    got_arms = (
        [a.strip() for a in args.arms.split(",") if a.strip()]
        if isinstance(args.arms, str)
        else list(args.arms)
    )

    mismatches: list[str] = []
    scalar_checks: list[tuple[str, Any, Any]] = [
        ("trials", args.trials, int(prereg["trials"])),
        ("max-trajectories", args.max_trajectories, int(prereg["max_trajectories"])),
        ("tau", args.tau, int(prereg["tau"])),
        ("min-depth", args.min_depth, int(prereg["min_depth"])),
        ("max-new-tokens", args.max_new_tokens, int(prereg["max_new_tokens"])),
        ("base-seed", args.base_seed, int(prereg["base_seed"])),
        ("correction-method", args.correction_method, str(prereg["stats_correction_method"])),
        ("dataset-revision", args.dataset_revision, str(prereg["dataset_revision"])),
        ("model-revision", args.model_revision, str(prereg["model_revision"])),
    ]
    for flag, got, want in scalar_checks:
        if got != want:
            mismatches.append(f"--{flag}={got!r} (PREREG.json requires {want!r})")

    float_checks: list[tuple[str, float, float]] = [
        ("alpha", float(args.alpha), float(prereg["stats_alpha"])),
        (
            "subset-threshold",
            float(args.subset_threshold),
            float(prereg["same_page_subset_max_changed_tile_share"]),
        ),
    ]
    for flag, got, want in float_checks:
        if not math.isclose(got, want, rel_tol=0.0, abs_tol=1e-12):
            mismatches.append(f"--{flag}={got} (PREREG.json requires {want})")

    if got_arms != expected_arms:
        mismatches.append(f"--arms={got_arms} (PREREG.json requires {expected_arms})")

    if mismatches:
        raise ValueError(
            "Refusing to run: CLI arguments differ from PREREG.json:\n  - "
            + "\n  - ".join(mismatches)
        )


# ---------------------------------------------------------------------------
# NEW CODE: ctypes wrapper around fixed C ABI in geo-pyramid-adapter/src/lib.rs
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
# NEW CODE: Frame-to-32x32 grid mapping, shared change mask, resolution parity,
#           padded_tokens vs content_tokens (Fix 4), and coordinate mapping (Fix 6).
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class CropMeta:
    """Exact geometry of one visual input passed to the VLM (NEW CODE)."""

    box: tuple[int, int, int, int]  # (x0, y0, x1, y1) in full-page pixel coordinates
    scaled_origin: tuple[int, int]  # (sx0, sy0) top-left pixel in scaled_full canvas
    native_size: tuple[int, int]  # (cw, ch) in full-page pixels
    content_size: tuple[int, int]  # (scaled_w, scaled_h) before 28-px zero-padding
    resized_size: tuple[int, int]  # (rw, rh) actual PIL image passed to processor (multiples of 28)
    scale_x: float  # u_rw / W
    scale_y: float  # u_rh / H
    side_leaves: int  # side length in 32x32 leaves (1 for single leaf, 32 for full frame)

    @property
    def pixels_per_page_pixel(self) -> float:
        return self.scale_x * self.scale_y

    @property
    def padded_tokens(self) -> int:
        return (self.resized_size[0] // PATCH_FACTOR) * (self.resized_size[1] // PATCH_FACTOR)

    @property
    def content_tokens(self) -> float:
        return (self.content_size[0] * self.content_size[1]) / float(PATCH_FACTOR * PATCH_FACTOR)


def compute_padded_and_content_tokens(crop_metas: list[CropMeta]) -> tuple[int, float]:
    """NEW CODE (Fix 4): Return (padded_tokens, content_tokens) across all regions in one step."""
    padded = sum(m.padded_tokens for m in crop_metas)
    content = sum(m.content_tokens for m in crop_metas)
    return padded, content


def grid_edges(length: int, dim: int = GRID_DIM) -> list[int]:
    """Deterministic integer pixel boundaries mapping [0, length] onto dim tiles."""
    return [int(round(i * length / dim)) for i in range(dim + 1)]


def compute_change_mask(
    curr_rgb: np.ndarray, prev_rgb: np.ndarray, tau: int
) -> np.ndarray:
    """
    Shared change mask for all arms (step-level subset classification + crop arms).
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


def classify_trajectory_steps(
    trajectories: list[tuple[str, str, list[dict[str, Any]]]],
    tau: int,
    subset_threshold: float,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """
    NEW CODE (Fix 1): Decide changed_tiles, changed_tile_share, and is_same_page_subset ONCE
    per (split, annotation_id, step_idx) from the shared change mask, so EVERY arm — including
    uniform_grid — receives the exact same subset membership flag on every step.
    """
    step_meta: dict[tuple[str, str, int], dict[str, Any]] = {}
    for split, ann_id, steps in trajectories:
        prev_rgb = None
        for step_idx, row in enumerate(steps):
            curr_rgb = np.asarray(row["screenshot"].convert("RGB"), dtype=np.uint8)
            if step_idx == 0 or prev_rgb is None:
                step_meta[(split, ann_id, step_idx)] = {
                    "changed_tiles": NUM_LEAVES,
                    "changed_tile_share": -1.0,
                    "is_same_page_subset": False,
                }
            else:
                changed = compute_change_mask(curr_rgb, prev_rgb, tau=tau)
                cnt = int(changed.sum())
                share = cnt / float(NUM_LEAVES)
                step_meta[(split, ann_id, step_idx)] = {
                    "changed_tiles": cnt,
                    "changed_tile_share": share,
                    "is_same_page_subset": bool(0.0 <= share < subset_threshold),
                }
            prev_rgb = curr_rgb
    return step_meta


def pad_to_patch_multiple(img: Image.Image, factor: int = PATCH_FACTOR) -> Image.Image:
    """Right/bottom zero-pad PIL image to exact multiples of factor without resampling (NEW CODE)."""
    cw, ch = img.size
    pw = max(factor, ((cw + factor - 1) // factor) * factor)
    ph = max(factor, ((ch + factor - 1) // factor) * factor)
    if (pw, ph) == (cw, ch):
        return img
    padded = Image.new("RGB", (pw, ph), (0, 0, 0))
    padded.paste(img, (0, 0))
    return padded


def slice_parity_crop(
    scaled_full: Image.Image,
    page_size: tuple[int, int],
    box: tuple[int, int, int, int],
    side_leaves: int,
) -> tuple[CropMeta, Image.Image]:
    """
    NEW CODE: Slices box=(x0,y0,x1,y1) directly from the step's uniform-scaled canvas (u_rw, u_rh)
    at identical pixel scale as uniform_grid, then right/bottom zero-pads to a multiple of 28 px.
    """
    w, h = page_size
    u_rw, u_rh = scaled_full.size
    scale_x = u_rw / float(w)
    scale_y = u_rh / float(h)

    x0, y0, x1, y1 = box
    sx0 = int(round(x0 * scale_x))
    sy0 = int(round(y0 * scale_y))
    sx1 = max(sx0 + 1, min(u_rw, int(round(x1 * scale_x))))
    sy1 = max(sy0 + 1, min(u_rh, int(round(y1 * scale_y))))
    if sx0 >= sx1:
        sx0 = max(0, sx1 - 1)
    if sy0 >= sy1:
        sy0 = max(0, sy1 - 1)

    content = scaled_full.crop((sx0, sy0, sx1, sy1))
    content_w, content_h = content.size
    padded = pad_to_patch_multiple(content, PATCH_FACTOR)
    meta = CropMeta(
        box=box,
        scaled_origin=(sx0, sy0),
        native_size=(max(1, x1 - x0), max(1, y1 - y0)),
        content_size=(content_w, content_h),
        resized_size=padded.size,
        scale_x=scale_x,
        scale_y=scale_y,
        side_leaves=side_leaves,
    )
    return meta, padded


def build_arm_inputs(
    arm: str,
    curr_img: Image.Image,
    curr_rgb: np.ndarray,
    prev_rgb: np.ndarray | None,
    adapter: GeoPyramidAdapter,
    tau: int,
    min_depth: int,
    smart_resize_fn,
) -> tuple[list[tuple[CropMeta, Image.Image]], int, int]:
    """
    NEW CODE: Build visual crops for one frame under the chosen arm with strict resolution parity.
    Returns: ([(CropMeta, PIL.Image), ...], changed_tile_count, emitted_region_count).
    """
    w, h = curr_img.size
    u_rh, u_rw = smart_resize_fn(
        h, w, factor=PATCH_FACTOR, min_pixels=FULL_MIN_PIXELS, max_pixels=FULL_MAX_PIXELS
    )
    scaled_full = (
        curr_img
        if (u_rw, u_rh) == (w, h)
        else curr_img.resize((u_rw, u_rh), Image.Resampling.BICUBIC)
    )
    scale_x = u_rw / float(w)
    scale_y = u_rh / float(h)

    if arm == "uniform_grid" or prev_rgb is None:
        meta = CropMeta(
            box=(0, 0, w, h),
            scaled_origin=(0, 0),
            native_size=(w, h),
            content_size=(u_rw, u_rh),
            resized_size=(u_rw, u_rh),
            scale_x=scale_x,
            scale_y=scale_y,
            side_leaves=GRID_DIM,
        )
        changed_cnt = NUM_LEAVES if prev_rgb is None else -1
        return [(meta, scaled_full)], changed_cnt, 1

    changed = compute_change_mask(curr_rgb, prev_rgb, tau=tau)
    changed_cnt = int(changed.sum())
    xs = grid_edges(w, GRID_DIM)
    ys = grid_edges(h, GRID_DIM)

    if changed_cnt == 0:
        return [], 0, 0

    crops: list[tuple[CropMeta, Image.Image]] = []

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
            crops.append(slice_parity_crop(scaled_full, (w, h), box, side_leaves=side))
        return crops, changed_cnt, len(crops)

    if arm == "changed_tile_skip_raw":
        ys_idx, xs_idx = np.nonzero(changed)
        for ty, tx in zip(ys_idx.tolist(), xs_idx.tolist()):
            box = (xs[tx], ys[ty], xs[tx + 1], ys[ty + 1])
            crops.append(slice_parity_crop(scaled_full, (w, h), box, side_leaves=1))
        return crops, changed_cnt, len(crops)

    if arm == "changed_tile_skip_downsized":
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
                        crops.append(slice_parity_crop(scaled_full, (w, h), box, side_leaves=side))
        return crops, changed_cnt, len(crops)

    raise ValueError(f"Unknown arm: {arm}")


# ---------------------------------------------------------------------------
# NEW CODE: Prompt assembly, coordinate inversion (Fix 6), and Mind2Web metrics
# ---------------------------------------------------------------------------
def build_messages(
    task: str,
    prev_actions: list[str],
    frame_size: tuple[int, int],
    crops: list[tuple[CropMeta, Image.Image]],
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
    for idx, (meta, crop) in enumerate(crops):
        x0, y0, x1, y1 = meta.box
        rw, rh = meta.resized_size
        content.append(
            {"type": "text", "text": f"Region {idx}: [{x0},{y0},{x1},{y1}] image_size={rw}x{rh}"}
        )
        content.append({"type": "image"})
        images.append(crop)
    if not crops:
        content.append({"type": "text", "text": "(no pixels changed since previous frame)"})
    content.append(
        {
            "type": "text",
            "text": 'Respond with JSON only: {"op":"CLICK|TYPE|SELECT","region":int,"x":int,"y":int,"value":"str"}',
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


def parse_prediction(text: str) -> tuple[str, int | None, float, float, str]:
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return "", None, -1.0, -1.0, ""
    try:
        obj = json.loads(m.group(0))
        op = str(obj.get("op", "")).strip().upper()
        reg_raw = obj.get("region", None)
        reg = int(reg_raw) if reg_raw is not None else None
        x = float(obj.get("x", -1.0))
        y = float(obj.get("y", -1.0))
        val = str(obj.get("value", "")).strip()
        return op, reg, x, y, val
    except Exception:
        return "", None, -1.0, -1.0, ""


def map_prediction_to_full_page(
    region_idx: int | None,
    pred_x: float,
    pred_y: float,
    crop_metas: list[CropMeta],
) -> tuple[float, float]:
    """
    NEW CODE (Fix 6: Coordinate scoring + pre-registered padding-click miss policy).
    - Missing region_idx when len(crop_metas) >= 2 -> miss (-1.0, -1.0).
    - Click in black right/bottom zero-padding (pred_x >= content_w or pred_y >= content_h)
      or negative coordinate -> miss (-1.0, -1.0).
    - Valid content click -> full_x = (sx0 + pred_x) / scale_x, full_y = (sy0 + pred_y) / scale_y.
    """
    if not crop_metas or pred_x < 0.0 or pred_y < 0.0:
        return -1.0, -1.0
    if region_idx is None:
        if len(crop_metas) == 1:
            region_idx = 0
        else:
            return -1.0, -1.0
    if region_idx < 0 or region_idx >= len(crop_metas):
        return -1.0, -1.0
    meta = crop_metas[region_idx]
    cw_scaled, ch_scaled = meta.content_size
    if pred_x >= float(cw_scaled) or pred_y >= float(ch_scaled):
        return -1.0, -1.0
    sx0, sy0 = meta.scaled_origin
    full_x = (float(sx0) + pred_x) / meta.scale_x
    full_y = (float(sy0) + pred_y) / meta.scale_y
    return full_x, full_y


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
    full_x: float,
    full_y: float,
    pred_val: str,
    gt_op: str,
    gt_val: str,
    gt_boxes: list[tuple[float, float, float, float]],
) -> tuple[int, int, float, int]:
    has_gt = 1 if gt_boxes else 0
    elem_ok = 0
    if has_gt and full_x >= 0.0 and full_y >= 0.0:
        for x0, y0, x1, y1 in gt_boxes:
            if x0 <= full_x <= x1 and y0 <= full_y <= y1:
                elem_ok = 1
                break
    op_f1 = compute_op_f1(pred_op, pred_val, gt_op, gt_val)
    step_ok = 1 if (has_gt and elem_ok == 1 and op_f1 == 1.0) else 0
    return has_gt, elem_ok, op_f1, step_ok


def count_visual_tokens(inputs: dict[str, Any]) -> int:
    grid = inputs.get("image_grid_thw")
    if grid is None:
        return 0
    g = grid.detach().cpu().numpy() if hasattr(grid, "detach") else np.asarray(grid)
    return int(np.sum(g[:, 0] * (g[:, 1] // 2) * (g[:, 2] // 2)))


# ---------------------------------------------------------------------------
# NEW CODE (Fix 2): Paired exact McNemar + Holm-Bonferroni across all 12 tests
# ---------------------------------------------------------------------------
def _binom_pmf_half(n: int, k: int) -> float:
    if n <= 1000:
        return math.comb(n, k) / float(1 << n)
    log_p = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        - n * math.log(2.0)
    )
    return math.exp(log_p)


def exact_mcnemar_test(
    baseline_hits: list[int], arm_hits: list[int], alpha: float
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary per-step outcomes (NEW CODE)."""
    if len(baseline_hits) != len(arm_hits):
        raise ValueError("Paired McNemar inputs must have equal length")
    n_steps = len(baseline_hits)
    if n_steps == 0:
        return {
            "n_steps": 0,
            "uniform_acc": float("nan"),
            "arm_acc": float("nan"),
            "diff": float("nan"),
            "n10_uniform_only": 0,
            "n01_arm_only": 0,
            "p_value_raw": 1.0,
            "p_value_holm": 1.0,
            "significant_holm": False,
        }
    n10 = sum(1 for u, a in zip(baseline_hits, arm_hits) if u == 1 and a == 0)
    n01 = sum(1 for u, a in zip(baseline_hits, arm_hits) if u == 0 and a == 1)
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        tail = sum(_binom_pmf_half(n_disc, i) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    u_acc = sum(baseline_hits) / float(n_steps)
    a_acc = sum(arm_hits) / float(n_steps)
    return {
        "n_steps": n_steps,
        "uniform_acc": u_acc,
        "arm_acc": a_acc,
        "diff": a_acc - u_acc,
        "n10_uniform_only": n10,
        "n01_arm_only": n01,
        "p_value_raw": p_val,
        "p_value_holm": p_val,
        "significant_holm": bool(p_val < alpha),
    }


def holm_bonferroni_adjust(
    p_values: list[float], alpha: float
) -> list[tuple[float, bool]]:
    """
    NEW CODE (Fix 2): Step-down Holm-Bonferroni adjusted p-values across a family of m tests.
    Returns [(p_adj, significant_at_alpha), ...] in the original input order.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [(adj[i], bool(adj[i] < alpha)) for i in range(m)]


def apply_holm_to_family(
    stats_all: dict[str, dict[str, Any]],
    stats_subset: dict[str, dict[str, Any]],
    arms: list[str],
    alpha: float,
    expected_family_size: int,
) -> None:
    """NEW CODE (Fix 2): Apply Holm-Bonferroni jointly across all 12 tests (in-place)."""
    refs: list[dict[str, Any]] = []
    non_base = [a for a in arms if a != "uniform_grid"]
    for stats_pop in (stats_all, stats_subset):
        for arm in non_base:
            for metric in ("element_acc", "step_sr"):
                refs.append(stats_pop[arm][metric])
    if len(refs) != expected_family_size:
        raise ValueError(
            f"Expected {expected_family_size} tests in Holm family, got {len(refs)}"
        )
    adjusted = holm_bonferroni_adjust([float(r["p_value_raw"]) for r in refs], alpha)
    for rec, (p_adj, sig) in zip(refs, adjusted):
        rec["p_value_holm"] = p_adj
        rec["significant_holm"] = sig


# ---------------------------------------------------------------------------
# NEW CODE (Fix 7): Full-corpus sanity check (handles zero-change frames explicitly)
# ---------------------------------------------------------------------------
def verify_sanity_pair(
    split: str,
    ann_id: str,
    step_idx: int,
    crops_geo: list[tuple[CropMeta, Image.Image]],
    cnt_g: int,
    reg_g: int,
    crops_raw: list[tuple[CropMeta, Image.Image]],
    cnt_r: int,
    reg_r: int,
    task: str,
    prev_acts: list[str],
    frame_size: tuple[int, int],
    processor: Any,
) -> str:
    """
    Returns "zero_change" when both arms legitimately return 0 crops, or "changed" when both
    arms match on counts, exact boxes, resized crop shapes, and processor visual token counts.
    Raises RuntimeError if only one arm returns 0 crops or any count/box/token disagrees.
    """
    if (reg_g == 0) != (reg_r == 0):
        raise RuntimeError(
            f"SANITY CHECK FAILED on {split}/{ann_id} step {step_idx}: "
            f"one arm returned 0 crops while the other returned non-zero "
            f"(geo reg={reg_g}, raw reg={reg_r})"
        )
    if cnt_g != cnt_r or reg_g != reg_r:
        raise RuntimeError(
            f"SANITY CHECK FAILED on {split}/{ann_id} step {step_idx}: "
            f"geo(min_depth=5) count=({cnt_g},{reg_g}) != skip_raw count=({cnt_r},{reg_r})"
        )
    if reg_g == 0 and reg_r == 0:
        return "zero_change"

    boxes_geo = sorted((m.box, m.content_size, m.resized_size) for m, _ in crops_geo)
    boxes_raw = sorted((m.box, m.content_size, m.resized_size) for m, _ in crops_raw)
    if boxes_geo != boxes_raw:
        raise RuntimeError(
            f"SANITY CHECK FAILED on {split}/{ann_id} step {step_idx}: "
            f"region box mismatch between geo(min_depth=5) and skip_raw"
        )
    m_g, imgs_g = build_messages(task, prev_acts, frame_size, crops_geo)
    m_r, imgs_r = build_messages(task, prev_acts, frame_size, crops_raw)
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
    return "changed"


def run_sanity_check(
    trajectories: list[tuple[str, str, list[dict[str, Any]]]],
    adapter: GeoPyramidAdapter,
    processor: Any,
    smart_resize_fn,
    tau: int,
) -> dict[str, Any]:
    """
    NEW CODE (Fix 7): Checks EVERY t > 0 frame across ALL trajectories (no cap).
    Counts both changed frames and zero-change frames explicitly; fails if 0 total frames checked.
    """
    changed_checked = 0
    zero_change_checked = 0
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
                task = str(row["confirmed_task"])
                prev_acts = list(row.get("action_reprs", [])[:step_idx])
                kind = verify_sanity_pair(
                    split,
                    ann_id,
                    step_idx,
                    crops_geo,
                    cnt_g,
                    reg_g,
                    crops_raw,
                    cnt_r,
                    reg_r,
                    task,
                    prev_acts,
                    img.size,
                    processor,
                )
                if kind == "zero_change":
                    zero_change_checked += 1
                else:
                    changed_checked += 1
            prev_rgb = curr_rgb

    total = changed_checked + zero_change_checked
    if total == 0:
        raise RuntimeError("SANITY CHECK FAILED: 0 transition frames (t > 0) were checked")
    return {
        "status": "PASS",
        "total_frames_checked": total,
        "changed_frames_checked": changed_checked,
        "zero_change_frames_checked": zero_change_checked,
    }


# ---------------------------------------------------------------------------
# NEW CODE: Single shared summary.md renderer (empty template & real run)
# ---------------------------------------------------------------------------
def render_summary_markdown(
    prereg: dict[str, Any],
    env_info: dict[str, Any] | None = None,
    sanity: dict[str, Any] | None = None,
    share_dist: dict[str, Any] | None = None,
    summary_rows_all: list[dict[str, Any]] | None = None,
    summary_rows_subset: list[dict[str, Any]] | None = None,
    stats_all: dict[str, dict[str, Any]] | None = None,
    stats_subset: dict[str, dict[str, Any]] | None = None,
    coalescing_summary: dict[str, Any] | None = None,
) -> str:
    arms = list(prereg["arms"])
    thr = float(prereg["same_page_subset_max_changed_tile_share"])
    alpha = float(prereg["stats_alpha"])
    corr = str(prereg["stats_correction_method"])
    fam_n = int(prereg["stats_family_size"])
    fu = prereg["followup_consecutive_screen_dataset"]
    is_empty = summary_rows_all is None

    def env_val(k: str) -> str:
        return "not yet run" if env_info is None else str(env_info.get(k, "not yet run"))

    lines = [
        "# Tokenization Benchmark Results" + (" (Not Yet Run)" if is_empty else ""),
        "",
        "## Pre-Registered Protocol (`PREREG.json`)",
        f"- Dataset: `{prereg['dataset_id']}` @ `{prereg['dataset_revision']}` (`{', '.join(prereg['dataset_splits'])}`; first `{prereg['max_trajectories']}` trajectories)",
        f"- Trajectory selection: {prereg['trajectory_selection_rule']}",
        f"- Model: `{prereg['model_id']}` @ `{prereg['model_revision']}` (`{prereg['decoding']}`, `max_new_tokens={prereg['max_new_tokens']}`)",
        f"- Parameters: `base_seed={prereg['base_seed']}`, `tau={prereg['tau']}`, `min_depth={prereg['min_depth']}`, `trials={prereg['trials']}`, `arms={arms}`",
        f"- Resolution parity policy: {prereg['resolution_parity_policy']}",
        f"- Padding click policy: {prereg['padding_click_policy']}",
        f"- Context policy: {prereg['context_policy']}",
        f"- Same-page subset threshold: `t > 0` and `changed_tile_share < {thr}` (computed once per step from the shared change mask and applied to every arm, including `uniform_grid`)",
        f"- Paired significance test: `{prereg['stats_test']}` vs. `uniform_grid` with `{corr}` correction across all `{fam_n}` tests (`3 arms x 2 metrics x 2 populations`) at family-wise `alpha={alpha}`",
        f"- Follow-up consecutive-screen dataset (not run here): `{fu['dataset_id']}` @ `{fu['revision_sha']}` ({fu['subset']}; {fu['citation']})",
        "",
        "## Honest Status & Known Limitations",
        "- Processor status: unit tests use a mock (`MockProcessor`, `mock_smart_resize`); the real `Qwen/Qwen2.5-VL-7B-Instruct` `AutoProcessor` (`min_pixels=784`, `max_pixels=1003520`) has not been run yet (see `scripts/check_real_processor.py`).",
        "- Platform status: Linux has not been run yet (neither the Linux native `#[cfg(target_os = \"linux\")]` build nor `bash tokenization_bench/run.sh`).",
        "- Greedy accuracy trials: greedy decoding (`do_sample=False`) makes the 5 trials near-duplicates for accuracy; only Trial 0 is used for the paired McNemar tests, and the 5 trials are reported for timing spread only.",
        "- CPU timing scope: CPU front-end timing is dominated by Python (`Python + NumPy + PIL + ctypes` overhead: pixel diff, pyramid update, region emit, crop, padding, and resize, excluding disk I/O), not the Rust pyramid alone.",
        "- Padding overhead disclosure: padding each crop to a multiple of 28 px inflates crop-arm tokens relative to unpadded content; the headline token columns report `padded_tokens` (what the model really pays), with `content_tokens` and `padded/content` ratio shown alongside.",
        "",
        "## Run Environment & Gates",
        f"- Host: OS=`{env_val('os')}` | Kernel=`{env_val('kernel')}` | CPU=`{env_val('cpu_model')}` | GPU=`{env_val('gpu_model')}`",
        f"- Toolchain: Python=`{env_val('python')}` | rustc=`{env_val('rustc')}` | cargo=`{env_val('cargo')}` | git HEAD=`{env_val('git_head')}`",
        f"- Sanity check (`geo_quadtree` at `min_depth=5` == `changed_tile_skip_raw` on every `t > 0` frame, boxes + tokens + zero-change count): `{ 'not yet run' if sanity is None else json.dumps(sanity) }`",
        f"- Changed-tile share distribution (`t > 0`, min/p25/median/mean/p75/p99/max): `{ 'not yet run' if share_dist is None else json.dumps(share_dist) }`",
        "",
    ]

    header = (
        "| Arm | Timing Trials | Mean Padded Visual Tokens/Frame (Headline) | P99 Padded Visual Tokens/Frame | "
        "Mean Content Visual Tokens/Frame (Unpadded) | Padding Overhead (Padded/Content) | "
        "CPU Front-End Mean ms/Frame (min/med/max) | CPU Front-End P99 ms/Frame (min/med/max) | "
        "CPU Front-End Batch ms (min/med/max) | Inference ms/Step (min/med/max) | "
        "Total Tokens/Task | Element Acc (Trial 0) | Op F1 (Trial 0) | Step SR (Trial 0) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    def append_main_table(title: str, rows: list[dict[str, Any]] | None) -> None:
        lines.append(f"## {title}")
        lines.append(header)
        lines.append(sep)
        if rows is None:
            for a in arms:
                lines.append(
                    f"| `{a}` | not yet run | not yet run | not yet run | not yet run | "
                    f"not yet run | not yet run | not yet run | not yet run | not yet run | "
                    f"not yet run | not yet run | not yet run | not yet run |"
                )
        else:
            for r in rows:
                lines.append(
                    f"| `{r['arm']}` | {r['trials']} | {r['mean_padded_tokens']} | {r['p99_padded_tokens']} | "
                    f"{r['mean_content_tokens']} | {r['padding_overhead_ratio']} | "
                    f"{r['cpu_mean_ms_min']} / {r['cpu_mean_ms_median']} / {r['cpu_mean_ms_max']} | "
                    f"{r['cpu_p99_ms_min']} / {r['cpu_p99_ms_median']} / {r['cpu_p99_ms_max']} | "
                    f"{r['cpu_batch_ms_min']} / {r['cpu_batch_ms_median']} / {r['cpu_batch_ms_max']} | "
                    f"{r['gpu_mean_ms_min']} / {r['gpu_mean_ms_median']} / {r['gpu_mean_ms_max']} | "
                    f"{r['mean_tokens_per_task']} | {r['element_acc']} | {r['op_f1']} | {r['step_sr']} |"
                )
        lines.append("")

    append_main_table("All Steps", summary_rows_all)
    append_main_table(f"Same-Page Subset (t > 0 and changed_tile_share < {thr})", summary_rows_subset)

    def append_stats_table(title: str, stats: dict[str, dict[str, Any]] | None) -> None:
        lines.append(f"## {title}")
        lines.append(
            f"| Arm vs. `uniform_grid` | Metric | Paired Steps | Uniform Acc | Arm Acc | Diff | n10 (Uniform Only) | n01 (Arm Only) | Raw McNemar p | Holm-Adjusted p (m={fam_n}) | Significant (Holm, alpha={alpha}) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        non_base = [a for a in arms if a != "uniform_grid"]
        if stats is None:
            for a in non_base:
                for metric in ("element_acc", "step_sr"):
                    lines.append(
                        f"| `{a}` | `{metric}` | not yet run | not yet run | not yet run | "
                        f"not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |"
                    )
        else:
            for a in non_base:
                for metric in ("element_acc", "step_sr"):
                    s = stats[a][metric]
                    lines.append(
                        f"| `{a}` | `{metric}` | {s['n_steps']} | {s['uniform_acc']:.4f} | "
                        f"{s['arm_acc']:.4f} | {s['diff']:+.4f} | {s['n10_uniform_only']} | "
                        f"{s['n01_arm_only']} | {s['p_value_raw']:.6g} | {s['p_value_holm']:.6g} | {s['significant_holm']} |"
                    )
        lines.append("")

    append_stats_table("Paired Statistical Comparison vs. `uniform_grid` (All Steps, Trial 0)", stats_all)
    append_stats_table(
        f"Paired Statistical Comparison vs. `uniform_grid` (Same-Page Subset < {thr}, Trial 0)",
        stats_subset,
    )

    lines.append("## Fair Coalescing Comparison (`geo_quadtree` vs. `changed_tile_skip_downsized`)")
    lines.append("| Metric | `geo_quadtree` | `changed_tile_skip_downsized` | Note |")
    lines.append("|---|---:|---:|---|")
    if coalescing_summary is None:
        lines.append("| Mean regions / changed frame | not yet run | not yet run | not yet run |")
        lines.append("| Median regions / changed frame | not yet run | not yet run | not yet run |")
        lines.append("| Mean padded visual tokens / changed frame | not yet run | not yet run | not yet run |")
        lines.append("| Mean content visual tokens / changed frame | not yet run | not yet run | not yet run |")
        lines.append("| Frames where greedy < Geo regions | not yet run | not yet run | not yet run |")
    else:
        cs = coalescing_summary
        note = (
            "Greedy row-major control merged into fewer regions on average than geo_quadtree."
            if cs["greedy_mean_regions"] < cs["geo_mean_regions"]
            else "geo_quadtree merged into fewer or equal regions on average."
        )
        lines.append(
            f"| Mean regions / changed frame | {cs['geo_mean_regions']:.3f} | {cs['greedy_mean_regions']:.3f} | {note} |"
        )
        lines.append(
            f"| Median regions / changed frame | {cs['geo_median_regions']:.1f} | {cs['greedy_median_regions']:.1f} | - |"
        )
        lines.append(
            f"| Mean padded visual tokens / changed frame | {cs['geo_mean_padded_tokens']:.2f} | {cs['greedy_mean_padded_tokens']:.2f} | Headline (model pays) |"
        )
        lines.append(
            f"| Mean content visual tokens / changed frame | {cs['geo_mean_content_tokens']:.2f} | {cs['greedy_mean_content_tokens']:.2f} | Unpadded content |"
        )
        lines.append(
            f"| Frames where greedy < Geo regions | {cs['frames_greedy_fewer']} / {cs['total_changed_frames']} ({100.0 * cs['frac_greedy_fewer']:.2f}%) | - | Per-frame pairs logged in `coalescing_comparison.csv.gz` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Environment capture, dataset loading, summarization & stats
# ---------------------------------------------------------------------------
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


def capture_env(
    results_dir: Path, adapter_lib: Path, prereg_path: Path, prereg: dict[str, Any], prereg_sha: str, gpu_name: str
) -> dict[str, Any]:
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
        "prereg_path": str(prereg_path),
        "prereg_sha256": prereg_sha,
        "prereg": prereg,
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


def load_trajectories(prereg: dict[str, Any]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    from datasets import load_dataset

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for split in prereg["dataset_splits"]:
        ds = load_dataset(
            prereg["dataset_id"], split=split, revision=prereg["dataset_revision"]
        )
        for row in ds:
            grouped[(split, str(row["annotation_id"]))].append(row)

    ordered_keys = sorted(grouped.keys())[: int(prereg["max_trajectories"])]
    out: list[tuple[str, str, list[dict[str, Any]]]] = []
    for key in ordered_keys:
        steps = sorted(grouped[key], key=lambda r: int(r["target_action_index"]))
        out.append((key[0], key[1], steps))
    return out


def summarize_records(
    arms: list[str],
    trial_records_by_arm: dict[str, list[list[dict[str, Any]]]],
    subset_only: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in arms:
        per_trial_cpu_mean = []
        per_trial_cpu_p99 = []
        per_trial_cpu_batch = []
        per_trial_gpu_mean = []

        t0_recs = [
            r for r in trial_records_by_arm[arm][0] if (not subset_only or r["is_same_page_subset"])
        ]
        p_arr = np.asarray([r["padded_tokens"] for r in t0_recs], dtype=np.float64)
        ct_arr = np.asarray([r["content_tokens"] for r in t0_recs], dtype=np.float64)
        by_task: dict[str, int] = defaultdict(int)
        for r in t0_recs:
            by_task[f"{r['split']}/{r['annotation_id']}"] += int(r["total_input_tokens"])
        task_arr = np.asarray(list(by_task.values()), dtype=np.float64)
        gt_recs = [r for r in t0_recs if r["has_gt_bbox"] == 1]
        denom = max(1, len(gt_recs))

        for t_list in trial_records_by_arm[arm]:
            filt = [r for r in t_list if (not subset_only or r["is_same_page_subset"])]
            if not filt:
                per_trial_cpu_mean.append(float("nan"))
                per_trial_cpu_p99.append(float("nan"))
                per_trial_cpu_batch.append(float("nan"))
                per_trial_gpu_mean.append(float("nan"))
                continue
            c_arr = np.asarray([r["cpu_frontend_ms"] for r in filt], dtype=np.float64)
            g_arr = np.asarray([r["gpu_inference_ms"] for r in filt], dtype=np.float64)
            per_trial_cpu_mean.append(float(c_arr.mean()))
            per_trial_cpu_p99.append(float(np.percentile(c_arr, 99.0)))
            per_trial_cpu_batch.append(float(c_arr.sum()))
            per_trial_gpu_mean.append(float(g_arr.mean()))

        def fmt_spread(vals: list[float]) -> tuple[str, str, str]:
            return f"{min(vals):.4f}", f"{float(np.median(vals)):.4f}", f"{max(vals):.4f}"

        cm_lo, cm_med, cm_hi = fmt_spread(per_trial_cpu_mean)
        cp_lo, cp_med, cp_hi = fmt_spread(per_trial_cpu_p99)
        cb_lo, cb_med, cb_hi = fmt_spread(per_trial_cpu_batch)
        gm_lo, gm_med, gm_hi = fmt_spread(per_trial_gpu_mean)

        tot_padded = float(p_arr.sum()) if p_arr.size else 0.0
        tot_content = float(ct_arr.sum()) if ct_arr.size else 0.0
        overhead = (tot_padded / tot_content) if tot_content > 0.0 else float("nan")

        rows.append(
            {
                "arm": arm,
                "trials": len(trial_records_by_arm[arm]),
                "mean_padded_tokens": f"{float(p_arr.mean()):.2f}" if p_arr.size else "n/a",
                "p99_padded_tokens": f"{float(np.percentile(p_arr, 99.0)):.2f}" if p_arr.size else "n/a",
                "mean_content_tokens": f"{float(ct_arr.mean()):.2f}" if ct_arr.size else "n/a",
                "padding_overhead_ratio": f"{overhead:.3f}x" if not math.isnan(overhead) else "n/a",
                "cpu_mean_ms_min": cm_lo,
                "cpu_mean_ms_median": cm_med,
                "cpu_mean_ms_max": cm_hi,
                "cpu_p99_ms_min": cp_lo,
                "cpu_p99_ms_median": cp_med,
                "cpu_p99_ms_max": cp_hi,
                "cpu_batch_ms_min": cb_lo,
                "cpu_batch_ms_median": cb_med,
                "cpu_batch_ms_max": cb_hi,
                "gpu_mean_ms_min": gm_lo,
                "gpu_mean_ms_median": gm_med,
                "gpu_mean_ms_max": gm_hi,
                "mean_tokens_per_task": f"{float(task_arr.mean()):.2f}" if task_arr.size else "n/a",
                "element_acc": f"{sum(r['element_correct'] for r in gt_recs) / denom:.4f}" if gt_recs else "n/a",
                "op_f1": f"{sum(r['op_f1'] for r in gt_recs) / denom:.4f}" if gt_recs else "n/a",
                "step_sr": f"{sum(r['step_success'] for r in gt_recs) / denom:.4f}" if gt_recs else "n/a",
            }
        )
    return rows


def compute_paired_stats(
    arms: list[str],
    trial0_by_arm: dict[str, list[dict[str, Any]]],
    alpha: float,
    subset_only: bool,
) -> dict[str, dict[str, Any]]:
    def key_map(recs: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
        return {
            (r["split"], r["annotation_id"], int(r["step_idx"])): r
            for r in recs
            if r["has_gt_bbox"] == 1 and (not subset_only or r["is_same_page_subset"])
        }

    base_map = key_map(trial0_by_arm["uniform_grid"])
    ordered_keys = sorted(base_map.keys())
    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if arm == "uniform_grid":
            continue
        arm_map = key_map(trial0_by_arm[arm])
        u_elem = [int(base_map[k]["element_correct"]) for k in ordered_keys]
        a_elem = [int(arm_map[k]["element_correct"]) for k in ordered_keys]
        u_sr = [int(base_map[k]["step_success"]) for k in ordered_keys]
        a_sr = [int(arm_map[k]["step_success"]) for k in ordered_keys]
        out[arm] = {
            "element_acc": exact_mcnemar_test(u_elem, a_elem, alpha),
            "step_sr": exact_mcnemar_test(u_sr, a_sr, alpha),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-registered Geo tokenization benchmark.")
    parser.add_argument("--prereg", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--prereg-sha256", type=Path, default=DEFAULT_PREREG_SHA256_PATH)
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
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument("--tau", type=int, default=None)
    parser.add_argument("--min-depth", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    parser.add_argument("--arms", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--correction-method", type=str, default=None)
    parser.add_argument("--subset-threshold", type=float, default=None)
    parser.add_argument("--dataset-revision", type=str, default=None)
    parser.add_argument("--model-revision", type=str, default=None)
    parser.add_argument(
        "--write-empty-template",
        action="store_true",
        help="Write the empty 'not yet run' summary.md template from PREREG.json and exit.",
    )
    args = parser.parse_args()

    try:
        prereg_sha = verify_prereg_sha256(args.prereg, args.prereg_sha256)
        prereg = load_prereg(args.prereg, args.prereg_sha256, verify_hash=False)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2

    if args.trials is None:
        args.trials = int(prereg["trials"])
    if args.max_trajectories is None:
        args.max_trajectories = int(prereg["max_trajectories"])
    if args.tau is None:
        args.tau = int(prereg["tau"])
    if args.min_depth is None:
        args.min_depth = int(prereg["min_depth"])
    if args.max_new_tokens is None:
        args.max_new_tokens = int(prereg["max_new_tokens"])
    if args.base_seed is None:
        args.base_seed = int(prereg["base_seed"])
    if args.arms is None:
        args.arms = ",".join(prereg["arms"])
    if args.alpha is None:
        args.alpha = float(prereg["stats_alpha"])
    if args.correction_method is None:
        args.correction_method = str(prereg["stats_correction_method"])
    if args.subset_threshold is None:
        args.subset_threshold = float(prereg["same_page_subset_max_changed_tile_share"])
    if args.dataset_revision is None:
        args.dataset_revision = str(prereg["dataset_revision"])
    if args.model_revision is None:
        args.model_revision = str(prereg["model_revision"])

    try:
        validate_cli_against_prereg(args, prereg)
    except ValueError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2

    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.write_empty_template:
        md = render_summary_markdown(prereg)
        (args.results_dir / "summary.md").write_text(md, encoding="utf-8")
        print(f"Wrote empty template: {args.results_dir / 'summary.md'}")
        return 0

    import torch
    from qwen_vl_utils import smart_resize
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "none (CPU)"
    env_info = capture_env(args.results_dir, args.adapter_lib, args.prereg, prereg, prereg_sha, gpu_name)

    adapter = GeoPyramidAdapter(args.adapter_lib)
    try:
        print(
            f"Loading {prereg['dataset_id']}@{prereg['dataset_revision']} "
            f"(first {prereg['max_trajectories']} test trajectories)...",
            flush=True,
        )
        trajectories = load_trajectories(prereg)
        total_frames = sum(len(steps) for _, _, steps in trajectories)
        print(f"Loaded {len(trajectories)} trajectories ({total_frames} frames).", flush=True)

        # Fix 1: Decide shared changed_tiles / share / is_same_page_subset ONCE per step for ALL arms.
        subset_thr = float(prereg["same_page_subset_max_changed_tile_share"])
        step_meta = classify_trajectory_steps(trajectories, tau=args.tau, subset_threshold=subset_thr)

        print(f"Loading {prereg['model_id']}@{prereg['model_revision']} on {device} ({gpu_name})...", flush=True)
        processor = AutoProcessor.from_pretrained(
            prereg["model_id"],
            revision=prereg["model_revision"],
            min_pixels=MIN_CROP_PIXELS,
            max_pixels=FULL_MAX_PIXELS,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            prereg["model_id"],
            revision=prereg["model_revision"],
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        model.eval()

        print("Running mandatory full-corpus sanity check (min_depth=5 == changed_tile_skip_raw)...", flush=True)
        sanity = run_sanity_check(trajectories, adapter, processor, smart_resize, tau=args.tau)
        print(f"Sanity check: {sanity}", flush=True)

        arms = list(prereg["arms"])
        alpha = float(prereg["stats_alpha"])
        family_size = int(prereg["stats_family_size"])
        base_seed = int(prereg["base_seed"])

        trial_records_by_arm: dict[str, list[list[dict[str, Any]]]] = {a: [] for a in arms}
        all_changed_shares = [
            m["changed_tile_share"]
            for (_, _, s_idx), m in sorted(step_meta.items())
            if s_idx > 0 and m["changed_tile_share"] >= 0.0
        ]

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
            "is_same_page_subset",
            "emitted_regions",
            "padded_tokens",
            "content_tokens",
            "padding_overhead_ratio",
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
            random.Random(base_seed + trial).shuffle(arm_order)
            raw_path = args.results_dir / f"per_frame_trial_{trial}.csv.gz"
            print(f"\n=== Trial {trial + 1}/{args.trials} (order: {arm_order}) ===", flush=True)

            with gzip.open(raw_path, "wt", newline="", encoding="utf-8") as gz_fh:
                writer = csv.DictWriter(gz_fh, fieldnames=frame_fields)
                writer.writeheader()

                for arm in arm_order:
                    arm_recs: list[dict[str, Any]] = []
                    for split, ann_id, steps in trajectories:
                        prev_rgb = None
                        for step_idx, row in enumerate(steps):
                            img = row["screenshot"].convert("RGB")
                            curr_rgb = np.asarray(img, dtype=np.uint8)
                            gt_op, gt_val, gt_boxes = parse_ground_truth(row)
                            task = str(row["confirmed_task"])
                            prev_acts = list(row.get("action_reprs", [])[:step_idx])
                            smeta = step_meta[(split, ann_id, step_idx)]

                            # Timed CPU front-end: Python + NumPy + PIL + ctypes overhead
                            # (diff + pyramid update + region emit + crop/pad/resize; excludes disk I/O).
                            t_cpu0 = time.perf_counter_ns()
                            crops, _, reg_cnt = build_arm_inputs(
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

                            crop_metas = [m for m, _ in crops]
                            exp_padded, content_toks = compute_padded_and_content_tokens(crop_metas)

                            msgs, pil_imgs = build_messages(task, prev_acts, img.size, crops)
                            prompt_txt = processor.apply_chat_template(
                                msgs, tokenize=False, add_generation_prompt=True
                            )
                            inputs = processor(
                                text=[prompt_txt],
                                images=pil_imgs or None,
                                return_tensors="pt",
                            )
                            padded_toks = count_visual_tokens(inputs)
                            if padded_toks != exp_padded:
                                raise RuntimeError(
                                    f"Processor visual token mismatch on {arm} {split}/{ann_id} step {step_idx}: "
                                    f"processor={padded_toks} != expected_padded={exp_padded}"
                                )
                            t_tok = int(inputs["input_ids"].shape[1])
                            pad_ratio = (padded_toks / content_toks) if content_toks > 0.0 else 1.0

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
                            p_op, p_reg, p_x, p_y, p_val = parse_prediction(pred_txt)
                            full_x, full_y = map_prediction_to_full_page(
                                p_reg, p_x, p_y, crop_metas
                            )
                            has_gt, elem_ok, op_f1, step_ok = score_step(
                                p_op, full_x, full_y, p_val, gt_op, gt_val, gt_boxes
                            )

                            rec = {
                                "trial": trial,
                                "arm": arm,
                                "split": split,
                                "annotation_id": ann_id,
                                "step_idx": step_idx,
                                "width": img.size[0],
                                "height": img.size[1],
                                "changed_tiles": int(smeta["changed_tiles"]),
                                "changed_tile_share": float(smeta["changed_tile_share"]),
                                "is_same_page_subset": bool(smeta["is_same_page_subset"]),
                                "emitted_regions": reg_cnt,
                                "padded_tokens": padded_toks,
                                "content_tokens": content_toks,
                                "padding_overhead_ratio": pad_ratio,
                                "total_input_tokens": t_tok,
                                "cpu_frontend_ms": cpu_ms,
                                "gpu_inference_ms": gpu_ms,
                                "has_gt_bbox": has_gt,
                                "element_correct": elem_ok,
                                "op_f1": op_f1,
                                "step_success": step_ok,
                            }
                            arm_recs.append(rec)
                            writer.writerow(
                                {
                                    **rec,
                                    "changed_tile_share": (
                                        f"{rec['changed_tile_share']:.6f}"
                                        if rec["changed_tile_share"] >= 0.0
                                        else ""
                                    ),
                                    "is_same_page_subset": 1 if rec["is_same_page_subset"] else 0,
                                    "content_tokens": f"{content_toks:.4f}",
                                    "padding_overhead_ratio": f"{pad_ratio:.4f}",
                                    "cpu_frontend_ms": f"{cpu_ms:.4f}",
                                    "gpu_inference_ms": f"{gpu_ms:.3f}",
                                    "op_f1": f"{op_f1:.4f}",
                                }
                            )
                            prev_rgb = curr_rgb

                    trial_records_by_arm[arm].append(arm_recs)

        # Side-by-side fair coalescing log on Trial 0 changed frames.
        t0_geo = {
            (r["split"], r["annotation_id"], r["step_idx"]): r
            for r in trial_records_by_arm["geo_quadtree"][0]
            if r["step_idx"] > 0 and r["changed_tiles"] > 0
        }
        t0_greedy = {
            (r["split"], r["annotation_id"], r["step_idx"]): r
            for r in trial_records_by_arm["changed_tile_skip_downsized"][0]
            if r["step_idx"] > 0 and r["changed_tiles"] > 0
        }
        coal_keys = sorted(set(t0_geo.keys()) & set(t0_greedy.keys()))
        coal_path = args.results_dir / "coalescing_comparison.csv.gz"
        geo_regs_list: list[int] = []
        greedy_regs_list: list[int] = []
        geo_pad_list: list[int] = []
        greedy_pad_list: list[int] = []
        geo_cnt_list: list[float] = []
        greedy_cnt_list: list[float] = []
        fewer_cnt = 0
        with gzip.open(coal_path, "wt", newline="", encoding="utf-8") as cfh:
            cw = csv.DictWriter(
                cfh,
                fieldnames=[
                    "split",
                    "annotation_id",
                    "step_idx",
                    "changed_tiles",
                    "changed_tile_share",
                    "geo_regions",
                    "greedy_regions",
                    "region_delta_geo_minus_greedy",
                    "geo_padded_tokens",
                    "greedy_padded_tokens",
                    "padded_token_delta_geo_minus_greedy",
                    "geo_content_tokens",
                    "greedy_content_tokens",
                ],
            )
            cw.writeheader()
            for k in coal_keys:
                gr = t0_geo[k]
                dr = t0_greedy[k]
                geo_r = int(gr["emitted_regions"])
                grd_r = int(dr["emitted_regions"])
                geo_p = int(gr["padded_tokens"])
                grd_p = int(dr["padded_tokens"])
                geo_c = float(gr["content_tokens"])
                grd_c = float(dr["content_tokens"])
                geo_regs_list.append(geo_r)
                greedy_regs_list.append(grd_r)
                geo_pad_list.append(geo_p)
                greedy_pad_list.append(grd_p)
                geo_cnt_list.append(geo_c)
                greedy_cnt_list.append(grd_c)
                if grd_r < geo_r:
                    fewer_cnt += 1
                cw.writerow(
                    {
                        "split": k[0],
                        "annotation_id": k[1],
                        "step_idx": k[2],
                        "changed_tiles": gr["changed_tiles"],
                        "changed_tile_share": f"{gr['changed_tile_share']:.6f}",
                        "geo_regions": geo_r,
                        "greedy_regions": grd_r,
                        "region_delta_geo_minus_greedy": geo_r - grd_r,
                        "geo_padded_tokens": geo_p,
                        "greedy_padded_tokens": grd_p,
                        "padded_token_delta_geo_minus_greedy": geo_p - grd_p,
                        "geo_content_tokens": f"{geo_c:.4f}",
                        "greedy_content_tokens": f"{grd_c:.4f}",
                    }
                )

        coalescing_summary = {
            "total_changed_frames": len(coal_keys),
            "geo_mean_regions": float(np.mean(geo_regs_list)) if geo_regs_list else 0.0,
            "greedy_mean_regions": float(np.mean(greedy_regs_list)) if greedy_regs_list else 0.0,
            "geo_median_regions": float(np.median(geo_regs_list)) if geo_regs_list else 0.0,
            "greedy_median_regions": float(np.median(greedy_regs_list)) if greedy_regs_list else 0.0,
            "geo_mean_padded_tokens": float(np.mean(geo_pad_list)) if geo_pad_list else 0.0,
            "greedy_mean_padded_tokens": float(np.mean(greedy_pad_list)) if greedy_pad_list else 0.0,
            "geo_mean_content_tokens": float(np.mean(geo_cnt_list)) if geo_cnt_list else 0.0,
            "greedy_mean_content_tokens": float(np.mean(greedy_cnt_list)) if greedy_cnt_list else 0.0,
            "frames_greedy_fewer": fewer_cnt,
            "frac_greedy_fewer": (fewer_cnt / len(coal_keys)) if coal_keys else 0.0,
        }

        summary_rows_all = summarize_records(arms, trial_records_by_arm, subset_only=False)
        summary_rows_subset = summarize_records(arms, trial_records_by_arm, subset_only=True)

        trial0_by_arm = {a: trial_records_by_arm[a][0] for a in arms}
        stats_all = compute_paired_stats(arms, trial0_by_arm, alpha=alpha, subset_only=False)
        stats_subset = compute_paired_stats(arms, trial0_by_arm, alpha=alpha, subset_only=True)
        apply_holm_to_family(stats_all, stats_subset, arms, alpha=alpha, expected_family_size=family_size)

        for fname, rows in (
            ("summary.csv", summary_rows_all),
            ("summary_same_page_subset.csv", summary_rows_subset),
        ):
            with (args.results_dir / fname).open("w", newline="", encoding="utf-8") as fh:
                w_csv = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w_csv.writeheader()
                w_csv.writerows(rows)

        (args.results_dir / "stats_mcnemar.json").write_text(
            json.dumps(
                {
                    "correction": prereg["stats_correction_method"],
                    "family_size": family_size,
                    "alpha": alpha,
                    "all_steps": stats_all,
                    "same_page_subset": stats_subset,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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

        md = render_summary_markdown(
            prereg=prereg,
            env_info=env_info,
            sanity=sanity,
            share_dist=share_dist,
            summary_rows_all=summary_rows_all,
            summary_rows_subset=summary_rows_subset,
            stats_all=stats_all,
            stats_subset=stats_subset,
            coalescing_summary=coalescing_summary,
        )
        (args.results_dir / "summary.md").write_text(md, encoding="utf-8")
        print(
            "\nWrote summary.csv, summary_same_page_subset.csv, stats_mcnemar.json, "
            "coalescing_comparison.csv.gz, and summary.md",
            flush=True,
        )
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
