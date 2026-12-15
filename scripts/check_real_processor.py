#!/usr/bin/env python3
"""
NEW CODE (Optional deliverable): Verify that the real Hugging Face AutoProcessor for
Qwen/Qwen2.5-VL-7B-Instruct (pinned revision from PREREG.json) produces the exact same visual
token counts as MockProcessor on 10 representative 28-px-padded crops.

Run on Linux (after installing tokenization_bench/requirements.txt):
    python3 scripts/check_real_processor.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "tokenization_bench"
sys.path.insert(0, str(BENCH_DIR))

import run_tokenization_bench as tb  # noqa: E402
from test_harness import MockProcessor, mock_smart_resize  # noqa: E402


def build_ten_padded_crops() -> list[tuple[str, Image.Image]]:
    """Construct 10 deterministic 28-px-padded crops across 1280x4171 and 1920x1080 canvases."""
    cases = [
        ("1280x4171_leaf_1x1", (1280, 4171), (0, 0, 40, 130), 1),
        ("1280x4171_block_2x2", (1280, 4171), (160, 260, 240, 520), 2),
        ("1280x4171_block_4x4", (1280, 4171), (320, 520, 480, 1041), 4),
        ("1280x4171_block_8x8", (1280, 4171), (0, 0, 320, 1043), 8),
        ("1280x4171_full", (1280, 4171), (0, 0, 1280, 4171), 32),
        ("1920x1080_leaf_1x1", (1920, 1080), (60, 34, 120, 68), 1),
        ("1920x1080_block_2x2", (1920, 1080), (120, 68, 240, 135), 2),
        ("1920x1080_block_4x4", (1920, 1080), (240, 135, 480, 270), 4),
        ("1920x1080_block_8x8", (1920, 1080), (480, 270, 960, 540), 8),
        ("1920x1080_full", (1920, 1080), (0, 0, 1920, 1080), 32),
    ]
    crops: list[tuple[str, Image.Image]] = []
    for label, (w, h), box, side in cases:
        rh, rw = mock_smart_resize(
            h, w, factor=tb.PATCH_FACTOR, min_pixels=tb.FULL_MIN_PIXELS, max_pixels=tb.FULL_MAX_PIXELS
        )
        canvas = Image.fromarray(np.full((rh, rw, 3), 127, dtype=np.uint8))
        _, padded = tb.slice_parity_crop(canvas, (w, h), box, side_leaves=side)
        crops.append((label, padded))
    return crops


def main() -> int:
    from transformers import AutoProcessor

    prereg = tb.load_prereg(BENCH_DIR / "PREREG.json", BENCH_DIR / "PREREG.json.sha256")
    model_id = prereg["model_id"]
    model_rev = prereg["model_revision"]
    print(
        f"Loading real AutoProcessor: {model_id}@{model_rev} "
        f"(min_pixels={tb.MIN_CROP_PIXELS}, max_pixels={tb.FULL_MAX_PIXELS})...",
        flush=True,
    )
    real_proc = AutoProcessor.from_pretrained(
        model_id,
        revision=model_rev,
        min_pixels=tb.MIN_CROP_PIXELS,
        max_pixels=tb.FULL_MAX_PIXELS,
    )
    mock_proc = MockProcessor()

    crops = build_ten_padded_crops()
    assert len(crops) == 10
    for label, im in crops:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": label},
                    {"type": "image"},
                ],
            }
        ]
        txt_real = real_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_real = real_proc(text=[txt_real], images=[im], return_tensors="pt")
        in_mock = mock_proc(text=[label], images=[im], return_tensors="pt")
        vt_real = tb.count_visual_tokens(in_real)
        vt_mock = tb.count_visual_tokens(in_mock)
        print(f"  {label:<22} size={im.size!s:<12} real={vt_real:<6} mock={vt_mock:<6}", flush=True)
        if vt_real != vt_mock:
            raise AssertionError(f"Token mismatch on {label}: real={vt_real} != mock={vt_mock}")

    print("PASS: all 10 padded crops matched real AutoProcessor token counts exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
