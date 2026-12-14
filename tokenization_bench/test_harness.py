#!/usr/bin/env python3
"""
NEW CODE: Unit test suite verifying Fixes 1, 2, 3, 4, 7, 8, and 10 of tokenization_bench
without loading or running any VLM weights.
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

import run_tokenization_bench as tb  # noqa: E402


def mock_smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 784,
    max_pixels: int = 1280 * 784,
) -> tuple[int, int]:
    """Deterministic mirror of qwen_vl_utils.smart_resize for offline unit tests (NEW CODE)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


class MockProcessor:
    """Minimal processor stub computing exact Qwen2.5-VL image_grid_thw counts (NEW CODE)."""

    def apply_chat_template(self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return str(len(messages))

    def __call__(self, text: list[str], images: list[Image.Image] | None = None, return_tensors: str = "pt") -> dict[str, Any]:
        if not images:
            return {"image_grid_thw": None}
        grids = []
        for im in images:
            w, h = im.size
            assert w % 28 == 0 and h % 28 == 0, f"Image not multiple of 28: {(w, h)}"
            grids.append([1, h // 14, w // 14])
        return {"image_grid_thw": np.asarray(grids, dtype=np.int64)}


def default_adapter_lib() -> Path:
    name = "geo_pyramid_adapter.dll" if os.name == "nt" else "libgeo_pyramid_adapter.so"
    return BENCH_DIR / "geo-pyramid-adapter" / "target" / "release" / name


class TestTokenizationHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adapter = tb.GeoPyramidAdapter(default_adapter_lib())
        cls.prereg = tb.load_prereg(BENCH_DIR / "PREREG.json")
        cls.proc = MockProcessor()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.adapter.close()

    # PROOF 1: Coordinate scoring on synthetic 1280x4171 page across all 4 arms
    def test_1_coordinate_scoring_1280x4171_all_arms(self) -> None:
        w, h = 1280, 4171
        gt_box = (534.0, 45.0, 685.0, 67.0)  # real Mind2Web test_task[0] rect "534,45,151,22"
        target_cx = 0.5 * (gt_box[0] + gt_box[2])  # 609.5
        target_cy = 0.5 * (gt_box[1] + gt_box[3])  # 56.0

        prev_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        # Change a UI region covering the target box so all crop arms emit a crop containing it.
        curr_rgb[20:320, 480:760] = 220
        curr_img = Image.fromarray(curr_rgb)

        for arm in self.prereg["arms"]:
            crops, _, _ = tb.build_arm_inputs(
                arm,
                curr_img,
                curr_rgb,
                prev_rgb,
                self.adapter,
                tau=8,
                min_depth=2,
                smart_resize_fn=mock_smart_resize,
            )
            metas = [m for m, _ in crops]
            # Locate the emitted region containing the target center.
            hit_region = None
            for idx, m in enumerate(metas):
                x0, y0, x1, y1 = m.box
                if x0 <= target_cx <= x1 and y0 <= target_cy <= y1:
                    hit_region = idx
                    break
            self.assertIsNotNone(hit_region, f"{arm}: no emitted crop covered target box")
            m = metas[hit_region]
            sx0, sy0 = m.scaled_origin
            # Model clicks the exact center of the target in the received region image's pixel space.
            model_x = target_cx * m.scale_x - sx0
            model_y = target_cy * m.scale_y - sy0
            pred_json = f'{{"op": "CLICK", "region": {hit_region}, "x": {model_x:.4f}, "y": {model_y:.4f}, "value": ""}}'
            p_op, p_reg, p_x, p_y, p_val = tb.parse_prediction(pred_json)
            full_x, full_y = tb.map_prediction_to_full_page(p_reg, p_x, p_y, metas)
            has_gt, elem_ok, op_f1, step_ok = tb.score_step(
                p_op, full_x, full_y, p_val, "CLICK", "", [gt_box]
            )
            self.assertEqual(has_gt, 1)
            self.assertAlmostEqual(full_x, target_cx, places=3, msg=f"{arm} full_x mismatch")
            self.assertAlmostEqual(full_y, target_cy, places=3, msg=f"{arm} full_y mismatch")
            self.assertEqual(elem_ok, 1, f"{arm}: failed to score correct click as element_correct=1")
            self.assertEqual(op_f1, 1.0, f"{arm}: op_f1 mismatch")
            self.assertEqual(step_ok, 1, f"{arm}: failed to score correct step as step_success=1")

    # PROOF 2: Resolution parity (pixels-per-page-pixel equal across all 4 arms on one frame)
    def test_2_resolution_parity_equal_pixels_per_page_pixel(self) -> None:
        for (w, h) in ((1280, 4171), (1920, 1080)):
            prev_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            curr_rgb = prev_rgb.copy()
            curr_rgb[100:500, 200:700] = 180
            curr_img = Image.fromarray(curr_rgb)

            u_crops, _, _ = tb.build_arm_inputs(
                "uniform_grid", curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
            )
            u_ppp = u_crops[0][0].pixels_per_page_pixel

            for arm in self.prereg["arms"]:
                crops, _, _ = tb.build_arm_inputs(
                    arm, curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
                )
                self.assertGreater(len(crops), 0)
                for meta, pil_im in crops:
                    self.assertAlmostEqual(
                        meta.pixels_per_page_pixel,
                        u_ppp,
                        places=12,
                        msg=f"{arm} on {w}x{h} broke resolution parity: {meta.pixels_per_page_pixel} != {u_ppp}",
                    )
                    self.assertEqual(pil_im.size[0] % 28, 0)
                    self.assertEqual(pil_im.size[1] % 28, 0)

    # PROOF 3: Pre-registration CLI refusal on --tau 9
    def test_3_prereg_refuses_cli_mismatch(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(BENCH_DIR / "run_tokenization_bench.py"), "--tau", "9"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0, "Expected non-zero exit code on --tau 9")
        self.assertIn("--tau=9", proc.stderr)
        self.assertIn("PREREG.json requires 8", proc.stderr)

    # PROOF 4a: Sanity check checks EVERY changed frame (>25 frames, no cap) and fails on 0 frames
    def test_4a_sanity_check_no_25_frame_cap_and_zero_frames_fails(self) -> None:
        w, h = 640, 480
        steps = []
        for s in range(31):  # 30 transitions (> 25 old cap)
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            arr[20 + s * 4 : 60 + s * 4, 20 : 120] = 200
            steps.append(
                {
                    "screenshot": Image.fromarray(arr),
                    "confirmed_task": "test",
                    "action_reprs": [f"act {i}" for i in range(31)],
                }
            )
        res = tb.run_sanity_check(
            [("test_task", "traj0", steps)], self.adapter, self.proc, mock_smart_resize, tau=8
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["frames_checked"], 30)

        # 0 changed frames must raise RuntimeError
        same_arr = np.zeros((h, w, 3), dtype=np.uint8)
        same_steps = [
            {"screenshot": Image.fromarray(same_arr), "confirmed_task": "t", "action_reprs": ["a", "b"]},
            {"screenshot": Image.fromarray(same_arr), "confirmed_task": "t", "action_reprs": ["a", "b"]},
        ]
        with self.assertRaises(RuntimeError) as ctx:
            tb.run_sanity_check(
                [("test_task", "traj_zero", same_steps)], self.adapter, self.proc, mock_smart_resize, tau=8
            )
        self.assertIn("0 changed frames", str(ctx.exception))

    # PROOF 4b: Sanity check raises RuntimeError when one region box is shifted
    def test_4b_sanity_check_shifted_box_raises_runtime_error(self) -> None:
        w, h = 1920, 1080
        prev_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        curr_rgb[200:400, 300:600] = 200
        img = Image.fromarray(curr_rgb)

        crops_geo, cnt_g, reg_g = tb.build_arm_inputs(
            "geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        crops_raw, cnt_r, reg_r = tb.build_arm_inputs(
            "changed_tile_skip_raw", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        # Inject one 1-pixel shifted box into crops_raw[0].
        m0, im0 = crops_raw[0]
        x0, y0, x1, y1 = m0.box
        shifted_meta = dataclasses.replace(m0, box=(x0 + 1, y0, x1 + 1, y1))
        crops_raw_bad = [(shifted_meta, im0)] + crops_raw[1:]

        with self.assertRaises(RuntimeError) as ctx:
            tb.verify_sanity_pair(
                "test_task",
                "traj_shift",
                1,
                crops_geo,
                cnt_g,
                reg_g,
                crops_raw_bad,
                cnt_r,
                reg_r,
                "click button",
                [],
                (w, h),
                self.proc,
            )
        self.assertIn("region box mismatch", str(ctx.exception))

    # PROOF 7: Synthetic 14-vs-17 fair coalescing test (greedy row-major merges into fewer regions than Geo)
    def test_7_fair_coalescing_synthetic_14_vs_17(self) -> None:
        prev_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        curr_rgb[200:400, 300:600] = 200
        img = Image.fromarray(curr_rgb)

        crops_geo5, cnt5, reg5 = tb.build_arm_inputs(
            "geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        crops_raw, cntr, regr = tb.build_arm_inputs(
            "changed_tile_skip_raw", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        crops_geo2, cnt2, reg2 = tb.build_arm_inputs(
            "geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
        )
        crops_greedy, cntd, regd = tb.build_arm_inputs(
            "changed_tile_skip_downsized", img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
        )
        self.assertEqual(cnt5, 35)
        self.assertEqual(reg5, 35)
        self.assertEqual(cntr, 35)
        self.assertEqual(regr, 35)
        self.assertEqual(cnt2, 35)
        self.assertEqual(cntd, 35)
        self.assertEqual(reg2, 17, "Expected geo_quadtree(min_depth=2) to emit 17 regions")
        self.assertEqual(regd, 14, "Expected greedy row-major control to emit 14 regions")
        self.assertLess(regd, reg2, "Greedy control merges into fewer regions (14 < 17) on unaligned box")

        # Verify visual token counts side by side via MockProcessor.
        vt_geo2 = tb.count_visual_tokens(self.proc(["t"], images=[im for _, im in crops_geo2]))
        vt_greedy = tb.count_visual_tokens(self.proc(["t"], images=[im for _, im in crops_greedy]))
        self.assertGreater(vt_geo2, 0)
        self.assertGreater(vt_greedy, 0)

    # PROOF 8: Paired exact two-sided McNemar test
    def test_8_exact_mcnemar_test(self) -> None:
        alpha = float(self.prereg["stats_alpha"])
        # Identical outcomes -> p = 1.0, not significant
        r_eq = tb.exact_mcnemar_test([1, 0, 1, 1, 0], [1, 0, 1, 1, 0], alpha)
        self.assertEqual(r_eq["p_value"], 1.0)
        self.assertFalse(r_eq["significant"])
        # 10 uniform-only vs 0 arm-only -> p = 2 / 2^10 = 0.001953125 < 0.05
        r_sig = tb.exact_mcnemar_test([1] * 10, [0] * 10, alpha)
        self.assertAlmostEqual(r_sig["p_value"], 2.0 / 1024.0, places=9)
        self.assertTrue(r_sig["significant"])

    # PROOF 10: Committed summary.md matches render_summary_markdown(prereg) verbatim
    def test_10_summary_md_matches_script_template(self) -> None:
        on_disk = (BENCH_DIR / "results" / "summary.md").read_text(encoding="utf-8")
        expected = tb.render_summary_markdown(self.prereg)
        self.assertEqual(on_disk, expected)
        self.assertNotIn("min_depth=5`, sanity", on_disk)
        self.assertIn("not yet run", on_disk)


if __name__ == "__main__":
    unittest.main()
