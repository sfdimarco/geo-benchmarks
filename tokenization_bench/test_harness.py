#!/usr/bin/env python3
"""
NEW CODE: Round 3 hardened unit test suite for tokenization_bench.
Verifies Fixes 1-8 and 10 without loading or running any VLM weights.
Note: Uses MockProcessor and mock_smart_resize; real Qwen2.5-VL AutoProcessor has not been run here.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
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

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return str(len(messages))

    def __call__(
        self,
        text: list[str],
        images: list[Image.Image] | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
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


def make_textured_page(w: int, h: int) -> np.ndarray:
    """Create a synthetic RGB page where every pixel has a position-dependent unique RGB value."""
    ys = np.arange(h, dtype=np.int32)[:, None]
    xs = np.arange(w, dtype=np.int32)[None, :]
    r = ((xs * 7 + ys * 3 + 17) % 240 + 10).astype(np.uint8)
    g = ((xs * 13 + ys * 17 + 31) % 240 + 10).astype(np.uint8)
    b = ((xs * 29 + ys * 5 + 53) % 240 + 10).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


class TestTokenizationHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.adapter = tb.GeoPyramidAdapter(default_adapter_lib())
        cls.prereg = tb.load_prereg(BENCH_DIR / "PREREG.json", BENCH_DIR / "PREREG.json.sha256")
        cls.proc = MockProcessor()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.adapter.close()

    # -----------------------------------------------------------------------
    # FIX 1 PROOF (b) & (c): Same-page subset shared across all arms (including
    # uniform_grid) with identical subset step keys, count > 0, and McNemar n > 0.
    # -----------------------------------------------------------------------
    def test_fix1_same_page_subset_shared_across_all_arms_and_mcnemar(self) -> None:
        w, h = 1920, 1080
        base = np.zeros((h, w, 3), dtype=np.uint8)
        steps = []
        # Step 0: initial full frame
        # Steps 1..4: small localized changes (< 0.25 of 1024 tiles -> IN same-page subset)
        # Step 5: full-screen navigation (100% tiles changed -> NOT in same-page subset)
        for s in range(6):
            arr = base.copy()
            if 1 <= s <= 4:
                arr[200 : 260, 300 + s * 20 : 380 + s * 20] = 200
            elif s == 5:
                arr[:, :] = 150
            steps.append(
                {
                    "screenshot": Image.fromarray(arr),
                    "confirmed_task": "click localized button",
                    "action_reprs": [f"step {i}" for i in range(6)],
                }
            )

        trajs = [("test_task", "traj_sub", steps)]
        thr = float(self.prereg["same_page_subset_max_changed_tile_share"])
        step_meta = tb.classify_trajectory_steps(trajs, tau=8, subset_threshold=thr)

        expected_subset_keys = {("test_task", "traj_sub", i) for i in (1, 2, 3, 4)}
        self.assertGreater(len(expected_subset_keys), 0)

        arms = list(self.prereg["arms"])
        trial_records_by_arm: dict[str, list[list[dict[str, Any]]]] = {a: [] for a in arms}
        for arm in arms:
            arm_recs: list[dict[str, Any]] = []
            prev_rgb = None
            for step_idx, row in enumerate(steps):
                img = row["screenshot"].convert("RGB")
                curr_rgb = np.asarray(img, dtype=np.uint8)
                smeta = step_meta[("test_task", "traj_sub", step_idx)]
                crops, _, reg_cnt = tb.build_arm_inputs(
                    arm, img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
                )
                pad_t, cnt_t = tb.compute_padded_and_content_tokens([m for m, _ in crops])
                # Synthetic deterministic outcomes so McNemar has paired steps.
                hit = 1 if (arm == "uniform_grid" or step_idx % 2 == 0) else 0
                arm_recs.append(
                    {
                        "trial": 0,
                        "arm": arm,
                        "split": "test_task",
                        "annotation_id": "traj_sub",
                        "step_idx": step_idx,
                        "changed_tiles": smeta["changed_tiles"],
                        "changed_tile_share": smeta["changed_tile_share"],
                        "is_same_page_subset": smeta["is_same_page_subset"],
                        "emitted_regions": reg_cnt,
                        "padded_tokens": pad_t,
                        "content_tokens": cnt_t,
                        "total_input_tokens": pad_t + 32,
                        "cpu_frontend_ms": 1.0,
                        "gpu_inference_ms": 10.0,
                        "has_gt_bbox": 1,
                        "element_correct": hit,
                        "op_f1": float(hit),
                        "step_success": hit,
                    }
                )
                prev_rgb = curr_rgb
            trial_records_by_arm[arm].append(arm_recs)

        # Every arm (including uniform_grid) must have the exact same subset step keys and count > 0.
        for arm in arms:
            arm_sub_keys = {
                (r["split"], r["annotation_id"], r["step_idx"])
                for r in trial_records_by_arm[arm][0]
                if r["is_same_page_subset"]
            }
            self.assertEqual(arm_sub_keys, expected_subset_keys, f"{arm} subset keys mismatch")
            self.assertGreater(len(arm_sub_keys), 0)

        # Summary table for subset must NOT be empty for uniform_grid or any other arm.
        subset_rows = tb.summarize_records(arms, trial_records_by_arm, subset_only=True)
        for row in subset_rows:
            self.assertNotEqual(row["mean_padded_tokens"], "n/a", f"{row['arm']} subset row empty")
            self.assertNotEqual(row["element_acc"], "n/a", f"{row['arm']} subset acc empty")

        # Subset McNemar must receive n == 4 > 0 paired steps for every arm vs uniform_grid.
        t0 = {a: trial_records_by_arm[a][0] for a in arms}
        stats_sub = tb.compute_paired_stats(arms, t0, alpha=0.05, subset_only=True)
        for arm in arms:
            if arm == "uniform_grid":
                continue
            self.assertEqual(stats_sub[arm]["element_acc"]["n_steps"], 4)
            self.assertEqual(stats_sub[arm]["step_sr"]["n_steps"], 4)

    # -----------------------------------------------------------------------
    # FIX 2 PROOF (b): Hand-computed Holm-Bonferroni adjustments + 12-test family
    # -----------------------------------------------------------------------
    def test_fix2_holm_bonferroni_hand_computed_and_family_12(self) -> None:
        # Case 1: [0.004, 0.015, 0.040, 0.200] (m=4, alpha=0.05)
        # Hand-computed: 0.004*4=0.016 (sig), 0.015*3=0.045 (sig), 0.040*2=0.080 (ns), 0.200*1=0.200 (ns)
        res1 = tb.holm_bonferroni_adjust([0.004, 0.015, 0.040, 0.200], alpha=0.05)
        for (got_p, got_s), (exp_p, exp_s) in zip(
            res1, [(0.016, True), (0.045, True), (0.080, False), (0.200, False)]
        ):
            self.assertAlmostEqual(got_p, exp_p, places=12)
            self.assertEqual(got_s, exp_s)

        # Case 2: Monotonicity step-down enforcement on [0.010, 0.012, 0.013, 0.500]
        # 0.010*4=0.040; 0.012*3=0.036 -> max(0.040, 0.036)=0.040; 0.013*2=0.026 -> 0.040; 0.500*1=0.500
        res2 = tb.holm_bonferroni_adjust([0.010, 0.012, 0.013, 0.500], alpha=0.05)
        for (got_p, got_s), (exp_p, exp_s) in zip(
            res2, [(0.040, True), (0.040, True), (0.040, True), (0.500, False)]
        ):
            self.assertAlmostEqual(got_p, exp_p, places=12)
            self.assertEqual(got_s, exp_s)

        # Case 3: Unsorted input order preserved
        res3 = tb.holm_bonferroni_adjust([0.200, 0.004, 0.040, 0.015], alpha=0.05)
        self.assertAlmostEqual(res3[0][0], 0.200, places=12)
        self.assertAlmostEqual(res3[1][0], 0.016, places=12)
        self.assertAlmostEqual(res3[2][0], 0.080, places=12)
        self.assertAlmostEqual(res3[3][0], 0.045, places=12)

        # Case 4: Full 12-test family via apply_holm_to_family (3 arms x 2 metrics x 2 populations)
        arms = list(self.prereg["arms"])
        raw_ps = [0.001, 0.004, 0.005, 0.010, 0.020, 0.030, 0.040, 0.050, 0.100, 0.200, 0.500, 1.000]
        stats_all: dict[str, dict[str, Any]] = {}
        stats_sub: dict[str, dict[str, Any]] = {}
        idx = 0
        for pop in (stats_all, stats_sub):
            for arm in arms[1:]:
                pop[arm] = {}
                for metric in ("element_acc", "step_sr"):
                    pop[arm][metric] = {"p_value_raw": raw_ps[idx]}
                    idx += 1
        tb.apply_holm_to_family(
            stats_all,
            stats_sub,
            arms,
            alpha=float(self.prereg["stats_alpha"]),
            expected_family_size=int(self.prereg["stats_family_size"]),
        )
        # Smallest p=0.001 * 12 = 0.012 (< 0.05 -> True)
        self.assertAlmostEqual(stats_all["geo_quadtree"]["element_acc"]["p_value_holm"], 0.012, places=12)
        self.assertTrue(stats_all["geo_quadtree"]["element_acc"]["significant_holm"])
        # Second p=0.004 * 11 = 0.044 (< 0.05 -> True)
        self.assertAlmostEqual(stats_all["geo_quadtree"]["step_sr"]["p_value_holm"], 0.044, places=12)
        self.assertTrue(stats_all["geo_quadtree"]["step_sr"]["significant_holm"])
        # Third p=0.005 * 10 = 0.050 (not < 0.05 -> False)
        self.assertAlmostEqual(
            stats_all["changed_tile_skip_raw"]["element_acc"]["p_value_holm"], 0.050, places=12
        )
        self.assertFalse(stats_all["changed_tile_skip_raw"]["element_acc"]["significant_holm"])

    # -----------------------------------------------------------------------
    # FIX 3 PROOF: Every pinned field mismatch returns exit 2, plus modified PREREG.json refused.
    # -----------------------------------------------------------------------
    def test_fix3_prereg_all_pinned_fields_and_modified_file_refused(self) -> None:
        script = str(BENCH_DIR / "run_tokenization_bench.py")
        mismatch_cases = [
            (["--base-seed", "12345"], "--base-seed"),
            (
                ["--arms", "uniform_grid,changed_tile_skip_raw,geo_quadtree,changed_tile_skip_downsized"],
                "--arms",
            ),
            (["--arms", "uniform_grid,geo_quadtree"], "--arms"),
            (["--alpha", "0.01"], "--alpha"),
            (["--correction-method", "none"], "--correction-method"),
            (["--subset-threshold", "0.50"], "--subset-threshold"),
            (["--dataset-revision", "0000000000000000000000000000000000000000"], "--dataset-revision"),
            (["--model-revision", "0000000000000000000000000000000000000000"], "--model-revision"),
            (["--tau", "9"], "--tau"),
            (["--min-depth", "3"], "--min-depth"),
            (["--trials", "3"], "--trials"),
            (["--max-trajectories", "50"], "--max-trajectories"),
            (["--max-new-tokens", "128"], "--max-new-tokens"),
        ]
        for cli_args, expected_flag in mismatch_cases:
            proc = subprocess.run(
                [sys.executable, script, *cli_args],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                2,
                f"Expected exit code 2 for {cli_args}, got {proc.returncode}: {proc.stderr}",
            )
            self.assertIn(expected_flag, proc.stderr)

        # Modified copy of PREREG.json must be refused by SHA256 verification (exit 2).
        tampered = dict(self.prereg)
        tampered["tau"] = 9
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(tampered, tf, indent=2)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, script, "--prereg", str(tmp_path), "--tau", "9"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("PREREG.json SHA256 mismatch", proc.stderr)
        finally:
            tmp_path.unlink(missing_ok=True)

    # -----------------------------------------------------------------------
    # FIX 4 PROOF (b): Reproduces padding overhead on 1280x4171 and 1920x1080 frames.
    # -----------------------------------------------------------------------
    def test_fix4_padding_overhead_1280x4171_and_1920x1080(self) -> None:
        # 1920x1080 with [200:400, 300:600] changed reproduces exact 1.40 / 1.68 / 1.40 / 1.00 overheads.
        w1, h1 = 1920, 1080
        p1 = np.zeros((h1, w1, 3), dtype=np.uint8)
        c1 = p1.copy()
        c1[200:400, 300:600] = 200
        im1 = Image.fromarray(c1)

        ratios_1080: dict[str, float] = {}
        for arm in self.prereg["arms"]:
            crops, _, _ = tb.build_arm_inputs(arm, im1, c1, p1, self.adapter, 8, 2, mock_smart_resize)
            pad_t, cnt_t = tb.compute_padded_and_content_tokens([m for m, _ in crops])
            ratios_1080[arm] = pad_t / cnt_t

        self.assertAlmostEqual(ratios_1080["uniform_grid"], 1.00, places=2)
        self.assertAlmostEqual(ratios_1080["geo_quadtree"], 1.40, places=2)
        self.assertAlmostEqual(ratios_1080["changed_tile_skip_raw"], 1.68, places=2)
        self.assertAlmostEqual(ratios_1080["changed_tile_skip_downsized"], 1.40, places=2)

        # 1280x4171 with [100:500, 200:700] changed: uniform 1.00, skip_raw 1.69, geo 1.43, greedy 1.30.
        # (On 532x1792, 1x1 & 2x2 widths pad by 28/16.625=1.68x while a 4x4 block pads by 84/66.5=1.26x;
        # greedy unaligned coalescing forms one extra 4x4 block vs quadtree-aligned geo.)
        w2, h2 = 1280, 4171
        p2 = np.zeros((h2, w2, 3), dtype=np.uint8)
        c2 = p2.copy()
        c2[100:500, 200:700] = 200
        im2 = Image.fromarray(c2)

        ratios_tall: dict[str, float] = {}
        for arm in self.prereg["arms"]:
            crops, _, _ = tb.build_arm_inputs(arm, im2, c2, p2, self.adapter, 8, 2, mock_smart_resize)
            pad_t, cnt_t = tb.compute_padded_and_content_tokens([m for m, _ in crops])
            ratios_tall[arm] = pad_t / cnt_t

        self.assertAlmostEqual(ratios_tall["uniform_grid"], 1.00, places=2)
        self.assertAlmostEqual(ratios_tall["changed_tile_skip_raw"], 1.69, places=2)
        self.assertAlmostEqual(ratios_tall["geo_quadtree"], 1.43, places=2)
        self.assertAlmostEqual(ratios_tall["changed_tile_skip_downsized"], 1.30, places=2)
        self.assertGreater(ratios_tall["changed_tile_skip_raw"], ratios_tall["geo_quadtree"])

    # -----------------------------------------------------------------------
    # FIX 5 PROOF: Non-circular resolution parity test measuring real sliced
    # pixel dimensions, anisotropic scale_x & scale_y separately, and exact
    # pixel equality at scaled_origin (fails if slice is offset by 1 px).
    # -----------------------------------------------------------------------
    def test_fix5_resolution_parity_non_circular_real_pixels(self) -> None:
        for (w, h) in ((1280, 4171), (1920, 1080)):
            prev_rgb = make_textured_page(w, h)
            curr_rgb = prev_rgb.copy()
            # Mutate a region with distinct non-constant RGB pixels so every pixel is unique.
            curr_rgb[100:500, 200:700] = (255 - prev_rgb[100:500, 200:700]).astype(np.uint8)
            curr_img = Image.fromarray(curr_rgb)

            u_crops, _, _ = tb.build_arm_inputs(
                "uniform_grid", curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
            )
            u_arr = np.asarray(u_crops[0][1])
            u_rh, u_rw = u_arr.shape[:2]
            expected_sx = u_rw / float(w)
            expected_sy = u_rh / float(h)

            if (w, h) == (1280, 4171):
                # Confirm scale_x and scale_y are genuinely anisotropic on tall pages.
                self.assertNotAlmostEqual(expected_sx, expected_sy, places=3)

            for arm in ("geo_quadtree", "changed_tile_skip_raw", "changed_tile_skip_downsized"):
                crops, _, _ = tb.build_arm_inputs(
                    arm, curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
                )
                self.assertGreater(len(crops), 0)
                for meta, pil_im in crops:
                    crop_arr = np.asarray(pil_im)
                    rh, rw = crop_arr.shape[:2]
                    self.assertEqual(rw % 28, 0)
                    self.assertEqual(rh % 28, 0)

                    cw_actual, ch_actual = meta.content_size
                    x0, y0, x1, y1 = meta.box
                    box_w = x1 - x0
                    box_h = y1 - y0
                    sx0, sy0 = meta.scaled_origin

                    # 1. Measure real per-axis scales independently from actual sliced array dims.
                    real_sx = cw_actual / float(box_w)
                    real_sy = ch_actual / float(box_h)
                    self.assertAlmostEqual(real_sx, expected_sx, delta=1.0 / box_w + 1e-9)
                    self.assertAlmostEqual(real_sy, expected_sy, delta=1.0 / box_h + 1e-9)

                    # 2. Check exact top-left and full content pixels against u_arr at scaled_origin.
                    expected_slice = u_arr[sy0 : sy0 + ch_actual, sx0 : sx0 + cw_actual]
                    self.assertEqual(expected_slice.shape[:2], (ch_actual, cw_actual))
                    self.assertTrue(
                        np.array_equal(crop_arr[0, 0], u_arr[sy0, sx0]),
                        f"{arm} top-left pixel at scaled_origin {(sx0, sy0)} does not match scaled page",
                    )
                    self.assertTrue(
                        np.array_equal(crop_arr[:ch_actual, :cw_actual], expected_slice),
                        f"{arm} sliced content pixels differ from scaled page at {(sx0, sy0)}",
                    )

                    # 3. Verify right/bottom padding bands are exact black (0, 0, 0).
                    if cw_actual < rw:
                        self.assertTrue(np.all(crop_arr[:, cw_actual:] == 0))
                    if ch_actual < rh:
                        self.assertTrue(np.all(crop_arr[ch_actual:, :] == 0))

    # -----------------------------------------------------------------------
    # FIX 6 PROOF: Real-pixel target localization (no inverse formula), black
    # padding click scored as miss, and missing region index with 2+ regions scored as miss.
    # -----------------------------------------------------------------------
    def test_fix6_coordinate_scoring_real_pixels_padding_and_missing_region(self) -> None:
        w, h = 1280, 4171
        gt_box = (534.0, 45.0, 685.0, 67.0)  # real Mind2Web test_task[0] "534,45,151,22"

        prev_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        # Changed UI band in gray, with the exact target box painted pure magenta (255, 0, 255).
        curr_rgb[20:320, 480:760] = (120, 120, 120)
        curr_rgb[45:68, 534:686] = (255, 0, 255)
        curr_img = Image.fromarray(curr_rgb)

        for arm in self.prereg["arms"]:
            crops, _, _ = tb.build_arm_inputs(
                arm, curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
            )
            metas = [m for m, _ in crops]

            # Find target purely by inspecting REAL crop RGB pixels (NO inverse formula!).
            best_region = None
            best_count = 0
            best_px_xy = (-1.0, -1.0)
            for idx, (_, pil_im) in enumerate(crops):
                arr = np.asarray(pil_im)
                mask = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 50) & (arr[:, :, 2] > 200)
                cnt = int(mask.sum())
                if cnt > best_count:
                    ys_m, xs_m = np.nonzero(mask)
                    best_count = cnt
                    best_region = idx
                    best_px_xy = (float(xs_m.mean()), float(ys_m.mean()))

            self.assertIsNotNone(best_region, f"{arm}: magenta target pixels not found in any crop")
            self.assertGreater(best_count, 0)

            pred_json = (
                f'{{"op": "CLICK", "region": {best_region}, '
                f'"x": {best_px_xy[0]:.3f}, "y": {best_px_xy[1]:.3f}, "value": ""}}'
            )
            p_op, p_reg, p_x, p_y, p_val = tb.parse_prediction(pred_json)
            full_x, full_y = tb.map_prediction_to_full_page(p_reg, p_x, p_y, metas)
            has_gt, elem_ok, op_f1, step_ok = tb.score_step(
                p_op, full_x, full_y, p_val, "CLICK", "", [gt_box]
            )
            self.assertEqual(has_gt, 1)
            self.assertEqual(elem_ok, 1, f"{arm}: real-pixel click mapped to {(full_x, full_y)} missed {gt_box}")
            self.assertEqual(op_f1, 1.0)
            self.assertEqual(step_ok, 1)

        # Case B: Click inside black right padding MUST score as a miss (even if extrapolated coords
        # would have landed inside a neighboring target box).
        raw_crops, _, _ = tb.build_arm_inputs(
            "changed_tile_skip_raw", curr_img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize
        )
        raw_metas = [m for m, _ in raw_crops]
        padded_idx = next(i for i, m in enumerate(raw_metas) if m.resized_size[0] > m.content_size[0])
        pm = raw_metas[padded_idx]
        pad_arr = np.asarray(raw_crops[padded_idx][1])
        pad_click_x = pm.content_size[0] + 2
        pad_click_y = min(2, pm.content_size[1] - 1)
        self.assertTrue(np.all(pad_arr[pad_click_y, pad_click_x] == 0), "Expected black padding pixel")

        # Put a decoy GT box right at the extrapolated full-page coordinates of the padding click.
        extrap_x = (pm.scaled_origin[0] + pad_click_x) / pm.scale_x
        extrap_y = (pm.scaled_origin[1] + pad_click_y) / pm.scale_y
        decoy_box = (extrap_x - 20.0, extrap_y - 20.0, extrap_x + 20.0, extrap_y + 20.0)
        fx, fy = tb.map_prediction_to_full_page(padded_idx, float(pad_click_x), float(pad_click_y), raw_metas)
        self.assertEqual((fx, fy), (-1.0, -1.0))
        _, elem_pad, _, step_pad = tb.score_step("CLICK", fx, fy, "", "CLICK", "", [decoy_box])
        self.assertEqual(elem_pad, 0, "Click inside black padding must score as a miss")
        self.assertEqual(step_pad, 0)

        # Case C: Missing region index when 2+ regions exist MUST score as a miss.
        self.assertGreaterEqual(len(raw_metas), 2)
        p_op, p_reg, p_x, p_y, p_val = tb.parse_prediction('{"op": "CLICK", "x": 10, "y": 10, "value": ""}')
        self.assertIsNone(p_reg)
        fx2, fy2 = tb.map_prediction_to_full_page(p_reg, p_x, p_y, raw_metas)
        self.assertEqual((fx2, fy2), (-1.0, -1.0))
        _, elem_miss, _, step_miss = tb.score_step(p_op, fx2, fy2, p_val, "CLICK", "", [(0.0, 0.0, 1280.0, 4171.0)])
        self.assertEqual(elem_miss, 0, "Missing region index with 2+ regions must score as a miss")
        self.assertEqual(step_miss, 0)

    # -----------------------------------------------------------------------
    # FIX 7 PROOF: Sanity check explicitly counts zero-change frames as PASS,
    # fails when only one arm returns zero crops, checks >25 frames, and fails on shifted box.
    # -----------------------------------------------------------------------
    def test_fix7_sanity_check_zero_change_one_arm_zero_and_shifted_box(self) -> None:
        w, h = 640, 480

        # 1. Unchanged frame pair: explicit PASS with zero_change_frames_checked == 1
        same = np.zeros((h, w, 3), dtype=np.uint8)
        same_steps = [
            {"screenshot": Image.fromarray(same), "confirmed_task": "t", "action_reprs": ["a", "b"]},
            {"screenshot": Image.fromarray(same), "confirmed_task": "t", "action_reprs": ["a", "b"]},
        ]
        res_zero = tb.run_sanity_check(
            [("test_task", "traj_zero", same_steps)], self.adapter, self.proc, mock_smart_resize, tau=8
        )
        self.assertEqual(res_zero["status"], "PASS")
        self.assertEqual(res_zero["total_frames_checked"], 1)
        self.assertEqual(res_zero["changed_frames_checked"], 0)
        self.assertEqual(res_zero["zero_change_frames_checked"], 1)

        # 2. Mixed 32-step trajectory (28 changed + 3 zero-change = 31 transitions > 25 cap)
        steps = []
        for s in range(32):
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            eff = s if s not in (5, 12, 20) else s - 1
            arr[20 + eff * 3 : 60 + eff * 3, 20 : 120] = 200
            steps.append(
                {
                    "screenshot": Image.fromarray(arr),
                    "confirmed_task": "mixed",
                    "action_reprs": [f"a{i}" for i in range(32)],
                }
            )
        res_mix = tb.run_sanity_check(
            [("test_task", "traj_mix", steps)], self.adapter, self.proc, mock_smart_resize, tau=8
        )
        self.assertEqual(res_mix["status"], "PASS")
        self.assertEqual(res_mix["total_frames_checked"], 31)
        self.assertEqual(res_mix["changed_frames_checked"], 28)
        self.assertEqual(res_mix["zero_change_frames_checked"], 3)

        # 3. One arm returns 0 crops while the other returns non-zero crops -> MUST FAIL
        prev_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        curr_rgb[200:400, 300:600] = 200
        img = Image.fromarray(curr_rgb)
        crops_geo, cnt_g, reg_g = tb.build_arm_inputs(
            "geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        crops_raw, cnt_r, reg_r = tb.build_arm_inputs(
            "changed_tile_skip_raw", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize
        )
        with self.assertRaises(RuntimeError) as ctx_a:
            tb.verify_sanity_pair(
                "test_task", "traj_one_zero", 1, [], 0, 0, crops_raw, cnt_r, reg_r, "t", [], (1920, 1080), self.proc
            )
        self.assertIn("one arm returned 0 crops", str(ctx_a.exception))

        with self.assertRaises(RuntimeError) as ctx_b:
            tb.verify_sanity_pair(
                "test_task", "traj_one_zero", 1, crops_geo, cnt_g, reg_g, [], 0, 0, "t", [], (1920, 1080), self.proc
            )
        self.assertIn("one arm returned 0 crops", str(ctx_b.exception))

        # 4. Shifted box injection -> MUST FAIL
        m0, im0 = crops_raw[0]
        x0, y0, x1, y1 = m0.box
        shifted_meta = dataclasses.replace(m0, box=(x0 + 1, y0, x1 + 1, y1))
        crops_raw_bad = [(shifted_meta, im0)] + crops_raw[1:]
        with self.assertRaises(RuntimeError) as ctx_s:
            tb.verify_sanity_pair(
                "test_task", "traj_shift", 1, crops_geo, cnt_g, reg_g, crops_raw_bad, cnt_r, reg_r, "t", [], (1920, 1080), self.proc
            )
        self.assertIn("region box mismatch", str(ctx_s.exception))

        # 5. Zero transition frames (only 1-step trajectory) -> MUST FAIL
        with self.assertRaises(RuntimeError):
            tb.run_sanity_check(
                [("test_task", "traj_1step", [same_steps[0]])], self.adapter, self.proc, mock_smart_resize, tau=8
            )

    # -----------------------------------------------------------------------
    # Fair coalescing synthetic 14-vs-17 regression test
    # -----------------------------------------------------------------------
    def test_fair_coalescing_synthetic_14_vs_17(self) -> None:
        prev_rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
        curr_rgb = prev_rgb.copy()
        curr_rgb[200:400, 300:600] = 200
        img = Image.fromarray(curr_rgb)

        _, cnt5, reg5 = tb.build_arm_inputs("geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize)
        _, cntr, regr = tb.build_arm_inputs("changed_tile_skip_raw", img, curr_rgb, prev_rgb, self.adapter, 8, 5, mock_smart_resize)
        crops_geo2, _, reg2 = tb.build_arm_inputs("geo_quadtree", img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize)
        crops_greedy, _, regd = tb.build_arm_inputs("changed_tile_skip_downsized", img, curr_rgb, prev_rgb, self.adapter, 8, 2, mock_smart_resize)

        self.assertEqual((cnt5, reg5, cntr, regr), (35, 35, 35, 35))
        self.assertEqual(reg2, 17)
        self.assertEqual(regd, 14)
        self.assertLess(regd, reg2)
        pad_g, cnt_g = tb.compute_padded_and_content_tokens([m for m, _ in crops_geo2])
        pad_d, cnt_d = tb.compute_padded_and_content_tokens([m for m, _ in crops_greedy])
        self.assertEqual(pad_g, 58)
        self.assertEqual(pad_d, 58)
        self.assertAlmostEqual(cnt_g, cnt_d, places=6)

    # -----------------------------------------------------------------------
    # Summary template exact match + Fix 8 honest labels present
    # -----------------------------------------------------------------------
    def test_summary_md_matches_script_template_and_honest_labels(self) -> None:
        on_disk = (BENCH_DIR / "results" / "summary.md").read_text(encoding="utf-8")
        expected = tb.render_summary_markdown(self.prereg)
        self.assertEqual(on_disk, expected)
        self.assertIn("MockProcessor", on_disk)
        self.assertIn("Linux has not been run yet", on_disk)
        self.assertIn("only Trial 0 is used for the paired McNemar tests", on_disk)
        self.assertIn("dominated by Python", on_disk)
        self.assertIn("Holm-Adjusted p (m=12)", on_disk)
        self.assertIn("Mean Padded Visual Tokens/Frame (Headline)", on_disk)
        self.assertIn("Mean Content Visual Tokens/Frame (Unpadded)", on_disk)


if __name__ == "__main__":
    unittest.main()
