# Tokenization Benchmark Results (Not Yet Run)

## Pre-Registered Protocol (`PREREG.json`)
- Dataset: `osunlp/Multimodal-Mind2Web` @ `1b4c6a8cf9f77b7a5e0d641959935c80c4a05889` (`test_task, test_website, test_domain`; first `1000` trajectories)
- Trajectory selection: Group rows by (split, annotation_id); sort keys lexicographically by (split, annotation_id); take the first max_trajectories=1000 trajectories; within each trajectory sort steps ascending by int(target_action_index).
- Model: `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` (`greedy (do_sample=False)`, `max_new_tokens=64`)
- Parameters: `base_seed=1845852798`, `tau=8`, `min_depth=2`, `trials=5`, `arms=['uniform_grid', 'geo_quadtree', 'changed_tile_skip_raw', 'changed_tile_skip_downsized']`
- Resolution parity policy: uniform_scaled_padded_to_28: on every step, compute uniform_grid dimensions (u_rw, u_rh) via smart_resize(H, W, factor=28, min_pixels=256*784, max_pixels=1280*784), pre-scale the page once to (u_rw, u_rh), slice every crop arm region from that scaled canvas at identical pixels-per-page-pixel (u_rw * u_rh) / (W * H), and right/bottom zero-pad each crop to a multiple of 28 px without resampling. No 5th uniform_native arm is included. Both padded_tokens (what the model pays, headline) and content_tokens (unpadded content area / 784) are reported.
- Padding click policy: miss: any predicted (x, y) falling inside right/bottom zero-padding (x < 0, y < 0, x >= content_w, or y >= content_h) or missing/invalid region index when 2+ regions exist maps to (-1.0, -1.0) and scores as element_correct=0, step_success=0.
- Context policy: stateless_steps: each step sends only the current step's visual input(s) plus up to 5 previous action_reprs text strings (no prior frame images retained in context). Frame 0 of each trajectory sends the full uniform-scaled frame in all arms. Total tokens per task equals the sum of total_input_tokens across all steps in that trajectory.
- Same-page subset threshold: `t > 0` and `changed_tile_share < 0.25` (computed once per step from the shared change mask and applied to every arm, including `uniform_grid`)
- Paired significance test: `exact_two_sided_mcnemar` vs. `uniform_grid` with `holm_bonferroni` correction across all `12` tests (`3 arms x 2 metrics x 2 populations`) at family-wise `alpha=0.05`
- Follow-up consecutive-screen dataset (not run here): `xlangai/AgentNet` @ `d76ee50a63fad81cfdbe576416757d7c2091ed50` (agentnet_ubuntu_5k.jsonl + ubuntu_images/ (1920x1080 consecutive Ubuntu desktop recordings); OpenCUA: Open Foundations for Computer-Use Agents (arXiv:2508.09123))

## Honest Status & Known Limitations
- Processor status: unit tests use a mock (`MockProcessor`, `mock_smart_resize`); the real `Qwen/Qwen2.5-VL-7B-Instruct` `AutoProcessor` (`min_pixels=784`, `max_pixels=1003520`) has not been run yet (see `scripts/check_real_processor.py`).
- Platform status: Linux has not been run yet (neither the Linux native `#[cfg(target_os = "linux")]` build nor `bash tokenization_bench/run.sh`).
- Greedy accuracy trials: greedy decoding (`do_sample=False`) makes the 5 trials near-duplicates for accuracy; only Trial 0 is used for the paired McNemar tests, and the 5 trials are reported for timing spread only.
- CPU timing scope: CPU front-end timing is dominated by Python (`Python + NumPy + PIL + ctypes` overhead: pixel diff, pyramid update, region emit, crop, padding, and resize, excluding disk I/O), not the Rust pyramid alone.
- Padding overhead disclosure: padding each crop to a multiple of 28 px inflates crop-arm tokens relative to unpadded content; the headline token columns report `padded_tokens` (what the model really pays), with `content_tokens` and `padded/content` ratio shown alongside.

## Run Environment & Gates
- Host: OS=`not yet run` | Kernel=`not yet run` | CPU=`not yet run` | GPU=`not yet run`
- Toolchain: Python=`not yet run` | rustc=`not yet run` | cargo=`not yet run` | git HEAD=`not yet run`
- Sanity check (`geo_quadtree` at `min_depth=5` == `changed_tile_skip_raw` on every `t > 0` frame, boxes + tokens + zero-change count): `not yet run`
- Changed-tile share distribution (`t > 0`, min/p25/median/mean/p75/p99/max): `not yet run`

## All Steps
| Arm | Timing Trials | Mean Padded Visual Tokens/Frame (Headline) | P99 Padded Visual Tokens/Frame | Mean Content Visual Tokens/Frame (Unpadded) | Padding Overhead (Padded/Content) | CPU Front-End Mean ms/Frame (min/med/max) | CPU Front-End P99 ms/Frame (min/med/max) | CPU Front-End Batch ms (min/med/max) | Inference ms/Step (min/med/max) | Total Tokens/Task | Element Acc (Trial 0) | Op F1 (Trial 0) | Step SR (Trial 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_grid` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Same-Page Subset (t > 0 and changed_tile_share < 0.25)
| Arm | Timing Trials | Mean Padded Visual Tokens/Frame (Headline) | P99 Padded Visual Tokens/Frame | Mean Content Visual Tokens/Frame (Unpadded) | Padding Overhead (Padded/Content) | CPU Front-End Mean ms/Frame (min/med/max) | CPU Front-End P99 ms/Frame (min/med/max) | CPU Front-End Batch ms (min/med/max) | Inference ms/Step (min/med/max) | Total Tokens/Task | Element Acc (Trial 0) | Op F1 (Trial 0) | Step SR (Trial 0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_grid` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Paired Statistical Comparison vs. `uniform_grid` (All Steps, Trial 0)
| Arm vs. `uniform_grid` | Metric | Paired Steps | Uniform Acc | Arm Acc | Diff | n10 (Uniform Only) | n01 (Arm Only) | Raw McNemar p | Holm-Adjusted p (m=12) | Significant (Holm, alpha=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `geo_quadtree` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Paired Statistical Comparison vs. `uniform_grid` (Same-Page Subset < 0.25, Trial 0)
| Arm vs. `uniform_grid` | Metric | Paired Steps | Uniform Acc | Arm Acc | Diff | n10 (Uniform Only) | n01 (Arm Only) | Raw McNemar p | Holm-Adjusted p (m=12) | Significant (Holm, alpha=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `geo_quadtree` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Fair Coalescing Comparison (`geo_quadtree` vs. `changed_tile_skip_downsized`)
| Metric | `geo_quadtree` | `changed_tile_skip_downsized` | Note |
|---|---:|---:|---|
| Mean regions / changed frame | not yet run | not yet run | not yet run |
| Median regions / changed frame | not yet run | not yet run | not yet run |
| Mean padded visual tokens / changed frame | not yet run | not yet run | not yet run |
| Mean content visual tokens / changed frame | not yet run | not yet run | not yet run |
| Frames where greedy < Geo regions | not yet run | not yet run | not yet run |
