# Tokenization Benchmark Results (Not Yet Run)

## Pre-Registered Protocol (`PREREG.json`)
- Dataset: `osunlp/Multimodal-Mind2Web` @ `1b4c6a8cf9f77b7a5e0d641959935c80c4a05889` (`test_task, test_website, test_domain`; first `1000` trajectories)
- Trajectory selection: Group rows by (split, annotation_id); sort keys lexicographically by (split, annotation_id); take the first max_trajectories=1000 trajectories; within each trajectory sort steps ascending by int(target_action_index).
- Model: `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` (`greedy (do_sample=False)`, `max_new_tokens=64`)
- Parameters: `tau=8`, `min_depth=2`, `trials=5` (timing spread only; accuracy is deterministic greedy), `arms=['uniform_grid', 'geo_quadtree', 'changed_tile_skip_raw', 'changed_tile_skip_downsized']`
- Resolution parity policy: uniform_scaled_padded_to_28: on every step, compute uniform_grid dimensions (u_rw, u_rh) via smart_resize(H, W, factor=28, min_pixels=256*784, max_pixels=1280*784), pre-scale the page once to (u_rw, u_rh), slice every crop arm region from that scaled canvas at identical pixels-per-page-pixel (u_rw * u_rh) / (W * H), and right/bottom zero-pad each crop to a multiple of 28 px without resampling. No 5th uniform_native arm is included.
- Context policy: stateless_steps: each step sends only the current step's visual input(s) plus up to 5 previous action_reprs text strings (no prior frame images retained in context). Frame 0 of each trajectory sends the full uniform-scaled frame in all arms. Total tokens per task equals the sum of total_input_tokens across all steps in that trajectory.
- Same-page subset threshold: `t > 0` and `changed_tile_share < 0.25`
- Paired significance test: `exact_two_sided_mcnemar` vs. `uniform_grid` at `alpha=0.05`
- CPU front-end timing scope: measures end-to-end Python, NumPy, PIL, and `ctypes` adapter overhead (pixel diff + pyramid update + region emit + crop/pad/resize, excluding disk I/O), not the Rust pyramid alone.
- Follow-up consecutive-screen dataset (not run here): `xlangai/AgentNet` @ `d76ee50a63fad81cfdbe576416757d7c2091ed50` (agentnet_ubuntu_5k.jsonl + ubuntu_images/ (1920x1080 consecutive Ubuntu desktop recordings); OpenCUA: Open Foundations for Computer-Use Agents (arXiv:2508.09123))

## Run Environment & Gates
- Host: OS=`not yet run` | Kernel=`not yet run` | CPU=`not yet run` | GPU=`not yet run`
- Toolchain: Python=`not yet run` | rustc=`not yet run` | cargo=`not yet run` | git HEAD=`not yet run`
- Sanity check (`geo_quadtree` at `min_depth=5` == `changed_tile_skip_raw` on every changed frame, boxes + tokens): `not yet run`
- Changed-tile share distribution (`t > 0`, min/p25/median/mean/p75/p99/max): `not yet run`

## All Steps
| Arm | Timing Trials | Mean Visual Tokens/Frame | P99 Visual Tokens/Frame | CPU Front-End Mean ms/Frame (min/med/max) | CPU Front-End P99 ms/Frame (min/med/max) | CPU Front-End Batch ms (min/med/max) | Inference ms/Step (min/med/max) | Total Tokens/Task | Element Acc | Op F1 | Step SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_grid` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Same-Page Subset (t > 0 and changed_tile_share < 0.25)
| Arm | Timing Trials | Mean Visual Tokens/Frame | P99 Visual Tokens/Frame | CPU Front-End Mean ms/Frame (min/med/max) | CPU Front-End P99 ms/Frame (min/med/max) | CPU Front-End Batch ms (min/med/max) | Inference ms/Step (min/med/max) | Total Tokens/Task | Element Acc | Op F1 | Step SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_grid` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Paired Statistical Comparison vs. `uniform_grid` (All Steps)
| Arm vs. `uniform_grid` | Metric | Paired Steps | Uniform Acc | Arm Acc | Diff | n10 (Uniform Only) | n01 (Arm Only) | Exact McNemar p-value | Significant (alpha=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `geo_quadtree` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Paired Statistical Comparison vs. `uniform_grid` (Same-Page Subset < 0.25)
| Arm vs. `uniform_grid` | Metric | Paired Steps | Uniform Acc | Arm Acc | Diff | n10 (Uniform Only) | n01 (Arm Only) | Exact McNemar p-value | Significant (alpha=0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `geo_quadtree` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `element_acc` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | `step_sr` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |

## Fair Coalescing Comparison (`geo_quadtree` vs. `changed_tile_skip_downsized`)
| Metric | `geo_quadtree` | `changed_tile_skip_downsized` | Note |
|---|---:|---:|---|
| Mean regions / changed frame | not yet run | not yet run | not yet run |
| Median regions / changed frame | not yet run | not yet run | not yet run |
| Mean visual tokens / changed frame | not yet run | not yet run | not yet run |
| Frames where greedy < Geo regions | not yet run | not yet run | not yet run |
