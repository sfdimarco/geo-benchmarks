# Tokenization Benchmark Results (Not Yet Run)

- Dataset: `osunlp/Multimodal-Mind2Web` @ `1b4c6a8cf9f77b7a5e0d641959935c80c4a05889` (`test_task`, `test_website`, `test_domain`; first 1,000 trajectories)
- Model: `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` (greedy decoding)
- CPU / GPU / OS / Kernel / Python / rustc / cargo / git HEAD: not yet run
- Sanity check (`geo_quadtree` at `min_depth=5` vs. `changed_tile_skip_raw`): not yet run
- Share of tiles changed per step (`t > 0`, min / p25 / median / mean / p75 / p99 / max): not yet run

| Arm | Trials | Mean Visual Tokens/Frame (min / med / max) | P99 Visual Tokens/Frame (min / med / max) | CPU Front-End Mean ms/Frame & Batch ms (min / med / max) | CPU Front-End P99 ms/Frame (min / med / max) | Element Acc / Op F1 / Step SR (min / med / max) | End-to-End Inference ms/Step (min / med / max) | Total Tokens/Task (min / med / max) |
|---|---:|---|---|---|---|---|---|---|
| `uniform_grid` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` (`min_depth=2`) | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `geo_quadtree` (`min_depth=5`, sanity) | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_raw` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
| `changed_tile_skip_downsized` | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run | not yet run |
