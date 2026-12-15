# geo-benchmarks

Reproducible native Rust and browser WebGL2 head-to-head benchmarks for [geo-runtime](https://github.com/sfdimarco/geo-runtime) (`.geo` Morton-ordered 4-bit spatial mask quadtree format) against mainstream spatial indexes and vector renderers under strict bit-for-bit and visual parity gates.

![geo-runtime Benchmark Summary](docs/geo_runtime_benchmarks_v1.png)

---

## Suite 1 — Native Dynamic Spatial Index (`native_spatial_v2/`)

### Workload & Methodology
- **Hardware & OS:** AMD Ryzen 7 3700X (8C/16T, 512 KiB L2/core, 32 MiB L3, Windows x64), isolated processes pinned to physical **CPU Core 0** (`SetProcessAffinityMask(1)` + `psutil.Process.cpu_affinity([0])`).
- **Compiler Flags (identical across all Rust contenders):** `RUSTFLAGS="-C target-cpu=native"`, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`.
- **World (`SEED = 0x6E057A7E`):** `65,536` entities (`id: 0..65535`) on a `4096 × 4096` integer grid with clustered sparse occupancy (16 Gaussian hotspots holding 85% of entities + 15% uniform outliers; `62,772` unique cells, `2,764` colliding entities).
- **Dynamic Step Loop:** `100` warmup steps + `1,000` measured steps. Each step deterministically moves `6,553` entities (`10%`, `xorshift32` deltas in `{-3..+3}` clamped to `[0, 4095]`), queries a moving inclusive `512 × 512` viewport, and folds an order-independent `splitmix64` multiset checksum.
- **Parity & Allocation Gates (all passed):**
  - Exact bit-for-bit parity across all 4 native binaries: `total_matches = 1,314,052`, `checksum_u64 = 0x7FCBD6BD792BDD4D` (`9208689972359191885`).
  - `geo_native_v2` verifies `heap_allocs_measured = 0` inside the 1,000-step loop via an instrumented counting `GlobalAlloc`.
  - Decoupling `coords: [u32; 65536]` (256 KiB) from `u16`-only 64-byte `LeafBlock`s (`2,841` live blocks = `178.3 KiB`, `436 KiB` total hot working set) fits the active index inside Zen 2's 512 KiB L2 cache and eliminates scattered block writes on the ~97.4% same-tile moves.

### Results (`native_spatial_v2/unified_results_v2.csv`)

| engine | file_bytes | cold_load_ms | mean_ns_step | p50_ns_step | p99_ns_step | p999_ns_step | max_ns_step | peak_rss_mb | total_matches | checksum_u64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| geo_native_v1 | 217729 | 1.128 | 76951.8 | 74400.0 | 119061.0 | 214704.6 | 219300.0 | 5.648 | 1314052 | 9208689972359191885 |
| **geo_native_v2** | **217729** | **1.010** | **16981.9** | **14000.0** | **32500.0** | **166636.0** | **302500.0** | **4.375** | **1314052** | **9208689972359191885** |
| rstar_native_v2 | 524288 | 13.741 | 4320053.3 | 4257550.0 | 5501954.0 | 6250724.1 | 7273800.0 | 17.145 | 1314052 | 9208689972359191885 |
| rusqlite_native_v2 | 524288 | 276.324 | 73703008.2 | 72567950.0 | 97940901.0 | 140596778.0 | 143372000.0 | 15.281 | 1314052 | 9208689972359191885 |

**Key Native Multiples (`geo_native_v2` vs. baselines):**
- **vs. `geo_native_v1`:** **4.53x faster** mean (`76.95 µs -> 16.98 µs`), **5.31x faster** P50 (`74.40 µs -> 14.00 µs`), **3.66x faster** P99, **1.29x lower** Peak RSS.
- **vs. `rstar_native_v2` (`rstar 0.14.0`, OMT `bulk_load` + dynamic `remove`/`insert`):** **254.4x faster** mean, **304.1x faster** P50, **169.3x faster** P99, **13.6x faster** cold load, **3.92x lower** Peak RSS, **2.41x smaller** file.
- **vs. `rusqlite_native_v2` (`rusqlite 0.44.0`, bundled SQLite 3.55.0 `rtree_i32`, batched `BEGIN..COMMIT` + `prepare_cached`):** **4,340.1x faster** mean, **5,183.4x faster** P50, **3,013.6x faster** P99, **273.6x faster** cold load, **3.49x lower** Peak RSS, **2.41x smaller** file.

---

## Suite 2 — Browser 1080p Vector Rendering (`browser_webgl2_v1/`)

### Workload & Methodology
- **Hardware & Browser:** NVIDIA GeForce GTX 1660 Ti (`ANGLE Direct3D11` WebGL2), headless Chromium via Playwright (`--use-gl=angle --use-angle=d3d11 --enable-webgl --ignore-gpu-blocklist --disable-frame-rate-limit --disable-gpu-vsync --enable-precise-memory-info`), Cross-Origin Isolated (`5 µs` `performance.now()` resolution), fresh isolated Chromium process per contender.
- **Scene (`SEED = 0x6E057A7E`):** `1920 × 1080` @ 60fps, `300` frames (`30` warmup + `300` measured), **`4,096` animated vector primitives** (`1,366` rectangles, `1,365` circles, `1,365` convex 4-point closed paths) with solid fills and animated stroke-width, rotation, and translation keyframes exported from a single generator into `.geo`, Lottie JSON / `.lottie` ZIP, and SVG.
- **GPU Synchronization:** WebGL2 contenders (`geo_wasm_webgl2`, `thorvg_webgl2`) call `gl.finish()` at the end of every timed frame; `lottie_web_canvas` forces synchronous Skia 2D flush via `getImageData(0, 0, 1, 1)`; `dom_svg` steps through unthrottled Chromium `requestAnimationFrame` paint/composite cycles.
- **Steel-Manned ThorVG:** Uses `@thorvg/webcanvas@1.1.4` with hardware WebGL2 (`renderer: 'gl'`), verified 33% faster than `@lottiefiles/dotlottie-web@0.83.2` WebGL2 on the same `.lottie` payload.
- **Visual Parity Gate:** Non-blank verification and binary foreground mask IoU at frames `0`, `150`, and `299` — all contenders pass cleanly at **min IoU ≥ 0.9953** (`thorvg_webgl2`: `0.9953`, `lottie_web_canvas`: `0.9978`, `dom_svg`: `0.9980`).

### Results (`browser_webgl2_v1/browser_results_v1.csv`)

| engine | raw_asset_bytes | gzip_asset_bytes | runtime_wasm_bytes | cold_load_ms | mean_ms_frame | p50_ms_frame | p99_ms_frame | p999_ms_frame | max_ms_frame | sustained_fps | js_heap_mb | peak_rss_mb | parity_iou_min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **geo_wasm_webgl2** | **148835** | **143643** | **4915** | **39.035** | **0.268** | **0.200** | **1.831** | **2.490** | **2.690** | **3738.1** | **3.312** | **184.293** | **1.0000** |
| thorvg_webgl2 | 452931 | 453089 | 903904 | 528.735 | 28.359 | 28.103 | 32.812 | 33.575 | 33.650 | 35.3 | 49.127 | 239.414 | 0.9953 |
| lottie_web_canvas | 5470880 | 452602 | 0 | 734.120 | 169.586 | 168.357 | 194.320 | 200.266 | 200.270 | 5.9 | 186.952 | 638.926 | 0.9978 |
| dom_svg | 1296080 | 296120 | 0 | 77.895 | 46.962 | 45.885 | 77.596 | 90.457 | 94.630 | 21.3 | 1.502 | 289.355 | 0.9980 |

**Key Browser Multiples (`geo_wasm_webgl2` vs. baselines):**
- **vs. `thorvg_webgl2` (ThorVG v1.1.4 WebGL2):** **105.8x faster** mean frame (**140.5x** P50, **13.5x** P99.9), **13.5x faster** cold load, **3.04x smaller** raw wire asset (`3.15x` gzip vs. `.lottie`), **183.9x smaller** WASM runtime (`4.8 KiB` zero-import vs. `882.7 KiB`), **18.7x less** WASM linear memory (`1.88 MiB` static vs. `35.06 MiB`), **14.8x lower** JS heap, **1.30x lower** renderer Peak RSS.
- **vs. `dom_svg`:** **175.2x faster** mean frame (**229.4x** P50, **36.3x** P99.9), **2.00x faster** cold load, **8.71x smaller** raw asset (`2.06x` gzip), **1.57x lower** renderer Peak RSS.
- **vs. `lottie_web_canvas`:** **632.8x faster** mean frame (**841.8x** P50, **80.4x** P99.9), **18.8x faster** cold load, **36.8x smaller** raw asset (`3.15x` gzip), **56.5x lower** JS heap, **3.47x lower** renderer Peak RSS.

![Visual Parity Proof](docs/parity_strip_v1.png)

---

## Scope, Trade-Offs & Known Limitations

- **Analytic/convex primitive scope vs. general-purpose vector engines:** `geo_wasm_webgl2` achieves `0.268 ms/frame` with a `4.8 KiB` zero-import WASM binary by rendering rectangles, circles, and convex 4-point closed paths via a single instanced analytic-SDF WebGL2 pass — bypassing per-frame CPU path tessellation. ThorVG v1.1 (`904 KiB` WASM) is a full-featured vector engine supporting arbitrary cubic Bézier paths, concave contours, gradients, clipping masks, blend modes, and Lottie expressions; supporting arbitrary cubic curves in `.geo` would require Loop-Blinn or GPU path/tessellation pipelines.
- **Bounded integer/Morton space vs. general spatial indexes:** `geo_native_v2` exploits a bounded `4096 × 4096` 12-bit integer coordinate domain with pre-reserved flat arenas and 4-bit occupancy masks. General continuous floating-point R*-trees (`rstar`), persistent transactional SQL spatial databases (`rusqlite`), and unbounded uniform spatial hash grids serve broader coordinate domains, arbitrary bounding boxes, and ad-hoc query types that this bounded fixed-arena layout does not target.
- **Observed tail-latency anomalies (reported unedited):**
  - **Native `geo_native_v2` single-step max spike (`302.5 µs` vs. `14.0 µs` P50):** Caused by a Windows Core-0 OS timer-interrupt preemption on 1 step (`step 672`; only 3 of 1,000 steps exceeded `50 µs`).
  - **Browser `geo_wasm_webgl2` P99.9 (`2.490 ms` / `2.690 ms` max vs. `0.200 ms` P50):** Zero GC spikes occurred (WASM linear memory stayed static at `1.875 MiB`), but 9 of 300 frames hit `1.32–2.69 ms` on ~12–16 frame intervals (`16 × 256 KiB = 4.0 MiB`) when synchronous `gl.bufferSubData` + `gl.finish()` against a single `DYNAMIC_DRAW` VBO filled Chromium's Mojo renderer-to-GPU shared-memory transfer ring. Splitting static geometry into a `STATIC_DRAW` VBO (shrinking the dynamic upload 4x to `64 KiB/frame`) with VBO ring-orphaning directly removes this stall.
  - **V8 `js_heap_mb` vs. `dom_svg`:** `dom_svg` reported lower V8 heap (`1.50 MiB` vs. `3.31 MiB`) because Blink allocates SVG DOM elements on its C++ PartitionAlloc/Oilpan heap (visible in `dom_svg`'s higher `289.4 MiB` renderer Peak RSS vs. `geo_wasm_webgl2`'s `184.3 MiB`).

---

## Reproduce Locally

### Prerequisites
- Rust toolchain (`rustc` / `cargo` + `rustup target add wasm32-unknown-unknown`) and a C compiler for bundled SQLite (`rusqlite`)
- Python 3.10+ (`pip install numpy psutil pillow matplotlib playwright && playwright install chromium`)
- Node.js 18+ / `npm` (for `@thorvg/webcanvas` and `lottie-web`)

### 1. Run Suite 1 — Native Dynamic Spatial Index
```bash
cd native_spatial_v2
python gen_world_v1.py

# Build all 3 native Rust binaries with identical release flags
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path geo_native_v2/Cargo.toml
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path rstar_native_v2/Cargo.toml
RUSTFLAGS="-C target-cpu=native" LIBSQLITE3_FLAGS="-DSQLITE_ENABLE_RTREE" cargo build --release --manifest-path rusqlite_native_v2/Cargo.toml

# Run back-to-back on Core 0 and enforce bit-for-bit parity (0x7FCBD6BD792BDD4D)
python bench_unified_v2.py
```

### 2. Run Suite 2 — Browser 1080p WebGL2 Vector Rendering
```bash
cd browser_webgl2_v1
npm install
python gen_scene_v1.py

# Optional: rebuild web/geokernel.wasm from Rust source
cargo build --target wasm32-unknown-unknown --release --manifest-path geokernel_wasm/Cargo.toml
cp geokernel_wasm/target/wasm32-unknown-unknown/release/geokernel_wasm.wasm web/geokernel.wasm

# Run headless Chromium Playwright suite and verify visual parity IoU >= 0.90
python bench_browser_v1.py
```

### 3. Regenerate Charts & Parity Visuals
```bash
python scripts/plot_geo_benchmarks_v1.py
python scripts/stitch_parity_strip_v1.py
```

---

## Suite 3 — Pre-Registered Tokenization Experiment Harness (`tokenization_bench/`, Not Yet Run)

- **Status:** Pre-registered in `tokenization_bench/PREREG.json` (hash-locked by `tokenization_bench/PREREG.json.sha256`); all result cells in `tokenization_bench/results/summary.md` remain `"not yet run"` until a Linux GPU run completes via `bash tokenization_bench/run.sh`.
- **Honest limitations (what has not been run yet):**
  - The processor in `tokenization_bench/test_harness.py` is a mock (`MockProcessor`, `mock_smart_resize`); the real `Qwen/Qwen2.5-VL-7B-Instruct` `AutoProcessor` (`min_pixels=784`, `max_pixels=1003520`) has not been run yet (verify on Linux with `python3 scripts/check_real_processor.py`).
  - Linux has not been run yet (neither the Linux native `#[cfg(target_os = "linux")]` build nor `bash tokenization_bench/run.sh`).
  - Greedy decoding (`do_sample=False`) makes the 5 trials near-duplicates for accuracy; only Trial 0 is used for paired exact McNemar tests (Holm-Bonferroni corrected across all 12 tests), and the 5 trials are used for timing spread only.
  - CPU front-end timing is dominated by Python (`Python + NumPy + PIL + ctypes` overhead: pixel diff, pyramid update, region emit, crop, padding, and resize, excluding disk I/O), not the Rust pyramid alone.
  - Padding crops to multiples of 28 px inflates crop-arm visual tokens over unpadded content; both `padded_tokens` (headline, what the model pays) and `content_tokens` are reported.

## License

MIT — see [LICENSE](LICENSE).
