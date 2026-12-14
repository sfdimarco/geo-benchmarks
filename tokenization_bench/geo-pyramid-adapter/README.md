# geo_pyramid_adapter

A small Rust crate that makes Geo's 4-bit occupancy pyramid callable. Nothing here has been benchmarked.
Not committed or pushed anywhere. The source repo clone was only read.

## Why it exists
In sfdimarco/geo-benchmarks @ ed834b9, the pyramid lives in `native_spatial_v2/geo_native_v2/src/main.rs`.
That crate is a binary (no lib.rs) and every item is private, so nothing can be imported. The code had to be
copied, not linked.

## Copied vs new
COPIED (src/verified.rs, token-identical, only `pub` added; checked by tools/verify.py, result in VERIFY.txt):
- main.rs lines 100-106: LEAF_DEPTH, TILE_SHIFT, TILE_SIZE, LEAF_GRID, NUM_LEAVES, LEVEL_OFFSET, TOTAL_MASK_NODES
- lines 132-152: MORTON_LUT, morton2d_leaf
- lines 231-243: mark_leaf_nonempty; lines 245-257: mark_leaf_empty
- The originals are methods on GeoQuadtreeArenaV2 but touch only its `masks` field. src/verified.rs holds that one
  field in a stand-in struct `VerifiedMasks`. No leaf_head, blocks or entity arrays are needed.

NEW (src/lib.rs, src/tests.rs, smoke.py, tools/): leaf-active bitset, per-node active-leaf counts, traversals,
region coalescing, C ABI, tests.

## What a mask bit means
Bit q of masks[LEVEL_OFFSET[d] + code] = "child q is non-empty". NOT "child is fully occupied".
0b1111 can sit over a nearly empty subtree. Regions are merged using a NEW count array (leaves under node ==
4^(5-depth)), never mask == 0xF. A test with the merge rule swapped to `m == 0xF` fails 3 tests (checked once on a scratch copy).

## Rust API (GeoMaskPyramid)
- new() / Default, reset()
- set_leaf(tx, ty, active: bool) -> bool   (changed?; idempotent; tx/ty >= 32 rejected, returns false)
- masks() -> &[u8; 341]   (depth d starts at LEVEL_OFFSET[d]; depth 4 = bytes 85..341; leaf bits live in the depth-4 bytes)
- is_leaf_active(tx, ty), active_count()
- active_leaves_morton(&mut Vec<u32>)   ascending Morton order
- emit_regions(min_depth: u8, &mut Vec<Region>)   Morton order, disjoint, union == active set; min_depth clamped to 0..=5
- Region { depth, tx, ty }: node at that depth (0 = whole 32x32 grid, 5 = one leaf), tx/ty = column/row in that depth's grid.
  Covers 2^(5-depth) leaf tiles per side; origin_leaf() and side_leaves() convert to leaf units.
- morton_to_leaf(m) -> (tx, ty); re-exports of morton2d_leaf and the constants via `verified`

## C ABI (null-safe)
- geo_pyramid_new() -> *mut GeoMaskPyramid;  geo_pyramid_free(ptr);  geo_pyramid_reset(ptr)
- geo_pyramid_set_leaf(ptr, tx: u32, ty: u32, active: u8) -> u8   (1 = state changed)
- geo_pyramid_masks_ptr(ptr) -> *const u8   (341 bytes)
- geo_pyramid_active_leaves(ptr, out: *mut u32, max_out) -> usize   (TOTAL count; writes at most max_out Morton codes)
- geo_pyramid_emit_regions(ptr, min_depth: u8, out_rects: *mut u32, max_rects) -> usize   (TOTAL count; writes
  (depth, tx, ty) u32 triples, so out_rects needs 3*max_rects u32). Call once with max 0 / null to get the count.

## Build, test, smoke
    cargo build --release        # target/release/libgeo_pyramid_adapter.so (+ .rlib)
    cargo test
    python3 smoke.py             # ctypes load; not a benchmark
    python3 tools/verify.py /path/to/geo-benchmarks/native_spatial_v2/geo_native_v2/src/main.rs

## Limits and blockers
- Fixed 32x32 leaf grid, depth 5 (LEAF_DEPTH is baked into the copied code). One leaf = one tile. In the original, a tile is
  128 x 128 world cells of a 4096 world. For screens, the caller maps a frame onto the 32x32 grid, e.g. a 1920x1080 frame gives
  60 x 33.75 px tiles. That mapping is not in this crate and it is a coarse grid for screen work.
- WORLD_SIZE (4096) and N_ENTITIES (65536) do NOT matter here: the copied code uses neither. Only TILE_SHIFT/TILE_SIZE
  (derived from 12 - LEAF_DEPTH) mention the 4096 world; they are copied but unused by the API.
- Original assumptions: the originals only touch `masks`. Callers in main.rs call nonempty when a leaf gets its first
  entity and empty when its last leaves. A test (copied_methods_alone_tolerate_repeated_calls) shows repeated or redundant
  calls on the copied methods still give the brute-force masks. The bitset is needed for the counts and is_leaf_active, not for the masks.
- The original comment at main.rs line 179 says "1,365 bytes"; the real size is 341 (stale comment in the repo).
- The original DFS uses a LIFO stack (descending Morton order); this crate recurses, so order is ascending.
- Only the mask pyramid is exposed. Nothing from the original's entity storage, queries or moves.
