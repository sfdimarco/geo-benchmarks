#!/usr/bin/env python3
"""
Deterministic World Generator for bench_unified_geo_v1.

Generates a fixed-seed (SEED = 0x6E057A7E) 2D world:
  - Space: 4096 x 4096 integer coordinates (0..4095)
  - Entities: N = 65536 (id: 0..65535)
  - Distribution: Clustered sparse occupancy
      * 16 dense Gaussian hotspots holding 85% of entities (55,706 entities)
      * 15% uniform sparse outliers (9,830 entities)
      * Shuffled before assigning entity IDs 0..65535 so every 10% moving slice
        samples the true clustered/sparse spatial distribution.

Exports the exact same initial state to:
  1. data/world_v1.geo     (.geo binary format: Morton-ordered quadtree + 4-bit spatial masks)
  2. data/world_v1.geojson (standard compact RFC 7946 GeoJSON FeatureCollection)
  3. data/world_v1.bin     (raw little-endian u32 id, u16 x, u16 y)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
import numpy as np

SEED = 0x6E057A7E
WORLD_SIZE = 4096
N_ENTITIES = 65536
N_HOTSPOTS = 16
HOTSPOT_FRACTION = 0.85

GEO_MAGIC = b"GEO1"
GEO_VERSION = 1
GEO_MAX_DEPTH = 12
GEO_LEAF_DEPTH = 8  # 256 x 256 leaf tiles, each 16 x 16 cells


def morton2d_u16(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interleave 12-bit x and 12-bit y into 24-bit Morton Z-order codes (x in even bits, y in odd bits)."""
    xx = x.astype(np.uint32)
    yy = y.astype(np.uint32)
    xx = (xx | (xx << 8)) & np.uint32(0x00FF00FF)
    xx = (xx | (xx << 4)) & np.uint32(0x0F0F0F0F)
    xx = (xx | (xx << 2)) & np.uint32(0x33333333)
    xx = (xx | (xx << 1)) & np.uint32(0x55555555)

    yy = (yy | (yy << 8)) & np.uint32(0x00FF00FF)
    yy = (yy | (yy << 4)) & np.uint32(0x0F0F0F0F)
    yy = (yy | (yy << 2)) & np.uint32(0x33333333)
    yy = (yy | (yy << 1)) & np.uint32(0x55555555)
    return xx | (yy << np.uint32(1))


def encode_leb128(val: int, out: bytearray) -> None:
    while True:
        byte = val & 0x7F
        val >>= 7
        if val != 0:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def generate_entities() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(SEED))

    n_clustered = int(round(N_ENTITIES * HOTSPOT_FRACTION))  # 55,706
    n_outliers = N_ENTITIES - n_clustered                    #  9,830

    # 16 Gaussian hotspots placed cleanly inside the 4096 x 4096 arena with realistic spread & weights.
    centers_x = rng.uniform(256.0, WORLD_SIZE - 256.0, size=N_HOTSPOTS)
    centers_y = rng.uniform(256.0, WORLD_SIZE - 256.0, size=N_HOTSPOTS)
    sigmas = rng.uniform(24.0, 88.0, size=N_HOTSPOTS)
    # Mild Zipf-like hotspot weights for realistic spatial skew.
    raw_weights = rng.lognormal(mean=0.0, sigma=0.45, size=N_HOTSPOTS)
    weights = raw_weights / raw_weights.sum()
    hotspot_ids = rng.choice(N_HOTSPOTS, size=n_clustered, p=weights)

    cx = centers_x[hotspot_ids]
    cy = centers_y[hotspot_ids]
    sd = sigmas[hotspot_ids]

    clustered_x = np.rint(rng.normal(loc=cx, scale=sd)).astype(np.int64)
    clustered_y = np.rint(rng.normal(loc=cy, scale=sd)).astype(np.int64)
    clustered_x = np.clip(clustered_x, 0, WORLD_SIZE - 1)
    clustered_y = np.clip(clustered_y, 0, WORLD_SIZE - 1)

    outlier_x = rng.integers(0, WORLD_SIZE, size=n_outliers, dtype=np.int64)
    outlier_y = rng.integers(0, WORLD_SIZE, size=n_outliers, dtype=np.int64)

    all_x = np.concatenate([clustered_x, outlier_x])
    all_y = np.concatenate([clustered_y, outlier_y])

    # Permute coordinates before assigning sequential entity IDs 0..65535.
    perm = rng.permutation(N_ENTITIES)
    xs = all_x[perm].astype(np.uint16)
    ys = all_y[perm].astype(np.uint16)
    ids = np.arange(N_ENTITIES, dtype=np.uint32)
    return ids, xs, ys


def write_bin(path: Path, ids: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> None:
    """Write raw little-endian (u32 id, u16 x, u16 y) packed records."""
    rec_dtype = np.dtype([("id", "<u4"), ("x", "<u2"), ("y", "<u2")])
    arr = np.empty(N_ENTITIES, dtype=rec_dtype)
    arr["id"] = ids
    arr["x"] = xs
    arr["y"] = ys
    path.write_bytes(arr.tobytes())


def write_geojson(path: Path, ids: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> None:
    """Write standard compact RFC 7946 GeoJSON FeatureCollection."""
    features = [
        {
            "type": "Feature",
            "id": int(eid),
            "geometry": {"type": "Point", "coordinates": [int(x), int(y)]},
            "properties": {},
        }
        for eid, x, y in zip(ids.tolist(), xs.tolist(), ys.tolist())
    ]
    fc = {"type": "FeatureCollection", "features": features}
    # Compact JSON (no extra whitespace) so GeoJSON is not artificially bloated.
    payload = json.dumps(fc, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)


def write_geo(path: Path, ids: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> dict[str, int]:
    """
    Write .geo v1 binary format (Morton-ordered quadtree + 4-bit spatial masks):

    Header (20 bytes, little-endian):
      - magic: 4 bytes ("GEO1")
      - version: u16 (1)
      - max_depth: u8 (12)
      - leaf_depth: u8 (8 -> 256x256 leaf tiles of 16x16 cells)
      - entity_count: u32 (65536)
      - occupied_leaves: u32
      - internal_mask_nodes: u32

    Section 1 (ceil(internal_mask_nodes / 2) bytes):
      - DFS pre-order 4-bit child occupancy masks for all occupied internal nodes
        (depths 0..leaf_depth-1), packed 2 nibbles per byte (low nibble first).
        Quadrant bit q (0..3) corresponds to Morton child q = ((dy << 1) | dx).

    Section 2 (Morton-ordered leaf payloads, one per occupied leaf in DFS/Morton order):
      - count: unsigned LEB128
      - count records of (u16 id, u8 local_xy) where local_xy = ((y & 15) << 4) | (x & 15),
        ordered by ascending 24-bit Morton code (tie-broken by id).
    """
    morton = morton2d_u16(xs, ys)
    # Sort strictly by (24-bit morton, id) so leaf traversal and intra-leaf storage are Morton-ordered.
    order = np.lexsort((ids, morton))
    s_morton = morton[order]
    s_ids = ids[order]
    s_xs = xs[order]
    s_ys = ys[order]

    leaf_shift_bits = 2 * (GEO_MAX_DEPTH - GEO_LEAF_DEPTH)  # 8 bits
    leaf_codes = (s_morton >> np.uint32(leaf_shift_bits)).astype(np.uint32)

    # Group contiguous sorted runs by leaf_code.
    unique_leaves, split_starts, counts = np.unique(
        leaf_codes, return_index=True, return_counts=True
    )
    occupied_leaves = int(unique_leaves.size)

    # Build sparse occupancy masks bottom-up for depths 0..GEO_LEAF_DEPTH-1.
    # masks_by_depth[d] maps node_code -> 4-bit child mask.
    masks_by_depth: list[dict[int, int]] = [{} for _ in range(GEO_LEAF_DEPTH)]
    for leaf_code in unique_leaves.tolist():
        code = int(leaf_code)
        for d in range(GEO_LEAF_DEPTH - 1, -1, -1):
            child_bit = 1 << (code & 3)
            code >>= 2
            prev = masks_by_depth[d].get(code, 0)
            masks_by_depth[d][code] = prev | child_bit
            if prev & child_bit:
                break

    # Emit 4-bit masks in strict DFS pre-order (visiting children q=0,1,2,3 -> exact Morton order).
    nibbles: list[int] = []
    dfs_leaves: list[int] = []

    def emit_dfs(depth: int, code: int) -> None:
        mask = masks_by_depth[depth][code]
        nibbles.append(mask)
        next_depth = depth + 1
        base = code << 2
        for q in range(4):
            if mask & (1 << q):
                child = base | q
                if next_depth == GEO_LEAF_DEPTH:
                    dfs_leaves.append(child)
                else:
                    emit_dfs(next_depth, child)

    emit_dfs(0, 0)
    assert dfs_leaves == unique_leaves.tolist(), "DFS leaf order must match sorted Morton leaf codes!"

    internal_mask_nodes = len(nibbles)
    packed_masks = bytearray((internal_mask_nodes + 1) // 2)
    for idx, nib in enumerate(nibbles):
        if (idx & 1) == 0:
            packed_masks[idx >> 1] = nib & 0x0F
        else:
            packed_masks[idx >> 1] |= (nib & 0x0F) << 4

    leaf_payload = bytearray()
    s_ids_list = s_ids.tolist()
    s_xs_list = s_xs.tolist()
    s_ys_list = s_ys.tolist()
    for start, cnt in zip(split_starts.tolist(), counts.tolist()):
        encode_leb128(cnt, leaf_payload)
        end = start + cnt
        for j in range(start, end):
            eid = s_ids_list[j]
            local_xy = ((s_ys_list[j] & 0xF) << 4) | (s_xs_list[j] & 0xF)
            leaf_payload.extend(struct.pack("<HB", eid, local_xy))

    header = struct.pack(
        "<4sHBBIII",
        GEO_MAGIC,
        GEO_VERSION,
        GEO_MAX_DEPTH,
        GEO_LEAF_DEPTH,
        N_ENTITIES,
        occupied_leaves,
        internal_mask_nodes,
    )
    out_bytes = header + bytes(packed_masks) + bytes(leaf_payload)
    path.write_bytes(out_bytes)

    # Round-trip self-verification of the .geo binary payload.
    verify_geo_roundtrip(out_bytes, ids, xs, ys)

    return {
        "occupied_leaves": occupied_leaves,
        "internal_mask_nodes": internal_mask_nodes,
        "mask_stream_bytes": len(packed_masks),
        "leaf_payload_bytes": len(leaf_payload),
        "total_geo_bytes": len(out_bytes),
    }


def verify_geo_roundtrip(
    raw: bytes, expected_ids: np.ndarray, expected_xs: np.ndarray, expected_ys: np.ndarray
) -> None:
    magic, ver, max_d, leaf_d, n_ent, occ_leaves, mask_nodes = struct.unpack_from("<4sHBBIII", raw, 0)
    assert magic == GEO_MAGIC and ver == GEO_VERSION
    assert max_d == GEO_MAX_DEPTH and leaf_d == GEO_LEAF_DEPTH
    assert n_ent == N_ENTITIES

    mask_offset = 20
    mask_bytes = (mask_nodes + 1) // 2
    payload_pos = mask_offset + mask_bytes

    dec_x = np.full(n_ent, -1, dtype=np.int32)
    dec_y = np.full(n_ent, -1, dtype=np.int32)

    # Iterative DFS matching Rust decoder.
    nib_idx = 0

    def next_nibble() -> int:
        nonlocal nib_idx
        b = raw[mask_offset + (nib_idx >> 1)]
        val = (b & 0x0F) if (nib_idx & 1) == 0 else (b >> 4)
        nib_idx += 1
        return val

    def decode_dfs(depth: int, tx: int, ty: int) -> None:
        nonlocal payload_pos
        mask = next_nibble()
        next_depth = depth + 1
        for q in range(4):
            if mask & (1 << q):
                cx = (tx << 1) | (q & 1)
                cy = (ty << 1) | ((q >> 1) & 1)
                if next_depth == leaf_d:
                    # Read LEB128 count
                    cnt = 0
                    shift = 0
                    while True:
                        byte = raw[payload_pos]
                        payload_pos += 1
                        cnt |= (byte & 0x7F) << shift
                        if (byte & 0x80) == 0:
                            break
                        shift += 7
                    base_x = cx << (max_d - leaf_d)
                    base_y = cy << (max_d - leaf_d)
                    for _ in range(cnt):
                        eid, local_xy = struct.unpack_from("<HB", raw, payload_pos)
                        payload_pos += 3
                        dec_x[eid] = base_x | (local_xy & 0x0F)
                        dec_y[eid] = base_y | (local_xy >> 4)
                else:
                    decode_dfs(next_depth, cx, cy)

    decode_dfs(0, 0, 0)
    assert nib_idx == mask_nodes, f"nibble mismatch: {nib_idx} != {mask_nodes}"
    assert payload_pos == len(raw), f"trailing bytes: {payload_pos} != {len(raw)}"
    assert np.array_equal(dec_x, expected_xs.astype(np.int32)), "roundtrip x mismatch!"
    assert np.array_equal(dec_y, expected_ys.astype(np.int32)), "roundtrip y mismatch!"


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ids, xs, ys = generate_entities()

    # Check spatial occupancy stats (unique cells / collisions).
    cell_keys = (ys.astype(np.uint32) << np.uint32(12)) | xs.astype(np.uint32)
    unique_cells, cell_counts = np.unique(cell_keys, return_counts=True)
    max_per_cell = int(cell_counts.max())
    colliding_entities = int(N_ENTITIES - unique_cells.size)

    bin_path = data_dir / "world_v1.bin"
    geojson_path = data_dir / "world_v1.geojson"
    geo_path = data_dir / "world_v1.geo"

    write_bin(bin_path, ids, xs, ys)
    write_geojson(geojson_path, ids, xs, ys)
    geo_stats = write_geo(geo_path, ids, xs, ys)

    bin_sz = bin_path.stat().st_size
    geojson_sz = geojson_path.stat().st_size
    geo_sz = geo_path.stat().st_size

    print(f"Generated deterministic world_v1 (SEED=0x{SEED:08X}, N={N_ENTITIES}, 4096x4096):")
    print(f"  Unique occupied 1x1 cells : {unique_cells.size:,} / {WORLD_SIZE * WORLD_SIZE:,} ({100.0 * unique_cells.size / (WORLD_SIZE * WORLD_SIZE):.3f}%)")
    print(f"  Cell collisions           : {colliding_entities:,} entities share a cell (max {max_per_cell} in one cell)")
    print(f"  Occupied 16x16 leaf tiles : {geo_stats['occupied_leaves']:,} / 65,536 ({100.0 * geo_stats['occupied_leaves'] / 65536:.2f}%)")
    print(f"  4-bit mask stream         : {geo_stats['internal_mask_nodes']:,} nodes ({geo_stats['mask_stream_bytes']:,} bytes)")
    print(f"  world_v1.geo              : {geo_sz:,} bytes ({geo_sz / 1024:.2f} KiB) [roundtrip verified]")
    print(f"  world_v1.bin              : {bin_sz:,} bytes ({bin_sz / 1024:.2f} KiB) ({bin_sz / geo_sz:.2f}x vs .geo)")
    print(f"  world_v1.geojson          : {geojson_sz:,} bytes ({geojson_sz / (1024 * 1024):.2f} MiB) ({geojson_sz / geo_sz:.2f}x vs .geo)")


if __name__ == "__main__":
    main()
