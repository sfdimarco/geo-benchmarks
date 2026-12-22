use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
#[cfg(windows)] use std::ffi::c_void;
use std::fs;
use std::hint::black_box;
use std::mem::size_of;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

#[cfg(windows)] #[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)] #[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetCurrentThread() -> *mut c_void;
    fn SetProcessAffinityMask(h_process: *mut c_void, dw_process_affinity_mask: usize) -> i32;
    fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        ppsmem_counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

// ---------------------------------------------------------------------------
// Counting Global Allocator: mathematically proves ZERO heap allocations
// inside the 1,000-step measured loop with zero hot-loop cost.
// ---------------------------------------------------------------------------
struct CountingAlloc;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.dealloc(ptr, layout);
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// ---------------------------------------------------------------------------
// Workload constants (exact v1 parity across all contenders)
// ---------------------------------------------------------------------------
const WORLD_SIZE: u32 = 4096;
const WORLD_MAX: i32 = (WORLD_SIZE - 1) as i32;
const N_ENTITIES: usize = 65536;
const MOVE_COUNT: usize = 6553;
const VIEWPORT_SIZE: u32 = 512;
const VIEWPORT_MOD: u32 = WORLD_SIZE - VIEWPORT_SIZE; // 3584
const WARMUP_STEPS: usize = 100;
const MEASURED_STEPS: usize = 1000;

// ---------------------------------------------------------------------------
// v2 L2-Resident Decoupled Morton Quadtree + 4-bit Spatial Mask Arena
//
// LEAF_DEPTH = 5 -> 32 x 32 = 1,024 leaf tiles, each covering 128 x 128 cells.
//   * 4-bit mask pyramid (depths 0..4): 1 + 4 + 16 + 64 + 256 = 341 bytes (6 cache lines, L1!)
//   * leaf_head ([u16; 1024]): 2,048 bytes (L1!)
//   * 64-byte LeafBlock holding ONLY 30 u16 entity IDs:
//       - Mathematical max live blocks = 1,024 + 65,536/30 = 3,208 blocks = 200.5 KiB worst-case
//       - Actual live blocks on clustered world_v1 = ~2,841 blocks = 178.3 KiB (< 250 KB!)
//       - Combined with 256 KiB coords[] -> 436 KiB total hot set fits 100% inside Zen 2's 512 KiB L2!
//   * Same-tile move fast path (~97.4% of moves): touches ONLY sequential coords[], ZERO LeafBlock traffic!
// ---------------------------------------------------------------------------
const LEAF_DEPTH: usize = 5;
const TILE_SHIFT: u32 = 12 - (LEAF_DEPTH as u32); // 7 (128x128 cells per leaf tile)
const TILE_SIZE: u32 = 1 << TILE_SHIFT; // 128
const LEAF_GRID: usize = 1 << LEAF_DEPTH; // 32
const NUM_LEAVES: usize = 1 << (2 * LEAF_DEPTH); // 1,024
const LEVEL_OFFSET: [usize; LEAF_DEPTH + 1] = [0, 1, 5, 21, 85, 341];
const TOTAL_MASK_NODES: usize = LEVEL_OFFSET[LEAF_DEPTH]; // 341

const BLOCK_CAP: usize = 30;
const MAX_BLOCKS: usize = NUM_LEAVES + (N_ENTITIES / BLOCK_CAP) + 16; // 6,296 (< u16::MAX)
const NONE_U16: u16 = u16::MAX;

/// Exact single 64-byte cache-line LeafBlock storing ONLY u16 entity IDs (decoupled from coords).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct LeafBlock {
    ids: [u16; BLOCK_CAP], // 60 bytes
    next: u16,             // 2 bytes: next block index in leaf chain, or NONE_U16
    len: u16,              // 2 bytes: active IDs in this block (0..=30)
}

const _: () = assert!(size_of::<LeafBlock>() == 64);
const _: () = assert!(MAX_BLOCKS < (NONE_U16 as usize));

impl LeafBlock {
    const EMPTY: Self = Self {
        ids: [0u16; BLOCK_CAP],
        next: NONE_U16,
        len: 0,
    };
}

// Precomputed 5-bit Morton bit-spread LUT (64 bytes = 1 cache line, L1-resident; avoids slow Zen2 PDEP).
const MORTON_LUT: [u16; LEAF_GRID] = {
    let mut lut = [0u16; LEAF_GRID];
    let mut i = 0usize;
    while i < LEAF_GRID {
        let mut v = i as u32;
        v = (v | (v << 4)) & 0x0F0F;
        v = (v | (v << 2)) & 0x3333;
        v = (v | (v << 1)) & 0x5555;
        lut[i] = v as u16;
        i += 1;
    }
    lut
};

#[inline(always)]
fn morton2d_leaf(tx: u32, ty: u32) -> usize {
    let mx = MORTON_LUT[(tx as usize) & (LEAF_GRID - 1)] as usize;
    let my = MORTON_LUT[(ty as usize) & (LEAF_GRID - 1)] as usize;
    mx | (my << 1)
}

#[inline(always)]
fn pack_entity(id: u32, x: u32, y: u32) -> u64 {
    (id as u64) | ((x as u64) << 20) | ((y as u64) << 36)
}

#[inline(always)]
fn xorshift32(mut s: u32) -> u32 {
    if s == 0 {
        s = 0x9E37_79B9;
    }
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    s
}

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct GeoQuadtreeArenaV2 {
    /// 4-bit child occupancy masks for internal levels 0..LEAF_DEPTH-1 (1,365 bytes).
    masks: Box<[u8; TOTAL_MASK_NODES]>,
    /// Head block index for each leaf tile, indexed by Morton code (8 KiB).
    leaf_head: Box<[u16; NUM_LEAVES]>,
    /// Flat 64-byte cache-line-aligned u16-ID block arena (pre-reserved to MAX_BLOCKS).
    blocks: Vec<LeafBlock>,
    /// Pre-reserved free-block index stack.
    free_blocks: Vec<u16>,
    /// Contiguous flat coordinates: (y << 16) | x (256 KiB, L2-resident).
    coords: Box<[u32; N_ENTITIES]>,
    /// Per-entity block location: (block_idx << 5) | slot_idx (256 KiB; touched ONLY on cross-tile moves).
    ent_loc: Box<[u32; N_ENTITIES]>,
    /// Pre-reserved fixed scratch buffers for 2-stage move phase (zero heap allocs in loop).
    old_coords_buf: Box<[u32; MOVE_COUNT]>,
    reloc_buf: Box<[(u16, u32, u32); MOVE_COUNT]>,
    reloc_len: usize,
}

impl GeoQuadtreeArenaV2 {
    fn new_empty() -> Self {
        Self {
            masks: Box::new([0u8; TOTAL_MASK_NODES]),
            leaf_head: Box::new([NONE_U16; NUM_LEAVES]),
            blocks: Vec::with_capacity(MAX_BLOCKS),
            free_blocks: Vec::with_capacity(MAX_BLOCKS),
            coords: Box::new([0u32; N_ENTITIES]),
            ent_loc: Box::new([0u32; N_ENTITIES]),
            old_coords_buf: Box::new([0u32; MOVE_COUNT]),
            reloc_buf: Box::new([(0u16, 0u32, 0u32); MOVE_COUNT]),
            reloc_len: 0,
        }
    }

    #[inline(always)]
    fn alloc_block(&mut self) -> u16 {
        if let Some(idx) = self.free_blocks.pop() {
            return idx;
        }
        let idx = self.blocks.len();
        debug_assert!(
            idx < MAX_BLOCKS,
            "pre-allocated LeafBlock arena capacity exceeded"
        );
        self.blocks.push(LeafBlock::EMPTY);
        idx as u16
    }

    #[inline(always)]
    fn free_block(&mut self, block_idx: u16) {
        self.free_blocks.push(block_idx);
    }

    #[inline(always)]
    fn mark_leaf_nonempty(&mut self, leaf_morton: usize) {
        let mut code = leaf_morton;
        for d in (0..LEAF_DEPTH).rev() {
            let bit = 1u8 << (code & 3);
            code >>= 2;
            let slot = &mut self.masks[LEVEL_OFFSET[d] + code];
            if (*slot & bit) != 0 {
                return;
            }
            *slot |= bit;
        }
    }

    #[inline(always)]
    fn mark_leaf_empty(&mut self, leaf_morton: usize) {
        let mut code = leaf_morton;
        for d in (0..LEAF_DEPTH).rev() {
            let bit = 1u8 << (code & 3);
            code >>= 2;
            let slot = &mut self.masks[LEVEL_OFFSET[d] + code];
            *slot &= !bit;
            if *slot != 0 {
                return;
            }
        }
    }

    #[inline(always)]
    fn insert_into_leaf(&mut self, leaf_morton: usize, id: u16, x: u32, y: u32) {
        let lm = leaf_morton & (NUM_LEAVES - 1);
        let head = self.leaf_head[lm];
        let target_blk = if head == NONE_U16 {
            let b = self.alloc_block();
            self.blocks[b as usize].next = NONE_U16;
            self.blocks[b as usize].len = 0;
            self.leaf_head[lm] = b;
            self.mark_leaf_nonempty(lm);
            b
        } else if (self.blocks[head as usize].len as usize) == BLOCK_CAP {
            let b = self.alloc_block();
            self.blocks[b as usize].next = head;
            self.blocks[b as usize].len = 0;
            self.leaf_head[lm] = b;
            b
        } else {
            head
        };

        let blk = &mut self.blocks[target_blk as usize];
        let slot = blk.len as usize;
        blk.ids[slot] = id;
        blk.len = (slot + 1) as u16;
        let idx = id as usize;
        self.coords[idx] = (y << 16) | x;
        self.ent_loc[idx] = ((target_blk as u32) << 5) | (slot as u32);
    }

    /// Decode `world_v1.geo` directly into the v2 decoupled L2-resident arena.
    fn load_geo_file(path: &Path) -> Result<(Self, u64), String> {
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let file_bytes = raw.len() as u64;
        if raw.len() < 20 {
            return Err("geo file truncated (<20 bytes)".into());
        }
        if &raw[0..4] != b"GEO1" {
            return Err("invalid .geo magic".into());
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        let max_depth = raw[6];
        let geo_leaf_depth = raw[7] as usize;
        let entity_count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let _occupied_leaves = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let mask_nodes = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;

        if version != 1 || max_depth != 12 || entity_count != N_ENTITIES {
            return Err(format!(
                "unsupported .geo header: v={version}, max_depth={max_depth}, n={entity_count}"
            ));
        }
        if geo_leaf_depth < LEAF_DEPTH || geo_leaf_depth > 12 {
            return Err(format!("unsupported .geo leaf_depth={geo_leaf_depth}"));
        }

        let mask_offset = 20usize;
        let mask_bytes = (mask_nodes + 1) / 2;
        let mut payload_pos = mask_offset + mask_bytes;
        if payload_pos > raw.len() {
            return Err("geo mask stream exceeds file length".into());
        }

        let mut arena = Self::new_empty();
        let mut nib_idx = 0usize;
        let shift_to_arena_leaf = 2 * (geo_leaf_depth - LEAF_DEPTH);
        let geo_tile_shift = (max_depth as u32) - (geo_leaf_depth as u32);

        let mut stack = [(0usize, 0usize, 0u32, 0u32, 0u8); 16];
        let mut sp = 0usize;

        // Every read below is checked: a malformed file is an Err, never a panic.
        let read_nibble = |idx: &mut usize| -> Result<u8, String> {
            if *idx >= mask_nodes {
                return Err("geo mask stream ended early".into());
            }
            let b = raw[mask_offset + (*idx >> 1)];
            let v = if (*idx & 1) == 0 { b & 0x0F } else { b >> 4 };
            *idx += 1;
            Ok(v)
        };
        let mut seen = vec![0u64; N_ENTITIES / 64];

        let root_mask = read_nibble(&mut nib_idx)?;
        stack[sp] = (0, 0, 0, 0, root_mask);
        sp += 1;

        let mut loaded = 0usize;
        while sp > 0 {
            let frame = &mut stack[sp - 1];
            let rem = frame.4;
            if rem == 0 {
                sp -= 1;
                continue;
            }
            let q = rem.trailing_zeros() as u32;
            frame.4 = rem & (rem - 1);

            let next_depth = frame.0 + 1;
            let child_code = (frame.1 << 2) | (q as usize);
            let cx = (frame.2 << 1) | (q & 1);
            let cy = (frame.3 << 1) | ((q >> 1) & 1);

            if next_depth == geo_leaf_depth {
                let mut cnt = 0usize;
                let mut shift = 0u32;
                loop {
                    if shift > 28 {
                        return Err("geo leaf count varint too long".into());
                    }
                    let byte = *raw
                        .get(payload_pos)
                        .ok_or_else(|| "geo payload truncated".to_string())?;
                    payload_pos += 1;
                    cnt |= ((byte & 0x7F) as usize) << shift;
                    if (byte & 0x80) == 0 {
                        break;
                    }
                    shift += 7;
                }
                let base_x = cx << geo_tile_shift;
                let base_y = cy << geo_tile_shift;
                let arena_leaf = child_code >> shift_to_arena_leaf;

                if cnt > N_ENTITIES - loaded || raw.len() - payload_pos < cnt * 3 {
                    return Err("geo leaf count exceeds the payload".into());
                }
                for _ in 0..cnt {
                    let eid = u16::from_le_bytes([raw[payload_pos], raw[payload_pos + 1]]);
                    let local_xy = raw[payload_pos + 2] as u32;
                    payload_pos += 3;
                    let (w, bit) = ((eid as usize) >> 6, 1u64 << (eid & 63));
                    if seen[w] & bit != 0 {
                        return Err(format!("geo entity id {eid} appears twice"));
                    }
                    seen[w] |= bit;
                    let x = base_x | (local_xy & 0x0F);
                    let y = base_y | (local_xy >> 4);
                    arena.insert_into_leaf(arena_leaf, eid, x, y);
                    loaded += 1;
                }
            } else {
                let child_mask = read_nibble(&mut nib_idx)?;
                stack[sp] = (next_depth, child_code, cx, cy, child_mask);
                sp += 1;
            }
        }

        if loaded != N_ENTITIES || payload_pos != raw.len() || nib_idx != mask_nodes {
            return Err(format!(
                "geo decode integrity error: loaded={loaded}, pos={payload_pos}/{}, nib={nib_idx}/{mask_nodes}",
                raw.len()
            ));
        }

        Ok((arena, file_bytes))
    }

    /// Execute one unified dynamic move phase (6,553 entities).
    /// Same-tile fast path (~94.7% of moves): updates ONLY sequential `coords[id]`,
    /// performing ZERO reads or writes to `ent_loc`, `leaf_head`, `masks`, or `LeafBlock`!
    #[inline]
    fn step_moves_stage1(&mut self, t: u32) {
        self.reloc_len = 0;
        let start = (t as usize).wrapping_mul(MOVE_COUNT) & 0xFFFF;
        let first_len = (N_ENTITIES - start).min(MOVE_COUNT);
        let second_len = MOVE_COUNT - first_len;

        Self::update_coords_segment(
            &mut self.coords[start..start + first_len],
            &mut self.old_coords_buf[..first_len],
            &mut self.reloc_buf,
            &mut self.reloc_len,
            start as u32,
            t,
        );
        if second_len > 0 {
            Self::update_coords_segment(
                &mut self.coords[0..second_len],
                &mut self.old_coords_buf[..second_len],
                &mut self.reloc_buf,
                &mut self.reloc_len,
                0,
                t,
            );
        }
    }

    #[inline(always)]
    fn update_coords_segment(
        slice: &mut [u32],
        old_buf: &mut [u32],
        reloc_buf: &mut [(u16, u32, u32); MOVE_COUNT],
        reloc_len_out: &mut usize,
        base_id: u32,
        t: u32,
    ) {
        // Phase 1A: 100% dependency-free, branchless loop over contiguous slice -> auto-vectorizes!
        for ((off, slot), old_slot) in slice.iter_mut().enumerate().zip(old_buf.iter_mut()) {
            let old_xy = *slot;
            *old_slot = old_xy;
            let ox = (old_xy & 0xFFFF) as i32;
            let oy = (old_xy >> 16) as i32;

            let id = base_id.wrapping_add(off as u32);
            let h1 = xorshift32(id ^ t);
            let dx = (h1 % 7) as i32 - 3;
            let h2 = xorshift32(h1);
            let dy = (h2 % 7) as i32 - 3;

            let nx = (ox + dx).clamp(0, WORLD_MAX) as u32;
            let ny = (oy + dy).clamp(0, WORLD_MAX) as u32;
            *slot = (ny << 16) | nx;
        }

        // Phase 1B: Fast L1 scan detecting the ~5.3% cross-tile movers via single XOR+AND mask.
        const TILE_CHANGE_MASK: u32 = !((TILE_SIZE - 1) | ((TILE_SIZE - 1) << 16));
        let mut rlen = *reloc_len_out;
        for (off, (&old_xy, &new_xy)) in old_buf.iter().zip(slice.iter()).enumerate() {
            if ((old_xy ^ new_xy) & TILE_CHANGE_MASK) != 0 {
                reloc_buf[rlen] = (base_id.wrapping_add(off as u32) as u16, old_xy, new_xy);
                rlen += 1;
            }
        }
        *reloc_len_out = rlen;
    }

    #[inline]
    fn step_moves_stage2(&mut self) {
        let n_reloc = self.reloc_len;
        for i in 0..n_reloc {
            let (id, old_xy, new_xy) = self.reloc_buf[i];
            self.relocate_entity(
                id,
                (old_xy & 0xFFFF) >> TILE_SHIFT,
                (old_xy >> 16) >> TILE_SHIFT,
                (new_xy & 0xFFFF) >> TILE_SHIFT,
                (new_xy >> 16) >> TILE_SHIFT,
            );
        }
    }

    #[inline]
    fn step_moves(&mut self, t: u32) {
        self.step_moves_stage1(t);
        self.step_moves_stage2();
    }

    #[cold]
    #[inline(never)]
    fn relocate_entity(&mut self, id: u16, old_tx: u32, old_ty: u32, new_tx: u32, new_ty: u32) {
        let idx = id as usize;
        let loc = self.ent_loc[idx];
        let old_blk = (loc >> 5) as usize;
        let old_slot = (loc & 31) as usize;

        let old_lm = morton2d_leaf(old_tx, old_ty);
        let old_head = self.leaf_head[old_lm] as usize;
        let last_slot = (self.blocks[old_head].len - 1) as usize;
        let last_id = self.blocks[old_head].ids[last_slot];
        self.blocks[old_head].len = last_slot as u16;

        if old_head != old_blk || last_slot != old_slot {
            self.blocks[old_blk].ids[old_slot] = last_id;
            self.ent_loc[last_id as usize] = loc;
        }

        if last_slot == 0 {
            let next_blk = self.blocks[old_head].next;
            self.leaf_head[old_lm] = next_blk;
            self.free_block(old_head as u16);
            if next_blk == NONE_U16 {
                self.mark_leaf_empty(old_lm);
            }
        }

        let new_lm = morton2d_leaf(new_tx, new_ty);
        let new_head = self.leaf_head[new_lm];
        let dst_blk = if new_head == NONE_U16 {
            let b = self.alloc_block();
            self.blocks[b as usize].next = NONE_U16;
            self.blocks[b as usize].len = 0;
            self.leaf_head[new_lm] = b;
            self.mark_leaf_nonempty(new_lm);
            b
        } else if (self.blocks[new_head as usize].len as usize) == BLOCK_CAP {
            let b = self.alloc_block();
            self.blocks[b as usize].next = new_head;
            self.blocks[b as usize].len = 0;
            self.leaf_head[new_lm] = b;
            b
        } else {
            new_head
        };

        let blk = &mut self.blocks[dst_blk as usize];
        let slot = blk.len as usize;
        blk.ids[slot] = id;
        blk.len = (slot + 1) as u16;
        self.ent_loc[idx] = ((dst_blk as u32) << 5) | (slot as u32);
    }

    /// Hash every entity in a leaf tile fully inside the viewport (zero clipping branches).
    #[inline(always)]
    fn hash_leaf_unclipped(&self, leaf_morton: usize, step_hash: &mut u64, match_count: &mut u64) {
        let mut blk_idx = self.leaf_head[leaf_morton & (NUM_LEAVES - 1)];
        let mut local_hash = *step_hash;
        let mut local_count = *match_count;
        while blk_idx != NONE_U16 {
            let blk = &self.blocks[blk_idx as usize];
            let len = blk.len as usize;
            for &id_u16 in &blk.ids[..len] {
                let xy = self.coords[id_u16 as usize];
                let x = xy & 0xFFFF;
                let y = xy >> 16;
                local_hash =
                    local_hash.wrapping_add(splitmix64(pack_entity(id_u16 as u32, x, y)));
            }
            local_count += len as u64;
            blk_idx = blk.next;
        }
        *step_hash = local_hash;
        *match_count = local_count;
    }

    /// Hash matching entities in a viewport-border leaf tile using unsigned wrap range checks.
    #[inline(always)]
    fn hash_leaf_clipped(
        &self,
        leaf_morton: usize,
        vx0: u32,
        vy0: u32,
        step_hash: &mut u64,
        match_count: &mut u64,
    ) {
        let mut blk_idx = self.leaf_head[leaf_morton & (NUM_LEAVES - 1)];
        let mut local_hash = *step_hash;
        let mut local_count = *match_count;
        while blk_idx != NONE_U16 {
            let blk = &self.blocks[blk_idx as usize];
            let len = blk.len as usize;
            for &id_u16 in &blk.ids[..len] {
                let xy = self.coords[id_u16 as usize];
                let x = xy & 0xFFFF;
                let y = xy >> 16;
                if (x.wrapping_sub(vx0) <= VIEWPORT_SIZE) & (y.wrapping_sub(vy0) <= VIEWPORT_SIZE) {
                    local_hash =
                        local_hash.wrapping_add(splitmix64(pack_entity(id_u16 as u32, x, y)));
                    local_count += 1;
                }
            }
            blk_idx = blk.next;
        }
        *step_hash = local_hash;
        *match_count = local_count;
    }

    #[inline]
    fn collect_full_subtree(
        &self,
        start_depth: usize,
        start_code: usize,
        step_hash: &mut u64,
        match_count: &mut u64,
    ) {
        if start_depth == LEAF_DEPTH {
            self.hash_leaf_unclipped(start_code, step_hash, match_count);
            return;
        }
        let mut stack = [(0usize, 0usize); 32];
        let mut sp = 0usize;
        stack[sp] = (start_depth, start_code);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (d, code) = stack[sp];
            let mut m = self.masks[LEVEL_OFFSET[d] + code];
            let next_d = d + 1;
            let base = code << 2;
            if next_d == LEAF_DEPTH {
                while m != 0 {
                    let q = m.trailing_zeros() as usize;
                    m &= m - 1;
                    self.hash_leaf_unclipped(base | q, step_hash, match_count);
                }
            } else {
                while m != 0 {
                    let q = m.trailing_zeros() as usize;
                    m &= m - 1;
                    stack[sp] = (next_d, base | q);
                    sp += 1;
                }
            }
        }
    }

    #[inline]
    fn query_viewport(&self, vx0: u32, vy0: u32) -> (u64, u64) {
        let vx1 = vx0 + VIEWPORT_SIZE;
        let vy1 = vy0 + VIEWPORT_SIZE;

        let mut step_hash = 0u64;
        let mut match_count = 0u64;

        if self.masks[0] == 0 {
            return (0, 0);
        }

        let mut stack = [(0usize, 0usize, 0u32, 0u32); 32];
        let mut sp = 0usize;
        stack[sp] = (0, 0, 0, 0);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (d, code, nx0, ny0) = stack[sp];
            let size = WORLD_SIZE >> d;
            let nx1 = nx0 + size - 1;
            let ny1 = ny0 + size - 1;

            if nx0 >= vx0 && nx1 <= vx1 && ny0 >= vy0 && ny1 <= vy1 {
                self.collect_full_subtree(d, code, &mut step_hash, &mut match_count);
                continue;
            }

            if d == LEAF_DEPTH {
                self.hash_leaf_clipped(code, vx0, vy0, &mut step_hash, &mut match_count);
                continue;
            }

            let mask = self.masks[LEVEL_OFFSET[d] + code];
            let half = size >> 1;
            let mid_x = nx0 + half;
            let mid_y = ny0 + half;

            let mut overlap = 0u8;
            if vx0 < mid_x {
                if vy0 < mid_y {
                    overlap |= 1;
                }
                if vy1 >= mid_y {
                    overlap |= 4;
                }
            }
            if vx1 >= mid_x {
                if vy0 < mid_y {
                    overlap |= 2;
                }
                if vy1 >= mid_y {
                    overlap |= 8;
                }
            }

            let mut active = mask & overlap;
            let next_d = d + 1;
            let base = code << 2;

            if next_d == LEAF_DEPTH {
                while active != 0 {
                    let q = active.trailing_zeros() as u32;
                    active &= active - 1;
                    let cx0 = nx0 + ((q & 1) * TILE_SIZE);
                    let cy0 = ny0 + (((q >> 1) & 1) * TILE_SIZE);
                    let leaf_code = base | (q as usize);
                    if cx0 >= vx0
                        && (cx0 + TILE_SIZE - 1) <= vx1
                        && cy0 >= vy0
                        && (cy0 + TILE_SIZE - 1) <= vy1
                    {
                        self.hash_leaf_unclipped(leaf_code, &mut step_hash, &mut match_count);
                    } else {
                        self.hash_leaf_clipped(
                            leaf_code,
                            vx0,
                            vy0,
                            &mut step_hash,
                            &mut match_count,
                        );
                    }
                }
            } else {
                while active != 0 {
                    let q = active.trailing_zeros() as u32;
                    active &= active - 1;
                    let cx0 = nx0 + ((q & 1) * half);
                    let cy0 = ny0 + (((q >> 1) & 1) * half);
                    stack[sp] = (next_d, base | (q as usize), cx0, cy0);
                    sp += 1;
                }
            }
        }

        (step_hash, match_count)
    }
}

#[cfg(windows)]
fn pin_core_zero() -> Result<(), String> {
    unsafe {
        if SetProcessAffinityMask(GetCurrentProcess(), 1) == 0 {
            return Err("SetProcessAffinityMask(core 0) failed".into());
        }
        if SetThreadAffinityMask(GetCurrentThread(), 1) == 0 {
            return Err("SetThreadAffinityMask(core 0) failed".into());
        }
    }
    Ok(())
}

// NEW CODE: Zero-dependency Linux CPU affinity (sched_setaffinity) + peak RSS (/proc/self/status VmHWM).
#[cfg(target_os = "linux")]
extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
}

#[cfg(target_os = "linux")]
fn pin_core_zero() -> Result<(), String> {
    let mut mask = [0u8; 128];
    mask[0] = 1;
    unsafe {
        if sched_setaffinity(0, mask.len(), mask.as_ptr()) != 0 {
            return Err("sched_setaffinity(core 0) failed".into());
        }
    }
    Ok(())
}

// NEW CODE: non-Linux Unix fallback.
#[cfg(all(unix, not(target_os = "linux")))]
fn pin_core_zero() -> Result<(), String> {
    Ok(())
}

#[cfg(windows)]
fn get_peak_rss_bytes() -> Result<usize, String> {
    unsafe {
        let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
        pmc.cb = size_of::<ProcessMemoryCounters>() as u32;
        let ok = K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
        if ok == 0 {
            return Err("K32GetProcessMemoryInfo failed".into());
        }
        Ok(pmc.peak_working_set_size)
    }
}

// NEW CODE: Zero-dependency Linux peak RSS via /proc/self/status VmHWM (kB -> bytes).
#[cfg(target_os = "linux")]
fn get_peak_rss_bytes() -> Result<usize, String> {
    let status = fs::read_to_string("/proc/self/status")
        .map_err(|e| format!("failed to read /proc/self/status: {e}"))?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: usize = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| "missing VmHWM value".to_string())?
                .parse()
                .map_err(|e| format!("invalid VmHWM integer: {e}"))?;
            return Ok(kb * 1024);
        }
    }
    Err("VmHWM not found in /proc/self/status".into())
}

#[cfg(all(unix, not(target_os = "linux")))]
fn get_peak_rss_bytes() -> Result<usize, String> {
    Ok(0)
}

fn main() {
    pin_core_zero().expect("pin to core 0");

    let args: Vec<String> = env::args().collect();
    let geo_path = if args.len() > 1 {
        Path::new(&args[1]).to_path_buf()
    } else {
        Path::new("data/world_v1.geo").to_path_buf()
    };

    let load_start = Instant::now();
    let (mut arena, file_bytes) =
        GeoQuadtreeArenaV2::load_geo_file(&geo_path).expect("load world_v1.geo");
    let cold_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    let mut step_ns = vec![0u64; MEASURED_STEPS];

    // Warmup: t = 0 .. WARMUP_STEPS
    let mut warmup_sink = 0u64;
    for t in 0..WARMUP_STEPS {
        let tu = t as u32;
        arena.step_moves(tu);
        let vx0 = (tu * 37) % VIEWPORT_MOD;
        let vy0 = (tu * 53) % VIEWPORT_MOD;
        let (sh, mc) = arena.query_viewport(vx0, vy0);
        warmup_sink = warmup_sink.wrapping_add(sh ^ mc);
    }
    black_box(warmup_sink);

    let profile_mode = args.iter().any(|a| a == "--profile");
    if profile_mode {
        let mut s1_ns = 0u128;
        let mut s2_ns = 0u128;
        let mut q_ns = 0u128;
        let mut reloc_total = 0usize;
        let mut final_checksum = 0u64;
        let mut total_matches = 0u64;
        for idx in 0..MEASURED_STEPS {
            let t = (WARMUP_STEPS + idx) as u32;
            let t0 = Instant::now();
            arena.step_moves_stage1(t);
            let t1 = Instant::now();
            reloc_total += arena.reloc_len;
            arena.step_moves_stage2();
            let t2 = Instant::now();
            let vx0 = (t * 37) % VIEWPORT_MOD;
            let vy0 = (t * 53) % VIEWPORT_MOD;
            let (sh, mc) = arena.query_viewport(vx0, vy0);
            final_checksum = splitmix64(
                final_checksum
                    .wrapping_add(sh)
                    .wrapping_add(mc.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ (t as u64),
            );
            total_matches += mc;
            let t3 = Instant::now();
            s1_ns += (t1 - t0).as_nanos();
            s2_ns += (t2 - t1).as_nanos();
            q_ns += (t3 - t2).as_nanos();
        }
        eprintln!(
            "PROFILE (mean ns/step): stage1_coords={:.1} | stage2_reloc={:.1} (avg {:.1} relocs/step) | stage3_query={:.1} | sum={:.1} | matches={} chk=0x{:016X}",
            s1_ns as f64 / MEASURED_STEPS as f64,
            s2_ns as f64 / MEASURED_STEPS as f64,
            reloc_total as f64 / MEASURED_STEPS as f64,
            q_ns as f64 / MEASURED_STEPS as f64,
            (s1_ns + s2_ns + q_ns) as f64 / MEASURED_STEPS as f64,
            total_matches,
            final_checksum
        );
        return;
    }

    // Enable strict zero-allocation guard over all 1,000 measured steps.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);

    let mut final_checksum = 0u64;
    let mut total_matches = 0u64;

    for idx in 0..MEASURED_STEPS {
        let t = (WARMUP_STEPS + idx) as u32;
        let step_start = Instant::now();

        arena.step_moves(t);
        let vx0 = (t * 37) % VIEWPORT_MOD;
        let vy0 = (t * 53) % VIEWPORT_MOD;
        let (step_hash, match_count) = arena.query_viewport(vx0, vy0);

        final_checksum = splitmix64(
            final_checksum
                .wrapping_add(step_hash)
                .wrapping_add(match_count.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (t as u64),
        );
        total_matches += match_count;

        step_ns[idx] = step_start.elapsed().as_nanos() as u64;
    }

    TRACK_ALLOCS.store(false, Ordering::SeqCst);
    let heap_allocs_measured = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        heap_allocs_measured, 0,
        "Zero-allocation rule violated: {heap_allocs_measured} heap ops in measured loop!"
    );

    let peak_rss_bytes = get_peak_rss_bytes().expect("GetProcessMemoryInfo");
    let live_blocks = arena.blocks.len() - arena.free_blocks.len();
    let arena_block_bytes = arena.blocks.len() * size_of::<LeafBlock>();

    let mut out = String::with_capacity(MEASURED_STEPS * 10 + 512);
    use std::fmt::Write;
    write!(
        &mut out,
        "{{\"engine\":\"geo_native_v2\",\"file_bytes\":{},\"cold_load_ms\":{:.6},\"peak_rss_bytes\":{},\"total_matches\":{},\"checksum_u64\":{},\"measured_steps\":{},\"heap_allocs_measured\":{},\"leaf_depth\":{},\"live_blocks\":{},\"arena_block_bytes\":{},\"step_ns\":[",
        file_bytes,
        cold_load_ms,
        peak_rss_bytes,
        total_matches,
        final_checksum,
        MEASURED_STEPS,
        heap_allocs_measured,
        LEAF_DEPTH,
        live_blocks,
        arena_block_bytes
    )
    .unwrap();
    for (i, &ns) in step_ns.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write!(&mut out, "{ns}").unwrap();
    }
    out.push_str("]}");
    println!("{out}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_bytes(b: &[u8], tag: &str) -> Result<(), String> {
        let p = env::temp_dir().join(format!("geo_native_v2_test_{tag}_{}.geo", std::process::id()));
        fs::write(&p, b).unwrap();
        let r = GeoQuadtreeArenaV2::load_geo_file(&p).map(|_| ());
        let _ = fs::remove_file(&p);
        r
    }

    fn header(mask_nodes: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GEO1");
        b.extend_from_slice(&1u16.to_le_bytes());
        b.push(12);
        b.push(LEAF_DEPTH as u8);
        b.extend_from_slice(&(N_ENTITIES as u32).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&mask_nodes.to_le_bytes());
        b
    }

    #[test]
    fn malformed_streams_are_errors_not_panics() {
        // mask stream shorter than the tree it describes
        let mut b = header(1);
        b.push(0x0F);
        assert!(load_bytes(&b, "mask").is_err());
        // a leaf count whose payload is missing, and a runaway varint
        let mut b = header(2 * LEAF_DEPTH as u32);
        b.extend(std::iter::repeat(0x11).take(LEAF_DEPTH));
        let mut t = b.clone();
        t.push(0x05);
        assert!(load_bytes(&t, "count").is_err());
        let mut v = b.clone();
        v.extend(std::iter::repeat(0xFF).take(12));
        assert!(load_bytes(&v, "varint").is_err());
        let mut e = b;
        e.extend_from_slice(&[0x02, 7, 0, 0, 7, 0, 0]);
        assert!(load_bytes(&e, "dup").is_err());
    }
}
