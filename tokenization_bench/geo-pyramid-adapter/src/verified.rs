// Copied unmodified from sfdimarco/geo-benchmarks @ ed834b9, native_spatial_v2/geo_native_v2/src/main.rs
// lines 100-106 (constants), 132-152 (MORTON_LUT, morton2d_leaf), 231-243 (mark_leaf_nonempty), 245-257 (mark_leaf_empty).
// Only changes: 'pub' added to items; the two methods sit on VerifiedMasks (the original's impl block is on
// GeoQuadtreeArenaV2). Bodies are token-identical. Check with: python3 tools/verify.py <original main.rs>

#![allow(dead_code)]

pub const LEAF_DEPTH: usize = 5;
pub const TILE_SHIFT: u32 = 12 - (LEAF_DEPTH as u32); // 7 (128x128 cells per leaf tile)
pub const TILE_SIZE: u32 = 1 << TILE_SHIFT; // 128
pub const LEAF_GRID: usize = 1 << LEAF_DEPTH; // 32
pub const NUM_LEAVES: usize = 1 << (2 * LEAF_DEPTH); // 1,024
pub const LEVEL_OFFSET: [usize; LEAF_DEPTH + 1] = [0, 1, 5, 21, 85, 341];
pub const TOTAL_MASK_NODES: usize = LEVEL_OFFSET[LEAF_DEPTH]; // 341

// Precomputed 5-bit Morton bit-spread LUT (64 bytes = 1 cache line, L1-resident; avoids slow Zen2 PDEP).
pub const MORTON_LUT: [u16; LEAF_GRID] = {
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
pub fn morton2d_leaf(tx: u32, ty: u32) -> usize {
    let mx = MORTON_LUT[(tx as usize) & (LEAF_GRID - 1)] as usize;
    let my = MORTON_LUT[(ty as usize) & (LEAF_GRID - 1)] as usize;
    mx | (my << 1)
}

/// Stand-in for the ONLY field of GeoQuadtreeArenaV2 that the two copied methods touch (main.rs line 180).
pub struct VerifiedMasks {
    pub masks: Box<[u8; TOTAL_MASK_NODES]>,
}

impl VerifiedMasks {
    pub fn new() -> Self {
        Self {
            masks: Box::new([0u8; TOTAL_MASK_NODES]),
        }
    }

    #[inline(always)]
    pub fn mark_leaf_nonempty(&mut self, leaf_morton: usize) {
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
    pub fn mark_leaf_empty(&mut self, leaf_morton: usize) {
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
}
