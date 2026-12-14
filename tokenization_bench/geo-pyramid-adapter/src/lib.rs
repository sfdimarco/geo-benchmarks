// NEW CODE — not part of geo-benchmarks
//
// Callable form of Geo's 4-bit occupancy pyramid. The mask layout, the Morton numbering and the two
// mask-update routines are in verified.rs (copied unmodified from geo-benchmarks @ ed834b9). Everything in
// THIS file is new: the leaf-active bitset, the per-node active-leaf counts, the traversals, the region
// coalescing and the C ABI.
//
// Mask meaning (from the original): bit q of masks[LEVEL_OFFSET[d] + code] is set when child q of that node
// is NON-EMPTY. It does NOT mean the child is fully occupied. 0b1111 can sit over a mostly empty subtree.
// "Fully active" is therefore tracked here with a separate count array.

pub mod verified;

use verified::{
    morton2d_leaf, VerifiedMasks, LEAF_DEPTH, LEAF_GRID, LEVEL_OFFSET, NUM_LEAVES, TOTAL_MASK_NODES,
};

/// A square block of leaf tiles. (depth, tx, ty): the node at quadtree depth 'depth' (0 = whole 32x32 grid,
/// 5 = a single leaf), with tx,ty its column/row in that depth's grid (0..2^depth). It covers
/// 2^(5-depth) x 2^(5-depth) leaf tiles whose top-left leaf is (tx << (5-depth), ty << (5-depth)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub depth: u8,
    pub tx: u8,
    pub ty: u8,
}

impl Region {
    /// Side length in leaf tiles.
    pub fn side_leaves(&self) -> u32 {
        1u32 << (LEAF_DEPTH as u32 - self.depth as u32)
    }
    /// Top-left leaf (x, y) in leaf units.
    pub fn origin_leaf(&self) -> (u32, u32) {
        let s = LEAF_DEPTH as u32 - self.depth as u32;
        ((self.tx as u32) << s, (self.ty as u32) << s)
    }
}

/// Inverse of morton2d_leaf (NEW). Returns (tx, ty).
pub fn morton_to_leaf(m: usize) -> (u32, u32) {
    fn compact(mut v: u32) -> u32 {
        v &= 0x5555;
        v = (v | (v >> 1)) & 0x3333;
        v = (v | (v >> 2)) & 0x0F0F;
        v = (v | (v >> 4)) & 0x00FF;
        v
    }
    (compact(m as u32), compact((m as u32) >> 1))
}

pub struct GeoMaskPyramid {
    v: VerifiedMasks,
    /// NEW: one bit per leaf, indexed by Morton code.
    active: Box<[u64; NUM_LEAVES / 64]>,
    /// NEW: number of active leaves under each internal node (depths 0..LEAF_DEPTH-1), same indexing as masks.
    counts: Box<[u16; TOTAL_MASK_NODES]>,
}

impl Default for GeoMaskPyramid {
    fn default() -> Self {
        Self::new()
    }
}

impl GeoMaskPyramid {
    pub fn new() -> Self {
        Self {
            v: VerifiedMasks::new(),
            active: Box::new([0u64; NUM_LEAVES / 64]),
            counts: Box::new([0u16; TOTAL_MASK_NODES]),
        }
    }

    /// Clear everything (all leaves inactive).
    pub fn reset(&mut self) {
        self.v.masks.fill(0);
        self.active.fill(0);
        self.counts.fill(0);
    }

    /// The raw 341-byte 4-bit occupancy pyramid, layout LEVEL_OFFSET (depth 0 = byte 0 ... depth 4 = bytes 85..341).
    pub fn masks(&self) -> &[u8; TOTAL_MASK_NODES] {
        &self.v.masks
    }

    pub fn is_leaf_active(&self, tx: u32, ty: u32) -> bool {
        if tx as usize >= LEAF_GRID || ty as usize >= LEAF_GRID {
            return false;
        }
        self.is_morton_active(morton2d_leaf(tx, ty))
    }

    fn is_morton_active(&self, m: usize) -> bool {
        (self.active[m >> 6] >> (m & 63)) & 1 != 0
    }

    /// Set a leaf active/inactive. Idempotent. Returns true if the state changed.
    /// Out-of-range (tx or ty >= 32) does nothing and returns false (morton2d_leaf would silently wrap them).
    /// The bitset is what makes a repeat call a true no-op for the counts. The copied mask routines are
    /// by themselves also harmless on repeats (see README), but the counts are not.
    pub fn set_leaf(&mut self, tx: u32, ty: u32, active: bool) -> bool {
        if tx as usize >= LEAF_GRID || ty as usize >= LEAF_GRID {
            return false;
        }
        let m = morton2d_leaf(tx, ty);
        if self.is_morton_active(m) == active {
            return false;
        }
        let mut code = m;
        if active {
            self.active[m >> 6] |= 1u64 << (m & 63);
            self.v.mark_leaf_nonempty(m);
            for d in (0..LEAF_DEPTH).rev() {
                code >>= 2;
                self.counts[LEVEL_OFFSET[d] + code] += 1;
            }
        } else {
            self.active[m >> 6] &= !(1u64 << (m & 63));
            self.v.mark_leaf_empty(m);
            for d in (0..LEAF_DEPTH).rev() {
                code >>= 2;
                self.counts[LEVEL_OFFSET[d] + code] -= 1;
            }
        }
        true
    }

    pub fn active_count(&self) -> usize {
        self.counts[0] as usize
    }

    /// Visit active leaves in ascending Morton order using the mask bit-scan (trailing_zeros; m &= m - 1).
    /// The original uses an explicit LIFO stack (descending order); this uses recursion so order is ascending.
    fn walk_leaves(&self, d: usize, code: usize, f: &mut dyn FnMut(usize)) {
        let mut m = self.v.masks[LEVEL_OFFSET[d] + code];
        let base = code << 2;
        while m != 0 {
            let q = m.trailing_zeros() as usize;
            m &= m - 1;
            if d + 1 == LEAF_DEPTH {
                f(base | q);
            } else {
                self.walk_leaves(d + 1, base | q, f);
            }
        }
    }

    /// Active leaves as Morton codes, ascending. Clears 'out' first.
    pub fn active_leaves_morton(&self, out: &mut Vec<u32>) {
        out.clear();
        self.walk_leaves(0, 0, &mut |m| out.push(m as u32));
    }

    fn walk_regions(&self, d: usize, code: usize, min_depth: usize, f: &mut dyn FnMut(Region)) {
        if d == LEAF_DEPTH {
            let (tx, ty) = morton_to_leaf(code);
            f(Region { depth: d as u8, tx: tx as u8, ty: ty as u8 });
            return;
        }
        let idx = LEVEL_OFFSET[d] + code;
        let mut m = self.v.masks[idx];
        if m == 0 {
            return;
        }
        // NEW: full means every leaf under the node is active (count == 4^(LEAF_DEPTH-d)), not mask == 0xF.
        let full = self.counts[idx] as usize == 1usize << (2 * (LEAF_DEPTH - d));
        if full && d >= min_depth {
            let (tx, ty) = morton_to_leaf(code);
            f(Region { depth: d as u8, tx: tx as u8, ty: ty as u8 });
            return;
        }
        let base = code << 2;
        while m != 0 {
            let q = m.trailing_zeros() as usize;
            m &= m - 1;
            self.walk_regions(d + 1, base | q, min_depth, f);
        }
    }

    /// Coalesce active leaves into square regions, Morton order. A node becomes ONE region only if it is at
    /// depth >= min_depth (clamped to 0..=5) AND every leaf under it is active. Regions are disjoint and their
    /// union is exactly the active set. Clears 'out' first.
    pub fn emit_regions(&self, min_depth: u8, out: &mut Vec<Region>) {
        out.clear();
        let md = (min_depth as usize).min(LEAF_DEPTH);
        self.walk_regions(0, 0, md, &mut |r| out.push(r));
    }
}

// ---------------------------------------------------------------------------------------------
// C ABI. All functions are null-safe. Pointers from geo_pyramid_new must be freed with geo_pyramid_free once.
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn geo_pyramid_new() -> *mut GeoMaskPyramid {
    Box::into_raw(Box::new(GeoMaskPyramid::new()))
}

/// # Safety
/// ptr must be null or from geo_pyramid_new and not already freed.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_free(ptr: *mut GeoMaskPyramid) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// # Safety
/// ptr must be null or a live pointer from geo_pyramid_new.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_reset(ptr: *mut GeoMaskPyramid) {
    if let Some(p) = ptr.as_mut() {
        p.reset();
    }
}

/// Returns 1 if the leaf state changed, 0 otherwise (also 0 for null ptr or tx/ty >= 32). active != 0 means set.
///
/// # Safety
/// ptr must be null or a live pointer from geo_pyramid_new.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_set_leaf(ptr: *mut GeoMaskPyramid, tx: u32, ty: u32, active: u8) -> u8 {
    match ptr.as_mut() {
        Some(p) => p.set_leaf(tx, ty, active != 0) as u8,
        None => 0,
    }
}

/// Pointer to the 341 mask bytes (valid until the pyramid is freed; contents change on set_leaf/reset). Null if ptr null.
///
/// # Safety
/// ptr must be null or a live pointer from geo_pyramid_new.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_masks_ptr(ptr: *const GeoMaskPyramid) -> *const u8 {
    match ptr.as_ref() {
        Some(p) => p.masks().as_ptr(),
        None => std::ptr::null(),
    }
}

/// Writes up to max_out Morton codes (ascending) to out. Returns the TOTAL number of active leaves, which can
/// exceed max_out. out may be null if max_out is 0.
///
/// # Safety
/// ptr null or live; out must be valid for max_out u32 writes.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_active_leaves(ptr: *const GeoMaskPyramid, out: *mut u32, max_out: usize) -> usize {
    let Some(p) = ptr.as_ref() else { return 0 };
    let mut n = 0usize;
    p.walk_leaves(0, 0, &mut |m| {
        if n < max_out && !out.is_null() {
            *out.add(n) = m as u32;
        }
        n += 1;
    });
    n
}

/// Writes up to max_rects regions as consecutive (depth, tx, ty) u32 triples to out_rects (3*max_rects u32s).
/// Returns the TOTAL region count, which can exceed max_rects. See GeoMaskPyramid::emit_regions.
///
/// # Safety
/// ptr null or live; out_rects must be valid for 3*max_rects u32 writes.
#[no_mangle]
pub unsafe extern "C" fn geo_pyramid_emit_regions(
    ptr: *const GeoMaskPyramid,
    min_depth: u8,
    out_rects: *mut u32,
    max_rects: usize,
) -> usize {
    let Some(p) = ptr.as_ref() else { return 0 };
    let md = (min_depth as usize).min(LEAF_DEPTH);
    let mut n = 0usize;
    p.walk_regions(0, 0, md, &mut |r| {
        if n < max_rects && !out_rects.is_null() {
            let o = out_rects.add(3 * n);
            *o = r.depth as u32;
            *o.add(1) = r.tx as u32;
            *o.add(2) = r.ty as u32;
        }
        n += 1;
    });
    n
}

#[cfg(test)]
mod tests;
