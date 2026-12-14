// NEW CODE — not part of geo-benchmarks
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64-style, own implementation (no deps)
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }
}

/// Brute force: bit q of node (d, code) set iff any active leaf lies under child q.
fn expected_masks(active: &[bool; NUM_LEAVES]) -> [u8; TOTAL_MASK_NODES] {
    let mut exp = [0u8; TOTAL_MASK_NODES];
    for (m, &a) in active.iter().enumerate() {
        if !a {
            continue;
        }
        for d in 0..LEAF_DEPTH {
            let shift = 2 * (LEAF_DEPTH - d); // leaf code -> node code at depth d
            let code = m >> shift;
            let q = (m >> (shift - 2)) & 3;
            exp[LEVEL_OFFSET[d] + code] |= 1 << q;
        }
    }
    exp
}

fn mark(active: &mut [bool; NUM_LEAVES], tx: u32, ty: u32, a: bool) {
    active[morton2d_leaf(tx, ty)] = a;
}

#[test]
fn constants_match_original() {
    assert_eq!(LEAF_DEPTH, 5);
    assert_eq!(LEAF_GRID, 32);
    assert_eq!(NUM_LEAVES, 1024);
    assert_eq!(LEVEL_OFFSET, [0, 1, 5, 21, 85, 341]);
    assert_eq!(TOTAL_MASK_NODES, 341);
}

#[test]
fn morton_roundtrip_and_known_values() {
    assert_eq!(morton2d_leaf(0, 0), 0);
    assert_eq!(morton2d_leaf(1, 0), 1);
    assert_eq!(morton2d_leaf(0, 1), 2);
    assert_eq!(morton2d_leaf(1, 1), 3);
    assert_eq!(morton2d_leaf(31, 31), 1023);
    let mut seen = [false; NUM_LEAVES];
    for ty in 0..32 {
        for tx in 0..32 {
            let m = morton2d_leaf(tx, ty);
            assert!(!seen[m]);
            seen[m] = true;
            assert_eq!(morton_to_leaf(m), (tx, ty));
        }
    }
}

#[test]
fn random_set_clear_matches_bruteforce_masks() {
    let mut rng = Rng(0xC0FFEE);
    for trial in 0..20 {
        let mut p = GeoMaskPyramid::new();
        let mut act = [false; NUM_LEAVES];
        for step in 0..3000 {
            // mix of single leaves, repeated ops, and 2x2 blocks to force dense areas
            let tx = rng.below(32);
            let ty = rng.below(32);
            let on = rng.below(100) < if trial % 2 == 0 { 55 } else { 80 };
            if rng.below(4) == 0 {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (x, y) = ((tx & !1) + dx, (ty & !1) + dy);
                    p.set_leaf(x, y, on);
                    mark(&mut act, x, y, on);
                }
            } else {
                let before = p.set_leaf(tx, ty, on);
                assert_eq!(before, act[morton2d_leaf(tx, ty)] != on);
                p.set_leaf(tx, ty, on); // double-set must be a no-op
                mark(&mut act, tx, ty, on);
            }
            if step % 50 == 0 {
                assert_eq!(*p.masks(), expected_masks(&act), "trial {trial} step {step}");
                assert_eq!(p.active_count(), act.iter().filter(|&&a| a).count());
            }
        }
        assert_eq!(*p.masks(), expected_masks(&act));
        // clear everything one by one: masks must return to all zeros
        for m in 0..NUM_LEAVES {
            let (x, y) = morton_to_leaf(m);
            p.set_leaf(x, y, false);
        }
        assert!(p.masks().iter().all(|&b| b == 0));
        assert_eq!(p.active_count(), 0);
    }
}

#[test]
fn set_is_idempotent_and_clear_of_inactive_is_noop() {
    let mut p = GeoMaskPyramid::new();
    assert!(!p.set_leaf(3, 4, false));
    assert!(p.set_leaf(3, 4, true));
    let snap = *p.masks();
    assert!(!p.set_leaf(3, 4, true));
    assert_eq!(*p.masks(), snap);
    assert_eq!(p.active_count(), 1);
    assert!(p.is_leaf_active(3, 4));
    assert!(!p.is_leaf_active(4, 3));
    assert!(p.set_leaf(3, 4, false));
    assert!(!p.set_leaf(3, 4, false));
    assert_eq!(p.active_count(), 0);
    // out of range is rejected, not wrapped
    assert!(!p.set_leaf(32, 0, true));
    assert!(!p.set_leaf(0, 99, true));
    assert_eq!(p.active_count(), 0);
}

#[test]
fn active_leaves_in_morton_order() {
    let mut rng = Rng(7);
    let mut p = GeoMaskPyramid::new();
    let mut act = [false; NUM_LEAVES];
    for _ in 0..300 {
        let (x, y) = (rng.below(32), rng.below(32));
        p.set_leaf(x, y, true);
        mark(&mut act, x, y, true);
    }
    let mut out = Vec::new();
    p.active_leaves_morton(&mut out);
    let want: Vec<u32> = (0..NUM_LEAVES).filter(|&m| act[m]).map(|m| m as u32).collect();
    assert_eq!(out, want);
    assert!(out.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn full_2x2_merges_and_min_depth_respected() {
    let mut p = GeoMaskPyramid::new();
    for (x, y) in [(4, 6), (5, 6), (4, 7), (5, 7)] {
        p.set_leaf(x, y, true);
    }
    let mut r = Vec::new();
    p.emit_regions(4, &mut r);
    assert_eq!(r, vec![Region { depth: 4, tx: 2, ty: 3 }]);
    assert_eq!(r[0].origin_leaf(), (4, 6));
    assert_eq!(r[0].side_leaves(), 2);
    p.emit_regions(0, &mut r);
    assert_eq!(r, vec![Region { depth: 4, tx: 2, ty: 3 }]);
    p.emit_regions(5, &mut r);
    assert_eq!(r.len(), 4);
    assert!(r.iter().all(|x| x.depth == 5));
}

#[test]
fn mask_0b1111_with_partial_children_does_not_merge() {
    let mut p = GeoMaskPyramid::new();
    // one leaf in each quadrant of the whole grid: root mask is 0b1111
    for (x, y) in [(0, 0), (16, 0), (0, 16), (16, 16)] {
        p.set_leaf(x, y, true);
    }
    assert_eq!(p.masks()[0], 0b1111);
    let mut r = Vec::new();
    p.emit_regions(0, &mut r);
    assert_eq!(r.len(), 4);
    assert!(r.iter().all(|x| x.depth == 5));
    // a depth-4 node with mask 0b1111 can't be partial, but a depth-3 node with four non-empty children can:
    // one leaf in each 2x2 block of the 4x4 square at origin (0,0)
    p.reset();
    for (x, y) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
        p.set_leaf(x, y, true);
    }
    assert_eq!(p.masks()[LEVEL_OFFSET[3]], 0b1111);
    p.emit_regions(0, &mut r);
    assert_eq!(r.len(), 4);
    assert!(r.iter().all(|x| x.depth == 5));
}

#[test]
fn whole_grid_and_partial_min_depth() {
    let mut p = GeoMaskPyramid::new();
    for y in 0..32 {
        for x in 0..32 {
            p.set_leaf(x, y, true);
        }
    }
    let mut r = Vec::new();
    p.emit_regions(0, &mut r);
    assert_eq!(r, vec![Region { depth: 0, tx: 0, ty: 0 }]);
    p.emit_regions(2, &mut r);
    assert_eq!(r.len(), 16);
    assert!(r.iter().all(|x| x.depth == 2));
    p.emit_regions(9, &mut r); // clamped to 5
    assert_eq!(r.len(), 1024);
    // knock one leaf out: 1023 leaves still covered exactly
    p.set_leaf(13, 21, false);
    p.emit_regions(0, &mut r);
    assert_eq!(coverage(&r).iter().filter(|&&c| c == 1).count(), 1023);
    assert_eq!(coverage(&r)[morton2d_leaf(13, 21)], 0);
}

fn coverage(regions: &[Region]) -> [u8; NUM_LEAVES] {
    let mut cov = [0u8; NUM_LEAVES];
    for r in regions {
        let (ox, oy) = r.origin_leaf();
        let s = r.side_leaves();
        for y in oy..oy + s {
            for x in ox..ox + s {
                cov[morton2d_leaf(x, y)] += 1;
            }
        }
    }
    cov
}

#[test]
fn region_coverage_equals_active_set_exactly() {
    let mut rng = Rng(12345);
    for trial in 0..40 {
        let mut p = GeoMaskPyramid::new();
        let mut act = [false; NUM_LEAVES];
        // dense random blocks of varied size so that merges at several depths occur
        for _ in 0..(20 + rng.below(40)) {
            let side = 1u32 << rng.below(5); // 1..16
            let x0 = rng.below(32) & !(side - 1);
            let y0 = rng.below(32) & !(side - 1);
            for y in y0..(y0 + side).min(32) {
                for x in x0..(x0 + side).min(32) {
                    p.set_leaf(x, y, true);
                    mark(&mut act, x, y, true);
                }
            }
            if rng.below(3) == 0 {
                let (x, y) = (rng.below(32), rng.below(32));
                p.set_leaf(x, y, false);
                mark(&mut act, x, y, false);
            }
        }
        for min_depth in 0..=6u8 {
            let mut r = Vec::new();
            p.emit_regions(min_depth, &mut r);
            let cov = coverage(&r);
            for m in 0..NUM_LEAVES {
                assert_eq!(cov[m], act[m] as u8, "trial {trial} md {min_depth} leaf {m}");
            }
            let md = (min_depth as usize).min(5) as u8;
            assert!(r.iter().all(|x| x.depth >= md || x.depth == 5));
            // every emitted region at depth < 5 must be fully active (independent check via 'act')
            // and Morton-ordered by top-left leaf
            let keys: Vec<usize> = r.iter().map(|x| { let (a, b) = x.origin_leaf(); morton2d_leaf(a, b) }).collect();
            assert!(keys.windows(2).all(|w| w[0] < w[1]));
            // maximality: no emitted region could have been emitted one level up (its parent is not fully active, or depth < min_depth)
            for x in &r {
                if x.depth as usize > md as usize && x.depth > 0 {
                    let (ox, oy) = x.origin_leaf();
                    let s = x.side_leaves() * 2;
                    let (px, py) = (ox & !(s - 1), oy & !(s - 1));
                    let full = (py..py + s).all(|y| (px..px + s).all(|xx| act[morton2d_leaf(xx, y)]));
                    assert!(!full, "region not maximal: {:?}", x);
                }
            }
        }
    }
}

#[test]
fn c_abi_roundtrip_and_null_safety() {
    unsafe {
        let p = geo_pyramid_new();
        assert_eq!(geo_pyramid_set_leaf(p, 1, 1, 1), 1);
        assert_eq!(geo_pyramid_set_leaf(p, 1, 1, 1), 0);
        assert_eq!(geo_pyramid_set_leaf(p, 40, 1, 1), 0);
        let mk = geo_pyramid_masks_ptr(p);
        assert!(!mk.is_null());
        assert_ne!(*mk, 0);
        let mut leaves = [0u32; 4];
        assert_eq!(geo_pyramid_active_leaves(p, leaves.as_mut_ptr(), 4), 1);
        assert_eq!(leaves[0], 3);
        let mut rects = [0u32; 6];
        assert_eq!(geo_pyramid_emit_regions(p, 0, rects.as_mut_ptr(), 2), 1);
        assert_eq!(&rects[..3], &[5, 1, 1]);
        // count-only call (max 0, null out)
        assert_eq!(geo_pyramid_emit_regions(p, 0, std::ptr::null_mut(), 0), 1);
        geo_pyramid_reset(p);
        assert_eq!(geo_pyramid_active_leaves(p, std::ptr::null_mut(), 0), 0);
        geo_pyramid_free(p);
        // null safety
        geo_pyramid_free(std::ptr::null_mut());
        geo_pyramid_reset(std::ptr::null_mut());
        assert_eq!(geo_pyramid_set_leaf(std::ptr::null_mut(), 0, 0, 1), 0);
        assert!(geo_pyramid_masks_ptr(std::ptr::null()).is_null());
        assert_eq!(geo_pyramid_active_leaves(std::ptr::null(), std::ptr::null_mut(), 0), 0);
        assert_eq!(geo_pyramid_emit_regions(std::ptr::null(), 0, std::ptr::null_mut(), 0), 0);
    }
}

/// Do the copied originals, used alone with repeated/redundant calls, still match the brute-force masks?
/// (Answers "does the original assume callers never double-set / double-clear?")
#[test]
fn copied_methods_alone_tolerate_repeated_calls() {
    let mut rng = Rng(99);
    let mut v = VerifiedMasks::new();
    let mut act = [false; NUM_LEAVES];
    for _ in 0..20000 {
        let m = rng.below(NUM_LEAVES as u32) as usize;
        let on = rng.below(2) == 0;
        for _ in 0..(1 + rng.below(3)) {
            if on { v.mark_leaf_nonempty(m) } else { v.mark_leaf_empty(m) }
        }
        act[m] = on;
    }
    assert_eq!(*v.masks, expected_masks(&act));
}
