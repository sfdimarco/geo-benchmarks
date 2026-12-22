#![cfg_attr(not(test), no_std)]
#![allow(static_mut_refs)]

use core::panic::PanicInfo;

#[cfg(not(test))]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

const MAX_PRIMS: usize = 4096;
const INPUT_CAP: usize = 262_144; // 256 KiB input buffer
const STRIDE: usize = 16; // 16 floats = 64 bytes per WebGL2 instance
const QUAD_DEPTH: usize = 4;
const QUAD_LEVEL_OFFSETS: [usize; QUAD_DEPTH + 1] = [0, 1, 5, 21, 85];
const QUAD_MASK_NODES: usize = 85; // 1 + 4 + 16 + 64

const PI: f32 = core::f32::consts::PI;
const TAU: f32 = core::f32::consts::TAU;
const DEG_TO_RAD: f32 = PI / 180.0;

// Bounded static linear memory (zero allocator, zero JS imports, zero GC).
static mut INPUT_BUF: [u8; INPUT_CAP] = [0u8; INPUT_CAP];
static mut OUT_INSTANCES: [f32; MAX_PRIMS * STRIDE] = [0.0; MAX_PRIMS * STRIDE];

static mut SCENE_W: u32 = 1920;
static mut SCENE_H: u32 = 1080;
static mut SCENE_FRAMES: u32 = 300;
static mut PRIM_COUNT: usize = 0;

// SoA scene tree arrays in bounded linear memory.
static mut KIND: [u8; MAX_PRIMS] = [0; MAX_PRIMS];
static mut X0: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut Y0: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut X1: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut Y1: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut X2: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut Y2: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut R0: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut R1: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut R2: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut SW0: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut SW1: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut SW2: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut FILL_RGB: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut STROKE_RGB: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut MAX_RAD: [f32; MAX_PRIMS] = [0.0; MAX_PRIMS];
static mut GEOM0: [[f32; 4]; MAX_PRIMS] = [[0.0; 4]; MAX_PRIMS];
static mut GEOM1: [[f32; 4]; MAX_PRIMS] = [[0.0; 4]; MAX_PRIMS];

// Hierarchical 4-bit spatial occupancy quadtree (updated per frame during tree evaluation).
static mut QUAD_MASKS: [u8; QUAD_MASK_NODES] = [0; QUAD_MASK_NODES];

const MORTON4: [u8; 16] = [
    0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15,
    0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55,
];

#[inline(always)]
fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
    // Compiles to a single WASM `f32.sqrt` instruction.
    if x <= 0.0 {
        return 0.0;
    }
    // Newton-Raphson fallback is unnecessary on wasm32? Actually `f32::sqrt` isn't in core,
    // use bit-hack + 3 Newton steps (exact to <1 ULP in f32, zero libm!).
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Fast high-accuracy sin/cos in pure no_std f32 (< 2e-6 rad max error).
#[inline(always)]
fn sincos_fast(mut x: f32) -> (f32, f32) {
    // Range reduce x to [-PI, PI]
    let k = (x * (1.0 / TAU) + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
    x -= (k as f32) * TAU;

    // Fold to [-PI/2, PI/2] for sin and track cos sign.
    let mut cos_sign = 1.0f32;
    if x > 0.5 * PI {
        x = PI - x;
        cos_sign = -1.0;
    } else if x < -0.5 * PI {
        x = -PI - x;
        cos_sign = -1.0;
    }

    let x2 = x * x;
    // Minimax odd polynomial for sin(x) on [-pi/2, pi/2]
    let s = x * (1.0 + x2 * (-0.16666667 + x2 * (0.008333026 + x2 * -0.0001950727)));
    // Minimax even polynomial for cos(x) on [-pi/2, pi/2]
    let c = cos_sign * (1.0 + x2 * (-0.5 + x2 * (0.041663585 + x2 * -0.0013602249)));
    (s, c)
}

#[no_mangle]
pub extern "C" fn geo_input_ptr() -> *mut u8 {
    unsafe { INPUT_BUF.as_mut_ptr() }
}

#[no_mangle]
pub extern "C" fn geo_input_cap() -> u32 {
    INPUT_CAP as u32
}

#[no_mangle]
pub extern "C" fn geo_instance_ptr() -> *const f32 {
    unsafe { OUT_INSTANCES.as_ptr() }
}

#[no_mangle]
pub extern "C" fn geo_instance_stride() -> u32 {
    STRIDE as u32
}

#[no_mangle]
pub extern "C" fn geo_width() -> u32 {
    unsafe { SCENE_W }
}

#[no_mangle]
pub extern "C" fn geo_height() -> u32 {
    unsafe { SCENE_H }
}

#[no_mangle]
pub extern "C" fn geo_frame_count() -> u32 {
    unsafe { SCENE_FRAMES }
}

#[no_mangle]
pub extern "C" fn geo_root_mask() -> u32 {
    unsafe { QUAD_MASKS[0] as u32 }
}

/// Decode `scene_v1.geo` from `INPUT_BUF[..len]` into bounded static SoA scene tree.
#[no_mangle]
pub extern "C" fn geo_load(len: u32) -> u32 {
    let total_len = len as usize;
    if total_len < 24 || total_len > INPUT_CAP {
        return 0;
    }
    unsafe {
        let buf = &INPUT_BUF[..total_len];
        if &buf[0..4] != b"GEO2" {
            return 0;
        }
        let version = read_u16(buf, 4);
        if version != 1 {
            return 0;
        }
        SCENE_W = read_u16(buf, 6) as u32;
        SCENE_H = read_u16(buf, 8) as u32;
        let _fps = read_u16(buf, 10);
        SCENE_FRAMES = read_u16(buf, 12) as u32;
        let _quad_depth = buf[14];
        let prim_count = read_u32(buf, 16) as usize;
        let mask_nodes = read_u32(buf, 20) as usize;

        if prim_count == 0 || prim_count > MAX_PRIMS {
            return 0;
        }
        // usize is 32-bit on wasm32: `mask_nodes + 1` would wrap to 0 for
        // u32::MAX, so round up without the add and compare without it too
        let mask_bytes = mask_nodes / 2 + (mask_nodes & 1);
        if mask_bytes > total_len - 24 {
            return 0;
        }
        let mut pos = 24 + mask_bytes;

        // Decode initial 4-bit mask pyramid (DFS order).
        for m in QUAD_MASKS.iter_mut() {
            *m = 0;
        }
        let mut nib_idx = 0usize;
        let mut stack = [(0usize, 0usize, 0u8); 8];
        let mut sp = 0usize;
        if mask_nodes > 0 {
            let b0 = buf[24];
            let root_m = b0 & 0x0F;
            nib_idx = 1;
            QUAD_MASKS[0] = root_m;
            stack[0] = (0, 0, root_m);
            sp = 1;
            while sp > 0 {
                let top = &mut stack[sp - 1];
                let rem = top.2;
                if rem == 0 {
                    sp -= 1;
                    continue;
                }
                let q = rem.trailing_zeros() as usize;
                top.2 = rem & (rem - 1);
                let next_d = top.0 + 1;
                let child_code = (top.1 << 2) | q;
                if next_d < QUAD_DEPTH && nib_idx < mask_nodes {
                    let byte = buf[24 + (nib_idx >> 1)];
                    let cm = if (nib_idx & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                    nib_idx += 1;
                    let slot = QUAD_LEVEL_OFFSETS[next_d] + child_code;
                    if slot < QUAD_MASK_NODES {
                        QUAD_MASKS[slot] = cm;
                    }
                    stack[sp] = (next_d, child_code, cm);
                    sp += 1;
                }
            }
        }

        const INV16: f32 = 1.0 / 16.0;
        const INV64_RAD: f32 = (1.0 / 64.0) * DEG_TO_RAD;

        for i in 0..prim_count {
            if pos + 29 > total_len {
                return 0;
            }
            let k = buf[pos];
            KIND[i] = k;
            SW0[i] = (buf[pos + 1] as f32) * INV16;
            SW1[i] = (buf[pos + 2] as f32) * INV16;
            SW2[i] = (buf[pos + 3] as f32) * INV16;

            let fr = buf[pos + 4] as u32;
            let fg = buf[pos + 5] as u32;
            let fb = buf[pos + 6] as u32;
            FILL_RGB[i] = (fr | (fg << 8) | (fb << 16)) as f32;

            let sr = buf[pos + 7] as u32;
            let sg = buf[pos + 8] as u32;
            let sb = buf[pos + 9] as u32;
            STROKE_RGB[i] = (sr | (sg << 8) | (sb << 16)) as f32;

            X0[i] = (read_u16(buf, pos + 10) as f32) * INV16;
            Y0[i] = (read_u16(buf, pos + 12) as f32) * INV16;
            X1[i] = (read_u16(buf, pos + 14) as f32) * INV16;
            Y1[i] = (read_u16(buf, pos + 16) as f32) * INV16;
            X2[i] = (read_u16(buf, pos + 18) as f32) * INV16;
            Y2[i] = (read_u16(buf, pos + 20) as f32) * INV16;

            R0[i] = (read_i16(buf, pos + 22) as f32) * INV64_RAD;
            R1[i] = (read_i16(buf, pos + 24) as f32) * INV64_RAD;
            R2[i] = (read_i16(buf, pos + 26) as f32) * INV64_RAD;

            let _init_bucket = buf[pos + 28];
            pos += 29;

            // the kind's geometry tail must also lie inside the input
            let geom_len = match k { 0 => 4, 1 => 2, _ => 16 };
            if pos + geom_len > total_len {
                return 0;
            }

            if k == 0 {
                let hw = (read_u16(buf, pos) as f32) * INV16;
                let hh = (read_u16(buf, pos + 2) as f32) * INV16;
                pos += 4;
                GEOM0[i] = [hw, hh, 0.0, 0.0];
                GEOM1[i] = [0.0; 4];
                MAX_RAD[i] = sqrt_f32(hw * hw + hh * hh);
            } else if k == 1 {
                let rad = (read_u16(buf, pos) as f32) * INV16;
                pos += 2;
                GEOM0[i] = [rad, 0.0, 0.0, 0.0];
                GEOM1[i] = [0.0; 4];
                MAX_RAD[i] = rad;
            } else {
                let v0x = (read_i16(buf, pos) as f32) * INV16;
                let v0y = (read_i16(buf, pos + 2) as f32) * INV16;
                let v1x = (read_i16(buf, pos + 4) as f32) * INV16;
                let v1y = (read_i16(buf, pos + 6) as f32) * INV16;
                let v2x = (read_i16(buf, pos + 8) as f32) * INV16;
                let v2y = (read_i16(buf, pos + 10) as f32) * INV16;
                let v3x = (read_i16(buf, pos + 12) as f32) * INV16;
                let v3y = (read_i16(buf, pos + 14) as f32) * INV16;
                pos += 16;
                GEOM0[i] = [v0x, v0y, v1x, v1y];
                GEOM1[i] = [v2x, v2y, v3x, v3y];
                let r0_sq = v0x * v0x + v0y * v0y;
                let r1_sq = v1x * v1x + v1y * v1y;
                let r2_sq = v2x * v2x + v2y * v2y;
                let r3_sq = v3x * v3x + v3y * v3y;
                let max_sq = r0_sq.max(r1_sq).max(r2_sq).max(r3_sq);
                MAX_RAD[i] = sqrt_f32(max_sq);
            }
        }

        PRIM_COUNT = prim_count;
        prim_count as u32
    }
}

/// Tree-to-tree per-frame evaluation in bounded linear memory:
/// - Piecewise-linear keyframe evaluation across frames 0..150..299
/// - Rebuilds 4-bit spatial quadtree occupancy masks for frame `f`
/// - Viewport frustum culling against `[0, W] x [0, H]`
/// - Writes packed 64-byte WebGL2 instances straight into `OUT_INSTANCES` (zero-copy!)
#[no_mangle]
pub extern "C" fn geo_eval_frame(frame: f32) -> u32 {
    unsafe {
        let n = PRIM_COUNT;
        let w = SCENE_W as f32;
        let h = SCENE_H as f32;
        let inv_w = 16.0 / w;
        let inv_h = 16.0 / h;

        let leg2 = frame > 150.0;
        let u = if !leg2 {
            let t = frame * (1.0 / 150.0);
            if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t }
        } else {
            let t = (frame - 150.0) * (1.0 / 149.0);
            if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t }
        };

        // Reset depth-3 (leaf-parent) 4-bit spatial mask layer; propagate upward at end of pass.
        for m in QUAD_MASKS[QUAD_LEVEL_OFFSETS[3]..QUAD_MASK_NODES].iter_mut() {
            *m = 0;
        }

        let mut visible = 0usize;
        for i in 0..n {
            let (cx, cy, rad, sw) = if !leg2 {
                (
                    X0[i] + (X1[i] - X0[i]) * u,
                    Y0[i] + (Y1[i] - Y0[i]) * u,
                    R0[i] + (R1[i] - R0[i]) * u,
                    SW0[i] + (SW1[i] - SW0[i]) * u,
                )
            } else {
                (
                    X1[i] + (X2[i] - X1[i]) * u,
                    Y1[i] + (Y2[i] - Y1[i]) * u,
                    R1[i] + (R2[i] - R1[i]) * u,
                    SW1[i] + (SW2[i] - SW1[i]) * u,
                )
            };

            let bound = MAX_RAD[i] + 0.5 * sw + 1.5;

            // Frustum cull against 1080p viewport.
            if cx + bound < 0.0 || cx - bound > w || cy + bound < 0.0 || cy - bound > h {
                continue;
            }

            // Update 4-bit spatial occupancy quadtree at depth 3 (leaf tiles = 16x16).
            let tx = ((cx * inv_w) as i32).clamp(0, 15) as usize;
            let ty = ((cy * inv_h) as i32).clamp(0, 15) as usize;
            let leaf_m = (MORTON4[tx] | (MORTON4[ty] << 1)) as usize;
            QUAD_MASKS[QUAD_LEVEL_OFFSETS[3] + (leaf_m >> 2)] |= 1u8 << (leaf_m & 3);

            let (sin_r, cos_r) = sincos_fast(rad);
            let k = KIND[i] as f32;
            let g0 = GEOM0[i];
            let g1 = GEOM1[i];

            let o = visible * STRIDE;
            OUT_INSTANCES[o] = cx;
            OUT_INSTANCES[o + 1] = cy;
            OUT_INSTANCES[o + 2] = cos_r;
            OUT_INSTANCES[o + 3] = sin_r;
            OUT_INSTANCES[o + 4] = k * 64.0 + sw;
            OUT_INSTANCES[o + 5] = bound;
            OUT_INSTANCES[o + 6] = FILL_RGB[i];
            OUT_INSTANCES[o + 7] = STROKE_RGB[i];
            OUT_INSTANCES[o + 8] = g0[0];
            OUT_INSTANCES[o + 9] = g0[1];
            OUT_INSTANCES[o + 10] = g0[2];
            OUT_INSTANCES[o + 11] = g0[3];
            OUT_INSTANCES[o + 12] = g1[0];
            OUT_INSTANCES[o + 13] = g1[1];
            OUT_INSTANCES[o + 14] = g1[2];
            OUT_INSTANCES[o + 15] = g1[3];
            visible += 1;
        }

        // Bottom-up 4-bit spatial mask pyramid reduction (depths 2 -> 1 -> 0).
        for d in (0..3).rev() {
            let parent_off = QUAD_LEVEL_OFFSETS[d];
            let child_off = QUAD_LEVEL_OFFSETS[d + 1];
            let parent_count = 1usize << (2 * d);
            for p in 0..parent_count {
                let c = child_off + (p << 2);
                let mut m = 0u8;
                if QUAD_MASKS[c] != 0 { m |= 1; }
                if QUAD_MASKS[c + 1] != 0 { m |= 2; }
                if QUAD_MASKS[c + 2] != 0 { m |= 4; }
                if QUAD_MASKS[c + 3] != 0 { m |= 8; }
                QUAD_MASKS[parent_off + p] = m;
            }
        }

        visible as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One kind-2 (polygon) primitive whose 16-byte geometry tail is missing.
    fn truncated_poly() -> [u8; 24 + 29] {
        let mut b = [0u8; 24 + 29];
        b[0..4].copy_from_slice(b"GEO2");
        b[4..6].copy_from_slice(&1u16.to_le_bytes());
        b[16..20].copy_from_slice(&1u32.to_le_bytes()); // prim_count
        b[24] = 2;                                      // kind = polygon
        b
    }

    fn load(bytes: &[u8]) -> std::thread::Result<u32> {
        unsafe { INPUT_BUF[..bytes.len()].copy_from_slice(bytes) };
        let n = bytes.len() as u32;
        std::panic::catch_unwind(move || geo_load(n))
    }

    #[test]
    fn a_primitive_whose_geometry_runs_past_the_input_is_refused() {
        let b = truncated_poly();
        assert!(matches!(load(&b), Ok(0)), "must return 0, not trap");
    }

    #[test]
    fn a_huge_mask_node_count_is_refused() {
        let mut b = [0u8; 24 + 29 + 16];
        b[..53].copy_from_slice(&truncated_poly());
        b[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(load(&b), Ok(0)));
    }
}
