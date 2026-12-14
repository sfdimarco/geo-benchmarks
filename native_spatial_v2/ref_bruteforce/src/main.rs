// NEW CODE: Independent zero-index brute-force linear scan reference for native_spatial_v2.
// Computes ground-truth total_matches and checksum_u64 directly from world_v1.bin without any spatial index.

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::Path;

const WORLD_SIZE: u32 = 4096;
const WORLD_MAX: i32 = (WORLD_SIZE - 1) as i32;
const N_ENTITIES: usize = 65536;
const MOVE_COUNT: usize = 6553;
const VIEWPORT_SIZE: u32 = 512;
const VIEWPORT_MOD: u32 = WORLD_SIZE - VIEWPORT_SIZE; // 3584
const WARMUP_STEPS: usize = 100;
const MEASURED_STEPS: usize = 1000;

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

fn step_bruteforce(coords: &mut [(u32, u32); N_ENTITIES], t: u32) -> (u64, u64) {
    let base = (t as usize).wrapping_mul(MOVE_COUNT);
    for k in 0..MOVE_COUNT {
        let idx = (base + k) & 0xFFFF;
        let (ox, oy) = coords[idx];
        let h1 = xorshift32((idx as u32) ^ t);
        let dx = (h1 % 7) as i32 - 3;
        let h2 = xorshift32(h1);
        let dy = (h2 % 7) as i32 - 3;
        let nx = (ox as i32 + dx).clamp(0, WORLD_MAX) as u32;
        let ny = (oy as i32 + dy).clamp(0, WORLD_MAX) as u32;
        coords[idx] = (nx, ny);
    }

    let vx0 = (t * 37) % VIEWPORT_MOD;
    let vy0 = (t * 53) % VIEWPORT_MOD;
    let vx1 = vx0 + VIEWPORT_SIZE;
    let vy1 = vy0 + VIEWPORT_SIZE;

    let mut step_hash = 0u64;
    let mut match_count = 0u64;
    for (id, &(x, y)) in coords.iter().enumerate() {
        if x >= vx0 && x <= vx1 && y >= vy0 && y <= vy1 {
            step_hash = step_hash.wrapping_add(splitmix64(pack_entity(id as u32, x, y)));
            match_count += 1;
        }
    }
    (step_hash, match_count)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let bin_path = if args.len() > 1 {
        Path::new(&args[1]).to_path_buf()
    } else {
        Path::new("data/world_v1.bin").to_path_buf()
    };

    let raw = fs::read(&bin_path).expect("read world_v1.bin");
    assert_eq!(raw.len(), N_ENTITIES * 8, "unexpected world_v1.bin length");

    let mut coords = Box::new([(0u32, 0u32); N_ENTITIES]);
    for chunk in raw.chunks_exact(8) {
        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let x = u16::from_le_bytes([chunk[4], chunk[5]]) as u32;
        let y = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
        coords[id] = (x, y);
    }

    let mut warmup_sink = 0u64;
    for t in 0..WARMUP_STEPS {
        let (sh, mc) = step_bruteforce(&mut coords, t as u32);
        warmup_sink = warmup_sink.wrapping_add(sh ^ mc);
    }
    black_box(warmup_sink);

    let mut final_checksum = 0u64;
    let mut total_matches = 0u64;
    for idx in 0..MEASURED_STEPS {
        let t = (WARMUP_STEPS + idx) as u32;
        let (step_hash, match_count) = step_bruteforce(&mut coords, t);
        final_checksum = splitmix64(
            final_checksum
                .wrapping_add(step_hash)
                .wrapping_add(match_count.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (t as u64),
        );
        total_matches += match_count;
    }

    println!(
        "{{\"engine\":\"ref_bruteforce\",\"measured_steps\":{},\"total_matches\":{},\"checksum_u64\":{}}}",
        MEASURED_STEPS, total_matches, final_checksum
    );
}
