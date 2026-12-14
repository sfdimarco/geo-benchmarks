// NEW CODE: Plain row-major 32x32 uniform-grid baseline (no Morton order, no quadtree).
// Uses the exact same 128x128 tile size, workload, world_v1.bin input, zero-alloc guard,
// and splitmix64 parity checksum as native_spatial_v2 contenders.

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
#[cfg(windows)] use std::ffi::c_void;
use std::fs;
use std::hint::black_box;
#[cfg(windows)] use std::mem::size_of;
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
        System.dealloc(ptr, layout)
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

const WORLD_SIZE: u32 = 4096;
const WORLD_MAX: i32 = (WORLD_SIZE - 1) as i32;
const N_ENTITIES: usize = 65536;
const MOVE_COUNT: usize = 6553;
const VIEWPORT_SIZE: u32 = 512;
const VIEWPORT_MOD: u32 = WORLD_SIZE - VIEWPORT_SIZE; // 3584
const WARMUP_STEPS: usize = 100;
const MEASURED_STEPS: usize = 1000;

// Plain 32x32 uniform grid (128x128 cells per tile, matching geo_native_v2 leaf tile size).
const TILE_SHIFT: u32 = 7;
const TILE_SIZE: u32 = 1 << TILE_SHIFT; // 128
const GRID_DIM: usize = 32;
const NUM_CELLS: usize = GRID_DIM * GRID_DIM; // 1,024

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

#[inline(always)]
fn cell_index(tx: u32, ty: u32) -> usize {
    ((ty as usize) * GRID_DIM) + (tx as usize)
}

struct UniformGrid {
    cells: Vec<Vec<u16>>,
    coords: Box<[u32; N_ENTITIES]>,
    // Packed (cell_idx << 16) | slot_idx for O(1) swap-remove on cross-tile moves.
    ent_loc: Box<[u32; N_ENTITIES]>,
}

impl UniformGrid {
    fn load_world_bin(path: &Path) -> Result<(Self, u64), String> {
        let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let file_bytes = raw.len() as u64;
        if raw.len() != N_ENTITIES * 8 {
            return Err(format!(
                "expected {} bytes in {}, got {}",
                N_ENTITIES * 8,
                path.display(),
                raw.len()
            ));
        }

        // Two-pass count + pre-reserve with generous headroom so no cell reallocates during measured steps.
        let mut counts = [0usize; NUM_CELLS];
        for chunk in raw.chunks_exact(8) {
            let x = u16::from_le_bytes([chunk[4], chunk[5]]) as u32;
            let y = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
            counts[cell_index(x >> TILE_SHIFT, y >> TILE_SHIFT)] += 1;
        }

        let mut cells: Vec<Vec<u16>> = counts
            .iter()
            .map(|&c| Vec::with_capacity(c + 512))
            .collect();
        let mut coords = Box::new([0u32; N_ENTITIES]);
        let mut ent_loc = Box::new([0u32; N_ENTITIES]);

        for chunk in raw.chunks_exact(8) {
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            let x = u16::from_le_bytes([chunk[4], chunk[5]]) as u32;
            let y = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
            let cidx = cell_index(x >> TILE_SHIFT, y >> TILE_SHIFT);
            let slot = cells[cidx].len();
            cells[cidx].push(id as u16);
            coords[id] = (y << 16) | x;
            ent_loc[id] = ((cidx as u32) << 16) | (slot as u32);
        }

        Ok((
            Self {
                cells,
                coords,
                ent_loc,
            },
            file_bytes,
        ))
    }

    #[inline]
    fn step_moves(&mut self, t: u32) {
        const TILE_CHANGE_MASK: u32 = !((TILE_SIZE - 1) | ((TILE_SIZE - 1) << 16));
        let base = (t as usize).wrapping_mul(MOVE_COUNT);
        for k in 0..MOVE_COUNT {
            let idx = (base + k) & 0xFFFF;
            let old_xy = self.coords[idx];
            let ox = (old_xy & 0xFFFF) as i32;
            let oy = (old_xy >> 16) as i32;

            let h1 = xorshift32((idx as u32) ^ t);
            let dx = (h1 % 7) as i32 - 3;
            let h2 = xorshift32(h1);
            let dy = (h2 % 7) as i32 - 3;

            let nx = (ox + dx).clamp(0, WORLD_MAX) as u32;
            let ny = (oy + dy).clamp(0, WORLD_MAX) as u32;
            let new_xy = (ny << 16) | nx;
            self.coords[idx] = new_xy;

            if ((old_xy ^ new_xy) & TILE_CHANGE_MASK) != 0 {
                let loc = self.ent_loc[idx];
                let old_cell = (loc >> 16) as usize;
                let old_slot = (loc & 0xFFFF) as usize;

                let cell_vec = &mut self.cells[old_cell];
                let last_id = cell_vec.pop().unwrap();
                if old_slot < cell_vec.len() {
                    cell_vec[old_slot] = last_id;
                    self.ent_loc[last_id as usize] = loc;
                }

                let new_cell = cell_index(nx >> TILE_SHIFT, ny >> TILE_SHIFT);
                let dst = &mut self.cells[new_cell];
                let new_slot = dst.len();
                dst.push(idx as u16);
                self.ent_loc[idx] = ((new_cell as u32) << 16) | (new_slot as u32);
            }
        }
    }

    #[inline]
    fn query_viewport(&self, vx0: u32, vy0: u32) -> (u64, u64) {
        let vx1 = vx0 + VIEWPORT_SIZE;
        let vy1 = vy0 + VIEWPORT_SIZE;
        let tx0 = (vx0 >> TILE_SHIFT) as usize;
        let tx1 = (vx1 >> TILE_SHIFT) as usize;
        let ty0 = (vy0 >> TILE_SHIFT) as usize;
        let ty1 = (vy1 >> TILE_SHIFT) as usize;

        let mut step_hash = 0u64;
        let mut match_count = 0u64;

        for ty in ty0..=ty1 {
            let cy0 = (ty as u32) << TILE_SHIFT;
            let y_inside = cy0 >= vy0 && (cy0 + TILE_SIZE - 1) <= vy1;
            let row_off = ty * GRID_DIM;
            for tx in tx0..=tx1 {
                let cx0 = (tx as u32) << TILE_SHIFT;
                let full_inside = y_inside && cx0 >= vx0 && (cx0 + TILE_SIZE - 1) <= vx1;
                let bucket = &self.cells[row_off + tx];
                if full_inside {
                    for &id_u16 in bucket {
                        let xy = self.coords[id_u16 as usize];
                        let x = xy & 0xFFFF;
                        let y = xy >> 16;
                        step_hash =
                            step_hash.wrapping_add(splitmix64(pack_entity(id_u16 as u32, x, y)));
                    }
                    match_count += bucket.len() as u64;
                } else {
                    for &id_u16 in bucket {
                        let xy = self.coords[id_u16 as usize];
                        let x = xy & 0xFFFF;
                        let y = xy >> 16;
                        if (x.wrapping_sub(vx0) <= VIEWPORT_SIZE)
                            & (y.wrapping_sub(vy0) <= VIEWPORT_SIZE)
                        {
                            step_hash = step_hash
                                .wrapping_add(splitmix64(pack_entity(id_u16 as u32, x, y)));
                            match_count += 1;
                        }
                    }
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
    let bin_path = if args.len() > 1 {
        Path::new(&args[1]).to_path_buf()
    } else {
        Path::new("data/world_v1.bin").to_path_buf()
    };

    let load_start = Instant::now();
    let (mut grid, file_bytes) = UniformGrid::load_world_bin(&bin_path).expect("load world_v1.bin");
    let cold_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    let mut step_ns = vec![0u64; MEASURED_STEPS];

    let mut warmup_sink = 0u64;
    for t in 0..WARMUP_STEPS {
        let tu = t as u32;
        grid.step_moves(tu);
        let vx0 = (tu * 37) % VIEWPORT_MOD;
        let vy0 = (tu * 53) % VIEWPORT_MOD;
        let (sh, mc) = grid.query_viewport(vx0, vy0);
        warmup_sink = warmup_sink.wrapping_add(sh ^ mc);
    }
    black_box(warmup_sink);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);

    let mut final_checksum = 0u64;
    let mut total_matches = 0u64;

    for idx in 0..MEASURED_STEPS {
        let t = (WARMUP_STEPS + idx) as u32;
        let step_start = Instant::now();

        grid.step_moves(t);
        let vx0 = (t * 37) % VIEWPORT_MOD;
        let vy0 = (t * 53) % VIEWPORT_MOD;
        let (step_hash, match_count) = grid.query_viewport(vx0, vy0);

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

    let peak_rss_bytes = get_peak_rss_bytes().expect("get_peak_rss_bytes");

    let mut out = String::with_capacity(MEASURED_STEPS * 10 + 512);
    use std::fmt::Write;
    write!(
        &mut out,
        "{{\"engine\":\"grid_native_v2\",\"file_bytes\":{},\"cold_load_ms\":{:.6},\"peak_rss_bytes\":{},\"total_matches\":{},\"checksum_u64\":{},\"measured_steps\":{},\"heap_allocs_measured\":{},\"step_ns\":[",
        file_bytes,
        cold_load_ms,
        peak_rss_bytes,
        total_matches,
        final_checksum,
        MEASURED_STEPS,
        heap_allocs_measured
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
