use std::env;
#[cfg(windows)] use std::ffi::c_void;
use std::fs;
use std::hint::black_box;
#[cfg(windows)] use std::mem::size_of;
use std::path::Path;
use std::time::Instant;

use rusqlite::Connection;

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

const WORLD_SIZE: u32 = 4096;
const WORLD_MAX: i32 = (WORLD_SIZE - 1) as i32;
const N_ENTITIES: usize = 65536;
const MOVE_COUNT: usize = 6553;
const VIEWPORT_SIZE: u32 = 512;
const VIEWPORT_MOD: u32 = WORLD_SIZE - VIEWPORT_SIZE; // 3584
const WARMUP_STEPS: usize = 100;
const MEASURED_STEPS: usize = 1000;

const SQL_REPLACE: &str =
    "INSERT OR REPLACE INTO idx(id, minX, maxX, minY, maxY) VALUES (?1, ?2, ?2, ?3, ?3);";
const SQL_QUERY: &str =
    "SELECT id, minX, minY FROM idx WHERE maxX >= ?1 AND minX <= ?2 AND maxY >= ?3 AND minY <= ?4;";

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

fn load_world_sqlite(path: &Path) -> Result<(Connection, Box<[u32; N_ENTITIES]>, u64), String> {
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

    let conn = Connection::open_in_memory().map_err(|e| format!("sqlite open failed: {e}"))?;
    conn.execute_batch(
        "PRAGMA synchronous = OFF;
         PRAGMA journal_mode = MEMORY;
         PRAGMA temp_store = MEMORY;
         PRAGMA cache_size = -50000;
         PRAGMA locking_mode = EXCLUSIVE;
         CREATE VIRTUAL TABLE idx USING rtree_i32(id, minX, maxX, minY, maxY);",
    )
    .map_err(|e| format!("sqlite init failed: {e}"))?;

    let mut coords = Box::new([0u32; N_ENTITIES]);

    conn.execute_batch("BEGIN;")
        .map_err(|e| format!("BEGIN failed: {e}"))?;
    {
        let mut stmt = conn
            .prepare_cached("INSERT INTO idx(id, minX, maxX, minY, maxY) VALUES (?1, ?2, ?2, ?3, ?3);")
            .map_err(|e| format!("prepare insert failed: {e}"))?;
        for chunk in raw.chunks_exact(8) {
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let x = u16::from_le_bytes([chunk[4], chunk[5]]) as u32;
            let y = u16::from_le_bytes([chunk[6], chunk[7]]) as u32;
            coords[id as usize] = (y << 16) | x;
            stmt.execute([id as i64, x as i64, y as i64])
                .map_err(|e| format!("insert failed: {e}"))?;
        }
    }
    conn.execute_batch("COMMIT;")
        .map_err(|e| format!("COMMIT failed: {e}"))?;

    Ok((conn, coords, file_bytes))
}

#[inline]
fn run_step(conn: &Connection, coords: &mut [u32; N_ENTITIES], t: u32) -> (u64, u64) {
    conn.execute_batch("BEGIN;").expect("BEGIN");
    {
        let mut stmt = conn.prepare_cached(SQL_REPLACE).expect("prepare_cached replace");
        let base = (t as usize).wrapping_mul(MOVE_COUNT);
        for k in 0..MOVE_COUNT {
            let idx = (base + k) & 0xFFFF;
            let id = idx as u32;

            let old_xy = coords[idx];
            let ox = (old_xy & 0xFFFF) as i32;
            let oy = (old_xy >> 16) as i32;

            let h1 = xorshift32(id ^ t);
            let dx = (h1 % 7) as i32 - 3;
            let h2 = xorshift32(h1);
            let dy = (h2 % 7) as i32 - 3;

            let nx = (ox + dx).clamp(0, WORLD_MAX);
            let ny = (oy + dy).clamp(0, WORLD_MAX);

            if nx == ox && ny == oy {
                continue;
            }

            coords[idx] = ((ny as u32) << 16) | (nx as u32);
            stmt.execute([id as i64, nx as i64, ny as i64])
                .expect("replace row");
        }
    }
    conn.execute_batch("COMMIT;").expect("COMMIT");

    let vx0 = ((t * 37) % VIEWPORT_MOD) as i64;
    let vy0 = ((t * 53) % VIEWPORT_MOD) as i64;
    let vx1 = vx0 + VIEWPORT_SIZE as i64;
    let vy1 = vy0 + VIEWPORT_SIZE as i64;

    let mut qstmt = conn.prepare_cached(SQL_QUERY).expect("prepare_cached query");
    let mut rows = qstmt.query([vx0, vx1, vy0, vy1]).expect("query viewport");

    let mut step_hash = 0u64;
    let mut match_count = 0u64;
    while let Some(row) = rows.next().expect("row next") {
        let id: i64 = row.get_unwrap(0);
        let x: i64 = row.get_unwrap(1);
        let y: i64 = row.get_unwrap(2);
        step_hash =
            step_hash.wrapping_add(splitmix64(pack_entity(id as u32, x as u32, y as u32)));
        match_count += 1;
    }
    (step_hash, match_count)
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
    let (conn, mut coords, file_bytes) =
        load_world_sqlite(&bin_path).expect("load world_v1.bin into rusqlite");
    let cold_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    let mut step_ns = vec![0u64; MEASURED_STEPS];

    // Warmup: t = 0 .. WARMUP_STEPS
    let mut warmup_sink = 0u64;
    for t in 0..WARMUP_STEPS {
        let (sh, mc) = run_step(&conn, &mut coords, t as u32);
        warmup_sink = warmup_sink.wrapping_add(sh ^ mc);
    }
    black_box(warmup_sink);

    let mut final_checksum = 0u64;
    let mut total_matches = 0u64;

    for idx in 0..MEASURED_STEPS {
        let t = (WARMUP_STEPS + idx) as u32;
        let step_start = Instant::now();

        let (step_hash, match_count) = run_step(&conn, &mut coords, t);

        final_checksum = splitmix64(
            final_checksum
                .wrapping_add(step_hash)
                .wrapping_add(match_count.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (t as u64),
        );
        total_matches += match_count;

        step_ns[idx] = step_start.elapsed().as_nanos() as u64;
    }

    let peak_rss_bytes = get_peak_rss_bytes().expect("GetProcessMemoryInfo");
    let sqlite_ver = rusqlite::version();

    let mut out = String::with_capacity(MEASURED_STEPS * 12 + 512);
    use std::fmt::Write;
    write!(
        &mut out,
        "{{\"engine\":\"rusqlite_native_v2\",\"file_bytes\":{},\"cold_load_ms\":{:.6},\"peak_rss_bytes\":{},\"total_matches\":{},\"checksum_u64\":{},\"measured_steps\":{},\"sqlite_version\":\"{}\",\"step_ns\":[",
        file_bytes,
        cold_load_ms,
        peak_rss_bytes,
        total_matches,
        final_checksum,
        MEASURED_STEPS,
        sqlite_ver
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
