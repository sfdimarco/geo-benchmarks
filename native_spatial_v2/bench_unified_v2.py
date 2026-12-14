#!/usr/bin/env python3
"""
Standalone Native-to-Native Rust Benchmark Orchestrator (`native_spatial_v2`).

Runs all isolated native Rust release binaries back-to-back pinned to physical CPU Core 0
against deterministic `data/world_v1.{geo,bin}` (generated via `gen_world_v1.py`):
  - geo_native_v2      (L2-resident decoupled 64-byte u16-ID LeafBlock Morton quadtree)
  - rstar_native_v2    (native Rust rstar 0.14.0 R*-Tree)
  - rusqlite_native_v2 (native Rust/C rusqlite 0.44.0 bundled SQLite rtree_i32)
  - (optional) geo_native_v1 via `--v1-bin <path>` for side-by-side v1 vs v2 regression checks

Enforces the bit-for-bit Parity Gate:
  - total_matches == 1,314,052
  - checksum_u64  == 9208689972359191885 (0x7FCBD6BD792BDD4D)
  - heap_allocs_measured == 0 for geo_native_v2

Writes `unified_results_v2.csv` and prints a Markdown summary table.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import psutil

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"
CSV_PATH = SUITE_DIR / "unified_results_v2.csv"
RAW_JSON_PATH = SUITE_DIR / "unified_raw_telemetry_v2.json"

EXE_SUFFIX = ".exe" if os.name == "nt" else ""
GEO_V2_EXE = SUITE_DIR / "geo_native_v2" / "target" / "release" / f"geo_native_v2{EXE_SUFFIX}"
RSTAR_V2_EXE = SUITE_DIR / "rstar_native_v2" / "target" / "release" / f"rstar_native_v2{EXE_SUFFIX}"
RUSQLITE_V2_EXE = SUITE_DIR / "rusqlite_native_v2" / "target" / "release" / f"rusqlite_native_v2{EXE_SUFFIX}"

EXPECTED_TOTAL_MATCHES = 1314052
EXPECTED_CHECKSUM_U64 = 0x7FCBD6BD792BDD4D  # 9208689972359191885
EXPECTED_STEPS = 1000

CSV_COLUMNS = [
    "engine",
    "file_bytes",
    "cold_load_ms",
    "mean_ns_step",
    "p50_ns_step",
    "p99_ns_step",
    "p999_ns_step",
    "max_ns_step",
    "peak_rss_mb",
    "total_matches",
    "checksum_u64",
]

SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def ensure_datasets() -> None:
    if (DATA_DIR / "world_v1.geo").is_file() and (DATA_DIR / "world_v1.bin").is_file():
        return
    print("Generating deterministic data/world_v1.* via gen_world_v1.py...", flush=True)
    subprocess.run([sys.executable, str(SUITE_DIR / "gen_world_v1.py")], check=True)


def ensure_binaries_built() -> None:
    crates = [
        (GEO_V2_EXE, SUITE_DIR / "geo_native_v2" / "Cargo.toml", {}),
        (RSTAR_V2_EXE, SUITE_DIR / "rstar_native_v2" / "Cargo.toml", {}),
        (
            RUSQLITE_V2_EXE,
            SUITE_DIR / "rusqlite_native_v2" / "Cargo.toml",
            {"LIBSQLITE3_FLAGS": "-DSQLITE_ENABLE_RTREE"},
        ),
    ]
    for exe, manifest, extra_env in crates:
        if exe.is_file():
            continue
        print(f"Building {manifest.parent.name} with RUSTFLAGS='-C target-cpu=native'...", flush=True)
        env = os.environ.copy()
        env["RUSTFLAGS"] = "-C target-cpu=native"
        env.update(extra_env)
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(manifest)],
            env=env,
            check=True,
        )


def run_contender(label: str, exe: Path, data_file: Path) -> dict:
    env = os.environ.copy()
    env.update(SINGLE_THREAD_ENV)
    cmd = [str(exe), str(data_file)]
    print(f"[RUN] {label:<18} -> {exe.name} {data_file.name}", flush=True)

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        psutil.Process(proc.pid).cpu_affinity([0])
    except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
        pass

    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Contender {label} exited with code {proc.returncode}.\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )

    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Contender {label} produced no JSON output.\nSTDERR:\n{stderr}")
    rec = json.loads(lines[-1])
    rec["engine"] = label
    return rec


def enforce_parity_gate(results: list[dict]) -> None:
    diffs: list[str] = []
    for rec in results:
        eng = rec["engine"]
        steps = int(rec["measured_steps"])
        chk = int(rec["checksum_u64"])
        matches = int(rec["total_matches"])
        if steps != EXPECTED_STEPS or matches != EXPECTED_TOTAL_MATCHES or chk != EXPECTED_CHECKSUM_U64:
            diffs.append(
                f"  - {eng}:\n"
                f"      steps        : {steps} (expected {EXPECTED_STEPS})\n"
                f"      total_matches: {matches} (expected {EXPECTED_TOTAL_MATCHES}, delta={matches - EXPECTED_TOTAL_MATCHES:+d})\n"
                f"      checksum_u64 : 0x{chk:016X} ({chk}) vs expected 0x{EXPECTED_CHECKSUM_U64:016X} ({EXPECTED_CHECKSUM_U64})"
            )
        if eng in ("geo_native_v1", "geo_native_v2"):
            allocs = int(rec.get("heap_allocs_measured", -1))
            if allocs != 0:
                diffs.append(f"  - {eng}: heap_allocs_measured={allocs} (expected 0)")

    if diffs:
        print("PARITY GATE FAILED:\n" + "\n".join(diffs), file=sys.stderr, flush=True)
        sys.exit(2)

    print(
        f"\n[PARITY GATE PASSED] All {len(results)} native Rust binaries matched BIT-FOR-BIT!\n"
        f"  total_matches = {EXPECTED_TOTAL_MATCHES:,}\n"
        f"  checksum_u64  = {EXPECTED_CHECKSUM_U64} (0x{EXPECTED_CHECKSUM_U64:016X})",
        flush=True,
    )


def summarize_record(rec: dict) -> dict[str, object]:
    arr = np.asarray(rec["step_ns"], dtype=np.float64)
    return {
        "engine": rec["engine"],
        "file_bytes": int(rec["file_bytes"]),
        "cold_load_ms": f"{float(rec['cold_load_ms']):.3f}",
        "mean_ns_step": f"{float(np.mean(arr)):.1f}",
        "p50_ns_step": f"{float(np.percentile(arr, 50.0)):.1f}",
        "p99_ns_step": f"{float(np.percentile(arr, 99.0)):.1f}",
        "p999_ns_step": f"{float(np.percentile(arr, 99.9)):.1f}",
        "max_ns_step": f"{float(np.max(arr)):.1f}",
        "peak_rss_mb": f"{float(rec['peak_rss_bytes']) / (1024.0 * 1024.0):.3f}",
        "total_matches": int(rec["total_matches"]),
        "checksum_u64": int(rec["checksum_u64"]),
    }


def print_markdown_table(rows: list[dict[str, object]]) -> None:
    print("\n### `unified_results_v2.csv`\n")
    print("| " + " | ".join(CSV_COLUMNS) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(CSV_COLUMNS) - 1)) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in CSV_COLUMNS) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run native_spatial_v2 Rust benchmark suite.")
    parser.add_argument("--v1-bin", type=Path, default=None, help="Optional path to geo_native_v1 binary.")
    args = parser.parse_args()

    ensure_datasets()
    ensure_binaries_built()

    plan: list[tuple[str, Path, Path]] = []
    if args.v1_bin is not None:
        plan.append(("geo_native_v1", args.v1_bin, DATA_DIR / "world_v1.geo"))
    plan.extend(
        [
            ("geo_native_v2", GEO_V2_EXE, DATA_DIR / "world_v1.geo"),
            ("rstar_native_v2", RSTAR_V2_EXE, DATA_DIR / "world_v1.bin"),
            ("rusqlite_native_v2", RUSQLITE_V2_EXE, DATA_DIR / "world_v1.bin"),
        ]
    )

    raw_results: list[dict] = []
    for label, exe, data_file in plan:
        rec = run_contender(label, exe, data_file)
        arr = np.asarray(rec["step_ns"], dtype=np.float64)
        extra_bits = []
        if "heap_allocs_measured" in rec:
            extra_bits.append(f"heap_allocs={rec['heap_allocs_measured']}")
        if "arena_block_bytes" in rec:
            extra_bits.append(f"blocks={rec['live_blocks']} ({rec['arena_block_bytes']/1024:.1f} KiB)")
        if "sqlite_version" in rec:
            extra_bits.append(f"sqlite={rec['sqlite_version']}")
        extra_str = (" | " + " | ".join(extra_bits)) if extra_bits else ""
        print(
            f"      done: cold={rec['cold_load_ms']:.3f} ms | "
            f"mean={arr.mean():,.1f} ns | p50={np.percentile(arr, 50):,.1f} ns | "
            f"p99={np.percentile(arr, 99):,.1f} ns | rss={rec['peak_rss_bytes'] / (1024*1024):.3f} MiB | "
            f"matches={rec['total_matches']:,} | chk=0x{int(rec['checksum_u64']):016X}{extra_str}",
            flush=True,
        )
        raw_results.append(rec)

    enforce_parity_gate(raw_results)

    summary_rows = [summarize_record(r) for r in raw_results]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    with RAW_JSON_PATH.open("w", encoding="utf-8") as fh:
        json.dump(raw_results, fh, indent=2)

    print_markdown_table(summary_rows)
    print(f"\nWrote CSV: {CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
