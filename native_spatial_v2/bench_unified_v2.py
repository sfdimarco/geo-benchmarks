#!/usr/bin/env python3
"""
Standalone Native-to-Native Rust Benchmark Orchestrator (`native_spatial_v2`).

Prerequisites satisfied (NEW CODE updates clearly marked):
  1. Repeated runs: defaults to --trials 5 with shuffled contender order per trial; reports min/median/max.
  2. Raw telemetry committed as gzip-compressed JSON (`unified_raw_telemetry_v2.json.gz`).
  3. Independent brute-force parity reference (`ref_bruteforce`) computes ground-truth matches & checksum.
  4. Plain 32x32 uniform-grid baseline (`grid_native_v2`) included alongside Geo, rstar, and rusqlite.
  5. Cross-platform Windows + Linux builds.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
import numpy as np
import psutil

SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"
CSV_PATH = SUITE_DIR / "unified_results_v2.csv"
RAW_JSON_GZ_PATH = SUITE_DIR / "unified_raw_telemetry_v2.json.gz"

EXE_SUFFIX = ".exe" if os.name == "nt" else ""
REF_EXE = SUITE_DIR / "ref_bruteforce" / "target" / "release" / f"ref_bruteforce{EXE_SUFFIX}"
GEO_V2_EXE = SUITE_DIR / "geo_native_v2" / "target" / "release" / f"geo_native_v2{EXE_SUFFIX}"
GRID_V2_EXE = SUITE_DIR / "grid_native_v2" / "target" / "release" / f"grid_native_v2{EXE_SUFFIX}"
RSTAR_V2_EXE = SUITE_DIR / "rstar_native_v2" / "target" / "release" / f"rstar_native_v2{EXE_SUFFIX}"
RUSQLITE_V2_EXE = SUITE_DIR / "rusqlite_native_v2" / "target" / "release" / f"rusqlite_native_v2{EXE_SUFFIX}"

EXPECTED_STEPS = 1000
BASE_SEED = 0x6E057A7E

CSV_COLUMNS = [
    "engine",
    "trials",
    "file_bytes",
    "cold_load_ms_min",
    "cold_load_ms_median",
    "cold_load_ms_max",
    "mean_ns_min",
    "mean_ns_median",
    "mean_ns_max",
    "p50_ns_min",
    "p50_ns_median",
    "p50_ns_max",
    "p99_ns_min",
    "p99_ns_median",
    "p99_ns_max",
    "peak_rss_mb_median",
    "heap_allocs_measured",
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


def ensure_binaries_built(force_rebuild: bool = False) -> None:
    crates = [
        (REF_EXE, SUITE_DIR / "ref_bruteforce" / "Cargo.toml", {}),
        (GEO_V2_EXE, SUITE_DIR / "geo_native_v2" / "Cargo.toml", {}),
        (GRID_V2_EXE, SUITE_DIR / "grid_native_v2" / "Cargo.toml", {}),
        (RSTAR_V2_EXE, SUITE_DIR / "rstar_native_v2" / "Cargo.toml", {}),
        (
            RUSQLITE_V2_EXE,
            SUITE_DIR / "rusqlite_native_v2" / "Cargo.toml",
            {"LIBSQLITE3_FLAGS": "-DSQLITE_ENABLE_RTREE"},
        ),
    ]
    for exe, manifest, extra_env in crates:
        if exe.is_file() and not force_rebuild:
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


def enforce_parity_gate(
    results: list[dict], expected_matches: int, expected_checksum: int
) -> None:
    diffs: list[str] = []
    for rec in results:
        eng = rec["engine"]
        trial = rec.get("trial", 0)
        steps = int(rec["measured_steps"])
        chk = int(rec["checksum_u64"])
        matches = int(rec["total_matches"])
        if steps != EXPECTED_STEPS or matches != expected_matches or chk != expected_checksum:
            diffs.append(
                f"  - {eng} (trial {trial}):\n"
                f"      steps        : {steps} (expected {EXPECTED_STEPS})\n"
                f"      total_matches: {matches} (expected {expected_matches}, delta={matches - expected_matches:+d})\n"
                f"      checksum_u64 : 0x{chk:016X} ({chk}) vs ref 0x{expected_checksum:016X} ({expected_checksum})"
            )
        if eng in ("geo_native_v1", "geo_native_v2", "grid_native_v2"):
            allocs = int(rec.get("heap_allocs_measured", -1))
            if allocs != 0:
                diffs.append(f"  - {eng} (trial {trial}): heap_allocs_measured={allocs} (expected 0)")

    if diffs:
        print("PARITY GATE FAILED:\n" + "\n".join(diffs), file=sys.stderr, flush=True)
        sys.exit(2)

    print(
        f"\n[PARITY GATE PASSED] All {len(results)} trial runs matched independent ref_bruteforce BIT-FOR-BIT!\n"
        f"  total_matches = {expected_matches:,}\n"
        f"  checksum_u64  = {expected_checksum} (0x{expected_checksum:016X})",
        flush=True,
    )


def summarize_engine(engine: str, recs: list[dict]) -> dict[str, object]:
    cold = [float(r["cold_load_ms"]) for r in recs]
    means = [float(np.mean(np.asarray(r["step_ns"], dtype=np.float64))) for r in recs]
    p50s = [float(np.percentile(np.asarray(r["step_ns"], dtype=np.float64), 50.0)) for r in recs]
    p99s = [float(np.percentile(np.asarray(r["step_ns"], dtype=np.float64), 99.0)) for r in recs]
    rss_mb = [float(r["peak_rss_bytes"]) / (1024.0 * 1024.0) for r in recs]
    allocs = max(int(r.get("heap_allocs_measured", -1)) for r in recs)

    return {
        "engine": engine,
        "trials": len(recs),
        "file_bytes": int(recs[0]["file_bytes"]),
        "cold_load_ms_min": f"{min(cold):.3f}",
        "cold_load_ms_median": f"{float(np.median(cold)):.3f}",
        "cold_load_ms_max": f"{max(cold):.3f}",
        "mean_ns_min": f"{min(means):.1f}",
        "mean_ns_median": f"{float(np.median(means)):.1f}",
        "mean_ns_max": f"{max(means):.1f}",
        "p50_ns_min": f"{min(p50s):.1f}",
        "p50_ns_median": f"{float(np.median(p50s)):.1f}",
        "p50_ns_max": f"{max(p50s):.1f}",
        "p99_ns_min": f"{min(p99s):.1f}",
        "p99_ns_median": f"{float(np.median(p99s)):.1f}",
        "p99_ns_max": f"{max(p99s):.1f}",
        "peak_rss_mb_median": f"{float(np.median(rss_mb)):.3f}",
        "heap_allocs_measured": allocs if allocs >= 0 else "n/a",
        "total_matches": int(recs[0]["total_matches"]),
        "checksum_u64": int(recs[0]["checksum_u64"]),
    }


def print_markdown_table(rows: list[dict[str, object]]) -> None:
    print("\n### `unified_results_v2.csv`\n")
    print("| " + " | ".join(CSV_COLUMNS) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(CSV_COLUMNS) - 1)) + "|")
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in CSV_COLUMNS) + " |")


def capture_host_info() -> dict[str, str]:
    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "rustc": rustc_ver,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run native_spatial_v2 Rust benchmark suite.")
    parser.add_argument("--trials", type=int, default=5, help="Number of repeated trials (default: 5).")
    parser.add_argument("--v1-bin", type=Path, default=None, help="Optional path to geo_native_v1 binary.")
    parser.add_argument("--rebuild", action="store_true", help="Force cargo rebuild of all crates.")
    args = parser.parse_args()

    if args.trials < 1:
        raise ValueError("--trials must be >= 1")

    ensure_datasets()
    ensure_binaries_built(force_rebuild=args.rebuild)

    # NEW CODE: Independent brute-force ground-truth parity reference.
    ref_rec = run_contender("ref_bruteforce", REF_EXE, DATA_DIR / "world_v1.bin")
    expected_matches = int(ref_rec["total_matches"])
    expected_checksum = int(ref_rec["checksum_u64"])
    print(
        f"[REF] ref_bruteforce -> total_matches={expected_matches:,}, "
        f"checksum_u64=0x{expected_checksum:016X}",
        flush=True,
    )

    plan: list[tuple[str, Path, Path]] = []
    if args.v1_bin is not None:
        plan.append(("geo_native_v1", args.v1_bin, DATA_DIR / "world_v1.geo"))
    plan.extend(
        [
            ("geo_native_v2", GEO_V2_EXE, DATA_DIR / "world_v1.geo"),
            ("grid_native_v2", GRID_V2_EXE, DATA_DIR / "world_v1.bin"),
            ("rstar_native_v2", RSTAR_V2_EXE, DATA_DIR / "world_v1.bin"),
            ("rusqlite_native_v2", RUSQLITE_V2_EXE, DATA_DIR / "world_v1.bin"),
        ]
    )

    all_trial_records: list[dict] = []
    by_engine: dict[str, list[dict]] = {label: [] for label, _, _ in plan}

    for trial in range(args.trials):
        order = list(plan)
        random.Random(BASE_SEED + trial).shuffle(order)
        print(
            f"\n=== Trial {trial + 1}/{args.trials} (order: {[x[0] for x in order]}) ===",
            flush=True,
        )
        for label, exe, data_file in order:
            rec = run_contender(label, exe, data_file)
            rec["trial"] = trial
            arr = np.asarray(rec["step_ns"], dtype=np.float64)
            print(
                f"      done: cold={rec['cold_load_ms']:.3f} ms | "
                f"mean={arr.mean():,.1f} ns | p50={np.percentile(arr, 50):,.1f} ns | "
                f"p99={np.percentile(arr, 99):,.1f} ns | rss={rec['peak_rss_bytes'] / (1024*1024):.3f} MiB",
                flush=True,
            )
            all_trial_records.append(rec)
            by_engine[label].append(rec)

    enforce_parity_gate(all_trial_records, expected_matches, expected_checksum)

    summary_rows = [summarize_engine(label, by_engine[label]) for label, _, _ in plan]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    telemetry_payload = {
        "host": capture_host_info(),
        "trials": args.trials,
        "reference": ref_rec,
        "records": all_trial_records,
    }
    with gzip.open(RAW_JSON_GZ_PATH, "wt", encoding="utf-8") as fh:
        json.dump(telemetry_payload, fh)

    print_markdown_table(summary_rows)
    print(f"\nWrote CSV: {CSV_PATH}")
    print(f"Wrote raw telemetry: {RAW_JSON_GZ_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
