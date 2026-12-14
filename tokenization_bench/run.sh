#!/usr/bin/env bash
# NEW CODE: Single-command Linux runner for the Geo tokenization benchmark.
# Usage: bash tokenization_bench/run.sh [--trials 5] [--max-trajectories 1000] [--tau 8] [--min-depth 2]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="${REPO_ROOT}/tokenization_bench"
ADAPTER_DIR="${BENCH_DIR}/geo-pyramid-adapter"
RESULTS_DIR="${BENCH_DIR}/results"

mkdir -p "${RESULTS_DIR}"

echo "[1/5] Building geo-pyramid-adapter (cargo build --release --locked)..."
cargo build --release --locked --manifest-path "${ADAPTER_DIR}/Cargo.toml"

echo "[2/5] Running geo-pyramid-adapter unit tests (cargo test --locked)..."
cargo test --locked --manifest-path "${ADAPTER_DIR}/Cargo.toml"

echo "[3/5] Verifying src/verified.rs against native_spatial_v2/geo_native_v2/src/main.rs..."
python3 "${ADAPTER_DIR}/tools/verify.py" \
  "${REPO_ROOT}/native_spatial_v2/geo_native_v2/src/main.rs" \
  | tee "${RESULTS_DIR}/verify_adapter.txt"

echo "[4/5] Verifying Python environment and recording requirements.lock..."
if [ ! -d "${BENCH_DIR}/.venv" ]; then
  python3 -m venv "${BENCH_DIR}/.venv"
fi
# shellcheck disable=SC1091
source "${BENCH_DIR}/.venv/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install -r "${BENCH_DIR}/requirements.txt"
python3 -m pip freeze --all > "${BENCH_DIR}/requirements.lock"

echo "[5/5] Running tokenization benchmark (all arms, 5 trials by default)..."
python3 "${BENCH_DIR}/run_tokenization_bench.py" \
  --adapter-lib "${ADAPTER_DIR}/target/release/libgeo_pyramid_adapter.so" \
  --results-dir "${RESULTS_DIR}" \
  "$@"
