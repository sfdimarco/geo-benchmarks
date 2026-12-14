#!/usr/bin/env bash
# NEW CODE: Single-command Linux runner for the pre-registered Geo tokenization benchmark.
# Usage: bash tokenization_bench/run.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="${REPO_ROOT}/tokenization_bench"
ADAPTER_DIR="${BENCH_DIR}/geo-pyramid-adapter"
RESULTS_DIR="${BENCH_DIR}/results"

mkdir -p "${RESULTS_DIR}"

echo "[1/6] Building geo-pyramid-adapter (cargo build --release --locked)..."
cargo build --release --locked --manifest-path "${ADAPTER_DIR}/Cargo.toml"

echo "[2/6] Running geo-pyramid-adapter unit tests (cargo test --locked)..."
cargo test --locked --manifest-path "${ADAPTER_DIR}/Cargo.toml"

echo "[3/6] Verifying src/verified.rs against native_spatial_v2/geo_native_v2/src/main.rs..."
python3 "${ADAPTER_DIR}/tools/verify.py" \
  "${REPO_ROOT}/native_spatial_v2/geo_native_v2/src/main.rs" \
  | tee "${RESULTS_DIR}/verify_adapter.txt"

echo "[4/6] Verifying Python environment and recording requirements.lock..."
if [ ! -d "${BENCH_DIR}/.venv" ]; then
  python3 -m venv "${BENCH_DIR}/.venv"
fi
# shellcheck disable=SC1091
source "${BENCH_DIR}/.venv/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install -r "${BENCH_DIR}/requirements.txt"
python3 -m pip freeze --all > "${BENCH_DIR}/requirements.lock"

echo "[5/6] Running tokenization_bench harness unit tests (test_harness.py)..."
python3 -m unittest -v "${BENCH_DIR}/test_harness.py"

echo "[6/6] Running pre-registered tokenization benchmark (PREREG.json enforced)..."
python3 "${BENCH_DIR}/run_tokenization_bench.py" \
  --prereg "${BENCH_DIR}/PREREG.json" \
  --adapter-lib "${ADAPTER_DIR}/target/release/libgeo_pyramid_adapter.so" \
  --results-dir "${RESULTS_DIR}" \
  "$@"
