#!/usr/bin/env python3
"""
Generate dark-mode 2-panel log-scale benchmark chart (`docs/geo_runtime_benchmarks_v1.png`)
directly from `native_spatial_v2/unified_results_v2.csv` and `browser_webgl2_v1/browser_results_v1.csv`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_CSV = REPO_ROOT / "native_spatial_v2" / "unified_results_v2.csv"
BROWSER_CSV = REPO_ROOT / "browser_webgl2_v1" / "browser_results_v1.csv"
OUT_PNG = REPO_ROOT / "docs" / "geo_runtime_benchmarks_v1.png"

BG_FIG = "#0D1117"
BG_AX = "#161B22"
BORDER = "#30363D"
GRID = "#262C36"
TEXT_PRI = "#E6EDF3"
TEXT_MUT = "#8B949E"
GEO_GREEN = "#2EE59D"
GEO_GREEN_DIM = "#22A675"
BASELINE_BAR = "#4C6A92"
AMBER = "#F59E0B"
CYAN_240 = "#38BDF8"
ROSE_60 = "#F43F5E"


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return {r["engine"]: r for r in csv.DictReader(fh)}


def main() -> None:
    native = load_csv(NATIVE_CSV)
    browser = load_csv(BROWSER_CSV)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.0,
            "xtick.color": TEXT_MUT,
            "ytick.color": TEXT_PRI,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.8), dpi=180)
    fig.patch.set_facecolor(BG_FIG)

    fig.suptitle(
        "geo-runtime (.geo) Head-to-Head Benchmarks — Exact Bit-for-Bit & Visual Parity",
        color=TEXT_PRI,
        fontsize=15.5,
        fontweight="bold",
        y=0.962,
    )
    fig.text(
        0.5,
        0.905,
        "Lower is better (log10 scale)  •  Solid bars = Mean latency  •  Amber diamonds = Tail latency (P99 native / P99.9 browser)",
        ha="center",
        color=TEXT_MUT,
        fontsize=10.0,
    )

    # ------------------------------------------------------------------
    # Panel 1: Native Spatial Index (us/step)
    # ------------------------------------------------------------------
    n_order = ["geo_native_v2", "geo_native_v1", "rstar_native_v2", "rusqlite_native_v2"]
    n_labels = [
        "geo_native_v2\n(u16 L2 arena)",
        "geo_native_v1\n(u64 arena)",
        "rstar_native_v2\n(rstar 0.14.0)",
        "rusqlite_native_v2\n(SQLite 3.55 rtree)",
    ]
    n_means = np.array([float(native[e]["mean_ns_step"]) / 1000.0 for e in n_order])
    n_p99s = np.array([float(native[e]["p99_ns_step"]) / 1000.0 for e in n_order])
    n_colors = [GEO_GREEN, GEO_GREEN_DIM, BASELINE_BAR, BASELINE_BAR]
    n_y = np.arange(len(n_order))

    ax1.set_facecolor(BG_AX)
    ax1.set_xscale("log")
    ax1.barh(n_y, n_means, height=0.50, color=n_colors, edgecolor="none", zorder=3)
    h_tail = ax1.scatter(
        n_p99s,
        n_y,
        marker="D",
        s=58,
        color=AMBER,
        edgecolors="#111827",
        linewidths=0.9,
        zorder=5,
        label="Tail latency (P99 native / P99.9 browser)",
    )

    ax1.set_yticks(n_y)
    ax1.set_yticklabels(n_labels, fontsize=9.6, fontweight="medium", color=TEXT_PRI)
    ax1.invert_yaxis()
    ax1.set_xlim(5.0, 4.0e7)
    ax1.set_xticks([10, 100, 1000, 10000, 100000, 1000000, 10000000])
    ax1.xaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda x, _: f"{int(x):,}" if x < 1_000_000 else f"{int(x // 1_000_000)}M"
        )
    )
    ax1.grid(axis="x", which="major", color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax1.grid(axis="x", which="minor", color=GRID, linestyle=":", linewidth=0.45, alpha=0.50, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Microseconds per step (µs) — log scale", color=TEXT_MUT, fontsize=9.8, labelpad=8)
    ax1.set_title(
        "Suite 1: Native Rust Dynamic Spatial Index\n65,536 entities • 4096×4096 • Ryzen 7 3700X Core 0 • Checksum 0x7FCBD6BD792BDD4D",
        color=TEXT_PRI,
        fontsize=10.0,
        fontweight="bold",
        pad=12,
        loc="left",
    )

    base_n = n_means[0]
    for i, (m, p99) in enumerate(zip(n_means, n_p99s)):
        anchor = max(m, p99) * 1.32
        if i == 0:
            txt = f"{m:.2f} µs (P99 {p99:.1f} µs) • 1.0x"
            col = GEO_GREEN
        else:
            mult = m / base_n
            m_str = f"{m:,.1f} µs" if m >= 100 else f"{m:.2f} µs"
            txt = f"{m_str} ({mult:,.1f}x slower)"
            col = TEXT_PRI
        ax1.text(
            anchor,
            i,
            txt,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if i == 0 else "normal",
            color=col,
            bbox=dict(facecolor=BG_AX, edgecolor="none", pad=1.8, alpha=0.90),
            zorder=6,
        )

    # ------------------------------------------------------------------
    # Panel 2: Browser 1080p Vector Rendering (ms/frame)
    # ------------------------------------------------------------------
    b_order = ["geo_wasm_webgl2", "thorvg_webgl2", "dom_svg", "lottie_web_canvas"]
    b_labels = [
        "geo_wasm_webgl2\n(4.8 KB WASM + WebGL2)",
        "thorvg_webgl2\n(ThorVG 1.1.4 WebGL2)",
        "dom_svg\n(Chromium DOM SVG)",
        "lottie_web_canvas\n(lottie-web Canvas2D)",
    ]
    b_means = np.array([float(browser[e]["mean_ms_frame"]) for e in b_order])
    b_p999s = np.array([float(browser[e]["p999_ms_frame"]) for e in b_order])
    b_fps = np.array([float(browser[e]["sustained_fps"]) for e in b_order])
    b_colors = [GEO_GREEN, BASELINE_BAR, BASELINE_BAR, BASELINE_BAR]
    b_y = np.arange(len(b_order))

    ax2.set_facecolor(BG_AX)
    ax2.set_xscale("log")
    ax2.barh(b_y, b_means, height=0.50, color=b_colors, edgecolor="none", zorder=3)
    ax2.scatter(
        b_p999s,
        b_y,
        marker="D",
        s=58,
        color=AMBER,
        edgecolors="#111827",
        linewidths=0.9,
        zorder=5,
    )

    h_240 = ax2.axvline(
        4.167, color=CYAN_240, linestyle="--", linewidth=1.25, alpha=0.9, zorder=4, label="240Hz frame budget (4.17 ms)"
    )
    h_60 = ax2.axvline(
        16.667, color=ROSE_60, linestyle="--", linewidth=1.25, alpha=0.9, zorder=4, label="60Hz frame budget (16.67 ms)"
    )

    ax2.set_yticks(b_y)
    ax2.set_yticklabels(b_labels, fontsize=9.6, fontweight="medium", color=TEXT_PRI)
    ax2.invert_yaxis()
    ax2.set_xlim(0.1, 45000.0)
    ax2.set_xticks([0.1, 1, 10, 100, 1000, 10000])
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax2.grid(axis="x", which="major", color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax2.grid(axis="x", which="minor", color=GRID, linestyle=":", linewidth=0.45, alpha=0.50, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel("Milliseconds per frame (ms) — log scale", color=TEXT_MUT, fontsize=9.8, labelpad=8)
    ax2.set_title(
        "Suite 2: Browser 1080p Vector Rendering\n4,096 animated primitives • GTX 1660 Ti • Chromium gl.finish() • IoU ≥ 0.9953",
        color=TEXT_PRI,
        fontsize=10.0,
        fontweight="bold",
        pad=12,
        loc="left",
    )

    base_b = b_means[0]
    for i, (m, p999, fps) in enumerate(zip(b_means, b_p999s, b_fps)):
        anchor = max(m, p999) * 1.32
        if i == 0:
            # Place geo label cleanly to the right of the 60Hz budget line? No, anchor at p99.9*1.32 with opaque bbox!
            txt = f"{m:.3f} ms ({fps:,.0f} FPS) • P99.9 {p999:.2f} ms"
            col = GEO_GREEN
        else:
            mult = m / base_b
            txt = f"{m:.1f} ms ({mult:.1f}x slower • {fps:.1f} FPS)"
            col = TEXT_PRI
        ax2.text(
            anchor,
            i,
            txt,
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if i == 0 else "normal",
            color=col,
            bbox=dict(facecolor=BG_AX, edgecolor="none", pad=1.8, alpha=0.92),
            zorder=6,
        )

    # Single shared legend centered cleanly at the bottom (zero bar/text overlap!).
    from matplotlib.patches import Patch
    h_geo = Patch(facecolor=GEO_GREEN, label=".geo / geo-runtime")
    h_base = Patch(facecolor=BASELINE_BAR, label="Mainstream baseline")
    fig.legend(
        handles=[h_geo, h_base, h_tail, h_240, h_60],
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor=BG_AX,
        edgecolor=BORDER,
        labelcolor=TEXT_PRI,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.015),
    )

    plt.subplots_adjust(left=0.115, right=0.985, top=0.80, bottom=0.175, wspace=0.38)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Wrote chart: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
