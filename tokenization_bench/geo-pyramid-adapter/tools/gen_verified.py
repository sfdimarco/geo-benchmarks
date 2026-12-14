#!/usr/bin/env python3
"""Regenerates src/verified.rs by cutting line ranges out of the original main.rs.
Usage: gen_verified.py <path to original main.rs>   (the original is only read)."""
import sys
src = open(sys.argv[1], encoding="utf-8").read().split("\n")
def L(a, b):  # 1-based inclusive
    return src[a-1:b]
def pub(lines):
    out = []
    for s in lines:
        t = s.lstrip()
        ind = s[:len(s)-len(t)]
        if t.startswith("const ") or t.startswith("fn ") or t.startswith("struct "):
            s = ind + "pub " + t
        out.append(s)
    return out
o = []
o += [
"// Copied unmodified from sfdimarco/geo-benchmarks @ ed834b9, native_spatial_v2/geo_native_v2/src/main.rs",
"// lines 100-106 (constants), 132-152 (MORTON_LUT, morton2d_leaf), 231-243 (mark_leaf_nonempty), 245-257 (mark_leaf_empty).",
"// Only changes: 'pub' added to items; the two methods sit on VerifiedMasks (the original's impl block is on",
"// GeoQuadtreeArenaV2). Bodies are token-identical. Check with: python3 tools/verify.py <original main.rs>",
"",
"#![allow(dead_code)]",
"",
]
o += pub(L(100,106)) + [""]
o += pub(L(132,152)) + [""]
o += [
"/// Stand-in for the ONLY field of GeoQuadtreeArenaV2 that the two copied methods touch (main.rs line 180).",
"pub struct VerifiedMasks {",
"    pub masks: Box<[u8; TOTAL_MASK_NODES]>,",
"}",
"",
"impl VerifiedMasks {",
"    pub fn new() -> Self {",
"        Self {",
"            masks: Box::new([0u8; TOTAL_MASK_NODES]),",
"        }",
"    }",
"",
]
o += pub(L(231,243)) + [""]
o += pub(L(245,257))
o += ["}", ""]
open("src/verified.rs","w",encoding="utf-8").write("\n".join(o))
