#!/usr/bin/env python3
"""NEW CODE. Smoke test only (not a benchmark): load the .so through ctypes, set a few leaves, print regions."""
import ctypes, os, sys
here = os.path.dirname(os.path.abspath(__file__))
so = os.path.join(here, "target", "release", "libgeo_pyramid_adapter.so")
L = ctypes.CDLL(so)
L.geo_pyramid_new.restype = ctypes.c_void_p
L.geo_pyramid_free.argtypes = [ctypes.c_void_p]
L.geo_pyramid_reset.argtypes = [ctypes.c_void_p]
L.geo_pyramid_set_leaf.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8]
L.geo_pyramid_set_leaf.restype = ctypes.c_uint8
L.geo_pyramid_masks_ptr.argtypes = [ctypes.c_void_p]
L.geo_pyramid_masks_ptr.restype = ctypes.POINTER(ctypes.c_uint8)
L.geo_pyramid_active_leaves.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
L.geo_pyramid_active_leaves.restype = ctypes.c_size_t
L.geo_pyramid_emit_regions.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
L.geo_pyramid_emit_regions.restype = ctypes.c_size_t

p = L.geo_pyramid_new()
# a full 4x4 block at origin (8,8), plus one lone leaf, plus 4 leaves that touch all four quadrants
for y in range(8, 12):
    for x in range(8, 12):
        L.geo_pyramid_set_leaf(p, x, y, 1)
L.geo_pyramid_set_leaf(p, 30, 2, 1)
for (x, y) in [(0, 0), (20, 0), (0, 20), (20, 20)]:
    L.geo_pyramid_set_leaf(p, x, y, 1)
print("set again (expect 0):", L.geo_pyramid_set_leaf(p, 30, 2, 1))
masks = L.geo_pyramid_masks_ptr(p)
print("root mask: 0b%s  first 5 mask bytes: %s" % (format(masks[0], "04b"), [masks[i] for i in range(5)]))
n = L.geo_pyramid_active_leaves(p, None, 0)
buf = (ctypes.c_uint32 * n)()
L.geo_pyramid_active_leaves(p, buf, n)
print("active leaves:", n, "morton codes (first 8):", list(buf)[:8])
for md in (0, 3, 5):
    k = L.geo_pyramid_emit_regions(p, md, None, 0)
    out = (ctypes.c_uint32 * (3 * k))()
    L.geo_pyramid_emit_regions(p, md, out, k)
    regs = [(out[3*i], out[3*i+1], out[3*i+2]) for i in range(k)]
    print("min_depth=%d -> %d regions (depth,tx,ty): %s" % (md, k, regs if k <= 12 else regs[:12] + ["..."]))
L.geo_pyramid_free(p)
print("smoke ok")
