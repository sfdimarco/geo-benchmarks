#!/usr/bin/env python3
"""Proves the copied text in src/verified.rs matches the original main.rs, line for line.
Usage: verify.py <original main.rs>. Exit 0 = all blocks identical (after removing the added 'pub ')."""
import sys, re, difflib, hashlib
orig = open(sys.argv[1], encoding="utf-8").read().split("\n")
ver = open(__file__.rsplit("tools",1)[0] + "src/verified.rs", encoding="utf-8").read().split("\n")
def strip_pub(s): return re.sub(r"^(\s*)pub ", r"\1", s)
def find_block(lines, first):  # exact line match, returns index
    return lines.index(first)
blocks = [  # (name, original start, end, first line text of the block as it appears in verified.rs (without pub))
 ("constants", 100, 106),
 ("MORTON_LUT + morton2d_leaf", 132, 152),
 ("mark_leaf_nonempty", 231, 243),
 ("mark_leaf_empty", 245, 257),
]
ok = True
for name, a, b in blocks:
    want = orig[a-1:b]
    start = None
    for i in range(len(ver)):
        if strip_pub(ver[i]) == want[0] and [strip_pub(x) for x in ver[i:i+len(want)]] == want:
            start = i; break
    if start is None:
        ok = False
        print(f"FAIL  {name}: original lines {a}-{b} not found verbatim in verified.rs")
        got = [strip_pub(x) for x in ver]
        for d in list(difflib.unified_diff(want, got[:len(want)], "original", "verified", lineterm=""))[:20]: print("   ", d)
    else:
        h = hashlib.sha256("\n".join(want).encode()).hexdigest()[:16]
        print(f"OK    {name}: original lines {a}-{b} == verified.rs lines {start+1}-{start+len(want)} (sha256/16 {h}, 'pub' stripped)")
# the only differing lines should be the ones where 'pub ' was added
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
