#!/usr/bin/env python3
"""Compute integral (ZZ) cohomology and induced map at s=4 for FullG0_G1.
Run from work/CIM/ with: sage -python scripts/compute_int_s4.py
"""
import re
import time
from sage.all import ZZ, Matrix

HEADER_RE = re.compile(r'(\w+)\s*=\s*Matrix\(ZZ,(\d+),(\d+),sparse\s*=\s*True\)')
ENTRY_RE = re.compile(r'\[(\d+),(\d+)\]\s*=\s*(-?\d+)')

def load_zz_sparse(path):
    t0 = time.time()
    entries = {}
    nrows = ncols = None
    with open(path, 'r') as fh:
        for line in fh:
            if nrows is None:
                m = HEADER_RE.search(line)
                if m:
                    nrows = int(m.group(2))
                    ncols = int(m.group(3))
                continue
            for m in ENTRY_RE.finditer(line):
                v = int(m.group(3))
                if v:
                    entries[(int(m.group(1)), int(m.group(2)))] = v
    mat = Matrix(ZZ, nrows, ncols, entries, sparse=True)
    print(f"Loaded {path} ({nrows}x{ncols}, nnz={len(entries)}) in {time.time()-t0:.2f}s", flush=True)
    return mat

n = 4
D_prev = load_zz_sparse(f"./tmp/D{n-1}_D{n}.sage")
D_curr = load_zz_sparse(f"./tmp/D{n}_D{n+1}.sage")
f_4 = load_zz_sparse(f"./tmp/f{n}.sage")

t0 = time.time()
V2 = D_curr.left_kernel()
W2 = D_prev.image()
Q2 = V2 / W2
print(f"H^4(Gamma0; Z) invariants = {Q2.invariants()} in {time.time()-t0:.2f}s", flush=True)

C_prev = load_zz_sparse(f"./tmp/C{n-1}_C{n}.sage")
C_curr = load_zz_sparse(f"./tmp/C{n}_C{n+1}.sage")
t0 = time.time()
V1 = C_curr.left_kernel()
W1 = C_prev.image()
Q1 = V1 / W1
print(f"H^4(Gamma1; Z) invariants = {Q1.invariants()} in {time.time()-t0:.2f}s", flush=True)

qmap = Q1.quotient_map()
gens_D = Q2.gens()
imgs = [Q1.coordinate_vector(qmap(Q2.lift(g) * f_4)) for g in gens_D]
print("Induced map H^4(Gamma0; Z) -> H^4(Gamma1; Z) on gens:")
for idx, im in enumerate(imgs):
    print(f"  gen {idx} (order {gens_D[idx].order()}): {list(im)}")
