#!/usr/bin/env python3
"""Compute E2^{0,q} = ker(d1^{0->1}) and check im(CA) + im(CB) over GF(2)."""
import os
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BASE = os.path.join(REPO_ROOT, "archive", "Results", "Logfiles")

def load_g(path):
    txt = open(path).read().strip().replace("return ", "").rstrip(";").strip()
    m = eval(txt)
    return np.array(m, dtype=int) % 2 if m else np.zeros((0, 0), dtype=int)

def gf2_rank(mat):
    if mat.size == 0:
        return 0
    pivots = {}
    rank = 0
    for row in mat:
        r = 0
        for j, val in enumerate(row):
            if val & 1:
                r |= (1 << j)
        while r:
            b = r.bit_length() - 1
            if b in pivots:
                r ^= pivots[b]
            else:
                pivots[b] = r
                rank += 1
                break
    return rank

def build_d1_01(A, B):
    r, c = A.shape
    Z = np.zeros((r, c), dtype=int)
    return np.vstack([
        np.hstack([A, B, Z]),
        np.hstack([Z, A, B]),
        np.hstack([B, Z, A]),
    ]) % 2

print("=== E2^{0, q} = ker(d1^{0->1}) ===")
for name, d0, d1, degs in [
    ("Full (X)", "FullG0_G1", "FullG0_G1_Conj", [0, 3, 4]),
    ("Torsion (Xs)", "TorsionG0_G1", "TorsionG0_G1_Conj", [0, 1, 2]),
    ("Quotient (X, Xs)", "QuotientG0_G1", "QuotientG0_G1_Conj", [2, 3, 4]),
]:
    print(f"-- {name} --")
    for deg in degs:
        A = load_g(f"{BASE}/{d0}/d{deg}.g").T
        B = load_g(f"{BASE}/{d1}/d{deg}.g").T
        D01 = build_d1_01(A, B)
        rk = gf2_rank(D01)
        ker = D01.shape[1] - rk
        print(f"  deg {deg}: D01 shape={D01.shape}, rank={rk}, dim E2^(0,{deg})={ker}")

print("\n=== Compatibility check: im(CA) vs im(CB) ===")
for deg in [0, 1, 2]:
    A = load_g(f"{BASE}/TorsionG0_G1/d{deg}.g").T
    B = load_g(f"{BASE}/TorsionG0_G1_Conj/d{deg}.g").T
    C = load_g(f"{BASE}/TorsionG1_G2/d{deg}.g").T
    CA, CB = (C @ A) % 2, (C @ B) % 2
    print(f"  Torsion deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")

for deg in [2, 3, 4, 5]:
    A = load_g(f"{BASE}/QuotientG0_G1/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
    B = load_g(f"{BASE}/QuotientG0_G1_Conj/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
    C = load_g(f"{BASE}/QuotientG1_G2/d{deg}.g").T
    CA, CB = (C @ A) % 2, (C @ B) % 2
    print(f"  Quotient deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")

for deg in [3, 4, 5]:
    A = load_g(f"{BASE}/FullG0_G1/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
    B = load_g(f"{BASE}/FullG0_G1_Conj/d{deg}.g").T if deg != 5 else np.zeros((2, 0), dtype=int)
    C = load_g(f"./results/sl3_zi2/d{deg}.g").T
    CA, CB = (C @ A) % 2, (C @ B) % 2
    print(f"  Full deg {deg}: rk(C)={gf2_rank(C)}/{C.shape[0]}, rk(CA)={gf2_rank(CA)}, rk(CB)={gf2_rank(CB)}, im(CA)+im(CB)={gf2_rank(np.hstack([CA, CB]).T)}")
