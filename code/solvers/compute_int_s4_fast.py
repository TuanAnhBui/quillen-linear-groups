#!/usr/bin/env python3
"""Fast exact integral (ZZ) cohomology and induced map at s=4 for FullG0_G1
using sparse unit-pivot elimination + Sage SNF on the tiny residual.
Run from work/CIM/ with: sage -python scripts/compute_int_s4_fast.py
"""
import heapq
import re
import sys
import time
from sage.all import ZZ, Matrix, vector

HEADER_RE = re.compile(r'(\w+)\s*=\s*Matrix\(ZZ,(\d+),(\d+),sparse\s*=\s*True\)')
ENTRY_RE = re.compile(r'\[(\d+),(\d+)\]\s*=\s*(-?\d+)')

def load_dict(path):
    rows = {}
    nrows = ncols = None
    with open(path, 'r') as fh:
        for line in fh:
            if nrows is None:
                m = HEADER_RE.search(line)
                if m:
                    nrows, ncols = int(m.group(2)), int(m.group(3))
                continue
            for m in ENTRY_RE.finditer(line):
                v = int(m.group(3))
                if v:
                    rows.setdefault(int(m.group(1)), {})[int(m.group(2))] = v
    return nrows, ncols, rows

def reduce_image_unit_pivots(nrows, ncols, rows):
    """Row-reduce sparse ZZ matrix using +/-1 pivots; preserves row space (image)."""
    col_rows = {}
    for r, cols in rows.items():
        for c in cols:
            col_rows.setdefault(c, set()).add(r)
    heap = [(len(cols), r) for r, cols in rows.items()]
    heapq.heapify(heap)
    pivot_rows = []
    while heap:
        deg, r = heapq.heappop(heap)
        if r not in rows:
            continue
        cols = rows[r]
        if not cols:
            del rows[r]
            continue
        best_c, best_cd = None, 10**9
        for c, v in cols.items():
            if v == 1 or v == -1:
                cd = len(col_rows.get(c, ()))
                if cd < best_cd:
                    best_cd, best_c = cd, c
                    if cd <= 2:
                        break
        if best_c is None:
            continue
        piv_v = cols[best_c]
        pivot_rows.append((best_c, piv_v, dict(cols)))
        for c in cols:
            col_rows[c].discard(r)
        del rows[r]
        for r2 in list(col_rows[best_c]):
            if r2 not in rows:
                continue
            r2_cols = rows[r2]
            factor = r2_cols.pop(best_c) * piv_v
            col_rows[best_c].discard(r2)
            for c, v in cols.items():
                if c == best_c:
                    continue
                nv = r2_cols.get(c, 0) - factor * v
                if nv == 0:
                    if c in r2_cols:
                        del r2_cols[c]
                        col_rows[c].discard(r2)
                else:
                    if c not in r2_cols:
                        col_rows.setdefault(c, set()).add(r2)
                    r2_cols[c] = nv
            if not r2_cols:
                del rows[r2]
            elif len(r2_cols) <= 15:
                heapq.heappush(heap, (len(r2_cols), r2))
    return pivot_rows, rows

def compute_cohom_basis_zz(prev_path, curr_path, label):
    """Compute H^4 = left_kernel(curr) / image(prev) over ZZ."""
    t0 = time.time()
    nr_p, nc_p, rows_p = load_dict(prev_path)
    nr_c, nc_c, rows_c = load_dict(curr_path)
    assert nc_p == nr_c

    # 1. Reduce prev (image) using unit pivots:
    piv_p, rem_p = reduce_image_unit_pivots(nr_p, nc_p, rows_p)
    print(f"[{label}] prev ({nr_p}x{nc_p}) -> {len(piv_p)} unit pivs, {len(rem_p)} rem rows in {time.time()-t0:.2f}s", flush=True)

    # Reduce curr (left_kernel) by reducing curr^T? No, even simpler:
    # Since prev is already in image(prev) <= left_kernel(curr),
    # every row of piv_p and rem_p is in left_kernel(curr)!
    #Wait: we can reduce curr by eliminating columns of prev? No, unit pivots of prev are in rows of prev,
    # i.e. coordinates of Z^nc_p!
    # We can quotient Z^nc_p by the span of piv_p FIRST!
    # Because piv_p consists of unimodular (unit-pivot) rows, Z^nc_p / span(piv_p) is FREE Z^(nc_p - len(piv_p))
    # with basis = the non-pivot columns of piv_p!
    piv_cols_set = {pc for pc, _, _ in piv_p}
    free_cols = [c for c in range(nc_p) if c not in piv_cols_set]
    fc_map = {c: idx for idx, c in enumerate(free_cols)}
    print(f"[{label}] Quotienting Z^{nc_p} by {len(piv_p)} unimodular image rows -> Z^{len(free_cols)}", flush=True)

    # Since span(piv_p) <= image(prev) <= left_kernel(curr), every coset in
    # Z^nc_p / span(piv_p) has a unique representative supported on free_cols.
    # Thus left_kernel(curr) / span(piv_p) is isomorphic to left_kernel(curr[free_cols, :]).
    dim_free = len(free_cols)
    # Column operations on curr[free_cols, :] preserve left_kernel!
    # So transpose curr[free_cols, :] (shape nc_c x dim_free) and reduce using unit pivots!
    rows_c_T = {}
    for r, cols in rows_c.items():
        if r in fc_map:
            fr = fc_map[r]
            for c, v in cols.items():
                rows_c_T.setdefault(c, {})[fr] = v
    piv_cT, rem_cT = reduce_image_unit_pivots(nc_c, dim_free, rows_c_T)
    print(f"[{label}] curr_T ({nc_c}x{dim_free}) -> {len(piv_cT)} unit pivs, {len(rem_cT)} rem rows in {time.time()-t0:.2f}s", flush=True)

    # Now left_kernel(curr[free_cols, :]) is the left_kernel of the (dim_free x (len(piv_cT)+len(rem_cT))) matrix!
    # Even better: piv_cT + rem_cT has rows in Z^dim_free; wait: we want the RIGHT kernel of (piv_cT + rem_cT)
    # (which is the left kernel of curr[free_cols, :]!)
    # Since piv_cT are unimodular (unit-pivot) rows in Z^dim_free, we can eliminate piv_cT in O(nnz) too,
    # OR just note len(rem_cT) is tiny (~10 rows), while piv_cT has ~11500 rows with 1 pivot each!
    # Let's build the right_kernel of [piv_cT; rem_cT] directly:
    # A vector x in Z^dim_free is in right_kernel(piv_cT) iff for each (pc, pv, pcols) in piv_cT,
    # x[pc] = -pv * sum_{c != pc} pcols[c] * x[c]!
    # So x is parameterized by free_cols_cT (the coordinates NOT in piv_cT)!
    piv_cT_set = {pc for pc, _, _ in piv_cT}
    free_cT = [c for c in range(dim_free) if c not in piv_cT_set]
    fcT_map = {c: idx for idx, c in enumerate(free_cT)}
    # Substitute x[pc] = -pv * sum_{c != pc} pcols[c] * x[c] into rem_cT (in reverse order of piv_cT? Wait:
    # in reduce_image_unit_pivots, piv_cT[k] has pc_k eliminated from all LATER piv_cT and from rem_cT!
    # Wait: rem_cT ALREADY has NO piv_cT_set columns!! Because reduce_image_unit_pivots eliminated every best_c from ALL remaining rows!)
    # WAIT A SECOND! If rem_cT already has NO piv_cT_set columns, then rem_cT * x = 0 ONLY depends on free_cT!!
    # Let's verify: in reduce_image_unit_pivots, whenever we picked best_c, we eliminated best_c from ALL remaining rows!
    # So rem_cT ONLY contains columns in free_cT!!
    rem_cT_mat = Matrix(ZZ, len(rem_cT), len(free_cT), {(idx, fcT_map[c]): v for idx, (r, cols) in enumerate(rem_cT.items()) for c, v in cols.items()}, sparse=False)
    K_free = rem_cT_mat.right_kernel().basis_matrix()  # rows in Z^len(free_cT)
    V = (ZZ ** len(free_cT)).submodule(K_free.rows())
    R_proj_small = Matrix(ZZ, len(rem_p), len(free_cT), {(idx, fcT_map[fc_map[c]]): v for idx, (r, cols) in enumerate(rem_p.items()) for c, v in cols.items() if fc_map[c] in fcT_map}, sparse=False)
    print(f"[{label}] V dim={V.rank()} in Z^{len(free_cT)}, R_proj_small={R_proj_small.nrows()}x{R_proj_small.ncols()} in {time.time()-t0:.2f}s", flush=True)

    W = R_proj_small.image()
    Q = V / W
    print(f"[{label}] H^4 invariants = {Q.invariants()} in {time.time()-t0:.2f}s total", flush=True)
    return free_cols, piv_p, free_cT, piv_cT, Q

def lift_to_full(v_free_cT, free_cT, piv_cT, free_cols, n_full):
    x = [0] * len(free_cols)
    for idx, c in enumerate(free_cT):
        x[c] = int(v_free_cT[idx])
    for pc, pv, pcols in reversed(piv_cT):
        s = sum(pcols[c] * x[c] for c in pcols if c != pc)
        x[pc] = -pv * s
    v = [0] * n_full
    for idx, c in enumerate(free_cols):
        v[c] = x[idx]
    return vector(ZZ, v)

if __name__ == "__main__":
    base_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    fc0, piv0, fcT0, pivT0, Q0 = compute_cohom_basis_zz(f"{base_dir}/D3_D4.sage", f"{base_dir}/D4_D5.sage", "Target")
    fc1, piv1, fcT1, pivT1, Q1 = compute_cohom_basis_zz(f"{base_dir}/C3_C4.sage", f"{base_dir}/C4_C5.sage", "Source")

    nr_f, nc_f, rows_f = load_dict(f"{base_dir}/f4.sage")
    f4 = Matrix(ZZ, nr_f, nc_f, {(r, c): v for r, cols in rows_f.items() for c, v in cols.items()}, sparse=True)

    print("Induced map H^4(Gamma0; Z) -> H^4(Gamma1; Z):")
    for idx, g in enumerate(Q0.gens()):
        v_full = lift_to_full(g.lift(), fcT0, pivT0, fc0, nr_f)
        img_full = v_full * f4
        w = list(img_full)
        for pc, pv, pcols in piv1:
            if w[pc] != 0:
                fac = w[pc] * pv
                for c, v in pcols.items():
                    w[c] -= fac * v
        w_free_cT = vector(ZZ, [w[fc1[c]] for c in fcT1])
        coords = Q1.coordinate_vector(Q1(w_free_cT))
        print(f"  gen {idx} (order {g.additive_order()}): {list(coords)}")
