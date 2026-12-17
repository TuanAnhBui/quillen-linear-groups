#!/usr/bin/env python3
"""Sparse unit-pivot (+/-1) integral (ZZ) cohomology and induced-map solver.

Computes integral cohomology H^n(C^*; Z) = ker_left(B) / im(A) and induced
cochain maps via two-stage unimodular elimination followed by Smith Normal Form
on the compressed residual.
"""
import heapq
import re
import sys
import time
from sage.all import ZZ, Matrix, vector

HEADER_RE = re.compile(r'(\w+)\s*=\s*Matrix\(ZZ,(\d+),(\d+),sparse\s*=\s*True\)')
ENTRY_RE = re.compile(r'\[(\d+),(\d+)\]\s*=\s*(-?\d+)')

def load_dict(path):
    """Parse a sparse ZZ SageMath matrix export into a row-major dictionary.

    Args:
        path: Path to a ``.sage`` file containing ``Matrix(ZZ, nrows, ncols, sparse=True)``
            and ``M[r, c] = v`` entries.

    Returns:
        Tuple ``(nrows, ncols, rows)`` where ``rows`` maps ``row_idx -> {col_idx: int_val}``
        for all nonzero entries.
    """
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
    """Row-reduce a sparse ZZ matrix using only unimodular (+/-1) pivots.

    Eliminates +/-1 pivots in greedy Markowitz order (shortest active row,
    then sparsest pivot column) without introducing fractions or altering the
    integral row space (image).

    Args:
        nrows: Number of rows in the matrix.
        ncols: Number of columns in the matrix.
        rows: Mutable dict `{row_idx: {col_idx: int_val}}` (consumed in place).

    Returns:
        Tuple `(pivot_rows, residual_rows)` where `pivot_rows` is an ordered
        list of `(pivot_col, pivot_val, row_dict)` and `residual_rows` holds
        the remaining uneliminated rows (containing no +/-1 pivots in short rows).
    """
    col_rows = {}
    for r, cols in rows.items():
        for c in cols:
            col_rows.setdefault(c, set()).add(r)

    # Min-heap keyed by row nonzeros for Markowitz pivot selection.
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

        # Choose a +/-1 entry in the sparsest column to minimize fill-in.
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

        # Eliminate pivot column `best_c` from all remaining rows (`1/piv_v == piv_v` for +/-1).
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

def compute_cohom_basis_from_dicts(nr_p, nc_p, rows_p, nr_c, nc_c, rows_c, label="Cohomology"):
    """Compute integral cohomology H^n = ker_left(curr) / im(prev) over ZZ from sparse dicts.

    Uses two-stage unimodular reduction so SageMath only computes the kernel
    and Smith Normal Form quotient on a small residual submodule.

    Args:
        nr_p: Number of rows in coboundary matrix `prev` (d^{n-1}).
        nc_p: Number of columns in coboundary matrix `prev` (d^{n-1}).
        rows_p: Sparse row dictionary `{row: {col: int_val}}` for `prev`.
        nr_c: Number of rows in coboundary matrix `curr` (d^n).
        nc_c: Number of columns in coboundary matrix `curr` (d^n).
        rows_c: Sparse row dictionary `{row: {col: int_val}}` for `curr`, with `prev * curr == 0`.
        label: Human-readable label for progress logging.

    Returns:
        Tuple `(free_cols, piv_p, free_cT, piv_cT, Q)` where `Q = V / W` is the
        finitely generated abelian cohomology group as a Sage `ZZ`-quotient module.
    """
    t0 = time.time()
    assert nc_p == nr_c
    rows_p_copy = {r: dict(cols) for r, cols in rows_p.items()}

    # Stage 1: Eliminate unimodular (+/-1) image rows of prev; since span(piv_p) <= im(prev) <= ker_left(curr),
    # Z^nc_p / span(piv_p) is free with basis indexed by free_cols.
    piv_p, rem_p = reduce_image_unit_pivots(nr_p, nc_p, rows_p_copy)
    print(f"[{label}] prev ({nr_p}x{nc_p}) -> {len(piv_p)} unit pivs, {len(rem_p)} rem rows in {time.time()-t0:.2f}s", flush=True)

    piv_cols_set = {pc for pc, _, _ in piv_p}
    free_cols = [c for c in range(nc_p) if c not in piv_cols_set]
    fc_map = {c: idx for idx, c in enumerate(free_cols)}
    print(f"[{label}] Quotienting Z^{nc_p} by {len(piv_p)} unimodular image rows -> Z^{len(free_cols)}", flush=True)

    # Stage 2: Reduce curr[free_cols, :]^T using unit pivots to parameterize ker_left(curr[free_cols, :]).
    dim_free = len(free_cols)
    rows_c_T = {}
    for r, cols in rows_c.items():
        if r in fc_map:
            fr = fc_map[r]
            for c, v in cols.items():
                rows_c_T.setdefault(c, {})[fr] = v
    piv_cT, rem_cT = reduce_image_unit_pivots(nc_c, dim_free, rows_c_T)
    print(f"[{label}] curr_T ({nc_c}x{dim_free}) -> {len(piv_cT)} unit pivs, {len(rem_cT)} rem rows in {time.time()-t0:.2f}s", flush=True)

    # Since unit-pivot columns of piv_cT are eliminated from rem_cT, rem_cT depends only on free_cT.
    piv_cT_set = {pc for pc, _, _ in piv_cT}
    free_cT = [c for c in range(dim_free) if c not in piv_cT_set]
    fcT_map = {c: idx for idx, c in enumerate(free_cT)}
    rem_cT_mat = Matrix(ZZ, len(rem_cT), len(free_cT), {(idx, fcT_map[c]): v for idx, (r, cols) in enumerate(rem_cT.items()) for c, v in cols.items()}, sparse=False)
    K_free = rem_cT_mat.right_kernel().basis_matrix()
    V = (ZZ ** len(free_cT)).submodule(K_free.rows())
    R_proj_small = Matrix(ZZ, len(rem_p), len(free_cT), {(idx, fcT_map[fc_map[c]]): v for idx, (r, cols) in enumerate(rem_p.items()) for c, v in cols.items() if fc_map[c] in fcT_map}, sparse=False)
    print(f"[{label}] V dim={V.rank()} in Z^{len(free_cT)}, R_proj_small={R_proj_small.nrows()}x{R_proj_small.ncols()} in {time.time()-t0:.2f}s", flush=True)

    W = R_proj_small.image()
    Q = V / W
    print(f"[{label}] Cohomology invariants = {Q.invariants()} in {time.time()-t0:.2f}s total", flush=True)
    return free_cols, piv_p, free_cT, piv_cT, Q


def compute_cohom_basis_zz(prev_path, curr_path, label):
    """Compute integral cohomology H^n = ker_left(curr) / im(prev) over ZZ from `.sage` files.

    Loads sparse coboundary matrices from disk and delegates to
    `compute_cohom_basis_from_dicts`.

    Args:
        prev_path: Path to sparse ZZ coboundary matrix `prev` (d^{n-1}).
        curr_path: Path to sparse ZZ coboundary matrix `curr` (d^n), with `prev * curr == 0`.
        label: Human-readable label for progress logging.

    Returns:
        Tuple `(free_cols, piv_p, free_cT, piv_cT, Q)` where `Q = V / W` is the
        finitely generated abelian cohomology group as a Sage `ZZ`-quotient module.
    """
    nr_p, nc_p, rows_p = load_dict(prev_path)
    nr_c, nc_c, rows_c = load_dict(curr_path)
    return compute_cohom_basis_from_dicts(nr_p, nc_p, rows_p, nr_c, nc_c, rows_c, label=label)

def lift_to_full(v_free_cT, free_cT, piv_cT, free_cols, n_full):
    """Lift a cocycle representative from compressed `free_cT` coordinates to `Z^n_full`.

    Reverses Stage 2 (`piv_cT`) by back-substitution, then embeds `free_cols`
    into `Z^n_full` (setting eliminated Stage 1 `piv_p` coordinates to zero).

    Args:
        v_free_cT: Coordinate vector in `Z^len(free_cT)`.
        free_cT: List of uneliminated column indices from Stage 2.
        piv_cT: List of `(pivot_col, pivot_val, row_dict)` from Stage 2.
        free_cols: List of uneliminated column indices from Stage 1.
        n_full: Ambient dimension of the cochain group `C^n`.

    Returns:
        Integer Sage vector of length `n_full`.
    """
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


def induced_map_zz_from_gcomplex(source_complex, target_complex, induced_map, degrees):
    """Compute integral cohomology invariants and induced maps ``H^n(target; Z) -> H^n(source; Z)``.

    Operates directly on ``GComplex`` objects in memory without intermediate ``.sage`` files.

    Args:
        source_complex: Induced ``GComplex`` (``H \\ X``).
        target_complex: Target ``GComplex`` (``G \\ X``).
        induced_map: Cell-index mapping returned by ``target_complex.induce_subgroup``.
        degrees: Iterable of integer cohomological degrees to evaluate.

    Returns:
        Dict mapping each degree ``n`` to ``{"target_invariants": tuple,
        "source_invariants": tuple, "gens": list of (order, coords)}``, where
        ``order`` is ``0`` for infinite-order generators and ``coords`` are the
        coordinates in ``H^n(source; Z)``'s Smith Normal Form basis.
    """
    results = {}
    for n in degrees:
        nr_pt, nc_pt, r_pt = (
            target_complex.cochain_boundary_dict(n - 1)
            if n > 0
            else (0, target_complex.dimension(0), {})
        )
        nr_ct, nc_ct, r_ct = target_complex.cochain_boundary_dict(n)
        fc_t, _, fcT_t, pivT_t, Q_t = compute_cohom_basis_from_dicts(
            nr_pt, nc_pt, r_pt, nr_ct, nc_ct, r_ct, label=f"Target_H{n}"
        )

        nr_ps, nc_ps, r_ps = (
            source_complex.cochain_boundary_dict(n - 1)
            if n > 0
            else (0, source_complex.dimension(0), {})
        )
        nr_cs, nc_cs, r_cs = source_complex.cochain_boundary_dict(n)
        fc_s, piv_s, fcT_s, _, Q_s = compute_cohom_basis_from_dicts(
            nr_ps, nc_ps, r_ps, nr_cs, nc_cs, r_cs, label=f"Source_H{n}"
        )

        inv_tgt = tuple(Q_t.invariants())
        inv_src = tuple(Q_s.invariants())
        nr_f, nc_f, rows_f = source_complex.induced_map_dict(induced_map, n, target_complex)
        f_mat = Matrix(
            ZZ,
            nr_f,
            nc_f,
            {(r, c): v for r, cols in rows_f.items() for c, v in cols.items()},
            sparse=True,
        )

        gens_out = []
        for idx, g in enumerate(Q_t.gens()):
            v_full = lift_to_full(g.lift(), fcT_t, pivT_t, fc_t, nr_f)
            w = list(v_full * f_mat)
            for pc, pv, pcols in piv_s:
                if w[pc] != 0:
                    fac = w[pc] * pv
                    for c, v in pcols.items():
                        w[c] -= fac * v
            w_free_cT = vector(ZZ, [w[fc_s[c]] for c in fcT_s])
            coords = [int(x) for x in Q_s.coordinate_vector(Q_s(w_free_cT))]
            gens_out.append((int(inv_tgt[idx]), coords))

        results[n] = {
            "target_invariants": inv_tgt,
            "source_invariants": inv_src,
            "gens": gens_out,
        }
    return results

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
