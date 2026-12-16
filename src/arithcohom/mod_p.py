"""Mod-p M4RI cellular cohomology and induced differential matrix solver."""
import re
import time
from sage.all import GF, Matrix

HEADER_RE = re.compile(r'(\w+)\s*=\s*Matrix\(GF\((\d+)\),(\d+),(\d+),sparse\s*=\s*True\)')
ENTRY_RE = re.compile(r'\[(\d+),(\d+)\]\s*=\s*(\d+)')

def load_sage_dense_gf2(path):
    """Load a sparse GF(p) Sage matrix export into a dense M4RI matrix.

    Args:
        path: Path to a `.sage` file containing `Matrix(GF(p), nrows, ncols, sparse=True)`.

    Returns:
        Dense Sage `Matrix(GF(p), nrows, ncols)`.
    """
    t0 = time.time()
    mat = None
    nnz = 0
    with open(path, 'r') as fh:
        for line in fh:
            if mat is None:
                m = HEADER_RE.search(line)
                if m:
                    p = int(m.group(2))
                    nrows = int(m.group(3))
                    ncols = int(m.group(4))
                    mat = Matrix(GF(p), nrows, ncols, sparse=False)
                continue
            for m in ENTRY_RE.finditer(line):
                v = int(m.group(3)) % p
                if v:
                    mat[int(m.group(1)), int(m.group(2))] = v
                    nnz += 1
    print(f"  Loaded {path} ({nrows}x{ncols}, nnz={nnz}) in {time.time()-t0:.2f}s", flush=True)
    return mat

def cohom_basis_m4ri(d_prev, d_curr):
    """Compute mod-p cohomology basis for H^n = ker_left(d_curr) / im(d_prev).

    Args:
        d_prev: Dense matrix representing d^{n-1} (row space = coboundaries).
        d_curr: Dense matrix representing d^n (left kernel = cocycles).

    Returns:
        Tuple `(W_ech, B_mat, cohom_dim)` where `W_ech` is the echelonized
        coboundary basis and `B_mat` is a complementary cocycle basis.
    """
    V = d_curr.left_kernel_matrix().__copy__()
    V.echelonize()
    piv_V = list(V.pivots())

    d_prev = d_prev.__copy__()
    d_prev.echelonize()
    rk_W = d_prev.rank()
    W_ech = d_prev[:rk_W, :]
    piv_W = set(d_prev.pivots())

    # Cocycle pivots absent from coboundary pivots form a basis of H^n.
    keep_rows = [idx for idx, pc in enumerate(piv_V) if pc not in piv_W]
    B_mat = V[keep_rows, :] if keep_rows else Matrix(d_curr.base_ring(), 0, V.ncols(), sparse=False)
    return W_ech, B_mat, len(keep_rows)


def reduce_image_gf2_sparse(nrows, ncols, rows_dict):
    """Eliminate rows over GF(2) using Markowitz min-fill sparse XOR pivoting.

    Args:
        nrows: Number of rows.
        ncols: Number of columns.
        rows_dict: Sparse row dict `{row_idx: {col_idx: int_val}}`.

    Returns:
        Tuple `(pivot_rows, residual_rows)` where `pivot_rows` is a list of
        `(pivot_col, col_set)` and `residual_rows` is `{row_idx: col_set}`.
    """
    import heapq

    rows = {}
    col_rows = {}
    for r, cols in rows_dict.items():
        s = {c for c, v in cols.items() if v & 1}
        if s:
            rows[r] = s
            for c in s:
                col_rows.setdefault(c, set()).add(r)

    heap = [(len(s), r) for r, s in rows.items()]
    heapq.heapify(heap)
    pivot_rows = []

    while heap:
        deg, r = heapq.heappop(heap)
        if r not in rows:
            continue
        r_set = rows[r]
        if len(r_set) != deg:
            if r_set:
                heapq.heappush(heap, (len(r_set), r))
            continue

        # Choose pivot column with minimum column fill-in
        pc = min(r_set, key=lambda c: len(col_rows.get(c, ())))
        del rows[r]
        for c in r_set:
            col_rows[c].discard(r)
        pivot_rows.append((pc, r_set))

        targets = list(col_rows.get(pc, ()))
        for r2 in targets:
            if r2 not in rows:
                continue
            r2_set = rows[r2]
            # Symmetric difference XOR: r2_set ^= r_set
            for c in r_set:
                if c in r2_set:
                    r2_set.remove(c)
                    col_rows[c].discard(r2)
                else:
                    r2_set.add(c)
                    col_rows.setdefault(c, set()).add(r2)
            if not r2_set:
                del rows[r2]
            else:
                heapq.heappush(heap, (len(r2_set), r2))

    return pivot_rows, rows


def _cohom_gf2_compressed(nr_p, nc_p, rows_p, nr_c, nc_c, rows_c):
    """Compute compressed GF(2) cohomology basis using two-stage sparse elimination."""
    piv_p, rem_p = reduce_image_gf2_sparse(nr_p, nc_p, rows_p)
    piv_cols_set = {pc for pc, _ in piv_p}
    free_cols = [c for c in range(nc_p) if c not in piv_cols_set]
    fc_map = {c: idx for idx, c in enumerate(free_cols)}

    rows_c_T = {}
    for r, cols in rows_c.items():
        if r in fc_map:
            fr = fc_map[r]
            for c, v in cols.items():
                if v & 1:
                    rows_c_T.setdefault(c, {})[fr] = 1
    piv_cT, rem_cT = reduce_image_gf2_sparse(nc_c, len(free_cols), rows_c_T)

    piv_cT_set = {pc for pc, _ in piv_cT}
    free_cT = [c for c in range(len(free_cols)) if c not in piv_cT_set]
    fcT_map = {c: idx for idx, c in enumerate(free_cT)}

    F2 = GF(2)
    d_cT = Matrix(
        F2,
        len(free_cT),
        len(rem_cT),
        {(fcT_map[c], idx): 1 for idx, rset in enumerate(rem_cT.values()) for c in rset},
        sparse=False,
    )
    d_p = Matrix(
        F2,
        len(rem_p),
        len(free_cT),
        {(idx, fcT_map[fc_map[c]]): 1 for idx, rset in enumerate(rem_p.values()) for c in rset if fc_map[c] in fcT_map},
        sparse=False,
    )
    W_small, B_small, dim_q = cohom_basis_m4ri(d_p, d_cT)
    return free_cols, piv_p, free_cT, piv_cT, W_small, B_small, dim_q


def _lift_gf2_row(v_row, free_cT, piv_cT, free_cols, n_full):
    """Lift a GF(2) cocycle row from compressed `free_cT` coordinates to `F_2^n_full`."""
    x = [0] * len(free_cols)
    for idx, c in enumerate(free_cT):
        x[c] = int(v_row[idx]) & 1
    for pc, pset in reversed(piv_cT):
        s = 0
        for c in pset:
            if c != pc:
                s ^= x[c]
        x[pc] = s
    out = [0] * n_full
    for idx, c in enumerate(free_cols):
        out[c] = x[idx]
    return out


def induced_map_mod_p_from_gcomplex(source_complex, target_complex, induced_map, p, degrees):
    """Compute mod-p cohomology dimensions and induced maps H^n(target; GF(p)) -> H^n(source; GF(p)).

    Operates directly on `GComplex` objects in memory without intermediate `.sage` files.
    Uses two-stage sparse Markowitz elimination when `p == 2` for large complexes.

    Args:
        source_complex: Induced `GComplex` (`H \\ X`).
        target_complex: Target `GComplex` (`G \\ X`).
        induced_map: Cell-index mapping returned by `target_complex.induce_subgroup`.
        p: Prime modulus.
        degrees: Iterable of integer cohomological degrees to evaluate.

    Returns:
        Dictionary mapping each degree `n` to a dict with keys:
        `target_dim`, `source_dim`, and `matrix` (dense `dim_target x dim_source`
        matrix over `GF(p)` representing the induced map).
    """
    F = GF(p)
    results = {}
    for n in degrees:
        t_deg = time.time()
        nr_p_t, nc_p_t, r_p_t = target_complex.cochain_boundary_dict(n - 1)
        nr_c_t, nc_c_t, r_c_t = target_complex.cochain_boundary_dict(n)
        nr_p_s, nc_p_s, r_p_s = source_complex.cochain_boundary_dict(n - 1)
        nr_c_s, nc_c_s, r_c_s = source_complex.cochain_boundary_dict(n)

        if p == 2:
            fc_t, _, fcT_t, pivT_t, _, B_D, dim_D = _cohom_gf2_compressed(
                nr_p_t, nc_p_t, r_p_t, nr_c_t, nc_c_t, r_c_t
            )
            fc_s, piv_s, fcT_s, _, W_C, B_C, dim_C = _cohom_gf2_compressed(
                nr_p_s, nc_p_s, r_p_s, nr_c_s, nc_c_s, r_c_s
            )
            if dim_D == 0 or dim_C == 0:
                mat = Matrix(F, dim_D, dim_C, sparse=False)
            else:
                nr_f, nc_f, rows_f = source_complex.induced_map_dict(induced_map, n, target_complex)
                L_rows = []
                for r_idx in range(dim_D):
                    v_full = _lift_gf2_row(B_D[r_idx], fcT_t, pivT_t, fc_t, nr_f)
                    w = [0] * nc_f
                    for r, val in enumerate(v_full):
                        if val and r in rows_f:
                            for c, fv in rows_f[r].items():
                                if fv & 1:
                                    w[c] ^= 1
                    for pc, pset in piv_s:
                        if w[pc]:
                            for c in pset:
                                w[c] ^= 1
                    L_rows.append([w[fc_s[c]] for c in fcT_s])
                L_mat = Matrix(F, dim_D, len(fcT_s), L_rows, sparse=False)
                A = W_C.stack(B_C)
                sol = A.solve_left(L_mat)
                mat = sol[:, -dim_C:]
        else:
            N_prev = target_complex.cochain_sage_matrix(n - 1, ring=F).dense_matrix()
            N_curr = target_complex.cochain_sage_matrix(n, ring=F).dense_matrix()
            _, B_D, dim_D = cohom_basis_m4ri(N_prev, N_curr)
            del N_prev, N_curr

            M_prev = source_complex.cochain_sage_matrix(n - 1, ring=F).dense_matrix()
            M_curr = source_complex.cochain_sage_matrix(n, ring=F).dense_matrix()
            W_C, B_C, dim_C = cohom_basis_m4ri(M_prev, M_curr)
            del M_prev, M_curr

            if dim_D == 0 or dim_C == 0:
                mat = Matrix(F, dim_D, dim_C, sparse=False)
            else:
                nr_f, nc_f, rows_f = source_complex.induced_map_dict(induced_map, n, target_complex)
                f_n = Matrix(F, nr_f, nc_f, {(r, c): v % p for r, cols in rows_f.items() for c, v in cols.items()}, sparse=False)
                L_mat = B_D * f_n
                del f_n
                A = W_C.stack(B_C)
                sol = A.solve_left(L_mat)
                mat = sol[:, -dim_C:]
                del A, sol, L_mat

        print(f"  [GF({p}) deg {n}] H^{n}(target)={dim_D}, H^{n}(source)={dim_C}, rank={mat.rank()} in {time.time()-t_deg:.2f}s", flush=True)
        results[n] = {"target_dim": dim_D, "source_dim": dim_C, "matrix": mat}
    return results


if __name__ == "__main__":
    import os, sys
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "./results/sl3_zi2"
    os.makedirs(out_dir, exist_ok=True)

    for n in [2, 3, 4, 5]:
        t_deg = time.time()
        print(f"=== Degree {n} ===", flush=True)
        N_prev = load_sage_dense_gf2(f"./tmp/D{n-1}_D{n}.sage")
        N_curr = load_sage_dense_gf2(f"./tmp/D{n}_D{n+1}.sage")

        t0 = time.time()
        _, B_D, dim_D = cohom_basis_m4ri(N_prev, N_curr)
        print(f"  D cohomology dim={dim_D} in {time.time()-t0:.2f}s", flush=True)
        del N_prev, N_curr

        if dim_D == 0:
            out_path = os.path.join(out_dir, f"d{n}.g")
            with open(out_path, "w") as out:
                out.write("return [];")
            print(f"  Wrote {out_path} (0x0) in {time.time()-t_deg:.2f}s total", flush=True)
            continue

        f_n = load_sage_dense_gf2(f"./tmp/f{n}.sage")
        L_mat = B_D * f_n
        del B_D, f_n

        M_prev = load_sage_dense_gf2(f"./tmp/C{n-1}_C{n}.sage")
        M_curr = load_sage_dense_gf2(f"./tmp/C{n}_C{n+1}.sage")
        t0 = time.time()
        W_C, B_C, dim_C = cohom_basis_m4ri(M_prev, M_curr)
        print(f"  C cohomology dim={dim_C} in {time.time()-t0:.2f}s", flush=True)
        del M_prev, M_curr

        A = W_C.stack(B_C)
        del W_C, B_C
        sol = A.solve_left(L_mat)
        coords = sol[:, -dim_C:]
        LL = [[int(coords[r, c]) for c in range(dim_C)] for r in range(dim_D)]
        del A, sol, coords, L_mat

        out_path = os.path.join(out_dir, f"d{n}.g")
        with open(out_path, "w") as out:
            out.write("return " + str(LL) + ";")
        print(f"  Wrote {out_path} ({dim_D}x{dim_C}) in {time.time()-t_deg:.2f}s total", flush=True)
