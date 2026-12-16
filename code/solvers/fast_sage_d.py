import re
import time
from sage.all import GF, Matrix

HEADER_RE = re.compile(r'(\w+)\s*=\s*Matrix\(GF\((\d+)\),(\d+),(\d+),sparse\s*=\s*True\)')
ENTRY_RE = re.compile(r'\[(\d+),(\d+)\]\s*=\s*(\d+)')

def load_sage_dense_gf2(path):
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
    """Return (W_ech, B_mat, cohom_dim) for H^n = left_kernel(d_curr) / image(d_prev)."""
    V = d_curr.left_kernel_matrix()
    V.echelonize()
    piv_V = list(V.pivots())

    d_prev.echelonize()
    rk_W = d_prev.rank()
    W_ech = d_prev[:rk_W, :]
    piv_W = set(d_prev.pivots())

    keep_rows = [idx for idx, pc in enumerate(piv_V) if pc not in piv_W]
    B_mat = V[keep_rows, :] if keep_rows else Matrix(GF(2), 0, V.ncols(), sparse=False)
    return W_ech, B_mat, len(keep_rows)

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
