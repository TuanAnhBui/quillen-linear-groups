"""Exploratory experiments for SL_3(O_{K,S}) over Q(sqrt(-2)) and Q(zeta_3).

Loads HAP GL_3(O_K) complexes (GL3O-2HAP.gz, GL3O-3HAP.gz), induces SL_3(O_K)
and the Bruhat-Tits congruence subgroups Gamma_1, Gamma_2, and computes
integral cohomologies (on orientable cells) and mod-l cohomologies.
"""
import os
import sys
import time
from sage.all import GF, ZZ, Matrix, QuadraticField

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts


def _embed_3x3_mat(mat3, w_mat):
    """Embed a 3x3 matrix over Z[w] (given as pairs (a, b)) into GL_6(Z)."""
    M6 = Matrix(ZZ, 6, 6, 0)
    for r in range(3):
        for c in range(3):
            a, b = mat3[r][c]
            M6[2 * r, 2 * c] = a + b * int(w_mat[0, 0])
            M6[2 * r, 2 * c + 1] = b * int(w_mat[0, 1])
            M6[2 * r + 1, 2 * c] = b * int(w_mat[1, 0])
            M6[2 * r + 1, 2 * c + 1] = a + b * int(w_mat[1, 1])
    return M6


def _unembed(k, w):
    return Matrix(w.parent(), 3, 3, [k[2 * r * 6 + 2 * c] + k[2 * r * 6 + 2 * c + 1] * w for r in range(3) for c in range(3)])


def _solve_all_degrees(C, label, orientable_only=True):
    invs = {}
    for s in range(C.max_dim() + 1):
        nr_p, nc_p, r_p = (
            C.cochain_boundary_dict(s - 1, orientable_only=orientable_only)
            if s > 0
            else (0, len(C.orientable_indices(0)) if orientable_only else C.dimension(0), {})
        )
        nr_c, nc_c, r_c = (
            C.cochain_boundary_dict(s, orientable_only=orientable_only)
            if s < C.max_dim()
            else (len(C.orientable_indices(s)) if orientable_only else C.dimension(s), 0, {})
        )
        _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"{label}_H{s}")
        invs[s] = tuple(Qs.invariants())
    return invs


def _solve_mod_p_all(C, p):
    F = GF(p)
    orient_only = (p != 2)
    dims = []
    ranks = []
    for d in range(C.max_dim()):
        nr, nc, rows = C.cochain_boundary_dict(d, orientable_only=orient_only)
        M = Matrix(F, nr, nc, {(r, c): v % p for r, cols in rows.items() for c, v in cols.items()}, sparse=False)
        ranks.append(M.rank())
    for s in range(C.max_dim() + 1):
        dim_s = len(C.orientable_indices(s)) if orient_only else C.dimension(s)
        rk_prev = ranks[s - 1] if s > 0 else 0
        rk_curr = ranks[s] if s < C.max_dim() else 0
        dims.append(dim_s - rk_prev - rk_curr)
    return dims


def make_int_reps1(p):
    mats = [[[1, 0, 0], [a, 1, 0], [b, 0, 1]] for a in range(p) for b in range(p)]
    mats += [[[0, 0, 1], [1, 0, 0], [a, 1, 0]] for a in range(p)]
    mats.append([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return [mat_to_key(Matrix(ZZ, [[int(x) for x in row] for row in Matrix(ZZ, m).inverse()]).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))) for m in mats]


def make_int_reps2(p):
    mats = [[[1, 0, 0], [0, 1, 0], [0, a, 1]] for a in range(p)]
    mats.append([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    return [mat_to_key(Matrix(ZZ, [[int(x) for x in row] for row in Matrix(ZZ, m).inverse()]).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))) for m in mats]


def run_sqrt_minus_2(repo_root):
    t0 = time.time()
    print("\n==================== SL_3(Z[sqrt(-2), 1/2]) (l = 2) ====================", flush=True)
    K = QuadraticField(-2, "w")
    w = K.gen()
    G = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_imag_quad", "GL3O-2HAP.gz"))

    I6 = Matrix(ZZ, 6, 6, 1)
    D6 = Matrix(ZZ, 3, 3, [-1, 0, 0, 0, 1, 0, 0, 0, 1]).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))
    C0, _ = G.induce_subgroup([mat_to_key(I6), mat_to_key(D6)], lambda k: _unembed(k, w).det() == 1)

    in_g1 = lambda k: (k[12] & 1 == 0) and (k[24] & 1 == 0)
    in_g2 = lambda k: in_g1(k) and (k[26] & 1 == 0)

    C1, _ = C0.induce_subgroup(make_int_reps1(2), in_g1)
    C2, _ = C1.induce_subgroup(make_int_reps2(2), in_g2)

    for name, C in [("Gamma_0", C0), ("Gamma_1", C1), ("Gamma_2", C2)]:
        dims = [C.dimension(d) for d in range(C.max_dim() + 1)]
        odims = [len(C.orientable_indices(d)) for d in range(C.max_dim() + 1)]
        non_rot = sum(dims) - sum(odims)
        invs = _solve_all_degrees(C, name, orientable_only=True)
        f2_dims = _solve_mod_p_all(C, 2)
        print(f"  {name}: dims={dims} (non_rot={non_rot}), orient_H*(Z)={invs}, H*(F_2)={f2_dims}", flush=True)
    print(f"  Completed Q(sqrt(-2)) in {time.time() - t0:.2f}s", flush=True)


def run_zeta3(repo_root):
    t0 = time.time()
    print("\n==================== SL_3(Z[zeta_3, 1/3]) (l = 3) & SL_3(Z[zeta_3, 1/2]) (l = 2) ====================", flush=True)
    # w^2 - w + 1 = 0 => w = (1 + sqrt(-3))/2, w^6 = 1
    K = QuadraticField(-3, "s3")
    w = (1 + K.gen()) / 2
    w_mat = Matrix(ZZ, [[0, 1], [-1, 1]])

    G = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_imag_quad", "GL3O-3HAP.gz"))
    units = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    reps_sl = [
        mat_to_key(_embed_3x3_mat([[u, (0, 0), (0, 0)], [(0, 0), (1, 0), (0, 0)], [(0, 0), (0, 0), (1, 0)]], w_mat).inverse())
        for u in units
    ]
    C0, _ = G.induce_subgroup(reps_sl, lambda k: _unembed(k, w).det() == 1)

    # Case A: l = 3 (ramified: 1 + w, so a + bw mod (1+w) == (a - b) mod 3)
    in_g1_3 = lambda k: ((k[12] - k[13]) % 3 == 0) and ((k[24] - k[25]) % 3 == 0)
    in_g2_3 = lambda k: in_g1_3(k) and ((k[26] - k[27]) % 3 == 0)
    C1_3, _ = C0.induce_subgroup(make_int_reps1(3), in_g1_3)
    C2_3, _ = C1_3.induce_subgroup(make_int_reps2(3), in_g2_3)
    print("  -- l = 3 (Z[zeta_3, 1/3]) --", flush=True)
    for name, C in [("Gamma_0", C0), ("Gamma_1(3)", C1_3), ("Gamma_2(3)", C2_3)]:
        dims = [C.dimension(d) for d in range(C.max_dim() + 1)]
        odims = [len(C.orientable_indices(d)) for d in range(C.max_dim() + 1)]
        invs = _solve_all_degrees(C, name, orientable_only=True)
        f3_dims = _solve_mod_p_all(C, 3)
        print(f"    {name}: dims={dims} (non_rot={sum(dims)-sum(odims)}), orient_H*(Z)={invs}, H*(F_3)={f3_dims}", flush=True)

    # Case B: l = 2 (inert: F_4, a + bw mod 2)
    f4_elts = [(0, 0), (1, 0), (0, 1), (1, 1)]
    reps1_2 = []
    for a in f4_elts:
        for b in f4_elts:
            M = _embed_3x3_mat([[(1, 0), (0, 0), (0, 0)], [a, (1, 0), (0, 0)], [b, (0, 0), (1, 0)]], w_mat)
            reps1_2.append(mat_to_key(M.inverse()))
    for a in f4_elts:
        M = _embed_3x3_mat([[(0, 0), (0, 0), (1, 0)], [(1, 0), (0, 0), (0, 0)], [a, (1, 0), (0, 0)]], w_mat)
        reps1_2.append(mat_to_key(M.inverse()))
    reps1_2.append(mat_to_key(_embed_3x3_mat([[(0, 0), (1, 0), (0, 0)], [(0, 0), (0, 0), (1, 0)], [(1, 0), (0, 0), (0, 0)]], w_mat).inverse()))

    reps2_2 = [
        mat_to_key(_embed_3x3_mat([[(1, 0), (0, 0), (0, 0)], [(0, 0), (1, 0), (0, 0)], [(0, 0), a, (1, 0)]], w_mat).inverse())
        for a in f4_elts
    ]
    reps2_2.append(mat_to_key(_embed_3x3_mat([[(1, 0), (0, 0), (0, 0)], [(0, 0), (0, 0), (-1, 0)], [(0, 0), (1, 0), (0, 0)]], w_mat).inverse()))

    in_g1_2 = lambda k: (k[12] & 1 == 0) and (k[13] & 1 == 0) and (k[24] & 1 == 0) and (k[25] & 1 == 0)
    in_g2_2 = lambda k: in_g1_2(k) and (k[26] & 1 == 0) and (k[27] & 1 == 0)
    C1_2, _ = C0.induce_subgroup(reps1_2, in_g1_2)
    C2_2, _ = C1_2.induce_subgroup(reps2_2, in_g2_2)
    print("  -- l = 2 (Z[zeta_3, 1/2]) --", flush=True)
    for name, C in [("Gamma_1(2)", C1_2), ("Gamma_2(2)", C2_2)]:
        dims = [C.dimension(d) for d in range(C.max_dim() + 1)]
        odims = [len(C.orientable_indices(d)) for d in range(C.max_dim() + 1)]
        invs = _solve_all_degrees(C, name, orientable_only=True)
        f2_dims = _solve_mod_p_all(C, 2)
        print(f"    {name}: dims={dims} (non_rot={sum(dims)-sum(odims)}), orient_H*(Z)={invs}, H*(F_2)={f2_dims}", flush=True)

    print(f"  Completed Q(zeta_3) in {time.time() - t0:.2f}s", flush=True)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    run_sqrt_minus_2(repo_root)
    run_zeta3(repo_root)


if __name__ == "__main__":
    main()
