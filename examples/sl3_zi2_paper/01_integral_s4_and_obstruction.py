"""Reproduce integral s=0..6 E_1 table, Henn's s=3 check, s=4 induced maps, and 2-local obstruction.

Uses only `arithcohom.gcomplex` and `arithcohom.unit_pivot` in pure SageMath (no hardcoded matrices).
"""
import os
import sys
import time
from sage.all import ZZ, Matrix, vector

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts, lift_to_full


def _embed_3x3_to_6x6_key(mat3, invert=False):
    M3 = Matrix(ZZ, mat3)
    if invert:
        M3 = M3.inverse()
    M6 = Matrix(ZZ, 6, 6, 0)
    for r in range(3):
        for c in range(3):
            v = int(M3[r, c])
            M6[2 * r, 2 * c] = v
            M6[2 * r + 1, 2 * c + 1] = v
    return mat_to_key(M6)


def in_gamma1(k):
    """Column 0 == (1, 0, 0)^T mod (1+i)."""
    return ((k[0] + k[1]) & 1) == 1 and ((k[12] + k[13]) & 1) == 0 and ((k[24] + k[25]) & 1) == 0


def in_gamma1p(k):
    """Row 2 == (0, 0, 1) mod (1+i) (conjugate parabolic)."""
    return ((k[24] + k[25]) & 1) == 0 and ((k[26] + k[27]) & 1) == 0 and ((k[28] + k[29]) & 1) == 1


def in_gamma2(k):
    """Gamma_1 and entry (2, 1) == 0 mod (1+i)."""
    return in_gamma1(k) and ((k[26] + k[27]) & 1) == 0


def induced_map_coords(Q_t, fc_t, piv_t, fcT_t, pivT_t, nr_f, nc_f, rows_f, Q_s, fc_s, piv_s, fcT_s):
    f_mat = Matrix(
        ZZ, nr_f, nc_f, {(r, c): v for r, cols in rows_f.items() for c, v in cols.items()}, sparse=True
    )
    out = []
    for g in Q_t.gens():
        v_full = lift_to_full(g.lift(), fcT_t, pivT_t, fc_t, nr_f)
        w = list(v_full * f_mat)
        for pc, pv, pcols in piv_s:
            if w[pc] != 0:
                fac = w[pc] * pv
                for c, v in pcols.items():
                    w[c] -= fac * v
        w_free_cT = vector(ZZ, [w[fc_s[c]] for c in fcT_s])
        out.append((g.additive_order(), list(Q_s.coordinate_vector(Q_s(w_free_cT)))))
    return out


def main():
    t0 = time.time()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    C0 = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_zi2", "SL3ON"))
    print(f"Gamma_0 dims: {[C0.dimension(d) for d in range(C0.max_dim() + 1)]}", flush=True)

    reps1 = [_embed_3x3_to_6x6_key(m, invert=True) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [1, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, 1], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    ]]
    reps1p = [_embed_3x3_to_6x6_key(m, invert=False) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [0, 1, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 1, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, 1], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    ]]
    reps2 = [_embed_3x3_to_6x6_key(m, invert=True) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 1, 1]],
    ]]

    C1, f01 = C0.induce_subgroup(reps1, in_gamma1)
    C1p, f01p = C0.induce_subgroup(reps1p, in_gamma1p)
    C2, f12 = C1.induce_subgroup(reps2, in_gamma2)

    def solve_hs(C, s, label):
        nr_p, nc_p, r_p = C.cochain_boundary_dict(s - 1) if s > 0 else (0, C.dimension(0), {})
        nr_c, nc_c, r_c = C.cochain_boundary_dict(s) if s < C.max_dim() else (C.dimension(s), 0, {})
        return compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=label)

    # Full integral E_1 table for Gamma_0, Gamma_1, Gamma_2 (s = 0..6)
    print("\n=== Full Integral E_1 Table (s = 0..6) ===", flush=True)
    for name, C in [("Gamma_0", C0), ("Gamma_1", C1), ("Gamma_2", C2)]:
        invs = {}
        for s in range(C.max_dim() + 1):
            _, _, _, _, Qs = solve_hs(C, s, f"{name} H^{s}")
            invs[s] = tuple(Qs.invariants())
        print(f"{name} H^*(Z): {invs}", flush=True)

    # Henn's s = 3 prediction: H^3(Gamma_0) -> H^3(Gamma_1) and H^3(Gamma_0) -> H^3(Gamma_1')
    fc0_3, piv0_3, fcT0_3, pivT0_3, Q0_3 = solve_hs(C0, 3, "Gamma_0 H^3")
    fc1_3, piv1_3, fcT1_3, pivT1_3, Q1_3 = solve_hs(C1, 3, "Gamma_1 H^3")
    fc1p_3, piv1p_3, fcT1p_3, pivT1p_3, Q1p_3 = solve_hs(C1p, 3, "Gamma_1' H^3")
    assert tuple(Q0_3.invariants()) == (0,) and tuple(Q1_3.invariants()) == (0,) and tuple(Q1p_3.invariants()) == (0,)
    nr_f01_3, nc_f01_3, rows_f01_3 = C1.induced_map_dict(f01, 3, C0)
    nr_f01p_3, nc_f01p_3, rows_f01p_3 = C1p.induced_map_dict(f01p, 3, C0)
    img01_3 = induced_map_coords(Q0_3, fc0_3, piv0_3, fcT0_3, pivT0_3, nr_f01_3, nc_f01_3, rows_f01_3, Q1_3, fc1_3, piv1_3, fcT1_3)
    img01p_3 = induced_map_coords(Q0_3, fc0_3, piv0_3, fcT0_3, pivT0_3, nr_f01p_3, nc_f01p_3, rows_f01p_3, Q1p_3, fc1p_3, piv1p_3, fcT1p_3)
    print(f"\nHenn's s=3 check: H^3(Gamma_0)->H^3(Gamma_1) = {img01_3}, H^3(Gamma_0)->H^3(Gamma_1') = {img01p_3}", flush=True)
    assert abs(img01_3[0][1][0]) == 1 and abs(img01p_3[0][1][0]) == 1

    # s = 4 invariants and induced maps
    fc0, piv0, fcT0, pivT0, Q0 = solve_hs(C0, 4, "Gamma_0 H^4")
    fc1, piv1, fcT1, pivT1, Q1 = solve_hs(C1, 4, "Gamma_1 H^4")
    fc1p, piv1p, fcT1p, pivT1p, Q1p = solve_hs(C1p, 4, "Gamma_1' H^4")
    fc2, piv2, fcT2, pivT2, Q2 = solve_hs(C2, 4, "Gamma_2 H^4")

    assert tuple(Q0.invariants()) == (24, 0)
    assert tuple(Q1.invariants()) == (8, 8, 24, 0, 0, 0)
    assert tuple(Q1p.invariants()) == (8, 8, 24, 0, 0, 0)
    assert tuple(Q2.invariants()) == (4, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0)

    nr_f01, nc_f01, rows_f01 = C1.induced_map_dict(f01, 4, C0)
    img01 = induced_map_coords(Q0, fc0, piv0, fcT0, pivT0, nr_f01, nc_f01, rows_f01, Q1, fc1, piv1, fcT1)
    print("\nH^4(Gamma_0) -> H^4(Gamma_1):", img01, flush=True)

    nr_f01p, nc_f01p, rows_f01p = C1p.induced_map_dict(f01p, 4, C0)
    img01p = induced_map_coords(Q0, fc0, piv0, fcT0, pivT0, nr_f01p, nc_f01p, rows_f01p, Q1p, fc1p, piv1p, fcT1p)
    print("H^4(Gamma_0) -> H^4(Gamma_1'):", img01p, flush=True)

    nr_f12, nc_f12, rows_f12 = C2.induced_map_dict(f12, 4, C1)
    img12 = induced_map_coords(Q1, fc1, piv1, fcT1, pivT1, nr_f12, nc_f12, rows_f12, Q2, fc2, piv2, fcT2)
    print("H^4(Gamma_1) -> H^4(Gamma_2):", img12[:3], flush=True)

    # 2-local s=4 obstruction (derived purely from computed Q0, Q1, Q2, img01, img01p, img12)
    def _two_adic_length(invs):
        total = 0
        for d in invs:
            if d > 0:
                while d % 2 == 0:
                    total += 1
                    d //= 2
        return total

    len0 = 3 * _two_adic_length(Q0.invariants())
    len1 = 3 * _two_adic_length(Q1.invariants())
    len2 = _two_adic_length(Q2.invariants())
    chi2_tors = len0 - len1 + len2
    z4_coords_tors = [coords[0] % 4 for _, coords in img12[:3]]
    assert all(c % 2 == 0 for c in z4_coords_tors), f"Expected even Z/4 coords, got {z4_coords_tors}"
    assert chi2_tors == -1, f"Expected chi2_tors = -1, got {chi2_tors}"

    a_free = img01[1][1][3:]
    b_free_p = img01p[1][1][3:]
    assert any(a_free) and any(b_free_p)
    print(f"\n2-local s=4 obstruction (purely computed):", flush=True)
    print(f"  chi_2(C^*_tors) = {len0} - {len1} + {len2} = {chi2_tors}", flush=True)
    print(f"  Z/4-coords of H^4(Gamma_1)_tors -> H^4(Gamma_2): {z4_coords_tors} (all in 2Z/4 => |H^2| >= 2, |H^1| >= 4)", flush=True)
    print(f"  Free images (nonzero): A_free={a_free}, B_free'={b_free_p}", flush=True)
    print(f"PASSED in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
