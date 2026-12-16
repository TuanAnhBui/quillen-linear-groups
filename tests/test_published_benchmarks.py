"""Fast regression suite verifying `arithcohom` against published benchmarks and UCT/Euler invariants.

Tests:
1. SL_3(Z[1/p]) for p = 2, 3, 5, 7 on `SL3Zh`: integral cohomology, mod-p cohomology,
   Universal Coefficient Theorem (UCT) consistency, Euler characteristics, p-torsion
   subcomplexes X_s(p), and Morse coreduction Euler invariance.
2. Weiss (2007) GL_2(Z[i, 1/2]) / SL_3(Z[i, 1/2]) centralizer intersection series and
   T_3(R) rtimes S_3 LHS spectral-sequence cohomology.
"""
import os
import sys
from sage.all import GF, ZZ, Matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arithcohom.centralizers import gl3_centralizer_intersection, sl3_centralizer_intersection
from arithcohom.e2_analysis import twisted_mod_p_cohomology
from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from arithcohom.morse import coreduction_from_gcomplex
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts


def _uct_dim_fp(invs_n, invs_np1, p):
    """Expected dim_{F_p} H^n(X; F_p) from integral invariants H^n(Z), H^{n+1}(Z)."""
    rk_free_n = sum(1 for d in invs_n if d == 0)
    rk_tor_n = sum(1 for d in invs_n if d > 0 and d % p == 0)
    rk_tor_np1 = sum(1 for d in invs_np1 if d > 0 and d % p == 0)
    return rk_free_n + rk_tor_n + rk_tor_np1


def _make_reps1(p):
    mats = [[[1, 0, 0], [a, 1, 0], [b, 0, 1]] for a in range(p) for b in range(p)]
    mats += [[[0, 0, 1], [1, 0, 0], [a, 1, 0]] for a in range(p)]
    mats.append([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return [mat_to_key(Matrix(ZZ, m).inverse()) for m in mats]


def _make_reps2(p):
    mats = [[[1, 0, 0], [0, 1, 0], [0, a, 1]] for a in range(p)]
    mats.append([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    return [mat_to_key(Matrix(ZZ, m).inverse()) for m in mats]


def test_sl3_zp_benchmarks():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    C0 = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_zi2", "SL3Zh"))
    assert [C0.dimension(d) for d in range(4)] == [5, 8, 5, 1]

    expected = {
        2: {
            "g1_h3": (),
            "g2_h3": (0,),
            "xs_totals": (17, 51),
        },
        3: {
            "g1_h3": (),
            "g2_h3": (0,),
            "xs_totals": (6, 8, 10),
        },
        5: {
            "g1_h3": (2,),
            "g2_h3": (2, 2, 2, 4, 0),
            "xs_totals": (0, 0, 0),
        },
        7: {
            "g1_h3": (3,),
            "g2_h3": (3, 3, 3, 3, 6, 0),
            "xs_totals": (0, 0, 0),
        },
    }

    for p, exp in expected.items():
        in_g1 = lambda k, p=p: (k[3] % p == 0) and (k[6] % p == 0)
        in_g2 = lambda k, p=p, f1=in_g1: f1(k) and (k[7] % p == 0)

        C1, f01 = C0.induce_subgroup(_make_reps1(p), in_g1)
        C2, f12 = C1.induce_subgroup(_make_reps2(p), in_g2)

        # Integral cohomology + Euler characteristic check
        all_invs = {}
        for name, C in [("G0", C0), ("G1", C1), ("G2", C2)]:
            invs = {}
            for s in range(4):
                nr_p, nc_p, r_p = C.cochain_boundary_dict(s - 1) if s > 0 else (0, C.dimension(0), {})
                nr_c, nc_c, r_c = C.cochain_boundary_dict(s) if s < 3 else (C.dimension(s), 0, {})
                _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"p{p}_{name}_H{s}")
                invs[s] = tuple(Qs.invariants())
            all_invs[name] = invs

            chi_cells = sum(((-1) ** d) * C.dimension(d) for d in range(4))
            chi_cohom = sum(((-1) ** d) * sum(1 for x in invs[d] if x == 0) for d in range(4))
            assert chi_cells == chi_cohom, f"Euler mismatch for p={p}, {name}: {chi_cells} != {chi_cohom}"

        assert all_invs["G0"] == {0: (0,), 1: (), 2: (), 3: ()}
        assert all_invs["G1"][3] == exp["g1_h3"]
        assert all_invs["G2"][3] == exp["g2_h3"]

        # UCT consistency against mod-p solver
        res01 = induced_map_mod_p_from_gcomplex(C1, C0, f01, p=p, degrees=[0, 1, 2, 3])
        res12 = induced_map_mod_p_from_gcomplex(C2, C1, f12, p=p, degrees=[0, 1, 2, 3])
        for s in range(4):
            assert res01[s]["target_dim"] == _uct_dim_fp(all_invs["G0"][s], all_invs["G0"].get(s + 1, ()), p)
            assert res01[s]["source_dim"] == _uct_dim_fp(all_invs["G1"][s], all_invs["G1"].get(s + 1, ()), p)
            assert res12[s]["source_dim"] == _uct_dim_fp(all_invs["G2"][s], all_invs["G2"].get(s + 1, ()), p)

        # p-torsion subcomplexes
        xs_tots = tuple(sum(C.torsion_subcomplex(p)[0].dimension(d) for d in range(4)) for C in (C0, C1, C2))
        assert xs_tots[:len(exp["xs_totals"])] == exp["xs_totals"]

        # Morse coreduction preserves Euler characteristic
        crit2, _ = coreduction_from_gcomplex(C2)
        chi_crit = sum(((-1) ** d) * len(crit2[d]) for d in range(4))
        chi_orig = sum(((-1) ** d) * C2.dimension(d) for d in range(4))
        assert chi_crit == chi_orig


def test_centralizers_and_lhs_benchmarks():
    assert sl3_centralizer_intersection(max_deg=12) == [1, 0, 0, 2, 1, 2, 2, 2, 5, 4, 3, 6, 7]
    assert gl3_centralizer_intersection(max_deg=8) == [1, 2, 2, 4, 7, 10, 14, 18, 25]

    F2 = GF(2)
    I2 = ((1, 0), (0, 1))
    s12 = ((0, 1), (1, 0))
    c123 = ((-1, 1), (-1, 0))

    def mul2(A, B):
        return (
            (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
            (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
        )

    s3 = [I2]
    q = [I2]
    while q:
        cur = q.pop()
        for gen in (s12, c123):
            nxt = mul2(cur, gen)
            if nxt not in s3:
                s3.append(nxt)
                q.append(nxt)

    elts = [(a, b, pm) for pm in s3 for a in range(4) for b in range(4)]
    idx_map = {e: idx for idx, e in enumerate(elts)}
    N = len(elts)
    mul_table = [
        [
            idx_map[((a1 + p1[0][0] * a2 + p1[0][1] * b2) % 4, (b1 + p1[1][0] * a2 + p1[1][1] * b2) % 4, mul2(p1, p2))]
            for a2, b2, p2 in elts
        ]
        for a1, b1, p1 in elts
    ]
    act_f2 = [Matrix(F2, 1, 1, [1])] * N
    act_f2_2 = [
        Matrix(F2, 2, 2, [pm[0][0] % 2, pm[0][1] % 2, pm[1][0] % 2, pm[1][1] % 2])
        for (_, _, pm) in elts
    ]

    d_q02 = twisted_mod_p_cohomology(N, mul_table, act_f2, p=2, max_deg=4)
    d_q1 = twisted_mod_p_cohomology(N, mul_table, act_f2_2, p=2, max_deg=4)
    d_lhs = [d_q02[n] + (d_q1[n - 1] if n >= 1 else 0) + (d_q02[n - 2] if n >= 2 else 0) for n in range(5)]
    assert d_q02 == [1, 1, 2, 3, 3]
    assert d_q1 == [0, 1, 1, 1, 2]
    assert d_lhs == [1, 1, 4, 5, 6]


if __name__ == "__main__":
    test_sl3_zp_benchmarks()
    test_centralizers_and_lhs_benchmarks()
    print("test_published_benchmarks: PASSED")
