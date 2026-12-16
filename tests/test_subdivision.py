"""Unit tests and result checks for `arithcohom.subdivision.rigid_facets_subdivision`."""
import os
import sys
from sage.all import GF, ZZ, Matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arithcohom.gcomplex import GComplex, mat_to_key
from arithcohom.subdivision import rigid_facets_subdivision
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts


def _check_d_squared_zero(C):
    for d in range(C.max_dim()):
        nr_p, nc_p, r_p = C.cochain_boundary_dict(d)
        nr_c, nc_c, r_c = C.cochain_boundary_dict(d + 1)
        M1 = Matrix(ZZ, nr_p, nc_p, {(r, c): v for r, cols in r_p.items() for c, v in cols.items()}, sparse=True)
        M2 = Matrix(ZZ, nr_c, nc_c, {(r, c): v for r, cols in r_c.items() for c, v in cols.items()}, sparse=True)
        assert (M1 * M2).is_zero(), f"d^{d} * d^{d+1} != 0"


def _check_rigidity(C):
    for d in range(C.max_dim() + 1):
        for idx, c in enumerate(C.levels[d]):
            assert c["stab_set"] == c["rot_set"], f"Non-rot cell at ({d}, {idx})"


def test_synthetic_1d_reflection():
    I2 = mat_to_key([[1, 0], [0, 1]])
    neg = mat_to_key([[-1, 0], [0, -1]])
    levels = [
        [{"stab": [I2], "stab_set": {I2}, "rot_set": {I2}, "ifaces": [], "signs": [], "elts": []}],
        [{
            "stab": [I2, neg],
            "stab_set": {I2, neg},
            "rot_set": {I2},
            "ifaces": [0, 0],
            "signs": [-1, 1],
            "elts": [I2, neg],
        }],
    ]
    C = GComplex(2, levels)
    R = rigid_facets_subdivision(C)
    _check_rigidity(R)
    _check_d_squared_zero(R)
    assert R.dimension(0) == 2 and R.dimension(1) == 1

    nr0, nc0, r0 = R.cochain_boundary_dict(0)
    _, _, _, _, Q0 = compute_cohom_basis_from_dicts(0, 2, {}, nr0, nc0, r0, label="1D_H0")
    _, _, _, _, Q1 = compute_cohom_basis_from_dicts(nr0, nc0, r0, 1, 0, {}, label="1D_H1")
    assert tuple(Q0.invariants()) == (0,)
    assert tuple(Q1.invariants()) == ()


def test_synthetic_2d_reflection():
    I2 = mat_to_key([[1, 0], [0, 1]])
    ref = mat_to_key([[1, 0], [0, -1]])
    levels = [
        [
            {"stab": [I2, ref], "stab_set": {I2, ref}, "rot_set": {I2, ref}, "ifaces": [], "signs": [], "elts": []},
            {"stab": [I2, ref], "stab_set": {I2, ref}, "rot_set": {I2, ref}, "ifaces": [], "signs": [], "elts": []},
        ],
        [
            {
                "stab": [I2],
                "stab_set": {I2},
                "rot_set": {I2},
                "ifaces": [0, 1],
                "signs": [-1, 1],
                "elts": [I2, I2],
            },
        ],
        [
            {
                "stab": [I2, ref],
                "stab_set": {I2, ref},
                "rot_set": {I2},
                "ifaces": [0, 0],
                "signs": [1, -1],
                "elts": [I2, ref],
            },
        ],
    ]
    C = GComplex(2, levels)
    R = rigid_facets_subdivision(C)
    _check_rigidity(R)
    _check_d_squared_zero(R)
    # Euler characteristic of quotient disk R/G must be 1
    chi = sum(((-1) ** d) * R.dimension(d) for d in range(R.max_dim() + 1))
    assert chi == 1, f"Expected chi=1, got {chi}"

    nr0, nc0, r0 = R.cochain_boundary_dict(0)
    nr1, nc1, r1 = R.cochain_boundary_dict(1)
    _, _, _, _, Q0 = compute_cohom_basis_from_dicts(0, R.dimension(0), {}, nr0, nc0, r0, label="2D_H0")
    _, _, _, _, Q1 = compute_cohom_basis_from_dicts(nr0, nc0, r0, nr1, nc1, r1, label="2D_H1")
    _, _, _, _, Q2 = compute_cohom_basis_from_dicts(nr1, nc1, r1, R.dimension(2), 0, {}, label="2D_H2")
    assert tuple(Q0.invariants()) == (0,)
    assert tuple(Q1.invariants()) == ()
    assert tuple(Q2.invariants()) == ()


def test_sl3_sqrt_minus_2_rigid_subdivision():
    """Verify `rigid_facets_subdivision` on SL_3(Z[sqrt(-2)]) up to dim 4 (rigidity, d^2=0, UCT)."""
    from sage.all import QuadraticField
    from arithcohom.gcomplex import load_hap_gcomplex

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    K = QuadraticField(-2, "w")
    w = K.gen()
    G = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_imag_quad", "GL3O-2HAP.gz"))
    unembed = lambda k: Matrix(K, 3, 3, [k[2 * r * 6 + 2 * c] + k[2 * r * 6 + 2 * c + 1] * w for r in range(3) for c in range(3)])
    I6 = Matrix(ZZ, 6, 6, 1)
    D6 = Matrix(ZZ, 3, 3, [-1, 0, 0, 0, 1, 0, 0, 0, 1]).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))
    S, _ = G.induce_subgroup([mat_to_key(I6), mat_to_key(D6)], lambda k: unembed(k).det() == 1)

    R4 = rigid_facets_subdivision(S, max_dim=4)
    for d in range(5):
        for idx, c in enumerate(R4.levels[d]):
            assert c["stab_set"] == c["rot_set"], f"Non-rot cell at ({d}, {idx})"

    for d in range(R4.max_dim()):
        G1 = R4.cochain_sage_matrix(d, ring=GF(2))
        G2 = R4.cochain_sage_matrix(d + 1, ring=GF(2))
        assert (G1 * G2).is_zero(), f"GF(2) d^{d}*d^{d+1} != 0"

    for d in range(3):
        M1 = R4.cochain_sage_matrix(d, ring=ZZ)
        M2 = R4.cochain_sage_matrix(d + 1, ring=ZZ)
        assert (M1 * M2).is_zero(), f"ZZ d^{d}*d^{d+1} != 0"

    # Check H^0..3 invariants
    invs = {}
    for s in range(4):
        nr_p, nc_p, r_p = R4.cochain_boundary_dict(s - 1) if s > 0 else (0, R4.dimension(0), {})
        nr_c, nc_c, r_c = R4.cochain_boundary_dict(s)
        _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"SL3_w2_H{s}")
        invs[s] = tuple(Qs.invariants())
    assert invs == {0: (0,), 1: (), 2: (), 3: (0, 0)}


def test_pi1_fallback():
    """Verify `_is_cw_1_skeleton_simply_connected` on regular CW complexes."""
    from arithcohom.subdivision import _is_cw_1_skeleton_simply_connected

    # 1. Tetrahedron boundary (S^2): pi_1 = 1
    cells_s2 = [[0, 1, 2, 3], list(range(6)), list(range(4))]
    edges_s2 = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    faces_s2 = [[0, 1, 3], [0, 2, 4], [1, 2, 5], [3, 4, 5]]
    assert _is_cw_1_skeleton_simply_connected(cells_s2, [[], edges_s2, faces_s2]) is True

    # 2. 1-skeleton of a triangle with no 2-cells (S^1): pi_1 = Z != 1
    cells_s1 = [[0, 1, 2], [0, 1, 2]]
    edges_s1 = [[0, 1], [1, 2], [0, 2]]
    assert _is_cw_1_skeleton_simply_connected(cells_s1, [[], edges_s1]) is False

    # 3. Minimal 6-vertex triangulation of RP^2: pi_1 = Z/2Z != 1
    rp2_tris = [
        (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1),
        (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3),
    ]
    edge_map = {}
    edges_rp2 = []
    faces_rp2 = []
    for a, b, c in rp2_tris:
        f = []
        for u, v in ((a, b), (b, c), (a, c)):
            key = (min(u, v), max(u, v))
            if key not in edge_map:
                edge_map[key] = len(edges_rp2)
                edges_rp2.append([key[0], key[1]])
            f.append(edge_map[key])
        faces_rp2.append(f)
    cells_rp2 = [list(range(6)), list(range(len(edges_rp2))), list(range(len(faces_rp2)))]
    assert _is_cw_1_skeleton_simply_connected(cells_rp2, [[], edges_rp2, faces_rp2]) is False

    # 4. Kill the non-trivial RP^2 loop (0-1-3-0 is non-contractible in RP^2; wait: (1,3,4) is a face,
    #    while 0-1-2? (0,1,2) is a face, whereas 1-2-3 is NOT a face and represents the generator of pi_1(RP^2)).
    gen_face = [edge_map[(1, 2)], edge_map[(2, 3)], edge_map[(1, 3)]]
    cells_kill = [cells_rp2[0], cells_rp2[1], list(range(len(faces_rp2) + 1))]
    assert _is_cw_1_skeleton_simply_connected(cells_kill, [[], edges_rp2, faces_rp2 + [gen_face]]) is True

    # 5. Disconnected 0-skeleton
    assert _is_cw_1_skeleton_simply_connected([[0, 1], []], [[], []]) is False


def test_psl4z_paper_benchmarks():
    """Verify Bui-Rahm-Wendt (JPAA 2019) benchmarks if HAP Gcomplexes are available."""
    from fractions import Fraction
    from arithcohom.gcomplex import load_hap_gcomplex

    gdir = "/opt/homebrew/Cellar/gap/4.13.0/libexec/pkg/hap/lib/Perturbations/Gcomplexes"
    if not os.path.isdir(gdir):
        print("test_psl4z_paper_benchmarks: SKIPPED (HAP Gcomplexes not found)")
        return

    def eq_euler(C):
        return sum(
            Fraction((-1) ** d, len(c["stab_set"]))
            for d in range(C.max_dim() + 1)
            for c in C.levels[d]
        )

    # 1. SL_3(Z)
    G3 = load_hap_gcomplex(os.path.join(gdir, "SL3Z.gz"))
    R3 = rigid_facets_subdivision(G3)
    assert [R3.dimension(d) for d in range(4)] == [5, 11, 8, 1]
    assert eq_euler(G3) == Fraction(0) and eq_euler(R3) == Fraction(0)

    # 2. Sp_4(Z)
    G4 = load_hap_gcomplex(os.path.join(gdir, "Sp4Z.gz"))
    R4 = rigid_facets_subdivision(G4)
    assert all(c["stab_set"] == c["rot_set"] for d in range(5) for c in R4.levels[d])
    assert eq_euler(G4) == Fraction(-1, 1440) and eq_euler(R4) == Fraction(-1, 1440)
    T4_5, _ = R4.torsion_subcomplex(5)
    assert [T4_5.dimension(d) for d in range(5)] == [1, 0, 0, 0, 0]
    assert len(T4_5.levels[0][0]["stab_set"]) == 10

    # 3. PSL_4(Z)
    GP = load_hap_gcomplex(os.path.join(gdir, "PSL4Z.gz"))
    RP = rigid_facets_subdivision(GP)
    assert all(c["stab_set"] == c["rot_set"] for d in range(7) for c in RP.levels[d])
    assert eq_euler(GP) == Fraction(0) and eq_euler(RP) == Fraction(0)
    T2, _ = RP.torsion_subcomplex(2)
    assert [T2.dimension(d) for d in range(7)] == [17, 140, 357, 348, 116, 0, 0]


if __name__ == "__main__":
    test_synthetic_1d_reflection()
    test_synthetic_2d_reflection()
    test_sl3_sqrt_minus_2_rigid_subdivision()
    test_pi1_fallback()
    test_psl4z_paper_benchmarks()
    print("test_subdivision: PASSED")
