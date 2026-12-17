"""Unit tests for torsion reduction, equivariant spectral sequence, and generalized Voronoi."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from sage.all import ZZ, QQ, Matrix, QuadraticField, SymmetricGroup
from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.subdivision import rigid_facets_subdivision
from arithcohom.torsion import reduce_torsion_subcomplex
from arithcohom.equivariant import cohomology_of_finite_group, equivariant_e1_page, free_g_resolution
from arithcohom.voronoi import (
    ring_of_integers_basis,
    min_vectors,
    retract_well_rounded,
    hermitian_form_automorphisms,
)


def test_finite_group_cohomology():
    """Verify free ZG-resolution and integral cohomology on S_4."""
    S4 = SymmetricGroup(4)
    s4_set = {mat_to_key(g.matrix().change_ring(ZZ)) for g in S4}
    h = cohomology_of_finite_group(s4_set, 4, max_deg=3, ring=ZZ)
    assert h == {0: (0,), 1: (), 2: (2,), 3: (2,)}, f"Unexpected S_4 cohomology: {h}"


def test_voronoi_general_fields():
    """Verify voronoi.py over Q(sqrt(-3)) and Q(sqrt(-7)) (disc == 1 mod 4)."""
    # 1. Q(sqrt(-3)) (Eisenstein integers, |O_K^*| = 6)
    K3 = QuadraticField(-3, "w")
    b0, b1 = ring_of_integers_basis(K3)
    assert b0 in K3.maximal_order() and b1 in K3.maximal_order()
    I3 = Matrix(K3, 3, 3, 1)
    mv, vs = min_vectors(I3, K3)
    assert mv == 1 and len(vs) == 9  # 3 coordinate axes * (6/2) pairs
    auts = hermitian_form_automorphisms(I3, K3)
    assert len(auts) == 1296  # 6^3 * 3!

    # 2. Q(sqrt(-7)): retract a scaled diagonal form
    K7 = QuadraticField(-7, "w")
    F = Matrix(K7, 3, 3, [1, 0, 0, 0, 4, 0, 0, 0, 9])
    F_wr, vs_wr = retract_well_rounded(F, K7)
    assert Matrix(K7, vs_wr).rank() == 3
    auts7 = hermitian_form_automorphisms(F_wr, K7)
    assert len(auts7) >= 48  # at least (+-1)^3 * 3!


def test_torsion_and_farrell_tate():
    """Verify torsion reduction and Farrell-Tate E_1/E_2 against PSL4Z.pdf."""
    gdir = "/opt/homebrew/Cellar/gap/4.13.0/libexec/pkg/hap/lib/Perturbations/Gcomplexes"
    if not os.path.isdir(gdir):
        print("test_torsion_and_farrell_tate: SKIPPED (HAP Gcomplexes not found)")
        return

    # SL_3(Z) p=2
    G3 = load_hap_gcomplex(os.path.join(gdir, "SL3Z.gz"))
    R3 = rigid_facets_subdivision(G3)
    T2, st2 = reduce_torsion_subcomplex(R3, 2)
    assert st2["reduced_dims"] == [3, 2, 0]
    ss2 = equivariant_e1_page(T2, max_q=4, p=2)
    assert {d: ss2["total_dims"][d] for d in range(5)} == {0: 1, 1: 0, 2: 2, 3: 4, 4: 3}

    # Sp_4(Z) p=3
    G4 = load_hap_gcomplex(os.path.join(gdir, "Sp4Z.gz"))
    R4 = rigid_facets_subdivision(G4)
    T3, st3 = reduce_torsion_subcomplex(R4, 3)
    assert st3["reduced_dims"] == [1, 0, 0]
    assert len(T3.levels[0][0]["stab_set"]) == 72

    # PSL_4(Z) p=5 (Proposition 14 of PSL4Z.pdf)
    GP = load_hap_gcomplex(os.path.join(gdir, "PSL4Z.gz"))
    RP = rigid_facets_subdivision(GP)
    T5, _ = reduce_torsion_subcomplex(RP, 5)
    ss5 = equivariant_e1_page(T5, max_q=6, p=5)
    assert {d: ss5["total_dims"][d] for d in range(1, 7)} == {1: 1, 2: 0, 3: 1, 4: 2, 5: 1, 6: 0}


def test_free_g_resolution_sl2z():
    """Verify Wall's perturbation FreeGResolution on SL_2(Z) and SL_3(Z)."""
    gdir = "/opt/homebrew/Cellar/gap/4.13.0/libexec/pkg/hap/lib/Perturbations/Gcomplexes"
    if not os.path.isdir(gdir):
        print("test_free_g_resolution_sl2z: SKIPPED (HAP Gcomplexes not found)")
        return
    G = load_hap_gcomplex(os.path.join(gdir, "SL2Z.gz"))
    R = rigid_facets_subdivision(G)
    F = free_g_resolution(R, max_deg=4)
    for d in range(3):
        M1 = F.cochain_sage_matrix(d, ring=ZZ)
        M2 = F.cochain_sage_matrix(d + 1, ring=ZZ)
        assert (M2 * M1).is_zero()
    assert F.group_cohomology(3, ring=ZZ) == {0: (0,), 1: (), 2: (12,), 3: ()}

    G3 = load_hap_gcomplex(os.path.join(gdir, "SL3Z.gz"))
    R3 = rigid_facets_subdivision(G3)
    F3 = free_g_resolution(R3, max_deg=4)
    for d in range(3):
        M1 = F3.cochain_sage_matrix(d, ring=ZZ)
        M2 = F3.cochain_sage_matrix(d + 1, ring=ZZ)
        assert (M2 * M1).is_zero()
    assert F3.group_cohomology(3, ring=ZZ) == {0: (0,), 1: (), 2: (), 3: (2, 2)}

    GL2 = load_hap_gcomplex(os.path.join(gdir, "GL2O-1.gz"))
    RL2 = rigid_facets_subdivision(GL2)
    FL2 = free_g_resolution(RL2, max_deg=4)
    for d in range(3):
        M1 = FL2.cochain_sage_matrix(d, ring=ZZ)
        M2 = FL2.cochain_sage_matrix(d + 1, ring=ZZ)
        assert (M2 * M1).is_zero()
    assert FL2.group_cohomology(3, ring=ZZ) == {0: (0,), 1: (), 2: (2, 4), 3: (2, 6)}


def test_subgroup_chains_and_centralizers():
    from arithcohom.gcomplex import GComplex, load_hap_gcomplex, mat_to_key
    from arithcohom.equivariant import induced_map_equivariant_e1
    from arithcohom.unit_pivot import induced_map_zz_from_gcomplex
    from arithcohom.centralizers import torus_weyl_invariants

    assert torus_weyl_invariants(n=3, unit_torsion_order=2, free_unit_rank=1, max_deg=6) == [1, 0, 3, 2, 3, 4, 5]
    assert torus_weyl_invariants(n=3, unit_torsion_order=4, free_unit_rank=1, max_deg=4)[0] == 1
    assert torus_weyl_invariants(n=2, unit_torsion_order=2, free_unit_rank=1, max_deg=4) == [1, 2, 2, 2, 2]

    from arithcohom.subdivision import rigid_facets_subdivision
    gdir = "/opt/homebrew/Cellar/gap/4.13.0/libexec/pkg/hap/lib/Perturbations/Gcomplexes"
    R = rigid_facets_subdivision(load_hap_gcomplex(os.path.join(gdir, "SL2Z.gz")))

    # Gamma(2) <= Gamma_0(2) <= SL_2(Z)
    reps_mid = [
        mat_to_key([[1, 0], [0, 1]]),
        mat_to_key([[0, -1], [1, 0]]),
        mat_to_key([[1, 0], [1, 1]]),
    ]
    in_mid = lambda k: (k[2] & 1) == 0

    reps_sub = [
        mat_to_key([[1, 0], [0, 1]]),
        mat_to_key([[1, 1], [0, 1]]),
        mat_to_key([[0, -1], [1, 0]]),
        mat_to_key([[0, -1], [1, 1]]),
        mat_to_key([[1, 0], [1, 1]]),
        mat_to_key([[1, 1], [1, 2]]),
    ]
    in_sub = lambda k: ((k[0] & 1) == 1 and (k[1] & 1) == 0 and (k[2] & 1) == 0 and (k[3] & 1) == 1)

    G_mid, map_m0, ridx_m = R.induce_subgroup(reps_mid, in_mid, return_rep_indices=True)
    G_sub, map_s0, ridx_s = R.induce_subgroup(reps_sub, in_sub, return_rep_indices=True)

    cmap_sm, conj = R.subgroup_inclusion_map(
        map_s0, ridx_s, reps_sub, map_m0, ridx_m, reps_mid, in_mid, return_conjugators=True
    )
    res_zz = induced_map_zz_from_gcomplex(G_sub, G_mid, cmap_sm, degrees=[0, 1])
    assert res_zz[0]["target_invariants"] == (0,)
    assert res_zz[0]["source_invariants"] == (0,)

    T2_m, incl_m = G_mid.torsion_subcomplex(2)
    T2_s, incl_s = G_sub.torsion_subcomplex(2)
    t_map = GComplex.restrict_map_to_torsion(incl_s, incl_m, cmap_sm)
    # Build t_reps directly from conj on T2_s
    t_conj = [[conj[col][idx] for idx in incl_s[col]] for col in range(len(incl_s))]
    res_eq = induced_map_equivariant_e1(T2_s, T2_m, t_map, t_conj, max_q=2, p=2)
    assert res_eq[(0, 0)]["rank"] == 1


if __name__ == "__main__":
    test_finite_group_cohomology()
    test_voronoi_general_fields()
    test_torsion_and_farrell_tate()
    test_free_g_resolution_sl2z()
    test_subgroup_chains_and_centralizers()
    print("test_extensions: PASSED")
