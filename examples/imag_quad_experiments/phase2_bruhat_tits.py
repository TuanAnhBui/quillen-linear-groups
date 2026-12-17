"""Phase 2: Bruhat-Tits E_1-page and induced-map E_2 analysis for SL_3(O_{K, {p_2}})
over Q(sqrt(-2)) (2 ramified without i) and Q(sqrt(-7)) (2 split).

Uses the cached rigidified 6D complexes `SL3O-2_RFS.pkl.gz` and `SL3O-7_RFS.pkl.gz`
so all induced congruence subgroups Gamma_1(p_2), Gamma_2(p_2), and B(p_2) are
automatically rigid (`stab_set == rot_set`).
"""
import os
import sys
import time

from sage.all import GF, ZZ, Matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import GComplex, mat_to_key
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex


DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/sl3_imag_quad"))
OUT_PATH = os.path.join(os.path.dirname(__file__), "phase2_results.txt")


def _lift_3x3(M3):
    """Embed a 3x3 integer matrix into GL_6(Z) via M3 (x) I_2."""
    return mat_to_key(Matrix(ZZ, M3).tensor_product(Matrix(ZZ, 2, 2, [1, 0, 0, 1])))


def _sl3_f2_lifts():
    """Return 168 lifts of SL_3(F_2) inside SL_3(Z)."""
    from sage.all import SL
    gens = [M.matrix() for M in SL(3, ZZ).gens()]
    seen = {}
    queue = [Matrix(ZZ, 3, 3, 1)]
    seen[tuple(int(x) % 2 for row in queue[0] for x in row)] = queue[0]
    while queue:
        cur = queue.pop(0)
        for g in gens + [g.inverse() for g in gens]:
            nxt = cur * g
            mod2 = tuple(int(x) % 2 for row in nxt for x in row)
            if mod2 not in seen:
                seen[mod2] = nxt
                queue.append(nxt)
    assert len(seen) == 168
    return list(seen.values())


_SL3_F2_CACHE = None


def _right_reps_mod2(in_sub_mat3):
    """Build exact right coset representatives H * r in SL_3(Z) from SL_3(F_2) lifts."""
    global _SL3_F2_CACHE
    if _SL3_F2_CACHE is None:
        _SL3_F2_CACHE = _sl3_f2_lifts()
    reps = []
    for mat in _SL3_F2_CACHE:
        if not any(in_sub_mat3(mat * r.inverse()) for r in reps):
            reps.append(mat)
    return [_lift_3x3(r) for r in reps]


def _make_reps_gamma1():
    """7 right coset representatives for Gamma_1(p_2) in SL_3(O_K) when O_K/p_2 = F_2."""
    reps = _right_reps_mod2(lambda m: (int(m[1, 0]) % 2 == 0) and (int(m[2, 0]) % 2 == 0))
    assert len(reps) == 7
    return reps


def _make_reps_gamma2():
    """7 right coset representatives for Gamma_2(p_2) (last row == (0,0,1) mod p_2)."""
    reps = _right_reps_mod2(lambda m: (int(m[2, 0]) % 2 == 0) and (int(m[2, 1]) % 2 == 0))
    assert len(reps) == 7
    return reps


def _make_reps_borel():
    """21 right coset representatives for Borel B(p_2) in SL_3(O_K) when O_K/p_2 = F_2."""
    reps = _right_reps_mod2(
        lambda m: (int(m[1, 0]) % 2 == 0) and (int(m[2, 0]) % 2 == 0) and (int(m[2, 1]) % 2 == 0)
    )
    assert len(reps) == 21
    return reps


def _in_gamma1(k):
    """First column == (*, 0, 0)^T mod p_2 (where omega == 0 mod p_2)."""
    return (k[2 * 1 * 6 + 0] % 2 == 0) and (k[2 * 2 * 6 + 0] % 2 == 0)


def _in_gamma2(k):
    """Last row == (0, 0, *) mod p_2 (where omega == 0 mod p_2)."""
    return (k[2 * 2 * 6 + 0] % 2 == 0) and (k[2 * 2 * 6 + 2] % 2 == 0)


def _in_borel(k):
    """Upper triangular mod p_2 (where omega == 0 mod p_2)."""
    return (
        (k[2 * 1 * 6 + 0] % 2 == 0)
        and (k[2 * 2 * 6 + 0] % 2 == 0)
        and (k[2 * 2 * 6 + 2] % 2 == 0)
    )


def run_field(d, log):
    t0 = time.time()
    R = GComplex.load(os.path.join(DATA_DIR, f"SL3O-{d}_RFS.pkl.gz"))
    log(f"\n==================== d={d}: SL_3(O_{{-{d}}}[1/p_2]) (RFS loaded in {time.time() - t0:.2f}s) ====================")
    log(f"  Gamma_0 (SL_3(O_K)) dims: {[R.dimension(k) for k in range(R.max_dim() + 1)]}")

    t1 = time.time()
    G1, map_1_to_0 = R.induce_subgroup(_make_reps_gamma1(), _in_gamma1)
    G2, map_2_to_0 = R.induce_subgroup(_make_reps_gamma2(), _in_gamma2)
    B, map_B_to_0 = R.induce_subgroup(_make_reps_borel(), _in_borel)
    log(f"  Induced Gamma_1, Gamma_2, B in {time.time() - t1:.2f}s:")
    log(f"    Gamma_1 dims: {[G1.dimension(k) for k in range(G1.max_dim() + 1)]}")
    log(f"    Gamma_2 dims: {[G2.dimension(k) for k in range(G2.max_dim() + 1)]}")
    log(f"    Borel B dims: {[B.dimension(k) for k in range(B.max_dim() + 1)]}")

    # Verify all induced complexes are rigid
    for name, C in (("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
        for deg in range(C.max_dim() + 1):
            for c in C.levels[deg]:
                assert c["stab_set"] == c["rot_set"], f"{name} non-rigid at deg {deg}"

    # 1. Integral E_1 cohomology (quotient-space term H^s(X/Gamma; Z)) for s=0..5
    for name, C in (("Gamma_0", R), ("Gamma_1", G1), ("Gamma_2", G2), ("B", B)):
        invs = {}
        for s in range(6):
            nr_p, nc_p, r_p = C.cochain_boundary_dict(s - 1) if s > 0 else (0, C.dimension(0), {})
            nr_c, nc_c, r_c = C.cochain_boundary_dict(s)
            _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"d{d}_{name}_H{s}")
            invs[s] = tuple(Qs.invariants())
        log(f"  {name} H^0..5(X/G; Z) = {invs}")

    # 2. Mod-2 E_1 dimensions and induced-map ranks (Gamma_0 -> Gamma_1, Gamma_0 -> Gamma_2, Gamma_0 -> B)
    for tgt_name, C_tgt, cmap in (("Gamma_1", G1, map_1_to_0), ("Gamma_2", G2, map_2_to_0), ("B", B, map_B_to_0)):
        res = induced_map_mod_p_from_gcomplex(C_tgt, R, cmap, p=2, degrees=range(6))
        summary = {
            s: {"dim_0": v["target_dim"], "dim_tgt": v["source_dim"], "rank": int(v["matrix"].rank())}
            for s, v in res.items()
        }
        log(f"  Mod-2 induced Gamma_0 -> {tgt_name} (deg 0..5): {summary}")


def main():
    with open(OUT_PATH, "w") as out_f:
        def log(msg):
            print(msg, flush=True)
            out_f.write(msg + "\n")
            out_f.flush()

        for d in (2, 7):
            run_field(d, log)


if __name__ == "__main__":
    main()
