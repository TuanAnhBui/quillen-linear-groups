"""Execute `arithcohom` on SL_3(Z[1/p]) at prime l = p using the SL_3(Z) complex SL3Zh.

For any prime p, induces the congruence parabolic Gamma_1(p) (index p^2 + p + 1)
and Borel Gamma_2(p) (index p + 1 in Gamma_1(p)), computes integral cohomology
H^*(Gamma_k; Z), mod-p cohomology and induced-map ranks, p-torsion subcomplexes
X_s(p), and Morse coreduction compression.
"""
import os
import sys
import time
from sage.all import ZZ, Matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex
from arithcohom.morse import coreduction_from_gcomplex
from arithcohom.unit_pivot import compute_cohom_basis_from_dicts


def make_reps1(p):
    """Right coset representatives of Gamma_1(p) \\ SL_3(Z) (size p^2 + p + 1)."""
    mats = []
    for a in range(p):
        for b in range(p):
            mats.append([[1, 0, 0], [a, 1, 0], [b, 0, 1]])
    for a in range(p):
        mats.append([[0, 0, 1], [1, 0, 0], [a, 1, 0]])
    mats.append([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return [mat_to_key(Matrix(ZZ, m).inverse()) for m in mats]


def make_reps2(p):
    """Right coset representatives of Gamma_2(p) \\ Gamma_1(p) (size p + 1)."""
    mats = [[[1, 0, 0], [0, 1, 0], [0, a, 1]] for a in range(p)]
    mats.append([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    return [mat_to_key(Matrix(ZZ, m).inverse()) for m in mats]


def run_prime(C0, p):
    t0 = time.time()
    print(f"\n==================== SL_3(Z[1/{p}]) (l = {p}) ====================", flush=True)
    in_g1 = lambda k: (k[3] % p == 0) and (k[6] % p == 0)
    in_g2 = lambda k: in_g1(k) and (k[7] % p == 0)

    C1, f01 = C0.induce_subgroup(make_reps1(p), in_g1)
    C2, f12 = C1.induce_subgroup(make_reps2(p), in_g2)
    for name, C in [("Gamma_0", C0), (f"Gamma_1({p})", C1), (f"Gamma_2({p})", C2)]:
        dims = [C.dimension(d) for d in range(C.max_dim() + 1)]
        print(f"  {name} dims: {dims} (total {sum(dims)})", flush=True)

    # Integral cohomology s = 0..3
    for name, C in [("Gamma_0", C0), (f"Gamma_1({p})", C1), (f"Gamma_2({p})", C2)]:
        invs = {}
        for s in range(C.max_dim() + 1):
            nr_p, nc_p, r_p = C.cochain_boundary_dict(s - 1) if s > 0 else (0, C.dimension(0), {})
            nr_c, nc_c, r_c = C.cochain_boundary_dict(s) if s < C.max_dim() else (C.dimension(s), 0, {})
            _, _, _, _, Qs = compute_cohom_basis_from_dicts(nr_p, nc_p, r_p, nr_c, nc_c, r_c, label=f"{name} H^{s}")
            invs[s] = tuple(Qs.invariants())
        print(f"  {name} H^*(Z): {invs}", flush=True)

    # Mod-p cohomology and induced maps
    print(f"  Mod-{p} H^*(Gamma_0 -> Gamma_1({p})):", flush=True)
    induced_map_mod_p_from_gcomplex(C1, C0, f01, p=p, degrees=[0, 1, 2, 3])
    print(f"  Mod-{p} H^*(Gamma_1({p}) -> Gamma_2({p})):", flush=True)
    induced_map_mod_p_from_gcomplex(C2, C1, f12, p=p, degrees=[0, 1, 2, 3])

    # p-torsion subcomplexes X_s(p)
    for name, C in [("Gamma_0", C0), (f"Gamma_1({p})", C1), (f"Gamma_2({p})", C2)]:
        T, _ = C.torsion_subcomplex(p)
        tdims = [T.dimension(d) for d in range(C.max_dim() + 1)]
        print(f"  {name} \\ X_s({p}): dims={tdims} (total {sum(tdims)})", flush=True)

    # Morse coreduction
    crit2, _ = coreduction_from_gcomplex(C2)
    print(f"  Gamma_2({p}) Morse critical dims: {[len(crit2[d]) for d in range(C2.max_dim() + 1)]}", flush=True)
    print(f"  Completed p={p} in {time.time() - t0:.2f}s", flush=True)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    C0 = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_zi2", "SL3Zh"))
    for p in [2, 3, 5, 7]:
        run_prime(C0, p)


if __name__ == "__main__":
    main()
