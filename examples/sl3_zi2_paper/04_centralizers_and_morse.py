"""Reproduce A_2 centralizer intersection Hilbert series and Morse coreduction for SL_3(Z[i, 1/2]).

Uses only `arithcohom.centralizers`, `arithcohom.gcomplex`, and `arithcohom.morse` in pure SageMath.
"""
import os
import sys
import time
from sage.all import ZZ, Matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.centralizers import sl3_centralizer_intersection
from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.morse import coreduction_from_gcomplex


def _embed_3x3_to_6x6_key(mat3):
    M3 = Matrix(ZZ, mat3).inverse()
    M6 = Matrix(ZZ, 6, 6, 0)
    for r in range(3):
        for c in range(3):
            v = int(M3[r, c])
            M6[2 * r, 2 * c] = v
            M6[2 * r + 1, 2 * c + 1] = v
    return mat_to_key(M6)


def in_gamma1(k):
    return ((k[0] + k[1]) & 1) == 1 and ((k[12] + k[13]) & 1) == 0 and ((k[24] + k[25]) & 1) == 0


def in_gamma2(k):
    return in_gamma1(k) and ((k[26] + k[27]) & 1) == 0


def main():
    t0 = time.time()
    dims = sl3_centralizer_intersection(max_deg=12)
    print("SL_3 centralizer intersection Hilbert coeffs (deg 0..12):", dims, flush=True)
    assert dims == [1, 0, 0, 2, 1, 2, 2, 2, 5, 4, 3, 6, 7]

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    C0 = load_hap_gcomplex(os.path.join(repo_root, "data", "sl3_zi2", "SL3ON"))

    reps1 = [_embed_3x3_to_6x6_key(m) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [1, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        [[0, 0, 1], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    ]]
    reps2 = [_embed_3x3_to_6x6_key(m) for m in [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 1, 1]],
    ]]

    C1, _ = C0.induce_subgroup(reps1, in_gamma1)
    C2, _ = C1.induce_subgroup(reps2, in_gamma2)

    for name, C in [("Gamma_0", C0), ("Gamma_1", C1), ("Gamma_2", C2)]:
        crit, pairs = coreduction_from_gcomplex(C)
        orig_dims = [C.dimension(d) for d in range(C.max_dim() + 1)]
        crit_dims = [len(crit[d]) for d in range(C.max_dim() + 1)]
        print(f"\n{name} Morse coreduction:")
        print(f"  Original dims: {orig_dims} (total {sum(orig_dims)})")
        print(f"  Critical dims: {crit_dims} (total {sum(crit_dims)})")
        print(f"  Matched pairs: {sum(len(p) for p in pairs.values())}")

    print(f"\nPASSED in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
