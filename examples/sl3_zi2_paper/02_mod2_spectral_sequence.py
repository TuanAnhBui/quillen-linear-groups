"""Reproduce mod-2 cellular cohomology and induced map ranks for SL_3(Z[i, 1/2]).

Uses only `arithcohom.gcomplex` and `arithcohom.mod_p` in pure SageMath (no GAP).
"""
import os
import sys
import time
from sage.all import ZZ, Matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from arithcohom.gcomplex import load_hap_gcomplex, mat_to_key
from arithcohom.mod_p import induced_map_mod_p_from_gcomplex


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

    C1, f01 = C0.induce_subgroup(reps1, in_gamma1)
    C2, f12 = C1.induce_subgroup(reps2, in_gamma2)

    print("=== Full complex: H^n(Gamma_0; F_2) -> H^n(Gamma_1; F_2) ===", flush=True)
    res01 = induced_map_mod_p_from_gcomplex(C1, C0, f01, p=2, degrees=[0, 1, 2, 3, 4, 5])

    print("\n=== Full complex: H^n(Gamma_1; F_2) -> H^n(Gamma_2; F_2) ===", flush=True)
    res12 = induced_map_mod_p_from_gcomplex(C2, C1, f12, p=2, degrees=[2, 3, 4, 5])

    print("\n=== 2-Torsion subcomplex X_s(2) cell counts & H^n(Gamma_0) -> H^n(Gamma_1) ===", flush=True)
    T0, _ = C0.torsion_subcomplex(2)
    T1, f01_t = T0.induce_subgroup(reps1, in_gamma1)
    T2, _ = C2.torsion_subcomplex(2)
    for name, Tk in [("Gamma_0 \\ X_s(0)", T0), ("Gamma_1 \\ X_s(1)", T1), ("Gamma_2 \\ X_s(2)", T2)]:
        dims = [Tk.dimension(d) for d in range(7)]
        chi = sum(((-1) ** d) * dims[d] for d in range(7))
        print(f"  {name}: dims={dims}, total={sum(dims)}, chi={chi}", flush=True)
    induced_map_mod_p_from_gcomplex(T1, T0, f01_t, p=2, degrees=[0, 1, 2])

    print(f"\nMod-2 spectral sequence calculations finished in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
